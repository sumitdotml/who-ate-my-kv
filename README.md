# who-ate-my-kv

I measured when automatic prefix caching in production vLLM stops helping as 16 independent, growing multi-turn chats compete for a fixed KV-cache pool.

The setup uses `Qwen/Qwen3-0.6B` in BF16 (`c1899de289a04d12100db370d81485cdf75e47ca`), `vllm==0.34.0`, `torch==2.14.0+cu130`, `CUDA 13.0`, `transformers==5.22.2`, `--block-size 16`, `--max-model-len 16384`, exact token-ID replay (`return_token_ids=True`, `temperature=0.0`, `ignore_eos=True`), and 4 requests in flight (`max_in_flight=4`) on 1 Modal `NVIDIA A100-SXM4-40GB` (`40960 MiB`).

---

## 1. What happens to a single chat (Chat 4, Turn 6)

Let's look at one single request first. Below is Chat 4 coming back on Turn 6 (`session_04`, `4,608` prompt tokens, with `4,208` tokens already computed on earlier turns) under 3 KV-cache setups from Repeat 1 of [results.jsonl](results/multi_chat_a100_40gb_r3/results.jsonl). Across all 3 fresh restarts, these timings stayed within 1 ms of each other.

| Setup                                        | Cached tokens kept   | Server TTFT | Queue wait | Client TTFT | Raw row                                                      |
| -------------------------------------------- | -------------------- | ----------- | ---------- | ----------- | ------------------------------------------------------------ |
| Roomy `14.0 GiB`, Cache ON (`131,072` slots) | 4,208 / 4,208 (100%) | 21.61 ms    | 0.02 ms    | 50.30 ms    | [L1044](results/multi_chat_a100_40gb_r3/results.jsonl#L1044) |
| Tight `7.0 GiB`, Cache ON (`65,536` slots)   | 1,168 / 4,208 (28%)  | 87.92 ms    | 35.20 ms   | 158.09 ms   | [L84](results/multi_chat_a100_40gb_r3/results.jsonl#L84)     |
| Tight `7.0 GiB`, Cache OFF (`65,536` slots)  | 0 / 4,208 (0%)       | 96.24 ms    | 91.33 ms   | 217.82 ms   | [L244](results/multi_chat_a100_40gb_r3/results.jsonl#L244)   |

With `14.0 GiB` of KV memory, Chats 1 to 4 arrive together and only need to compute `400` new tokens each (`1,600` total), so the GPU runs all 4 right away with almost no wait (`0.02 ms`). With `7.0 GiB` of KV memory, the pool has already run out of room and evicted `72%` of Chat 4's saved prefix before Turn 6 even arrives. Because Chats 1 to 4 all have to recompute their missing tokens, that burst jumps to about `11,344` tokens. That slows down GPU prefill (`21.61 -> 87.92 ms`) and forces Chat 4 to sit in the queue waiting for the GPU (`0.02 -> 35.20 ms`).

---

## 2. Main findings

All raw logs and verification checks live in [results/multi_chat_a100_40gb_r3/](results/multi_chat_a100_40gb_r3/). I ran 3 fresh server restarts each for Tight (`7.0 GiB`) and Roomy (`14.0 GiB`), alternating Cache ON and Cache OFF order (`ON/OFF`, `OFF/ON`, `ON/OFF`), plus 1 forced-miss control run, for `13` fresh vLLM restarts and `2,080` requests total. I wrote down my predictions beforehand in [docs/protocol.md](docs/protocol.md).

![How KV prefix caching collapses under a fixed 7.0 GiB pool](results/multi_chat_a100_40gb_r3/figures/01_eviction_heatmap_and_curve.png)

![TTFT speedup collapse and queue wait breakdown](results/multi_chat_a100_40gb_r3/figures/02_ttft_breakdown_tight_vs_roomy.png)

- On Tight `7.0 GiB`, evictions started halfway through Round 5, 1 round earlier than the simple end-of-round math in [docs/protocol.md](docs/protocol.md) predicted. Entering Round 5, all 16 chats were already holding `59,136` cached tokens out of `65,520` usable slots, leaving `6,384` free. Chats 1 to 12 used `6,144` of those free slots (`512` each), leaving only `240` free when Chat 13 ran. Chat 13 spilled over and trimmed `176` tokens off the end of the longest-idle chat, Chat 14 (`3,696 -> 3,520`). From there it snowballed by about `400` tokens per chat through Chat 15 (`3,120`), Chat 16 (`2,720`), and Round 6 Chats 1 to 5 (`2,336` down to `288`).
- By Round 6 Chat 6, eviction wiped all the way back to the very first block (`block 0`) of the longest-idle chat. Once the start of a prompt is gone, prefix caching cannot reuse anything after it, so every returning chat from Round 6 Chat 6 through Round 10 dropped to `0` cached tokens across all 3 fresh runs. Even so, preemptions stayed at `0` on every run, because 4 active chats at Turn 10 only lock `27,136` of the `65,536` slots, so vLLM always had idle blocks to evict instead of pausing a running request.
- On Roomy `14.0 GiB`, every chat kept 100% of its cached prefix through Turn 10 (`6,256 / 6,256` tokens). That kept median server TTFT `4.96x` faster than Cache OFF (`26.50 ms` vs `131.40 ms`; client TTFT `48.38 ms` vs `172.20 ms`) with basically no queue wait (`0.03 ms` max). On Tight `7.0 GiB`, that speedup vanished in 1 round. Median server TTFT jumped `3.8x` from Round 5 to Round 6 (`21.39 -> 81.57 ms`), and by Turn 10 Cache ON matched Cache OFF (`131.32 ms` vs `131.38 ms`, with queue wait reaching `192.78 ms`).
- As a sanity check, the forced-miss run (`tight_r1_forced_miss`) kept prefix caching turned ON while changing token `0` to a unique ID on Turns 2 to 10 so nothing could match. It hit `0` cached tokens on every returning turn and matched Cache OFF on Turn 10 (`131.38 ms` vs `131.38 ms`).
- Feeding each chat's actual live reply back into its next turn ended up catching a subtle floating-point quirk. Even at `temperature=0.0`, Chat 2 on Turn 1 (`session_02`) produced 2 slightly different outputs depending on whether it ran alone (`26` to `28 ms` server TTFT) or inside a batch (`53` to `63 ms` server TTFT). Because the client feeds back whatever reply vLLM actually generated on the previous turn instead of pasting a pre-recorded reply from disk, Roomy still kept 100% cache reuse through Turn 10 even on Chat 2.

Earlier test runs leading up to this sweep are in [results/two_turn_l4/](results/two_turn_l4/), [results/ten_turn_a100_r3/](results/ten_turn_a100_r3/), and [results/multi_chat_l4_dry/](results/multi_chat_l4_dry/). You can check [LOG.md](LOG.md) for chronological lab notes on how this came together.

---

## 3. Reproduction

You can run the CPU unit checks locally without a GPU or model download.

```bash
uv run python -m scripts.run_two_turn --self-test
uv run python -m scripts.run_ten_turn --self-test
uv run python -m scripts.build_prompts --self-test
uv run python -m scripts.run_multi_chat --self-test
```

Can also regenerate the summary tables and both figures from the committed A100-40GB logs.

```bash
uv run python -m scripts.analyze_results
```

Can also re-run the full 13-arm `A100-40GB` sweep on Modal if you somehow think this project is anything interesting at all.

```bash
uv run modal run scripts/run_modal.py \
  --script run_multi_chat.py \
  --gpu A100-40GB \
  --args "--budget both --repeats 3 --forced-miss" \
  --run-name multi_chat_a100_40gb_r3
```
