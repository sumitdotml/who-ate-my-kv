# who-ate-my-kv

An experiment where I measure when automatic prefix caching in production vLLM stops helping as 16 independent growing multi-turn chats compete for a fixed KV-cache pool.

I did a full write-up at [my research site](https://sumit.ml/research/vllm-prefix-cache-eviction/), and its markdown source is [docs/report.md](docs/report.md).

The setup uses `Qwen/Qwen3-0.6B` in BF16, `vllm==0.34.0`, exact token-ID replay, and 4 requests in flight (`max_in_flight=4`) on 1 Modal `NVIDIA A100-SXM4-40GB`. I ran 3 fresh server restarts each for Tight (`7.0 GiB`) and Roomy (`14.0 GiB`), plus 1 forced-miss control run, for `13` fresh vLLM restarts and `2,080` requests total.

---

## 1. Findings

![How KV prefix caching collapses under a fixed 7.0 GiB pool](results/multi_chat_a100_40gb_r3/figures/01_eviction_heatmap_and_curve.png)

- On Tight `7.0 GiB`, evictions started late in Round 5, which was 1 round earlier than the simple end-of-round math in [docs/protocol.md](docs/protocol.md) predicted.
- By Round 6 Chat 6, eviction wiped all the way back to the very first block (`block 0`) of the longest-idle chat. Once the start of a prompt is gone, prefix caching cannot reuse anything after it, so every returning chat from Round 6 Chat 6 through Round 10 dropped to `0` cached tokens across all 3 fresh runs.
- On Roomy `14.0 GiB`, every chat kept 100% of its cached prefix through Turn 10 (`6,256 / 6,256` tokens). That kept median server TTFT `4.96x` faster than Cache OFF (`26.50 ms` vs `131.40 ms`). On Tight `7.0 GiB`, that speedup vanished in 1 round. Median server TTFT jumped `3.8x` from Round 5 to Round 6 (`21.39 -> 81.57 ms`), and by Turn 10 Cache ON matched Cache OFF (`131.32 ms` vs `131.38 ms`).

---

## 2. Some places to look

| File                                                                 | Contains                                          |
| -------------------------------------------------------------------- | ------------------------------------------------- |
| [docs/protocol.md](docs/protocol.md)                                 | My predictions, written down beforehand           |
| [LOG.md](LOG.md)                                                     | Chronological lab notes on how this came together |
| [results/multi_chat_a100_40gb_r3/](results/multi_chat_a100_40gb_r3/) | All raw logs and verification checks              |
| [results/](results/)                                                 | Earlier test runs leading up to this sweep        |

---

## 3. Reproduction

You can run the CPU unit checks locally without a GPU or model download.

```bash
uv run python -m scripts.run_two_turn --self-test
uv run python -m scripts.run_ten_turn --self-test
uv run python -m scripts.build_prompts --self-test
uv run python -m scripts.run_multi_chat --self-test
```

Can also regenerate the summary tables and figures from the committed A100-40GB logs. Drawing the figures needs Chrome.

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

---

## 4. License

This repository's original code, documentation, and results are licensed under the [MIT License](LICENSE). The 2 font files in [scripts/fonts/](scripts/fonts/) stay under the SIL Open Font License. Please see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) for upstream attributions and license labels.
