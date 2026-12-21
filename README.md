# who-ate-my-kv

Work in progress. I am measuring when automatic prefix caching in production vLLM stops helping as independent, growing multi-turn chats compete for a fixed KV-cache budget.

Pinned setup: `Qwen/Qwen3-0.6B` (BF16, `c1899de2`), `vllm==0.34.0`, `--block-size 16`, `--kv-cache-memory-bytes 7516192768` (7.0 GiB, exact `65,536` KV slots), deterministic exact-token-ID replay (`return_token_ids=True`, `temperature=0`, `ignore_eos=True`).

## Progress

- Two-turn check ([scripts/run_two_turn.py](scripts/run_two_turn.py)) passed 13/13 checks on an L4 ([results/two_turn_l4/](results/two_turn_l4/)). On Turn 2 (`2,560` tokens), Cache ON hit `2,160` cached tokens (`400` computed) and cut prefill from `72.03 ms` to `16.97 ms` (TTFT `105.66 ms` to `51.82 ms`). Mutating token 0 dropped cached tokens to `0` (`105.91 ms` TTFT).
- Ten-turn single-session baseline ([scripts/run_ten_turn.py](scripts/run_ten_turn.py) via [scripts/run_modal.py](scripts/run_modal.py)) passed 8/8 checks across 3 counterbalanced ON/OFF repeats (60 requests, 7,680 output tokens) on `NVIDIA A100-SXM4-40GB` ([results/ten_turn_a100_r3/](results/ten_turn_a100_r3/)). By Turn 10 (`6,656` tokens, `94.0%` cached), Cache ON cut median prefill 5.52x (`82.49 ms` to `14.94 ms`) and TTFT 3.53x (`93.15 ms` to `26.42 ms`), with 100% greedy match and 0 preemptions.
- Next up are 16-session roomy vs. tight KV-cache pressure runs on `A100-40GB`, followed by a `Qwen/Qwen3-8B` extension once the `0.6B` experiments finish.

## Local checks

These unit tests run on CPU without a GPU or model download:

```bash
python3 -m scripts.run_two_turn --self-test
python3 -m scripts.run_ten_turn --self-test
python3 -m scripts.build_prompts --self-test
python3 -m scripts.run_multi_chat --self-test
```

See [LOG.md](LOG.md) for chronological lab notes and measurements.
