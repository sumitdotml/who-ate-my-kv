# Project Log

Running notes on what I changed, what I actually measured, and what tripped me up while building `who-ate-my-kv`. Newest entries go at the top, timestamped in JST (`UTC+9`).

I'm keeping this somewhere between a changelog and a lab notebook. The idea is to capture why I made a call and what numbers actually came back without turning it into a raw terminal dump.

---

## 2026-12-25

### 13:49 JST - Redrew the figures

- Replaced the 2 matplotlib figures with the 3 now in the write-up. [scripts/draw_figures.py](scripts/draw_figures.py) draws them with Chrome and stops if a plotted value no longer matches the write-up. [scripts/analyze_results.py](scripts/analyze_results.py) still regenerates everything.

## 2026-12-23

### 12:06 JST - Published the write-up and fixed what the fact-check caught

- Wrote the final report. It is live at [sumit.ml/research/vllm-prefix-cache-eviction](https://sumit.ml/research/vllm-prefix-cache-eviction/), and the markdown source is [docs/report.md](docs/report.md).
- Figure 2B was plotting the median of the 3 runs for `session_04` Turn 6 (`87.6 / 35.6 / 154.7 ms`), while the table next to it quotes Run 1 (`87.92 / 35.20 / 158.09 ms`). [scripts/analyze_results.py](scripts/analyze_results.py) now plots the Run 1 row, so the figure and the table show the same request.
- Renamed 2 labels that claimed more than I measured. Server TTFT is no longer called "GPU prefill", because it also includes the time a request spends sharing forward passes with other chats. The leftover between client TTFT and (server TTFT + queue wait) is now "unattributed", since I never measured where it goes.
- Wanna make a quick correction to the entry below: I wrote that the Tight pool started collapsing "mid-Round 5". It was Chat 13 of 16, with only `240` free slots left, so "late in Round 5" is the accurate wording. The README and Figure 1A now say that too.

### 01:08 JST - Ran the full 16-chat 10-turn A100-40GB sweep and built the analysis plots

- Finished [scripts/run_multi_chat.py](scripts/run_multi_chat.py) (synchronized 16-chat rounds capped at `max_in_flight=4`, live Method A reply chaining, round-level `/metrics` deltas, and `verify_run` checking all 5 gates from [docs/protocol.md](docs/protocol.md)). Before touching A100-40GB, I caught and fixed 2 small measurement bugs. In `vllm==0.34.0`, `time_to_first_token_ms` already starts at scheduling rather than HTTP arrival, so subtracting `queue_time_ms` would double-subtract queue wait. I also changed `parse_prometheus_metrics` in [scripts/run_two_turn.py](scripts/run_two_turn.py) to raise `KeyError` when a tracked counter is absent instead of silently returning `0.0`, packaged `scripts/` with [`scripts/__init__.py`](scripts/__init__.py) to remove `sys.path` hacks, and passed a 36-request Modal L4 dry run ([results/multi_chat_l4_dry/](results/multi_chat_l4_dry/), `is_valid: true`, 18/18 paired hash agreement).
- Ran the full 13-arm sweep on 1 Modal `NVIDIA A100-SXM4-40GB` (`40960 MiB`, `vllm==0.34.0`, `torch==2.14.0+cu130`, `CUDA 13.0`, `transformers==5.22.2`) across 3 setups. Those were Tight `7.0 GiB` (3 counterbalanced ON/OFF fresh runs), Roomy `14.0 GiB` (3 counterbalanced ON/OFF fresh runs), and the Tight forced-miss control (1 run with prefix caching on and token 0 mutated on Turns 2 to 10). All 2,080 requests and 130 rounds landed in [results/multi_chat_a100_40gb_r3/](results/multi_chat_a100_40gb_r3/), and all 3 groups passed `verify_run` (`is_valid: true`, `0` preemptions on every arm).
- On Tight `7.0 GiB` (`65,536` slots, `65,520` usable), prefix caching started collapsing mid-Round 5 rather than waiting until Round 6. Entering Round 5, all 16 chats held `59,136` cached tokens (`6,384` free slots left). Chats 1 to 12 used `6,144` of those free slots (`+512` each), leaving `240` free slots when Chat 13 ran. Chat 13 spilled over and evicted `176` tail tokens from the longest-idle chat, Chat 14 (`3,696 -> 3,520`). That snowballed by `+400` tokens per chat across Chat 15 (`3,120`), Chat 16 (`2,720`), and Round 6 Chats 1 to 5 (`2,336 -> 2,000 -> 1,584 -> 1,168 -> 288`). Once eviction crossed Block 0 at Round 6 Chat 6, LRU thrashing kept every returning chat at `0` cached tokens through Round 10 across all 3 fresh runs.
- On Roomy `14.0 GiB` (`131,072` slots), nothing got evicted. Every chat kept 100% of its reusable prefix through Turn 10 (`6,256 / 6,256`) and held a `4.96x` median server TTFT speedup (`26.50 ms` ON vs `131.40 ms` OFF; client TTFT `48.38 ms` vs `172.20 ms`; max queue wait `0.03 ms`). On Tight `7.0 GiB`, Cache ON tracked Roomy through Round 5, then jumped `3.8x` in median server TTFT in 1 round (`21.39 -> 81.57 ms` at Round 6; max queue wait `0.04 -> 93.21 ms`) and matched Cache OFF and the forced-miss control from Round 7 through Turn 10 (`131.32 ms` Tight ON vs `131.38 ms` Tight OFF and `131.38 ms` forced-miss; max queue wait `192.78 ms`). All `4.96x` of the speedup disappeared while `preemptions` stayed `0`, because 4 active Turn 10 chats only lock `27,136` of `65,536` slots.
- Looking at 1 concrete request (`session_04`, Turn 6, `4,608` prompt tokens, Repeat 1) makes the prefill-plus-queue split clear. On Roomy ON ([L1044](results/multi_chat_a100_40gb_r3/results.jsonl#L1044)), all `4,208` cached tokens survived (`21.61 ms` server TTFT, `0.02 ms` queue wait, `50.30 ms` client TTFT). On Tight ON ([L84](results/multi_chat_a100_40gb_r3/results.jsonl#L84)), `72%` of its prefix was already evicted (`1,168 / 4,208` left), pushing server TTFT to `87.92 ms`, queue wait to `35.20 ms`, and client TTFT to `158.09 ms` (reproducing within `< 1 ms` across all 3 fresh runs), compared with `96.24 ms` server TTFT, `91.33 ms` queue wait, and `217.82 ms` client TTFT on Tight OFF ([L244](results/multi_chat_a100_40gb_r3/results.jsonl#L244)).
- `verify_run` caught 1 live `bfloat16` batching flip across all 13 arms on `session_02` Turn 1 (`39d0997af5f1` whenever it ran solo at `26--28 ms` server TTFT vs `1a26d3148c1e` whenever it batched with other prompts at `53--63 ms`, cascading into `prompt_mismatches` on `session_02` Turns 2 to 10). Because the runner chains each server's live reply instead of pasting pre-recorded text, Roomy still kept 100% cache reuse through Turn 10 on `session_02` ([L1746](results/multi_chat_a100_40gb_r3/results.jsonl#L1746)).
- Built [scripts/analyze_results.py](scripts/analyze_results.py) (<3 Neon thanks for this) to print the round-by-round summary tables and generate [01_eviction_heatmap_and_curve.png](results/multi_chat_a100_40gb_r3/figures/01_eviction_heatmap_and_curve.png) and `02_ttft_breakdown_tight_vs_roomy.png`, and updated [README.md](README.md) and `ROADMAP.md`.

## 2026-12-04

### 04:32 JST - Verified 14.0 GiB roomy KV slots and `--enable-per-request-metrics` on Modal A100-40GB

- Opened an interactive `modal shell` on `NVIDIA A100-SXM4-40GB` with pinned `vllm==0.34.0` and booted `vllm serve` at `14.0 GiB` (`--kv-cache-memory-bytes 15032385536`). vLLM reported `Initial free memory 39.0 GiB, reserved 14.0 GiB memory for KV Cache` and `GPU KV cache size: 131,072 tokens, Maximum concurrency for 16,384 tokens per request: 8.00x`, matching the hand calculation to the single token. Updated `roomy_14gib` in [scripts/build_prompts.py](scripts/build_prompts.py) and [prompts/16_chats_10_turns.json](prompts/16_chats_10_turns.json) to `verified_a100_40gb_startup_log`.
- Checked `vllm serve --help=all` and `vllm/v1/engine/output_processor.py` for per-request timings before writing the 16-chat concurrent runner (where global Prometheus `/metrics` diffs mix overlapping requests). Found `--enable-per-request-metrics` built straight into `vllm==0.34.0`.
- Tested `--enable-per-request-metrics` live on both non-streaming and streaming `/v1/completions` (`stream=true`, `stream_options.include_usage=true`, `return_token_ids=true`). On streaming responses, the final SSE chunk includes a `metrics` object (`time_to_first_token_ms`, `queue_time_ms`, `generation_time_ms`, `mean_itl_ms`, `tokens_per_second`) alongside `usage.prompt_tokens_details.cached_tokens`. That lets every concurrent request report its own server-side `queue_time_ms` and `time_to_first_token_ms` directly without OpenTelemetry or log parsing.

### 03:38 JST - Froze 16-chat 10-turn prompts and capacity tables

- Built [scripts/build_prompts.py](scripts/build_prompts.py) and generated [prompts/16_chats_10_turns.json](prompts/16_chats_10_turns.json) (`431 KB`) using the pinned `Qwen/Qwen3-0.6B` (`c1899de2`) tokenizer. Each of the 16 independent chats stores a `2,048`-token Turn 1 prompt, nine `384`-token follow-up prompts, SHA-256 hashes, and nine distinct broken-prefix token-0 IDs (`2000`--`2143` across all `16 x 9 = 144` returning turns).
- Caught a subtle broken-prefix trap while reviewing the design. Swapping token 0 to the same replacement ID on Turn 2 and Turn 3 would let Turn 3 get a cache hit on Turn 2's altered prompt. Picking `144` globally distinct non-special token IDs avoids any collision across returning turns and original session roots.
- Verified with the pinned tokenizer that all 16 chats share at most the first 3 tokens (`['session', '_', '0']`) and diverge inside Block 0, so all 16 chats have distinct first blocks and zero cross-user cache sharing.
- Pre-computed round-by-round KV-cache demand tables for both pools. Under the tight `7.0 GiB` pool (`65,536` verified `A100-40GB` slots), combined finished histories reach `59,136` (`0.902x`) after Round 4 and first cross the pool at Round 5 (`67,328`, `1.027x`), so some chats will enter Round 6 with missing cached history. Under the roomy `14.0 GiB` pool (`131,072` hand-calculated slots, still to be verified from a `14.0 GiB` startup log), all 16 chats stay within budget through Round 10 (`108,288`, `0.826x`).

## 2026-12-01

### 22:09 JST - Passed 10-turn timed baseline on Modal A100-40GB (60/60 requests)

- Added [scripts/run_modal.py](scripts/run_modal.py) to run scripts under `scripts/` inside one Modal GPU container (`vllm==0.34.0`, `torch==2.14.0+cu130`, `transformers==5.22.2`). `--gpu` defaults to `A100-40GB` and rejects bare `A100` so memory class cannot change silently. Weights and compile caches persist on `/cache`, and raw outputs write to `/vol`. Updated [scripts/run_two_turn.py](scripts/run_two_turn.py) and [scripts/run_ten_turn.py](scripts/run_ten_turn.py) to read `VLLM_BIN` and `OUT_DIR` from the environment.
- Hit two small Modal issues on the first run. Upgraded the local CLI (`uv tool upgrade modal`) for the `2026.10` image builder, and moved the cache mount from `/root/.cache` to `/cache` (with `HF_HOME`, `VLLM_CACHE_ROOT`, and `XDG_CACHE_HOME`) because `uv_pip_install` leaves files in `/root/.cache`.
- Ran a 1-repeat check (`ten_turn_a100_r1`) and then the 3-repeat counterbalanced baseline (`ON/OFF`, `OFF/ON`, `ON/OFF`, 60 requests, 7,680 output tokens) on one `NVIDIA A100-SXM4-40GB`. All 8 checks passed ([results/ten_turn_a100_r3/](results/ten_turn_a100_r3/), [ten_turn_summary.json](results/ten_turn_a100_r3/ten_turn_summary.json), [results.jsonl](results/ten_turn_a100_r3/results.jsonl), [env_manifest.json](results/ten_turn_a100_r3/env_manifest.json)).
  - Every fresh `vllm serve` boot saw `39.0 GiB` free memory and reserved exact `65,536` KV slots at `7.0 GiB`. `cached_tokens` (`0 -> 2,160 -> ... -> 6,256` ON; `0` OFF) and `prefill_kv_computed_tokens` (`400` on T02--T10 ON) matched predictions on every turn, with 100% prompt/output SHA-256 match, `0.025`--`0.026 ms` median queue wait (`0.055 ms` max), and `0` preemptions.
  - Across the 3 restarts, Turn 10 prefill OFF was `82.49`, `82.66`, and `82.17 ms`. Turn 10 TTFT was `26.93`, `26.09`, and `26.42 ms` ON vs. `93.15`, `93.45`, and `92.57 ms` OFF (under 1 ms spread).
  - By Turn 10 (`6,656` tokens, `94.0%` cached), Cache ON cut median prefill 5.52x (`82.49 -> 14.94 ms`) and median TTFT 3.53x (`93.15 -> 26.42 ms`). Cold Turn 1 (`2,048` tokens, `0` cached) had minimal APC overhead (`24.60 ms` ON vs. `24.12 ms` OFF prefill).
  - Cache ON prefill still crept from `10.55 ms` (T03) to `14.94 ms` (T10) as those `400` new tokens attended over longer cached KV history. The non-prefill gap (`TTFT - prefill`) was far lower than on Colab L4 (`~34--35 ms`), but still rose from `~7.2`--`7.9 ms` at Turn 1 to `~10.7`--`11.5 ms` at Turn 10 on both arms from host-side HTTP and scheduling overhead on longer prompts.

## 2026-11-29

### 14:15 JST - Built 10-turn counting script and passed L4 dry run (8/8 checks)

- Built [scripts/run_ten_turn.py](scripts/run_ten_turn.py) to run one deterministic 10-turn Method A session (`2,048` start, `+512`/turn = `128` generated + `384` new tokens, reaching `6,656` prompt tokens on Turn 10) across counterbalanced `ON/OFF`, `OFF/ON`, `ON/OFF` repeats with fresh `vllm serve` restarts between arms.
- Reused the two-turn helpers by renaming `build_turn2_and_expected_cache` to `build_next_turn_and_expected_cache` in [scripts/run_two_turn.py](scripts/run_two_turn.py), adding full `Args:` / `Returns:` docstrings across both scripts, and passing `send_turn_fn` as a `Callable` so `--self-test` verifies all 10 turns locally on macOS with zero GPU cost.
- Ran a 1-repeat dry run (`20` requests) on Colab L4 (`7.0 GiB` KV cap -> `65,536` exact token slots on both arms). All 8 checks passed:
  - `cached_tokens` climbed token-for-token as predicted (`0 -> 2,160 -> 2,672 -> ... -> 6,256`) on `apc_on` and stayed `0` on `apc_off`, with 100% paired prompt SHA-256 and greedy output token-ID agreement and `0` preemptions.
  - `prefill_kv_computed_tokens` stayed flat at `400` (`16` uncached reply tail + `384` new tokens) across Turns 2--10 on `apc_on`, while `apc_off` climbed linearly to `6,656`.
  - By Turn 10 on L4, Cache ON cut prefill time 11.0x (`257.97 ms -> 23.53 ms`) and TTFT 4.7x (`294.97 ms -> 63.09 ms`).
  - Even with a flat `400` newly computed tokens on Turns 2--10, `apc_on` prefill time still crept up gently from `16.75 ms` (T02) to `23.53 ms` (T10), about `+0.85 ms` per turn, because those `400` new query tokens still attend over the growing cached KV history (`2,560 -> 6,656`).
- Tried to launch Colab A100-40GB for the 3-repeat (60-request) timed run, and both Standard and `--high-mem` A100 shapes returned `503 Service Unavailable`. Holding the published 60-request run until A100 capacity reopens so GPU classes stay unmixed.

## 2026-11-27

### 08:52 JST - Passed Method A two-turn check on Colab L4 (13/13 checks)

- Built [scripts/run_two_turn.py](scripts/run_two_turn.py) with a local `--self-test` mode so I could test the core mechanics (Method A prompt assembly, non-mutating broken-prefix copy, and Prometheus `/metrics` odometer deltas) on macOS before spending any GPU time.
- Caught two small Python bugs locally before touching the GPU. Assigning `mutated_ids = prompt_ids` without `.copy()` mutated the original warm prompt in place, and subtracting dicts with `collections.Counter` silently dropped zero-valued deltas like `preemptions = 0`.
- Ran the full two-turn check on Colab L4 with `vllm==0.34.0` and `7.0 GiB` KV budget (`65,536` exact token slots on both arms). All 13 checks passed ([results/two_turn_l4/summary.json](results/two_turn_l4/summary.json), [results.jsonl](results/two_turn_l4/results.jsonl), [vllm_apc_on.log](results/two_turn_l4/vllm_apc_on.log), [vllm_apc_off.log](results/two_turn_l4/vllm_apc_off.log)):
  - Streaming `return_token_ids=True` returned all 128 exact output token IDs (`M1`) cleanly, and both paired `prompt_sha256` and greedy `output_token_ids_sha256` matched 100% between APC ON and APC OFF.
  - On `turn2_warm` (2,560 prompt tokens) with APC ON, vLLM hit `2,160` cached tokens and computed exactly `400` new KV tokens (`prefill_kv_computed_tokens`), cutting prefill time 4.2x (`72.03 ms -> 16.97 ms`) and TTFT from `105.66 ms -> 51.82 ms`.
  - Queue wait stayed ~`0.03 ms` across all 6 requests, preemptions stayed `0`, and swapping token 0 snapped `turn2_broken` right back to Cache OFF speed (`70.17 ms` prefill, `105.91 ms` TTFT).
  - Across all 6 rows, `TTFT - prefill` stayed steady at ~`34--35 ms` (the fixed L4 floor for HTTP/SSE, scheduling, and decoding the first token).

## 2026-11-25

### 16:40 JST - Live `curl` tinker caught the `2,160` vs. `2,176` last-token cache boundary

- Booted Colab L4 interactively in tmux and poked `vllm==0.34.0` directly with raw `curl` calls before writing the two-turn harness. Also added `set -g mouse on` and `history-limit 50000` to [scripts/setup_colab.sh](scripts/setup_colab.sh) after noticing tmux scroll wasn't enabled.
- Verified `"return_token_ids": true` works natively on `/v1/completions`, and pulled the exact Prometheus `/metrics` names (`vllm:request_queue_time_seconds`, `vllm:request_prefill_time_seconds`, `vllm:request_prefill_kv_computed_tokens`, `vllm:prefix_cache_hits_total`, `vllm:num_preemptions_total`).
- Ran into an unexpected number on Turn 2 warm (`2,048` prompt + `128` generated + `384` suffix). I expected `2,176` cached tokens (`136` blocks of 16), and vLLM returned `2,160` (`135` blocks). Once I looked closer at how the decode loop stops, it made sense. On step 127, vLLM feeds `out_127`, samples `out_128`, hits `max_tokens=128`, and stops right away without running another forward pass on `out_128`. So only `2,048 + 127 = 2,175` tokens actually get KV vectors written, leaving Block 135 at `15/16` (1 token short of a full hashable block).
- Verified block-level chained hashing live on the same Turn 2 prompt. Mutating token 0 gave `cached_tokens = 0`, while leaving tokens `0..15` intact and mutating token 16 gave `cached_tokens = 16` (only Block 0 survived). Updated the expected-cache formula to `floor((prev_prompt + prev_out - 1) / 16) * 16`.

## 2026-11-23

### 21:36 JST - Automated Colab VM boot and tmux setup

- Put together [scripts/setup_colab.sh](scripts/setup_colab.sh) and [scripts/boot.sh](scripts/boot.sh) so bringing up a fresh GPU box is just one command (`./scripts/boot.sh L4 vllm-dev`).
- Colab VMs are ephemeral --- stopping a session wipes `/content` cleanly --- so manually reinstalling packages and re-tweaking my shell every single time would get old very quickly. `setup_colab.sh` uses `uv` to build `/content/vllm-venv` and install pinned `vllm==0.34.0` plus `httpx>=0.27` in about 45 seconds.
- Had the bootstrap script write `/root/.tmux.conf` automatically on every boot with `Ctrl-s` as the prefix key (my local setup already uses `Ctrl-a`) and 1-based window and pane numbering. I also added `stty -ixon` to `/root/.bashrc` so terminal flow control doesn't freeze the screen whenever I hit `Ctrl-s`.
- Ran into an annoying Colab SSH quirk while testing. Opening a second `colab ssh` tunnel at the same time fails with HTTP 429, so any multitasking on the remote VM has to live inside one `tmux` session over a single SSH connection.

### 21:13 JST - Smoke test passed on Colab L4

- Ran [scripts/smoke_vllm.py](scripts/smoke_vllm.py) on a Colab NVIDIA L4 (22.5 GiB) with `vllm==0.34.0`, `torch==2.14.0+cu132`, `transformers==5.22.2`, and `Qwen/Qwen3-0.6B` in BF16 (Hugging Face commit `c1899de289a04d12100db370d81485cdf75e47ca`, `--block-size 16`, `--max-model-len 16384`). These are strictly L4 sanity checks with 32 generated tokens per turn, not the final A100 timed runs.
- Good news on the capacity math. For this model, each token takes 114,688 bytes in the KV cache (the GPU memory holding saved attention keys and values from earlier tokens, from `2 x 28 layers x 8 KV heads x 128 head_dim x 2 bytes`). Passing `--kv-cache-memory-bytes 7516192768` (7.0 GiB) gave me 65,536 exact KV token slots (4,096 blocks of 16 tokens) in vLLM's startup log on both arms, matching the hand math down to the single token.
- Also confirmed the two plumbing details I didn't want to guess about. Enabling `--enable-prompt-tokens-details` on the server and `stream_options.include_usage=true` on requests makes vLLM return exact `cached_tokens` cleanly on every response, and greedy outputs (`temperature=0`, always picking the top token) matched identically between Automatic Prefix Caching (APC) ON and OFF across all three requests.
- Raw results are saved in [results/smoke_l4/smoke_summary.json](results/smoke_l4/smoke_summary.json), [vllm_apc_on.log](results/smoke_l4/vllm_apc_on.log), and [vllm_apc_off.log](results/smoke_l4/vllm_apc_off.log). Time to first token (TTFT, measured from client send to the first non-empty output chunk) did what it was supposed to do:
  - Turn 1 cold (2,048 prompt tokens, 32 output): 0 cached tokens on both arms, TTFT 82.47 ms (ON) vs. 81.57 ms (OFF).
  - Turn 2 warm (2,560 prompt tokens reusing Turn 1's 2,048-token prefix): 2,048 cached tokens (80.0%) with APC ON vs. 0 with APC OFF, TTFT 54.97 ms (ON) vs. 102.11 ms (OFF).
  - Turn 2 broken prefix (same 2,560 tokens with token 0 changed): 0 cached tokens on both arms, TTFT 102.77 ms (ON) vs. 103.27 ms (OFF).
- Startup overhead is worth keeping in mind for later scripts. On a brand-new VM, the first `vllm serve` boot took around 86 seconds (mostly downloading weights, `torch.compile`, and CUDA graph capture). Restarting `vllm serve` on the same VM was much faster at about 32 seconds because those compiled caches stayed warm.
- Minor flag gotcha caught via `vllm serve --help=all`. In `vllm==0.34.0`, the flag to disable prefix caching is `--disable-prefix-caching`, not `--no-enable-prefix-caching`.

### 21:01 JST - Set up the standalone workspace

- Split `who-ate-my-kv/` out into its own standalone workspace for the 16-session vLLM prefix-caching experiment, with `.gitignore` keeping local-only agent files and scratch logs out of public commits.
- Settled on Method A for multi-turn replay instead of stitching in pre-scripted assistant turns from a different model. Each next turn appends `Qwen3-0.6B`'s own greedy output tokens from the previous turn plus new user/tool tokens, which feels much cleaner and avoids weird tokenizer boundary drift.
