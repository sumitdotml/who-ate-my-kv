# Multi-Chat Prefix Caching Protocol

Setup and predictions for the 16-chat prefix-caching run, written down before running the concurrent GPU sweep.

---

## 1. Questions

When 16 separate 10-turn chats grow at the same time on one `NVIDIA A100-SXM4-40GB` with a fixed KV-cache memory limit in `vllm==0.34.0`, I want to answer three questions.

1. Can I predict which round first loses saved chat history just by counting KV token slots?
   (In other words, checking whether simple memory math tells me ahead of time when the cache fills up and starts evicting cached blocks from the longest-idle chats.)
2. Once KV memory runs out, does cache reuse drop as a sharp cliff or as a gradual slide?
   (In other words, checking whether returning chats drop to zero cached tokens all at once, or lose only part of their saved history at first.)
3. After KV memory fills up, how much of the Cache ON time-to-first-token (TTFT) speedup disappears, and how much of the slowdown comes from queue wait vs recomputing evicted blocks?
   (In other words, checking how much slower Cache ON gets once eviction starts, and splitting that delay into time spent waiting before prefill starts vs extra GPU work to rebuild KV blocks that vLLM freed to make room for other chats. The prompt text did not change, its saved KV tensors were just thrown out and have to be computed again.)

---

## 2. Hardware and setup

- GPU and setup. One `NVIDIA A100-SXM4-40GB` on Modal, with the client and `vllm serve` on the same machine over `localhost`.
- Software versions. `vllm==0.34.0`, `torch==2.14.0+cu130`, `CUDA 13.0`, and `transformers==5.22.2` (matching `results/ten_turn_a100_r3/env_manifest.json`).
- Model and limits. `Qwen/Qwen3-0.6B` pinned at `c1899de289a04d12100db370d81485cdf75e47ca` in BF16, 16-token KV blocks (`block_size=16`), and a 16,384-token context limit (`max_model_len=16384`).
- Frozen prompts. `prompts/16_chats_10_turns.json` holds 16 separate chats of 10 turns each. Turn 1 starts at 2,048 tokens, each follow-up adds 384 new tokens on Turns 2--10, and every reply uses greedy decoding (`temperature=0.0`) with an exact 128-token output (`max_tokens=128`, `ignore_eos=True`).
- Verified KV memory limits (read directly from live A100-40GB startup logs). Tight `7.0 GiB` (`--kv-cache-memory-bytes 7516192768`) gives 65,536 token slots (4.00x at 16,384, minus 1 reserved null block so 65,520 slots are usable). Roomy `14.0 GiB` (`--kv-cache-memory-bytes 15032385536`) gives 131,072 token slots (8.00x at 16,384).

---

## 3. My plan to structure the 16-chat runs

All 16 chats run one round at a time. Every chat finishes Turn `t` before any chat starts Turn `t+1`, and at most 4 requests run at the same time (`max_in_flight=4`). Each turn adds 512 tokens to a chat (the 128-token model reply plus 384 new user tokens) and reaches 6,656 prompt tokens by Turn 10.

Only the user prompts (Turn 1 and the 384-token follow-ups) are frozen in JSON. Each turn feeds back the live 128-token greedy reply that this server run just generated, because vLLM automatically writes KV blocks for its live output tokens during decode. Greedy decoding (`temperature=0.0`) usually reproduces the exact same tokens, though different batch sizes under concurrency can cause small `bfloat16` rounding differences that flip a near-tie token. If I pasted in pre-recorded replies instead, one flipped token would mismatch the KV blocks just written to GPU memory and cause a fake cache miss.

<details>
<summary>Why greedy decoding can still flip a token under concurrency</summary>

> ty neon for this <3

In `Qwen3-0.6B`, take one MLP matrix multiply `X @ W` where `W` has shape `(1024, 3072)`. Each output number is the sum of 1,024 products.

- With 1 chat running, `X` has shape `(1, 1024)` and produces `(1, 3072)`.
- With 4 chats batched together, `X` has shape `(4, 1024)` and produces `(4, 3072)`.

Different batch shapes make the GPU pick different cuBLAS matrix-multiply kernels that add those same 1,024 products in a different order. In exact math, `(a + b) + c` equals `a + (b + c)`. In `bfloat16` (only 7 mantissa bits), changing the addition order can nudge a number by one rounding step. Across 28 layers and the final vocabulary projection `(1, 1024) @ (1024, 151936)`, that tiny nudge can swap two nearly tied top scores and flip the chosen token.

Three other things in vLLM can cause the same kind of small rounding shift.

- Mixed prefill and decode batches (chunked prefill) pack 1 decode token alongside hundreds of prefill tokens from another chat, so `X` becomes `(401, 1024)` and uses yet another kernel.
- Attention tiling splits FlashAttention work differently depending on sequence length and whether KV blocks were reused or freshly prefilled, so partial softmax sums get merged in a different order.
- Different GPU models, CUDA versions, or multi-GPU reductions (tensor parallelism) can also change addition order.

</details>

I run two paired comparisons (Tight and Roomy) across 3 repeats on the same container, plus one forced-miss sanity check. Each comparison has two branches (arms), Cache ON and Cache OFF. I restart `vllm serve` from scratch before every branch so no cached blocks leak between runs, and I flip the order across repeats (`ON/OFF`, `OFF/ON`, `ON/OFF`) so slow machine drift cancels out instead of favoring whichever branch ran first.

- Tight `7.0 GiB` (Cache ON vs Cache OFF) is the main crowded run where 16 growing chats outgrow the KV pool.
- Roomy `14.0 GiB` (Cache ON vs Cache OFF) runs the exact same 16 chats with enough KV memory to hold every turn. If cache reuse stays high through Turn 10 on Roomy and drops on Tight, I know the drop came from running out of KV memory rather than a bug in how turns are chained together.
- Forced-miss control (Tight `7.0 GiB` with `--enable-prefix-caching` kept on) deliberately mutates token 0 on every returning turn (Turns 2--10) to a never-used normal token ID (`16 chats x 9 returning turns = 144` unique IDs `2000..2143` in `prompts/16_chats_10_turns.json`). Reusing the same swapped token ID on Turn 2 and Turn 3 would let Turn 3 hit Turn 2's broken prefix, so each returning turn gets its own unique token 0 to break Block 0 and guarantee zero cache hits. If `--enable-prefix-caching` gave any speedup without real KV block reuse, it would show up here.

---

## 4. What I calculated and predicted before running

After Turn `t` (starting at `t = 1`), one chat has `2,048 + 512 * (t - 1) + 128` total tokens. In `vllm==0.34.0`, the very last generated token of Turn `t` never gets fed back into the model as input during generation, so the final 16-token block stays uncached until Turn `t+1`. That leaves `2,160` reusable cached tokens per chat after Round 1, and each round adds `512` more.

| Round finished | Prompt len | Reusable per chat | 16-chat reusable total | Tight `7.0 GiB` (65,536) | Roomy `14.0 GiB` (131,072) |
| -------------- | ---------- | ----------------- | ---------------------- | ------------------------ | -------------------------- |
| Round 1        | 2,048      | 2,160             | 34,560                 | 0.527x                   | 0.264x                     |
| Round 4        | 3,584      | 3,696             | 59,136                 | 0.902x                   | 0.451x                     |
| Round 5        | 4,096      | 4,208             | 67,328                 | 1.027x                   | 0.514x                     |
| Round 6        | 4,608      | 4,720             | 75,520                 | 1.152x                   | 0.576x                     |
| Round 10       | 6,656      | 6,768             | 108,288                | 1.652x                   | 0.826x                     |

### When does cache loss start?

Saved history fits inside Tight `7.0 GiB` through Round 4 (59,136 slots, 0.902x of the 65,536-slot pool) and overflows during Round 5 (67,328 slots, 1.027x). That makes Round 6 the first turn guaranteed to lose saved history on Tight `7.0 GiB`. Roomy `14.0 GiB` peaks at 108,288 reusable tokens after Round 10 (108,352 slots when counting 4 active requests at the end of Round 10), so it should hold all 16 chats through Turn 10 with zero evictions.

### How does cache reuse drop?

Once KV memory fills up, vLLM uses LRU eviction (least recently used), which targets the chats that have sat idle the longest first. Inside a targeted chat, it frees blocks backward from the tail toward the start (highest block index down to Block 0). Because prefix matching starts at Block 0 and stops at the first missing block, trimming tail blocks should shrink a chat's `cached_tokens` bit by bit at first, then drop that chat to zero reuse once eviction reaches Block 0.

### What happens to the TTFT speedup?

In my single-chat baseline (`results/ten_turn_a100_r3/`), Cache ON made Turn 10 TTFT 3.53x faster (26.42 ms vs 93.15 ms) and prefill 5.52x faster (14.94 ms vs 82.49 ms). With 4 chats in flight on Tight `7.0 GiB`, once evictions force the GPU to re-read dropped history after Round 5, I expect both prefill time and queue wait to climb and erase most of that TTFT speedup.

---

## 5. vLLM flags and numbers I will watch

### Server startup flags

- `--kv-cache-memory-bytes` locks the exact KV cache size (`7.0 GiB` or `14.0 GiB`).
- `--enable-prefix-caching` or `--disable-prefix-caching` turns prefix caching ON or OFF for that branch.
- `--enable-prompt-tokens-details` makes vLLM return `cached_tokens` on every response.
- `--enable-per-request-metrics` makes vLLM attach server-side queue wait and TTFT directly to each response.

### Saved for every request (JSONL)

Every request hits streaming `/v1/completions` (`stream=true`, `stream_options.include_usage=true`, `return_token_ids=true`) and saves one JSON line with three groups of fields.

- Identity and text checks (`session_id`, `turn`, `arm`, `repeat`, `budget`, `prompt_len_sent`, `prompt_sha256`, `output_token_ids_sha256`, `completion_tokens`, `finish_reason`).
- Cache reuse (`cached_tokens`, where `null` stays distinct from `0` so a missing field never looks like a cache miss).
- Timings from the client (`ttft_ms`, `total_ms`) and from the server (`time_to_first_token_ms`, which in `vllm==0.34.0` starts when the request is scheduled and therefore already excludes queue wait, plus `queue_time_ms` for arrival-to-schedule wait, `generation_time_ms`, `mean_itl_ms`, and `tokens_per_second`).

### Saved after every round (`/metrics` snapshots)

Before and after each round, the script snapshots vLLM's `/metrics` endpoint and takes the difference for four counters.

- `vllm:num_preemptions_total` counts how often vLLM paused a running request to free GPU memory.
- `vllm:request_prefill_kv_computed_tokens_sum` counts how many tokens the GPU actually computed during prefill.
- `vllm:prefix_cache_hits_total` and `vllm:prefix_cache_queries_total` track overall cache hit ratio across the round.

---

## 6. To check that every run is valid

Before trusting the timing results from any run, I shall check five things.

- Every server startup log confirms the exact KV cache size we asked for (65,536 token slots on Tight `7.0 GiB` and 131,072 token slots on Roomy `14.0 GiB`).
- Every request outputs exactly 128 tokens (`completion_tokens == 128` and `finish_reason == "length"`).
- On Roomy `14.0 GiB`, vLLM never has to pause a running request to free memory (`vllm:num_preemptions_total == 0`), and every turn through Turn 10 keeps all expected cached blocks from previous turns. On Tight `7.0 GiB`, if memory pressure ever forces vLLM to pause a running request, the runner logs that count per round and I will show it alongside the cache-drop results in my final writeup blog (famous last words) so paused requests never get confused with idle cache eviction.
- Forced-miss Cache ON logs `cached_tokens == 0` on every returning turn from Turn 2 through Turn 10.
- A short check at the end of the run compares `prompt_sha256` and `output_token_ids_sha256` for the same chat and turn across repeats and between Cache ON and Cache OFF. If `bfloat16` batching ever flips an output token, the hash mismatch prints out which chat and turn diverged before I compare timings.

<details>
<summary>Difference between idle cache eviction and preemption</summary>

> ty neon again for this <3

During any round, up to 4 chats run actively on the GPU while the other 12 chats sit idle between turns.

- Idle cache eviction frees saved KV blocks from finished, idle chats waiting between turns. Nobody currently running gets interrupted, and the evicted chat only notices the loss when its next turn arrives. This is the normal behavior I expect on Tight `7.0 GiB` after Round 5.
- Preemption (`vllm:num_preemptions_total`) happens only if active requests lock up all KV blocks with zero idle blocks left to free. vLLM pauses an active request mid-reply, frees its KV blocks so the other active chats can finish, keeps its token IDs in CPU memory (the current prompt, which already holds all previous turns, plus every token generated so far on this turn), and later re-prefills that entire sequence from token 0 before finishing the reply.

In Tight `7.0 GiB` (65,536 slots), 4 active Turn 10 requests only need `4 x 6,784 = 27,136` slots (41% of the cache), so preemptions should stay at 0 even under Tight contention.

</details>
