"""Multi-turn Method A prefix-caching counting check on production vLLM 0.34.0.

I run one deterministic 10-turn conversation (starting at 2,048 prompt tokens
and growing +512 tokens/turn: 128 generated tokens M_t plus 384 new user/tool
tokens, reaching 6,656 prompt tokens on Turn 10) across rotated Cache ON and
Cache OFF repeats with fresh vLLM restarts between every arm.

Local unit checks (no GPU needed):
    python3 scripts/run_ten_turn.py --self-test

Colab L4 dry run (1 repeat = 20 requests):
    /content/vllm-venv/bin/python /content/run_ten_turn.py --repeats 1

Colab A100-40GB full run (3 repeats = 60 requests, 7,680 output tokens):
    /content/vllm-venv/bin/python /content/run_ten_turn.py --repeats 3
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
from collections.abc import Callable
from pathlib import Path

# adding script directory to sys.path so imports work from repo root or /content
sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_two_turn import (  # noqa: E402
    BLOCK_SIZE,
    KV_BYTES,
    MAX_NEW_TOKENS,
    MODEL_ID,
    MODEL_REV,
    TURN1_PROMPT_LEN,
    TURN_SUFFIX_LEN,
    build_next_turn_and_expected_cache,
    build_token_ids,
    parse_kv_lines,
    start_vllm,
    stop_vllm,
    stream_completion,
)

DEFAULT_TURNS = 10
DEFAULT_REPEATS = 3
DEFAULT_OUT_DIR = Path(os.environ.get("OUT_DIR", "/content/ten_turn_results"))


def build_rotated_arm_schedule(repeats: int) -> list[tuple[int, str, bool]]:
    """Build a counterbalanced Cache ON / Cache OFF run schedule across repeats.

    Each repeat runs both arms on the same VM allocation with a fresh vLLM
    restart before every arm. I alternate order (ON/OFF on odd repeats, OFF/ON
    on even repeats) so slow time or thermal drift cancels across arms instead
    of always favoring whichever arm ran first.

    Args:
        repeats: Number of paired ON/OFF repeats to run.

    Returns:
        Ordered list of `(repeat_idx, arm_name, enable_prefix_caching)` tuples.
    """
    rotated_list: list[tuple[int, str, bool]] = []
    for i in range(1, repeats + 1):
        # flipping ON/OFF order on even repeats to counterbalance time-order drift
        is_index_odd = i % 2 == 1
        rotated_list.append((i, "apc_on" if is_index_odd else "apc_off", is_index_odd))
        rotated_list.append(
            (i, "apc_off" if is_index_odd else "apc_on", not is_index_odd)
        )
    return rotated_list


def run_multi_turn_session(
    turn1_ids: list[int],
    turn_suffixes: list[list[int]],
    prefix_caching: bool,
    send_turn_fn: Callable[[list[int]], dict],
    block_size: int = BLOCK_SIZE,
) -> list[dict]:
    """Run one growing Method A session across `1 + len(turn_suffixes)` turns.

    I pass `send_turn_fn` in as a `Callable` (dependency injection) so the exact
    same 10-turn accounting loop runs locally with a fake sender on macOS and
    against live `vllm serve` on a cloud GPU.

    Args:
        turn1_ids: Turn 1 prompt token IDs (length 2,048).
        turn_suffixes: List of new user/tool token suffixes (each length 384) for Turns 2..N.
        prefix_caching: True for Cache ON, False for Cache OFF.
        send_turn_fn: Callable taking prompt_ids -> turn result dict (including
            `output_token_ids`, `cached_tokens`, `ttft_ms`, and `metrics_delta`).
        block_size: KV cache block size in tokens (16).

    Returns:
        List of per-turn result dicts (without the raw `output_token_ids` array).
    """
    total_turns: int = 1 + len(turn_suffixes)
    rows: list[dict] = []
    prev_prompt_ids: list[int] = []
    prev_output_ids: list[int] = []

    for i in range(1, total_turns + 1):
        if i < 2:
            result = send_turn_fn(turn1_ids)
            prev_prompt_ids = turn1_ids

            # grabbing the generated token IDs while dropping the raw list from JSONL
            prev_output_ids = result.pop("output_token_ids")

            result.update(
                {
                    "turn": i,
                    "expected_cached_tokens": 0,
                    "expected_prefill_kv_tokens": len(turn1_ids),
                }
            )

            rows.append(result)

        else:
            # chaining previous prompt + previous model output + new turn suffix
            turn_prompt_ids, max_cacheable = build_next_turn_and_expected_cache(
                prev_prompt_ids, prev_output_ids, turn_suffixes[i - 2], block_size
            )
            expected_cached = max_cacheable if prefix_caching else 0
            result = send_turn_fn(turn_prompt_ids)
            prev_prompt_ids = turn_prompt_ids
            # popping output_token_ids so JSONL keeps hashes without 128 raw ints per row
            prev_output_ids = result.pop("output_token_ids")
            result.update(
                {
                    "turn": i,
                    "expected_cached_tokens": expected_cached,
                    # subtracting expected_cached to isolate uncached prompt tokens computed in prefill
                    "expected_prefill_kv_tokens": len(turn_prompt_ids)
                    - expected_cached,
                }
            )

            rows.append(result)

    return rows


def run_self_test() -> None:
    """Run fast local unit checks without a GPU for schedule and multi-turn accounting."""
    print("[self-test] Checking build_rotated_arm_schedule...")
    sched3 = build_rotated_arm_schedule(3)
    assert sched3 == [
        (1, "apc_on", True),
        (1, "apc_off", False),
        (2, "apc_off", False),
        (2, "apc_on", True),
        (3, "apc_on", True),
        (3, "apc_off", False),
    ], f"Unexpected schedule for repeats=3: {sched3}"
    sched1 = build_rotated_arm_schedule(1)
    assert sched1 == [(1, "apc_on", True), (1, "apc_off", False)], sched1
    print("  PASS")

    print("[self-test] Checking run_multi_turn_session...")
    t1 = list(range(1000, 1000 + 2048))
    suffixes = [list(range(10000 + i * 500, 10000 + i * 500 + 384)) for i in range(9)]

    def fake_send(prompt_ids: list[int]) -> dict:
        out_ids = list(range(50000, 50000 + 128))
        return {
            "prompt_len_sent": len(prompt_ids),
            "prompt_sha256": f"fake_{len(prompt_ids)}",
            "cached_tokens": 0,
            "completion_tokens": 128,
            "output_token_ids": out_ids,
            "output_token_ids_len": 128,
            "output_token_ids_sha256": "fake_out",
            "ttft_ms": 10.0,
            "total_ms": 100.0,
        }

    on_rows = run_multi_turn_session(
        t1, suffixes, prefix_caching=True, send_turn_fn=fake_send
    )
    assert len(on_rows) == 10, f"Expected 10 rows, got {len(on_rows)}"
    assert "output_token_ids" not in on_rows[0], (
        "Drop raw output_token_ids from JSONL rows"
    )
    assert [r["turn"] for r in on_rows] == list(range(1, 11))
    assert [r["prompt_len_sent"] for r in on_rows] == [
        2048 + 512 * i for i in range(10)
    ]
    assert [r["expected_cached_tokens"] for r in on_rows] == [
        0,
        2160,
        2672,
        3184,
        3696,
        4208,
        4720,
        5232,
        5744,
        6256,
    ], [r["expected_cached_tokens"] for r in on_rows]
    assert [r["expected_prefill_kv_tokens"] for r in on_rows] == [2048] + [400] * 9, [
        r["expected_prefill_kv_tokens"] for r in on_rows
    ]

    off_rows = run_multi_turn_session(
        t1, suffixes, prefix_caching=False, send_turn_fn=fake_send
    )
    assert len(off_rows) == 10
    assert all(r["expected_cached_tokens"] == 0 for r in off_rows)
    assert [r["expected_prefill_kv_tokens"] for r in off_rows] == [
        2048 + 512 * i for i in range(10)
    ]
    print("  PASS")

    print("\nAll local self-tests passed.")


def run_experiment(repeats: int, turns: int, out_dir: Path) -> None:
    """Run rotated multi-turn Cache ON/OFF repeats against fresh vLLM instances and save logs.

    Args:
        repeats: Number of paired ON/OFF repeats (3 repeats x 2 arms x 10 turns = 60 requests).
        turns: Number of turns in the growing conversation (default 10).
        out_dir: Directory where `results.jsonl`, `ten_turn_summary.json`, and vLLM logs are saved.
    """
    from transformers import AutoTokenizer

    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"[ten-turn] Loading tokenizer {MODEL_ID}@{MODEL_REV[:8]}...")
    tok = AutoTokenizer.from_pretrained(MODEL_ID, revision=MODEL_REV)

    warmup_ids = build_token_ids(tok, "unrelated_warmup_beta", 256)
    turn1_ids = build_token_ids(tok, "ten_turn_session_turn_1_code", TURN1_PROMPT_LEN)
    turn_suffixes = [
        build_token_ids(tok, f"ten_turn_session_turn_{t}_tool_output", TURN_SUFFIX_LEN)
        for t in range(2, turns + 1)
    ]

    schedule = build_rotated_arm_schedule(repeats)
    all_rows: list[dict] = []
    by_key: dict[tuple[int, str, int], dict] = {}
    kv_slot_lines: dict[str, list[str]] = {}

    for rep_idx, arm_name, pc_flag in schedule:
        log_path = out_dir / f"vllm_r{rep_idx}_{arm_name}.log"
        print(
            f"\n[ten-turn] Repeat {rep_idx}/{repeats} | Starting vLLM ({arm_name})..."
        )
        proc = start_vllm(pc_flag, log_path)
        try:
            kv_lines = [
                ln
                for ln in parse_kv_lines(log_path)
                if any(
                    k in ln.lower()
                    for k in ["gpu kv", "maximum concurrency", "reserved"]
                )
            ]
            kv_slot_lines[f"r{rep_idx}_{arm_name}"] = kv_lines
            for ln in kv_lines:
                print("  ", ln)

            # running a disjoint warmup request and discarding it from JSONL
            _ = stream_completion(warmup_ids, max_tokens=16, return_token_ids=False)

            def send_turn(prompt_ids: list[int]) -> dict:
                rec = stream_completion(
                    prompt_ids, max_tokens=MAX_NEW_TOKENS, return_token_ids=True
                )
                if rec["output_token_ids_len"] != MAX_NEW_TOKENS:
                    raise RuntimeError(
                        f"Expected {MAX_NEW_TOKENS} output token IDs, got {rec['output_token_ids_len']}"
                    )
                return rec

            session_rows = run_multi_turn_session(
                turn1_ids,
                turn_suffixes,
                prefix_caching=pc_flag,
                send_turn_fn=send_turn,
                block_size=BLOCK_SIZE,
            )

            for row in session_rows:
                full_row = {
                    "repeat": rep_idx,
                    "arm": arm_name,
                    "prefix_caching": pc_flag,
                    **row,
                }
                all_rows.append(full_row)
                by_key[(rep_idx, arm_name, full_row["turn"])] = full_row
                md = full_row["metrics_delta"]
                print(
                    f"  r{rep_idx} {arm_name:7s} T{full_row['turn']:02d} "
                    f"| prompt={full_row['prompt_len_sent']:4d} "
                    f"| cached={str(full_row['cached_tokens']):>4s} (exp {full_row['expected_cached_tokens']:4d}) "
                    f"| kv_comp={int(md['prefill_kv_computed_tokens']):4d} "
                    f"| prefill={md['prefill_time_ms']:6.2f} ms "
                    f"| ttft={full_row['ttft_ms']:6.2f} ms"
                )
        finally:
            stop_vllm(proc)

    # verifying paired ON/OFF prompt SHA-256 and greedy output token-ID agreement
    paired_prompt_ok = True
    paired_greedy_ok = True
    for rep_idx in range(1, repeats + 1):
        for t in range(1, turns + 1):
            on_r = by_key[(rep_idx, "apc_on", t)]
            off_r = by_key[(rep_idx, "apc_off", t)]
            p_ok = on_r["prompt_sha256"] == off_r["prompt_sha256"]
            g_ok = on_r["output_token_ids_sha256"] == off_r["output_token_ids_sha256"]
            on_r["greedy_match_vs_off"] = g_ok
            off_r["greedy_match_vs_off"] = g_ok
            paired_prompt_ok = paired_prompt_ok and p_ok
            paired_greedy_ok = paired_greedy_ok and g_ok

    expected_total_reqs = repeats * 2 * turns
    checks = {
        "total_requests_match": len(all_rows) == expected_total_reqs,
        "all_completion_tokens_128": all(
            r["completion_tokens"] == MAX_NEW_TOKENS
            and r["output_token_ids_len"] == MAX_NEW_TOKENS
            for r in all_rows
        ),
        "no_missing_cached_tokens": all(
            r["cached_tokens"] is not None for r in all_rows
        ),
        "all_cached_tokens_match_expected": all(
            r["cached_tokens"] == r["expected_cached_tokens"] for r in all_rows
        ),
        "all_prefill_kv_computed_match_expected": all(
            int(round(r["metrics_delta"]["prefill_kv_computed_tokens"]))
            == r["expected_prefill_kv_tokens"]
            for r in all_rows
        ),
        "paired_prompt_sha256_match": paired_prompt_ok,
        "paired_greedy_ids_match": paired_greedy_ok,
        "zero_preemptions": all(
            r["metrics_delta"]["preemptions"] == 0 for r in all_rows
        ),
    }

    # computing per-turn medians across repeats for prefill time and TTFT
    turn_summary = []
    for t in range(1, turns + 1):
        on_ts = [by_key[(r, "apc_on", t)] for r in range(1, repeats + 1)]
        off_ts = [by_key[(r, "apc_off", t)] for r in range(1, repeats + 1)]
        turn_summary.append(
            {
                "turn": t,
                "prompt_tokens": on_ts[0]["prompt_len_sent"],
                "on_cached_tokens": on_ts[0]["cached_tokens"],
                "on_median_prefill_ms": round(
                    statistics.median(
                        x["metrics_delta"]["prefill_time_ms"] for x in on_ts
                    ),
                    2,
                ),
                "off_median_prefill_ms": round(
                    statistics.median(
                        x["metrics_delta"]["prefill_time_ms"] for x in off_ts
                    ),
                    2,
                ),
                "on_median_ttft_ms": round(
                    statistics.median(x["ttft_ms"] for x in on_ts), 2
                ),
                "off_median_ttft_ms": round(
                    statistics.median(x["ttft_ms"] for x in off_ts), 2
                ),
            }
        )

    jsonl_path = out_dir / "results.jsonl"
    with open(jsonl_path, "w", encoding="utf-8") as f:
        for row in all_rows:
            f.write(json.dumps(row) + "\n")

    summary_path = out_dir / "ten_turn_summary.json"
    summary_path.write_text(
        json.dumps(
            {
                "model": MODEL_ID,
                "revision": MODEL_REV,
                "kv_bytes": KV_BYTES,
                "block_size": BLOCK_SIZE,
                "repeats": repeats,
                "turns": turns,
                "total_requests": len(all_rows),
                "total_output_tokens": sum(r["completion_tokens"] for r in all_rows),
                "schedule": schedule,
                "kv_slot_lines": kv_slot_lines,
                "checks": checks,
                "all_passed": all(checks.values()),
                "per_turn_medians": turn_summary,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    print("\n[ten-turn] Per-turn medians across repeats:")
    for row in turn_summary:
        print(
            f"  T{row['turn']:02d} ({row['prompt_tokens']:4d} tok, ON cached={row['on_cached_tokens']:4d}) "
            f"| prefill ON={row['on_median_prefill_ms']:6.2f} ms vs OFF={row['off_median_prefill_ms']:6.2f} ms "
            f"| TTFT ON={row['on_median_ttft_ms']:6.2f} ms vs OFF={row['off_median_ttft_ms']:6.2f} ms"
        )

    print("\n[ten-turn] Verification checks:")
    for k, v in checks.items():
        print(f"  {'PASS' if v else 'FAIL'} | {k}")
    print(f"[ten-turn] Saved {jsonl_path} ({len(all_rows)} rows) and {summary_path}")
    if not all(checks.values()):
        sys.exit(1)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Multi-turn Method A prefix-caching counting check"
    )
    parser.add_argument(
        "--self-test", action="store_true", help="Run local unit checks without a GPU"
    )
    parser.add_argument(
        "--repeats",
        type=int,
        default=DEFAULT_REPEATS,
        help="Number of ON/OFF repeat pairs",
    )
    parser.add_argument(
        "--turns", type=int, default=DEFAULT_TURNS, help="Number of turns per session"
    )
    parser.add_argument(
        "--out-dir", type=Path, default=DEFAULT_OUT_DIR, help="Output directory"
    )
    args = parser.parse_args()
    if args.self_test:
        run_self_test()
    else:
        run_experiment(args.repeats, args.turns, args.out_dir)


if __name__ == "__main__":
    main()
