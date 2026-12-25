"""Summarize multi-chat A100-40GB results and generate figures.

Reads ``results.jsonl``, ``summary.json``, and ``env_manifest.json`` from a
completed run directory, prints round-by-round medians across fresh runs, the
``session_04`` Turn 6 traced request, and per-repeat Turn 10 medians, and
writes the figures to ``<run_dir>/figures/``.

.. note::
    Generated with Gemini Neon (high thinking) to quickly summarize the
    collected A100-40GB results.

Examples::

    $ uv run python -m scripts.analyze_results
    $ uv run python -m scripts.analyze_results --run-dir results/multi_chat_a100_40gb_r3
"""

import argparse
import json
import statistics
from pathlib import Path

from scripts.draw_figures import draw_figures

DEFAULT_RUN_DIR = Path("results/multi_chat_a100_40gb_r3")


def load_run(run_dir: Path) -> tuple[list[dict], dict, dict]:
    """Load raw JSONL request rows, verification summary, and environment manifest.

    Args:
        run_dir (Path): directory containing ``results.jsonl``, ``summary.json``,
            and ``env_manifest.json``.

    Returns:
        Tuple ``(request_results, summary, env_manifest)``, with each request
        row tagged with its 1-based ``_line_no`` in ``results.jsonl``.
    """
    request_results = []
    for line_no, line in enumerate((run_dir / "results.jsonl").read_text(encoding="utf-8").splitlines(), start=1):
        row = json.loads(line)
        row["_line_no"] = line_no
        request_results.append(row)
    summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
    env_manifest = json.loads((run_dir / "env_manifest.json").read_text(encoding="utf-8"))
    return request_results, summary, env_manifest


def round_medians(request_results: list[dict], budget: str, arm: str) -> list[dict]:
    """Compute per-round medians and spreads across all chats and fresh runs.

    Args:
        request_results (list[dict]): per-request rows from ``results.jsonl``.
        budget (str): KV cache budget label, ``"tight"`` or ``"roomy"``.
        arm (str): run setting label, ``"apc_on"``, ``"apc_off"``, or
            ``"forced_miss"``.

    Returns:
        List of 10 dicts, one per round (Turns 1 to 10).
    """
    rows = []
    for turn in range(1, 11):
        sub = [r for r in request_results if r["budget"] == budget and r["arm"] == arm and r["turn"] == turn]
        cached = [r["cached_tokens"] for r in sub]
        cli_ttft = [r["ttft_ms"] for r in sub]
        srv_ttft = [r["time_to_first_token_ms"] for r in sub]
        queue_ms = [r["queue_time_ms"] for r in sub]
        rows.append(
            {
                "turn": turn,
                "prompt_len": sub[0]["prompt_len_sent"],
                "n": len(sub),
                "cached_min": min(cached),
                "cached_med": statistics.median(cached),
                "cached_max": max(cached),
                "cli_ttft_med": statistics.median(cli_ttft),
                "srv_ttft_med": statistics.median(srv_ttft),
                "queue_med": statistics.median(queue_ms),
                "queue_max": max(queue_ms),
            }
        )
    return rows


def print_summary_tables(request_results: list[dict], summary: dict, env_manifest: dict) -> None:
    """Print round medians, the ``session_04`` Turn 6 rows, and per-repeat Turn 10 checks.

    Args:
        request_results (list[dict]): per-request rows from ``results.jsonl``.
        summary (dict): parsed ``summary.json`` holding ``verification`` results.
        env_manifest (dict): parsed ``env_manifest.json`` holding GPU and library versions.
    """
    print(f"GPU: {env_manifest['nvidia_smi']} | vLLM {env_manifest['vllm']} | torch {env_manifest['torch']}")
    print(f"Total requests: {len(request_results)} | Valid groups: {[k for k, v in summary['verification'].items() if v['is_valid']]}")

    tight_on = round_medians(request_results, "tight", "apc_on")
    tight_off = round_medians(request_results, "tight", "apc_off")
    roomy_on = round_medians(request_results, "roomy", "apc_on")
    forced = round_medians(request_results, "tight", "forced_miss")

    print("\n=== Round-by-round medians across 3 repeats (48 reqs/round; forced_miss = 16 reqs/round) ===")
    print("Rd | Prompt | RoomyON cached / srv / cli | TightON cached / srv / cli / qMax | TightOFF srv / cli / qMax | ForcedMiss srv")
    for r_on, t_on, t_off, f_m in zip(roomy_on, tight_on, tight_off, forced, strict=True):
        tight_range = f"{int(t_on['cached_med']):4d} ({t_on['cached_min']:4d}-{t_on['cached_max']:4d})"
        print(
            f"R{r_on['turn']:02d} | {r_on['prompt_len']:6d} | "
            f"{int(r_on['cached_med']):4d} / {r_on['srv_ttft_med']:5.1f} / {r_on['cli_ttft_med']:5.1f} | "
            f"{tight_range} / {t_on['srv_ttft_med']:5.1f} / {t_on['cli_ttft_med']:5.1f} / {t_on['queue_max']:5.1f} | "
            f"{t_off['srv_ttft_med']:5.1f} / {t_off['cli_ttft_med']:5.1f} / {t_off['queue_max']:5.1f} | "
            f"{f_m['srv_ttft_med']:5.1f}"
        )

    print("\n=== Hero traced returning request: session_04, Turn 6 (Repeat 1 raw JSONL rows) ===")
    for budget, arm, turn in [
        ("roomy", "apc_on", 6),
        ("tight", "apc_on", 5),
        ("tight", "apc_on", 6),
        ("tight", "apc_off", 6),
        ("tight", "apc_on", 7),
    ]:
        row = next(
            r
            for r in request_results
            if r["session_id"] == "session_04" and r["budget"] == budget and r["repeat"] == 1 and r["arm"] == arm and r["turn"] == turn
        )
        print(
            f"  L{row['_line_no']:4d} | {budget:5s} {arm:7s} T{turn} | cached={row['cached_tokens']:4d}/{row['expected_cached_tokens']:4d} "
            f"| srv={row['time_to_first_token_ms']:5.2f}ms | q={row['queue_time_ms']:5.2f}ms | cli={row['ttft_ms']:6.2f}ms"
        )

    print("\n=== Per-repeat Turn 10 medians (ms) ===")
    for budget, arm in [("roomy", "apc_on"), ("roomy", "apc_off"), ("tight", "apc_on"), ("tight", "apc_off")]:
        rep_srvs = []
        rep_clis = []
        for rep in (1, 2, 3):
            sub = [r for r in request_results if r["budget"] == budget and r["arm"] == arm and r["repeat"] == rep and r["turn"] == 10]
            rep_srvs.append(round(statistics.median(r["time_to_first_token_ms"] for r in sub), 2))
            rep_clis.append(round(statistics.median(r["ttft_ms"] for r in sub), 2))
        print(f"  {budget:5s} {arm:7s} | server TTFT by repeat: {rep_srvs} | client TTFT by repeat: {rep_clis}")


def main() -> None:
    """Parse CLI arguments, print summary tables, and write the figures."""
    parser = argparse.ArgumentParser(description="Analyze multi-chat A100-40GB results and generate plots.")
    parser.add_argument("--run-dir", type=Path, default=DEFAULT_RUN_DIR, help="Path to downloaded multi-chat run folder.")
    args = parser.parse_args()

    request_results, summary, env_manifest = load_run(args.run_dir)
    print_summary_tables(request_results, summary, env_manifest)

    print("\nSaved figures:")
    for path in draw_figures(args.run_dir):
        print(f"  {path}")


if __name__ == "__main__":
    main()
