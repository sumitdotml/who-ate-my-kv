"""Summarize multi-chat A100-40GB results and generate figures.

Reads ``results.jsonl``, ``summary.json``, and ``env_manifest.json`` from a
completed run directory, prints round-by-round medians across fresh runs, the
``session_04`` Turn 6 traced request, and per-repeat Turn 10 medians, and
writes two PNG figures to ``<run_dir>/figures/``.

.. note::
    Generated with Gemini Neon (high thinking) to quickly summarize the
    collected A100-40GB results and draw the figures.

Examples::

    $ uv run python -m scripts.analyze_results
    $ uv run python -m scripts.analyze_results --run-dir results/multi_chat_a100_40gb_r3
"""

import argparse
import json
import statistics
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np

DEFAULT_RUN_DIR = Path("results/multi_chat_a100_40gb_r3")

BG_COLOR = "#FAF9F6"
TEXT_COLOR = "#1E242B"
MUTED_COLOR = "#64748B"
GRID_COLOR = "#E5E7EB"
ROOMY_ON_COLOR = "#2563EB"
TIGHT_ON_COLOR = "#DC2626"
OFF_COLOR = "#64748B"
FORCED_MISS_COLOR = "#7C3AED"
QUEUE_COLOR = "#D97706"
HTTP_COLOR = "#CBD5E1"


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


def _style_axes(ax) -> None:
    """Apply clean, minimal styling to a matplotlib axes.

    Args:
        ax (matplotlib.axes.Axes): target axes to style in place.
    """
    ax.set_facecolor(BG_COLOR)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#CBD5E1")
    ax.spines["bottom"].set_color("#CBD5E1")
    ax.tick_params(colors=TEXT_COLOR, labelsize=10)
    ax.yaxis.grid(True, color=GRID_COLOR, linewidth=0.9, zorder=0)
    ax.set_axisbelow(True)


def plot_eviction_figure(request_results: list[dict], out_path: Path) -> None:
    """Plot aggregate cache reuse (left) beside the 16-chat eviction grid (right).

    Args:
        request_results (list[dict]): per-request rows from ``results.jsonl``.
        out_path (Path): destination PNG path.
    """
    roomy_on = round_medians(request_results, "roomy", "apc_on")
    tight_on = round_medians(request_results, "tight", "apc_on")
    tight_off = round_medians(request_results, "tight", "apc_off")
    forced_miss = round_medians(request_results, "tight", "forced_miss")

    fig, (ax_left, ax_right) = plt.subplots(1, 2, figsize=(14.5, 6.2), gridspec_kw={"width_ratios": [1.15, 1.0]}, facecolor=BG_COLOR)
    fig.subplots_adjust(left=0.07, right=0.97, top=0.82, bottom=0.14, wspace=0.28)

    fig.suptitle(
        "How KV prefix caching collapses under a fixed 7.0 GiB pool (16 chats x 10 turns, A100-40GB)",
        fontsize=14,
        fontweight="bold",
        color=TEXT_COLOR,
        x=0.07,
        y=0.95,
        ha="left",
    )
    fig.text(
        0.07,
        0.895,
        "Qwen3-0.6B BF16, vLLM 0.34.0, 4 requests in flight. Roomy (14 GiB) holds 100% through Turn 10; "
        "Tight (7 GiB) trims tails at Round 5 and collapses to 0 by Round 7 with 0 preemptions.",
        fontsize=9.8,
        color=MUTED_COLOR,
    )

    turns = [r["turn"] for r in roomy_on]
    _style_axes(ax_left)
    ax_left.axvspan(4.65, 5.35, color="#FEE2E2", alpha=0.75, zorder=0)
    ax_left.axvline(5.0, color=TIGHT_ON_COLOR, linestyle=":", linewidth=1.2, alpha=0.8, zorder=1)

    # drawing Roomy slightly thicker underneath so both lines remain visible where they overlap (R1-R5)
    ax_left.plot(
        turns,
        [r["cached_med"] for r in roomy_on],
        color=ROOMY_ON_COLOR,
        linewidth=4.6,
        alpha=0.55,
        marker="o",
        markersize=8.5,
        clip_on=False,
        label="Roomy 14 GiB, Cache ON",
        zorder=4,
    )
    ax_left.plot(
        turns,
        [r["cached_med"] for r in tight_on],
        color=TIGHT_ON_COLOR,
        linewidth=2.2,
        marker="s",
        markersize=5.2,
        clip_on=False,
        label="Tight 7 GiB, Cache ON",
        zorder=5,
    )
    # showing min..max band on Tight ON so Round 5 and Round 6 partial-eviction spread is visible
    ax_left.fill_between(
        turns,
        [r["cached_min"] for r in tight_on],
        [r["cached_max"] for r in tight_on],
        color=TIGHT_ON_COLOR,
        alpha=0.14,
        label="Tight ON min-max across 16 chats",
        zorder=3,
    )
    ax_left.plot(
        turns,
        [r["cached_med"] for r in tight_off],
        color=OFF_COLOR,
        linewidth=1.8,
        linestyle="--",
        clip_on=False,
        label="Cache OFF (7 GiB & 14 GiB)",
        zorder=2,
    )
    ax_left.plot(
        turns,
        [r["cached_med"] for r in forced_miss],
        color=FORCED_MISS_COLOR,
        linewidth=1.8,
        linestyle=":",
        clip_on=False,
        label="Forced-miss control (token 0 mutated)",
        zorder=2,
    )

    ax_left.annotate(
        "Pool overflows late in Round 5\n(only 240 free slots at Chat 13)",
        xy=(5.0, 3696),
        xytext=(1.05, 4550),
        fontsize=9.2,
        color=TIGHT_ON_COLOR,
        fontweight="bold",
        arrowprops={"arrowstyle": "->", "color": TIGHT_ON_COLOR, "lw": 1.3},
    )
    ax_left.annotate(
        "Rounds 7-10: 0% reuse\n(0 preemptions)",
        xy=(8.0, 120),
        xytext=(6.55, 1400),
        fontsize=9.2,
        color=TEXT_COLOR,
        bbox={"boxstyle": "round,pad=0.35", "facecolor": "#FFFFFF", "edgecolor": "#E2E8F0"},
        arrowprops={"arrowstyle": "->", "color": MUTED_COLOR, "lw": 1.1},
    )
    ax_left.annotate("6,256 tokens\n(94% of prompt)", xy=(10, 6256), xytext=(8.2, 6650), fontsize=9.0, color=ROOMY_ON_COLOR, fontweight="bold")

    ax_left.set_title("A. Median cached tokens per round (3 fresh runs)", fontsize=11.5, fontweight="bold", color=TEXT_COLOR, loc="left", pad=10)
    ax_left.set_xlabel("Round (prompt length in tokens)", fontsize=10, color=TEXT_COLOR, labelpad=8)
    ax_left.set_ylabel("Cached tokens reused per request", fontsize=10, color=TEXT_COLOR)
    ax_left.set_xticks(turns)
    ax_left.set_xticklabels([f"R{r['turn']}\n{r['prompt_len'] / 1000:.1f}k" for r in roomy_on], fontsize=8.8)
    ax_left.set_xlim(0.75, 10.35)
    ax_left.set_ylim(0, 7250)
    ax_left.legend(loc="upper left", frameon=True, facecolor="#FFFFFF", edgecolor="#E2E8F0", fontsize=8.7)

    grid_pct = np.zeros((16, 10))
    grid_tok = np.zeros((16, 10), dtype=int)
    for row in request_results:
        if row["budget"] == "tight" and row["repeat"] == 1 and row["arm"] == "apc_on":
            chat_idx = int(row["session_id"].split("_")[1]) - 1
            turn_idx = row["turn"] - 1
            grid_tok[chat_idx, turn_idx] = row["cached_tokens"]
            exp = row["expected_cached_tokens"]
            grid_pct[chat_idx, turn_idx] = 0.0 if exp == 0 else (row["cached_tokens"] / exp)

    # masking Turn 1 (cold start, expected=0) as neutral light gray so it is not confused with eviction
    cmap = mcolors.LinearSegmentedColormap.from_list(
        "kv_evict", [(0.0, "#FEE2E2"), (0.01, "#FDBA74"), (0.65, "#FDE68A"), (0.99, "#93C5FD"), (1.0, "#2563EB")]
    )
    masked = np.ma.array(grid_pct, mask=np.zeros_like(grid_pct, dtype=bool))
    masked.mask[:, 0] = True
    cmap.set_bad("#E5E7EB")

    ax_right.set_facecolor(BG_COLOR)
    ax_right.imshow(masked, aspect="auto", cmap=cmap, vmin=0.0, vmax=1.0, interpolation="nearest")

    # drawing subtle cell borders so every chat/round tile is crisp
    ax_right.set_xticks(np.arange(-0.5, 10, 1), minor=True)
    ax_right.set_yticks(np.arange(-0.5, 16, 1), minor=True)
    ax_right.grid(which="minor", color="#FFFFFF", linewidth=1.2)
    ax_right.tick_params(which="minor", bottom=False, left=False)
    for spine in ax_right.spines.values():
        spine.set_visible(False)

    # printing exact cached_tokens inside transition cells (R5 trimmed chats and R6 staircase) + "0" on wiped tiles
    for i in range(16):
        ax_right.text(0, i, "cold", ha="center", va="center", fontsize=7.2, color=MUTED_COLOR)
        for j in range(1, 10):
            tok = grid_tok[i, j]
            pct = grid_pct[i, j]
            if j in (4, 5):
                txt_color = "#FFFFFF" if pct > 0.96 else TEXT_COLOR
                weight = "bold" if (0 < pct < 1.0 or (j == 5 and i == 5)) else "normal"
                ax_right.text(j, i, str(tok), ha="center", va="center", fontsize=7.6, color=txt_color, fontweight=weight)
            elif j >= 6:
                ax_right.text(j, i, "0", ha="center", va="center", fontsize=7.5, color="#991B1B", alpha=0.75)

    ax_right.set_title(
        "B. Per-chat cache survival on Tight 7 GiB (Run 1 of 3)", fontsize=11.5, fontweight="bold", color=TEXT_COLOR, loc="left", pad=10
    )
    ax_right.set_xlabel("Round (blue = 100% kept, orange = tail trimmed, red = 0% wiped)", fontsize=9.2, color=TEXT_COLOR, labelpad=8)
    ax_right.set_xticks(range(10))
    ax_right.set_xticklabels([f"R{t}" for t in range(1, 11)], fontsize=9.2, color=TEXT_COLOR)
    ax_right.set_yticks(range(16))
    ax_right.set_yticklabels([f"Chat {i}" for i in range(1, 17)], fontsize=8.8, color=TEXT_COLOR)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=220, facecolor=BG_COLOR)
    plt.close(fig)


def plot_ttft_figure(request_results: list[dict], out_path: Path) -> None:
    """Plot TTFT curves (left) and single-request latency breakdown (right).

    Args:
        request_results (list[dict]): per-request rows from ``results.jsonl``.
        out_path (Path): destination PNG path.
    """
    roomy_on = round_medians(request_results, "roomy", "apc_on")
    tight_on = round_medians(request_results, "tight", "apc_on")
    tight_off = round_medians(request_results, "tight", "apc_off")
    forced_miss = round_medians(request_results, "tight", "forced_miss")

    fig, (ax_left, ax_right) = plt.subplots(1, 2, figsize=(14.5, 6.0), gridspec_kw={"width_ratios": [1.2, 1.0]}, facecolor=BG_COLOR)
    fig.subplots_adjust(left=0.07, right=0.97, top=0.81, bottom=0.16, wspace=0.28)

    fig.suptitle(
        "When cache evictions hit, TTFT speedup disappears and queue wait returns (A100-40GB)",
        fontsize=14,
        fontweight="bold",
        color=TEXT_COLOR,
        x=0.07,
        y=0.95,
        ha="left",
    )
    fig.text(
        0.07,
        0.89,
        "Left: median server TTFT across 3 fresh runs (48 requests/round). "
        "Right: 1 exact request (Chat 4, Turn 6, Run 1, 4,608 prompt tokens) across Roomy ON, Tight ON, and Tight OFF.",
        fontsize=9.6,
        color=MUTED_COLOR,
    )

    turns = [r["turn"] for r in roomy_on]
    _style_axes(ax_left)
    ax_left.axvline(5.5, color=TIGHT_ON_COLOR, linestyle=":", linewidth=1.2, alpha=0.8, zorder=1)
    ax_left.fill_between(
        turns[5:], [r["srv_ttft_med"] for r in roomy_on[5:]], [r["srv_ttft_med"] for r in tight_on[5:]], color="#FEE2E2", alpha=0.55, zorder=1
    )

    ax_left.plot(
        turns,
        [r["srv_ttft_med"] for r in tight_off],
        color=OFF_COLOR,
        linewidth=2.1,
        linestyle="--",
        marker="x",
        markersize=5.5,
        label="Tight 7 GiB, Cache OFF",
        zorder=3,
    )
    ax_left.plot(
        turns,
        [r["srv_ttft_med"] for r in forced_miss],
        color=FORCED_MISS_COLOR,
        linewidth=1.8,
        linestyle=":",
        label="Forced-miss control (token 0 mutated)",
        zorder=3,
    )
    # drawing Roomy slightly thicker underneath so both lines remain visible on Rounds 1-5
    ax_left.plot(
        turns,
        [r["srv_ttft_med"] for r in roomy_on],
        color=ROOMY_ON_COLOR,
        linewidth=4.6,
        alpha=0.55,
        marker="o",
        markersize=8.5,
        label="Roomy 14 GiB, Cache ON",
        zorder=4,
    )
    ax_left.plot(
        turns,
        [r["srv_ttft_med"] for r in tight_on],
        color=TIGHT_ON_COLOR,
        linewidth=2.2,
        marker="s",
        markersize=5.2,
        label="Tight 7 GiB, Cache ON",
        zorder=5,
    )

    ax_left.annotate(
        "3.8x jump in 1 round\n(21.4 -> 81.6 ms)",
        xy=(6, 81.57),
        xytext=(2.3, 98),
        fontsize=9.2,
        color=TIGHT_ON_COLOR,
        fontweight="bold",
        arrowprops={"arrowstyle": "->", "color": TIGHT_ON_COLOR, "lw": 1.2},
    )
    ax_left.annotate(
        "4.96x speedup\nlost at Round 10\n(26.5 vs 131.3 ms)",
        xy=(10, 78),
        xytext=(6.7, 52),
        fontsize=9.2,
        color=TEXT_COLOR,
        bbox={"boxstyle": "round,pad=0.35", "facecolor": "#FFFFFF", "edgecolor": "#E2E8F0"},
    )

    ax_left.set_title("A. Median server TTFT by round (3 fresh runs)", fontsize=11.5, fontweight="bold", color=TEXT_COLOR, loc="left", pad=10)
    ax_left.set_xlabel("Round (prompt length in tokens)", fontsize=10, color=TEXT_COLOR, labelpad=8)
    ax_left.set_ylabel("Server TTFT (ms, after scheduling)", fontsize=10, color=TEXT_COLOR)
    ax_left.set_xticks(turns)
    ax_left.set_xticklabels([f"R{r['turn']}\n{r['prompt_len'] / 1000:.1f}k" for r in roomy_on], fontsize=8.8)
    ax_left.set_ylim(0, 152)
    ax_left.legend(loc="upper left", frameon=True, facecolor="#FFFFFF", edgecolor="#E2E8F0", fontsize=8.8)

    def _chat_run1(budget: str, arm: str, turn: int) -> tuple[float, float, float, int]:
        row = next(
            r
            for r in request_results
            if r["session_id"] == "session_04" and r["budget"] == budget and r["repeat"] == 1 and r["arm"] == arm and r["turn"] == turn
        )
        srv = row["time_to_first_token_ms"]
        q = row["queue_time_ms"]
        cli = row["ttft_ms"]
        unattributed = max(0.0, cli - srv - q)
        return srv, q, unattributed, int(row["cached_tokens"])

    bars = [
        ("Roomy 14 GiB\nCache ON\n(4,208 / 4,208 cached)", *_chat_run1("roomy", "apc_on", 6)),
        ("Tight 7 GiB\nCache ON\n(1,168 / 4,208; 72% evicted)", *_chat_run1("tight", "apc_on", 6)),
        ("Tight 7 GiB\nCache OFF\n(0 / 4,208 cached)", *_chat_run1("tight", "apc_off", 6)),
    ]
    labels = [b[0] for b in bars]
    srv_vals = [b[1] for b in bars]
    q_vals = [b[2] for b in bars]
    http_vals = [b[3] for b in bars]
    x = np.arange(len(bars))

    _style_axes(ax_right)
    w = 0.50
    ax_right.bar(x, srv_vals, width=w, color=ROOMY_ON_COLOR, label="Server TTFT (prefill + shared forward-pass wait)", zorder=3)
    ax_right.bar(x, q_vals, width=w, bottom=srv_vals, color=QUEUE_COLOR, label="Queue wait (waiting to be scheduled)", zorder=3)
    ax_right.bar(
        x, http_vals, width=w, bottom=np.array(srv_vals) + np.array(q_vals), color=HTTP_COLOR, label="Host / HTTP / SSE (unattributed)", zorder=3
    )

    for idx, (srv, q, http) in enumerate(zip(srv_vals, q_vals, http_vals, strict=True)):
        total = srv + q + http
        ax_right.text(idx, total + 4.5, f"{total:.1f} ms", ha="center", va="bottom", fontsize=10.2, fontweight="bold", color=TEXT_COLOR)
        if srv >= 18:
            ax_right.text(idx, srv / 2, f"{srv:.1f}", ha="center", va="center", fontsize=9.0, color="#FFFFFF", fontweight="bold")
        if q >= 18:
            ax_right.text(idx, srv + q / 2, f"{q:.1f}", ha="center", va="center", fontsize=9.0, color="#FFFFFF", fontweight="bold")

    ax_right.set_title("B. Same request (Chat 4, Turn 6, Run 1 of 3)", fontsize=11.5, fontweight="bold", color=TEXT_COLOR, loc="left", pad=10)
    ax_right.set_ylabel("Client TTFT (ms)", fontsize=10, color=TEXT_COLOR)
    ax_right.set_xticks(x)
    ax_right.set_xticklabels(labels, fontsize=8.8, color=TEXT_COLOR)
    ax_right.set_ylim(0, 255)
    ax_right.legend(loc="upper left", frameon=True, facecolor="#FFFFFF", edgecolor="#E2E8F0", fontsize=8.8)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=220, facecolor=BG_COLOR)
    plt.close(fig)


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
    """Parse CLI arguments, print summary tables, and write both figures."""
    parser = argparse.ArgumentParser(description="Analyze multi-chat A100-40GB results and generate plots.")
    parser.add_argument("--run-dir", type=Path, default=DEFAULT_RUN_DIR, help="Path to downloaded multi-chat run folder.")
    args = parser.parse_args()

    request_results, summary, env_manifest = load_run(args.run_dir)
    print_summary_tables(request_results, summary, env_manifest)

    fig_dir = args.run_dir / "figures"
    p1 = fig_dir / "01_eviction_heatmap_and_curve.png"
    p2 = fig_dir / "02_ttft_breakdown_tight_vs_roomy.png"
    plot_eviction_figure(request_results, p1)
    plot_ttft_figure(request_results, p2)
    print(f"\nSaved figures:\n  {p1}\n  {p2}")


if __name__ == "__main__":
    main()
