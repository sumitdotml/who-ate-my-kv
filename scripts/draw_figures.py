"""Draw the 3 write-up figures from the committed A100-40GB results.

I work out every plotted value from ``results.jsonl`` and stop if one differs
from the write-up. Then I draw each figure as a web page and let Chrome, running
without a window, save it as a PNG in ``<run_dir>/figures/``. Set ``CHROME_PATH``
if Chrome is not in one of the usual places. TTFT is time to first token.

Examples::

    $ uv run python -m scripts.draw_figures
"""

import json
import os
import re
import shutil
import statistics
import subprocess
import tempfile
from pathlib import Path
from types import SimpleNamespace

RUN_DIR = Path(__file__).resolve().parent.parent / "results/multi_chat_a100_40gb_r3"
FONTS_DIR = Path(__file__).resolve().parent / "fonts"
CHROME_CANDIDATES = (
    "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
    "/Applications/Chromium.app/Contents/MacOS/Chromium",
    "google-chrome",
    "google-chrome-stable",
    "chromium",
    "chromium-browser",
)

ROUNDS = range(1, 11)
# mapping each setup to (budget, arm, requests per round)
SETUPS = {
    "roomy_on": ("roomy", "apc_on", 48),
    "roomy_off": ("roomy", "apc_off", 48),
    "tight_on": ("tight", "apc_on", 48),
    "tight_off": ("tight", "apc_off", 48),
    "forced_miss": ("tight", "forced_miss", 16),
}

# keeping the write-up's numbers here, so a changed result stops the script instead of drawing a wrong figure
EXPECTED = {
    "prompt": [2048, 2560, 3072, 3584, 4096, 4608, 5120, 5632, 6144, 6656],
    "cached": {
        "roomy_on": [0, 2160, 2672, 3184, 3696, 4208, 4720, 5232, 5744, 6256],
        "roomy_off": [0] * 10,
        "tight_on": [0, 2160, 2672, 3184, 3696, 0, 0, 0, 0, 0],
        "tight_off": [0] * 10,
        "forced_miss": [0] * 10,
    },
    "cached_low": [0, 2160, 2672, 3184, 2720, 0, 0, 0, 0, 0],
    "cached_high": [0, 2160, 2672, 3184, 3696, 2336, 0, 0, 0, 0],
    "ttft": {
        "roomy_on": [40.93, 16.81, 17.86, 19.18, 20.12, 21.87, 22.85, 24.18, 25.21, 26.50],
        "roomy_off": [40.74, 43.93, 59.53, 67.31, 73.98, 86.65, 97.63, 108.50, 117.30, 131.40],
        "tight_on": [40.67, 16.95, 18.05, 20.05, 21.39, 81.57, 97.45, 108.33, 117.32, 131.32],
        "tight_off": [40.35, 45.65, 59.78, 67.29, 73.73, 85.57, 97.49, 108.28, 117.49, 131.38],
        "forced_miss": [40.68, 43.55, 58.13, 66.79, 74.08, 86.08, 97.63, 108.45, 117.47, 131.38],
    },
    "chat4": {"roomy_on": [21.61, 0.02, 28.66, 50.30], "tight_on": [87.92, 35.20, 34.97, 158.09], "tight_off": [96.24, 91.33, 30.25, 217.82]},
    "chat4_kept": {"roomy_on": (4208, 4208), "tight_on": (1168, 4208), "tight_off": (0, 4208)},
    "reusable": [0, 2160, 2672, 3184, 3696, 4208, 4720, 5232, 5744, 6256],
    "kept_round_5": [3696] * 13 + [3520, 3120, 2720],
    "kept_round_6": [2336, 2000, 1584, 1168, 288] + [0] * 11,
    "free_at_13": 240,
    "taken": {13: 176, 14: 576, 15: 976},
    "need": {13: 416, 14: 576, 15: 976},
    "chat5_need": 4320,
}

BG, INK, SOFT, FRAME = "#FFFFFF", "#1B2430", "#566070", "#B9C0CA"
BLUE, RED, OFF, PLUM = "#0066C0", "#E91E1B", "#768191", "#824665"
# using darker shades for text, so thin letters stay readable
RED_T, OFF_T = "#C4120F", "#566070"
CELL_ON, CELL_GONE, EMPTY = "#3D8FD1", "#EB4946", "#D3D9E1"
PART_ON, PART_GONE = "#A9D0EE", "#F8A9A8"
BAND, GAP_FILL = "#E3E8EE", "#FBD5D4"
ROOMY, TIGHT = "Roomy 14.0 GiB", "Tight 7.0 GiB"
TITLE, LABEL, TICK = 17, 15, 14

GRID_LEGEND = [((EMPTY,), "nothing cached yet"), ((CELL_ON,), "100% kept"), ((PART_ON, PART_GONE), "partly evicted"), ((CELL_GONE,), "0% kept")]
CHAIN_LEGEND = [((CELL_ON,), "kept"), ((CELL_GONE,), "evicted"), ((EMPTY,), "free slots")]

# sharing 1 layout, so the eviction and TTFT figures line up
TOP, BOTTOM, AX0, STEP = 60, 460, 84, 43
AX1 = AX0 + 10 * STEP
BX0, BX1 = 602, 1092
AX = [AX0 + (i + 0.5) * STEP for i in range(10)]


def load_figure_data(run_dir: Path) -> SimpleNamespace:
    """Work out every value the figures draw and compare it with ``EXPECTED``.

    Args:
        run_dir (Path): directory containing ``results.jsonl``.

    Returns:
        The medians per round, the cached tokens each chat kept, the parts of
        Chat 4's TTFT, and the slots Chats 13 to 15 needed in Round 5.
    """
    rows = [json.loads(line) for line in (run_dir / "results.jsonl").read_text(encoding="utf-8").splitlines()]

    def per_round(setup, key, fn=statistics.median):
        budget, arm, count = SETUPS[setup]
        by_round = [[r[key] for r in rows if (r["budget"], r["arm"], r["turn"]) == (budget, arm, t)] for t in ROUNDS]
        if any(len(v) != count for v in by_round):
            raise SystemExit(f"{setup} should have {count} requests in every round")
        return [fn(v) for v in by_round]

    run1 = {(r["budget"], r["arm"], int(r["session_id"].split("_")[1]), r["turn"]): r for r in rows if r["repeat"] == 1}

    d = SimpleNamespace()
    # listing every distinct size, so a round with 2 different prompt lengths fails the check below
    d.prompt = [size for t in ROUNDS for size in sorted({r["prompt_len_sent"] for r in rows if r["turn"] == t})]
    d.cached = {s: per_round(s, "cached_tokens") for s in SETUPS}
    d.cached_low = per_round("tight_on", "cached_tokens", min)
    d.cached_high = per_round("tight_on", "cached_tokens", max)
    d.ttft = {s: per_round(s, "time_to_first_token_ms") for s in SETUPS}

    # pairing the cached tokens each chat kept with the most it could have kept (Tight ON, Run 1)
    d.kept = {}
    for c in range(1, 17):
        for t in ROUNDS:
            r = run1["tight", "apc_on", c, t]
            d.kept[c, t] = (r["cached_tokens"], r["expected_cached_tokens"])

    d.chat4, d.chat4_kept = {}, {}
    for s in ("roomy_on", "tight_on", "tight_off"):
        budget, arm, _ = SETUPS[s]
        r = run1[budget, arm, 4, 6]
        srv, queue, total = r["time_to_first_token_ms"], r["queue_time_ms"], r["ttft_ms"]
        d.chat4[s] = [srv, queue, total - srv - queue, total]
        # taking the most it could have kept from the Cache ON run, since Cache OFF rows always say 0
        d.chat4_kept[s] = (r["cached_tokens"], d.kept[4, 6][1])

    # taking the 65,520 usable slots, minus the 16 saved chats, minus the 512 tokens Chats 1 to 12 each add in Round 5
    d.free_at_13 = 65520 - 16 * d.kept[1, 5][1] - 12 * 512
    d.taken = {c: d.kept[c + 1, 5][1] - d.kept[c + 1, 5][0] for c in (13, 14, 15)}
    # adding what a chat lost to the 400 prompt tokens that are never cached yet in Round 5 (384 new ones and a 16-token tail)
    d.need = {13: d.free_at_13 + d.taken[13], 14: 400 + d.taken[13], 15: 400 + d.taken[14]}
    d.chat5_need = d.prompt[5] - d.kept[5, 6][0]

    d.reusable = [size for t in ROUNDS for size in sorted({d.kept[c, t][1] for c in range(1, 17)})]
    d.kept_round_5 = [d.kept[c, 5][0] for c in range(1, 17)]
    d.kept_round_6 = [d.kept[c, 6][0] for c in range(1, 17)]
    got = {name: getattr(d, name) for name in EXPECTED}
    for name in ("ttft", "chat4"):
        got[name] = {s: [round(v, 2) for v in values] for s, values in got[name].items()}
    wrong = [name for name in EXPECTED if got[name] != EXPECTED[name]]
    if wrong:
        raise SystemExit(f"results.jsonl no longer matches the write-up for: {', '.join(wrong)}")
    return d


def n(value: float) -> str:
    """Format a count with thousands separators.

    Args:
        value (float): number to format.

    Returns:
        Rounded number, for example ``6,256``.
    """
    return f"{value:,.0f}"


def text(x, y, s, size=LABEL, fill=INK, anchor="middle", mono=False) -> str:
    """Draw 1 line of text.

    Args:
        x, y (float): anchor point on the baseline.
        s (str | int): text to draw.
        size (int): font size in px.
        fill (str): text color.
        anchor (str): ``start``, ``middle``, or ``end``.
        mono (bool): whether to use JetBrains Mono instead of Source Serif 4.

    Returns:
        SVG ``<text>`` element.
    """
    return f'<text class="{"m" if mono else "t"}" x="{x:.1f}" y="{y:.1f}" font-size="{size}" fill="{fill}" text-anchor="{anchor}">{s}</text>'


def num(x, y, s, size=TICK, fill=INK, anchor="middle") -> str:
    """Draw a number in JetBrains Mono.

    Args:
        x, y (float): anchor point on the baseline.
        s (str | int): number to draw.
        size (int): font size in px.
        fill (str): text color.
        anchor (str): ``start``, ``middle``, or ``end``.

    Returns:
        SVG ``<text>`` element.
    """
    return text(x, y, s, size, fill, anchor, True)


def lines(x, y, rows, fill=INK, anchor="middle", step=19) -> list[str]:
    """Draw a label that spans several lines.

    Args:
        x, y (float): anchor point on the first baseline.
        rows (list[str]): one string per line.
        fill (str): text color.
        anchor (str): ``start``, ``middle``, or ``end``.
        step (int): distance between baselines.

    Returns:
        One SVG ``<text>`` element per line.
    """
    return [text(x, y + i * step, s, LABEL, fill, anchor) for i, s in enumerate(rows)]


def rect(x, y, w, h, fill) -> str:
    """Draw a filled rectangle.

    Args:
        x, y (float): top left corner.
        w, h (float): width and height.
        fill (str): fill color.

    Returns:
        SVG ``<rect>`` element.
    """
    return f'<rect x="{x:.2f}" y="{y:.2f}" width="{w:.2f}" height="{h:.2f}" fill="{fill}"/>'


def rule(x1, y1, x2, y2, color=FRAME, width=1.25) -> str:
    """Draw a straight line, such as an axis tick.

    Args:
        x1, y1 (float): start point.
        x2, y2 (float): end point.
        color (str): stroke color.
        width (float): stroke width.

    Returns:
        SVG ``<line>`` element.
    """
    return f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" stroke="{color}" stroke-width="{width}"/>'


def frame(x0, y0, x1, y1) -> str:
    """Draw the outline of a panel.

    Args:
        x0, y0 (float): top left corner.
        x1, y1 (float): bottom right corner.

    Returns:
        SVG ``<rect>`` element with no fill.
    """
    return f'<rect x="{x0}" y="{y0}" width="{x1 - x0}" height="{y1 - y0}" fill="none" stroke="{FRAME}" stroke-width="1.25"/>'


def poly(pts, fill) -> str:
    """Draw a filled polygon.

    Args:
        pts (list[tuple[float, float]]): corner points.
        fill (str): fill color.

    Returns:
        SVG ``<polygon>`` element.
    """
    return f'<polygon points="{" ".join(f"{x:.1f},{y:.1f}" for x, y in pts)}" fill="{fill}"/>'


def line(pts, color, width=2, dash="") -> str:
    """Draw a line through several points.

    Args:
        pts (list[tuple[float, float]]): points in drawing order.
        color (str): stroke color.
        width (float): stroke width.
        dash (str): SVG dash pattern, or empty for a solid line.

    Returns:
        SVG ``<polyline>`` element.
    """
    dash = f' stroke-dasharray="{dash}"' if dash else ""
    points = " ".join(f"{x:.1f},{y:.1f}" for x, y in pts)
    return f'<polyline points="{points}" fill="none" stroke="{color}" stroke-width="{width}" stroke-linejoin="round"{dash}/>'


def rings(pts, color, r=5) -> list[str]:
    """Draw a hollow marker at each point.

    Args:
        pts (list[tuple[float, float]]): marker centers.
        color (str): stroke color.
        r (float): radius.

    Returns:
        One SVG ``<circle>`` element per point.
    """
    return [f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{r}" fill="{BG}" stroke="{color}" stroke-width="1.75"/>' for x, y in pts]


def dots(pts, color, r=3.25) -> list[str]:
    """Draw a solid marker at each point.

    Args:
        pts (list[tuple[float, float]]): marker centers.
        color (str): fill color.
        r (float): radius.

    Returns:
        One SVG ``<circle>`` element per point.
    """
    return [f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{r}" fill="{color}"/>' for x, y in pts]


def legend(cx, y, items, widths, gap=26, pad=8) -> list[str]:
    """Draw 1 centered legend row.

    Args:
        cx (float): center of the row.
        y (float): text baseline.
        items (list[tuple[tuple[str, ...], str]]): swatch colors and label per entry.
        widths (dict[str, float]): label widths measured in Chrome.
        gap (int): space between entries.
        pad (int): space between a swatch and its label.

    Returns:
        SVG elements for every swatch and label.
    """
    sw = 15
    x = cx - (sum(sw + pad + widths[s] for _, s in items) + gap * (len(items) - 1)) / 2
    o = []
    for colors, s in items:
        o += [rect(x + i * sw / len(colors), y - 12.5, sw / len(colors), sw, c) for i, c in enumerate(colors)]
        x += sw + pad
        o.append(text(x, y, s, anchor="start"))
        x += widths[s] + gap
    return o


def left_axes(d, title, ticks, y) -> list[str]:
    """Draw the title, ticks, and round labels of a left panel.

    Args:
        d (SimpleNamespace): values from ``load_figure_data``.
        title (str): panel title.
        ticks (tuple[int, ...]): y-axis tick values.
        y (Callable[[float], float]): maps a value to its y position.

    Returns:
        SVG elements.
    """
    o = [text((AX0 + AX1) / 2, 40, title, TITLE)]
    for v in ticks:
        o += [rule(AX0 - 5, y(v), AX0, y(v)), num(AX0 - 10, y(v) + 5, n(v), fill=SOFT, anchor="end")]
    for i, x in enumerate(AX):
        o += [rule(x, BOTTOM, x, BOTTOM + 5), num(x, 484, i + 1, fill=SOFT), num(x, 508, f"{d.prompt[i] / 1000:.1f}k", fill=SOFT)]
    o += [text(AX0 - 10, 484, "Round", TICK, SOFT, "end"), text(AX0 - 10, 508, "Prompt", TICK, SOFT, "end")]
    return o


def draw_eviction(d, widths) -> tuple[list[str], int, int]:
    """Draw median cached tokens per round (left) beside the 16-chat grid (right).

    Args:
        d (SimpleNamespace): values from ``load_figure_data``.
        widths (dict[str, float]): legend label widths.

    Returns:
        Tuple ``(svg_elements, width, height)``.
    """

    def y(v):
        return 446 - v * (446 - TOP) / 7000

    def pts(values):
        return list(zip(AX, map(y, values), strict=True))

    roomy_on, tight_on, tight_off, forced = (pts(d.cached[s]) for s in ("roomy_on", "tight_on", "tight_off", "forced_miss"))
    o = left_axes(d, "Median cached tokens per request, by round (3 runs)", (0, 2000, 4000, 6000), y)
    o.append(rect(AX0 + 4 * STEP, TOP, STEP, BOTTOM - TOP, BAND))
    o.append(poly(pts(d.cached_high)[3:7] + pts(d.cached_low)[3:7][::-1], GAP_FILL))
    o.append(frame(AX0, TOP, AX1, BOTTOM))
    o += [line(tight_off, OFF), line(forced, PLUM, 2, "5 5"), line(roomy_on, BLUE), line(tight_on, RED)]
    o += rings(tight_off, OFF, 6) + rings(roomy_on, BLUE) + dots(forced, PLUM, 2.5) + dots(tight_on, RED)
    e = AX1 - 10
    o += lines(AX0 + 4 * STEP - 8, 84, ["Evictions start late", "in Round 5, with", f"{d.free_at_13} free slots", "left at Chat 13"], SOFT, "end")
    o += [
        text(e, 84, f"{n(d.cached['roomy_on'][9])} ({d.cached['roomy_on'][9] / d.prompt[9]:.0%} of prompt)", fill=BLUE, anchor="end"),
        text(e, 236, f"{ROOMY}, Cache ON", fill=BLUE, anchor="end"),
        text(e, 292, f"{TIGHT}, Cache ON", fill=RED_T, anchor="end"),
        text(e, 311, "shaded from min to max", fill=RED_T, anchor="end"),
        *lines(e, 379, ["Rounds 7 to 10,", "0% reuse,", "0 preemptions"], anchor="end"),
        text(AX[1] - 10, 408, "Cache OFF, 0", fill=OFF_T, anchor="start"),
        text(AX[1] - 10, 427, "Forced miss, 0", fill=PLUM, anchor="start"),
    ]

    w, ch, mid = (BX1 - BX0) / 10, 25, (BX0 + BX1) / 2
    o.append(text(mid, TOP - 20, "Cached tokens kept per chat, Tight 7.0 GiB (Run 1 of 3)", TITLE))
    for c in range(1, 17):
        top = TOP + (c - 1) * ch
        o.append(text(BX0 - 10, top + ch / 2 + 5, f"Chat {c}", TICK, SOFT, "end"))
        for t in ROUNDS:
            k, full = d.kept[c, t]
            x = BX0 + (t - 1) * w
            if t == 1:
                o.append(rect(x + 1, top + 1, w - 2, ch - 2, EMPTY))
                continue
            part = 0 < k < full
            o.append(rect(x + 1, top + 1, w - 2, ch - 2, PART_GONE if part else CELL_GONE))
            if k:
                o.append(rect(x + 1, top + 1, (w - 2) * k / full, ch - 2, PART_ON if part else CELL_ON))
            if part:
                o.append(num(x + w / 2, top + ch / 2 + 5, n(k)))
    b = TOP + 16 * ch
    o.append(text(BX0 - 10, b + 24, "Round", TICK, SOFT, "end"))
    o += [num(BX0 + (t - 0.5) * w, b + 24, t, fill=SOFT) for t in ROUNDS]
    o += legend(mid, b + 48, GRID_LEGEND, widths, gap=16, pad=6)
    return o, 1120, 534


def draw_chain(d, widths) -> tuple[list[str], int, int]:
    """Draw which chat took slots from which, from Round 5 Chat 13 to Round 6 Chat 6.

    Args:
        d (SimpleNamespace): values from ``load_figure_data``.
        widths (dict[str, float]): legend label widths.

    Returns:
        Tuple ``(svg_elements, width, height)``.
    """
    w, x0, s, bh, step = 864, 168, 0.088, 26, 38
    sx = 552
    o = [text(x0, 40, "Cached tokens kept (measured)", anchor="start"), text(sx, 40, "Slots needed (worked out)", anchor="start")]
    row_y = {}
    y = 22
    for t, chats in ((5, range(13, 17)), (6, range(1, 7))):
        o.append(text(28, y + 18, f"Round {t}", fill=SOFT, anchor="start"))
        y += 30
        for c in chats:
            row_y[t, c] = y
            k, full = d.kept[c, t]
            o += [text(28, y + 18, f"Chat {c}", anchor="start"), num(x0 - 12, y + 18, n(k), 15, anchor="end")]
            o += [rect(x0, y, k * s, bh, CELL_ON)] if k else []
            o += [rect(x0 + k * s, y, (full - k) * s, bh, CELL_GONE)] if full > k else []
            y += step
        if t == 5:
            o.append(rule(28, y + 3, w - 28, y + 3))
            y += 16
    bar_end = x0 + d.kept[13, 5][1] * s
    for c in (13, 14, 15):
        yy, own = row_y[5, c], d.need[c] - d.taken[c]
        o += [rect(sx, yy, own * s, bh, EMPTY)] if own else []
        o.append(rect(sx + own * s, yy, d.taken[c] * s, bh, CELL_GONE))
        label = f"{d.need[c]} = {own} free + {d.taken[c]} from Chat {c + 1}" if own else f"{d.need[c]}, all from Chat {c + 1}"
        o.append(text(sx + d.need[c] * s + 10, yy + 18, label, anchor="start"))
        # routing the arrow from the middle of the taken slots, through the gap between rows, to the end of the next chat
        ax, gy, vx, ey = sx + (own + d.taken[c] / 2) * s, yy + bh + 6, 522, yy + step + bh / 2
        o.append(line([(ax, yy + bh), (ax, gy), (vx, gy), (vx, ey), (bar_end + 7, ey)], INK, 1.25))
        o.append(line([(bar_end + 13, ey - 4.5), (bar_end + 6, ey), (bar_end + 13, ey + 4.5)], INK, 1.25))
    note = [f"Chat 5 needed {n(d.chat5_need)} tokens, more than", f"Chat 6's entire saved history ({n(d.kept[6, 6][1])})"]
    o += lines(sx, row_y[6, 5] + 18, note, anchor="start", step=20)
    o += legend(w / 2, y + 26, CHAIN_LEGEND, widths)
    o.append(text(w - 28, y + 26, "Tight 7.0 GiB, Run 1 of 3", fill=SOFT, anchor="end"))
    return o, w, y + 54


def draw_ttft(d) -> tuple[list[str], int, int]:
    """Draw median server TTFT per round (left) beside the parts of Chat 4's TTFT (right).

    Args:
        d (SimpleNamespace): values from ``load_figure_data``.

    Returns:
        Tuple ``(svg_elements, width, height)``.
    """

    def y(v):
        return BOTTOM - v * (BOTTOM - TOP) / 150

    def bar_y(v):
        return BOTTOM - v * (BOTTOM - TOP) / 250

    roomy_on, tight_on, tight_off, forced = (
        list(zip(AX, map(y, d.ttft[s]), strict=True)) for s in ("roomy_on", "tight_on", "tight_off", "forced_miss")
    )
    o = left_axes(d, "Median server TTFT (ms) by round (3 runs)", (0, 50, 100, 150), y)
    o.append(poly(tight_on[5:] + roomy_on[5:][::-1], GAP_FILL))
    o.append(frame(AX0, TOP, AX1, BOTTOM))
    o += [line(tight_off, OFF), line(roomy_on, BLUE), line(tight_on, RED), line(forced, PLUM, 2, "5 5")]
    o += rings(tight_off, OFF, 6) + rings(roomy_on, BLUE) + dots(forced, PLUM, 2.5) + dots(tight_on, RED)
    t, r = d.ttft["tight_on"], d.ttft["roomy_on"]
    o += [
        *lines(AX[5] - 8, 172, [f"{t[5] / t[4]:.1f}x jump in 1 round", f"{t[4]:.1f} to {t[5]:.1f} ms"], RED_T, "end"),
        text(AX[8] - 14, 112, f"{TIGHT}, Cache ON", fill=RED_T, anchor="end"),
        text(AX1 - 10, 426, f"{ROOMY}, Cache ON", fill=BLUE, anchor="end"),
        text(AX0 + 10, 246, f"{TIGHT}, Cache OFF", fill=OFF_T, anchor="start"),
        text(AX[2] + 8, 336, "Forced miss", fill=PLUM, anchor="start"),
        *lines(AX[7] + 2, 286, [f"{d.ttft['roomy_off'][9] / r[9]:.2f}x speedup", "lost at Round 10", f"{r[9]:.1f} vs {t[9]:.1f} ms"]),
    ]

    # keeping each setup's color from the left panel, going from dark (server TTFT) to light (the unattributed rest)
    o.append(text((BX0 + BX1) / 2, 40, "Client TTFT (ms) for Chat 4 on Turn 6 (Run 1 of 3)", TITLE))
    for v in (0, 50, 100, 150, 200, 250):
        o += [rule(BX0 - 5, bar_y(v), BX0, bar_y(v)), num(BX0 - 10, bar_y(v) + 5, v, fill=SOFT, anchor="end")]
    o.append(frame(BX0, TOP, BX1, BOTTOM))
    bars = [
        ("roomy_on", ROOMY, "Cache ON", (BLUE, "#5CA5DD", "#A9D0EE")),
        ("tight_on", TIGHT, "Cache ON", (RED, "#F1716F", "#F8A9A8")),
        ("tight_off", TIGHT, "Cache OFF", ("#7C8797", "#A7AFBB", "#D3D9E1")),
    ]
    bw = 64
    for i, (s, pool, cache, fills) in enumerate(bars):
        cx = BX0 + 66 + i * 128
        srv, q, rest, total = d.chat4[s]
        labels = (f"{srv:.1f}", f"{q:.1f}" if q > 1 else f"{q:.2f}", "")
        base = 0
        for v, fill, label, name in zip((srv, q, rest), fills, labels, ("Server TTFT", "Queue wait", "Unattributed"), strict=True):
            o.append(rect(cx - bw / 2, bar_y(base + v), bw, bar_y(base) - bar_y(base + v), fill))
            if base:
                o.append(rule(cx - bw / 2, bar_y(base), cx + bw / 2, bar_y(base), BG, 1.5))
            mid, tx = bar_y(base + v / 2) + 5, cx + bw / 2 + 7
            if label:
                o.append(num(tx, mid, label, anchor="start"))
            if s == "tight_off":
                o.append(text(tx, mid + (19 if label else 0), name, fill=SOFT, anchor="start"))
            base += v
        o.append(num(cx, bar_y(total) - 9, f"{total:.1f} ms"))
        k, full = d.chat4_kept[s]
        o += [text(cx, 484, pool), text(cx, 508, cache), text(cx, 532, f"{n(k)} / {n(full)} kept", TICK, SOFT)]
    return o, 1120, 558


def run_chrome(chrome: str, html: Path, *args: str) -> str:
    """Open a page in Chrome without a window.

    Args:
        chrome (str): path to Chrome.
        html (Path): page to open.
        *args (str): extra flags, such as ``--screenshot``.

    Returns:
        What Chrome printed to stdout.
    """
    cmd = [chrome, "--headless=new", "--disable-gpu", "--hide-scrollbars", "--virtual-time-budget=4000", *args, html.as_uri()]
    return subprocess.run(cmd, capture_output=True, text=True, check=True).stdout


def page(body: list[str], w: int, h: int, script: str = "") -> str:
    """Wrap SVG elements in an HTML page that loads the fonts.

    Args:
        body (list[str]): SVG elements.
        w, h (int): width and height in px.
        script (str): optional ``<script>`` to run on the page.

    Returns:
        HTML source.
    """
    return f"""<!doctype html><meta charset="utf-8"><style>
@font-face{{font-family:"Source Serif 4";src:url("{(FONTS_DIR / "SourceSerif4Variable-Roman.ttf.woff2").as_uri()}");font-weight:200 900}}
@font-face{{font-family:"JetBrains Mono";src:url("{(FONTS_DIR / "JetBrainsMono-Regular.woff2").as_uri()}")}}
html,body{{margin:0;background:{BG}}}svg{{display:block}}
.t{{font-family:"Source Serif 4";font-variant-numeric:lining-nums tabular-nums}}
.m{{font-family:"JetBrains Mono";font-variant-ligatures:none}}</style>
<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}">
{"\n".join(body)}
</svg>{script}
"""


def measure_labels(chrome: str, html: Path, labels: list[str]) -> dict[str, float]:
    """Measure legend labels in Chrome, and stop if a font does not load.

    Args:
        chrome (str): path to Chrome.
        html (Path): temporary page to write.
        labels (list[str]): legend labels.

    Returns:
        Width in px of each label.
    """
    script = """<script>Promise.all([...document.fonts].map(f => f.load())).then(() => {
const widths = [...document.querySelectorAll("text")].map(e => e.getComputedTextLength());
document.body.innerHTML = `<pre>${JSON.stringify(widths)}</pre>`;
})</script>"""
    html.write_text(page([text(0, 50, s) for s in labels], 100, 100, script), encoding="utf-8")
    found = re.search(r"<pre>(.*?)</pre>", run_chrome(chrome, html, "--dump-dom"))
    if found is None:
        raise SystemExit(f"Chrome could not load the fonts in {FONTS_DIR}")
    return dict(zip(labels, json.loads(found.group(1)), strict=True))


def draw_figures(run_dir: Path) -> list[Path]:
    """Draw the 3 figures into ``<run_dir>/figures/``.

    Args:
        run_dir (Path): directory containing ``results.jsonl``.

    Returns:
        Paths of the PNG files.
    """
    d = load_figure_data(run_dir)
    candidates = [os.environ["CHROME_PATH"]] if "CHROME_PATH" in os.environ else CHROME_CANDIDATES
    chrome = next(filter(None, map(shutil.which, candidates)), None)
    if chrome is None:
        raise SystemExit("Chrome not found. Install Chrome or Chromium, or set CHROME_PATH to its program file.")

    fig_dir = run_dir / "figures"
    fig_dir.mkdir(exist_ok=True)
    paths = []
    with tempfile.TemporaryDirectory() as tmp:
        html = Path(tmp) / "figure.html"
        widths = measure_labels(chrome, html, [s for _, s in GRID_LEGEND + CHAIN_LEGEND])
        for name, (body, w, h) in {
            "01_eviction_heatmap_and_curve.png": draw_eviction(d, widths),
            "02_eviction_chain.png": draw_chain(d, widths),
            "03_ttft_breakdown_tight_vs_roomy.png": draw_ttft(d),
        }.items():
            html.write_text(page(body, w, h), encoding="utf-8")
            run_chrome(chrome, html, "--force-device-scale-factor=3", f"--window-size={w},{h}", f"--screenshot={fig_dir / name}")
            paths.append(fig_dir / name)
    return paths


if __name__ == "__main__":
    for path in draw_figures(RUN_DIR):
        print(path)
