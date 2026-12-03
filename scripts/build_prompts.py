"""Prepare the inputs and KV-cache capacity table for the 16-chat experiment.

I run 16 independent 10-turn chats in parallel on one GPU. Each chat starts at
2,048 tokens and grows by 512 tokens per turn (128 model reply tokens plus 384
new user/tool tokens). Because this script runs on CPU without a GPU, the JSON
file saves only the pieces we know ahead of time --- each user's starting
prompt and 9 follow-up chunks. When the GPU runner executes later, it catches
the model's 128 reply tokens and glues them in between::

    Turn 1 (2,048 tokens)
      [ User 1 start: 2,048 ]  <-- saved in JSON
      vLLM generates -> [ Reply 1: 128 ]  <-- generated live on GPU

    Turn 2 (2,560 tokens)
      [ User 1 start: 2,048 ] + [ Reply 1: 128 ] + [ Follow-up 1: 384 ]
        ^ saved in JSON           ^ from GPU         ^ saved in JSON

This script also saves 9 distinct token-0 IDs per user for the broken-prefix
control and prints a round-by-round KV-cache capacity table showing when the
16 growing chats outgrow the tight 7.0 GiB pool.

Examples::

    $ python3 scripts/build_prompts.py --self-test
    $ uv run python scripts/build_prompts.py --out prompts/16_chats_10_turns.json
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Callable
from pathlib import Path

# adding script directory to sys.path so imports work both as a script and as a module
sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_two_turn import (  # noqa: E402
    BLOCK_SIZE,
    MAX_NEW_TOKENS,
    MODEL_ID,
    MODEL_REV,
    TURN1_PROMPT_LEN,
    TURN_SUFFIX_LEN,
    build_token_ids,
    sha256_token_ids,
)

DEFAULT_NUM_SESSIONS = 16
DEFAULT_TURNS = 10
MAX_MODEL_LEN = 16_384

# holding verified 7.0 GiB A100-40GB slot count and hand-calculated 14.0 GiB target
TIGHT_KV_SLOTS = 65_536
ROOMY_KV_SLOTS = 131_072
BROKEN_PREFIX_START_ID = 2_000
DEFAULT_VOCAB_SIZE = 100_000


def validate_dimensions(
    num_sessions: int,
    turns: int,
    turn1_len: int = TURN1_PROMPT_LEN,
    gen_len: int = MAX_NEW_TOKENS,
    suffix_len: int = TURN_SUFFIX_LEN,
    block_size: int = BLOCK_SIZE,
    max_model_len: int = MAX_MODEL_LEN,
) -> None:
    """Validate workload dimensions before building prompts or writing files.

    Args:
        num_sessions: Number of independent chats to generate.
        turns: Total turns per chat.
        turn1_len: Token count for each Turn 1 prompt. Default: ``2048``.
        gen_len: Output tokens generated per turn. Default: ``128``.
        suffix_len: New user/tool tokens appended on each Turn 2..N.
            Default: ``384``.
        block_size: Tokens per vLLM KV-cache block. Default: ``16``.
        max_model_len: Maximum context length configured on vLLM.
            Default: ``16384``.
    """
    if num_sessions < 1:
        raise ValueError(f"num_sessions must be >= 1, got {num_sessions}")
    if turns < 1:
        raise ValueError(f"turns must be >= 1, got {turns}")
    if block_size < 1:
        raise ValueError(f"block_size must be >= 1, got {block_size}")
    if turn1_len < block_size:
        raise ValueError(
            f"turn1_len ({turn1_len}) must be >= block_size ({block_size})"
        )
    if gen_len < 1 or suffix_len < 1:
        raise ValueError(
            f"gen_len ({gen_len}) and suffix_len ({suffix_len}) must be >= 1"
        )

    final_turn_total = turn1_len + (turns - 1) * (gen_len + suffix_len) + gen_len
    if final_turn_total > max_model_len:
        raise ValueError(
            f"Turn {turns} needs {final_turn_total} tokens, exceeding max_model_len ({max_model_len})"
        )


def build_independent_sessions(
    build_ids_fn: Callable[[str, int], list[int]],
    num_sessions: int = DEFAULT_NUM_SESSIONS,
    turns: int = DEFAULT_TURNS,
    turn1_len: int = TURN1_PROMPT_LEN,
    suffix_len: int = TURN_SUFFIX_LEN,
    block_size: int = BLOCK_SIZE,
    vocab_size: int = DEFAULT_VOCAB_SIZE,
    forbidden_token_ids: set[int] | None = None,
) -> list[dict]:
    """Build starting prompts, follow-up prompts, and broken-prefix IDs for each user.

    Every user gets their own Turn 1 prompt (2,048 tokens) and 9 follow-up
    prompts (384 tokens each). I check that no two users start with the same
    first 16 tokens (Block 0), because vLLM matches cached prefixes starting
    from Block 0 and a match there would let two separate users share KV cache.

    For the broken-prefix control run, changing token 0 forces a full cache
    miss while keeping the prompt the exact same length. Each returning turn
    gets a different replacement ID so Turn 3 cannot get a cache hit on Turn 2::

        Turn 2 broken -> [ 2000, tok_1, tok_2, ... ]  (misses Turn 1)
        Turn 3 broken -> [ 2001, tok_1, tok_2, ... ]  (misses Turn 2 too)

    Args:
        build_ids_fn: Function ``(seed_text, target_len) -> list[int]`` that
            builds exact-length token IDs from a seed label, e.g.
            ``("session_01_turn_01_context", 2048) -> [5920, 62, 15, 16, ...]``
            (2,048 Qwen3 token IDs from ``build_token_ids`` in ``run_two_turn.py``).
            Passed in so local self-tests can use fake ints without loading a
            Hugging Face tokenizer.
        num_sessions: Number of independent chats to generate. Default: ``16``.
        turns: Total turns per chat (1 starting prompt plus ``turns - 1``
            follow-ups). Default: ``10``.
        turn1_len: Token count for each Turn 1 prompt. Default: ``2048``.
        suffix_len: Token count for each Turn 2..N follow-up prompt.
            Default: ``384``.
        block_size: Tokens per vLLM KV-cache block. Default: ``16``.
        vocab_size: Tokenizer vocabulary size (all chosen IDs stay below this
            number). Default: ``100000``.
        forbidden_token_ids: Optional token IDs (like special tokens) to skip
            when picking replacement IDs. Default: ``None``.

    Returns:
        List of ``num_sessions`` dicts, one per user.

    Examples::

        >>> sessions = build_independent_sessions(build_fn, num_sessions=16, turns=10)
        >>> sessions[0]
        {
            'session_id': 'session_01',
            'turn1_ids': [5920, 62, 15, 16, ...],       # 2,048 ints
            'turn1_sha256': '2df517a05665cb24...',
            'turn_suffixes': [[5920, ...], ...],         # 9 lists of 384 ints
            'turn_suffixes_sha256': ['74eef9a5...', ...],
            'broken_prefix_token0_ids': [2000, 2001, ..., 2008],
        }
    """
    validate_dimensions(
        num_sessions=num_sessions,
        turns=turns,
        turn1_len=turn1_len,
        suffix_len=suffix_len,
        block_size=block_size,
    )
    sessions: list[dict] = []
    seen_block0: dict[tuple[int, ...], str] = {}

    for session_idx in range(1, num_sessions + 1):
        session_id = f"session_{session_idx:02d}"

        # giving every session its own Turn 1 seed so Block 0 stays isolated
        turn1_ids = build_ids_fn(f"{session_id}_turn_01_context", turn1_len)
        if len(turn1_ids) != turn1_len:
            raise ValueError(
                f"{session_id} turn 1 returned {len(turn1_ids)} tokens, expected {turn1_len}"
            )

        # checking the first 16 IDs because a shared cache prefix needs a matching Block 0
        block0 = tuple(turn1_ids[:block_size])
        if block0 in seen_block0:
            raise ValueError(f"{session_id} shares Block 0 with {seen_block0[block0]}")
        seen_block0[block0] = session_id

        # prebuilding Turn 2..N user/tool suffixes while replies come from vLLM at runtime
        suffixes: list[list[int]] = []
        for turn_idx in range(2, turns + 1):
            suffix_ids = build_ids_fn(
                f"{session_id}_turn_{turn_idx:02d}_tool_output", suffix_len
            )
            if len(suffix_ids) != suffix_len:
                raise ValueError(
                    f"{session_id} turn {turn_idx} suffix returned {len(suffix_ids)} tokens, expected {suffix_len}"
                )
            suffixes.append(suffix_ids)

        sessions.append(
            {
                "session_id": session_id,
                "turn1_ids": turn1_ids,
                "turn1_sha256": sha256_token_ids(turn1_ids),
                "turn_suffixes": suffixes,
                "turn_suffixes_sha256": [sha256_token_ids(s) for s in suffixes],
            }
        )

    # drawing one globally fresh token 0 per returning turn so broken-prefix turns never hit each other
    returns_per_session = turns - 1
    total_returns = num_sessions * returns_per_session

    # merging special tokens and every user's real token 0 into one skip-set
    special_ids = forbidden_token_ids or set()
    original_tok0s = {s["turn1_ids"][0] for s in sessions}
    blocked_ids = special_ids | original_tok0s
    fresh_tok0_ids: list[int] = []
    for token_id in range(BROKEN_PREFIX_START_ID, vocab_size):
        if token_id not in blocked_ids:
            fresh_tok0_ids.append(token_id)
            if len(fresh_tok0_ids) == total_returns:
                break
    if len(fresh_tok0_ids) < total_returns:
        raise ValueError(
            f"Need {total_returns} valid replacement token IDs below vocab_size ({vocab_size}), found {len(fresh_tok0_ids)}"
        )

    for idx, session in enumerate(sessions):
        start = idx * returns_per_session
        session["broken_prefix_token0_ids"] = fresh_tok0_ids[
            start : start + returns_per_session
        ]

    return sessions


def compute_turn_capacity_table(
    kv_slots: int,
    num_sessions: int = DEFAULT_NUM_SESSIONS,
    turns: int = DEFAULT_TURNS,
    turn1_len: int = TURN1_PROMPT_LEN,
    gen_len: int = MAX_NEW_TOKENS,
    suffix_len: int = TURN_SUFFIX_LEN,
    block_size: int = BLOCK_SIZE,
) -> list[dict]:
    """Check round by round whether all 16 chats still fit inside ``kv_slots``.

    vLLM's KV cache acts like one shared shelf holding ``kv_slots`` tokens. All
    16 users finish Round 1, then Round 2, and so on. On Turn 1, User 1 sends
    2,048 tokens and gets 128 reply tokens. vLLM stops right after sampling
    token 128 without running another forward pass on it, so only 2,175 tokens
    have KV written. That takes 136 blocks (2,176 slots) while decoding, and
    leaves 135 full blocks (2,160 slots) that Turn 2 can reuse::

        Shared tight shelf (7.0 GiB = 65,536 token slots)
          Round 1 -> 16 x 2,160 = 34,560 slots  [########........]  53%
          Round 4 -> 16 x 3,696 = 59,136 slots  [##############..]  90%
          Round 5 -> 16 x 4,208 = 67,328 slots  [################!] 103% -> overflows

    Crossing 65,536 at Round 5 means all 16 finished histories cannot all fit
    at the same time entering Round 6, so vLLM has to evict older blocks. Two
    small details sit around these numbers. First, while 4 requests are
    actively decoding near the end of Round 10 alongside 12 finished
    histories, those 4 active chats each hold one extra 16-slot partial block
    (``12 * 6,768 + 4 * 6,784 = 108,352`` slots vs. ``108,288`` finished
    reusable slots). Second, vLLM reserves 1 null block out of 65,536
    (``65,520`` usable slots). Neither changes the Round 5 crossing.

    Args:
        kv_slots: Total KV token slots reported or budgeted for the vLLM pool.
        num_sessions: Number of independent chats sharing the pool.
            Default: ``16``.
        turns: Total turns per chat. Default: ``10``.
        turn1_len: Turn 1 prompt length in tokens. Default: ``2048``.
        gen_len: Output tokens generated on each turn. Default: ``128``.
        suffix_len: New user/tool tokens appended on each Turn 2..N.
            Default: ``384``.
        block_size: Tokens per vLLM KV-cache block. Default: ``16``.

    Returns:
        List of ``turns`` dicts, one per round.

    Examples::

        >>> rows = compute_turn_capacity_table(65_536)
        >>> rows[4]
        {
            'turn': 5,
            'prompt_tokens': 4096,
            'max_reusable_tokens_after_turn': 4208,
            'total_reusable_demand': 67328,
            'kv_slots': 65536,
            'demand_ratio': 1.027,
            'exceeds_pool': True,
        }
    """
    if kv_slots < 1:
        raise ValueError(f"kv_slots must be >= 1, got {kv_slots}")
    validate_dimensions(
        num_sessions=num_sessions,
        turns=turns,
        turn1_len=turn1_len,
        gen_len=gen_len,
        suffix_len=suffix_len,
        block_size=block_size,
    )

    rows: list[dict] = []
    tokens_added_per_turn = gen_len + suffix_len

    for turn_idx in range(1, turns + 1):
        prompt_tokens = turn1_len + (turn_idx - 1) * tokens_added_per_turn

        # excluding the final reply token because decoding stops before its KV is computed
        tokens_with_kv = prompt_tokens + gen_len - 1

        # counting only full blocks that the next turn could reuse
        max_reusable = (tokens_with_kv // block_size) * block_size

        # summing finished reusable histories across all sessions at the round barrier
        total_reusable_demand = num_sessions * max_reusable
        demand_ratio = round(total_reusable_demand / kv_slots, 3)

        rows.append(
            {
                "turn": turn_idx,
                "prompt_tokens": prompt_tokens,
                "max_reusable_tokens_after_turn": max_reusable,
                "total_reusable_demand": total_reusable_demand,
                "kv_slots": kv_slots,
                "demand_ratio": demand_ratio,
                "exceeds_pool": total_reusable_demand > kv_slots,
            }
        )

    return rows


def format_capacity_table(label: str, rows: list[dict], num_sessions: int) -> str:
    """Format a turn capacity table into an aligned plain-text table.

    Args:
        label: Short name for the KV-cache pool (e.g. ``Tight 7.0 GiB``).
        rows: Output rows from ``compute_turn_capacity_table``.
        num_sessions: Session count used to build ``rows``.

    Returns:
        Multi-line string ready to print to stdout.
    """
    demand_col = f"{num_sessions}-sess demand"
    lines = [
        f"\n{label} (pool = {rows[0]['kv_slots']:,} KV token slots):",
        f"  Turn | Prompt/sess | Reusable/sess | {demand_col:>14s} | Demand/Cap | Status",
        "  -----+-------------+---------------+----------------+------------+----------------------",
    ]
    for r in rows:
        status = "EXCEEDS POOL" if r["exceeds_pool"] else "within reported slots"
        lines.append(
            f"  T{r['turn']:02d}  | {r['prompt_tokens']:11,d} | "
            f"{r['max_reusable_tokens_after_turn']:13,d} | "
            f"{r['total_reusable_demand']:14,d} | {r['demand_ratio']:10.3f} | {status}"
        )
    return "\n".join(lines)


def run_self_test() -> None:
    """Run local unit checks on CPU without a GPU or model download."""
    print("[self-test] Checking build_independent_sessions...")

    def fake_build_ids(seed_text: str, target_len: int) -> list[int]:
        # building deterministic synthetic token IDs from seed_text bytes
        base = (
            sum((idx + 1) * ord(ch) for idx, ch in enumerate(seed_text)) % 50000 + 100
        )
        return [base + (i % 1000) for i in range(target_len)]

    sessions = build_independent_sessions(
        fake_build_ids,
        num_sessions=16,
        turns=10,
        forbidden_token_ids={2000, 2001},
    )
    assert len(sessions) == 16, f"Expected 16 sessions, got {len(sessions)}"
    assert sessions[0]["session_id"] == "session_01"
    assert sessions[-1]["session_id"] == "session_16"
    assert all(len(s["turn1_ids"]) == 2048 for s in sessions)
    assert all(len(s["turn_suffixes"]) == 9 for s in sessions)
    assert all(len(suf) == 384 for s in sessions for suf in s["turn_suffixes"])
    assert all(len(s["broken_prefix_token0_ids"]) == 9 for s in sessions)
    assert all(
        tok0 not in {2000, 2001}
        for s in sessions
        for tok0 in s["broken_prefix_token0_ids"]
    )

    # verifying all 16 original roots and all 144 broken-prefix roots are pairwise distinct
    all_block0s = {tuple(s["turn1_ids"][:16]) for s in sessions}
    for s in sessions:
        tail = tuple(s["turn1_ids"][1:16])
        for tok0 in s["broken_prefix_token0_ids"]:
            all_block0s.add((tok0, *tail))
    assert len(all_block0s) == 16 + 16 * 9, (
        "All original and broken-prefix Block 0 entries must be unique"
    )

    # checking that colliding Block 0 prefixes raise ValueError
    try:
        build_independent_sessions(lambda _seed, n: [42] * n, num_sessions=2, turns=2)
    except ValueError:
        pass
    else:
        raise AssertionError("Expected ValueError when two sessions share Block 0")

    # checking that invalid dimensions, short outputs, and vocab exhaustion raise ValueError
    for bad_call in (
        lambda: build_independent_sessions(fake_build_ids, num_sessions=0, turns=2),
        lambda: build_independent_sessions(fake_build_ids, num_sessions=2, turns=0),
        lambda: build_independent_sessions(fake_build_ids, num_sessions=1, turns=30),
        lambda: build_independent_sessions(
            lambda _seed, _n: [1, 2, 3], num_sessions=1, turns=2
        ),
        lambda: build_independent_sessions(
            fake_build_ids, num_sessions=2, turns=3, vocab_size=2002
        ),
    ):
        try:
            bad_call()
        except ValueError:
            pass
        else:
            raise AssertionError("Expected ValueError for invalid workload input")
    print("  PASS")

    print("[self-test] Checking compute_turn_capacity_table...")
    tight = compute_turn_capacity_table(TIGHT_KV_SLOTS)
    assert len(tight) == 10
    assert tight[0]["prompt_tokens"] == 2048
    assert tight[0]["max_reusable_tokens_after_turn"] == 2160
    assert tight[0]["total_reusable_demand"] == 34560
    assert tight[3]["exceeds_pool"] is False
    assert tight[4]["exceeds_pool"] is True
    assert tight[4]["total_reusable_demand"] == 67328
    assert tight[9]["prompt_tokens"] == 6656
    assert tight[9]["total_reusable_demand"] == 108288

    roomy = compute_turn_capacity_table(ROOMY_KV_SLOTS)
    assert all(not r["exceeds_pool"] for r in roomy), (
        "Roomy 14 GiB pool must fit all 10 turns"
    )
    print("  PASS")

    print(format_capacity_table("Tight 7.0 GiB (verified A100-40GB)", tight, 16))
    print(format_capacity_table("Roomy 14.0 GiB (hand-calculated)", roomy, 16))
    print("\nAll local self-tests passed.")


def generate_and_save(out_path: Path, num_sessions: int, turns: int) -> Path:
    """Build the frozen multi-session workload with the pinned tokenizer and save it.

    Args:
        out_path: Destination JSON file path.
        num_sessions: Number of independent chats to generate.
        turns: Turns per chat.

    Returns:
        Path to the written JSON workload file.
    """
    validate_dimensions(num_sessions=num_sessions, turns=turns)

    from transformers import AutoTokenizer

    print(f"\n[prompts] Loading tokenizer {MODEL_ID}@{MODEL_REV[:8]}...")
    tok = AutoTokenizer.from_pretrained(MODEL_ID, revision=MODEL_REV)
    special_ids = set(tok.all_special_ids)

    sessions = build_independent_sessions(
        lambda seed, n: build_token_ids(tok, seed, n),
        num_sessions=num_sessions,
        turns=turns,
        vocab_size=tok.vocab_size,
        forbidden_token_ids=special_ids,
    )
    tight_table = compute_turn_capacity_table(
        TIGHT_KV_SLOTS, num_sessions=num_sessions, turns=turns
    )
    roomy_table = compute_turn_capacity_table(
        ROOMY_KV_SLOTS, num_sessions=num_sessions, turns=turns
    )

    payload = {
        "model": MODEL_ID,
        "revision": MODEL_REV,
        "block_size": BLOCK_SIZE,
        "num_sessions": num_sessions,
        "turns": turns,
        "turn1_prompt_len": TURN1_PROMPT_LEN,
        "max_new_tokens": MAX_NEW_TOKENS,
        "turn_suffix_len": TURN_SUFFIX_LEN,
        "kv_slots_metadata": {
            "tight_7gib": {
                "kv_slots": TIGHT_KV_SLOTS,
                "source": "verified_a100_40gb_startup_log",
            },
            "roomy_14gib": {
                "kv_slots": ROOMY_KV_SLOTS,
                "source": "hand_calculated_from_byte_budget",
            },
        },
        "capacity_tables": {
            "tight_7gib": tight_table,
            "roomy_14gib": roomy_table,
        },
        "sessions": sessions,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload), encoding="utf-8")

    print(
        format_capacity_table(
            "Tight 7.0 GiB (verified A100-40GB)", tight_table, num_sessions
        )
    )
    print(
        format_capacity_table(
            "Roomy 14.0 GiB (hand-calculated)", roomy_table, num_sessions
        )
    )
    print(f"\n[prompts] Saved {num_sessions}x{turns} frozen prompts -> {out_path}")
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Build frozen multi-chat prompts")
    parser.add_argument(
        "--self-test", action="store_true", help="Run local unit checks without a GPU"
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Output JSON path (defaults to prompts/<S>_chats_<T>_turns.json)",
    )
    parser.add_argument(
        "--sessions",
        type=int,
        default=DEFAULT_NUM_SESSIONS,
        help="Number of chats",
    )
    parser.add_argument(
        "--turns", type=int, default=DEFAULT_TURNS, help="Turns per chat"
    )
    args = parser.parse_args()
    if args.self_test:
        run_self_test()
    else:
        out_path = args.out or Path(
            f"prompts/{args.sessions}_chats_{args.turns}_turns.json"
        )
        generate_and_save(out_path, args.sessions, args.turns)


if __name__ == "__main__":
    main()
