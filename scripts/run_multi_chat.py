"""Run the 16-chat 10-turn prefix-caching benchmark on production vLLM 0.34.0.

I load the frozen user prompts from ``prompts/16_chats_10_turns.json`` and run
16 independent chats in synchronized rounds with at most 4 requests in flight
at once::

    Round t (t = 1..10):
      snapshot /metrics (before)
      launch 16 chats for Turn t gated by asyncio.Semaphore(max_in_flight=4)
        each chat sends Turn t prompt -> receives live 128-token reply + metrics
      wait for all 16 chats to finish Round t (round barrier)
      snapshot /metrics (after) -> record round deltas

Each budget (Tight 7.0 GiB or Roomy 14.0 GiB) runs counterbalanced Cache ON and
Cache OFF repeats with fresh ``vllm serve`` restarts between branches, plus an
optional forced-miss run that swaps token 0 on Turns 2..10.

Examples::

    $ python3 -m scripts.run_multi_chat --self-test
    $ python3 -m scripts.run_multi_chat --budget tight --repeats 1 --out-dir results/multi_chat_check
"""

import argparse
import asyncio
import json
import os
import subprocess
import sys
import time
from pathlib import Path

from scripts.run_ten_turn import build_rotated_arm_schedule
from scripts.run_two_turn import (
    BASE_URL,
    BLOCK_SIZE,
    MAX_NEW_TOKENS,
    MODEL_ID,
    MODEL_REV,
    PORT,
    VLLM_BIN,
    build_next_turn_and_expected_cache,
    fetch_metrics,
    parse_kv_lines,
    sha256_token_ids,
    stop_vllm,
)

# mapping each budget name to (kv_cache_memory_bytes, verified_kv_slots_on_a100_40gb)
BUDGETS: dict[str, tuple[int, int]] = {"tight": (7 * 1024**3, 65_536), "roomy": (14 * 1024**3, 131_072)}

DEFAULT_MAX_IN_FLIGHT = 4
DEFAULT_REPEATS = 3
DEFAULT_PROMPTS_PATH = Path(__file__).resolve().parent.parent / "prompts" / "16_chats_10_turns.json"
DEFAULT_OUT_DIR = Path(os.environ.get("OUT_DIR", "/content/multi_chat_results"))

# starting at token ID 3000 so the warmup shares no first block with any chat
WARMUP_PROMPT_IDS = list(range(3000, 3256))

# per-request timings vLLM attaches to the final SSE chunk (--enable-per-request-metrics)
SERVER_TIMING_FIELDS = ("time_to_first_token_ms", "queue_time_ms", "generation_time_ms", "mean_itl_ms", "tokens_per_second")


def load_prompts_dataset(path: Path) -> dict:
    """Load and validate the frozen 16-chat prompt dataset from JSON.

    Args:
        path: Path to ``prompts/16_chats_10_turns.json``.

    Returns:
        Parsed dataset dict containing top-level metadata and ``sessions``.
    """
    dataset = json.loads(path.read_text(encoding="utf-8"))
    sessions = dataset["sessions"]
    returning_turns = dataset["turns"] - 1
    if len(sessions) != dataset["num_sessions"]:
        raise ValueError(f"Expected {dataset['num_sessions']} sessions, found {len(sessions)}")
    for session in sessions:
        sid = session["session_id"]
        if len(session["turn1_ids"]) != dataset["turn1_prompt_len"]:
            raise ValueError(f"{sid}: Turn 1 has {len(session['turn1_ids'])} tokens")
        suffix_lens = [len(suffix) for suffix in session["turn_suffixes"]]
        if suffix_lens != [dataset["turn_suffix_len"]] * returning_turns:
            raise ValueError(f"{sid}: unexpected follow-up lengths {suffix_lens}")
        if len(session["broken_prefix_token0_ids"]) != returning_turns:
            raise ValueError(f"{sid}: need {returning_turns} broken-prefix token IDs")
    return dataset


def prepare_turn_prompt(
    session: dict,
    turn: int,
    prev_prompt_ids: list[int] | None,
    prev_output_ids: list[int] | None,
    forced_miss: bool = False,
    block_size: int = BLOCK_SIZE,
) -> tuple[list[int], int]:
    """Build the exact token-ID prompt and expected cached prefix for one turn.

    Args:
        session: One session entry from ``prompts/16_chats_10_turns.json``.
        turn: 1-based turn index (``1..turns``).
        prev_prompt_ids: Previous turn prompt token IDs (``None`` on Turn 1).
        prev_output_ids: Live greedy reply token IDs from previous turn (``None`` on Turn 1).
        forced_miss: True to overwrite token 0 on Turns 2..10 with the session's
            unique ``broken_prefix_token0_ids[turn - 2]`` ID.
        block_size: KV block size in tokens. Default: ``16``.

    Returns:
        Tuple of ``(prompt_ids, expected_cached_tokens)``.
    """
    if turn == 1:
        return session["turn1_ids"].copy(), 0
    assert prev_prompt_ids is not None, "prev_prompt_ids must be a list of integers"
    assert prev_output_ids is not None, "prev_output_ids must be a list of integers"

    next_prompt_ids, expected_cached_tokens = build_next_turn_and_expected_cache(
        prev_prompt_ids=prev_prompt_ids, prev_output_ids=prev_output_ids, new_suffix_ids=session["turn_suffixes"][turn - 2], block_size=block_size
    )
    if forced_miss:
        next_prompt_ids[0] = session["broken_prefix_token0_ids"][turn - 2]
        expected_cached_tokens = 0
    return next_prompt_ids, expected_cached_tokens


def start_vllm_multi(prefix_caching: bool, kv_bytes: int, log_path: Path) -> subprocess.Popen:
    """Launch a fresh local ``vllm serve`` process with per-request metrics enabled.

    Args:
        prefix_caching: True for ``--enable-prefix-caching``, False for
            ``--disable-prefix-caching``.
        kv_bytes: Explicit ``--kv-cache-memory-bytes`` value (7 GiB or 14 GiB).
        log_path: File path where combined stdout and stderr get written.

    Returns:
        Running ``subprocess.Popen`` handle for the server process group.
    """
    import httpx

    cmd = [
        VLLM_BIN,
        "serve",
        MODEL_ID,
        "--revision",
        MODEL_REV,
        "--dtype",
        "bfloat16",
        "--max-model-len",
        "16384",
        "--block-size",
        str(BLOCK_SIZE),
        "--kv-cache-memory-bytes",
        str(kv_bytes),
        "--enable-prefix-caching" if prefix_caching else "--disable-prefix-caching",
        "--enable-prompt-tokens-details",
        "--enable-per-request-metrics",
        "--host",
        "127.0.0.1",
        "--port",
        str(PORT),
    ]
    log_file = open(log_path, "w", encoding="utf-8")
    # putting vLLM in its own process group so stop_vllm cleans up child workers cleanly
    proc = subprocess.Popen(cmd, stdout=log_file, stderr=subprocess.STDOUT, text=True, preexec_fn=os.setsid)
    deadline = time.monotonic() + 240.0
    with httpx.Client(timeout=5.0) as client:
        while time.monotonic() < deadline:
            if proc.poll() is not None:
                log_file.close()
                tail = log_path.read_text(encoding="utf-8")[-3000:]
                raise RuntimeError(f"vLLM exited early (rc={proc.returncode}):\n{tail}")
            try:
                if client.get(f"{BASE_URL}/health").status_code == 200:
                    return proc
            except httpx.HTTPError:
                pass
            time.sleep(1.5)
    stop_vllm(proc)
    raise TimeoutError("Timed out waiting for vLLM /health")


async def stream_completion_async(client, prompt_ids: list[int], max_tokens: int = MAX_NEW_TOKENS) -> dict:
    """Send one async streaming ``/v1/completions`` request and collect timings.

    Args:
        client: Shared ``httpx.AsyncClient`` pointing at ``BASE_URL``.
        prompt_ids: Exact integer token IDs to send as the prompt.
        max_tokens: Exact output length (``ignore_eos=True``). Default: ``128``.

    Returns:
        Dict with hashes, output token IDs, ``cached_tokens`` (keeping ``None``
        distinct from ``0``), client ``ttft_ms`` / ``total_ms``, and the
        server-side per-request timings listed in ``SERVER_TIMING_FIELDS``.
    """
    payload = {
        "model": MODEL_ID,
        "prompt": prompt_ids,
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "ignore_eos": True,
        "return_token_ids": True,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    output_token_ids: list[int] = []
    usage = None
    server_metrics = None
    finish_reason = None
    t_first_token = None
    t_send = time.perf_counter()

    async with client.stream("POST", f"{BASE_URL}/v1/completions", json=payload) as resp:
        resp.raise_for_status()
        async for line in resp.aiter_lines():
            if not line.startswith("data: "):
                continue
            data_str = line[6:].strip()
            if data_str == "[DONE]":
                break
            obj = json.loads(data_str)
            if obj.get("usage") is not None:
                usage = obj["usage"]
            # reading server metrics from the final chunk, which carries empty `choices`
            if obj.get("metrics") is not None:
                server_metrics = obj["metrics"]
            choices = obj.get("choices") or []
            if choices:
                c0 = choices[0]
                if c0.get("text") and t_first_token is None:
                    t_first_token = time.perf_counter()
                tids = c0.get("token_ids")
                if isinstance(tids, list) and tids:
                    output_token_ids.extend(tids)
                if c0.get("finish_reason") is not None:
                    finish_reason = c0["finish_reason"]
    t_done = time.perf_counter()

    details = (usage or {}).get("prompt_tokens_details")
    # preserving None when cached_tokens is omitted instead of coercing to 0
    cached_tokens = None if details is None else details.get("cached_tokens")
    record = {
        "prompt_len_sent": len(prompt_ids),
        "prompt_sha256": sha256_token_ids(prompt_ids),
        "ttft_ms": (None if t_first_token is None else round((t_first_token - t_send) * 1000.0, 2)),
        "total_ms": round((t_done - t_send) * 1000.0, 2),
        "cached_tokens": cached_tokens,
        "completion_tokens": (usage or {}).get("completion_tokens"),
        "output_token_ids": output_token_ids,
        "output_token_ids_len": len(output_token_ids),
        "output_token_ids_sha256": sha256_token_ids(output_token_ids),
        "finish_reason": finish_reason,
    }
    # keeping the server timings exactly as vLLM reports them (None when omitted)
    for name in SERVER_TIMING_FIELDS:
        record[name] = (server_metrics or {}).get(name)
    return record


def compute_round_metrics(before: dict[str, float], after: dict[str, float]) -> dict:
    """Compute the change in vLLM's ``/metrics`` counters over one round.

    vLLM's Prometheus counters only go up from server start, so the change over
    a round is ``after - before`` for each counter. vLLM ``v0.34.0`` adds to
    them in ``vllm/v1/metrics/loggers.py``:

    - ``preemptions``: `L1259-L1261 <https://github.com/vllm-project/vllm/blob/v0.34.0/vllm/v1/metrics/loggers.py#L1259-L1261>`_
    - ``prefix_cache_queries`` and ``prefix_cache_hits``: `L1167-L1172 <https://github.com/vllm-project/vllm/blob/v0.34.0/vllm/v1/metrics/loggers.py#L1167-L1172>`_
    - ``prefill_kv_computed_tokens``: `L1311-L1317 <https://github.com/vllm-project/vllm/blob/v0.34.0/vllm/v1/metrics/loggers.py#L1311-L1317>`_

    .. note::
        ``prefill_kv_computed_tokens`` is the prompt length minus the cached
        tokens, and vLLM only records it once a request finishes. Reading
        ``after`` while requests are still running undercounts it.

    Args:
        before (dict[str, float]): cumulative counters read right before the
            round starts.
        after (dict[str, float]): cumulative counters read right after every
            chat finishes the round.

    Returns:
        Change in ``preemptions``, ``prefill_kv_computed_tokens``,
        ``prefix_cache_hits`` and ``prefix_cache_queries`` over the round.
    """
    mapping = {
        "vllm:num_preemptions_total": "preemptions",
        "vllm:request_prefill_kv_computed_tokens_sum": "prefill_kv_computed_tokens",
        "vllm:prefix_cache_hits_total": "prefix_cache_hits",
        "vllm:prefix_cache_queries_total": "prefix_cache_queries",
    }
    return {val: after[key] - before[key] for key, val in mapping.items()}


async def run_arm_rounds_async(sessions: list[dict], turns: int, max_in_flight: int, forced_miss: bool, client) -> tuple[list[dict], list[dict]]:
    """Run every chat through every turn, in rounds, on one server.

    All chats move forward together in rounds. In round ``t``, every chat sends
    its Turn ``t`` prompt via :func:`stream_completion_async`, and no chat
    starts Turn ``t + 1`` until all of them have finished Turn ``t``. Inside a
    round, at most ``max_in_flight`` requests are at the server at the same
    time. The other chats wait for a free slot.

    :func:`fetch_metrics` is read once right before each round and once right
    after its last request finishes, so the change in the counters covers
    exactly that round's requests.

    Args:
        sessions (list[dict]): chats from ``prompts/16_chats_10_turns.json``,
            one dict per chat.
        turns (int): number of rounds to run, one turn per chat per round.
        max_in_flight (int): most requests allowed at the server at once.
        forced_miss (bool): if ``True``, swap token 0 on Turns 2 to ``turns`` so
            no returning turn can reuse cached history.
        client: shared ``httpx.AsyncClient`` passed to
            :func:`stream_completion_async`.

    Returns:
        A tuple ``(request_records, round_summaries)``.

        - ``request_records``: one dict per request (one chat, one turn), so
          ``len(sessions) * turns`` in total. Each is the dict
          :func:`stream_completion_async` returned plus ``session_id``,
          ``turn`` and ``expected_cached_tokens``.
        - ``round_summaries``: one dict per round, so ``turns`` in total. Each
          holds ``turn`` and the four counter changes from
          :func:`compute_round_metrics`.
    """
    # storing each chat's latest (prompt_ids, output_token_ids) so turn t+1 can extend turn t
    history = {}
    for session in sessions:
        history[session["session_id"]] = (None, None)

    # capping how many requests can be open at vLLM at the same time
    sem = asyncio.Semaphore(max_in_flight)

    async def run_one_chat(session: dict, turn: int) -> dict:
        session_id = session["session_id"]
        prev_prompt_ids, prev_output_ids = history[session_id]
        prompt_ids, expected_cached_tokens = prepare_turn_prompt(
            session=session, turn=turn, prev_prompt_ids=prev_prompt_ids, prev_output_ids=prev_output_ids, forced_miss=forced_miss
        )

        # waiting for one of the `max_in_flight` slots before sending the request
        async with sem:
            reply = await stream_completion_async(client, prompt_ids)

        # saving the prompt we sent and the live reply we got back for the next turn
        history[session_id] = (prompt_ids, reply["output_token_ids"])
        return {**reply, "session_id": session_id, "turn": turn, "expected_cached_tokens": expected_cached_tokens}

    request_records: list[dict] = []
    round_summaries: list[dict] = []

    for turn in range(1, turns + 1):
        # reading server-wide /metrics right before this round starts (0 requests in flight)
        before = fetch_metrics()

        # starting all chats for this turn and waiting until every single one finishes
        coros = [run_one_chat(session, turn) for session in sessions]
        round_records = await asyncio.gather(*coros)

        # reading /metrics only after all chats finish so every request's counters are recorded
        after = fetch_metrics()

        request_records.extend(round_records)
        round_summaries.append({"turn": turn, **compute_round_metrics(before, after)})

    return request_records, round_summaries


def verify_run(
    request_results: list[dict],
    round_summaries: list[dict],
    kv_slot_lines: dict[str, list[str]],
    expected_kv_slots: int,
    budget: str,
    forced_miss: bool = False,
    expected_completion_tokens: int = MAX_NEW_TOKENS,
) -> dict:
    """Check the five validity gates from ``docs/protocol.md`` on collected results.

    Args:
        request_results: Per-request dicts (the rows written to ``results.jsonl``).
        round_summaries: Per-round Prometheus delta dicts (the rows written to ``round_summaries.jsonl``).
        kv_slot_lines: Mapping from run label to startup KV log lines (``summary.json["kv_slot_lines"]``).
        expected_kv_slots: Expected GPU KV cache token slots (65,536 or 131,072).
        budget: Budget label (``"tight"`` or ``"roomy"``).
        forced_miss: True when checking a forced-miss control run.
        expected_completion_tokens: Required output tokens per request. Default: ``128``.

    Returns:
        Dict summarizing pass/fail status for each check plus any hash mismatches.
    """
    kv_target = f"GPU KV cache size: {expected_kv_slots:,} tokens"
    has_expected_kv_slots = bool(kv_slot_lines)
    for lines in kv_slot_lines.values():
        if not any(kv_target in line for line in lines):
            has_expected_kv_slots = False

    has_exact_output_lengths = bool(request_results)
    for result in request_results:
        if result["completion_tokens"] != expected_completion_tokens or result["finish_reason"] != "length":
            has_exact_output_lengths = False

    total_preemptions = sum(summary["preemptions"] for summary in round_summaries)

    has_zero_hits_when_cache_off = True
    has_all_cache_counts = True
    has_full_cache_on_roomy = True

    for result in request_results:
        if result["arm"] == "apc_off" and result["cached_tokens"] != 0:
            has_zero_hits_when_cache_off = False
        if result["arm"] in ("apc_on", "forced_miss") and result["cached_tokens"] is None:
            has_all_cache_counts = False
        if budget == "roomy" and not forced_miss and result["arm"] == "apc_on" and result["cached_tokens"] != result["expected_cached_tokens"]:
            has_full_cache_on_roomy = False

    has_zero_preemptions_on_roomy = (total_preemptions == 0) if budget == "roomy" and not forced_miss else True

    has_zero_hits_on_forced_miss = True
    if forced_miss:
        for result in request_results:
            if result["turn"] >= 2 and result["cached_tokens"] != 0:
                has_zero_hits_on_forced_miss = False

    prompt_hashes_by_turn = {}
    output_hashes_by_turn = {}
    for result in request_results:
        chat_turn = (result["session_id"], result["turn"])
        prompt_hashes_by_turn.setdefault(chat_turn, set()).add(result["prompt_sha256"])
        output_hashes_by_turn.setdefault(chat_turn, set()).add(result["output_token_ids_sha256"])

    prompt_mismatches = []
    output_mismatches = []
    for session_id, turn in sorted(prompt_hashes_by_turn):
        if len(prompt_hashes_by_turn[(session_id, turn)]) > 1:
            prompt_mismatches.append(f"{session_id}:T{turn}")
        if len(output_hashes_by_turn[(session_id, turn)]) > 1:
            output_mismatches.append(f"{session_id}:T{turn}")
    are_hashes_matching = not prompt_mismatches and not output_mismatches

    is_valid = (
        has_expected_kv_slots
        and has_exact_output_lengths
        and has_zero_hits_when_cache_off
        and has_all_cache_counts
        and has_full_cache_on_roomy
        and has_zero_preemptions_on_roomy
        and has_zero_hits_on_forced_miss
    )
    return {
        "has_expected_kv_slots": has_expected_kv_slots,
        "has_exact_output_lengths": has_exact_output_lengths,
        "has_zero_hits_when_cache_off": has_zero_hits_when_cache_off,
        "has_all_cache_counts": has_all_cache_counts,
        "has_full_cache_on_roomy": has_full_cache_on_roomy,
        "has_zero_preemptions_on_roomy": has_zero_preemptions_on_roomy,
        "has_zero_hits_on_forced_miss": has_zero_hits_on_forced_miss,
        "total_preemptions": total_preemptions,
        "prompt_mismatches": prompt_mismatches,
        "output_mismatches": output_mismatches,
        "are_hashes_matching": are_hashes_matching,
        "is_valid": is_valid,
    }


def run_self_test() -> None:
    """Run local CPU checks for dataset loading, prompt building, rounds, and verification."""
    print("[self-test] Checking load_prompts_dataset...")
    dataset = load_prompts_dataset(DEFAULT_PROMPTS_PATH)
    sessions = dataset["sessions"]
    assert len(sessions) == 16 and dataset["turns"] == 10
    print("  PASS")

    print("[self-test] Checking prepare_turn_prompt...")
    s1 = sessions[0]
    # standing in for a live 128-token reply with IDs no frozen prompt uses
    fake_reply = list(range(500_000, 500_000 + MAX_NEW_TOKENS))
    t1, cached1 = prepare_turn_prompt(s1, 1, None, None)
    assert t1 == s1["turn1_ids"] and t1 is not s1["turn1_ids"] and cached1 == 0
    t2, cached2 = prepare_turn_prompt(s1, 2, t1, fake_reply)
    assert t2 == t1 + fake_reply + s1["turn_suffixes"][0], "Turn 2 order is wrong"
    assert (len(t2), cached2) == (2560, 2160), (len(t2), cached2)
    t3, cached3 = prepare_turn_prompt(s1, 3, t2, fake_reply)
    assert (len(t3), cached3) == (3072, 2672), (len(t3), cached3)
    m1, _ = prepare_turn_prompt(s1, 1, None, None, forced_miss=True)
    assert m1 == s1["turn1_ids"], "forced_miss must leave Turn 1 alone"
    m2, miss2 = prepare_turn_prompt(s1, 2, t1, fake_reply, forced_miss=True)
    assert m2[0] == s1["broken_prefix_token0_ids"][0], "Turn 2 token 0 not swapped"
    assert m2[1:] == t2[1:], "forced_miss must only change token 0"
    m3, miss3 = prepare_turn_prompt(s1, 3, m2, fake_reply, forced_miss=True)
    assert m3[0] == s1["broken_prefix_token0_ids"][1], "Turn 3 needs its own token 0"
    assert (miss2, miss3) == (0, 0), (miss2, miss3)
    print("  PASS")

    print("[self-test] Checking compute_round_metrics...")
    before = {
        "vllm:num_preemptions_total": 0.0,
        "vllm:request_prefill_kv_computed_tokens_sum": 100.0,
        "vllm:prefix_cache_hits_total": 10.0,
        "vllm:prefix_cache_queries_total": 50.0,
    }
    after = {
        "vllm:num_preemptions_total": 1.0,
        "vllm:request_prefill_kv_computed_tokens_sum": 612.0,
        "vllm:prefix_cache_hits_total": 2170.0,
        "vllm:prefix_cache_queries_total": 2610.0,
    }
    deltas = compute_round_metrics(before, after)
    assert deltas["preemptions"] == 1.0, deltas
    assert deltas["prefill_kv_computed_tokens"] == 512.0, deltas
    assert deltas["prefix_cache_hits"] == 2160.0, deltas
    assert deltas["prefix_cache_queries"] == 2560.0, deltas
    print("  PASS")

    print("[self-test] Checking run_arm_rounds_async...")
    # holding the prompt length of every request that is "running" right now
    running: list[int] = []
    max_in_flight_seen = 0
    sent_lens: list[int] = []
    snapshots = 0

    from unittest.mock import patch

    async def fake_send(_client, prompt_ids: list[int]) -> dict:
        nonlocal max_in_flight_seen
        # every turn has its own prompt length, so mixed lengths mean two rounds overlapped
        assert all(n == len(prompt_ids) for n in running), f"a {len(prompt_ids)}-token turn started while {running} were still running"
        running.append(len(prompt_ids))
        max_in_flight_seen = max(max_in_flight_seen, len(running))
        sent_lens.append(len(prompt_ids))
        # yielding so other chats get a chance to start while this one is "running"
        await asyncio.sleep(0.002)
        running.remove(len(prompt_ids))
        return {
            "prompt_len_sent": len(prompt_ids),
            "output_token_ids": fake_reply,
            "cached_tokens": 0,
            "completion_tokens": MAX_NEW_TOKENS,
            "finish_reason": "length",
        }

    def fake_metrics() -> dict[str, float]:
        nonlocal snapshots
        # a snapshot taken while a request is still running means the round barrier leaked
        assert not running, f"/metrics read with {len(running)} requests in flight"
        snapshots += 1
        return dict.fromkeys(before, float(snapshots))

    this_mod = sys.modules[__name__]
    with patch.object(this_mod, "stream_completion_async", fake_send), patch.object(this_mod, "fetch_metrics", fake_metrics):
        records, round_summaries = asyncio.run(run_arm_rounds_async(sessions=sessions[:6], turns=3, max_in_flight=4, forced_miss=False, client=None))
    assert max_in_flight_seen == 4, f"peak in flight was {max_in_flight_seen}"
    assert sent_lens == [2048] * 6 + [2560] * 6 + [3072] * 6, sent_lens
    assert snapshots == 6 and len(round_summaries) == 3, (snapshots, round_summaries)
    for turn, summary in enumerate(round_summaries, start=1):
        assert summary["turn"] == turn, summary
        # fake_metrics goes up by 1.0 per snapshot, so every round delta is 1.0
        assert summary["preemptions"] == 1.0, summary
        assert summary["prefill_kv_computed_tokens"] == 1.0, summary
    assert len({(r["session_id"], r["turn"]) for r in records}) == 18
    for r in records:
        assert r["expected_cached_tokens"] == (0, 2160, 2672)[r["turn"] - 1], r
    print("  PASS")

    print("[self-test] Checking verify_run...")
    roomy_kv_logs = {
        "roomy_r1_apc_on": ["GPU KV cache size: 131,072 tokens, Maximum concurrency: 8.00x"],
        "roomy_r1_apc_off": ["GPU KV cache size: 131,072 tokens, Maximum concurrency: 8.00x"],
    }
    clean_records = [
        {
            "session_id": "session_01",
            "turn": 2,
            "arm": "apc_on",
            "completion_tokens": MAX_NEW_TOKENS,
            "finish_reason": "length",
            "cached_tokens": 2160,
            "expected_cached_tokens": 2160,
            "prompt_sha256": "p_hash",
            "output_token_ids_sha256": "o_hash",
        },
        {
            "session_id": "session_01",
            "turn": 2,
            "arm": "apc_off",
            "completion_tokens": MAX_NEW_TOKENS,
            "finish_reason": "length",
            "cached_tokens": 0,
            "expected_cached_tokens": 0,
            "prompt_sha256": "p_hash",
            "output_token_ids_sha256": "o_hash",
        },
    ]
    clean_rounds = [{"turn": 2, "preemptions": 0.0}]
    clean_report = verify_run(clean_records, clean_rounds, roomy_kv_logs, expected_kv_slots=131_072, budget="roomy")
    assert clean_report["is_valid"] is True and clean_report["are_hashes_matching"] is True, clean_report

    flipped_records = [clean_records[0], {**clean_records[1], "output_token_ids_sha256": "o_hash_flipped"}]
    flipped_report = verify_run(flipped_records, clean_rounds, roomy_kv_logs, expected_kv_slots=131_072, budget="roomy")
    assert flipped_report["is_valid"] is True, flipped_report
    assert flipped_report["are_hashes_matching"] is False and flipped_report["output_mismatches"] == ["session_01:T2"], flipped_report

    missing_cache_records = [{**clean_records[0], "cached_tokens": None}, clean_records[1]]
    missing_report = verify_run(missing_cache_records, clean_rounds, roomy_kv_logs, expected_kv_slots=131_072, budget="roomy")
    assert missing_report["has_all_cache_counts"] is False and missing_report["is_valid"] is False, missing_report

    tight_kv_logs = {"tight_r1_apc_on": ["GPU KV cache size: 65,536 tokens, Maximum concurrency: 4.00x"]}
    tight_preempt_report = verify_run(
        [{**clean_records[0], "cached_tokens": 512}], [{"turn": 2, "preemptions": 2.0}], tight_kv_logs, expected_kv_slots=65_536, budget="tight"
    )
    assert tight_preempt_report["is_valid"] is True and tight_preempt_report["total_preemptions"] == 2.0, tight_preempt_report

    forced_miss_bad = verify_run(
        [{**clean_records[0], "arm": "forced_miss", "cached_tokens": 16, "expected_cached_tokens": 0}],
        clean_rounds,
        tight_kv_logs,
        expected_kv_slots=65_536,
        budget="tight",
        forced_miss=True,
    )
    assert forced_miss_bad["has_zero_hits_on_forced_miss"] is False and forced_miss_bad["is_valid"] is False, forced_miss_bad
    print("  PASS")
    print("[self-test] All checks passed.")


async def run_arm_live(
    sessions: list[dict], turns: int, max_in_flight: int, budget: str, arm: str, repeat: int, forced_miss: bool
) -> tuple[list[dict], list[dict]]:
    """Run one arm against the live local server (warmup first, then all rounds).

    Args:
        sessions: Session dicts to run.
        turns: Number of turns per session.
        max_in_flight: Maximum concurrent requests.
        budget: Budget label (``"tight"`` or ``"roomy"``).
        arm: Branch label (``"apc_on"``, ``"apc_off"``, or ``"forced_miss"``).
        repeat: 1-based repeat index.
        forced_miss: True to swap token 0 on Turns 2..10.

    Returns:
        Tuple of ``(request_records, round_summaries)``.
    """
    import httpx

    async with httpx.AsyncClient(timeout=300.0) as client:
        # sending one unrelated prompt first and throwing its result away
        await stream_completion_async(client, WARMUP_PROMPT_IDS, max_tokens=16)

        records, round_summaries = await run_arm_rounds_async(
            sessions=sessions, turns=turns, max_in_flight=max_in_flight, forced_miss=forced_miss, client=client
        )
        run_tags = {"budget": budget, "arm": arm, "repeat": repeat, "forced_miss": forced_miss}
        record_tags = {**run_tags, "expected_cached_tokens": 0} if arm == "apc_off" else run_tags
        return [{**r, **record_tags} for r in records], [{**s, **run_tags} for s in round_summaries]


def run_experiment(args: argparse.Namespace) -> None:
    """Run every scheduled arm on fresh servers and save raw rows plus a summary.

    Args:
        args: Parsed CLI options from ``parse_args``.
    """
    dataset = load_prompts_dataset(args.prompts)
    sessions = dataset["sessions"][: args.sessions]
    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    budgets = ("tight", "roomy") if args.budget == "both" else (args.budget,)
    # each entry is (budget, repeat, arm, prefix_caching, forced_miss)
    plan = [
        (budget, repeat, arm, prefix_caching, False) for budget in budgets for repeat, arm, prefix_caching in build_rotated_arm_schedule(args.repeats)
    ]
    if args.forced_miss:
        plan.append(("tight", 1, "forced_miss", True, True))

    request_results: list[dict] = []
    round_summaries: list[dict] = []
    kv_slot_lines: dict[str, list[str]] = {}
    results_path = out_dir / "results.jsonl"
    rounds_path = out_dir / "round_summaries.jsonl"

    for budget, repeat, arm, prefix_caching, forced_miss in plan:
        label = f"{budget}_r{repeat}_{arm}"
        log_path = out_dir / f"vllm_{label}.log"
        print(f"\n[multi-chat] Starting vLLM for {label}...")
        proc = start_vllm_multi(prefix_caching, BUDGETS[budget][0], log_path)
        try:
            kv_slot_lines[label] = parse_kv_lines(log_path)
            arm_results, arm_rounds = asyncio.run(run_arm_live(sessions, args.turns, args.max_in_flight, budget, arm, repeat, forced_miss))
        finally:
            stop_vllm(proc)

        for summary in arm_rounds:
            cached = sorted(r["cached_tokens"] for r in arm_results if r["turn"] == summary["turn"] and r["cached_tokens"] is not None)
            print(
                f"  {label} round {summary['turn']:2d} | cached_tokens "
                f"min={cached[0] if cached else None} max={cached[-1] if cached else None} "
                f"| preemptions={summary['preemptions']:.0f}"
            )
        request_results += arm_results
        round_summaries += arm_rounds
        # rewriting both files after every arm so a crash keeps the finished arms
        with open(results_path, "w", encoding="utf-8") as f:
            for result in request_results:
                row = {k: v for k, v in result.items() if k != "output_token_ids"}
                f.write(json.dumps(row) + "\n")
        with open(rounds_path, "w", encoding="utf-8") as f:
            for summary in round_summaries:
                f.write(json.dumps(summary) + "\n")

    verification: dict[str, dict] = {}
    groups = [(budget, False) for budget in budgets]
    if args.forced_miss:
        groups.append(("tight", True))
    for budget, forced_miss in groups:
        name = f"{budget}_forced_miss" if forced_miss else budget

        def in_group(row: dict) -> bool:
            return row["budget"] == budget and row["forced_miss"] is forced_miss

        verification[name] = verify_run(
            request_results=[row for row in request_results if in_group(row)],
            round_summaries=[row for row in round_summaries if in_group(row)],
            kv_slot_lines={
                label: lines for label, lines in kv_slot_lines.items() if label.startswith(budget) and label.endswith("forced_miss") is forced_miss
            },
            expected_kv_slots=BUDGETS[budget][1],
            budget=budget,
            forced_miss=forced_miss,
        )

    summary_path = out_dir / "summary.json"
    summary_path.write_text(
        json.dumps(
            {
                "model": MODEL_ID,
                "revision": MODEL_REV,
                "block_size": BLOCK_SIZE,
                "sessions": len(sessions),
                "turns": args.turns,
                "max_in_flight": args.max_in_flight,
                "repeats": args.repeats,
                "plan": [f"{b}_r{rep}_{arm}" for b, rep, arm, _, _ in plan],
                "total_requests": len(request_results),
                "kv_slot_lines": kv_slot_lines,
                "verification": verification,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"\n[multi-chat] Saved {results_path} ({len(request_results)} rows), {rounds_path}")
    print(f"[multi-chat] Saved {summary_path}")
    print(json.dumps(verification, indent=2))


def parse_args() -> argparse.Namespace:
    """Parse CLI options for local self-test or live GPU benchmark runs."""
    parser = argparse.ArgumentParser(description="Run the 16-chat 10-turn prefix-caching benchmark on vLLM.")
    parser.add_argument(
        "--budget", choices=("tight", "roomy", "both"), default="tight", help="KV cache budget to run (tight=7 GiB, roomy=14 GiB, or both)."
    )
    parser.add_argument("--repeats", type=int, default=DEFAULT_REPEATS, help="Number of counterbalanced ON/OFF repeats per budget.")
    parser.add_argument("--max-in-flight", type=int, default=DEFAULT_MAX_IN_FLIGHT, help="Maximum concurrent requests allowed at once.")
    parser.add_argument("--forced-miss", action="store_true", help="Run the Tight 7 GiB Cache ON forced-miss control (swapping token 0).")
    parser.add_argument("--sessions", type=int, default=16, help="Number of chats to run (fewer for a dry run).")
    parser.add_argument("--turns", type=int, default=10, help="Number of turns per chat (fewer for a dry run).")
    parser.add_argument("--prompts", type=Path, default=DEFAULT_PROMPTS_PATH, help="Path to the frozen 16-chat prompt JSON file.")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR, help="Directory where JSONL traces, startup logs, and summaries get saved.")
    parser.add_argument("--self-test", action="store_true", help="Run local CPU unit checks and exit.")
    return parser.parse_args()


def main() -> None:
    """Entry point for ``scripts/run_multi_chat.py``."""
    args = parse_args()
    if args.self_test:
        run_self_test()
        return

    run_experiment(args)


if __name__ == "__main__":
    main()
