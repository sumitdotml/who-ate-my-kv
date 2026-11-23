"""Minimal production vLLM 0.34.0 smoke test on Qwen/Qwen3-0.6B (BF16).

Runs BOTH --enable-prefix-caching and --disable-prefix-caching against localhost,
capturing startup KV-slot logs, exact streaming TTFT, cached_tokens, and greedy
output equality across:
  1. Turn 1 (cold, 2,048 prompt tokens)
  2. Turn 2 (warm, extending Turn 1's exact token IDs + 512 new tokens)
  3. Turn 2 broken-prefix control (token 0 mutated, same length as Turn 2)

Designed to run inside /content/vllm-venv on a Colab L4 or A100-40GB VM.
"""

from __future__ import annotations

import json
import os
import re
import signal
import subprocess
import time
from pathlib import Path

import httpx
from transformers import AutoTokenizer

MODEL_ID = "Qwen/Qwen3-0.6B"
MODEL_REV = "c1899de289a04d12100db370d81485cdf75e47ca"
KV_BYTES = 7 * 1024**3  # 7.0 GiB exact (design target: ~65,536 slots)
PORT = 8000
BASE_URL = f"http://127.0.0.1:{PORT}"
VLLM_BIN = "/content/vllm-venv/bin/vllm"
OUT_DIR = Path("/content/smoke_results")


def build_token_ids(tokenizer, seed_text: str, target_len: int) -> list[int]:
    ids: list[int] = []
    i = 0
    while len(ids) < target_len:
        chunk = f"{seed_text} segment {i}: def step_{i}(x): return (x * {(i % 13) + 3}) + {i}\n"
        ids.extend(tokenizer.encode(chunk, add_special_tokens=False))
        i += 1
    return ids[:target_len]


def start_vllm(prefix_caching: bool, log_path: Path) -> subprocess.Popen:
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
        "16",
        "--kv-cache-memory-bytes",
        str(KV_BYTES),
        "--enable-prefix-caching" if prefix_caching else "--disable-prefix-caching",
        "--enable-prompt-tokens-details",
        "--host",
        "127.0.0.1",
        "--port",
        str(PORT),
    ]
    log_file = open(log_path, "w", encoding="utf-8")
    proc = subprocess.Popen(
        cmd,
        stdout=log_file,
        stderr=subprocess.STDOUT,
        text=True,
        preexec_fn=os.setsid,
    )
    deadline = time.monotonic() + 240.0
    with httpx.Client(timeout=5.0) as client:
        while time.monotonic() < deadline:
            if proc.poll() is not None:
                log_file.close()
                tail = log_path.read_text(encoding="utf-8")[-3000:]
                raise RuntimeError(f"vLLM exited early (rc={proc.returncode}):\n{tail}")
            try:
                r = client.get(f"{BASE_URL}/health")
                if r.status_code == 200:
                    return proc
            except httpx.HTTPError:
                pass
            time.sleep(1.5)
    stop_vllm(proc)
    raise TimeoutError("Timed out waiting for vLLM /health")


def stop_vllm(proc: subprocess.Popen) -> None:
    if proc.poll() is None:
        os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
        try:
            proc.wait(timeout=20)
        except subprocess.TimeoutExpired:
            os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
            proc.wait(timeout=10)
    time.sleep(2.0)


def parse_kv_lines(log_path: Path) -> list[str]:
    text = log_path.read_text(encoding="utf-8", errors="ignore")
    pat = re.compile(
        r"(KV cache|GPU KV|Available KV|token|block|concurrency|prefix)", re.I
    )
    return [line.strip() for line in text.splitlines() if pat.search(line)][:25]


def stream_completion(prompt_ids: list[int], max_tokens: int = 32) -> dict:
    payload = {
        "model": MODEL_ID,
        "prompt": prompt_ids,
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "ignore_eos": True,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    chunks: list[str] = []
    usage = None
    finish_reason = None
    t_send = time.perf_counter()
    t_first_token = None

    with httpx.Client(timeout=120.0) as client:
        with client.stream("POST", f"{BASE_URL}/v1/completions", json=payload) as resp:
            resp.raise_for_status()
            for line in resp.iter_lines():
                if not line or not line.startswith("data: "):
                    continue
                data_str = line[6:].strip()
                if data_str == "[DONE]":
                    break
                obj = json.loads(data_str)
                if obj.get("usage") is not None:
                    usage = obj["usage"]
                choices = obj.get("choices") or []
                if choices:
                    delta_text = choices[0].get("text") or ""
                    if delta_text:
                        if t_first_token is None:
                            t_first_token = time.perf_counter()
                        chunks.append(delta_text)
                    if choices[0].get("finish_reason") is not None:
                        finish_reason = choices[0]["finish_reason"]

    t_done = time.perf_counter()
    ttft_ms = (
        None if t_first_token is None else round((t_first_token - t_send) * 1000.0, 2)
    )
    total_ms = round((t_done - t_send) * 1000.0, 2)
    details = (usage or {}).get("prompt_tokens_details")
    cached_tokens = None if details is None else details.get("cached_tokens")
    return {
        "prompt_len_sent": len(prompt_ids),
        "ttft_ms": ttft_ms,
        "total_ms": total_ms,
        "usage": usage,
        "cached_tokens": cached_tokens,
        "finish_reason": finish_reason,
        "output_text": "".join(chunks),
    }


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print(f"[smoke] Loading tokenizer {MODEL_ID}@{MODEL_REV[:8]}...")
    tok = AutoTokenizer.from_pretrained(MODEL_ID, revision=MODEL_REV)

    warmup_ids = build_token_ids(tok, "unrelated_warmup_alpha", 256)
    turn1_ids = build_token_ids(tok, "session_one_turn_one_code", 2048)
    turn2_suffix_ids = build_token_ids(tok, "session_one_turn_two_tool_output", 512)
    turn2_warm_ids = turn1_ids + turn2_suffix_ids

    # Broken-prefix control: mutate token 0 to a guaranteed different token ID.
    alt_tok = turn1_ids[0] + 1 if turn1_ids[0] < 100000 else turn1_ids[0] - 1
    turn2_broken_ids = [alt_tok] + turn2_warm_ids[1:]

    summary = {
        "model": MODEL_ID,
        "revision": MODEL_REV,
        "kv_bytes": KV_BYTES,
        "arms": {},
    }

    for arm_name, pc_flag in [("apc_on", True), ("apc_off", False)]:
        log_path = OUT_DIR / f"vllm_{arm_name}.log"
        print(f"\n[smoke] Starting vLLM ({arm_name})...")
        proc = start_vllm(pc_flag, log_path)
        try:
            kv_lines = parse_kv_lines(log_path)
            print(f"[smoke] {arm_name} ready. Key startup lines:")
            for ln in kv_lines:
                if any(
                    k in ln.lower()
                    for k in ["gpu kv", "available kv", "maximum concurrency", "block"]
                ):
                    print("  ", ln)

            _ = stream_completion(warmup_ids, max_tokens=16)
            r_t1 = stream_completion(turn1_ids, max_tokens=32)
            r_t2_warm = stream_completion(turn2_warm_ids, max_tokens=32)
            r_t2_broken = stream_completion(turn2_broken_ids, max_tokens=32)

            summary["arms"][arm_name] = {
                "startup_kv_lines": kv_lines,
                "turn1_cold": r_t1,
                "turn2_warm": r_t2_warm,
                "turn2_broken": r_t2_broken,
            }
            for tag, rec in [
                ("turn1_cold", r_t1),
                ("turn2_warm", r_t2_warm),
                ("turn2_broken", r_t2_broken),
            ]:
                print(
                    f"  {arm_name:7s} | {tag:12s} | prompt={rec['prompt_len_sent']} "
                    f"| cached={rec['cached_tokens']} | ttft={rec['ttft_ms']} ms "
                    f"| total={rec['total_ms']} ms | details={rec['usage'].get('prompt_tokens_details') if rec['usage'] else None}"
                )
        finally:
            stop_vllm(proc)

    # Check greedy output agreement between APC ON and APC OFF
    for tag in ["turn1_cold", "turn2_warm", "turn2_broken"]:
        on_txt = summary["arms"]["apc_on"][tag]["output_text"]
        off_txt = summary["arms"]["apc_off"][tag]["output_text"]
        summary[f"greedy_match_{tag}"] = on_txt == off_txt
        print(f"[smoke] greedy_match[{tag}] = {on_txt == off_txt}")

    out_json = OUT_DIR / "smoke_summary.json"
    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[smoke] Saved {out_json}")


if __name__ == "__main__":
    main()
