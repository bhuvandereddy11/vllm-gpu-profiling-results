from __future__ import annotations

import argparse
import json
import os
import signal
import subprocess
import time
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


def http_get(url: str, timeout_s: float = 2.0) -> Tuple[int, str]:
    try:
        req = urllib.request.Request(url, method="GET")
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            code = resp.getcode()
            body = resp.read(4096).decode("utf-8", errors="ignore")
            return code, body
    except Exception as e:
        return 0, str(e)


def wait_for_ready(host: str, port: int, timeout_s: float) -> Tuple[bool, str]:
    deadline = time.time() + timeout_s
    url = f"http://{host}:{port}/v1/models"
    last = ""
    while time.time() < deadline:
        code, body = http_get(url, timeout_s=2.0)
        last = f"code={code} body={body[:200]}"
        if code == 200:
            return True, last
        time.sleep(0.5)
    return False, last


def terminate_process_tree(proc: subprocess.Popen, grace_s: float = 12.0) -> None:
    if proc.poll() is not None:
        return
    try:
        os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
    except Exception:
        pass
    t0 = time.time()
    while time.time() - t0 < grace_s:
        if proc.poll() is not None:
            return
        time.sleep(0.2)
    try:
        os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
    except Exception:
        pass


@dataclass
class RunResult:
    ok: bool
    reason: str
    server_cmd: List[str]
    server_stdout_tail: str
    server_stderr_tail: str
    client_stats: Dict[str, Any]


def tail_text(path: Path, max_bytes: int = 4000) -> str:
    if not path.exists():
        return ""
    data = path.read_bytes()
    if len(data) <= max_bytes:
        return data.decode("utf-8", errors="ignore")
    return data[-max_bytes:].decode("utf-8", errors="ignore")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--dtype", default="float16")
    ap.add_argument("--gpu-mem-util", type=float, default=0.85)
    ap.add_argument("--max-model-len", type=int, default=2048)
    ap.add_argument("--max-num-seqs", type=int, default=16)
    ap.add_argument("--prompts", required=True)
    ap.add_argument("--num-requests", type=int, default=28)
    ap.add_argument("--warmup-requests", type=int, default=3)
    ap.add_argument("--concurrency", type=int, default=1)
    ap.add_argument("--max-new-tokens", type=int, default=128)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--timeout-s", dest="timeout_s", type=float, default=600.0)
    ap.add_argument("--server-startup-timeout-s", type=float, default=240.0)
    ap.add_argument("--server-extra", default="[]")
    args = ap.parse_args()

    run_dir = Path(args.run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)

    server_stdout = run_dir / "server_stdout.log"
    server_stderr = run_dir / "server_stderr.log"
    client_out    = run_dir / "client_raw.json"
    client_summary = run_dir / "client_summary.json"

    try:
        extra_flags = json.loads(args.server_extra)
        if not isinstance(extra_flags, list):
            raise ValueError("server-extra must be a JSON list")
        extra_flags = [str(x) for x in extra_flags]
    except Exception as e:
        raise SystemExit(f"Bad --server-extra: {e}")

    ok = False
    reason = ""
    client_stats: Dict[str, Any] = {}

    server_cmd = [
        "vllm", "serve", args.model_dir,
        "--host", args.host,
        "--port", str(args.port),
        "--dtype", args.dtype,
        "--gpu-memory-utilization", str(args.gpu_mem_util),
        "--max-model-len", str(args.max_model_len),
        "--max-num-seqs", str(args.max_num_seqs),
    ] + extra_flags

    with server_stdout.open("wb") as out_f, server_stderr.open("wb") as err_f:
        proc = subprocess.Popen(
            server_cmd,
            stdout=out_f,
            stderr=err_f,
            preexec_fn=os.setsid,
        )

    try:
        ready, ready_msg = wait_for_ready(args.host, args.port, args.server_startup_timeout_s)
        if not ready:
            reason = f"server_not_ready: {ready_msg}"
            return

        bench_cmd = [
            "python", "scripts/bench_client.py",
            "--host", args.host,
            "--port", str(args.port),
            "--endpoint", "/v1/chat/completions",
            "--model", args.model_dir,
            "--prompts", args.prompts,
            "--num-requests", str(args.num_requests),
            "--warmup-requests", str(args.warmup_requests),
            "--concurrency", str(args.concurrency),
            "--max-new-tokens", str(args.max_new_tokens),
            "--temperature", str(args.temperature),
            "--timeout-s", str(args.timeout_s),
            "--skip-tokenizer",
            "--out", str(client_out),
        ]
        subprocess.check_call(bench_cmd)

        raw = json.loads(client_out.read_text())
        client_stats = raw.get("stats", {})

        # ok_requests lives at the top level of the raw JSON (not nested under "run")
        ok_requests = raw.get("ok_requests", 0)

        if ok_requests and ok_requests > 0:
            ok = True
            reason = "ok"
        else:
            ok = False
            reason = f"client_no_ok_requests: {raw.get('failures_sample', [])[:3]}"

    finally:
        terminate_process_tree(proc, grace_s=12.0)

        summary = RunResult(
            ok=ok,
            reason=reason,
            server_cmd=server_cmd,
            server_stdout_tail=tail_text(server_stdout),
            server_stderr_tail=tail_text(server_stderr),
            client_stats=client_stats,
        )
        client_summary.write_text(json.dumps(summary.__dict__, indent=2))
        print(f"✅ Wrote {client_summary}")
        print(json.dumps(client_stats, indent=2))


if __name__ == "__main__":
    main()