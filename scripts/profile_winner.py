from __future__ import annotations

"""
profile_winner.py
-----------------
Profiles baseline and best config using Nsight Systems.
For each run:
  1. Starts vLLM server (wrapped with nsys profile)
  2. Sends exact same workload via bench_client
  3. Saves .nsys-rep trace + client_summary.json

Usage:
  python scripts/profile_winner.py \
    --config configs/t4_qwen3b_fp16_xsxs_c4.json \
    --best-config artifacts/autotune/best_config.json \
    --out-dir artifacts/profile
"""

import argparse
import json
import os
import signal
import subprocess
import time
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Tuple

NSYS_PATH = "/opt/nvidia/nsight-systems/2025.6.1/target-linux-x64/nsys"


# ── helpers ────────────────────────────────────────────────────────────────────

def load_json(p: Path) -> Any:
    return json.loads(p.read_text())

def write_json(p: Path, obj: Any) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(obj, indent=2))

def http_get(url: str, timeout_s: float = 2.0) -> Tuple[int, str]:
    try:
        req = urllib.request.Request(url, method="GET")
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            return resp.getcode(), resp.read(4096).decode("utf-8", errors="ignore")
    except Exception as e:
        return 0, str(e)

def wait_for_ready(host: str, port: int, timeout_s: float) -> Tuple[bool, str]:
    deadline = time.time() + timeout_s
    url = f"http://{host}:{port}/v1/models"
    last = ""
    while time.time() < deadline:
        code, body = http_get(url)
        last = f"code={code} body={body[:200]}"
        if code == 200:
            return True, last
        time.sleep(0.5)
    return False, last

def terminate_process_tree(proc: subprocess.Popen, grace_s: float = 15.0) -> None:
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
        time.sleep(0.3)
    try:
        os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
    except Exception:
        pass

def tail_text(path: Path, max_bytes: int = 4000) -> str:
    if not path.exists():
        return ""
    data = path.read_bytes()
    return (data[-max_bytes:] if len(data) > max_bytes else data).decode("utf-8", errors="ignore")

def print_banner(text: str) -> None:
    print("\n" + "=" * 70)
    print(f"  {text}")
    print("=" * 70)


# ── core profiling run ─────────────────────────────────────────────────────────

def profile_run(
    run_dir: Path,
    label: str,
    cfg: Dict[str, Any],
    extra_flags: List[str],
    num_requests: int,
    warmup_requests: int,
) -> Dict[str, Any]:
    """
    Start vLLM under nsys, send load with bench_client, save trace + summary.
    """
    run_dir.mkdir(parents=True, exist_ok=True)

    host        = cfg["server"]["host"]
    port        = cfg["server"]["port"]
    model_dir   = cfg["server"]["model_dir"]
    dtype       = cfg["server"]["dtype"]
    gpu_mem     = cfg["server"]["gpu_memory_utilization"]
    max_len     = cfg["server"]["max_model_len"]
    startup_to  = cfg["server"].get("startup_timeout_s", 240)
    prompts     = cfg["dataset"]["prompts_jsonl"]
    concurrency = cfg["workload"]["concurrency"]
    max_tokens  = cfg["workload"]["max_new_tokens"]
    temperature = cfg["workload"]["temperature"]
    timeout_s   = cfg["workload"]["timeout_s"]

    nsys_out    = run_dir / "profile_capture"
    nsys_rep    = Path(str(nsys_out) + ".nsys-rep")
    server_log  = run_dir / "server.log"
    client_raw  = run_dir / "client_raw.json"
    summary_path = run_dir / "client_summary.json"

    # vllm serve command (without nsys first — just the plain server args)
    vllm_cmd = [
        "vllm", "serve", model_dir,
        "--host", host,
        "--port", str(port),
        "--dtype", dtype,
        "--gpu-memory-utilization", str(gpu_mem),
        "--max-model-len", str(max_len),
    ] + extra_flags

    # Wrap with nsys
    server_cmd = [
        NSYS_PATH, "profile",
        "--trace=osrt,cuda,nvtx",
        "--sample=none",
        "--cpuctxsw=none",
        "--trace-fork-before-exec=true",
        "--cuda-graph-trace=node",
        "-o", str(nsys_out),
        "--force-overwrite=true",
    ] + vllm_cmd

    print(f"\n  Starting vLLM under nsys for [{label}]...")
    print(f"  Extra flags: {extra_flags or '(none)'}")

    ok = False
    reason = ""
    client_stats: Dict[str, Any] = {}

    with server_log.open("wb") as log_f:
        proc = subprocess.Popen(
            server_cmd,
            stdout=log_f,
            stderr=subprocess.STDOUT,
            preexec_fn=os.setsid,
        )

    try:
        ready, msg = wait_for_ready(host, port, startup_to)
        if not ready:
            reason = f"server_not_ready: {msg}"
            print(f"  ❌ Server failed to start: {msg}")
            return _make_summary(label, ok, reason, server_cmd, client_stats, run_dir, summary_path)

        print(f"  ✅ Server ready. Sending {warmup_requests} warmup + {num_requests} measured requests...")

        bench_cmd = [
            "python", "scripts/bench_client.py",
            "--host", host,
            "--port", str(port),
            "--endpoint", "/v1/chat/completions",
            "--model", model_dir,
            "--prompts", prompts,
            "--num-requests", str(num_requests),
            "--warmup-requests", str(warmup_requests),
            "--concurrency", str(concurrency),
            "--max-new-tokens", str(max_tokens),
            "--temperature", str(temperature),
            "--timeout-s", str(timeout_s),
            "--skip-tokenizer",
            "--out", str(client_raw),
        ]
        subprocess.check_call(bench_cmd)

        raw = json.loads(client_raw.read_text())
        client_stats = raw.get("stats", {})
        ok_requests  = raw.get("ok_requests", 0)

        if ok_requests > 0:
            ok = True
            reason = "ok"
            print(f"  ✅ Benchmark done: p95={client_stats.get('p95_total_ms','N/A')}ms  "
                  f"p95_ttft={client_stats.get('p95_ttft_ms','N/A')}ms")
        else:
            reason = f"client_no_ok_requests: {raw.get('failures_sample', [])[:2]}"
            print(f"  ❌ {reason}")

    except Exception as e:
        reason = f"error: {e}"
        print(f"  ❌ {reason}")

    finally:
        print("  Stopping server (nsys will finalise trace)...")
        terminate_process_tree(proc, grace_s=20.0)
        time.sleep(3)  # let nsys flush the trace

    if nsys_rep.exists():
        print(f"  ✅ Trace saved: {nsys_rep}")
    else:
        print(f"  ⚠️  Trace not found at {nsys_rep} — nsys may have failed")

    return _make_summary(label, ok, reason, server_cmd, client_stats, run_dir, summary_path)


def _make_summary(label, ok, reason, server_cmd, client_stats, run_dir, summary_path):
    summary = {
        "label":        label,
        "ok":           ok,
        "reason":       reason,
        "server_cmd":   server_cmd,
        "client_stats": client_stats,
        "run_dir":      str(run_dir),
    }
    summary_path.write_text(json.dumps(summary, indent=2))
    return summary


# ── comparison table ───────────────────────────────────────────────────────────

def print_comparison(baseline: Dict, best: Dict) -> None:
    b = baseline.get("client_stats", {})
    w = best.get("client_stats", {})

    def pct(bv, wv, higher_better=False):
        try:
            bv, wv = float(bv), float(wv)
            if bv == 0:
                return "N/A"
            delta = ((wv - bv) / bv * 100) if higher_better else ((bv - wv) / bv * 100)
            sign = "✅" if delta > 0 else ("⚠️ " if delta < 0 else "➡️ ")
            return f"{delta:+.3f}% {sign}"
        except Exception:
            return "N/A"

    print("\n" + "─" * 68)
    print(f"  {'Metric':<22} {'Baseline':>14} {'Best':>14} {'Improvement':>14}")
    print("─" * 68)
    rows = [
        ("p95_total_ms",  "P95 Latency (ms)", False),
        ("p95_ttft_ms",   "P95 TTFT (ms)",    False),
        ("p50_total_ms",  "P50 Latency (ms)", False),
        ("decode_tok_s",  "Decode (tok/s)",   True),
        ("wall_s",        "Wall time (s)",    False),
    ]
    for key, label, hb in rows:
        bv = b.get(key, "N/A")
        wv = w.get(key, "N/A")
        bv_s = f"{bv:.6f}" if isinstance(bv, float) else str(bv)
        wv_s = f"{wv:.6f}" if isinstance(wv, float) else str(wv)
        print(f"  {label:<22} {bv_s:>14} {wv_s:>14} {pct(bv, wv, hb):>14}")
    print("─" * 68)


# ── main ───────────────────────────────────────────────────────────────────────

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config",      required=True, help="Main pipeline config JSON")
    ap.add_argument("--best-config", required=True, help="best_config.json from autotune")
    ap.add_argument("--out-dir",     default="artifacts/profile")
    args = ap.parse_args()

    if not Path(NSYS_PATH).exists():
        raise SystemExit(f"nsys not found at {NSYS_PATH}")

    cfg         = load_json(Path(args.config))
    best_cfg    = load_json(Path(args.best_config))
    out_dir     = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    num_requests    = int(cfg["workload"]["num_requests"])
    warmup_requests = int(cfg["workload"]["warmup_requests"])

    winner_flags = best_cfg.get("flags", [])

    print_banner("PROFILING: BASELINE vs BEST CONFIG")
    print(f"Workload : {num_requests} measured + {warmup_requests} warmup")
    print(f"Prompts  : {cfg['dataset']['prompts_jsonl']}")
    print(f"Best flags: {winner_flags or '(none — baseline is best)'}")

    # ── Run 1: Baseline ────────────────────────────────────────────────
    print_banner("RUN 1 / 2 — BASELINE (no extra flags)")
    baseline_result = profile_run(
        run_dir         = out_dir / "baseline",
        label           = "baseline",
        cfg             = cfg,
        extra_flags     = [],
        num_requests    = num_requests,
        warmup_requests = warmup_requests,
    )

    # ── Run 2: Best ────────────────────────────────────────────────────
    print_banner("RUN 2 / 2 — BEST CONFIG")
    best_result = profile_run(
        run_dir         = out_dir / "best",
        label           = "best",
        cfg             = cfg,
        extra_flags     = winner_flags,
        num_requests    = num_requests,
        warmup_requests = warmup_requests,
    )

    # ── Comparison ─────────────────────────────────────────────────────
    print_banner("PROFILING COMPLETE — COMPARISON")
    print_comparison(baseline_result, best_result)

    # ── Save combined report ───────────────────────────────────────────
    report = {
        "baseline": baseline_result,
        "best":     best_result,
        "winner_flags": winner_flags,
    }
    write_json(out_dir / "profile_report.json", report)

    print(f"\n📁 Files written:")
    print(f"   ✅  {out_dir}/baseline/profile_capture.nsys-rep")
    print(f"   ✅  {out_dir}/best/profile_capture.nsys-rep")
    print(f"   ✅  {out_dir}/profile_report.json")
    print(f"\n🔬 Open both .nsys-rep files in Nsight Systems GUI to compare.")


if __name__ == "__main__":
    main()
