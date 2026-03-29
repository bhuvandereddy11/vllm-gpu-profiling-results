from __future__ import annotations

import argparse
import itertools
import json
import subprocess
import os
from pathlib import Path
from typing import Any, Dict, List, Tuple


def load_json(p: Path) -> Any:
    return json.loads(p.read_text())


def write_json(p: Path, obj: Any) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(obj, indent=2))


def powerset(knobs: List[Dict[str, Any]]) -> List[Tuple[str, List[str], Dict[str, Any]]]:
    """
    All 2^N combos. combo_id is bitstring in knob order.
    Returns: (combo_id, flags_list, assignment)
    """
    combos = []
    n = len(knobs)
    for bits in itertools.product([0, 1], repeat=n):
        combo_id = "".join(str(b) for b in bits)
        flags: List[str] = []
        assignment: Dict[str, Any] = {}
        for b, k in zip(bits, knobs):
            name = k["name"]
            if b == 0:
                assignment[name] = False
                flags += k.get("off_flags", [])
            else:
                assignment[name] = True
                flags += k.get("on_flags", [])
        combos.append((combo_id, flags, assignment))
    return combos


def score(record: Dict[str, Any], primary: str) -> float:
    """
    Lower is better.
    - latency metrics like *_ms  => minimize
    - throughput like *_tok_s    => maximize (negate)
    Invalid runs => +inf
    """
    if not record.get("ok"):
        return float("inf")
    stats = record.get("client_stats") or {}
    v = stats.get(primary)
    if v is None:
        return float("inf")
    try:
        fv = float(v)
    except Exception:
        return float("inf")
    if primary.endswith("_tok_s"):
        return -fv
    return fv


def run_combo(
    out_dir: Path,
    cfg: Dict[str, Any],
    combo_id: str,
    flags: List[str],
    assignment: Dict[str, Any],
    num_requests: int,
) -> Dict[str, Any]:
    run_dir = out_dir / "stage1" / f"combo_{combo_id}"
    run_dir.mkdir(parents=True, exist_ok=True)

    cmd = [
        "python", "scripts/run_once.py",
        "--run-dir", str(run_dir),
        "--model-dir", cfg["server"]["model_dir"],
        "--host", cfg["server"]["host"],
        "--port", str(cfg["server"]["port"]),
        "--dtype", cfg["server"]["dtype"],
        "--gpu-mem-util", str(cfg["server"]["gpu_memory_utilization"]),
        "--max-model-len", str(cfg["server"]["max_model_len"]),
        "--max-num-seqs", str(cfg["server"].get("max_num_seqs", 16)),
        "--server-startup-timeout-s", str(cfg["server"].get("startup_timeout_s", 240)),
        "--prompts", cfg["dataset"]["prompts_jsonl"],
        "--num-requests", str(num_requests),
        "--warmup-requests", str(cfg["workload"]["warmup_requests"]),
        "--concurrency", str(cfg["workload"]["concurrency"]),
        "--max-new-tokens", str(cfg["workload"]["max_new_tokens"]),
        "--temperature", str(cfg["workload"]["temperature"]),
        "--timeout-s", str(cfg["workload"]["timeout_s"]),
        "--server-extra", json.dumps(flags),
    ]

    ok = True
    err = None
    try:
        subprocess.check_call(cmd)
    except subprocess.CalledProcessError as e:
        ok = False
        err = f"run_once_failed: {e}"

    # Read summary written by run_once
    summary_path = run_dir / "client_summary.json"
    if summary_path.exists():
        summary = load_json(summary_path)
        ok = bool(summary.get("ok", False)) and ok
        client_stats = summary.get("client_stats", {})
        reason = summary.get("reason", "")
        server_cmd = summary.get("server_cmd", [])
    else:
        client_stats = {}
        reason = "missing_client_summary"
        server_cmd = []

    return {
        "combo_id": combo_id,
        "assignment": assignment,
        "flags": flags,
        "run_dir": str(run_dir),
        "ok": ok,
        "reason": reason if reason else err,
        "client_stats": client_stats,
        "server_cmd": server_cmd,
    }


def compute_delta(baseline: Dict[str, Any], best: Dict[str, Any]) -> Dict[str, Any]:
    def pct(b: Any, v: Any, higher_better: bool) -> Any:
        try:
            b, v = float(b), float(v)
        except Exception:
            return None
        if b == 0:
            return None
        return round(((v - b) / b * 100.0) if higher_better else ((b - v) / b * 100.0), 3)

    keys = ["p50_total_ms", "p95_total_ms", "p50_ttft_ms", "p95_ttft_ms",
            "decode_tok_s", "wall_s"]
    out: Dict[str, Any] = {}
    for k in keys:
        out[k] = {"baseline": baseline.get(k), "best": best.get(k)}

    out["improvement_pct"] = {
        "p95_total_ms": pct(baseline.get("p95_total_ms"), best.get("p95_total_ms"), False),
        "p95_ttft_ms":  pct(baseline.get("p95_ttft_ms"),  best.get("p95_ttft_ms"),  False),
        "decode_tok_s": pct(baseline.get("decode_tok_s"), best.get("decode_tok_s"), True),
    }
    return out


def print_banner(text: str) -> None:
    print("\n" + "=" * 70)
    print(f"  {text}")
    print("=" * 70)


def print_table(baseline_stats: Dict, best_stats: Dict, delta: Dict) -> None:
    print("\n╔════════════════════════════════════════════════════════════════════╗")
    print("║              PERFORMANCE COMPARISON (vs Baseline)                  ║")
    print("╚════════════════════════════════════════════════════════════════════╝")
    print(f"{'Metric':<22} {'Baseline':>12} {'Best':>12} {'Improvement':>14}")
    print("-" * 62)

    rows = [
        ("p95_total_ms",  "P95 Latency (ms)", False),
        ("p95_ttft_ms",   "P95 TTFT (ms)",    False),
        ("decode_tok_s",  "Decode (tok/s)",   True),
        ("p50_total_ms",  "P50 Latency (ms)", False),
        ("wall_s",        "Wall time (s)",    False),
    ]

    for key, label, higher_better in rows:
        b = baseline_stats.get(key)
        v = best_stats.get(key)
        imp = delta.get("improvement_pct", {}).get(key)
        b_str = f"{b:.2f}" if isinstance(b, float) else str(b)
        v_str = f"{v:.2f}" if isinstance(v, float) else str(v)
        if imp is not None:
            sign = "✅" if imp > 0 else ("⚠️ " if imp < 0 else "➡️ ")
            imp_str = f"{imp:+.2f}% {sign}"
        else:
            imp_str = "N/A"
        print(f"  {label:<20} {b_str:>12} {v_str:>12} {imp_str:>14}")

    print("-" * 62)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/optimizations.json")
    ap.add_argument("--out-dir", default="artifacts/autotune")
    args = ap.parse_args()

    cfg = load_json(Path(args.config))
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    primary      = cfg["metrics"]["primary"]
    screening_n  = int(cfg["experiment"]["screening_requests"])
    top_k        = int(cfg["experiment"]["top_k_final"])
    knobs        = cfg["knobs"]
    combos       = powerset(knobs)
    baseline_id  = "0" * len(knobs)

    print_banner("GPU INFERENCE AUTOTUNING")
    print(f"Primary metric : {primary}")
    print(f"Combinations   : {len(combos)}  (2^{len(knobs)} knobs)")
    print(f"Requests/combo : {screening_n} measured + 3 warmup (not counted)")
    print(f"Baseline combo : {baseline_id} (all knobs OFF)")

    history_path = out_dir / "history.jsonl"
    results: List[Dict[str, Any]] = []

    print_banner("SCREENING ALL COMBINATIONS")
    print(f"Running {len(combos)} combos × {screening_n} requests ...\n")

    for i, (combo_id, flags, assignment) in enumerate(combos, 1):
        print(f"[{i}/{len(combos)}] combo_{combo_id} ...", end=" ", flush=True)
        rec = run_combo(
            out_dir=out_dir,
            cfg=cfg,
            combo_id=combo_id,
            flags=flags,
            assignment=assignment,
            num_requests=screening_n,
        )
        rec["score"] = score(rec, primary)
        results.append(rec)

        if rec["ok"]:
            p95 = rec["client_stats"].get(primary, "N/A")
            print(f"✅  {primary}={p95}")
        else:
            print(f"❌  {rec.get('reason', 'unknown')}")

        with history_path.open("a") as f:
            f.write(json.dumps(rec) + "\n")

    # ── Sort & summarise ────────────────────────────────────────────────
    sorted_results = sorted(results, key=lambda r: r["score"])
    valid          = [r for r in sorted_results if r["ok"]]
    baseline_rec   = next((r for r in results if r["combo_id"] == baseline_id), None)

    print(f"\n✅  Screening complete: {len(valid)}/{len(combos)} valid configurations")

    if not baseline_rec:
        raise SystemExit("ERROR: baseline combo not found — something is very wrong.")

    # ── Top-K table ─────────────────────────────────────────────────────
    top_k_results = valid[:top_k]
    print(f"\nTop {len(top_k_results)} configurations:")
    for rank, r in enumerate(top_k_results, 1):
        p95 = r["client_stats"].get(primary, "N/A")
        marker = " ← BASELINE" if r["combo_id"] == baseline_id else ""
        print(f"  {rank}. combo_{r['combo_id']}: {primary}={p95}{marker}")
        print(f"     flags: {r['flags']}")

    # ── Winner & delta ───────────────────────────────────────────────────
    winner = valid[0] if valid else baseline_rec
    baseline_stats = baseline_rec.get("client_stats", {})
    best_stats     = winner.get("client_stats", {})
    delta          = compute_delta(baseline_stats, best_stats)

    print_banner("AUTOTUNING COMPLETE — FINAL REPORT")
    print(f"\nWINNER : combo_{winner['combo_id']}")
    print(f"Flags  : {' '.join(winner['flags']) or '(none — baseline is best)'}")
    print_table(baseline_stats, best_stats, delta)

    # ── Write outputs ────────────────────────────────────────────────────
    best_config = {
        "combo_id":          winner["combo_id"],
        "flags":             winner["flags"],
        "assignment":        winner["assignment"],
        "client_stats":      best_stats,
        "baseline_stats":    baseline_stats,
        "delta":             delta,
        "workload": {
            "isl":         cfg["workload"].get("isl", "unknown"),
            "osl":         cfg["workload"].get("osl", "unknown"),
            "concurrency": cfg["workload"]["concurrency"],
            "requests":    screening_n,
        },
    }

    leaderboard = {
        "primary_metric":     primary,
        "total_combos":       len(combos),
        "valid_combos":       len(valid),
        "top_results":        sorted_results[:min(10, len(sorted_results))],
        "baseline":           baseline_rec,
        "winner":             winner,
    }

    report = {
        "primary_metric":   primary,
        "baseline_combo_id": baseline_id,
        "winner_combo_id":  winner["combo_id"],
        "winner_flags":     winner["flags"],
        "baseline_stats":   baseline_stats,
        "best_stats":       best_stats,
        "delta":            delta,
    }

    write_json(out_dir / "best_config.json",  best_config)
    write_json(out_dir / "leaderboard.json",  leaderboard)
    write_json(out_dir / "report.json",       report)
    write_json(out_dir / "baseline.json",     baseline_rec)

    print("\n📁 Files written:")
    for f in ["best_config.json", "leaderboard.json", "report.json", "baseline.json"]:
        print(f"   ✅  {out_dir}/{f}")

    if winner["flags"]:
        print(f"\n🎯  To use the best config:")
        print(f"   vllm serve {cfg['server']['model_dir']} \\")
        for flag in winner["flags"]:
            print(f"     {flag} \\")
    else:
        print("\n🎯  Baseline (no extra flags) is already optimal for this workload.")


if __name__ == "__main__":
    main()