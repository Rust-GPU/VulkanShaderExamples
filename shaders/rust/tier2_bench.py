#!/usr/bin/env python3
"""Tier-2 GPU benchmark runner for the rust compute shaders (Rust-GPU/rust-gpu#315).

Drives `ash-bench` (from https://github.com/botBehavior/rustgpu-bench) over the
compute-shader manifest, captures per-pipeline driver statistics and GPU
timestamps, and (optionally) compares deterministic pipeline stats against a
committed baseline.

Deterministic (gate-able): pipeline_executables[].stats (register count, binary
size, stack, etc.) as reported by VK_KHR_pipeline_executable_properties.
Non-deterministic (report-only): batch_ms_* / per_dispatch_ms_median; on a busy
GPU these can swing 33-46% RSD, so pin an otherwise idle card for comparisons.

Usage:
  python3 tier2_bench.py --ash-bench /path/to/ash-bench [options]

Examples:
  python3 tier2_bench.py --ash-bench ./ash-bench --manifest tier2.json --output results.json --markdown
  python3 tier2_bench.py --ash-bench ./ash-bench --capture-baseline tier2_baseline.json --gpu 0
  python3 tier2_bench.py --ash-bench ./ash-bench --baseline tier2_baseline.json --gpu 0
"""

import argparse
import json
import os
import platform
import shlex
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path


def load_json(path):
    return json.loads(Path(path).read_text())


def run(cmd, cwd=None):
    proc = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True)
    return proc.returncode, proc.stdout, proc.stderr


def find_ash_bench(arg):
    candidates = []
    if arg:
        candidates.append(arg)
    env = os.environ.get("ASH_BENCH")
    if env:
        candidates.append(env)
    candidates.append("ash-bench")
    for c in candidates:
        rc, out, _ = run([c, "--help"])
        if rc == 0 or "ash-bench" in (out + _).lower() or "bench" in (out + _).lower():
            return c
    return None


def probe(ash_bench):
    # ash-bench probe prints JSON to stdout
    rc, out, err = run([ash_bench, "probe"])
    if rc != 0:
        return None, (err or out).strip()
    out = out.strip()
    # probe may print non-JSON preamble; find the JSON object/array
    for i, ch in enumerate(out):
        if ch in "[{":
            try:
                return json.loads(out[i:]), None
            except json.JSONDecodeError:
                break
    # some builds print one JSON object per line
    try:
        return json.loads(out), None
    except json.JSONDecodeError:
        return None, f"probe did not return JSON: {out[:400]}"


def normalize_stats(pipeline_executables):
    """Deterministic subset: name/description + stat name->value per executable.

    We key by executable name; if names are empty/duplicated we fall back to
    index. Only the stats map is compared (ordering-independent).
    """
    norm = []
    for i, exe in enumerate(pipeline_executables or []):
        stats = {}
        for s in exe.get("stats", []):
            name = s.get("name") or s.get("key") or f"stat_{len(stats)}"
            stats[name] = s.get("value")
        norm.append({
            "name": exe.get("name") or f"exec_{i}",
            "subgroup_size": exe.get("subgroup_size"),
            "stats": stats,
        })
    return norm


def compare_stats(case_name, expected, actual):
    diffs = []
    if len(expected) != len(actual):
        diffs.append(f"{case_name}: pipeline executable count differs (baseline {len(expected)} vs actual {len(actual)})")
    # compare by name when unique, else by index
    by_name = len({e.get("name") for e in expected}) == len(expected) == len({a.get("name") for a in actual}) == len(actual)
    if by_name:
        a_map = {a.get("name"): a for a in actual}
        for e in expected:
            a = a_map.get(e.get("name"))
            if a is None:
                diffs.append(f"{case_name}: missing pipeline executable '{e.get('name')}'")
                continue
            if e.get("subgroup_size") != a.get("subgroup_size"):
                diffs.append(f"{case_name}.{e.get('name')}.subgroup_size: {e.get('subgroup_size')} != {a.get('subgroup_size')}")
            e_stats = e.get("stats", {})
            a_stats = a.get("stats", {})
            for k in sorted(set(e_stats) | set(a_stats)):
                if e_stats.get(k) != a_stats.get(k):
                    diffs.append(f"{case_name}.{e.get('name')}.stats[{k}]: {e_stats.get(k)!r} != {a_stats.get(k)!r}")
        for name in a_map:
            if name not in {e.get("name") for e in expected}:
                diffs.append(f"{case_name}: unexpected pipeline executable '{name}'")
    else:
        for idx, (e, a) in enumerate(zip(expected, actual)):
            if e.get("subgroup_size") != a.get("subgroup_size"):
                diffs.append(f"{case_name}[{idx}].subgroup_size: {e.get('subgroup_size')} != {a.get('subgroup_size')}")
            e_stats = e.get("stats", {})
            a_stats = a.get("stats", {})
            for k in sorted(set(e_stats) | set(a_stats)):
                if e_stats.get(k) != a_stats.get(k):
                    diffs.append(f"{case_name}[{idx}].stats[{k}]: {e_stats.get(k)!r} != {a_stats.get(k)!r}")
    return diffs


def bench_case(ash_bench, case, gpu, runs, warmup, batches, repo_root):
    spv = Path(case["spv"])
    if not spv.is_absolute():
        spv = repo_root / spv
    case_runs = int(case.get("runs", runs))
    case_warmup = int(case.get("warmup", warmup))
    case_batches = int(case.get("batches", batches))
    cmd = [
        ash_bench, "bench",
        "--spv", str(spv),
        "--entry", case["entry"],
        "--gpu", str(gpu),
        "--bindings", case["bindings"],
        "--dispatch", case["dispatch"],
        "--warmup", str(case_warmup),
        "--runs", str(case_runs),
        "--batches", str(case_batches),
    ]
    for extra in case.get("extra_args", []):
        cmd.append(str(extra))
    # init buffers (hex) if present: ash-bench uses --init <idx>:<hex>
    for init in case.get("init", []):
        cmd.extend(["--init", init])

    rc, out, err = run(cmd, cwd=str(repo_root))
    result = {
        "name": case["name"],
        "command": cmd,
        "returncode": rc,
        "spv": str(spv),
    }
    if rc != 0:
        result["status"] = "error"
        result["error"] = (err or out).strip()[:4000]
        return result

    raw = out.strip()
    # locate JSON
    parsed = None
    for i, ch in enumerate(raw):
        if ch in "{[":
            try:
                parsed = json.loads(raw[i:])
                break
            except json.JSONDecodeError:
                continue
    if parsed is None:
        result["status"] = "error"
        result["error"] = f"bench did not return JSON: {raw[:4000]}"
        return result

    result["status"] = "ok"
    result["report"] = parsed
    result["pipeline_executables"] = normalize_stats(parsed.get("pipeline_executables"))
    result["timing"] = {
        k: parsed.get(k) for k in (
            "batch_ms_min", "batch_ms_p25", "batch_ms_median", "batch_ms_p75",
            "batch_ms_max", "batch_ms_mean", "batch_ms_rsd_pct", "per_dispatch_ms_median",
        )
    }
    return result


def render_markdown(report):
    lines = []
    dev = report.get("device")
    gpu_index = report.get("gpu_index")
    if isinstance(dev, list):
        selected = None
        if gpu_index is not None:
            for d in dev:
                if isinstance(d, dict) and d.get("index") == gpu_index:
                    selected = d
                    break
        dev = selected or (dev[0] if dev else None)
    dev_name = (dev or {}).get("name", "unknown")
    lines.append(f"### Tier-2 GPU benchmark ({dev_name})")
    lines.append("")
    lines.append("Deterministic pipeline stats (gate-able) and timing (report-only; pin an idle GPU).")
    lines.append("")
    lines.append("| case | status | median/dispatch ms | RSD % | pipeline execs | notable stats |")
    lines.append("|---|---|--:|--:|--:|---|")
    for r in report.get("results", []):
        if r["status"] != "ok":
            lines.append(f"| {r['name']} | ERROR | - | - | - | {(r.get('error') or '')[:80]} |")
            continue
        t = r.get("timing", {})
        med = t.get("per_dispatch_ms_median")
        rsd = t.get("batch_ms_rsd_pct")
        med_s = f"{med:.4f}" if isinstance(med, (int, float)) else "-"
        rsd_s = f"{rsd:.2f}" if isinstance(rsd, (int, float)) else "-"
        exes = r.get("pipeline_executables", [])
        # pick a few interesting stat names (case/space tolerant)
        notable = []
        want = ("register", "spill", "scratch", "binary", "shared memory", "stack", "local memory")
        for e in exes:
            if e.get("subgroup_size") is not None:
                notable.append(f"subgroup={e['subgroup_size']}")
            for k, v in (e.get("stats") or {}).items():
                lk = k.lower()
                if not any(w in lk for w in want):
                    continue
                # NVIDIA reports 0x1000000000 (64 GiB) as a "not reported" local-memory sentinel.
                if lk == "local memory size" and str(v) in {"68719476736", "0x1000000000"}:
                    continue
                notable.append(f"{k}={v}")
        # de-dupe while preserving order
        seen = set()
        notable_dedup = []
        for n in notable:
            if n not in seen:
                seen.add(n)
                notable_dedup.append(n)
        lines.append(f"| {r['name']} | ok | {med_s} | {rsd_s} | {len(exes)} | {', '.join(notable_dedup[:5])} |")
    if report.get("diffs"):
        lines.append("")
        lines.append("**Baseline diffs (deterministic stats):**")
        for d in report["diffs"]:
            lines.append(f"- {d}")
    return "\n".join(lines) + "\n"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifest", default=str(Path(__file__).with_name("tier2.json")))
    ap.add_argument("--ash-bench", help="path to ash-bench binary (or set ASH_BENCH)")
    ap.add_argument("--gpu", type=int, default=0, help="Vulkan device index (see `ash-bench probe`)")
    ap.add_argument("--runs", type=int, default=20)
    ap.add_argument("--warmup", type=int, default=3)
    ap.add_argument("--batches", type=int, default=16)
    ap.add_argument("--filter", action="append", default=[], help="only run cases whose name contains this substring (repeatable)")
    ap.add_argument("--baseline", help="compare deterministic pipeline stats against this baseline JSON")
    ap.add_argument("--capture-baseline", help="write deterministic pipeline stats to this baseline JSON")
    ap.add_argument("--output", help="write full results JSON here")
    ap.add_argument("--markdown", action="store_true", help="print a Markdown summary to stdout")
    ap.add_argument("--repo-root", default=str(Path(__file__).resolve().parents[2]), help="repository root (defaults to ../.. from this script)")
    ap.add_argument("--require-baseline-match", action="store_true", help="exit non-zero if deterministic stats differ from baseline")
    args = ap.parse_args()

    repo_root = Path(args.repo_root).resolve()
    manifest = load_json(args.manifest)
    cases = manifest.get("cases", [])
    if args.filter:
        cases = [c for c in cases if any(f in c.get("name", "") for f in args.filter)]

    ash_bench = find_ash_bench(args.ash_bench)
    if not ash_bench:
        print("error: ash-bench not found. Build it from https://github.com/botBehavior/rustgpu-bench (tools/ash-bench) or pass --ash-bench / set ASH_BENCH.", file=sys.stderr)
        return 2

    device_info, probe_err = probe(ash_bench)
    report = {
        "tool": "tier2_bench.py",
        "purpose": "Tier-2 GPU benchmark (Rust-GPU/rust-gpu#315)",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "host": {"platform": platform.platform(), "python": sys.version.split()[0]},
        "ash_bench": ash_bench,
        "gpu_index": args.gpu,
        "device": device_info,
        "probe_error": probe_err,
        "manifest": str(Path(args.manifest)),
        "results": [],
        "diffs": [],
        "skipped": [],
    }

    baseline = load_json(args.baseline) if args.baseline else None
    baseline_cases = (baseline or {}).get("cases", {})
    if baseline is not None and not baseline_cases:
        print("[tier2] note: baseline has no captured cases; run with --capture-baseline on the target GPU to populate it", file=sys.stderr)

    for case in cases:
        if not case.get("supported", True):
            report["skipped"].append({"name": case["name"], "reason": case.get("reason", "unsupported")})
            continue
        # skip if SPV missing (e.g. running from a source-only checkout)
        spv = Path(case["spv"])
        if not spv.is_absolute():
            spv = repo_root / spv
        if not spv.exists():
            report["skipped"].append({"name": case["name"], "reason": f"missing {spv}"})
            continue
        print(f"[tier2] {case['name']} ...", file=sys.stderr)
        result = bench_case(ash_bench, case, args.gpu, args.runs, args.warmup, args.batches, repo_root)
        report["results"].append(result)

        if baseline_cases and result["status"] == "ok":
            expected = baseline_cases.get(case["name"], {}).get("pipeline_executables")
            if expected is not None:
                report["diffs"].extend(compare_stats(case["name"], expected, result["pipeline_executables"]))

    if args.capture_baseline:
        dev = report["device"]
        if isinstance(dev, list):
            selected = None
            for d in dev:
                if isinstance(d, dict) and d.get("index") == args.gpu:
                    selected = d
                    break
            dev = selected or (dev[0] if dev else None)
        baseline_out = {
            "schema": 1,
            "description": "Deterministic Tier-2 pipeline-stat baseline captured by tier2_bench.py. Timing fields are intentionally excluded (non-deterministic).",
            "captured_utc": report["timestamp_utc"],
            "host": report["host"],
            "device": dev,
            "cases": {
                r["name"]: {
                    "spv": (os.path.relpath(r["spv"], repo_root).replace("\\", "/")
                            if r.get("spv") and os.path.isabs(str(r["spv"])) else r.get("spv")),
                    "entry": next((c["entry"] for c in cases if c["name"] == r["name"]), None),
                    "pipeline_executables": r.get("pipeline_executables", []),
                }
                for r in report["results"] if r["status"] == "ok"
            },
        }
        Path(args.capture_baseline).write_text(json.dumps(baseline_out, indent=2) + "\n")
        print(f"[tier2] baseline written: {args.capture_baseline}", file=sys.stderr)

    if args.output:
        Path(args.output).write_text(json.dumps(report, indent=2) + "\n")

    ok = sum(1 for r in report["results"] if r["status"] == "ok")
    err = sum(1 for r in report["results"] if r["status"] == "error")
    if args.markdown:
        print(render_markdown(report))
    else:
        print(f"tier2: {ok} ok, {err} error, {len(report['skipped'])} skipped, {len(report['diffs'])} baseline diffs")

    if err:
        return 1
    if args.require_baseline_match and report["diffs"]:
        return 3
    return 0


if __name__ == "__main__":
    sys.exit(main())
