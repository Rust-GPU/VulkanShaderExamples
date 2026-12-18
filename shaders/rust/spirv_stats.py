#!/usr/bin/env python3
"""Structural fingerprint for SPIR-V modules (Tier-1 CI telemetry).

Parses .spv binaries directly (stdlib only, no SPIRV-Tools needed) and reports
per-entry-point structural counts that predict driver-compiler behavior, as
proposed for Rust-GPU/rust-gpu#315:

  instructions, blocks, functions, OpPhi (+ phi_per_block),
  OpVariable (Function)  [stack/alloca pressure proxy],
  OpBranchConditional / OpSelectionMerge / OpLoopMerge  [CFG fragmentation],
  OpFunctionCall, OpExtInst, .spv bytes

Usage:
  python3 spirv_stats.py [PATH ...] [-o stats.json] [--markdown]

PATH may be a .spv file or a directory (scanned recursively).
"""

import argparse
import json
import struct
import sys
from pathlib import Path

# SPIR-V opcodes used for the fingerprint
OP_EXT_INST = 12
OP_ENTRY_POINT = 15
OP_FUNCTION = 54
OP_FUNCTION_END = 56
OP_FUNCTION_CALL = 57
OP_VARIABLE = 59
OP_PHI = 245
OP_LOOP_MERGE = 246
OP_SELECTION_MERGE = 247
OP_LABEL = 248
OP_BRANCH_CONDITIONAL = 250

# SPIR-V storage classes
STORAGE_CLASS_FUNCTION = 7

SPIRV_MAGIC_LE = 0x07230203
SPIRV_MAGIC_BE = 0x03022307

OPCODE_NAMES = {
    OP_EXT_INST: "ext_inst",
    OP_FUNCTION: "functions",
    OP_FUNCTION_CALL: "function_call",
    OP_VARIABLE: "variables_function",
    OP_PHI: "phi",
    OP_LOOP_MERGE: "loop_merge",
    OP_SELECTION_MERGE: "selection_merge",
    OP_LABEL: "blocks",
    OP_BRANCH_CONDITIONAL: "branch_conditional",
}


def new_stats():
    return {
        "instructions": 0,
        "blocks": 0,
        "functions": 0,
        "phi": 0,
        "variables_function": 0,
        "branch_conditional": 0,
        "selection_merge": 0,
        "loop_merge": 0,
        "function_call": 0,
        "ext_inst": 0,
    }


def decode_string(words, start):
    """Decode a null-terminated string starting at words[start]."""
    raw = b""
    for word in words[start:]:
        raw += struct.pack("<I", word & 0xFFFFFFFF)
        if word & 0xFF000000 == 0 or (word >> 24) == 0:
            if b"\x00" in raw:
                break
    return raw.split(b"\x00", 1)[0].decode("utf-8", errors="replace")


def parse_spv(path):
    data = Path(path).read_bytes()
    if len(data) < 20 or len(data) % 4 != 0:
        raise ValueError(f"{path}: not a SPIR-V binary (bad size)")

    words = struct.unpack(f"<{len(data) // 4}I", data)
    magic = words[0]
    if magic == SPIRV_MAGIC_BE:
        words = struct.unpack(f">{len(data) // 4}I", data)
    elif magic != SPIRV_MAGIC_LE:
        raise ValueError(f"{path}: not a SPIR-V binary (bad magic)")

    version = f"{(words[1] >> 16) & 0xFF}.{(words[1] >> 8) & 0xFF}"
    generator = words[2]
    id_bound = words[3]

    total = new_stats()
    functions = {}  # result id -> per-function stats
    entry_points = []  # (execution_model, function id, name)

    current_fn = None
    i = 5
    while i < len(words):
        word0 = words[i]
        wc = word0 >> 16
        op = word0 & 0xFFFF
        if wc == 0 or i + wc > len(words):
            raise ValueError(f"{path}: corrupt instruction stream at word {i}")
        operands = words[i + 1:i + wc]

        total["instructions"] += 1

        if op == OP_ENTRY_POINT and len(operands) >= 3:
            entry_points.append((operands[0], operands[1], decode_string(operands, 2)))
        elif op == OP_FUNCTION and len(operands) >= 3:
            current_fn = operands[1]  # result id
            functions[current_fn] = new_stats()
            functions[current_fn]["functions"] = 1
            functions[current_fn]["instructions"] += 1
            total["functions"] += 1
        elif op == OP_FUNCTION_END:
            current_fn = None
        else:
            bucket = OPCODE_NAMES.get(op)
            if bucket is not None:
                if op == OP_VARIABLE:
                    # result type, result id, storage class
                    if len(operands) < 3 or operands[2] != STORAGE_CLASS_FUNCTION:
                        bucket = None
                if bucket is not None:
                    total[bucket] += 1
                    if current_fn is not None:
                        functions[current_fn][bucket] += 1
            if current_fn is not None:
                functions[current_fn]["instructions"] += 1

        i += wc

    per_entry = []
    for exec_model, fn_id, name in entry_points:
        stats = dict(functions.get(fn_id, new_stats()))
        stats["entry_point"] = name
        stats["execution_model"] = exec_model
        # ops = function-body operations excluding the OpFunction header and
        # OpLabel pseudo-ops (matches "ops" in the rust-gpu#315 audit tables)
        stats["ops"] = stats["instructions"] - 1 - stats["blocks"]
        blocks = stats["blocks"] or 1
        stats["phi_per_block"] = round(stats["phi"] / blocks, 3)
        per_entry.append(stats)

    blocks = total["blocks"] or 1
    total["phi_per_block"] = round(total["phi"] / blocks, 3)

    return {
        "file": str(path),
        "bytes": len(data),
        "spirv_version": version,
        "generator": generator,
        "id_bound": id_bound,
        "module": total,
        "entry_points": per_entry,
    }


def find_spv(paths):
    files = []
    for p in paths:
        p = Path(p)
        if p.is_dir():
            files.extend(sorted(
                f for f in p.rglob("*.spv")
                if "target" not in f.relative_to(p).parts
            ))
        elif p.suffix == ".spv":
            files.append(p)
        else:
            print(f"warning: skipping {p} (not a .spv file or directory)", file=sys.stderr)
    return files


def rust_gpu_rev(lockfile):
    """Extract the pinned rust-gpu commit from a Cargo.lock, if present."""
    try:
        for line in Path(lockfile).read_text().splitlines():
            if "rust-gpu" in line and line.strip().startswith("source = ") and "#" in line:
                return line.split("#", 1)[1].strip().strip('"')
    except OSError:
        pass
    return None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("paths", nargs="+", help=".spv files or directories to scan recursively")
    ap.add_argument("-o", "--output", help="write full JSON report to this file")
    ap.add_argument("--markdown", action="store_true", help="print a Markdown summary table to stdout")
    ap.add_argument("--lockfile", help="Cargo.lock used to record the rust-gpu revision in the report")
    args = ap.parse_args()

    files = find_spv(args.paths)
    if not files:
        print("error: no .spv files found", file=sys.stderr)
        return 1

    modules = []
    for f in files:
        try:
            modules.append(parse_spv(f))
        except ValueError as e:
            print(f"error: {e}", file=sys.stderr)
            return 1

    report = {
        "tool": "spirv_stats.py",
        "purpose": "Tier-1 structural SPIR-V fingerprint (Rust-GPU/rust-gpu#315)",
        "rust_gpu_rev": rust_gpu_rev(args.lockfile) if args.lockfile else None,
        "module_count": len(modules),
        "modules": modules,
    }

    if args.output:
        Path(args.output).write_text(json.dumps(report, indent=2) + "\n")

    if args.markdown:
        rev = report["rust_gpu_rev"] or "unknown"
        print(f"### SPIR-V structural fingerprint ({len(modules)} modules, rust-gpu `{rev[:12]}`)\n")
        print("| module | entry | ops | instrs | blocks | funcs | phi | phi/block | fn vars | cond_br | sel_merge | loop_merge | calls | ext_insts | bytes |")
        print("|---|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|")
        for m in modules:
            name = Path(m["file"]).name
            rows = m["entry_points"] or [{"entry_point": "(module total)", "ops": "-", **m["module"]}]
            for e in rows:
                s = e
                print(
                    f"| {name} | {s['entry_point']} | {s.get('ops', '-')} | {s['instructions']} | {s['blocks']} | {s['functions']} "
                    f"| {s['phi']} | {s['phi_per_block']} | {s['variables_function']} | {s['branch_conditional']} "
                    f"| {s['selection_merge']} | {s['loop_merge']} | {s['function_call']} | {s['ext_inst']} | {m['bytes']} |"
                )
    elif not args.output:
        # default: compact totals
        for m in modules:
            t = m["module"]
            print(f"{Path(m['file']).name}: instrs={t['instructions']} blocks={t['blocks']} funcs={t['functions']} "
                  f"phi={t['phi']} (phi/block={t['phi_per_block']}) fn_vars={t['variables_function']} "
                  f"cond_br={t['branch_conditional']} sel_merge={t['selection_merge']} loop_merge={t['loop_merge']} "
                  f"calls={t['function_call']} ext_insts={t['ext_inst']} bytes={m['bytes']}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
