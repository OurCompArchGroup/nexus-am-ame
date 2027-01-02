"""Negative controls for a paired pp256 channel, XSAI KV, minimal-64 check log."""
import hashlib
from dataclasses import replace
from pathlib import Path
import re
import sys

from check import Workload, require, simulator_core, validate


def check_mutations(lines, verify, workload):
    result = validate(lines, verify, workload)
    # Synthetic metadata only: same 64-row tile counts, larger physical registers.
    core = simulator_core(["--rtl-config", "DefaultMatrix2TConfig"], workload.tile)
    require(core == "DefaultMatrix2TopsConfig", "RTL alias")
    named = replace(workload, core=core)
    altered = [line.replace("rows=64 core=minimal", f"rows=128 core={core}")
               if line.startswith("MATRIX ") else line for line in lines]
    require(validate(altered, verify, named) == result, "tile changed with capacity")
    for old, new in (("rows=128", "rows=64"), ("pe=4", "pe=8"), (core, "MinimalMatrixConfig")):
        changed = [line.replace(old, new) if line.startswith("MATRIX ") else line for line in altered]
        require(changed != altered, f"missing RTL mutation target {old}")
        try:
            validate(changed, verify, named)
        except SystemExit:
            continue
        raise AssertionError(f"accepted {new}")
    mutations = (
        ("MATRIX ", r"core=\w+", "core=default"),
        ("MATRIX ", r"hart=\d+", "hart=1"),
        ("hart=0 GOOD trap", r"cycles=\d+", "cycles=1"),
        ("CMODEL PASS", r"instret=\d+", "instret=1"),
        ("SCHEDULE begin=72 ", r"begin=72 end=99", "begin=78 end=93"),
        ("GRAPH ", r"K=\w+ V=\w+", "K=0 V=1"),
        ("KV slot=0 ", r"writer=\w+", "writer=CPU"),
        ("KV slot=1 ", r"bytes=\d+", "bytes=0"),
        ("KV slot=0 ", r"read=\w+", "read=0000000080000040"),
        ("REPLAY ", r"graph_sha256=\w+", "graph_sha256=0"),
        ("llama-bench-am Qwen3", r"warmup=\d+", "warmup=0"),
        ("ROUTE ", r"weights=\w+", "weights=tensor"),
    )
    for prefix, pattern, replacement in mutations:
        changed = [re.sub(pattern, replacement, line) if line.startswith(prefix) else line for line in lines]
        require(changed != lines, f"missing mutation target {prefix} {pattern}")
        try:
            validate(changed, verify, workload)
        except SystemExit:
            continue
        raise AssertionError(f"accepted {prefix} {replacement}")
    return result


if __name__ == "__main__":
    log, graph = map(Path, sys.argv[1:])
    workload = Workload(256, 0, "xsai", 64, 1, 1, "minimal", "channel", 0, "xsai",
                        hashlib.sha256(graph.read_bytes()).hexdigest(), boot_prefix="", pass_line="")
    lines = log.read_text().splitlines()
    starts = [index for index, line in enumerate(lines) if line.startswith("REPLAY ")]
    require(len(starts) == 2, "expected two replay traces")
    timing = check_mutations(lines[starts[0]:starts[1]], False, workload)
    verified = check_mutations(lines[starts[1]:], True, workload)
    require(timing == verified, "original traces disagree")
    print("Both original traces and synthetic RTL metadata passed; all 30 mutations rejected")
