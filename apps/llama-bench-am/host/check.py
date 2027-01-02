"""Check workload coverage, not a fitted cycle count or model logits."""
import argparse
import hashlib
import math
import os
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path


BOOT = "AM_BOOT "
PASS = "XSAI llama-bench-am PASS"
BOOT_RECORDS = (BOOT, "FIRMWARE ", "PP256_BOOT ")
FAILURES = ("CMODEL FAIL", "ggml_abort ", "PP256 FAIL", "assertion failed ", "abort", "llama-am check failed")


@dataclass(frozen=True)
class Workload:
    pp: int
    tg: int
    attention: str
    tile: int
    warmup: int
    reps: int
    core: str
    weights: str = ""
    expose_glu: int = 0
    kv: str = ""
    graph_sha256: str = ""
    scope: str = "layer"
    fixture: str = "zero"
    workspace: int = 0
    fused_q8: int = 0
    manifest_sha256: str = ""
    fixture_sha256: str = ""
    ram_mib: int = 2048
    # Only offline replay of pre-unification logs overrides these records.
    boot_prefix: str = BOOT
    pass_line: str = PASS


WINDOWS = ((0, 1), (72, 99), (99, 107), (974, 984), (984, 987))
KV_BYTES = 256 * 1024 * 2
RAM_START = 0x80000000
TRACE = ("REPLAY ", "KV ", "KV_BITS ", "KV_DIRECT ", "GRAPH ", "MEASURE ", "ESTIMATE ", "SCHEDULE ", "DISPATCH ", "ROUTE ",
         "PLACEMENT ", "PROFILE ", "COMPUTE ", "CONNECTED ", "KERNEL ", "DIFF ", "CONFIG ", "GLU ", "FIXTURE ")


def require(ok, reason):
    if not ok:
        raise SystemExit("llama-bench-am FAIL: " + reason)


RTL_GEOMETRY = {
    "DefaultMatrixConfig": (128, 8),
    "DefaultMatrix2TopsConfig": (128, 4),
    "DefaultMatrix2TMxfpConfig": (128, 4),
    "DefaultMatrix8TopsConfig": (128, 8),
    "DefaultMatrix2Tops64Config": (64, 4),
    "MinimalMatrixConfig": (64, 4),
}


def simulator_core(flags, tile):
    if "--rtl-config" not in flags:
        return "minimal" if "--minimal-core" in flags else "default"
    index = flags.index("--rtl-config") + 1
    require(index < len(flags) and flags.count("--rtl-config") == 1 and
            not {"--minimal-core", "--matrix-rows", "--z1-2t"}.intersection(flags),
            "ambiguous RTL configuration")
    core = flags[index]
    if core == "DefaultMatrix2TConfig":
        core = "DefaultMatrix2TopsConfig"
    require(core in RTL_GEOMETRY, f"unsupported RTL configuration: {core}")
    require(tile in (64, 128) and tile <= RTL_GEOMETRY[core][0], "invalid tile for RTL configuration")
    return core


def check_ram(flags, preload_mib):
    require(flags.count("--ram-mib") == 1, "expected one simulator RAM setting")
    index = flags.index("--ram-mib") + 1
    require(index < len(flags) and flags[index] == str(preload_mib), "simulator RAM mismatch")


def run(command, verify, workload):
    lines = []
    args = command + ["--verify" if verify else "--zero-matrix-stores"]
    with subprocess.Popen(args, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                          text=True) as child:
        for line in child.stdout:
            print(line, end="", flush=True)
            lines.append(line)
    require(child.returncode == 0, f"CModel exited {child.returncode}")
    return validate(lines, verify, workload)


def validate(lines, verify, workload):
    try:
        return validate_trace(lines, verify, workload)
    except (KeyError, ValueError) as error:
        raise SystemExit(f"llama-bench-am FAIL: malformed trace field {error}") from error


def validate_trace(lines, verify, workload):
    pp, tg, attention = workload.pp, workload.tg, workload.attention
    tile, warmup, reps = workload.tile, workload.warmup, workload.reps
    weights, expose_glu = workload.weights, workload.expose_glu
    rows = []
    for line in lines:
        fields = [word.split("=", 1) for word in line.split() if "=" in word]
        values = dict(fields)
        require(len(values) == len(fields), f"duplicate field: {line.strip()}")
        rows.append((line, values))

    def many(prefix, **match):
        return [r for line, r in rows if line.startswith(prefix)
                and all(r.get(k) == v for k, v in match.items())]

    def one(prefix, **match):
        found = many(prefix)
        require(len(found) == 1 and all(found[0].get(key) == value for key, value in match.items()),
                f"expected one {prefix} {match}, got {found}")
        return found[0]

    banner = one("llama-bench-am Qwen3-0.6B Q8_0 single-hart --fake-like ", warmup=str(warmup), reps=str(reps))
    require(not any("BAD trap" in line or line.startswith(FAILURES) for line in lines), "failure in trace")
    require(all(row.get("hart", "0") == "0" for _, row in rows), "unexpected hart")
    # M,K for Q,V,K,O,gate,up,down.
    shapes = [(2048, 1024), (1024, 1024), (1024, 1024), (1024, 2048),
              (3072, 1024), (3072, 1024), (1024, 3072)]
    batches = warmup + reps
    scope = workload.scope
    dense = workload.fixture == "dense"
    require(workload.ram_mib in (1024, 2048), "invalid preload")
    limit = RAM_START + (workload.ram_mib << 20)
    require(len(many(BOOT_RECORDS)) == int(bool(workload.boot_prefix)), "unexpected boot record")
    if workload.boot_prefix:
        physical_rows = RTL_GEOMETRY.get(workload.core, (tile, None))[0]
        require(tile <= physical_rows, "tile exceeds matrix capacity")
        boot = one(workload.boot_prefix, rows=str(physical_rows), row_bytes="64", acc_bytes="4")
        if workload.boot_prefix == BOOT:
            require(boot.get("preload_mib") == str(workload.ram_mib), "wrong image preload")
            one("KV_DIRECT ", mode="3")
        records = TRACE + BOOT_RECORDS + ("XSAI ", "hart=0 GOOD trap", "CMODEL PASS")
        events = [line.strip() for line in lines if line.startswith(records)]
        require(events[0].startswith(workload.boot_prefix), "misplaced boot record")
        if workload.pass_line:
            require(len(events) >= 4 and [s for s in events if s.startswith("XSAI ")] == [workload.pass_line]
                    and events[-3] == workload.pass_line and events[-2].startswith("hart=0 GOOD trap")
                    and events[-1].startswith("CMODEL PASS"),
                    "missing or misplaced completion")
    extended = scope != "layer" or dense
    if extended:
        require(pp == 256 and not tg and attention == "xsai" and weights and workload.manifest_sha256,
                "unsupported or unversioned workload")
        require(not dense or (verify and scope in ("layer", "kernel")), "nonzero replay must use matrix writeback")
    require(len(many("FIXTURE ")) == len(many("DIFF ")) == int(dense), "unexpected differential trace")
    glu_rows = many("GLU ")
    expected_glu = {"layer": 1, "model": 27}.get(scope, 0)
    if glu_rows or dense:
        require(len(glu_rows) == expected_glu and
                all(row["alias"] in ("0", "1") and row["exposed"] == str(expose_glu) for row in glu_rows),
                "unexpected GLU trace")
    require(len(many("KERNEL ")) == int(scope == "kernel"), "unexpected kernel trace")
    require(len(many("CONNECTED ")) == int(extended and scope != "kernel"), "unexpected connected trace")
    projections = {"kernel": shapes[:1], "op": shapes[:1], "layer": shapes,
                   "model": shapes * 27 + shapes[:4]}[scope]
    layers = {"kernel": 0, "op": 0, "layer": 1, "model": 28}[scope]
    i8 = batches * (pp // tile) * sum((m // tile) * (k // 64) for m, k in projections)
    stores = batches * (pp // tile) * sum(m // tile for m, _ in projections)
    flash = attention == "xsai" and bool(weights)
    tail = shapes[4:] + [(151936, 1024)]
    if attention == "xsai" and weights in ("", "group"):
        i8 *= 2
        stores = i8
    elif flash:
        single = tail * batches if scope == "model" else [] if extended else tail + (shapes * batches + tail if tg else [])
        i8 += sum((columns // 64) * (depth // 64) for columns, depth in single)
        stores += sum(columns // 64 for columns, _ in single)
    native_kv = tile == 128 and pp == 256 and workload.kv == "xsai"
    if dense and scope == "layer" and native_kv:
        # AM_DENSE retains the separate V projection as an oracle when the
        # optimized backend also projects directly into the BF16 cache.
        direct_v = bool(workload.fused_q8 and weights == "channel")
        one("KV_DIRECT ", mode="3", keys=str(batches), values=str(batches if direct_v else 0))
        bits = many("KV_BITS ")
        require(len(bits) == 2 * batches and all(
            row["value"] == str(index % 2) and row["count"] == "262144" and row["errors"] == "0"
            and 0 < int(row["nonzero"]) <= 262144 and 0 <= int(row["digest"]) < 2**64
            for index, row in enumerate(bits)), "KV differential")
        if direct_v:
            v_stores = batches * (pp // tile) * (1024 // tile)
            i8 += v_stores * (1024 // 64)
            stores += v_stores
    elif workload.boot_prefix == BOOT and (not native_kv or not layers):
        one("KV_DIRECT ", keys="0", values="0")
        require(not many("KV_BITS "), "unexpected BF16 KV differential")
    # BF16 always uses 64x32x64 tiles, even on 128-row machines. Two
    # 16-head products: KQ (M=256,K=128), KQV (M=128,K=256).
    panels = batches * 16 * (pp // 64) if attention == "bf16" else 0
    bf16 = panels * (4 * 4 + 2 * 8)
    bf16_stores = panels * (4 + 2)
    if flash:
        query_tiles = pp // tile
        # Only the native two-panel path skips the fully masked upper tile.
        panels = layers * batches * 16 * (3 if native_kv else query_tiles * (256 // tile))
        bf16 = panels * (128 // 32 + (tile // 32) * (128 // tile))
        bf16_stores = panels * (1 + 128 // tile)
    if bf16 or tile != 128 or workload.core != "default" or many("MATRIX "):
        capacity, pe = RTL_GEOMETRY.get(workload.core, (tile, None))
        one("MATRIX ", hart="0", core=workload.core, rows=str(capacity), i8=str(i8), bf16=str(bf16),
            bf16_alt=str(bf16 // 2), bf16_stores=str(bf16_stores),
            bf16_eval=str(bf16 if verify else 0), **({"pe": str(pe)} if pe else {}))
    trap = one("hart=0 GOOD trap", mma=str(i8 + bf16), stores=str(stores + bf16_stores))
    total = one("CMODEL PASS", harts="1", mma=str(i8 + bf16), verified=str(i8 if verify else 0))
    for key in ("cycles", "instret"):
        require(int(total[key]) > 0 and trap.get(key) == total[key], f"trap and summary disagree on {key}")
    require(all(0 < float(total[key]) < math.inf for key in ("MHz", "wall_s")), "missing simulation speed")
    kv = None
    stages = [(f"pp{pp}", pp, "AME")] + ([("tg1", 1, "RVV")] if tg else [])
    for metric in ("cycles", "instret"):
        require(sum(int(sample[metric]) for sample in many("MEASURE ")) <= int(total[metric]), "samples exceed run")
    trace = [line.strip() for line, _ in rows if line.startswith(TRACE)]
    if flash and workload.manifest_sha256:
        if pp == 256:
            require(banner["arena"] == "820539392", "wrong PP256 arena")
        one("CONFIG ", manifest=workload.manifest_sha256, scope=scope, fixture=workload.fixture,
            workspace=str(workload.workspace), fused_q8=str(workload.fused_q8), kv=workload.kv)
        for prefix in ("PROFILE ", "COMPUTE ", "DISPATCH ", "ROUTE "):
            require(len(many(prefix)) == len(stages), f"wrong count for {prefix}")
        for profile, compute, dispatch, route in zip(many("PROFILE "), many("COMPUTE "), many("DISPATCH "), many("ROUTE ")):
            capacity = int(dispatch["capacity"])
            require(capacity == (64 if workload.ram_mib == 1024 else 864) << 20
                    and 0 <= int(dispatch["live"]) <= int(dispatch["peak_bytes"]) <= capacity,
                    "device memory budget")
            unique = projections + (tail if scope == "model" or not extended else [])
            elements = sum(columns * depth for columns, depth in unique)
            if weights == "group":
                weight_bytes = elements // 32 * (36 if scope == "kernel" else 34)
            else:
                weight_bytes = elements + 4 * (len(unique) if weights == "tensor" else sum(pair[0] for pair in unique))
            require(int(dispatch["weights"]) == len(unique) and int(dispatch["weight_bytes"]) == weight_bytes
                    and weight_bytes <= int(dispatch["peak_bytes"]), "projection storage")
            require(int(dispatch["allocations"]) > 0 and 0 < int(compute["allocation_cycles"]) <= int(total["cycles"])
                    and int(compute["failures"]) == 0, "allocation trace")
            require(0 <= int(compute["max_scratch"]) <= int(dispatch["peak_bytes"]), "scratch budget")
            require(0 < int(profile["setup_cycles"]) < int(total["cycles"]), "setup trace")
            require(0 <= int(profile["cpu_cycles"]) < int(total["cycles"]), "fallback timing")
            require(0 <= int(profile["copies"]) <= int(profile["copy_bytes"]) and
                    0 <= int(profile["copy_cycles"]) <= int(total["cycles"]), "invalid transfer counters")
            require((int(profile["copies"]) > 0) == (int(profile["copy_bytes"]) > 0)
                    == (int(profile["copy_cycles"]) > 0) == (scope != "kernel"), "transfer trace")
            # Q8_0 group weights bypass ActivationCache even when it is built.
            # Panel SwiGLU records one route but one GEMM sample per panel.
            panel_glu = weights == "group" or not workload.fused_q8
            extra_calls = int(route["fused"]) * (pp // tile - 1) if panel_glu else 0
            calls = sum(int(route[key]) for key in ("ame", "rvv", "scalar")) + extra_calls
            require(0 < calls == int(compute["gemm_calls"]) <= int(dispatch["xsai_q8"]) + extra_calls,
                    "GEMM count disagrees with routes")
            require(0 < int(compute["gemm_cycles"]) <= int(total["cycles"]), "GEMM timing")
            if panel_glu:
                require(all(int(profile[key]) == 0 for key in ("quantized", "reused", "glu_i8")), "unexpected fusion")
            elif not tg:
                groups = (27 if layers == 28 else layers) if weights in ("channel", "tensor") else 0
                query_only = int(layers == 28 and weights in ("channel", "tensor"))
                direct = groups * (1 - expose_glu)
                expected = dict(quantized=(groups * 2 + direct + query_only) * batches,
                                reused=(groups * 3 + query_only * 2) * batches, glu_i8=direct * batches)
                reused = int(profile["reused"])
                require(int(profile["quantized"]) == expected["quantized"] and
                        int(profile["glu_i8"]) == expected["glu_i8"] and
                        (0 < reused <= expected["reused"] if expected["reused"] else reused == 0),
                        f"activation sharing mismatch {profile}")
        if not tg:
            placement = many("PLACEMENT ")
            require(len({item["op"] for item in placement}) == len(placement), "duplicate placement")
            cpu = {item["op"]: int(item["cpu_calls"]) for item in placement if int(item["cpu_calls"])}
            require((not cpu) == (int(profile["cpu_cycles"]) == 0), "CPU dispatch mismatch")
            expected_cpu = {"GET_ROWS": 3 * batches, "CPY": batches} if scope == "model" else (
                {} if extended else {"GET_ROWS": 3})
            if layers and workload.kv == "cpu":
                expected_cpu["SET_ROWS"] = layers * 2 * batches
            require(cpu == expected_cpu, f"unexpected CPU operations {cpu}")
            rejected = {item["op"]: int(item["unsupported"]) for item in placement}
            expected_rejected = {"GET_ROWS": 3, "CPY": 1} if scope == "model" else (
                {} if extended else {"GET_ROWS": 3})
            if "SET_ROWS" in expected_cpu:
                expected_rejected["SET_ROWS"] = 0
            require(rejected == expected_rejected, f"unexpected unsupported operations {rejected}")
    if extended:
        replay = one("REPLAY ", graph_sha256=workload.graph_sha256)
        arena = int(replay["arena_base"], 16)
        arena_end = arena + int(banner["arena"])
        require(RAM_START < arena < arena_end <= limit, "invalid arena")
        require(not many("ESTIMATE ") and not many("GRAPH "), "invalid estimate in connected run")
        expected = len(projections) + (4 if scope == "model" else 0)
        dispatch = one("DISPATCH ", xsai_q8=str(expected * batches))
        prefill = len(projections) * batches
        rvv = 4 * batches if weights == "group" and scope == "model" else 0
        fused = (27 if layers == 28 else layers) * batches if not expose_glu and (
            weights != "tensor" or workload.fused_q8) else 0
        if dense and scope == "layer":
            glu = one("GLU ", exposed=str(expose_glu))
            require(glu["alias"] in ("0", "1"), "missing GLU storage check")
            if glu["alias"] == "1" and (not workload.fused_q8 or weights == "group"):
                fused = 0
        route = one("ROUTE ", weights=weights, expose_glu=str(expose_glu), scalar="0", rvv=str(rvv))
        if scope != "kernel" and workload.fused_q8 and weights in ("channel", "tensor"):
            require(0 < int(route["ame"]) <= expected * batches - rvv and
                    0 < int(route["prefill"]) <= prefill and
                    int(route["direct"]) == int(route["prefill"]) and
                    int(route["wide"]) == (int(route["prefill"]) if tile == 128 else 0) and
                    0 <= int(route["fused"]) <= fused, "ROUTE counters out of range")
        else:
            require(int(route["ame"]) == expected * batches - rvv and
                    int(route["prefill"]) == prefill and
                    int(route["direct"]) == prefill and
                    int(route["wide"]) == (prefill if tile == 128 else 0) and
                    int(route["fused"]) == fused, "ROUTE counters mismatch")
        if scope == "kernel":
            require(not many("SCHEDULE ") and not many("CONNECTED "), "kernel entered scheduler")
            kernel = one("KERNEL ", rows="256", depth="1024", columns="2048", workspace=str(workload.workspace))
            require(0 < int(kernel["scratch"]) <= (workload.workspace or int(dispatch["capacity"]))
                    and kernel["scratch"] == compute["max_scratch"]
                    and int(compute["gemm_calls"]) == batches, "kernel scratch or call count")
        else:
            begin, end = {"model": (0, 987), "op": (74, 75), "layer": (72, 107)}[scope]
            one("CONNECTED ", stage="pp256", scope=scope, tokens="256", nodes="987", tensors="1359",
                begin=str(begin), end=str(end))
            schedule = one("SCHEDULE ", begin=str(begin), end=str(end), xsai_q8=str(expected))
            require(0 < int(schedule["splits"]) <= end - begin, "connected split count")
        caches = many("KV ")
        require(len(caches) == 2 * layers, "missing KV pair")
        addresses = []
        for index, cache in enumerate(caches):
            require(cache["slot"] == str(index % 2) and cache["layer"] == str(index // 2 if layers == 28 else 2)
                    and cache["writer"] == workload.kv.upper() and cache["reader"] == "XSAI"
                    and int(cache["bytes"]) == KV_BYTES, "KV placement")
            write, read = int(cache["write"], 16), int(cache["read"], 16)
            require(read % 64 == write % 64 == 0 and RAM_START <= read <= arena - KV_BYTES,
                    "invalid KV address")
            require(write == read if workload.kv == "xsai" else arena <= write <= arena_end - KV_BYTES,
                    "KV storage")
            require(all(abs(write - previous) >= KV_BYTES for previous in addresses), "shared KV storage")
            addresses.append(write)
            if index % 2:
                require(abs(read - int(caches[index - 1]["read"], 16)) >= KV_BYTES, "aliased attention inputs")
        samples = many("MEASURE ", stage="pp256", part=scope)
        require(len(many("MEASURE ")) == len(samples) == reps, "connected sample count")
        require(all(int(sample["cycles"]) > 0 and int(sample["instret"]) > 0 for sample in samples), "empty sample")
        if dense:
            one("FIXTURE ", sha256=workload.fixture_sha256)
            diff = one("DIFF ", elements=str(pp * (2048 if scope == "kernel" else 1024)), errors="0", weights=weights)
            require(0 <= int(diff["relative_l2_ppm"]) <= 25000 and int(diff["max_abs_micro"]) >= 0,
                    "layer differential error")
            if scope == "kernel":
                require(diff["max_abs_micro"] == diff["relative_l2_ppm"] == "0", "kernel reference mismatch")
        return trace, total["cycles"], total["instret"], [int(sample["cycles"]) for sample in samples]
    if attention == "xsai":
        schedules = many("SCHEDULE ")
        dispatches = many("DISPATCH ")
        require(len(dispatches) == len(stages), "missing XSAI dispatch")
        require(len(schedules) == 5 * len(stages), "missing scheduler windows")
        if flash:
            replay = one("REPLAY ", graph_sha256=workload.graph_sha256)
            arena = int(replay["arena_base"], 16)
            arena_end = arena + int(banner["arena"])
            require(RAM_START < arena < arena_end <= limit, "invalid graph arena")
            caches = many("KV ")
            require(workload.kv in ("xsai", "cpu") and len(caches) == 2 * len(stages), "KV trace")
            routes = many("ROUTE ")
            require(len(routes) == len(stages) and all(route["weights"] == weights for route in routes),
                    "incorrect weight format")
            for index, route in enumerate(routes):
                prefill = 0 if index else 7 * batches
                ame = prefill if weights == "group" else 7 * batches + 4
                fused = batches if prefill and (weights != "tensor" or workload.fused_q8) and not expose_glu else 0
                expected = dict(expose_glu=expose_glu, scalar=0, rvv=7 * batches + 4 - ame, ame=ame, prefill=prefill,
                                direct=prefill, wide=prefill if tile == 128 else 0, fused=fused)
                require(all(int(route[key]) == value for key, value in expected.items()),
                        f"unexpected BLAS route {route}")
        for dispatch in dispatches:
            require(int(dispatch["xsai_q8"]) == 7 * batches + 4, "incorrect Q8 execution count")
            require(int(dispatch["peak_bytes"]) > 0, "device pool unused")
        for index, window in enumerate(schedules):
            require(int(window["xsai_q8"]) == (0, 4, 3, 3, 1)[index % 5], "Q8 placement")
            require(int(window["splits"]) > 0, "empty scheduler window")
            if flash:
                slot = index % len(WINDOWS)
                require((int(window["begin"]), int(window["end"])) == WINDOWS[slot], "scheduler window range")
                if slot in (1, 2):
                    expected = 3 if slot == 1 and workload.kv == "cpu" else 1
                    require(int(window["splits"]) == expected, "unexpected attention or FFN split")
    require(len(many("GRAPH ")) == len(stages), "unexpected number of graphs")
    require(len(many("MEASURE ")) == len(stages) * (3 + 2 * reps), "measurement count")
    require(len(many("ESTIMATE ")) == len(stages) * reps, "estimate count")
    estimates = []
    for index, (stage, tokens, path) in enumerate(stages):
        graph = many("GRAPH ")[index]
        expected_graph = dict(stage=stage, tokens=str(tokens), layer="2", nodes="987" if flash else "1126",
                              q8="XSAI" if attention == "xsai" else path,
                              attention="flash" if flash else "bf16" if tokens > 1 and attention == "bf16" else "rvv")
        require(all(graph.get(key) == value for key, value in expected_graph.items()), "graph identity")
        pair = int(graph["K"], 16), int(graph["V"], 16)
        require(all(RAM_START <= addr <= limit - KV_BYTES and addr % 64 == 0 for addr in pair) and
                abs(pair[0] - pair[1]) >= KV_BYTES and (kv is None or kv == pair), "KV addresses")
        kv = pair
        if flash:
            require(graph["tensors"] == "1359", "unexpected tensor count")
            inputs = []
            for slot, addr in enumerate(pair):
                cache = caches[2 * index + slot]
                require(cache["slot"] == str(slot) and cache["writer"] == workload.kv.upper() and
                        cache["reader"] == "XSAI" and int(cache["bytes"]) == KV_BYTES and
                        int(cache["write"], 16) == addr, "KV writer or storage mismatch")
                read = int(cache["read"], 16)
                require(RAM_START <= read <= arena - KV_BYTES and read % 64 == 0, "KV read address")
                if workload.kv == "cpu":
                    require(arena <= addr <= arena_end - KV_BYTES, "CPU KV outside graph arena")
                else:
                    require(read == addr, "unexpected KV copy")
                inputs.append(read)
            require(abs(inputs[0] - inputs[1]) >= KV_BYTES, "overlapping attention inputs")
        parts = {}
        for p in ("embedding", "attn", "ffn", "last_gather_ffn", "norm_head"):
            samples = many("MEASURE ", stage=stage, part=p)
            require(len(samples) == (reps if p in ("attn", "ffn") else 1), f"bad count {stage} {p}")
            require(all(int(s["cycles"]) > 0 and int(s["instret"]) > 0 for s in samples),
                    f"empty {stage} {p}")
            parts[p] = [int(s["cycles"]) for s in samples]
        fixed = sum(parts[p][0] for p in ("embedding", "last_gather_ffn", "norm_head"))
        for r, (attn, ffn) in enumerate(zip(parts["attn"], parts["ffn"]), 1):
            layer = attn + ffn
            corrected = fixed + 28 * attn + 27 * ffn
            require(len(many("ESTIMATE ", stage=stage, sample=str(r), layer_cycles=str(layer),
                             layers_x28=str(28 * layer), corrected_cycles=str(corrected))) == 1,
                    "incorrect layer estimate")
            estimates.append((stage, r, tokens, layer, corrected))
    return trace, total["cycles"], total["instret"], estimates


def report_tps(estimates, clock_mhz):
    for stage, sample, tokens, layer, corrected in estimates:
        numerator = tokens * clock_mhz * 1_000_000
        print(f"TPS stage={stage} sample={sample} assumed_mhz={clock_mhz} "
              f"layer_tps={numerator / layer:.2f} projected_28_layers_tps={numerator / (28 * layer):.2f} "
              f"projected_model_tps={numerator / corrected:.2f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for name in ("pp", "tg", "attention", "tile", "warmup", "reps"):
        parser.add_argument(name, type=str if name == "attention" else int)
    parser.add_argument("--weights", choices=("group", "channel", "tensor"), default="")
    parser.add_argument("--expose-glu", type=int, choices=(0, 1), default=0)
    parser.add_argument("--kv", choices=("cpu", "xsai"), default="")
    parser.add_argument("--blas", type=Path)
    parser.add_argument("--scope", choices=("kernel", "op", "layer", "model"), default="layer")
    parser.add_argument("--fixture", choices=("zero", "dense"), default="zero")
    parser.add_argument("--workspace", type=int, default=0)
    parser.add_argument("--fused-q8", type=int, choices=(0, 1), default=0)
    parser.add_argument("--preload-mib", type=int, choices=(1024, 2048), required=True)
    parser.add_argument("simulator")
    parser.add_argument("args", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    simulator = shutil.which(args.simulator)
    require(simulator, f"simulator not found: {args.simulator}")
    command = [simulator, *args.args]
    require(len(command) >= 2 and not {"--verify", "--zero-matrix-stores"}.intersection(command), "simulator flags")
    core = simulator_core(args.args[:-1], args.tile)
    check_ram(args.args[:-1], args.preload_mib)
    image = Path(command[-1])
    graph_hash = hashlib.sha256(image.with_name("plan.bin").read_bytes()).hexdigest() if args.weights else ""
    manifest_hash = ""
    artifacts = [Path(simulator), image]
    if args.weights:
        from manifest import validate_manifest
        graph, manifest = image.with_name("plan.bin"), image.with_name("manifest.json")
        manifest_hash = validate_manifest(graph, manifest)
        artifacts.extend((graph, manifest))
    fixture_hash = ""
    if args.fixture == "dense":
        fixture = image.with_name("fixture.bin")
        artifacts.append(fixture)
        fixture_hash = hashlib.sha256(fixture.read_bytes()).hexdigest()
    workload = Workload(args.pp, args.tg, args.attention, args.tile, args.warmup, args.reps, core,
                        args.weights, args.expose_glu, args.kv, graph_hash,
                        args.scope, args.fixture, args.workspace, args.fused_q8, manifest_hash, fixture_hash,
                        args.preload_mib)
    if args.blas:
        artifacts.append(args.blas)
    hashes = {path: hashlib.sha256(path.read_bytes()).hexdigest() for path in artifacts}
    for artifact, digest in hashes.items():
        print(f"ARTIFACT path={artifact} sha256={digest}", flush=True)
    clock = os.environ.get("TPS_MHZ", "2000")
    require(clock.isdecimal() and int(clock) > 0, "TPS_MHZ must be a positive integer")
    timing = run(command, False, workload) if args.fixture == "zero" else None
    checked = run(command, True, workload)
    for artifact, digest in hashes.items():
        require(hashlib.sha256(artifact.read_bytes()).hexdigest() == digest, f"artifact changed: {artifact}")
    if timing is not None:
        require(timing == checked, "timing-only and matrix writeback traces differ")
    if args.scope == "model":
        for sample, cycles in enumerate(checked[3], 1):
            print(f"TPS stage=pp256 sample={sample} assumed_mhz={clock} "
                  f"measured_model_tps={args.pp * int(clock) * 1_000_000 / cycles:.2f}")
    elif args.scope == "layer" and timing is not None:
        report_tps(checked[3], int(clock))
    print(f"llama-bench-am PASS: pp{args.pp} tg={args.tg} attention={args.attention} rows={args.tile} core={core} "
          f"weights={args.weights} kv={args.kv} scope={args.scope} fixture={args.fixture}")
