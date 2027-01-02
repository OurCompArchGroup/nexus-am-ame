"""Recheck trusted local PP256 logs and exercise negative controls without simulation."""
import argparse
from hashlib import sha256
from pathlib import Path
import re
from tempfile import TemporaryDirectory

from check import BOOT, BOOT_RECORDS, FAILURES, PASS, RTL_GEOMETRY, TRACE, Workload, require, simulator_core, validate
from manifest import PP256, describe, validate_manifest


def rejects(function, *args):
    try:
        function(*args)
    except (SystemExit, ValueError):
        return
    raise AssertionError(f"{function.__name__} accepted a corrupted input")


def artifacts(lines):
    files = {}
    for line in lines:
        if line.startswith("ARTIFACT path="):
            name, digest = line.removeprefix("ARTIFACT path=").rsplit(" sha256=", 1)
            path = Path(name)
            require(path.name not in files and sha256(path.read_bytes()).hexdigest() == digest,
                    f"duplicate or changed artifact: {path}")
            files[path.name] = path
    return files


def controls(lines, workload):
    changes = [
        ("REPLAY ", "graph_sha256", "bad"),
        ("CONFIG ", "manifest", "bad"),
        ("CONFIG ", "scope", "invalid"),
        ("CONFIG ", "fused_q8", str(1 - workload.fused_q8)),
        ("DISPATCH ", "weights", "0"),
        ("DISPATCH ", "weight_bytes", "0"),
        ("DISPATCH ", "peak_bytes", "905969665"),
        ("PROFILE ", "copy_cycles", "-1"),
        ("PROFILE ", "reused", "999"),
        ("PROFILE ", "glu_i8", "999"),
        ("COMPUTE ", "allocation_cycles", "999999999999"),
        ("COMPUTE ", "failures", "1"),
        ("MEASURE ", "cycles", "0"),
        ("MATRIX ", "core", "invalid"),
        ("MATRIX ", "rows", "0"),
        ("MATRIX ", "i8", "0"),
        ("CMODEL PASS", "verified", "0"),
    ]
    calls = [int(value) for line in lines if line.startswith("COMPUTE ")
             for value in re.findall(r"\bgemm_calls=(\d+)", line)]
    require(len(calls) == 1, "expected one PP256 GEMM counter")
    for wrong in {0, calls[0] - 1, calls[0] + 1}:
        changes.append(("COMPUTE ", "gemm_calls", str(wrong)))
    if workload.core in RTL_GEOMETRY:
        changes.append(("MATRIX ", "pe", "0"))
    if workload.scope == "kernel":
        changes.extend([("KERNEL ", "scratch", "1"), ("KERNEL ", "workspace", "-1")])
    changes.extend([("REPLAY ", "arena_base", "F0000000"), ("DISPATCH ", "capacity", "0")])
    if workload.boot_prefix:
        changes.extend([(workload.boot_prefix, "rows", "0"), (workload.boot_prefix, "row_bytes", "32")])
    if workload.boot_prefix == BOOT:
        changes.extend([(BOOT, "preload_mib", "0"), ("KV_DIRECT ", "mode", "0")])
        if workload.tile != 128 or workload.kv != "xsai" or workload.scope in ("kernel", "op"):
            changes.extend([("KV_DIRECT ", "keys", "1"), ("KV_DIRECT ", "values", "1")])
        rejects(validate, lines[1:], True, workload)
        rejects(validate, ["FIRMWARE rows=128", *lines], True, workload)
    if workload.pass_line:
        missing = [line for line in lines if line != workload.pass_line]
        rejects(validate, missing, True, workload)
        rejects(validate, [lines[0], workload.pass_line, *missing[1:]], True, workload)
        rejects(validate, lines + [workload.pass_line], True, workload)
    if workload.scope == "model":
        changes.extend([("CONNECTED ", "end", "986"), ("KV ", "layer", "28"),
                        ("PLACEMENT op=CPY ", "unsupported", "0"),
                        ("PLACEMENT op=GET_ROWS ", "cpu_calls", "0")])
        slots = [index for index, line in enumerate(lines) if line.startswith("KV ")]
        changed = lines.copy()
        changed[slots[2]] = lines[slots[0]].replace("layer=0", "layer=1")
        rejects(validate, changed, True, workload)
    if workload.fixture == "dense":
        changes.extend([("FIXTURE ", "sha256", "bad"), ("DIFF ", "errors", "1"),
                        ("DIFF ", "relative_l2_ppm", "25001"), ("DIFF ", "elements", "1")])
        if workload.scope == "layer" and workload.tile == 128 and workload.kv == "xsai":
            changes.extend([("KV_BITS ", "errors", "1"), ("KV_BITS ", "digest", "-1"),
                            ("KV_DIRECT ", "values", "999")])
            rejects(validate, [line for line in lines if not line.startswith("KV_BITS ")], True, workload)
        rejects(validate, lines, False, workload)
    for prefix, key, value in changes:
        modified = [re.sub(rf"\b{key}=\S+", f"{key}={value}", line) if line.startswith(prefix) else line
                    for line in lines]
        require(lines != modified, f"missing test field {prefix}{key}")
        rejects(validate, modified, True, workload)
    rejects(validate, lines + ["PROFILE setup_cycles=1"], True, workload)
    rejects(validate, lines + ["CONFIG workspace=0 workspace=1"], True, workload)


def check_uart(lines, reference, digest, workload):
    jobs = [index for index, line in enumerate(lines) if line.startswith("PLDM job: ")]
    require(jobs and re.fullmatch(r"PLDM job: job-[\w-]+", lines[jobs[-1]]), "missing firmware job ID")
    require(sum(line.startswith("firmware=") for line in lines) == 1, "expected one firmware upload")
    lines = lines[jobs[-1]:]
    states = [line for line in lines if line.startswith("XLAB-FW ")]
    require(states == ["XLAB-FW state=done result=0"], "firmware did not complete")
    uploads = [line for line in lines if line.startswith("firmware=")]
    require(len(uploads) == 1 and uploads[0].endswith(" sha256=" + digest), "firmware image mismatch")
    preload = f"preload_bytes={workload.ram_mib << 20}"
    require([line for line in lines if line.startswith("preload_bytes=")] == [preload], "wrong firmware preload")
    exits = [line for line in lines if line.startswith("Exit with code")]
    require(exits == ["Exit with code = 0"], "expected one successful firmware exit")
    passed = workload.pass_line
    require(lines.count(passed) == 1 and lines.index(passed) < lines.index(exits[0])
            < lines.index(states[0]), "missing or misplaced firmware success")
    require(not any("BAD trap" in line or line.startswith(FAILURES) for line in lines),
            "firmware reported a failure")

    def signature(records):
        # Compare in order against an already validated simulator trace. The
        # hardware's timings can differ; the graph, routes and sample IDs cannot.
        result = []
        for line in records:
            if not line.startswith(TRACE + BOOT_RECORDS + ("llama-bench-am Qwen3", "XSAI ")):
                continue
            if line.startswith("DIFF "):
                diff = re.fullmatch(r"DIFF weights=(\w+) elements=(\d+) errors=0 max_abs_micro=(\d+) relative_l2_ppm=(\d+)", line)
                require(diff and int(diff[4]) <= 25000, "firmware differential failed")
                if workload.scope == "kernel":
                    require(int(diff[3]) == int(diff[4]) == 0, "firmware kernel mismatch")
                line = f"DIFF weights={diff[1]} elements={diff[2]}"
            elif line.startswith("MEASURE "):
                line = re.sub(r"\b(cycles|instret)=[1-9]\d*\b", r"\1=*", line)
            elif line.startswith("ESTIMATE "):
                line = re.sub(r"\b(layer_cycles|layers_x28|corrected_cycles)=[1-9]\d*\b", r"\1=*", line)
            else:
                line = re.sub(r"\b(setup|copy|allocation|gemm|cpu)_cycles=[1-9]\d*\b", r"\1_cycles=*", line)
            result.append(line)
        return result

    require(signature(lines) == signature(reference), "firmware graph, memory or route differs from CModel")
    require(lines.index(uploads[0]) < lines.index(preload) <
            next(i for i, line in enumerate(lines) if line.startswith(workload.boot_prefix)), "invalid firmware trace")
    return [line for line in lines if line.startswith("MEASURE ")]


def uart_controls(reference, digest, workload):
    # Parser tests only: wrap real simulator records in synthetic loader metadata.
    guest = reference[:reference.index(workload.pass_line) + 1]
    records = ["PLDM job: job-test", f"firmware=test.bin sha256={digest}",
               f"preload_bytes={workload.ram_mib << 20}", *guest,
               "Exit with code = 0", "XLAB-FW state=done result=0"]
    samples = check_uart(records, reference, digest, workload)
    require(samples, "no UART test samples")
    rejects(check_uart, records, reference, "0" * 64, workload)
    rejects(check_uart, records + [workload.pass_line], reference, digest, workload)
    for prefix in ("preload_bytes=", workload.boot_prefix, "CONFIG ", "ROUTE ", "KV_DIRECT ",
                   "MEASURE ", workload.pass_line, *(("DIFF ",) if workload.fixture == "dense" else ())):
        rejects(check_uart, [r for r in records if not r.startswith(prefix)], reference, digest, workload)
    for cycles in (0, 1):
        changed = [re.sub(r"\bcycles=\d+", f"cycles={cycles}", r) if r == samples[0] else r for r in records]
        if cycles:
            check_uart(changed, reference, digest, workload)
        else:
            rejects(check_uart, changed, reference, digest, workload)


def check_summary(lines, workload, samples, clock_mhz):
    require(not any(line.startswith("llama-bench-am FAIL") for line in lines), "failed benchmark in log")
    expected = []
    numerator = workload.pp * clock_mhz * 1_000_000
    if workload.fixture == "zero" and workload.scope in ("layer", "model"):
        for index, sample in enumerate(samples, 1):
            prefix = f"TPS stage=pp256 sample={index} assumed_mhz={clock_mhz}"
            if workload.scope == "model":
                expected.append(f"{prefix} measured_model_tps={numerator / sample:.2f}")
            else:
                _, _, _, layer, corrected = sample
                expected.append(f"{prefix} layer_tps={numerator / layer:.2f} "
                                f"projected_28_layers_tps={numerator / (layer * 28):.2f} "
                                f"projected_model_tps={numerator / corrected:.2f}")
    expected.append(f"llama-bench-am PASS: pp256 tg=0 attention=xsai rows={workload.tile} core={workload.core} "
                    f"weights={workload.weights} kv={workload.kv} scope={workload.scope} fixture={workload.fixture}")
    summary = [line for line in lines if line.startswith(("TPS ", "llama-bench-am PASS:"))]
    require(summary == expected, "inconsistent TPS or benchmark summary")
    require(lines.index(summary[0]) > max(index for index, line in enumerate(lines) if line.startswith("CMODEL PASS")),
            "premature benchmark summary")


def image_contract(config):
    # Legacy builds have an explicit FIRMWARE key. Never infer compatibility
    # from an absent or corrupt boot record in a new trace.
    if "FIRMWARE" not in config:
        require(config.get("PRELOAD_MIB") in ("1024", "2048"), "missing image layout")
        return int(config["PRELOAD_MIB"]), BOOT, PASS
    require(config["FIRMWARE"] in ("0", "1"), "invalid archived build")
    if config["FIRMWARE"] == "0":
        return int(config.get("PRELOAD_MIB", "2048")), "PP256_BOOT ", ""
    dense = (config["SCOPE"], config["FIXTURE"], config["WEIGHTS"]) == ("layer", "dense", "channel")
    return int(config.get("PRELOAD_MIB", "1024")), "FIRMWARE ", (
        "XSAI PP256 dense channel PASS" if dense else "XSAI firmware PASS")


def read_verified(log, rtl_config):
    lines = log.read_text().splitlines()
    files = artifacts(lines)
    graph = files["plan.bin"]
    config = dict(line.split("=", 1) for line in (graph.parent / ".build-config").read_text().splitlines())
    require(config["PP"] == "256" and config["TG"] == "0" and config["ROWS"] in ("64", "128"), "expected PP256")
    tile = int(config["ROWS"])
    core = "minimal" if rtl_config == "minimal" else simulator_core(["--rtl-config", rtl_config], tile)
    require(core != "minimal" or tile == 64, "expected 64-row minimal replay")
    dense = config["FIXTURE"] == "dense"
    required = {"llama-bench-am.bin", "plan.bin", "manifest.json", "xsai-blas.a"}
    if dense:
        required.add("fixture.bin")
    require(required <= files.keys() and len(files) == len(required) + 1, "missing image, simulator or provider")
    manifest_hash = validate_manifest(graph, files["manifest.json"])
    fixture_hash = sha256(files["fixture.bin"].read_bytes()).hexdigest() if dense else ""
    workload = Workload(256, 0, "xsai", tile, int(config["WARMUP"]), int(config["REPS"]), core,
                        config["WEIGHTS"], int(config["EXPOSE_GLU"]), config["KV"], PP256, config["SCOPE"],
                        config["FIXTURE"], int(config["WORKSPACE"]), int(config["FUSED_Q8"]), manifest_hash,
                        fixture_hash, *image_contract(config))
    starts = [index for index, line in enumerate(lines) if line.startswith(BOOT_RECORDS)]
    require(len(starts) == (1 if dense else 2), f"unexpected trace count: {log}")
    require(not any(line.startswith("XSAI ") for line in lines[:starts[0]]), "unexpected pre-boot marker")
    verified = lines[starts[-1]:]
    result = validate(verified, True, workload)
    if not dense:
        require(result == validate(lines[starts[0]:starts[1]], False, workload), "mismatched timing trace")
    return lines, files, workload, verified, result


def check(log, uart=None, clock_mhz=2000, rtl_config="DefaultMatrix2TopsConfig", loader_mib=None):
    lines, files, workload, verified, result = read_verified(log, rtl_config)
    graph = files["plan.bin"]
    dense = workload.fixture == "dense"
    check_summary(lines, workload, result[3], clock_mhz)
    rejects(check_summary, lines + ["llama-bench-am FAIL: error"], workload, result[3], clock_mhz)
    rejects(check_summary, [line for line in lines if not line.startswith("llama-bench-am PASS:")],
            workload, result[3], clock_mhz)
    rejects(check_summary, lines + ["TPS stage=pp256 sample=1 measured_model_tps=9999.99"],
            workload, result[3], clock_mhz)
    if not dense and workload.scope in ("layer", "model"):
        changed = [re.sub(r"_tps=\S+", "_tps=invalid", line) if line.startswith("TPS ") else line for line in lines]
        rejects(check_summary, changed, workload, result[3], clock_mhz)
        rejects(check_summary, lines, workload, result[3], clock_mhz + 1)
    controls(verified, workload)
    if workload.pass_line:
        digest = sha256(files["llama-bench-am.bin"].read_bytes()).hexdigest()
        uart_controls(verified, digest, workload)
    if loader_mib is not None:
        require(workload.boot_prefix == BOOT and workload.ram_mib == loader_mib,
                "loader does not match verified image layout")
        print(f"image={files['llama-bench-am.bin']} sha256={digest} preload_mib={loader_mib} success='{PASS}'")
    if uart:
        require(workload.pass_line, "archived run lacks a completion marker")
        output = uart.read_text().splitlines()
        samples = check_uart(output, verified, digest, workload)
        rejects(check_uart, output, verified, "0" * 64, workload)
        for prefix in ("XLAB-FW state=done", workload.pass_line, "Exit with code", "PLDM job: ",
                       workload.boot_prefix, "ROUTE ", "MEASURE ", "COMPUTE ", "PROFILE ", *(("DIFF ",) if dense else ())):
            rejects(check_uart, [line for line in output if not line.startswith(prefix)], verified, digest, workload)
        exit_index = output.index("Exit with code = 0")
        rejects(check_uart, output[:exit_index] + ["Exit with code = 1"] + output[exit_index + 1:], verified, digest, workload)
        rejects(check_uart, output[:exit_index] + ["PLDM job: job-other"] + output[exit_index:], verified, digest, workload)
        rejects(check_uart, output[:exit_index] + output[exit_index + 1:] + ["Exit with code = 0"], verified, digest, workload)
        print(f"PASS {uart.name}: same firmware, graph and dispatch", *samples, sep="\n")
    raw = graph.read_bytes()
    rejects(describe, raw[:-1])
    rejects(describe, raw[:4] + b"\x02" + raw[5:])
    with TemporaryDirectory() as directory:
        changed = Path(directory) / "manifest.json"
        changed.write_bytes(files["manifest.json"].read_bytes() + b" ")
        rejects(validate_manifest, graph, changed)
    print(f"PASS {log.name}: artifacts, workload and negative controls")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--uart", type=Path, help="xlab firmware log for the same image")
    parser.add_argument("--loader-mib", type=int, choices=(1024, 2048),
                        help="check the verified image against a loader before submitting it")
    parser.add_argument("--rtl-config", default="DefaultMatrix2TopsConfig",
                        help="expected simulator preset, independent of software tile size")
    parser.add_argument("--tps-mhz", type=int, default=2000, help="expected TPS_MHZ used for throughput reports")
    parser.add_argument("logs", type=Path, nargs="+")
    args = parser.parse_args()
    require(args.tps_mhz > 0, "expected a positive frequency")
    require(not args.uart or len(args.logs) == 1, "compare one firmware run at a time")
    for path in args.logs:
        check(path, args.uart, args.tps_mhz, args.rtl_config, args.loader_mib)
