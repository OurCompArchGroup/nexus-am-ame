"""Recheck trusted local PP256 logs and exercise negative controls without simulation."""
import argparse
from hashlib import sha256
from pathlib import Path
import re
from tempfile import TemporaryDirectory

from check import FIRMWARE_PASS, RTL_GEOMETRY, TRACE, Workload, require, simulator_core, validate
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
        ("DISPATCH ", "weights", "0"),
        ("DISPATCH ", "weight_bytes", "0"),
        ("DISPATCH ", "peak_bytes", "905969665"),
        ("PROFILE ", "copy_cycles", "-1"),
        ("PROFILE ", "reused", "999"),
        ("PROFILE ", "glu_i8", "999"),
        ("COMPUTE ", "gemm_calls", "0"),
        ("COMPUTE ", "allocation_cycles", "999999999999"),
        ("COMPUTE ", "failures", "1"),
        ("MEASURE ", "cycles", "0"),
        ("MATRIX ", "core", "invalid"),
        ("MATRIX ", "rows", "0"),
        ("MATRIX ", "i8", "0"),
        ("CMODEL PASS", "verified", "0"),
    ]
    if workload.core in RTL_GEOMETRY:
        changes.append(("MATRIX ", "pe", "0"))
    if workload.scope == "kernel":
        changes.extend([("KERNEL ", "scratch", "1"), ("KERNEL ", "workspace", "-1")])
    if workload.firmware:
        changes.extend([("FIRMWARE ", "row_bytes", "32"), ("REPLAY ", "arena_base", "B0000000"),
                        ("DISPATCH ", "capacity", "905969664")])
        rejects(validate, [line for line in lines if not line.startswith("XSAI PP256 ")], True, workload)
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
        rejects(validate, lines, False, workload)
    for prefix, key, value in changes:
        modified = [re.sub(rf"\b{key}=\S+", f"{key}={value}", line) if line.startswith(prefix) else line
                    for line in lines]
        require(lines != modified, f"missing test field {prefix}{key}")
        rejects(validate, modified, True, workload)
    rejects(validate, lines + ["PROFILE setup_cycles=1"], True, workload)
    rejects(validate, lines + ["CONFIG workspace=0 workspace=1"], True, workload)


def check_uart(lines, reference, digest):
    jobs = [index for index, line in enumerate(lines) if line.startswith("PLDM job: ")]
    require(jobs and re.fullmatch(r"PLDM job: job-[\w-]+", lines[jobs[-1]]), "missing firmware job ID")
    require(sum(line.startswith("firmware=") for line in lines) == 1, "expected one firmware upload")
    lines = lines[jobs[-1]:]
    states = [line for line in lines if line.startswith("XLAB-FW ")]
    require(states == ["XLAB-FW state=done result=0"], "firmware did not complete")
    uploads = [line for line in lines if line.startswith("firmware=")]
    require(len(uploads) == 1 and uploads[0].endswith(" sha256=" + digest), "firmware image mismatch")
    require(lines.count("preload_bytes=1073741824") == 1, "wrong firmware preload")
    exits = [line for line in lines if line.startswith("Exit with code")]
    require(exits == ["Exit with code = 0"], "expected one successful firmware exit")
    require(lines.count(FIRMWARE_PASS) == 1 and lines.index(FIRMWARE_PASS) < lines.index(exits[0])
            < lines.index(states[0]), "missing or misplaced firmware success")

    def signature(records):
        return [re.sub(r"\b(setup|copy|allocation|gemm)_cycles=[1-9]\d*\b", r"\1_cycles=*", line)
                for line in records if line.startswith(TRACE + ("llama-bench-am Qwen3",))
                and not line.startswith(("MEASURE ", "DIFF "))]

    require(signature(lines) == signature(reference), "firmware graph, memory or route differs from CModel")
    records = [line for line in lines if line.startswith(("FIRMWARE ", "MEASURE ", "DIFF ", "ROUTE "))]
    require(len(records) == 4 and lines.index(uploads[0]) < lines.index("preload_bytes=1073741824")
            < lines.index(records[0]) and lines.index(records[-1]) < lines.index(FIRMWARE_PASS),
            "invalid firmware trace")
    geometry = re.fullmatch(r"FIRMWARE rows=(\d+) row_bytes=(\d+) acc_bytes=(\d+)", records[0])
    require(geometry and all(int(value) >= minimum for value, minimum in zip(geometry.groups(), (64, 64, 4))),
            "insufficient matrix capacity")
    sample = re.fullmatch(r"MEASURE stage=pp256 part=layer cycles=([1-9]\d*) instret=([1-9]\d*)", records[1])
    require(sample, "missing measured layer")
    diff = re.fullmatch(r"DIFF weights=channel elements=262144 errors=0 max_abs_micro=\d+ relative_l2_ppm=(\d+)",
                        records[2])
    require(diff and int(diff[1]) <= 25000 and records[3].startswith("ROUTE "), "firmware differential failed")
    return int(sample[1])


def check_summary(lines, workload, samples, clock_mhz):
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


def check(log, uart=None, clock_mhz=2000, rtl_config="DefaultMatrixConfig"):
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
                        fixture_hash, int(config.get("FIRMWARE", "0")))
    prefix = "FIRMWARE " if workload.firmware else "REPLAY "
    starts = [index for index, line in enumerate(lines) if line.startswith(prefix)]
    require(len(starts) == (1 if dense else 2), f"unexpected trace count: {log}")
    verified = lines[starts[-1]:]
    result = validate(verified, True, workload)
    if not dense:
        require(result == validate(lines[starts[0]:starts[1]], False, workload), "mismatched timing trace")
    check_summary(lines, workload, result[3], clock_mhz)
    rejects(check_summary, [line for line in lines if not line.startswith("llama-bench-am PASS:")],
            workload, result[3], clock_mhz)
    rejects(check_summary, lines + ["TPS stage=pp256 sample=1 measured_model_tps=9999.99"],
            workload, result[3], clock_mhz)
    if not dense and workload.scope in ("layer", "model"):
        changed = [re.sub(r"_tps=\S+", "_tps=invalid", line) if line.startswith("TPS ") else line for line in lines]
        rejects(check_summary, changed, workload, result[3], clock_mhz)
        rejects(check_summary, lines, workload, result[3], clock_mhz + 1)
    controls(verified, workload)
    if uart:
        require(workload.firmware, "UART comparison requires a firmware build")
        output = uart.read_text().splitlines()
        digest = sha256(files["llama-bench-am.bin"].read_bytes()).hexdigest()
        cycles = check_uart(output, verified, digest)
        rejects(check_uart, output, verified, "0" * 64)
        for prefix in ("XLAB-FW state=done", FIRMWARE_PASS, "Exit with code", "PLDM job: ",
                       "DIFF ", "ROUTE ", "MEASURE ", "COMPUTE ", "PROFILE "):
            rejects(check_uart, [line for line in output if not line.startswith(prefix)], verified, digest)
        exit_index = output.index("Exit with code = 0")
        rejects(check_uart, output[:exit_index] + ["Exit with code = 1"] + output[exit_index + 1:], verified, digest)
        rejects(check_uart, output[:exit_index] + ["PLDM job: job-other"] + output[exit_index:], verified, digest)
        rejects(check_uart, output[:exit_index] + output[exit_index + 1:] + ["Exit with code = 0"], verified, digest)
        print(f"PASS {uart.name}: same firmware, graph and dispatch; layer cycles={cycles}")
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
    parser.add_argument("--rtl-config", default="DefaultMatrixConfig",
                        help="expected simulator preset, independent of software tile size")
    parser.add_argument("--tps-mhz", type=int, default=2000, help="expected TPS_MHZ used for throughput reports")
    parser.add_argument("logs", type=Path, nargs="+")
    args = parser.parse_args()
    require(args.tps_mhz > 0, "expected a positive frequency")
    require(not args.uart or len(args.logs) == 1, "compare one firmware run at a time")
    for path in args.logs:
        check(path, args.uart, args.tps_mhz, args.rtl_config)
