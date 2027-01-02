"""Exercise the Makefile without a RISC-V toolchain or PSIM installation."""
import os
from pathlib import Path
import subprocess
import unittest

from check import check_ram


def config(*options):
    # The prebuilt simulator target only checks for `true`. Print the resolved
    # settings alongside it, without including any cross-compilation recipes.
    return subprocess.run([
        "make", "-s", "--no-print-directory", "-C", str(Path(__file__).resolve().parents[1]),
        "model", "RISCV=unused", "XSAI_PERF_SIM=true", *options,
        "--eval=model: | show-settings",
        "--eval=show-settings: ; @echo $(FUSED_Q8) $(ROWS) $(PRELOAD_MIB) $(WARMUP) $(REPS) $(RUN_FLAGS)",
    ], env={"PATH": os.environ["PATH"]}, capture_output=True, text=True, check=False)


class ImageConfig(unittest.TestCase):
    def test_simulator_ram(self):
        check_ram(["--ram-mib", "1024"], 1024)
        for flags in ([], ["--ram-mib"], ["--ram-mib", "2048"], ["--ram-mib", "1024"] * 2):
            with self.subTest(flags=flags), self.assertRaises(SystemExit):
                check_ram(flags, 1024)

    def test_independent_options(self):
        for options, expected in [
            ([], "1 128 2048 0 1"),
            (["SCOPE=layer", "FIXTURE=dense"], "1 128 1024 0 1"),
            (["SCOPE=layer", "FIXTURE=dense", "ROWS=64", "FUSED_Q8=0"], "0 64 1024 0 1"),
            (["SCOPE=layer", "FIXTURE=dense", "PRELOAD_MIB=2048"], "1 128 2048 0 1"),
            (["SCOPE=layer", "FIXTURE=zero", "WARMUP=1", "REPS=2"], "1 128 2048 1 2"),
            (["SCOPE=kernel", "PRELOAD_MIB=1024", "FUSED_Q8=0"], "0 128 1024 0 1"),
        ]:
            with self.subTest(options=options):
                result = config(*options)
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertTrue(result.stdout.startswith(
                    f"{expected} --ram-mib {expected.split()[2]} --rtl-config DefaultMatrix2TopsConfig "), result.stdout)

    def test_invalid_layout_or_options(self):
        for options, error in [
            (["PRELOAD_MIB=1024", "SCOPE=model"], "64 MiB pool"),
            (["PRELOAD_MIB=1024", "SCOPE=layer", "FIXTURE=zero"], "64 MiB pool"),
            (["PRELOAD_MIB=512"], "PRELOAD_MIB must be"),
            (["FIRMWARE=0"], "FIRMWARE was removed"),
            (["FIRMWARE=1", "SCOPE=layer", "FIXTURE=dense"], "FIRMWARE was removed"),
            (["FUSED_Q8=2"], "FUSED_Q8 must be"),
            (["RTL_CONFIG=DefaultMatrix2Tops64Config", "ROWS=128"], "requires ROWS=64"),
        ]:
            with self.subTest(options=options):
                result = config(*options)
                self.assertNotEqual(result.returncode, 0)
                self.assertIn(error, result.stderr)


if __name__ == "__main__":
    unittest.main()
