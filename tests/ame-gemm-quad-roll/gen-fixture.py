"""Emit the initial matrix data for the bare-metal image as GNU assembly."""

import argparse
import struct


def emit_rows(name, rows, count, directive=".byte"):
    """Repeat a period of physical rows, including a final partial period."""
    print(".balign 64", f".globl {name}", f".type {name}, @object", f"{name}:", sep="\n")

    def emit(row):
        for start in range(0, len(row), 32):
            print(directive, ",".join(map(str, row[start:start + 32])))

    print(".rept", count // len(rows))
    for row in rows:
        emit(row)
    print(".endr")
    for row in rows[:count % len(rows)]:
        emit(row)
    print(f".size {name}, .-{name}")


def encode(value, bits, fmt):
    magnitudes = {
        5: (0, 2, 4, 5), 6: (0, 2, 4, 5),
        7: (0, 0x3c, 0x40, 0x42), 14: (0, 0x3c, 0x40, 0x42),
        8: (0, 0x38, 0x40, 0x44), 15: (0, 0x38, 0x40, 0x44),
        9: (0, 0x3c00, 0x4000, 0x4200), 10: (0, 0x3f80, 0x4000, 0x4040),
        11: (0, 0x3f800000, 0x40000000, 0x40400000),
    }
    if fmt in magnitudes:
        return magnitudes[fmt][abs(value)] | (int(value < 0) << (bits - 1))
    return value & ((1 << bits) - 1)


def operand(name, outer, k, k_major, bits, fmt, row_period, k_period):
    height, width = (k, outer) if k_major else (outer, k)
    unsigned = fmt in (1, 3)
    first = (1 << (bits - 1)) if unsigned else -(row_period // 2)
    codes = [encode(first + i, bits, fmt) for i in range(row_period)]
    rows = []
    for i in range(min(height, k_period if k_major else row_period)):
        values = []
        for j in range(width):
            r, p = (j, i) if k_major else (i, j)
            values.append(codes[r % row_period] if p % k_period >= 3 else 0)
        if bits == 4:
            rows.append(bytes(lo | hi << 4 for lo, hi in zip(values[::2], values[1::2])))
        else:
            rows.append(b"".join(v.to_bytes(bits // 8, "little") for v in values))
    emit_rows(name, rows, height)


def scales(name, height, groups, period, step, fmt):
    low, high = (0x38, 0x44) if fmt == 5 else (129, 130) if fmt == 13 else (127, 128)
    rows = [bytes(high if (r + step * g) % 3 == 0 else low for g in range(groups))
            for r in range(period)]
    emit_rows(name, rows, height)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for opt in ("m", "n", "k", "bits", "atype", "btype", "ctype", "group",
                "ta", "tb", "tc", "acc"):
        parser.add_argument("--" + opt, type=int, required=True)
    a = parser.parse_args()
    print('.data', '.balign 4096', sep='\n')
    operand("input_a", a.m, a.k, a.ta, a.bits, a.atype, 5, 11)
    operand("input_b", a.n, a.k, not a.tb, a.bits, a.btype, 7, 13)
    if a.group:
        scales("scale_a", a.m, a.k // a.group, 5, 1, a.atype)
        scales("scale_b", a.n, a.k // a.group, 7, 2, a.btype)

    height, width = (a.n, a.m) if a.tc else (a.m, a.n)
    if a.acc:
        rows = []
        for i in range(7 if a.tc else 5):
            row = []
            for j in range(width):
                m, n = (j, i) if a.tc else (i, j)
                seed = (m % 5) * 16 + n % 7 + 1
                word = int.from_bytes(struct.pack("<f", seed), "little") if a.ctype == 12 else seed
                row.append(word)
            rows.append(row)
        emit_rows("output_c", rows, height, ".4byte")
    else:
        print(".balign 64", ".globl output_c", ".type output_c, @object", "output_c:",
              f".fill {height * width}, 4, 0xa5a5a5a5", ".size output_c, .-output_c", sep="\n")


if __name__ == "__main__":
    main()
