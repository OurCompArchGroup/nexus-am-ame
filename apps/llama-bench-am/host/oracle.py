"""Independent dense PP256 layer fixture. No GGML or XSAI calls."""
import sys
from pathlib import Path

import numpy as np

from manifest import SHAPES, describe


def normalize(values, gamma):
    return values / np.sqrt(np.mean(values ** 2, axis=-1, keepdims=True) + 1e-6) * gamma


def rotary(values):
    frequency = 1_000_000.0 ** (-np.arange(64) / 64.0)
    phase = np.arange(256)[:, None, None] * frequency
    cosine, sine = np.cos(phase), np.sin(phase)
    low, high = np.split(values, 2, axis=-1)
    return np.concatenate((low * cosine - high * sine, low * sine + high * cosine), axis=-1).astype("<f4")


def attention(query, key, value):
    query = query.transpose(1, 0, 2)
    key = np.repeat(key.astype("<f2").astype("<f4"), 2, axis=1).transpose(1, 2, 0)
    value = np.repeat(value.astype("<f2").astype("<f4"), 2, axis=1).transpose(1, 0, 2)
    logits = (query @ key) / np.sqrt(128.0)
    logits[:, np.triu_indices(256, 1)[0], np.triu_indices(256, 1)[1]] = -np.inf
    probabilities = np.exp(logits - logits.max(axis=-1, keepdims=True))
    probabilities /= probabilities.sum(axis=-1, keepdims=True)
    return (probabilities @ value).transpose(1, 0, 2).reshape(256, 2048).astype("<f4")


def generate(weights, plan, scope):
    graph = describe(plan.read_bytes())["graphs"][0]
    if graph["tokens"] != 256 or weights not in ("group", "channel", "tensor"):
        raise ValueError("unsupported reference fixture")
    rng = np.random.default_rng(20261216)
    if scope == "kernel" and weights == "channel":
        values = rng.integers(-127, 128, (256, 1024)).astype("<f4")
        values[:, 0] = 127
        codes = rng.integers(-31, 32, (2048, 1024), dtype=np.int8)
        scales = rng.integers(1, 16, 2048).astype("<f4") / 256
        expected = (values @ codes.astype("<f4").T) * scales
        return b"".join(item.tobytes() for item in (values, codes, scales, expected))
    if scope != "layer":
        raise ValueError("unsupported differential scope")
    hidden = rng.standard_normal((256, 1024)).astype("<f4")
    gamma = [rng.uniform(0.8, 1.2, size).astype("<f4") for size in (1024, 128, 128, 1024)]
    records = [hidden.tobytes(), *(values.tobytes() for values in gamma)]

    def project(values, index):
        depth, columns = SHAPES[index]
        codes = rng.integers(-31, 32, (columns, depth), dtype=np.int8)
        groups = depth // 32 if weights == "group" else 1
        shape = (1, 1) if weights == "tensor" else (columns, groups)
        scales = (rng.uniform(0.75, 1.25, shape) / (20 * np.sqrt(depth))).astype("<f4")
        if weights == "group":
            blocks = np.empty((columns, groups), dtype=[("scale", "<f2"), ("codes", "i1", (32,))])
            blocks["scale"] = scales
            blocks["codes"] = codes.reshape(columns, groups, 32)
            scales = blocks["scale"].astype("<f4")
            records.append(blocks.tobytes())
        else:
            records.extend((codes.tobytes(), scales.tobytes()))
        source = values.reshape(1, -1) if weights == "tensor" else values.reshape(-1, depth // groups)
        steps = np.max(np.abs(source), axis=1, keepdims=True) / 127
        quantized = np.rint(source / np.where(steps > 0, steps, 1)).clip(-127, 127)
        activation = (quantized * steps).reshape(256, depth)
        matrix = codes.astype("<f4").reshape(columns, groups, -1) * scales[..., None]
        return activation @ matrix.reshape(columns, depth).T

    norm = normalize(hidden, gamma[0])
    query = rotary(normalize(project(norm, 0).reshape(256, 16, 128), gamma[1]))
    value = project(norm, 1).reshape(256, 8, 128)
    key = rotary(normalize(project(norm, 2).reshape(256, 8, 128), gamma[2]))
    residual = hidden + project(attention(query, key, value), 3)
    norm = normalize(residual, gamma[3])
    gate, up = project(norm, 4), project(norm, 5)
    output = residual + project(gate / (1 + np.exp(-gate)) * up, 6)
    if not np.isfinite(output).all() or np.std(output - hidden) < 0.1:
        raise ValueError("degenerate oracle")
    return b"".join(records) + output.astype("<f4").tobytes()


if __name__ == "__main__":
    Path(sys.argv[3]).write_bytes(generate(sys.argv[1], Path(sys.argv[2]), sys.argv[4]))
