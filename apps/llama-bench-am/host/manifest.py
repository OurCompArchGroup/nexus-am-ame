"""Derive and validate the Qwen3-0.6B replay contract from an LP64 archive."""
import hashlib
import json
import struct
import sys
from pathlib import Path


TENSOR = struct.Struct("<3Q4q4Q4i10i16i64s")
PP256 = "244d06267e7b6a7e53d0f79e04fea2af9c65e002e9e4d77915acf4dfad4b4fb8"
OPS = {2: "add", 7: "mul", 25: "rms_norm", 29: "mul_mat", 34: "cpy", 36: "reshape",
       37: "view", 38: "permute", 40: "get_rows", 42: "set_rows", 48: "rope",
       73: "flash_attn_ext", 94: "swiglu"}
SHAPES = [(1024, 2048), (1024, 1024), (1024, 1024), (2048, 1024),
          (1024, 3072), (1024, 3072), (3072, 1024)]


def require(condition, message):
    if not condition:
        raise ValueError(message)


def describe(raw):
    offset = 0

    def read(fmt):
        nonlocal offset
        record = struct.Struct("<" + fmt)
        require(record.size <= len(raw) - offset, "truncated graph")
        fields = record.unpack_from(raw, offset)
        offset += record.size
        return fields

    magic, version, arena = read("IIQ")
    require((magic, version) == (0x414D5147, 1), "unknown archive version")
    digest = hashlib.sha256(raw).hexdigest()
    graphs = []
    while offset < len(raw):
        tokens, count, nodes, inputs = read("4I")
        require((count, nodes, inputs) == (1359, 987, 6), "graph dimensions")
        end = offset + count * TENSOR.size
        require(end <= len(raw), "truncated tensor table")
        table = list(TENSOR.iter_unpack(raw[offset:end]))
        offset = end
        require(read(f"{nodes}I") == tuple(range(nodes)), "unordered graph")
        controls = {}
        for unused in range(inputs):
            index, size = read("II")
            require(nodes <= index < count and index not in controls and size == table[index][1]
                    and offset + size <= len(raw), "invalid input")
            controls[index] = raw[offset:offset + size]
            offset += size
        for index, row in enumerate(table):
            require(0 < row[1] <= arena - row[0] and all(-1 <= ref < count for ref in row[14:25]),
                    "invalid tensor range or edge")
            if row[14] >= 0:
                require(row[0] == table[row[14]][0] + row[2], "bad view")
            if index < nodes:
                require(row[12] in OPS and all(ref < index or ref >= nodes or
                        (row[12] == 34 and ref == index) for ref in row[15:25]), "bad operation or dependency")
        names = [row[-1].partition(b"\0")[0].decode() for row in table]
        operations = [OPS[row[12]] for row in table[:nodes]]
        mask = operations.index("cpy")
        require(operations.count("cpy") == 1 and table[mask][11] == 1 and
                table[mask][3:5] == (256, tokens), "mask cast")
        layers = []
        begin = 1
        weights = []
        for layer in range(28):
            stop = names.index(f"l_out-{layer}") + 1
            split = names.index(f"ffn_inp-{layer}")
            flash = operations.index("flash_attn_ext", begin, split)
            updates = [index for index in range(begin, flash) if operations[index] == "set_rows"]
            products = [index for index in range(begin, stop) if operations[index] == "mul_mat"]
            require(table[begin][15] == begin - 1 and table[flash][18] == mask and
                    len(updates) == 2 and len(products) == 7 and products[3] < split < products[4],
                    "layer connectivity")
            for slot, update in enumerate(updates):
                require(table[update][14] == table[table[flash][16 + slot]][14], "KV dependency")
            for index, shape in zip(products, SHAPES):
                weight = table[table[index][15]]
                require(weight[11] == 8 and weight[3:5] == shape, "projection type or shape")
                weights.append(weight[0])
            layers.append(dict(begin=begin, split=split, stop=stop, flash=flash, updates=updates, products=products))
            begin = stop
        head = begin
        last = layers[-1]["split"] - 2
        require(operations[last:last + 2] == ["get_rows", "get_rows"] and
                table[last][15] == layers[-1]["products"][3] and table[last + 1][15] == layers[-2]["stop"] - 1
                and table[last][16] == table[last + 1][16] and
                controls.get(table[last][16]) == struct.pack("<i", tokens - 1), "output selection")
        require(head + 3 == nodes and table[head + 2][15] == table[0][15] and
                table[head + 2][3:5] == (151936, 1) and
                len(set(weights + [table[table[0][15]][0]])) == 197, "tied head or weight alias")
        graphs.append(dict(tokens=tokens, tensors=count, nodes=nodes, mask=mask, layers=layers,
                           last=last, head=head, operations=operations,
                           controls={key: hashlib.sha256(value).hexdigest() for key, value in controls.items()}))
    require([graph["tokens"] for graph in graphs] in ([256], [128], [128, 1]), "unexpected token sequence")
    if graphs[0]["tokens"] == 256:
        require(digest == PP256, "PP256 graph changed; review export before replacing the pinned digest")
    return dict(version=1, archive_version=version, graph_sha256=digest, arena_bytes=arena, graphs=graphs)


def encoded(document):
    return (json.dumps(document, indent=2, sort_keys=True) + "\n").encode()


def validate_manifest(plan_path, json_path):
    data = Path(json_path).read_bytes()
    require(data == encoded(describe(Path(plan_path).read_bytes())), "manifest/graph mismatch")
    return hashlib.sha256(data).hexdigest()


def generate(plan_path, json_path, header_path):
    document = describe(plan_path.read_bytes())
    data = encoded(document)
    graph = document["graphs"][0]
    sample = graph["layers"][2]
    bounds = dict(start=sample["begin"], split=sample["split"], stop=sample["stop"],
                  query=sample["products"][0], flash=sample["flash"],
                  **{key: graph[key] for key in ("mask", "last", "head", "nodes")})
    header = "".join(f"#define AM_{key.upper()} {value}\n" for key, value in bounds.items())
    header += f'#define AM_MANIFEST_SHA256 "{hashlib.sha256(data).hexdigest()}"\n'
    json_path.write_bytes(data)
    header_path.write_text(header)


if __name__ == "__main__":
    generate(*map(Path, sys.argv[1:]))
