"""Write a smaller model.safetensors holding only the tensors one node needs (byte copy, little memory).

python looped/split_weights.py SRC_DIR DST_DIR --nodes 6 --node 3 --replications 1,2,4
"""
import argparse
import json
import os
import shutil
import struct
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from model import Config, Placement


def needed_layers(cfg, nodes, node, replications):
    return {s % cfg.num_hidden_layers for r in replications for s in Placement(cfg, nodes, r).node_logical_layers(node)}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("src")
    p.add_argument("dst")
    p.add_argument("--nodes", type=int, default=6)
    p.add_argument("--node", type=int, required=True)
    p.add_argument("--replications", default="1,2,4")
    a = p.parse_args()
    cfg = Config.load(a.src)
    layers = needed_layers(cfg, a.nodes, a.node, [int(r) for r in a.replications.split(",")])
    os.makedirs(a.dst)  # refuses to write into an existing folder
    shutil.copy(os.path.join(a.src, "config.json"), a.dst)
    with open(os.path.join(a.src, "model.safetensors"), "rb") as f:
        size, = struct.unpack("<Q", f.read(8))
        header, base = json.loads(f.read(size)), 8 + size

        def keep(name):
            if name.startswith("model.layers."):
                return int(name.split(".")[2]) in layers
            return name == "model.norm.weight" or (a.node == 0 and name in ("model.embed_tokens.weight", "lm_head.weight"))

        names = sorted((n for n in header if n != "__metadata__" and keep(n)), key=lambda n: header[n]["data_offsets"][0])
        out, pos = {}, 0
        for n in names:
            lo, hi = header[n]["data_offsets"]
            out[n] = {**header[n], "data_offsets": [pos, pos + hi - lo]}
            pos += hi - lo
        blob = json.dumps(out).encode()
        blob += b" " * (-len(blob) % 8)
        with open(os.path.join(a.dst, "model.safetensors"), "wb") as g:
            g.write(struct.pack("<Q", len(blob)) + blob)
            for n in names:
                lo, hi = header[n]["data_offsets"]
                f.seek(base + lo)
                left = hi - lo
                while left:
                    part = f.read(min(left, 16 << 20))
                    if not part:
                        raise EOFError("source file is truncated")
                    g.write(part)
                    left -= len(part)
    print(f"node {a.node}: layers {sorted(layers)}, {pos / 1e9:.2f} GB")


if __name__ == "__main__":
    main()
