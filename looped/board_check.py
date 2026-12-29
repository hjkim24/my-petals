"""Checks that need only one board, although the whole model does not fit on it.

weights: run a text through all loops, reading one layer at a time from disk, and print the loss.
memory:  build one node of a placement, fill its KV cache with random inputs, and time decoding.
"""
import argparse
import json
import os
import statistics
import sys
import time

import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import memguard
from model import Config, NodeModel, Placement, Weights

TEXT = ("The Eiffel Tower is a wrought-iron lattice tower in Paris, France. It is named after the engineer "
        "Gustave Eiffel, whose company designed and built the tower from 1887 to 1889. Water boils at 100 degrees "
        "Celsius at sea level, and the Earth goes around the Sun once a year.")


@torch.inference_mode()
def check_weights(cfg, w, model_dir):
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(os.path.join(model_dir, "tokenizer.json"))
    ids = torch.tensor(tok.encode(TEXT).ids, device=w.device)
    x = w.get("model.embed_tokens.weight")[ids][None]
    # A node that would hold everything, with its layers swapped in one at a time.
    whole = Placement(cfg, 1, cfg.total_ut_steps)
    model = NodeModel.__new__(NodeModel)
    model.cfg, model.placement, model.node, model.device, model.dtype = cfg, whole, 0, w.device, w.dtype
    model.norm = w.get("model.norm.weight")
    model.inv_freq = NodeModel.make_inv_freq(cfg, w.device)
    start = time.perf_counter()
    for s in range(cfg.num_hidden_layers * cfg.total_ut_steps):
        i = s % cfg.num_hidden_layers
        model.layers = {i: NodeModel.load_layer(w, i)}
        model.kv = {s: torch.zeros((2, 1, cfg.num_attention_heads, len(ids), cfg.head_dim), device=w.device, dtype=w.dtype)}
        x = model.run_layers([s], x, 0)
    logits = (x[0] @ w.get("lm_head.weight").T).float()
    loss = F.cross_entropy(logits[:-1], ids[1:]).item()
    top1 = (logits[:-1].argmax(-1) == ids[1:]).float().mean().item()
    return {"check": "weights", "tokens": len(ids), "loss": loss, "random_guess_loss": torch.tensor(cfg.vocab_size).log().item(),
            "top1_accuracy": top1, "seconds": time.perf_counter() - start, "next_after_text": tok.decode([int(logits[-1].argmax())])}


@torch.inference_mode()
def check_memory(cfg, w, a, guard):
    before = memguard.available_bytes()
    place = Placement(cfg, a.nodes, a.replication)
    model = NodeModel(cfg, place, a.node, w, a.max_ctx)
    visits = range(a.node, place.visits, a.nodes)
    sync = torch.cuda.synchronize if w.device.type == "cuda" else (lambda: None)

    def inputs(n):
        return torch.randn(1, n, cfg.hidden_size, device=w.device, dtype=torch.float32).to(w.dtype)

    start = time.perf_counter()
    fill = a.max_ctx - a.gen
    for pos in range(0, fill, a.prefill_chunk):
        x = inputs(min(a.prefill_chunk, fill - pos))
        for v in visits:
            model.run_visit(v, x, pos)
    sync()
    prefill = time.perf_counter() - start
    x, times = inputs(1), []
    for i in range(a.gen):
        start = time.perf_counter()
        for v in visits:
            model.run_visit(v, x, fill + i)
        sync()
        times.append(1e3 * (time.perf_counter() - start))
    out = {"check": "memory", "nodes": a.nodes, "node": a.node, "replication": a.replication, "max_ctx": a.max_ctx, **model.memory(),
           "available_before": before, "lowest_available": guard.lowest, "prefill_s_this_node": prefill,
           "decode_ms_per_token_this_node": statistics.median(times)}
    if w.device.type == "cuda":
        out["cuda_reserved_bytes"] = torch.cuda.max_memory_reserved()
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("check", choices=["weights", "memory"])
    p.add_argument("--model-dir", required=True)
    p.add_argument("--random-weights", action="store_true")
    p.add_argument("--nodes", type=int, default=6)
    p.add_argument("--node", type=int, default=1, help="0 also holds embedding and head")
    p.add_argument("--replication", type=int, default=1)
    p.add_argument("--max-ctx", type=int, default=4096)
    p.add_argument("--gen", type=int, default=32)
    p.add_argument("--prefill-chunk", type=int, default=256)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--out", help="JSON lines file to append to")
    a = p.parse_args()
    guard = memguard.start()
    if a.device.startswith("cuda"):
        memguard.cap_cuda()
    cfg = Config.load(a.model_dir)
    w = Weights(cfg, a.model_dir, a.random_weights, torch.device(a.device), torch.bfloat16)
    res = check_weights(cfg, w, a.model_dir) if a.check == "weights" else check_memory(cfg, w, a, guard)
    res.update(device=a.device, torch=torch.__version__)
    print(json.dumps(res), flush=True)
    if a.out:
        with open(a.out, "a") as f:
            f.write(json.dumps(res) + "\n")


if __name__ == "__main__":
    main()
