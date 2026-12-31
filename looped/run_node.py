"""Run one node of the ring. Node 0 also drives the benchmark. See looped/README.md."""
import argparse
import glob
import json
import os
import resource
import statistics
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import memguard
import power
from model import Config, NodeModel, Placement, Weights
from ring import DATA, HELLO, REPORT, STOP, Ring, pack, pack_json, unpack


def parse():
    p = argparse.ArgumentParser()
    p.add_argument("--model-dir", required=True, help="folder with config.json and model.safetensors")
    p.add_argument("--random-weights", action="store_true", help="need only config.json")
    p.add_argument("--node", type=int, required=True)
    p.add_argument("--hosts", required=True, help="host:port of every node, in order, comma separated")
    p.add_argument("--no-inbound", default="", help="nodes behind a firewall that refuses incoming connections, e.g. 5; same value on every node")
    p.add_argument("--replication", type=int, required=True, help="1 = looped, 4 = fully unrolled")
    p.add_argument("--max-ctx", type=int, required=True, help="KV cache size in tokens")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--dtype", default="bfloat16", choices=["bfloat16", "float16", "float32"])
    p.add_argument("--threads", type=int, default=0)
    # Node 0 only
    p.add_argument("--prompt-len", type=int, default=128)
    p.add_argument("--prompt-ids", help="JSON list of token ids, cut to --prompt-len; replaces the random prompt")
    p.add_argument("--gen", type=int, default=32)
    p.add_argument("--prefill-chunk", type=int, default=256)
    p.add_argument("--prefill-each", action="store_true", help="redo the prompt, with the delay, for every run")
    p.add_argument("--rtt-ms", default="0", help="comma-separated emulated round-trip times")
    p.add_argument("--mbps", type=float, default=0, help="emulated link rate, 0 = no limit")
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--out", help="JSON lines file to append results to")
    p.add_argument("--save-logits", help="save the logits of the first run (testing)")
    return p.parse_args()


def timed_visit(model, visit, x, pos):
    start = time.perf_counter()
    y = model.run_visit(visit, x, pos)
    if model.device.type == "cuda":
        torch.cuda.synchronize()
    spent = time.perf_counter() - start
    model.compute_s = getattr(model, "compute_s", 0.0) + spent
    return y, spent


def gpu_mhz():
    """Current GPU clock on a Jetson; boards without fixed clocks slow down while they wait for messages."""
    for name in glob.glob("/sys/class/devfreq/*gpu*/cur_freq") + glob.glob("/sys/class/devfreq/*.ga10b/cur_freq"):
        with open(name) as f:
            return int(f.read()) / 1e6


def report(model, meters):
    guard, meter = meters
    r = {"compute_s": getattr(model, "compute_s", 0.0), "gpu_mhz": gpu_mhz(), "lowest_available_bytes": guard.lowest if guard else None, "energy_j": meter.joules() if meter else None,
         "node": model.node, **model.memory(), "max_rss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024}
    if model.device.type == "cuda":
        r["cuda_peak_bytes"] = torch.cuda.max_memory_allocated()
        r["cuda_reserved_bytes"] = torch.cuda.max_memory_reserved()
    return r


def serve(ring, model, settings, meters):
    """Node 1..N-1: run each incoming visit and pass the result on."""
    while True:
        kind, visit, pos, tokens, delay, rate, compute, buf = ring.recv()
        if kind == DATA:
            y, t = timed_visit(model, visit, unpack(buf, tokens, model.dtype, model.device), pos)
            ring.send(DATA, visit + 1, pos, tokens, delay, rate, compute + t, pack(y))
        elif kind == HELLO:
            if json.loads(buf) != settings:
                raise SystemExit(f"settings differ from node 0: {json.loads(buf)} != {settings}")
            ring.send(HELLO, payload=bytes(buf))
        elif kind == REPORT:
            ring.send(REPORT, payload=pack_json(json.loads(buf) + [report(model, meters)]))
        else:
            ring.send(STOP)
            return


class Driver:
    def __init__(self, ring, model, meters):
        self.ring, self.model, self.place, self.meters = ring, model, model.placement, meters
        self.messages = 0

    def reports(self):
        nodes = [report(self.model, self.meters)]
        if self.ring:
            self.ring.send(REPORT, payload=pack_json(nodes))
            nodes = json.loads(self.ring.recv()[-1])
        return nodes

    @torch.inference_mode()
    def step(self, ids, pos, delay, rate):
        """One pass of all loops over ids; returns last-token logits and compute seconds of all nodes."""
        x = self.model.embed[torch.tensor(ids, device=self.model.device)][None]
        compute, visit = 0.0, 0
        while visit < self.place.visits:
            x, t = timed_visit(self.model, visit, x, pos)
            compute, visit = compute + t, visit + 1
            if self.ring is None:
                continue
            self.ring.send(DATA, visit, pos, len(ids), delay, rate, compute, pack(x))
            _, visit, _, tokens, _, _, compute, buf = self.ring.recv()
            self.messages += self.place.nodes
            x = unpack(buf, tokens, self.model.dtype, self.model.device)
        start = time.perf_counter()
        logits = (x[0, -1] @ self.model.head.T).float().cpu()
        return logits, compute + time.perf_counter() - start

    def prefill(self, prompt, chunk, delay, rate):
        start = time.perf_counter()
        for pos in range(0, len(prompt), chunk):
            logits, _ = self.step(prompt[pos:pos + chunk], pos, delay, rate)
        return logits, time.perf_counter() - start

    def decode(self, prompt, logits, gen, delay, rate):
        """Generate from the prompt's cache. Entries after the prompt are overwritten, so this can be repeated."""
        tokens, step_s, compute_s, all_logits = [int(logits.argmax())], [], [], [logits]
        self.messages = 0
        for i in range(gen):
            start = time.perf_counter()
            logits, compute = self.step(tokens[-1:], len(prompt) + i, delay, rate)
            step_s.append(time.perf_counter() - start)
            compute_s.append(compute)
            tokens.append(int(logits.argmax()))
            all_logits.append(logits)
        return dict(token_ms=1e3 * statistics.mean(step_s), token_ms_p50=1e3 * statistics.median(step_s),
                    compute_ms=1e3 * statistics.mean(compute_s), messages_per_token=self.messages / gen,
                    tokens=tokens), torch.stack(all_logits)


def main():
    a = parse()
    guard = None
    if a.device.startswith("cuda"):  # boards share memory between CPU and GPU, and other people use them
        guard = memguard.start()
        memguard.cap_cuda()
    meters = (guard, power.start())
    if a.threads:
        torch.set_num_threads(a.threads)
    cfg = Config.load(a.model_dir)
    hosts = [h.rsplit(":", 1) for h in a.hosts.split(",")]
    n = len(hosts)
    if a.max_ctx > cfg.max_position_embeddings:
        raise SystemExit(f"--max-ctx exceeds the model limit of {cfg.max_position_embeddings}")
    place = Placement(cfg, n, a.replication)
    dtype, device = getattr(torch, a.dtype), torch.device(a.device)
    model = NodeModel(cfg, place, a.node, Weights(cfg, a.model_dir, a.random_weights, device, dtype), a.max_ctx)
    settings = dict(nodes=n, replication=a.replication, max_ctx=a.max_ctx, dtype=a.dtype, random=a.random_weights,
                    layers=cfg.num_hidden_layers, loops=cfg.total_ut_steps, hidden=cfg.hidden_size)
    print(f"node {a.node} ready: {model.memory()}", file=sys.stderr, flush=True)
    ring = None
    if n > 1:
        ring = Ring(a.node, hosts, {int(k) for k in a.no_inbound.split(",") if k})
    if a.node:
        return serve(ring, model, settings, meters)

    if ring:
        ring.send(HELLO, payload=pack_json(settings))
        ring.recv()
    if a.prompt_ids:
        with open(a.prompt_ids) as f:
            prompt = json.load(f)[:a.prompt_len]
        if len(prompt) < a.prompt_len:
            raise SystemExit("--prompt-ids holds fewer tokens than --prompt-len")
    else:
        prompt = torch.randint(0, cfg.vocab_size, (a.prompt_len,), generator=torch.Generator().manual_seed(0)).tolist()
    if len(prompt) + a.gen > a.max_ctx:
        raise SystemExit("prompt + generated tokens exceed --max-ctx")
    drv, rate = Driver(ring, model, meters), a.mbps * 1e6 / 8
    warm, _ = drv.prefill(prompt[:16], a.prefill_chunk, 0.0, 0.0)  # its KV entries are overwritten
    drv.decode(prompt[:16], warm, 2, 0.0, 0.0)
    if not a.prefill_each:
        first, prefill_s = drv.prefill(prompt, a.prefill_chunk, 0.0, 0.0)
        prefill_rtt = 0.0
    rows = []
    for rtt in (float(v) for v in a.rtt_ms.split(",")):
        for rep in range(a.repeats):
            if a.prefill_each:
                first, prefill_s = drv.prefill(prompt, a.prefill_chunk, rtt / 2e3, rate)
                prefill_rtt = rtt
            before = drv.reports()
            res, logits = drv.decode(prompt, first, a.gen, rtt / 2e3, rate)
            after = drv.reports()
            used = [y["energy_j"] - x["energy_j"] for x, y in zip(before, after) if y["energy_j"] is not None]
            res["node_compute_ms"] = [1e3 * (y["compute_s"] - x["compute_s"]) / a.gen for x, y in zip(before, after)]
            res["node_gpu_mhz"] = [y["gpu_mhz"] for y in after]
            res.update(prefill_s=prefill_s, prefill_rtt_ms=prefill_rtt, prefill_chunk=a.prefill_chunk,
                       payload_bytes_per_token=res["messages_per_token"] * cfg.hidden_size * dtype.itemsize,
                       joules_per_token=sum(used) / a.gen if len(used) == n else None)
            if a.save_logits and not rows:
                torch.save({"prompt": prompt, "logits": logits, "tokens": res["tokens"]}, a.save_logits)
            rows.append({**settings, "rtt_ms": rtt, "mbps": a.mbps, "repeat": rep, "prompt_len": len(prompt), "gen": a.gen, **res})
            print({k: round(v, 2) if isinstance(v, float) else v for k, v in rows[-1].items() if k not in ("tokens", "hidden", "layers", "loops")}, flush=True)
    nodes = drv.reports()
    if ring:
        ring.send(STOP)
        ring.recv()
    for r in nodes:
        print(r, flush=True)
    if a.out:
        with open(a.out, "a") as f:
            for row in rows:
                f.write(json.dumps({**row, "node_memory": nodes}) + "\n")


if __name__ == "__main__":
    main()
