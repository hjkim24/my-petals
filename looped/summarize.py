"""Summarize result files: python looped/summarize.py results*.jsonl

Prints one row per setting, the prediction from the zero-delay run, and whether all placements gave the same tokens.
"""
import json
import statistics as st
import sys
from collections import defaultdict

groups, tokens = defaultdict(list), defaultdict(set)
for name in sys.argv[1:]:
    with open(name) as f:
        for row in map(json.loads, f):
            if row["mbps"]:
                raise SystemExit("bandwidth-limited runs are not handled here")
            groups[row["max_ctx"], row["prompt_len"], row["replication"], row["rtt_ms"]].append(row)
            tokens[row["prompt_len"], row["gen"]].add((row["replication"], tuple(row["tokens"])))

base = {k[:3]: st.mean(r["token_ms"] for r in rows) for k, rows in groups.items() if k[3] == 0}
print("ctx prompt repl rtt_ms runs token_ms sd predicted compute_ms first_token_s msgs KiB/token J/token max_node_GiB min_free_MiB")
for key in sorted(groups):
    rows = groups[key]
    ms = [r["token_ms"] for r in rows]
    pred = base[key[:3]] + rows[0]["messages_per_token"] * key[3] / 2 if key[:3] in base else float("nan")
    first = [r["prefill_s"] for r in rows if r["prefill_rtt_ms"] == key[3]]
    joules = [r["joules_per_token"] for r in rows if r["joules_per_token"] is not None]
    nodes = [n for r in rows for n in r["node_memory"]]
    peak = max(n.get("cuda_reserved_bytes") or n["max_rss_bytes"] for n in nodes)
    free = [n["lowest_available_bytes"] for n in nodes if n["lowest_available_bytes"]]
    print(*key[:3], f"{key[3]:g}", len(rows), f"{st.mean(ms):.1f}", f"{st.stdev(ms) if len(ms) > 1 else 0:.1f}", f"{pred:.1f}",
          f"{st.mean(r['compute_ms'] for r in rows):.1f}", f"{st.mean(first):.2f}" if first else "-", f"{rows[0]['messages_per_token']:g}",
          f"{rows[0]['payload_bytes_per_token'] / 1024:g}", f"{st.mean(joules):.2f}" if joules else "-",
          f"{peak / 2**30:.2f}", f"{min(free) / 2**20:.0f}" if free else "-")
print("\nper-node compute ms/token (nodes 0..N-1), GPU MHz after the run")
for key in sorted(groups):
    rows = [r for r in groups[key] if "node_compute_ms" in r]
    if rows:
        print(*key[:3], f"{key[3]:g}", " ".join(f"{st.mean(c):.1f}" for c in zip(*(r["node_compute_ms"] for r in rows))), "|", *("-" if m is None else f"{m:.0f}" for m in rows[-1]["node_gpu_mhz"]))
for (prompt, gen), seen in sorted(tokens.items()):
    placements, outputs = {r for r, _ in seen}, {t for _, t in seen}
    print(f"prompt {prompt}, {gen} tokens: replications {sorted(placements)} -> {'same tokens' if len(outputs) == 1 else f'{len(outputs)} DIFFERENT outputs'}")
