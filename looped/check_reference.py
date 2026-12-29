"""Check the runner against the published Ouro code on a small random model, over real sockets.

python looped/check_reference.py DIR   # DIR has config.json, modeling_ouro.py, configuration_ouro.py
Needs transformers 4.55 (the runner itself does not).
"""
import importlib
import json
import os
import subprocess
import sys
import tempfile
import types
from concurrent.futures import ThreadPoolExecutor

import torch
from safetensors.torch import save_file

src = sys.argv[1]
pkg = types.ModuleType("ouro_src")
pkg.__path__ = [src]
sys.modules["ouro_src"] = pkg
M = importlib.import_module("ouro_src.modeling_ouro")
C = importlib.import_module("ouro_src.configuration_ouro")
# The published cache class clashes with read-only properties of transformers 4.55.
M.UniversalTransformerCache.key_cache = None
M.UniversalTransformerCache.value_cache = None
M.UniversalTransformerCache.get_mask_sizes = lambda self, cp, i=0: (self.get_seq_length(0) + cp.shape[0], 0)

with open(os.path.join(src, "config.json")) as f:
    raw = json.load(f)
raw.update(hidden_size=128, head_dim=8, intermediate_size=352, vocab_size=512)
work = tempfile.mkdtemp()
with open(os.path.join(work, "config.json"), "w") as f:
    json.dump(raw, f)
cfg = C.OuroConfig(**{k: v for k, v in raw.items() if k not in ("auto_map", "architectures", "torch_dtype", "transformers_version", "model_type")})
cfg._attn_implementation = "eager"
torch.manual_seed(0)
ref = M.OuroForCausalLM(cfg).eval()
save_file({k: v.contiguous() for k, v in ref.state_dict().items()}, os.path.join(work, "model.safetensors"))

here = os.path.dirname(os.path.abspath(__file__))
torch.set_num_threads(1)


def check(case):
    n, r, blocked = case
    out = os.path.join(work, f"{n}_{r}.pt")
    # Two repeats at two delays: decoding again from the same prompt cache must not change anything.
    run = subprocess.run([sys.executable, os.path.join(here, "run_local.py"), "--nodes", str(n), "--replication", str(r), "--model-dir", work,
                          "--max-ctx", "64", "--dtype", "float32", "--device", "cpu", "--threads", "1", "--prompt-len", "40", "--prefill-chunk", "16",
                          "--gen", "8", "--repeats", "2", "--rtt-ms", "0,1", "--no-inbound", blocked, "--save-logits", out, "--out", out + "l"], capture_output=True, text=True)
    if run.returncode:
        return False, f"nodes={n} replication={r}: run failed\n{run.stderr[-2000:]}"
    got = torch.load(out)
    with open(out + "l") as f:
        rows = [json.loads(line) for line in f]
    ids = got["prompt"] + got["tokens"][:-1]
    with torch.no_grad():
        want = ref(torch.tensor([ids]), use_cache=False).logits[0, len(got["prompt"]) - 1:]
    diff = (got["logits"] - want).abs().max().item()
    expected = want.argmax(-1).tolist()
    same = len(rows) == 4 and all(row["tokens"] == expected for row in rows)
    sent = rows[0]["messages_per_token"]
    ok = same and diff < 1e-4 and sent == (0 if n == 1 else n * cfg.total_ut_steps // r)
    return ok, f"nodes={n} replication={r}: max|diff|={diff:.1e} (logits up to {want.abs().max():.2f}), same tokens={same}, messages/token={sent:.0f} -> {'ok' if ok else 'FAIL'}"


failed = False
with ThreadPoolExecutor(3) as pool:
    for ok, line in pool.map(check, [(6, 1, ""), (6, 2, "5"), (6, 4, "0,3"), (2, 1, "1"), (1, 4, "")]):
        failed |= not ok
        print(line, flush=True)
sys.exit(failed)
