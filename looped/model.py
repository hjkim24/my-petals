"""Ouro layers in plain PyTorch, plus the placement of logical layers on nodes.

No transformers dependency, so a board only needs torch, numpy and safetensors.
A "logical layer" s is one execution of a layer: s = loop * L + layer, 0 <= s < L * T.
"""
import json
import os
from dataclasses import dataclass

import torch
import torch.nn.functional as F


@dataclass
class Config:
    num_hidden_layers: int
    total_ut_steps: int
    hidden_size: int
    intermediate_size: int
    num_attention_heads: int
    num_key_value_heads: int
    head_dim: int
    rms_norm_eps: float
    rope_theta: float
    vocab_size: int
    max_position_embeddings: int

    @classmethod
    def load(cls, model_dir):
        with open(os.path.join(model_dir, "config.json")) as f:
            raw = json.load(f)
        cfg = cls(**{k: raw[k] for k in cls.__dataclass_fields__})
        if cfg.num_key_value_heads != cfg.num_attention_heads or raw.get("rope_scaling"):
            raise ValueError("only Ouro's setting (no grouped KV, no RoPE scaling) is supported")
        return cfg


class Placement:
    """Replication r: one trip round the N nodes covers r loops.

    r=1 is the looped placement, r=T the fully unrolled one. Each visit runs `chunk`
    consecutive logical layers, and visit v always runs on node v % N, so the nodes form a ring.
    """

    def __init__(self, cfg, nodes, replication):
        L, T = cfg.num_hidden_layers, cfg.total_ut_steps
        if T % replication or (L * replication) % nodes:
            raise ValueError(f"replication {replication} does not divide evenly over {nodes} nodes")
        self.nodes, self.replication = nodes, replication
        self.chunk = L * replication // nodes
        self.visits = L * T // self.chunk

    def logical_layers(self, visit):
        return range(visit * self.chunk, (visit + 1) * self.chunk)

    def node_logical_layers(self, node):
        return [s for v in range(node, self.visits, self.nodes) for s in self.logical_layers(v)]


def rms_norm(x, weight, eps):
    y = x.float()
    y = y * torch.rsqrt(y.pow(2).mean(-1, keepdim=True) + eps)
    return weight * y.to(x.dtype)


def rotate_half(x):
    a, b = x.chunk(2, dim=-1)
    return torch.cat((-b, a), dim=-1)


class Weights:
    """Reads only the tensors a node needs, or makes random ones of the same shape."""

    def __init__(self, cfg, model_dir, random_weights, device, dtype):
        self.cfg, self.device, self.dtype, self.random = cfg, device, dtype, random_weights
        self.file = None
        if not random_weights:
            from safetensors import safe_open
            self.file = safe_open(os.path.join(model_dir, "model.safetensors"), "pt", device=str(device))

    def _shape(self, name):
        c = self.cfg
        inner = c.num_attention_heads * c.head_dim
        if name in ("model.embed_tokens.weight", "lm_head.weight"):
            return (c.vocab_size, c.hidden_size)
        part = name.split(".")[-2]
        return {
            "q_proj": (inner, c.hidden_size), "k_proj": (inner, c.hidden_size),
            "v_proj": (inner, c.hidden_size), "o_proj": (c.hidden_size, inner),
            "gate_proj": (c.intermediate_size, c.hidden_size), "up_proj": (c.intermediate_size, c.hidden_size),
            "down_proj": (c.hidden_size, c.intermediate_size),
        }.get(part, (c.hidden_size,))

    def get(self, name):
        if self.file is not None:
            return self.file.get_tensor(name).to(self.dtype)
        shape = self._shape(name)
        if len(shape) == 1:
            return torch.ones(shape, device=self.device, dtype=self.dtype)
        # Seeded by name so that every node holding a layer holds the same weights.
        gen = torch.Generator(device=self.device).manual_seed(sum(ord(ch) * 31 ** (i % 7) for i, ch in enumerate(name)))
        return torch.empty(shape, device=self.device, dtype=self.dtype).normal_(0, 0.02, generator=gen)


LAYER_TENSORS = (
    "self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj",
    "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj",
    "input_layernorm", "input_layernorm_2", "post_attention_layernorm", "post_attention_layernorm_2",
)


class NodeModel:
    """The layers, KV cache and (on node 0) embedding and head that one node holds."""

    def __init__(self, cfg, placement, node, weights, max_ctx):
        self.cfg, self.placement, self.node = cfg, placement, node
        self.device, self.dtype = weights.device, weights.dtype
        logical = placement.node_logical_layers(node)
        self.layers = {
            i: self.load_layer(weights, i)
            for i in sorted({s % cfg.num_hidden_layers for s in logical})
        }
        self.norm = weights.get("model.norm.weight")
        self.embed = weights.get("model.embed_tokens.weight") if node == 0 else None
        self.head = weights.get("lm_head.weight") if node == 0 else None
        # Allocated once: growing a cache by concatenation would need twice the memory at the peak.
        shape = (2, 1, cfg.num_attention_heads, max_ctx, cfg.head_dim)
        self.kv = {s: torch.zeros(shape, device=self.device, dtype=self.dtype) for s in logical}
        self.inv_freq = self.make_inv_freq(cfg, self.device)

    @staticmethod
    def load_layer(weights, i):
        return {t.split(".")[-1]: weights.get(f"model.layers.{i}.{t}.weight") for t in LAYER_TENSORS}

    @staticmethod
    def make_inv_freq(cfg, device):
        d = cfg.head_dim
        return 1.0 / (cfg.rope_theta ** (torch.arange(0, d, 2, device=device).float() / d))

    def memory(self):
        size = lambda t: 0 if t is None else t.element_size() * t.nelement()
        return {
            "distinct_layers": len(self.layers),
            "layer_bytes": sum(size(t) for l in self.layers.values() for t in l.values()),
            "embed_head_bytes": size(self.embed) + size(self.head),
            "kv_bytes": sum(size(t) for t in self.kv.values()),
        }

    def _layer(self, s, x, pos, cos, sin, mask):
        c, w = self.cfg, self.layers[s % self.cfg.num_hidden_layers]
        q_len = x.shape[1]
        h = rms_norm(x, w["input_layernorm"], c.rms_norm_eps)
        q, k, v = (F.linear(h, w[n]).view(1, q_len, -1, c.head_dim).transpose(1, 2) for n in ("q_proj", "k_proj", "v_proj"))
        q, k = q * cos + rotate_half(q) * sin, k * cos + rotate_half(k) * sin
        end = pos + q_len
        cache = self.kv[s]
        cache[0, :, :, pos:end], cache[1, :, :, pos:end] = k, v
        h = F.scaled_dot_product_attention(q, cache[0, :, :, :end], cache[1, :, :, :end], attn_mask=mask)
        h = F.linear(h.transpose(1, 2).reshape(1, q_len, -1), w["o_proj"])
        x = x + rms_norm(h, w["input_layernorm_2"], c.rms_norm_eps)
        h = rms_norm(x, w["post_attention_layernorm"], c.rms_norm_eps)
        h = F.linear(F.silu(F.linear(h, w["gate_proj"])) * F.linear(h, w["up_proj"]), w["down_proj"])
        return x + rms_norm(h, w["post_attention_layernorm_2"], c.rms_norm_eps)

    @torch.inference_mode()
    def run_visit(self, visit, x, pos):
        """Run one visit on x of shape (1, tokens, hidden); pos is the position of the first token."""
        return self.run_layers(self.placement.logical_layers(visit), x, pos)

    def run_layers(self, logical, x, pos):
        q_len = x.shape[1]
        angle = torch.outer(torch.arange(pos, pos + q_len, device=self.device).float(), self.inv_freq)
        angle = torch.cat((angle, angle), dim=-1)
        cos, sin = angle.cos().to(self.dtype), angle.sin().to(self.dtype)
        mask = None
        if q_len > 1:  # True = may attend
            mask = torch.ones(q_len, pos + q_len, dtype=torch.bool, device=self.device).tril(pos)
        for s in logical:
            x = self._layer(s, x, pos, cos, sin, mask)
            if (s + 1) % self.cfg.num_hidden_layers == 0:  # end of a loop
                x = rms_norm(x, self.norm, self.cfg.rms_norm_eps)
        return x
