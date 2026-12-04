import math
from collections.abc import Callable, Iterable
from typing import Optional

import numpy as np
import numpy.typing as npt
import torch
import torch.nn as nn
from einops import einsum, rearrange


class Linear(nn.Module):
    def __init__(self, in_features: int, out_features: int, device: torch.device = None, dtype: torch.dtype = None):
        super().__init__()

        weight_inits = torch.empty(out_features, in_features, device=device, dtype=dtype)

        std = math.sqrt(2 / (in_features + out_features))
        nn.init.trunc_normal_(weight_inits, mean=0.0, std=std, a=-3 * std, b=3 * std)

        self.weights = nn.Parameter(weight_inits)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return einsum(self.weights, x, "output input, ... input  -> ... output")


class Embedding(nn.Module):
    def __init__(self, num_embeddings: int, embedding_dim: int, device: torch.device = None, dtype: torch.dtype = None):
        super().__init__()

        embeddings_init = torch.empty(num_embeddings, embedding_dim, device=device, dtype=dtype)
        nn.init.trunc_normal_(embeddings_init, mean=0, std=1, a=-3.0, b=3.0)

        self.embeddings = nn.Parameter(embeddings_init)

    def forward(self, token_ids: torch.Tensor) -> torch.Tensor:
        # output_embeddings = []
        # for token_id in token_ids:
        #     output_embeddings.append(self.embeddings[token_id])

        # return torch.stack(output_embeddings)

        return self.embeddings[token_ids]


class RMSNorm(nn.Module):
    def __init__(self, d_model: int, eps: float = 1e-5, device: torch.device = None, dtype: torch.dtype = None):
        super().__init__()

        self.d_model = d_model
        self.eps = eps

        self.g = nn.Parameter(torch.full((d_model,), 1.0, device=device, dtype=dtype))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        in_dtype = x.dtype

        x = x.to(torch.float32)

        # results = []
        # for token in x.reshape(-1, x.shape[-1]):
        #     result = self.g * token / self.RMS(token)

        #     results.append(result)

        # x = torch.stack(results).reshape_as(x)

        # return x.to(in_dtype)

        rms = torch.sqrt(torch.mean(x * x, dim=-1, keepdim=True) + self.eps)
        x = self.g * x / rms

        return x.to(in_dtype)


def silu(x: torch.Tensor) -> torch.Tensor:
    return x * torch.sigmoid(x)


class SiLU(nn.Module):
    def __init__(self, d_model: int, d_ff: int, device: torch.device = None, dtype: torch.dtype = None):
        super().__init__()
        self.linear = Linear(d_model, d_ff, device=device, dtype=dtype)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        output_linear = self.linear(x)
        return silu(output_linear)


class SwiGLU(nn.Module):
    def __init__(self, d_model: int, d_ff: int, device: torch.device = None, dtype: torch.dtype = None):
        super().__init__()

        self.linear_inner = Linear(d_model, d_ff, device=device, dtype=dtype)
        self.SiLU = SiLU(d_model, d_ff, device=device, dtype=dtype)
        self.linear_outer = Linear(d_ff, d_model, device=device, dtype=dtype)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear_outer(self.SiLU(x) * self.linear_inner(x))


class RotaryPositionalEmbedding(nn.Module):
    def __init__(
        self, theta: float, d_k: int, max_seq_len: int, device: torch.device = None, dtype: torch.dtype = None
    ):
        super().__init__()
        # angles = [i / theta**((2*k-2)/d_k) for k in range(1, d_k//2 + 1) for i in range(1, max_seq_len + 1)]
        # angles = torch.tensor(angles)

        positions = torch.arange(max_seq_len, device=device, dtype=dtype).unsqueeze(1)
        k = torch.arange(1, d_k // 2 + 1, device=device, dtype=dtype).unsqueeze(0)

        angles = positions / theta ** ((2 * k - 2) / d_k)

        sins = torch.sin(angles)
        coses = torch.cos(angles)

        self.register_buffer("cached_sin", sins, persistent=False)
        self.register_buffer("cached_cos", coses, persistent=False)

    def forward(self, x: torch.Tensor, token_positions: torch.Tensor) -> torch.Tensor:
        x = torch.reshape(x, (*x.shape[:-1], -1, 2))

        sins = self.cached_sin[token_positions]
        coses = self.cached_cos[token_positions]

        sins = sins.unsqueeze(-1)
        coses = coses.unsqueeze(-1)

        p1 = x[..., 0:1]
        p2 = x[..., 1:2]

        rotated_p1 = p1 * coses - p2 * sins
        rotated_p2 = p1 * sins + p2 * coses

        x = torch.cat([rotated_p1, rotated_p2], dim=-1)

        return x.reshape(*x.shape[:-2], -1)


def softmax(x: torch.Tensor, dim: int) -> torch.Tensor:
    x = x - torch.max(x, dim=dim, keepdim=True).values
    x = torch.exp(x)
    return x / torch.sum(x, dim=dim, keepdim=True)


def scaled_dot_product_attention(
    queries: torch.Tensor, keys: torch.Tensor, values: torch.Tensor, mask: torch.Tensor = None
) -> torch.Tensor:
    qk = einsum(queries, keys, "... q_seq_len d_k, ... k_seq_len d_k -> ... q_seq_len k_seq_len")

    qk = qk / math.sqrt(queries.shape[-1])

    if mask is not None:
        qk = qk.masked_fill(~mask, float("-inf"))

    qk_softmaxed = softmax(qk, -1)

    qkv = einsum(qk_softmaxed, values, "... q_seq_len k_seq_len, ... k_seq_len d_v -> ... q_seq_len d_v")

    return qkv


class MultiHeadSelfAttention(nn.Module):
    def __init__(
        self,
        d_model: int,
        num_heads: int,
        theta: float = 10000,
        max_seq_len: int = 128,
        use_rope: bool = True,
        device: torch.device = None,
        dtype: torch.dtype = None,
    ):
        super().__init__()

        self.d_kv = d_model // num_heads
        self.max_seq_len = max_seq_len
        self.use_rope = use_rope

        self.Qlayer = Linear(d_model, d_model, device=device, dtype=dtype)
        self.Klayer = Linear(d_model, d_model, device=device, dtype=dtype)
        self.Vlayer = Linear(d_model, d_model, device=device, dtype=dtype)
        self.Olayer = Linear(d_model, d_model, device=device, dtype=dtype)

        self.RoPE = (
            RotaryPositionalEmbedding(theta, self.d_kv, max_seq_len, device=device, dtype=dtype) if use_rope else None
        )

    def forward(self, x: torch.Tensor, token_positions: torch.Tensor | None = None) -> torch.Tensor:
        Q = self.Qlayer(x)
        K = self.Klayer(x)
        V = self.Vlayer(x)

        Q = torch.reshape(Q, (*Q.shape[:-1], -1, self.d_kv))
        K = torch.reshape(K, (*K.shape[:-1], -1, self.d_kv))
        V = torch.reshape(V, (*V.shape[:-1], -1, self.d_kv))

        Q = rearrange(Q, "... seq_len heads d_kv -> ... heads seq_len d_kv")
        K = rearrange(K, "... seq_len heads d_kv -> ... heads seq_len d_kv")
        V = rearrange(V, "... seq_len heads d_kv -> ... heads seq_len d_kv")

        if self.use_rope:
            if token_positions is None:
                token_positions = torch.arange(x.shape[-2], device=x.device)
            Q = self.RoPE(Q, token_positions)
            K = self.RoPE(K, token_positions)

        mask = ~torch.triu(
            torch.ones((Q.shape[-2], K.shape[-2]), dtype=torch.bool, device=x.device),
            diagonal=1,
        )

        QKV = scaled_dot_product_attention(Q, K, V, mask)

        QKV_concat = rearrange(QKV, "... heads seq_len d_kv -> ... seq_len (heads d_kv)")

        return self.Olayer(QKV_concat)


class TransformerBlock(nn.Module):
    def __init__(
        self,
        d_model: int,
        num_heads: int,
        d_ff: int,
        theta: float = 10000,
        max_seq_len: int = 128,
        use_rope: bool = True,
        device: torch.device = None,
        dtype: torch.dtype = None,
    ):
        super().__init__()
        self.mhsa = MultiHeadSelfAttention(d_model, num_heads, theta, max_seq_len, use_rope, device=device, dtype=dtype)
        self.ffn = SwiGLU(d_model, d_ff, device=device, dtype=dtype)
        self.RMS1 = RMSNorm(d_model, device=device, dtype=dtype)
        self.RMS2 = RMSNorm(d_model, device=device, dtype=dtype)

    def forward(self, x: torch.Tensor, token_positions: torch.Tensor | None = None) -> torch.Tensor:
        attention_layer_output = x + self.mhsa(self.RMS1(x), token_positions)
        ffn_layer_output = attention_layer_output + self.ffn(self.RMS2(attention_layer_output))

        return ffn_layer_output


class TransformerLM(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        context_length: int,
        num_layers: int,
        d_model: int,
        num_heads: int,
        d_ff: int,
        rope_theta: float,
        use_rope: bool = True,
        device: torch.device = None,
        dtype: torch.dtype = None,
    ):
        super().__init__()

        self.architecture = nn.Sequential(
            Embedding(vocab_size, d_model, device=device, dtype=dtype),
            *[
                TransformerBlock(
                    d_model, num_heads, d_ff, rope_theta, context_length, use_rope, device=device, dtype=dtype
                )
                for _ in range(num_layers)
            ],
            RMSNorm(d_model, device=device, dtype=dtype),
            Linear(d_model, vocab_size, device=device, dtype=dtype),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.architecture(x)


def cross_entropy_loss(inputs: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    logits = inputs - torch.max(inputs, dim=1, keepdim=True).values

    log_exps_sums = torch.log(torch.sum(torch.exp(logits), dim=1, keepdim=True))

    results = -logits + log_exps_sums

    rows = torch.arange(targets.shape[0], device=targets.device)

    results = results[rows, targets]

    return torch.sum(results) / (inputs.shape[0])


class AdamW(torch.optim.Optimizer):
    def __init__(
        self,
        params: Iterable[torch.Tensor],
        lr: float = 3e-4,
        eps: float = 1e-8,
        betas: tuple[float, float] = (0.9, 0.999),
        weight_decay: float = 0.01,
    ):
        self.eps = eps
        self.betas = betas
        self.weight_decay = weight_decay

        if lr < 0:
            raise ValueError(f"Invalid learning rate: {lr}")

        defaults = {"lr": lr}

        super().__init__(params, defaults)

    def step(self, closure: Optional[Callable] = None, *, lr: Optional[float] = None):
        loss = None if closure is None else closure()

        for group in self.param_groups:
            group_lr = group["lr"] if lr is None else lr

            for p in group["params"]:
                if p.grad is None:
                    continue

                state = self.state[p]

                t = state.get("t", 1)
                m = state.get("m", 0)
                v = state.get("v", 0)

                grad = p.grad.data

                new_m = self.betas[0] * m + (1 - self.betas[0]) * grad
                new_v = self.betas[1] * v + (1 - self.betas[1]) * grad**2

                a_t = group_lr * (math.sqrt(1 - self.betas[1] ** t) / (1 - self.betas[0] ** t))

                p.data -= a_t * new_m / (torch.sqrt(new_v) + self.eps)
                p.data -= group_lr * self.weight_decay * p.data

                state["t"] = t + 1
                state["m"] = new_m
                state["v"] = new_v

        return loss


def cosine_annealing_scheduler(t, a_max, a_min, T_w, T_c):
    if t < T_w:
        return t * a_max / T_w
    elif t <= T_c:
        return a_min + 0.5 * (1 + math.cos(((t - T_w) / (T_c - T_w)) * math.pi)) * (a_max - a_min)
    else:
        return a_min


def gradient_clipping(parameters: Iterable[torch.nn.Parameter], max_l2_norm: float):

    l2_norm = 0
    for p in parameters:
        if p.grad != None:
            l2_norm += torch.sum(p.grad * p.grad)

    l2_norm = torch.sqrt(l2_norm)

    if l2_norm > max_l2_norm:
        scale = max_l2_norm / (l2_norm + 1e-6)

        for p in parameters:
            if p.grad is not None:
                p.grad *= scale


def data_loader(
    x: npt.NDArray,
    batch_size: int,
    context_length: int,
    device: torch.device = None,
    dtype: torch.dtype = torch.long,
) -> tuple[torch.Tensor, torch.Tensor]:

    starts = np.random.randint(0, len(x) - context_length, size=batch_size)

    # first = []
    # for s in starts:
    #     ls = []

    #     for j in range(context_length):
    #         ls.append(x[s + j])

    #     first.append(ls)

    # second = []

    # for s in starts:
    #     ls = []
    #     for j in range(context_length):
    #         ls.append(x[s + 1 + j])

    #     second.append(ls)

    first = np.stack([x[s : s + context_length] for s in starts])
    second = np.stack([x[s + 1 : s + context_length + 1] for s in starts])

    return (
        torch.tensor(first, device=device, dtype=dtype),
        torch.tensor(second, device=device, dtype=dtype),
    )
