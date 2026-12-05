"""CARMEN + LoRA + cabeza categórica de la onda de los 6 s siguientes.

API de CARMEN usada (github.com/dlcjfgmlnasa/CARMEN):
  DownstreamModelWrapper(path) · wrapper.model(batch, task="next_pred")  -> paso CAUSAL
  out["encoded"] (B, N, d) · out["next_pred"] (B, N, K, patch) · wrapper.inject_lora(...)
  make_batch([("abp", x)], patch_size, collate_mode="ci", max_length=len(x))

Regla anti-fuga: el escalador de CARMEN calcula loc/scale sobre la ventana completa.
Por eso a CARMEN solo se le pasa el CONTEXTO (pasado) y el bloque objetivo queda fuera:
la sorpresa se calcula siempre en la ÚLTIMA posición del contexto.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def load_wrapper(cfg: dict, device: str = "cuda"):
    from carmen import DownstreamModelWrapper
    name = cfg["carmen"]["weights_file"].replace(".pt", "")
    return DownstreamModelWrapper(name, device=device)


def abp_batch(xs: torch.Tensor, patch_size: int):
    """xs: (B, L) ABP a 100 Hz en mmHg, sin NaN, L múltiplo de patch_size. Una fila por ejemplo."""
    from carmen import make_batch, to_device
    L, dev = xs.shape[1], xs.device
    # make_batch empaqueta en CPU; después se mueve el PackedBatch entero al dispositivo del modelo
    b = make_batch([("abp", x) for x in xs.detach().cpu()], patch_size=patch_size, collate_mode="ci", max_length=L)
    return to_device(b, dev)


def last_position(out: dict, batch) -> torch.Tensor:
    """Vector causal de la última posición válida de cada fila: (B, d)."""
    enc, mask = out["encoded"], out["patch_mask"]          # (B, N, d), (B, N)
    idx = mask.long().sum(1).clamp(min=1) - 1
    return enc[torch.arange(enc.shape[0]), idx]


class ProbHead(nn.Module):
    """Distribución categórica factorizada sobre n_out muestras × n_bins niveles."""

    def __init__(self, d_model: int, n_out: int = 150, n_bins: int = 256, d_inner: int = 1024):
        super().__init__()
        self.n_out, self.n_bins = n_out, n_bins
        self.trunk = nn.Sequential(nn.Linear(d_model + 2, d_inner), nn.GELU(),
                                   nn.Linear(d_inner, d_inner), nn.GELU())
        self.out = nn.Linear(d_inner, n_out * n_bins)
        self.log_temp = nn.Parameter(torch.zeros(()), requires_grad=False)   # escalado de temperatura

    def forward(self, h: torch.Tensor, ctx_stats: torch.Tensor) -> torch.Tensor:
        # ctx_stats: (B, 2) = [media, DE] del contexto en mmHg / 100 (condiciona al nivel de PAM)
        z = self.trunk(torch.cat([h, ctx_stats], -1))
        logits = self.out(z).view(-1, self.n_out, self.n_bins)
        return logits / self.log_temp.exp()


def quantize_target(y: torch.Tensor, mu: torch.Tensor, sd: torch.Tensor, n_bins: int, clip: float) -> torch.Tensor:
    """y: (B, n_out) mmHg -> índices de bin, normalizado con media/DE DEL CONTEXTO."""
    z = ((y - mu[:, None]) / sd[:, None].clamp(min=1.0)).clamp(-clip, clip)
    return ((z + clip) / (2 * clip) * (n_bins - 1)).round().long()


def surprise(logits: torch.Tensor, target_bins: torch.Tensor) -> dict[str, torch.Tensor]:
    """NLL, entropía predictiva H y divergencia D = NLL - H, media por muestra (nats)."""
    logp = F.log_softmax(logits.float(), -1)
    nll = -logp.gather(-1, target_bins[..., None]).squeeze(-1).mean(-1)
    H = -(logp.exp() * logp).sum(-1).mean(-1)
    return {"nll": nll, "H": H, "D": nll - H}


def split_context_target(x100: torch.Tensor, ctx_s: int, block_s: int, head_fs: int):
    """x100: (B, (ctx_s+block_s)*100) -> contexto (B, ctx*100), objetivo diezmado (B, block*head_fs)."""
    nc = ctx_s * 100
    ctx, tgt = x100[:, :nc], x100[:, nc:]
    step = 100 // head_fs
    tgt = tgt.unfold(1, step, step).mean(-1)           # diezmado por promedio de bloques
    mu, sd = ctx.mean(1), ctx.std(1)
    return ctx, tgt, mu, sd


def nll_bits_per_sample(nats: torch.Tensor) -> torch.Tensor:
    return nats / math.log(2)
