"""RMSNorm LEGO brick: ``cudnn`` (CuTeDSL SM100+) / ``torch`` (F.rms_norm) / ``eager``."""

from __future__ import annotations

import torch
import torch.nn.functional as F

from ._cudnn_loader import ensure_cudnn_loaded, is_cudnn_cutedsl_available
from .config import resolve_backend

_MIN_CUDNN_ROWS = 64


def _can_use_cudnn(x: torch.Tensor) -> bool:
    if not (x.is_cuda and x.dtype in (torch.bfloat16, torch.float16) and is_cudnn_cutedsl_available()):
        return False
    c = x.shape[-1]
    rows = x.numel() // c if c > 0 else 0
    return c >= 8 and (c % 8 == 0) and rows >= _MIN_CUDNN_ROWS


@torch.library.custom_op("minimind::cudnn_rmsnorm_fwd", mutates_args=())
def _cudnn_rmsnorm_fwd(x: torch.Tensor, weight: torch.Tensor, eps: float) -> tuple[torch.Tensor, torch.Tensor]:
    ensure_cudnn_loaded()
    from cudnn.norm import NormVariant, norm_fprop

    c = x.shape[-1]
    x2d = x.reshape(-1, c).contiguous()
    w_io = weight.to(x2d.dtype).contiguous()
    y2d, _, rstd = norm_fprop(NormVariant.RMS_NORM, x2d, w_io, normalized_shape=[c], eps=eps)
    return y2d.view_as(x), rstd


@_cudnn_rmsnorm_fwd.register_fake
def _(x: torch.Tensor, weight: torch.Tensor, eps: float) -> tuple[torch.Tensor, torch.Tensor]:
    rows = x.numel() // x.shape[-1]
    return torch.empty_like(x), x.new_empty((rows,), dtype=torch.float32)


@torch.library.custom_op("minimind::cudnn_rmsnorm_bwd", mutates_args=())
def _cudnn_rmsnorm_bwd(
    dy: torch.Tensor, x: torch.Tensor, weight: torch.Tensor, rstd: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    ensure_cudnn_loaded()
    from cudnn.norm import NormVariant, norm_bprop

    c = x.shape[-1]
    x2d = x.reshape(-1, c).contiguous()
    dy2d = dy.reshape(-1, c).contiguous()
    w_io = weight.to(x2d.dtype).contiguous()
    dx2d, dgamma, _ = norm_bprop(NormVariant.RMS_NORM, dy2d, x2d, w_io, None, rstd, normalized_shape=[c])
    return dx2d.view_as(x), dgamma.to(weight.dtype)


@_cudnn_rmsnorm_bwd.register_fake
def _(
    dy: torch.Tensor, x: torch.Tensor, weight: torch.Tensor, rstd: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    return torch.empty_like(x), torch.empty_like(weight)


def _setup_ctx(ctx, inputs, output):
    x, weight, _eps = inputs
    _y, rstd = output
    ctx.save_for_backward(x, weight, rstd)


def _backward(ctx, grad_y, _grad_rstd):
    x, weight, rstd = ctx.saved_tensors
    dx, dw = _cudnn_rmsnorm_bwd(grad_y, x, weight, rstd)
    return dx, dw, None


_cudnn_rmsnorm_fwd.register_autograd(_backward, setup_context=_setup_ctx)


def _eager_rmsnorm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    xf = x.float()
    return (weight * (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps))).type_as(x)


def _torch_rmsnorm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    return F.rms_norm(x, (x.shape[-1],), weight.to(x.dtype), eps)


def rms_norm(
    x: torch.Tensor,
    weight: torch.Tensor,
    eps: float = 1e-6,
    *,
    backend: str | None = None,
) -> torch.Tensor:
    """Apply RMSNorm with swappable backend (``auto`` / ``cudnn`` / ``torch`` / ``eager``)."""
    mode = resolve_backend(backend, "rmsnorm")
    if mode == "eager":
        return _eager_rmsnorm(x, weight, eps)
    if mode in ("auto", "cudnn"):
        if _can_use_cudnn(x):
            return _cudnn_rmsnorm_fwd(x, weight, eps)[0]
        if mode == "cudnn":
            # Graceful fallback when runtime shape/dtype/device cannot use CuTeDSL (e.g. CPU or tiny decode).
            return _torch_rmsnorm(x, weight, eps)
    return _torch_rmsnorm(x, weight, eps)
