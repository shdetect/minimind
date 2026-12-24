"""Modular per-operator kernel backend configuration (LEGO-brick registry)."""

from __future__ import annotations

import os
from contextlib import contextmanager
from dataclasses import dataclass, replace
from typing import Iterator, Literal

BackendName = Literal["auto", "cudnn", "torch", "eager"]
MoeBackendName = Literal["auto", "cudnn", "cudnn_mxfp8", "torch", "eager"]
LinearBackendName = Literal["auto", "cudnn", "cudnn_mxfp8", "torch", "eager"]
SdpaBackendName = Literal["auto", "cudnn", "cudnn_fp8", "torch", "eager"]
VALID_BACKENDS: tuple[str, ...] = ("auto", "cudnn", "torch", "eager")
MOE_VALID_BACKENDS: tuple[str, ...] = ("auto", "cudnn", "cudnn_mxfp8", "torch", "eager")
LINEAR_VALID_BACKENDS: tuple[str, ...] = ("auto", "cudnn", "cudnn_mxfp8", "torch", "eager")
SDPA_VALID_BACKENDS: tuple[str, ...] = ("auto", "cudnn", "cudnn_fp8", "torch", "eager")
_OP_VALID: dict[str, tuple[str, ...]] = {
    "rmsnorm": VALID_BACKENDS,
    "qk_rope": VALID_BACKENDS,
    "moe": MOE_VALID_BACKENDS,
    "ce": VALID_BACKENDS,
    "linear": LINEAR_VALID_BACKENDS,
    "sdpa": SDPA_VALID_BACKENDS,
}


def _validate(name: str, value: str, *, valid: tuple[str, ...] = VALID_BACKENDS) -> str:
    v = value.strip().lower()
    if v not in valid:
        raise ValueError(f"Invalid {name} backend {value!r}; expected one of {valid}")
    return v


@dataclass(frozen=True)
class KernelConfig:
    """Per-operator backend selection.

    ``auto`` picks ``cudnn`` CuTeDSL kernels when supported on the active device/dtype/shape
    and transparently falls back to ``torch`` (compile-friendly PyTorch ops).
    """

    rmsnorm: BackendName = "auto"
    qk_rope: BackendName = "auto"
    moe: MoeBackendName = "auto"
    ce: BackendName = "auto"
    linear: LinearBackendName = "auto"
    sdpa: SdpaBackendName = "auto"

    @classmethod
    def from_env(cls) -> "KernelConfig":
        base = _validate("MINIMIND_KERNELS", os.environ.get("MINIMIND_KERNELS", "auto"))
        return cls(
            rmsnorm=_validate("MINIMIND_RMSNORM_BACKEND", os.environ.get("MINIMIND_RMSNORM_BACKEND", base)),
            qk_rope=_validate("MINIMIND_QK_ROPE_BACKEND", os.environ.get("MINIMIND_QK_ROPE_BACKEND", base)),
            moe=_validate("MINIMIND_MOE_BACKEND", os.environ.get("MINIMIND_MOE_BACKEND", base), valid=MOE_VALID_BACKENDS),
            ce=_validate("MINIMIND_CE_BACKEND", os.environ.get("MINIMIND_CE_BACKEND", base)),
            linear=_validate("MINIMIND_LINEAR_BACKEND", os.environ.get("MINIMIND_LINEAR_BACKEND", base), valid=LINEAR_VALID_BACKENDS),
            sdpa=_validate("MINIMIND_SDPA_BACKEND", os.environ.get("MINIMIND_SDPA_BACKEND", base), valid=SDPA_VALID_BACKENDS),
        )


# Module global (instead of ContextVar/os.environ per step) so torch.compile traces with zero graph breaks.
_ACTIVE_CONFIG: KernelConfig = KernelConfig.from_env()


def reload_kernel_config() -> KernelConfig:
    """Re-read ``MINIMIND_*`` environment variables into the active global config."""
    global _ACTIVE_CONFIG
    _ACTIVE_CONFIG = KernelConfig.from_env()
    return _ACTIVE_CONFIG


def get_kernel_config() -> KernelConfig:
    """Return the active kernel backend configuration."""
    return _ACTIVE_CONFIG


def resolve_backend(
    requested: str | None,
    op: Literal["rmsnorm", "qk_rope", "moe", "ce", "linear", "sdpa"],
) -> str:
    if requested is not None:
        return _validate(op, requested, valid=_OP_VALID[op])
    return getattr(_ACTIVE_CONFIG, op)


@contextmanager
def use_kernels(
    *,
    default: BackendName | None = None,
    rmsnorm: BackendName | None = None,
    qk_rope: BackendName | None = None,
    moe: MoeBackendName | None = None,
    ce: BackendName | None = None,
    linear: LinearBackendName | None = None,
    sdpa: SdpaBackendName | None = None,
) -> Iterator[KernelConfig]:
    """Temporarily swap any subset of operator backends."""
    global _ACTIVE_CONFIG
    prev = _ACTIVE_CONFIG
    cur = prev
    if default is not None:
        d = _validate("default", default)
        cur = KernelConfig(rmsnorm=d, qk_rope=d, moe=d, ce=d, linear=d, sdpa=d)
    nxt = replace(
        cur,
        rmsnorm=_validate("rmsnorm", rmsnorm) if rmsnorm is not None else cur.rmsnorm,
        qk_rope=_validate("qk_rope", qk_rope) if qk_rope is not None else cur.qk_rope,
        moe=_validate("moe", moe, valid=MOE_VALID_BACKENDS) if moe is not None else cur.moe,
        ce=_validate("ce", ce) if ce is not None else cur.ce,
        linear=_validate("linear", linear, valid=LINEAR_VALID_BACKENDS) if linear is not None else cur.linear,
        sdpa=_validate("sdpa", sdpa, valid=SDPA_VALID_BACKENDS) if sdpa is not None else cur.sdpa,
    )
    _ACTIVE_CONFIG = nxt
    try:
        yield nxt
    finally:
        _ACTIVE_CONFIG = prev
