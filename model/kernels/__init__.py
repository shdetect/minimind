"""Pluggable operator backends (LEGO bricks) for MiniMind.

Swap any brick globally via ``MINIMIND_KERNELS=auto|cudnn|torch|eager``, per operator via
``MINIMIND_{RMSNORM,QK_ROPE,MOE}_BACKEND``, or scoped via ``use_kernels(...)``.
"""

from ._cudnn_loader import is_cudnn_cutedsl_available
from .config import KernelConfig, get_kernel_config, use_kernels
from .moe_grouped import moe_dispatch_mlp
from .qk_norm_rope import qk_norm_rope, qkv_proj_qk_norm_rope
from .rmsnorm import rms_norm

__all__ = [
    "KernelConfig",
    "get_kernel_config",
    "is_cudnn_cutedsl_available",
    "moe_dispatch_mlp",
    "qk_norm_rope",
    "qkv_proj_qk_norm_rope",
    "rms_norm",
    "use_kernels",
]
