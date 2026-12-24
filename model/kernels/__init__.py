"""Pluggable operator backends (LEGO bricks) for MiniMind.

Swap any brick globally via ``MINIMIND_KERNELS=auto|cudnn|torch|eager``, per operator via
``MINIMIND_{RMSNORM,QK_ROPE,MOE,CE,LINEAR,SDPA}_BACKEND`` (MoE & Linear also support
``cudnn_mxfp8`` and SDPA supports ``cudnn_fp8`` on SM100+), or scoped via ``use_kernels(...)``.
"""

from ._cudnn_loader import is_cudnn_cutedsl_available
from .chunked_ce import fused_linear_cross_entropy
from .config import KernelConfig, get_kernel_config, use_kernels
from .linear_mxfp8 import linear_op
from .moe_grouped import moe_dispatch_mlp
from .qk_norm_rope import qk_norm_rope, qkv_proj_qk_norm_rope
from .rmsnorm import rms_norm
from .sdpa_fp8 import build_doc_causal_mask, sdpa_op

__all__ = [
    "KernelConfig",
    "build_doc_causal_mask",
    "fused_linear_cross_entropy",
    "get_kernel_config",
    "is_cudnn_cutedsl_available",
    "linear_op",
    "moe_dispatch_mlp",
    "qk_norm_rope",
    "qkv_proj_qk_norm_rope",
    "rms_norm",
    "sdpa_op",
    "use_kernels",
]
