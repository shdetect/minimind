"""Lazy loader for pure-Python CuTeDSL kernels in ``cudnn_frontend``."""

from __future__ import annotations

import os
import sys
import threading
import types

_LOCK = threading.Lock()
_BOOTSTRAPPED = False
_AVAILABLE: bool | None = None


def _install_data_type_shim(fe_python_dir: str) -> None:
    """Expose pure-Python CuTeDSL subtrees when the C++ ``_compiled_module`` is absent."""
    if fe_python_dir not in sys.path:
        sys.path.insert(0, fe_python_dir)

    if "cudnn" in sys.modules:
        return

    try:
        import cudnn  # noqa: F401
        return
    except Exception:
        sys.modules.pop("cudnn", None)

    data_types = types.SimpleNamespace(
        FLOAT="float",
        HALF="half",
        BFLOAT16="bfloat16",
        DOUBLE="double",
        INT8="int8",
        UINT8="uint8",
        INT32="int32",
        INT64="int64",
        BOOLEAN="boolean",
        FP8_E4M3="fp8_e4m3",
        FP8_E5M2="fp8_e5m2",
        FP8_E8M0="fp8_e8m0",
        FP4_E2M1="fp4_e2m1",
        FP4_E2M1_X2="fp4_e2m1_x2",
        NOT_SET="not_set",
    )
    compiled_stub = types.ModuleType("cudnn._compiled_module")
    compiled_stub.data_type = data_types

    class _NoNativeBinder:
        supports_bi_om_locks = True
        supports_claim_counter = True
        supports_fp8_s_scales = True

        def __new__(cls, _spec):
            return None

    compiled_stub._SdpaDenseBinder = _NoNativeBinder

    pkg = types.ModuleType("cudnn")
    pkg.__path__ = [os.path.join(fe_python_dir, "cudnn")]
    pkg.__file__ = os.path.join(fe_python_dir, "cudnn", "__init__.py")
    pkg.__package__ = "cudnn"
    pkg.data_type = data_types
    pkg.NodeType = types.SimpleNamespace(
        SDPA="SDPA",
        SDPA_BWD="SDPA_BWD",
        SDPA_FP8="SDPA_FP8",
        SDPA_FP8_BWD="SDPA_FP8_BWD",
        SDPA_MXFP8="SDPA_MXFP8",
        SDPA_MXFP8_BWD="SDPA_MXFP8_BWD",
    )
    pkg.diagonal_alignment = types.SimpleNamespace(TOP_LEFT="TOP_LEFT", BOTTOM_RIGHT="BOTTOM_RIGHT")
    pkg._pybind_module = compiled_stub

    sys.modules["cudnn._compiled_module"] = compiled_stub
    sys.modules["cudnn"] = pkg


def ensure_cudnn_loaded() -> bool:
    """Ensure the ``cudnn`` CuTeDSL package tree is importable; return True on success."""
    global _BOOTSTRAPPED
    if _BOOTSTRAPPED:
        return True
    with _LOCK:
        if _BOOTSTRAPPED:
            return True
        fe_dir = os.environ.get("CUDNN_FRONTEND_PATH", "").strip()
        if fe_dir and os.path.isdir(os.path.join(fe_dir, "cudnn")):
            _install_data_type_shim(fe_dir)
        else:
            try:
                import cudnn  # noqa: F401
            except Exception:
                return False
        _BOOTSTRAPPED = "cudnn" in sys.modules
        return _BOOTSTRAPPED


def is_cudnn_cutedsl_available() -> bool:
    """True when SM100+ CUDA, CUTLASS CuTeDSL, and ``cudnn_frontend`` pure-Python kernels are usable."""
    global _AVAILABLE
    if _AVAILABLE is not None:
        return _AVAILABLE
    try:
        import torch
        if not torch.cuda.is_available():
            _AVAILABLE = False
            return False
        major, _ = torch.cuda.get_device_capability()
        if major != 10:
            _AVAILABLE = False
            return False
        import cutlass  # noqa: F401
        import cuda.bindings.driver  # noqa: F401
    except Exception:
        _AVAILABLE = False
        return False
    _AVAILABLE = ensure_cudnn_loaded()
    return _AVAILABLE
