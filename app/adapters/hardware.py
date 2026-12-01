"""Optional runtime hardware diagnostics, separate from inference execution."""

import os
import subprocess
from functools import lru_cache
from pathlib import Path

from app.logging import get_logger


@lru_cache(maxsize=1)
def _tensorrt_available() -> bool:
    try:
        from app.adapters.tensorrt_session import TensorRTSession
        TensorRTSession.probe()
        return True
    except Exception:
        return False


@lru_cache(maxsize=1)
def _cuda_available() -> bool:
    import onnxruntime as ort

    if "CUDAExecutionProvider" not in ort.get_available_providers():
        return False
    try:
        import onnx
        from onnx import TensorProto, helper
    except Exception:
        get_logger().warning("onnx.unavailable_for_gpu_check")
        return False

    node = helper.make_node("Identity", ["x"], ["y"])
    graph = helper.make_graph(
        [node],
        "gpu_check",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1])],
    )
    model = helper.make_model(graph, producer_name="gpu_check")
    try:
        session = ort.InferenceSession(
            model.SerializeToString(),
            providers=["CUDAExecutionProvider"],
        )
        return "CUDAExecutionProvider" in session.get_providers()
    except Exception:
        return False


def policy_accelerators(settings):
    """Report the backends a projected policy can actually request on this host."""
    worker = os.environ.get("ALGORITHMS_RUNTIME_PYTHON", "")
    torch_cuda = False
    if Path(worker).is_absolute() and os.getenv("ALGORITHMS_TORCH_BACKEND") != "cpu":
        try:
            probe = subprocess.run(
                [worker, "-I", "-c", "import sys, torch; sys.exit(0 if torch.cuda.is_available() else 1)"],
                stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                timeout=10, check=False,
            )
            torch_cuda = probe.returncode == 0
        except (OSError, subprocess.TimeoutExpired):
            pass
    return {"torch_cuda": torch_cuda, "onnx_gpu": settings.tensorrt_enabled and _tensorrt_available()}
