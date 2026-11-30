"""Serve a verified composition in an operator-installed, isolated Algorithms environment."""

import hashlib
import json
import math
import os
import socket
import subprocess
import threading
import weakref
from pathlib import Path

from app.core.errors import ExecutionError, InputError
from app.services.runtimes.common import _apply_aliases


def _stop(process, stream, connection):
    connection.close()
    stream.close()
    if process.poll() is None:
        process.kill()
    process.wait()


class AlgorithmsBundleRuntime:
    def __init__(self, index, root, building, names, actions, aliases):
        interpreter = os.getenv("ALGORITHMS_RUNTIME_PYTHON")
        if not interpreter or not Path(interpreter).is_absolute():
            raise ValueError("Set ALGORITHMS_RUNTIME_PYTHON to the pinned Algorithms interpreter")
        self.index, self.names, self.actions, self.aliases = index, names, actions, aliases
        self.providers = ["AlgorithmsCPU"]
        self.lock = threading.Lock()
        timeout = float(os.getenv("ALGORITHMS_RUNTIME_TIMEOUT_SECONDS", "60"))
        if not math.isfinite(timeout) or timeout <= 0:
            raise ValueError("Algorithms runtime timeout must be positive and finite")
        env = {k: os.environ[k] for k in ("PATH", "LD_LIBRARY_PATH", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "TZ", "LANG") if k in os.environ}
        parent, child = socket.socketpair()
        try:
            process = subprocess.Popen(
                [interpreter, "-I", "-m", "algorithms.export.serving_worker", str(root), building],
                stdin=child, stdout=child, stderr=subprocess.DEVNULL,
                cwd="/", env={**env, "CUDA_VISIBLE_DEVICES": "", "PYTHONUNBUFFERED": "1"},
            )
        except BaseException:
            parent.close()
            raise
        finally:
            child.close()
        parent.settimeout(timeout)
        self.stream = parent.makefile("rwb", buffering=0)
        self.connection = parent
        self.close = weakref.finalize(self, _stop, process, self.stream, parent)
        try:
            boundary = json.dumps([names, actions], separators=(",", ":")).encode()
            if self._read() != {"ready": True, "interface_sha256": hashlib.sha256(boundary).hexdigest()}:
                raise ValueError("Exported runtime and installation binding disagree")
        except BaseException:
            self.close()
            raise

    def _read(self):
        line = self.stream.readline(1024 * 1024)
        if not line.endswith(b"\n"):
            raise ValueError("Invalid response from Algorithms runtime")
        result = json.loads(line)
        if "error" in result:
            raise ValueError(result["error"])
        return result

    def propose(self, payload):
        payload = _apply_aliases(payload, self.aliases)
        try:
            values = [payload[n] for n in self.names]
            if not all(type(v) in (int, float) and math.isfinite(v) for v in values):
                raise ValueError("Expected finite numeric inputs")
        except (KeyError, ValueError, OverflowError) as exc:
            raise InputError("invalid_model_inputs", "Missing or invalid Algorithms inputs", "/features") from exc
        with self.lock:
            try:
                self.connection.sendall(json.dumps(values, allow_nan=False).encode() + b"\n")
                message = self._read()
                if "input_error" in message:
                    raise InputError("invalid_interval", message["input_error"], "/features/episode_step")
                row = message["values"]
                if not isinstance(row, list) or len(row) != len(self.actions) or not all(
                    type(v) in (int, float) and math.isfinite(v) for v in row
                ):
                    raise ValueError("Invalid action values")
                return dict(zip(self.actions, row))
            except (ValueError, KeyError, TypeError, OSError) as exc:
                self.close()
                raise ExecutionError("algorithms_runtime_failed", "Policy execution failed", "/runtime") from exc

    infer = propose
