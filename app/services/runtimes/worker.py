"""A bounded JSON-lines connection to an installed Algorithms policy worker."""

import json
import math
import os
from pathlib import Path
import socket
import subprocess
import weakref


def _stop(process, stream, connection):
    connection.close()
    stream.close()
    if process.poll() is None:
        process.kill()
    process.wait()


class Worker:
    def __init__(self, module, args, *, cpu=True):
        interpreter = os.getenv("ALGORITHMS_RUNTIME_PYTHON")
        if not interpreter or not Path(interpreter).is_absolute():
            raise ValueError("Set ALGORITHMS_RUNTIME_PYTHON to the pinned Algorithms interpreter")
        timeout = float(os.getenv("ALGORITHMS_RUNTIME_TIMEOUT_SECONDS", "60"))
        if not math.isfinite(timeout) or timeout <= 0:
            raise ValueError("Algorithms runtime timeout must be positive and finite")
        env = {
            k: os.environ[k]
            for k in ("PATH", "LD_LIBRARY_PATH", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "TZ", "LANG")
            if k in os.environ
        }
        if cpu:
            env["CUDA_VISIBLE_DEVICES"] = ""
        elif "CUDA_VISIBLE_DEVICES" in os.environ:
            env["CUDA_VISIBLE_DEVICES"] = os.environ["CUDA_VISIBLE_DEVICES"]
        parent, child = socket.socketpair()
        try:
            self.process = subprocess.Popen(
                [interpreter, "-I", "-m", module, *map(str, args)],
                stdin=child,
                stdout=child,
                stderr=subprocess.DEVNULL,
                cwd="/",
                env={**env, "PYTHONUNBUFFERED": "1"},
            )
        except BaseException:
            parent.close()
            raise
        finally:
            child.close()
        parent.settimeout(timeout)
        self.stream = parent.makefile("rb")
        self.connection = parent
        self.close = weakref.finalize(self, _stop, self.process, self.stream, parent)

    @property
    def alive(self):
        return self.close.alive and self.process.poll() is None

    def read(self):
        line = self.stream.readline(16 * 1024 * 1024 + 1)
        if not line.endswith(b"\n") or len(line) > 16 * 1024 * 1024:
            raise ValueError("Incomplete or oversized response from Algorithms runtime")
        result = json.loads(line)
        if not isinstance(result, dict) or "error" in result:
            raise ValueError(
                result.get("error", "Invalid Algorithms response")
                if isinstance(result, dict)
                else "Invalid Algorithms response"
            )
        return result

    def request(self, value):
        self.connection.sendall(
            json.dumps(value, allow_nan=False, separators=(",", ":")).encode() + b"\n"
        )
        return self.read()
