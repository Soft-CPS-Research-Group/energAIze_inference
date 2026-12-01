"""Replay a site's labelled Percepta messages against a disposable local Inference API."""

import argparse
from contextlib import contextmanager, ExitStack
import gzip
import hashlib
import json
import math
import os
from pathlib import Path
import secrets
import shutil
import socket
import subprocess
import sys
import tempfile
import time
from urllib.error import HTTPError, URLError
from urllib.parse import quote
from urllib.request import build_opener, ProxyHandler, Request
from uuid import uuid4


@contextmanager
def local_api(environment):
    # Pass a bound loopback socket to uvicorn so a concurrent run cannot steal the port.
    with socket.socket() as sock, tempfile.TemporaryFile() as logs:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
        sock.listen()
        process = subprocess.Popen(
            [
                sys.executable,
                "-m",
                "uvicorn",
                "app.main:app",
                "--fd",
                str(sock.fileno()),
                "--no-access-log",
            ],
            env=environment,
            pass_fds=(sock.fileno(),),
            stdout=logs,
            stderr=logs,
        )
        opener = build_opener(ProxyHandler({}))

        def call(method, route, headers=None, body=None, *, timeout=300):
            data = None if body is None else json.dumps(body, allow_nan=False).encode()
            request = Request(
                f"http://127.0.0.1:{port}{route}",
                method=method,
                data=data,
                headers={"Content-Type": "application/json", **(headers or {})},
            )
            try:
                with opener.open(request, timeout=timeout) as response:
                    return json.load(response)
            except HTTPError as exc:
                raise RuntimeError(
                    f"{route} returned HTTP {exc.code}: {exc.read(800)!r}"
                ) from exc

        try:
            deadline = time.monotonic() + 30
            while process.poll() is None and time.monotonic() < deadline:
                try:
                    call("GET", "/health", timeout=0.5)
                    break
                except (URLError, TimeoutError):
                    time.sleep(0.05)
            else:
                raise RuntimeError(
                    "Inference did not start: "
                    + os.pread(logs.fileno(), 2048, 0).decode()
                )
            yield call
        finally:
            process.terminate()
            try:
                process.wait(timeout=15)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()


def verify(commands, reference):
    if len(commands) != len(reference):
        raise ValueError("Command count differs from the reference")
    for command, expected in zip(commands, reference):
        if (
            {**command, "value": expected["value"]} != expected
            or isinstance(command["value"], bool) != isinstance(expected["value"], bool)
            or not math.isclose(
                command["value"], expected["value"], abs_tol=1e-5, rel_tol=0
            )
        ):
            raise ValueError(f"Command differs for {expected.get('equipment_id')}")


def run(bundle, installation, samples, restart_after):
    site = installation["site_id"]
    choice = hashlib.sha256(
        (bundle / "artifact_manifest.json").read_bytes()
    ).hexdigest()
    admin, token = secrets.token_urlsafe(32), secrets.token_urlsafe(32)
    route = f"/inference/sites/{quote(site, safe='')}/models/mock/observe"
    authorization = {"Authorization": f"Bearer {admin}"}
    timings, commands, recovery = [], 0, None
    with tempfile.TemporaryDirectory() as tmp, ExitStack() as services:
        root = Path(tmp)
        store = root / "state"
        env = dict(
            os.environ,
            CONFIGURATION_STORE_DIR=str(store),
            ALLOWED_BUNDLE_ROOT=str(root),
            INSTALLATION_SITE_ID=site,
            DEPLOYMENT_MODEL_ID="mock",
            PERCEPTA_CYCLE_TOKEN=token,
            ADMIN_API_TOKEN=admin,
        )
        for setting in (
            "MODEL_MANIFEST_PATH",
            "MODEL_ARTIFACTS_DIR",
            "CONFIGURATION_FILE",
            "PREPARATION_REQUEST_FILE",
            "FEATURE_ALIAS_PATH",
            "LOG_FILE",
        ):
            env.pop(setting, None)
        call = services.enter_context(local_api(env))
        context = call(
            "PUT",
            "/admin/v1/installation",
            {**authorization, "Idempotency-Key": "mock"},
            {
                "schema_version": "installation-update.v1-draft",
                "expected_context_id": None,
                "expected_activation_id": None,
                "installation": installation,
            },
        )["context_id"]
        upload = str(uuid4())
        shutil.copytree(bundle, store / ("incoming-" + upload), symlinks=True)
        call(
            "PUT",
            "/admin/v1/observation-policy",
            authorization,
            {"upload": upload, "choice": choice, "digest": choice, "previous": None},
        )
        headers = {
            "Authorization": f"Bearer {token}",
            "X-Installation-Context": context,
        }
        receipt = previous = None
        for index, line in enumerate(samples):
            sample = json.loads(line)
            if index == restart_after:
                services.close()
                call = services.enter_context(local_api(env))
                if call("POST", route, headers, previous)["observation"] != receipt:
                    raise ValueError(
                        "Retry after restart did not reproduce the saved receipt"
                    )
            start = time.perf_counter()
            receipt = call("POST", route, headers, sample["message"])["observation"]
            elapsed = (time.perf_counter() - start) * 1000
            if (
                receipt["dispatched"] is not False
                or receipt["manifest_sha256"] != choice
                or receipt["context_id"] != context
                or receipt["choice"] != choice
            ):
                raise ValueError("Unexpected observation receipt")
            verify(receipt["commands"], sample["commands"])
            commands += len(receipt["commands"])
            if index == restart_after:
                recovery = {
                    "ms": round(elapsed, 2),
                    "replayed_steps": receipt["replayed_steps"],
                }
            else:
                timings.append(elapsed)
            previous = sample["message"]
        if not timings or (restart_after is not None and recovery is None):
            raise ValueError(
                "Replay needs input before and after the requested restart"
            )
        warm = sorted(timings[1:])
        return {
            "intervals": len(timings) + int(recovery is not None),
            "commands": commands,
            "backend": receipt["backend"],
            "first_ms": round(timings[0], 2),
            "warm_p95_ms": round(warm[math.ceil(0.95 * len(warm)) - 1], 2)
            if warm
            else None,
            "warm_max_ms": round(max(warm), 2) if warm else None,
            "recovery": recovery,
        }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundle", type=Path)
    parser.add_argument("installation", type=Path)
    parser.add_argument(
        "samples", type=Path, help="JSONL[.gz], one {message, commands} per interval"
    )
    parser.add_argument(
        "--restart-after", type=int, help="Restart before the next new interval"
    )
    args = parser.parse_args()
    if args.restart_after is not None and args.restart_after < 1:
        parser.error("--restart-after must be positive")
    reader = gzip.open if args.samples.suffix == ".gz" else open
    with reader(args.samples, "rt") as samples:
        print(
            json.dumps(
                run(
                    args.bundle,
                    json.loads(args.installation.read_text()),
                    samples,
                    args.restart_after,
                )
            )
        )
