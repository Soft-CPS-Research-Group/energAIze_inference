"""Authenticated, proposal-only replay of a sealed single-site TI-MARL delivery."""

import json
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from typing import Any

from pydantic import Field, conlist

from app.contracts.v1.common import Contract
from app.preparation.bundle import BundleSnapshot, read_json
from app.preparation.models import Digest, LocalBundle
from app.preparation.storage import PreparationError


class TypedReplay(Contract):
    bundle: LocalBundle
    manifest_sha256: Digest
    frames: conlist(dict[str, Any], min_items=1, max_items=128) = Field(...)


def evaluate(service, request):
    settings = service.settings
    interpreter = os.getenv("ALGORITHMS_RUNTIME_PYTHON", "")
    if not Path(interpreter).is_absolute() or not Path(interpreter).is_file():
        raise PreparationError(
            "typed_runtime_unavailable",
            "Configure the Algorithms interpreter",
            status=503,
        )
    try:
        data = json.dumps(request.frames, allow_nan=False).encode()
    except ValueError as exc:
        raise PreparationError(
            "invalid_telemetry", "Telemetry must contain finite numbers"
        ) from exc
    if len(data) > 8 * 1024 * 1024:
        raise PreparationError(
            "sequence_too_large", "Telemetry sequence exceeds 8 MiB", status=413
        )
    with (
        service.work(),
        TemporaryDirectory(dir=settings.configuration_store_dir) as temp,
    ):
        directory = Path(temp)
        root = directory / "bundle"
        snap = BundleSnapshot(
            settings.allowed_bundle_root,
            request.bundle,
            root,
            settings.max_candidate_bytes,
        )
        name = request.bundle.manifest_file
        manifest = read_json(snap.copy(name), "/bundle/manifest")
        if snap.hashes[name] != request.manifest_sha256:
            raise PreparationError(
                "manifest_hash_mismatch",
                "Typed manifest differs from selected revision",
            )
        metadata = manifest.get("metadata") or {}
        if (
            manifest.get("contract") != "algorithms.typed_site.v1"
            or metadata.get("site_id") != settings.installation_site_id
            or name != "artifact_manifest.json"
        ):
            raise PreparationError(
                "incompatible_typed_site",
                "Expected a typed delivery for this installation",
            )
        files = metadata.get("delivery_files")
        if not isinstance(files, dict) or set(files) != {
            "actor.pth",
            f"interfaces/{metadata.get('training_building')}.yaml",
        }:
            raise PreparationError(
                "inventory_invalid", "Invalid typed policy inventory"
            )
        for path, expected in files.items():
            snap.copy(path)
            if snap.hashes[path] != expected:
                raise PreparationError(
                    "hash_mismatch", f"Typed policy file changed: {path}"
                )
        device = (manifest.get("execution") or {}).get("device")
        if device not in ("cpu", "gpu"):
            raise PreparationError("device_invalid", "Unknown typed actor device")
        env = {
            k: os.environ[k]
            for k in (
                "PATH",
                "LD_LIBRARY_PATH",
                "OMP_NUM_THREADS",
                "MKL_NUM_THREADS",
                "TZ",
                "LANG",
                "CUDA_VISIBLE_DEVICES",
            )
            if k in os.environ
        }
        if device == "cpu":
            env["CUDA_VISIBLE_DEVICES"] = ""
        output = directory / "actions.json"
        try:
            process = subprocess.run(
                [
                    interpreter,
                    "-I",
                    "-m",
                    "algorithms.ti_marl.runtime.site_delivery",
                    str(root),
                    str(output),
                ],
                input=data,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                cwd=temp,
                env=env,
                timeout=120,
            )
        except subprocess.TimeoutExpired as exc:
            raise PreparationError(
                "typed_replay_timeout", "Replay exceeded the time budget", status=503
            ) from exc
        except OSError as exc:
            raise PreparationError(
                "typed_runtime_unavailable",
                "Could not start the configured interpreter",
                status=503,
            ) from exc
        if process.returncode:
            raise PreparationError(
                "typed_replay_failed",
                "Typed policy rejected the sequence or the requested backend was unavailable",
            )
        commands = json.loads(output.read_bytes())
        if isinstance(commands, dict) and "input_error" in commands:
            raise PreparationError(
                "invalid_typed_frame",
                commands["input_error"],
                f"/frames/{commands['frame']}",
            )
        if not isinstance(commands, list) or len(commands) != len(request.frames):
            raise PreparationError(
                "invalid_typed_result",
                "Runtime returned an incomplete sequence",
                status=503,
            )
        return {
            "site_id": settings.installation_site_id,
            "manifest_sha256": request.manifest_sha256,
            "backend": "torch_cuda" if device == "gpu" else "torch_cpu",
            "commands": commands,
            "dispatched": False,
        }
