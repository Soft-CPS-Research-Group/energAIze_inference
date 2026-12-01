"""Authenticated replay of sealed site policies and dated reference decisions."""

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
from app.preparation.storage import PreparationError, canonical


WORKERS = {
    "algorithms.typed_site.v1": "algorithms.ti_marl.runtime.site_delivery",
    "algorithms.recorded_decisions.v1": "algorithms.export.recorded",
    "algorithms.entity_site.v1": "algorithms.export.entity_delivery",
}


class TypedReplay(Contract):
    bundle: LocalBundle
    manifest_sha256: Digest
    frames: conlist(dict[str, Any], min_items=1, max_items=128) = Field(...)


def evaluate(service, request, *, allow_vectors=False):
    with service.work():
        return _evaluate(service, request, allow_vectors=allow_vectors)


def _evaluate(service, request, *, allow_vectors=False):
    settings = service.settings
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
    with TemporaryDirectory(prefix="evaluation-typed-", dir=settings.configuration_store_dir) as temp:
        directory = Path(temp)
        root = directory / "bundle"
        manifest, alias = collect_bundle(settings, request, root, allow_vectors)
        if manifest.get("contract") is None:
            from app.preparation.observation_policy import run

            receipt = run(service, root, manifest, request.manifest_sha256, request.frames, alias_path=alias)
            return {"site_id": settings.installation_site_id, "manifest_sha256": request.manifest_sha256, **receipt}
        return run_typed(root, directory, settings, manifest, request.manifest_sha256, data, len(request.frames))


def collect_bundle(settings, request, root, allow_vectors):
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
    contract = manifest.get("contract")
    vector = allow_vectors and contract is None and manifest.get("agent", {}).get("format") in {
        "onnx", "rule_based", "algorithms_bundle"
    }
    if (
        (contract not in WORKERS and not vector)
        or metadata.get("site_id") != settings.installation_site_id
        or name != "artifact_manifest.json"
        or manifest.get("manifest_version") != 1
    ):
        raise PreparationError("incompatible_typed_site", "Expected a site delivery for this installation")
    files = metadata.get("delivery_files")
    if not isinstance(files, dict) or not files:
        raise PreparationError("inventory_invalid", "Missing site delivery inventory")
    if vector:
        snap.collect(request.manifest_sha256)
        if set(snap.hashes) != {name, *files}:
            raise PreparationError("inventory_invalid", "Policy references a file outside its sealed inventory")
        return manifest, snap.alias
    if contract == "algorithms.typed_site.v1" and set(files) != {
        "actor.pth", f"interfaces/{metadata.get('training_building')}.yaml",
    }:
        raise PreparationError("inventory_invalid", "Invalid typed policy inventory")
    if contract == "algorithms.recorded_decisions.v1" and set(files) != {"site.jsonl.gz"}:
        raise PreparationError("inventory_invalid", "Invalid offline reference inventory")
    for path, expected in files.items():
        snap.copy(path)
        if snap.hashes[path] != expected:
            raise PreparationError("hash_mismatch", f"Policy file changed: {path}")
    return manifest, None


def run_typed(root, directory, settings, manifest, manifest_sha256, data, frame_count):
    interpreter = os.getenv("ALGORITHMS_RUNTIME_PYTHON", "")
    if not Path(interpreter).is_absolute() or not Path(interpreter).is_file():
        raise PreparationError("typed_runtime_unavailable", "Configure the Algorithms interpreter", status=503)
    device = (manifest.get("execution") or {}).get("device")
    if device not in ("cpu", "gpu"):
        raise PreparationError("device_invalid", "Unknown typed actor device")
    entity = manifest["contract"] == "algorithms.entity_site.v1"
    recorded = manifest["contract"] == "algorithms.recorded_decisions.v1"
    if (entity or recorded) and device != "cpu":
        raise PreparationError("device_invalid", "The entity runtime requires CPU")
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
                WORKERS[manifest["contract"]],
                str(root),
                str(output),
            ],
            input=data,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            cwd=directory,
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
    if not isinstance(commands, list) or len(commands) != frame_count:
        raise PreparationError(
            "invalid_typed_result",
            "Runtime returned an incomplete sequence",
            status=503,
        )
    return {
        "site_id": settings.installation_site_id,
        "manifest_sha256": manifest_sha256,
        "backend": "offline_recording" if recorded else "algorithms_entity_cpu" if entity else ("torch_cuda" if device == "gpu" else "torch_cpu"),
        "commands": commands,
        "dispatched": False,
    }


class TypedStep(Contract):
    bundle: LocalBundle
    manifest_sha256: Digest
    frame: dict[str, Any]


def _matches_recorded(commands, prior):
    if commands == prior:
        return True
    # Receipts written before unit labels existed still describe the same values.
    if not isinstance(prior, list) or not isinstance(commands, list) or len(prior) != len(commands):
        return False
    return all(isinstance(old, dict) and isinstance(new, dict)
               and (old == new or ("unit" not in old and old == {k: v for k, v in new.items() if k != "unit"}))
               for new, old in zip(commands, prior))


def bundle_directory(service, revision):
    import hashlib

    return service.store.root / "session-bundles" / hashlib.sha256(revision.encode()).hexdigest()


def bundle_engine(service, request, allow_vectors):
    """Keep immutable source bytes for recovery after the approved input directory changes."""
    from app.lifecycle.service import sync_tree
    from app.preparation.observation_stream import load_engine

    revision = canonical([request.manifest_sha256, request.bundle.dict()])
    directory = bundle_directory(service, revision)
    directory.parent.mkdir(exist_ok=True, mode=0o700)
    if not directory.exists():
        service.reserve_snapshot()
        with TemporaryDirectory(prefix="evaluation-session-", dir=service.store.root) as temp:
            stage = Path(temp) / "bundle"
            collect_bundle(service.settings, request, stage, allow_vectors)
            stage.rename(directory)
            sync_tree(directory, service.store.root)
    return load_engine(service, directory, request.manifest_sha256,
                       alias_path=request.bundle.alias_file, allow_vectors=allow_vectors)


def step(service, session, request, *, allow_vectors=False):
    from app.preparation.observation_stream import advance

    revision = canonical([request.manifest_sha256, request.bundle.dict()])
    with service.work(reserve_snapshot=False):
        try:
            return advance(
                service, str(session), request.frame, request.manifest_sha256, revision,
                table="typed_replay_steps", build=lambda: bundle_engine(service, request, allow_vectors),
                typed_only=not allow_vectors,
            )
        except Exception:
            # Release a copied revision if its first decision never committed.
            directory = bundle_directory(service, revision)
            if directory.is_dir():
                with service.store.connection() as db:
                    committed = db.execute(
                        "SELECT 1 FROM typed_replay_steps WHERE revision=? LIMIT 1", (revision,)
                    ).fetchone()
                if not committed:
                    import shutil
                    shutil.rmtree(directory)
            raise
