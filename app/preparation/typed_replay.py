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
            from app.preparation.observation_policy import run

            snap.collect(request.manifest_sha256)
            if set(snap.hashes) != {name, *files}:
                raise PreparationError("inventory_invalid", "Policy references a file outside its sealed inventory")
            receipt = run(
                service, root, manifest, request.manifest_sha256, request.frames, alias_path=snap.alias
            )
            return {"site_id": metadata["site_id"], "manifest_sha256": request.manifest_sha256, **receipt}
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
        return run_typed(root, directory, settings, manifest, request.manifest_sha256, data, len(request.frames))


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


def step(service, session, request, *, allow_vectors=False):
    """Replay a durable prefix; commit only a fully checked new decision."""
    seq = request.frame.get("sequence")
    if type(seq) is not int or not 0 <= seq < 2**63 - 1:
        raise PreparationError(
            "invalid_sequence", "Expected a nonnegative integer sequence"
        )
    try:
        frame = canonical(request.frame)
    except ValueError as exc:
        raise PreparationError(
            "invalid_telemetry", "Telemetry must contain finite numbers"
        ) from exc
    revision = canonical([request.manifest_sha256, request.bundle.dict()])
    with service.work(), service.store.connection() as db:
        rows = db.execute(
            "SELECT * FROM typed_replay_steps WHERE session=? ORDER BY sequence",
            (session,),
        ).fetchall()
        if rows and rows[0]["revision"] != revision:
            raise PreparationError(
                "revision_conflict", "Session belongs to another bundle", status=409
            )
        for row in rows:
            if row["sequence"] == seq:
                if row["frame"] != frame:
                    raise PreparationError(
                        "sequence_conflict",
                        "Interval already has another frame",
                        status=409,
                    )
                return json.loads(row["receipt"])
        if rows and seq != rows[-1]["sequence"] + 1:
            raise PreparationError(
                "sequence_gap", "Expected the next interval", status=409
            )
        if len(rows) >= 128:
            raise PreparationError(
                "sequence_too_large", "Replay session reached 128 steps", status=413
            )
        if (
            not rows
            and db.execute(
                "SELECT count(DISTINCT session) FROM typed_replay_steps"
            ).fetchone()[0]
            >= service.settings.max_stored_candidates
        ):
            raise PreparationError(
                "session_limit", "Replay session retention limit reached", status=507
            )
        frames = [json.loads(row["frame"]) for row in rows] + [request.frame]
        result = _evaluate(
            service,
            TypedReplay(
                bundle=request.bundle,
                manifest_sha256=request.manifest_sha256,
                frames=frames,
            ),
            allow_vectors=allow_vectors,
        )
        commands = result.pop("commands")
        if any(
            commands[i] != json.loads(row["receipt"])["commands"]
            for i, row in enumerate(rows)
        ):
            raise PreparationError(
                "replay_diverged",
                "Committed commands changed during recovery",
                status=409,
            )
        receipt = {
            **result,
            "session": session,
            "sequence": seq,
            "replayed_steps": len(rows),
            "commands": commands[-1],
        }
        db.execute(
            "INSERT INTO typed_replay_steps VALUES (?,?,?,?,?)",
            (session, seq, revision, frame, canonical(receipt)),
        )
        return receipt
