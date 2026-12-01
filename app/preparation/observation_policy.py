"""A house-selected policy for recorded frames, independent of the live command route."""

import hashlib
import json
import os
import shutil
from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any
from uuid import UUID

from pydantic import Field, conlist

from app.adapters.bundles import _load_alias_overrides
from app.adapters.runtime_factory import ArtifactRuntimeFactory
from app.adapters.site_delivery import sealed_path
from app.contracts.v1.common import Contract
from app.core.errors import InferenceError
from app.preparation.bundle import read_json
from app.preparation.models import Digest
from app.preparation.storage import PreparationError, canonical
from app.preparation.typed_replay import run_typed
from app.utils.manifest import Manifest


class SelectObservation(Contract):
    upload: UUID
    choice: Digest
    digest: Digest
    previous: Digest | None = Field(...)


class ObservationStep(Contract):
    choice: Digest
    frame: dict[str, Any]


class ObservationFrames(Contract):
    choice: Digest
    frames: conlist(dict[str, Any], min_items=1, max_items=128)


def selected(service):
    path = service.store.root / "selected-observation.json"
    return json.loads(path.read_bytes()) if path.is_file() else None


def write_summary(root, summary):
    pointer = root / "selected-observation.tmp"
    pointer.write_text(canonical(summary))
    os.replace(pointer, root / "selected-observation.json")


def run(service, directory, manifest, digest, frames, *, alias_path=None):
    if manifest.get("contract") in {"algorithms.typed_site.v1", "algorithms.entity_site.v1"}:
        with TemporaryDirectory(dir=service.store.root) as temp:
            return run_typed(
                directory,
                Path(temp),
                service.settings,
                manifest,
                digest,
                canonical(frames).encode(),
                len(frames),
            )
    engine = vector_engine(service, directory, manifest, alias_path)
    try:
        return {"commands": [engine.predict(frame) for frame in frames],
                "dispatched": False, "backend": engine.backend}
    finally:
        engine.close()


def vector_engine(service, directory, manifest, alias_path=None):
    parsed = Manifest.parse_obj(manifest)
    if parsed.agent.format not in ("onnx", "algorithms_bundle", "rule_based"):
        raise PreparationError(
            "policy_format", "Expected a projected site controller"
        )
    artifact = parsed.get_artifact(0)
    if artifact.format != parsed.agent.format or len(parsed.agent.artifacts) != 1:
        raise ValueError("Expected one site policy with a matching runtime")
    sidecar = artifact.config.get("config_path")
    if sidecar is not None:
        if sidecar not in parsed.metadata["delivery_files"]:
            raise ValueError("Policy configuration is outside the sealed inventory")
        sealed_path(directory, sidecar)
    alias_path = alias_path or parsed.metadata.get("alias_mapping_path")
    aliases = {}
    if alias_path is not None:
        if alias_path not in parsed.metadata["delivery_files"]:
            raise ValueError("Observation aliases must be in the sealed inventory")
        aliases = _load_alias_overrides(sealed_path(directory, alias_path), 0)
    engine = ArtifactRuntimeFactory(
        service.settings.onnx_execution_providers,
        getattr(service.settings, "tensorrt_enabled", False),
    ).build(parsed, directory, 0, aliases)
    try:
        return VectorPolicy(engine, parsed, service.settings.installation_site_id)
    except BaseException:
        close = getattr(getattr(engine, "runtime", engine), "close", None)
        if close:
            close()
        raise


class VectorPolicy:
    def __init__(self, engine, parsed, site):
        self.engine, self.site = engine, site
        self.actions = parsed.get_action_names(0)
        self.targets = parsed.metadata["equipment_by_action"]
        if set(self.actions) != set(self.targets) or len(set(self.targets.values())) != len(self.actions):
            raise ValueError("Each output must identify one installation device")
        self.backend = engine.providers[0]
        self.units = {k: v["target_unit"] for k, v in parsed.metadata.get("action_conversions", {}).items()}

    def predict(self, frame):
        if frame["site_id"] != self.site:
            raise ValueError("Frame belongs to a different house")
        features = frame["features"]
        if not isinstance(features, dict):
            raise ValueError("Vector features must be keyed by observation name")
        if "sequence" in frame and "episode_step" in features and features["episode_step"] != frame["sequence"]:
            raise ValueError("Feature episode_step differs from physical sequence")
        values = self.engine.propose(features)
        return [{"equipment_id": self.targets[name], "action": name, "value": values[name],
                 "unit": self.units.get(name, "model_unit")}
                for name in self.actions]

    def available(self):
        runtime = getattr(self.engine, "runtime", self.engine)
        return getattr(runtime, "available", lambda: True)()

    def close(self):
        close = getattr(getattr(self.engine, "runtime", self.engine), "close", None)
        if close:
            close()


def select_policy(service, request):
    with service.work():
        old = selected(service)
        if (old and old["choice"]) != request.previous:
            raise PreparationError(
                "selection_changed", "Refresh the observation policy", status=409
            )
        root = service.store.root
        stage = root / ("incoming-" + str(request.upload))
        if stage.is_symlink() or not stage.is_dir():
            raise ValueError("The staged delivery is missing")
        manifest_path = sealed_path(stage, "artifact_manifest.json")
        if manifest_path.stat().st_size > 4_000_000:
            raise ValueError("Manifest exceeds the delivery metadata limit")
        data = manifest_path.read_bytes()
        if hashlib.sha256(data).hexdigest() != request.digest:
            raise ValueError("Different manifest revision")
        manifest = read_json(data, "/manifest")
        meta = manifest["metadata"]
        if meta["site_id"] != service.settings.installation_site_id:
            raise ValueError("Bundle belongs to a different house")
        if (
            manifest.get("contract") in {"algorithms.typed_site.v1", "algorithms.entity_site.v1"}
            and meta.get("training_site_id") != meta["site_id"]
        ):
            raise ValueError("Typed actor was trained for a different house")
        total = len(data)
        for name, digest in meta["delivery_files"].items():
            file = sealed_path(stage, name)
            total += file.stat().st_size
            if total > service.settings.max_candidate_bytes:
                raise ValueError("Policy exceeds the candidate size limit")
            if hashlib.sha256(file.read_bytes()).hexdigest() != digest:
                raise ValueError("Changed file in site delivery")
        check = run(service, stage, manifest, request.digest, [])
        summary = dict(
            choice=request.choice,
            selection_id=str(request.upload),
            status="awaiting_telemetry",
            digest=request.digest,
            name=manifest["algorithm"]["name"],
            site_id=meta["site_id"],
            backend=check["backend"],
            mode="observation",
        )
        target = root / ("observation-" + request.digest)
        if not target.exists():
            stage.rename(target)
        write_summary(root, summary)
        if old and old["digest"] != request.digest:
            shutil.rmtree(root / ("observation-" + old["digest"]), ignore_errors=True)
        return summary


def evaluate(service, request):
    with service.work():
        state = selected(service)
        if not state or state["choice"] != request.choice:
            raise PreparationError(
                "selection_changed", "Refresh the observation policy", status=409
            )
        directory = service.store.root / ("observation-" + state["digest"])
        manifest = read_json(
            (directory / "artifact_manifest.json").read_bytes(), "/manifest"
        )
        if len(canonical(request.frames).encode()) > 8 * 1024 * 1024:
            raise PreparationError(
                "sequence_too_large", "Telemetry exceeds 8 MiB", status=413
            )
        receipt = run(service, directory, manifest, state["digest"], request.frames)
        write_summary(
            service.store.root,
            {
                **state,
                "last_evaluation": datetime.now(timezone.utc).isoformat(),
                "last_frames": len(request.frames),
                "last_source": "recorded",
                "status": "evaluated",
                "last_error": None,
            },
        )
        return receipt


def checked(action):
    try:
        return action()
    except (KeyError, ValueError, OSError, InferenceError) as exc:
        raise PreparationError("observation_policy_invalid", str(exc)[:300]) from exc
