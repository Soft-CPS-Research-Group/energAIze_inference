"""Validate a projected Algorithms delivery before constructing a site backend."""

import hashlib
import json
import math
from pathlib import Path

import numpy as np

from app.preparation.models import relative_path


def sealed_path(root, name):
    relative_path(name)
    path = Path(root)
    for part in Path(name).parts:
        path = path / part
        if path.is_symlink():
            raise ValueError("Delivery paths must refer to ordinary bundle files")
    if not path.is_file():
        raise ValueError(f"Missing delivery file: {name}")
    return path


def check_files(manifest, root, artifact):
    files = manifest.metadata.get("delivery_files")
    if not isinstance(files, dict) or artifact.path not in files:
        raise ValueError("Algorithms site delivery needs a sealed inventory")
    for name, expected in files.items():
        digest = hashlib.sha256()
        with sealed_path(root, name).open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(chunk)
        if digest.hexdigest() != expected:
            raise ValueError(f"Delivery digest mismatch: {name}")
    if artifact.format == "algorithms_bundle":
        if files[artifact.path] != manifest.metadata.get("source_manifest_sha256"):
            raise ValueError("Source bundle identity differs from the delivery")
    elif artifact.format != "rule_based" and artifact.config.get("parity_path") not in files:
        raise ValueError("Missing sealed reference actions")


def converted_action(value, spec):
    direction = "positive" if value >= 0 else "negative"
    scale = spec[direction + "_scale"]
    requested = value * scale
    minimum = spec.get(direction + "_minimum") or 0
    if minimum and abs(requested) + 2**-23 * scale < minimum:
        return 0.0
    return math.copysign(max(abs(requested), minimum), requested) if minimum and requested else requested


class SiteActionRuntime:
    """Map trained action units to the units declared for the installation."""

    def __init__(self, runtime, conversions):
        self.runtime = runtime
        self.conversions = conversions
        self.providers, self.index = runtime.providers, runtime.index

    @property
    def session(self):
        return self.runtime.session

    def propose(self, payload):
        return self._convert(self.runtime.propose(payload))

    def infer(self, payload):
        return self._convert(self.runtime.infer(payload))

    def _convert(self, actions):
        result = dict(actions)
        for name, conversion in self.conversions.items():
            value = result[name]
            result[name] = converted_action(value, conversion)
        return result


def validate_action_contract(manifest, index):
    specs = manifest.metadata.get("action_conversions", {})
    names = manifest.get_action_names(index)
    if not isinstance(specs, dict) or set(specs) - set(names):
        raise ValueError("Unknown action conversion")
    for item in specs.values():
        if (not isinstance(item, dict)
                or set(item) - {"positive_scale", "negative_scale", "source_unit", "target_unit", "positive_minimum", "negative_minimum"}
                or not {"positive_scale", "negative_scale", "source_unit", "target_unit"} <= set(item)
                or not all(type(item[k]) in (int, float) and math.isfinite(item[k]) and item[k] > 0
                           for k in ("positive_scale", "negative_scale"))
                or any(not (type(item[key]) in (int, float) and 0 <= item[key] <= item[direction + "_scale"])
                       for direction in ("positive", "negative") for key in [direction + "_minimum"] if key in item)
                or not all(isinstance(item[k], str) and item[k].strip() for k in ("source_unit", "target_unit"))):
            raise ValueError("Invalid signed action conversion")
    physical = manifest.get_action_bounds(index)
    bounds = manifest.metadata.get("model_action_bounds", physical)
    for side in ("low", "high"):
        converted = [converted_action(v, specs[n]) if n in specs else v
                     for n, v in zip(names, bounds[side], strict=True)]
        if converted != physical[side]:
            raise ValueError("Physical output bounds differ from the declared conversion")
    return specs, bounds


def verify_parity(runtime, root, path, names, actions):
    rows = json.loads(sealed_path(root, path).read_text())
    if not isinstance(rows, list) or not rows:
        raise ValueError("Site backend needs reference actions")
    for row in rows:
        payload = dict(zip(names, row["inputs"], strict=True))
        expected = row["actions"]
        if len(expected) != len(actions) or not all(math.isfinite(v) for v in expected):
            raise ValueError("Invalid reference action")
        actual = runtime.propose(payload)
        if not np.allclose([actual[k] for k in actions], expected, rtol=1e-4, atol=1e-5):
            raise ValueError("Installed backend differs from exported reference actions")
