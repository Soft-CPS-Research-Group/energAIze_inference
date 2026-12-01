"""Export the producer's valid_policy fixture and evaluate it through the image's CPU worker."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import secrets
import subprocess
import tempfile

from smoke_selected_observation import local_api, verify


def run(fixture):
    worker = Path(os.environ["ALGORITHMS_RUNTIME_PYTHON"])
    if not worker.is_absolute():
        raise ValueError("ALGORITHMS_RUNTIME_PYTHON must be an absolute path")
    # Read identity from the imported package in the installed worker environment.
    identity_probe = """
import algorithms
import json
from pathlib import Path
import sys

package = Path(algorithms.__file__).resolve()
package.relative_to(Path(sys.prefix).resolve())
print(json.loads(package.with_name('_build_info.json').read_text())['commit'])
"""
    commit = subprocess.check_output([str(worker), "-I", "-c", identity_probe], text=True).strip()
    expected_commit = os.environ.get("EXPECTED_ALGORITHMS_COMMIT")
    if expected_commit and commit != expected_commit:
        raise ValueError(f"Installed Algorithms revision {commit} differs from {expected_commit}")

    site, asset = "worker-smoke-house", "worker-smoke-battery"
    samples = json.loads((fixture / "references.json").read_text())["samples"]
    if len(samples) != 3:
        raise ValueError("Expected the three references from the official valid_policy fixture")

    with tempfile.TemporaryDirectory(prefix="inference-worker-") as tmp:
        root = Path(tmp)
        bindings, units = root / "equipment.json", root / "units.json"
        bindings.write_text(json.dumps({"action": asset}))
        units.write_text(json.dumps({"action": {
            "source_unit": "fraction", "target_unit": "kW", "positive_scale": 3, "negative_scale": 2,
        }}))
        delivery = root / "bundles" / "delivery"
        env = {k: os.environ[k] for k in ("PATH", "LD_LIBRARY_PATH", "LANG") if k in os.environ}
        env.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", PYTHONNOUSERSITE="1")
        subprocess.run([
            str(worker.with_name("algorithms-inference")), str(fixture), str(delivery),
            "--building", "SyntheticBuilding", "--site-id", site, "--device", "cpu",
            "--equipment-by-action", str(bindings), "--action-conversions", str(units),
        ], check=True, cwd=root, env=env, stdout=subprocess.DEVNULL)
        manifest = (delivery / "artifact_manifest.json").read_bytes()
        digest = hashlib.sha256(manifest).hexdigest()
        inputs = json.loads(manifest)["environment"]["observation_names"][0]

        token = secrets.token_urlsafe(32)
        env.update(ALGORITHMS_RUNTIME_PYTHON=str(worker), INSTALLATION_SITE_ID=site,
                   ADMIN_API_TOKEN=token, ALLOWED_BUNDLE_ROOT=str(delivery.parent),
                   CONFIGURATION_STORE_DIR=str(root / "state"))
        frames, expected = [], []
        for step, sample in enumerate(samples):
            values = [step, *sample["observations"][0]["$array"]]
            frames.append({"site_id": site, "sequence": step,
                           "features": dict(zip(inputs, values, strict=True))})
            action = sample["output"][0][0]
            expected.append([{"equipment_id": asset, "action": "action", "unit": "kW",
                              "value": action * (3 if action >= 0 else 2)}])
        with local_api(env) as call:
            receipt = call("POST", "/admin/v1/policy/evaluations", {"Authorization": f"Bearer {token}"},
                           {"bundle": {"directory": delivery.name}, "manifest_sha256": digest, "frames": frames})
        if (receipt["backend"] != "AlgorithmsCPU" or receipt["dispatched"] is not False
                or receipt["site_id"] != site or receipt["manifest_sha256"] != digest):
            raise ValueError("Evaluation returned unexpected backend, dispatch, site or bundle identity")
        for commands, reference in zip(receipt["commands"], expected, strict=True):
            verify(commands, reference)
        return {"algorithms_commit": commit, "backend": receipt["backend"], "site_id": site,
                "equipment_id": asset, "unit": "kW", "dispatched": False, "reference_matches": len(expected)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fixture", type=Path, help="Producer contracts/bundle/v2/fixtures/valid_policy directory")
    print(json.dumps(run(parser.parse_args().fixture.resolve())))
