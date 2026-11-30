import hashlib
from pathlib import Path
from types import SimpleNamespace

import pytest

from app.adapters.site_delivery import SiteActionRuntime, check_files, validate_action_contract


def test_directional_conversion_and_bounds():
    model = SimpleNamespace(index=0, providers=["cpu"], propose=lambda row: row)
    conversion = {"battery": dict(source_unit="fraction", target_unit="kW", positive_scale=3, negative_scale=2)}
    manifest = SimpleNamespace(metadata={"action_conversions": conversion,
                               "model_action_bounds": {"low": [-1], "high": [1]}},
                               get_action_names=lambda i: ["battery"],
                               get_action_bounds=lambda i: {"low": [-2], "high": [3]})
    specs, bounds = validate_action_contract(manifest, 0)
    runtime = SiteActionRuntime(model, specs)
    assert runtime.propose({"battery": -.25}) == {"battery": -.5}
    assert runtime.propose({"battery": .25}) == {"battery": .75}
    assert bounds["low"] == [-1]
    manifest.get_action_bounds = lambda i: {"low": [-1], "high": [1]}
    with pytest.raises(ValueError, match="Physical output bounds"):
        validate_action_contract(manifest, 0)


def test_tampered_parity_is_rejected(tmp_path: Path):
    p = tmp_path / "parity.json"
    p.write_text("[]")
    metadata = {"delivery_files": {"parity.json": hashlib.sha256(p.read_bytes()).hexdigest()}}
    p.write_text("[{}]")
    with pytest.raises(ValueError, match="digest mismatch"):
        check_files(SimpleNamespace(metadata=metadata), tmp_path,
                    SimpleNamespace(path="parity.json", format="onnx", config={}))


def test_session_recovers_committed_prefix_after_restart(tmp_path, monkeypatch):
    from contextlib import nullcontext
    from app.preparation import typed_replay as replay
    from app.preparation.storage import LocalStore, PreparationError

    def service():
        return SimpleNamespace(store=LocalStore(tmp_path), work=nullcontext,
                               settings=SimpleNamespace(max_stored_candidates=2))

    def evaluate(_, request, *, allow_vectors=False):
        return {"commands": [sum(f["energy"] for f in request.frames[:i+1])
                             for i in range(len(request.frames))], "dispatched": False}

    monkeypatch.setattr(replay, "_evaluate", evaluate)
    def submit(seq, energy, revision="c"):
        return replay.step(service(), "session", replay.TypedStep(
            bundle={"directory": "test"}, manifest_sha256=revision*64,
            frame={"sequence": seq, "energy": energy}))

    first = submit(0, 2)
    assert submit(0, 2) == first
    for args, code in [((2, 5), "sequence_gap"), ((0, 3), "sequence_conflict"),
                       ((1, 3, "a"), "revision_conflict")]:
        with pytest.raises(PreparationError) as caught:
            submit(*args)
        assert caught.value.code == code
    assert submit(1, 3)["commands"] == 5
