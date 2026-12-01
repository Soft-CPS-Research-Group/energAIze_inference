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
        return SimpleNamespace(store=LocalStore(tmp_path), work=lambda **_: nullcontext(), observation_engines={},
                               settings=SimpleNamespace(max_stored_candidates=2, max_concurrent_inferences=2, installation_site_id="house"))

    class Engine:
        backend = "torch_cpu"

        def __init__(self):
            self.total = 0

        def predict(self, frame):
            self.total += frame["energy"]
            return self.total

        def close(self):
            pass

    monkeypatch.setattr(replay, "bundle_engine", lambda *args: Engine())
    def submit(seq, energy, revision="c"):
        return replay.step(service(), "session", replay.TypedStep(
            bundle={"directory": "test"}, manifest_sha256=revision*64,
            frame={"sequence": seq, "energy": energy, "site_id": "house"}))

    first = submit(0, 2)
    assert submit(0, 2) == first
    for args, code in [((2, 5), "sequence_gap"), ((0, 3), "sequence_conflict"),
                       ((1, 3, "a"), "revision_conflict")]:
        with pytest.raises(PreparationError) as caught:
            submit(*args)
        assert caught.value.code == code
    assert submit(1, 3)["commands"] == 5


def test_signed_charger_command_obeys_softcps_minimum_power():
    from app.adapters.site_delivery import converted_action
    spec = dict(positive_scale=7, negative_scale=3, positive_minimum=1.4, negative_minimum=0.6)
    assert [converted_action(v, spec) for v in (0, 0.1, -0.1, 0.5, -0.5)] == [0, 0, 0, 3.5, -1.5]
    assert converted_action(0.19999999, spec) == 1.4
