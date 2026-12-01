from contextlib import nullcontext
from types import SimpleNamespace
from uuid import uuid4

import pytest

from app.preparation import observation_policy, observation_stream
from app.preparation.storage import LocalStore, PreparationError


def test_continuous_observation_recovers_and_deduplicates_one_week(tmp_path, monkeypatch):
    engines = []

    class Engine:
        backend = "test"

        def __init__(self):
            self.calls = 0
            self.total = 0
            self.closed = False
            engines.append(self)

        def predict(self, frame):
            self.calls += 1
            self.total += frame["reading"]
            if frame.get("invalid"):
                raise ValueError("input rejected after updating internal state")
            return [{"value": self.total}]

        def available(self):
            return not self.closed

        def close(self):
            self.closed = True

    monkeypatch.setattr(observation_stream, "open_engine", lambda service, digest: Engine())

    def start():
        return SimpleNamespace(
            store=LocalStore(tmp_path),
            work=lambda **_: nullcontext(),
            observation_engines={},
            settings=SimpleNamespace(
                installation_site_id="house", max_concurrent_inferences=2, max_stored_candidates=4
            ),
        )

    service = start()
    choice = "c" * 64
    selection = {
        "site_id": "house",
        "digest": "a" * 64,
        "choice": choice,
        "installation_revision": 5,
    }
    observation_policy.write_summary(tmp_path, selection)
    session = str(uuid4())

    def submit(seq, reading=1, **extra):
        return observation_stream.step(
            service,
            session,
            choice,
            {
                "site_id": "house",
                "sequence": seq,
                "reading": reading,
                **extra,
            },
        )

    for index in range(672):
        receipt = submit(index)
        assert receipt["replayed_steps"] == 0
        assert receipt["commands"] == [{"value": index + 1}]
        assert receipt["dispatched"] is False
    assert len(engines) == 1 and engines[0].calls == 672
    engines[0].close()
    service = start()
    assert submit(671) == receipt
    assert len(engines) == 1
    assert submit(672)["replayed_steps"] == 672
    assert submit(673)["commands"] == [{"value": 674}]
    assert engines[-1].calls == 674
    with pytest.raises(PreparationError, match="another frame"):
        submit(673, 2)
    assert not engines[-1].closed
    with pytest.raises(PreparationError, match="next interval"):
        submit(675)
    with pytest.raises(ValueError, match="input rejected"):
        submit(674, invalid=True)
    assert engines[-1].closed
    assert submit(674)["commands"] == [{"value": 675}]
    assert observation_policy.selected(service)["installation_revision"] == 5
    assert observation_policy.selected(service)["status"] == "evaluated"
    engines[-1].close()
    recovered = submit(675)
    assert recovered["commands"] == [{"value": 676}] and recovered["replayed_steps"] == 675


def test_vector_worker_recovers_committed_actions_and_reports_failure(tmp_path, monkeypatch):
    from app.services.runtimes.algorithms_bundle import AlgorithmsBundleRuntime

    class Worker:
        def __init__(self):
            self.frames = []
            self.alive = True

        def request(self, values):
            assert values[0] == len(self.frames)
            self.frames.append(values)
            return {"values": [sum(row[1] for row in self.frames)]}

        def close(self):
            self.alive = False

    monkeypatch.setattr(AlgorithmsBundleRuntime, "_start", lambda self: Worker())

    def start():
        engine = AlgorithmsBundleRuntime(0, ".", "house", ["episode_step", "load"], ["power"], {})
        engine.enable_journal(tmp_path / "state.sqlite3")
        return engine

    engine = start()
    frame = {"episode_step": 0, "load": 1.5}
    assert engine.propose(frame) == {"power": 1.5}
    engine.close()
    engine = start()
    assert engine.worker.frames == [[0, 1.5]]
    assert engine.propose(frame) == {"power": 1.5}
    assert engine.worker.frames == [[0, 1.5]]
    engine.worker.close()
    assert not engine.available()
    with engine.lock:
        assert engine.worker.alive
        assert engine.worker.frames == [[0, 1.5]]
    assert engine.propose({"episode_step": 1, "load": 2}) == {"power": 3.5}
