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


@pytest.mark.parametrize("damage", ["checksum", "state"])
def test_checkpoint_anchors_rollback_corruption_and_retirement(tmp_path, monkeypatch, damage):
    import hashlib
    from app.preparation.session_retention import retire

    class Engine:
        backend = "torch_cpu"
        can_resume = True

        def __init__(self):
            self.total = 0

        def close(self):
            pass

        def predict(self, frame):
            self.total += frame["reading"]
            if frame.get("invalid"):
                raise ValueError("invalid input")
            return [{"value": self.total}]

        def checkpoint_before(self, sequence):
            return {"total": self.total}

        def restore_before(self, sequence, state):
            self.total = state["total"]

    service = SimpleNamespace(
        store=LocalStore(tmp_path), work=lambda **_: nullcontext(), observation_engines={},
        settings=SimpleNamespace(installation_site_id="house", max_concurrent_inferences=2, max_stored_candidates=4),
    )
    choice = "a" * 64
    observation_policy.write_summary(tmp_path, {"site_id": "house", "digest": "b" * 64, "choice": choice})
    monkeypatch.setattr(observation_stream, "open_engine", lambda service, digest: Engine())
    session = str(uuid4())

    def submit(seq, **extra):
        return observation_stream.step(service, session, choice, {"site_id": "house", "sequence": seq, "reading": 2, **extra})

    for i in range(16):
        submit(i)
    with pytest.raises(ValueError, match="invalid input"):
        submit(16, invalid=True)
    with service.store.connection() as db:
        assert db.execute("SELECT sequence FROM policy_checkpoints").fetchone()[0] == 8
    receipt = submit(16)
    assert receipt["replayed_steps"] == 8 and receipt["commands"] == [{"value": 34}]
    service.observation_engines.clear()
    assert submit(16) == receipt
    resumed = submit(17)
    assert resumed["replayed_steps"] == 1 and resumed["commands"] == [{"value": 36}]
    with service.store.connection() as db:
        if damage == "checksum":
            db.execute("UPDATE policy_checkpoints SET checksum='damaged'")
        else:
            state = '{"total":-1}'
            db.execute("UPDATE policy_checkpoints SET state=?,checksum=?",
                       (state, hashlib.sha256(state.encode()).hexdigest()))
    service.observation_engines.clear()
    rebuilt = submit(18)
    assert rebuilt["replayed_steps"] == 18 and rebuilt["commands"] == [{"value": 38}]
    for i in range(19, 25):
        submit(i)
    with service.store.connection() as db:
        assert db.execute("SELECT COUNT(*) FROM policy_checkpoints").fetchone()[0] == 1
    retire(service, session, selected=True)
    with service.store.connection() as db:
        assert db.execute("SELECT COUNT(*) FROM policy_checkpoints").fetchone()[0] == 0
