from contextlib import nullcontext
from types import SimpleNamespace
from uuid import uuid4

import pytest

from app.lifecycle.storage import LifecycleStore
from app.preparation import observation_policy, observation_stream
from app.preparation.session_retention import native_session, retire
from app.preparation.storage import LocalStore, PreparationError, canonical
from app.preparation.typed_replay import bundle_directory


class Engine:
    backend = "test"

    def __init__(self):
        self.closed = False

    def close(self):
        self.closed = True

    def predict(self, frame):
        return [{"value": frame["sequence"]}]


@pytest.fixture
def service(tmp_path, monkeypatch):
    store = LocalStore(tmp_path)
    lifecycle = LifecycleStore(store)
    mock = SimpleNamespace(
        store=store,
        lifecycle=SimpleNamespace(store=lifecycle),
        settings=SimpleNamespace(
            installation_site_id="house",
            max_stored_candidates=2,
            max_concurrent_inferences=4,
        ),
        observation_engines={},
        work=lambda **_: nullcontext(),
    )
    monkeypatch.setattr(
        observation_stream, "open_engine", lambda service, digest: Engine()
    )
    return mock


def select(service):
    selection = {
        "site_id": "house",
        "choice": "c" * 64,
        "digest": "a" * 64,
        "selection_id": str(uuid4()),
    }
    observation_policy.write_summary(service.store.root, selection)
    return selection


def context(service, value):
    with service.store.connection() as db:
        db.execute("INSERT INTO installation_contexts VALUES (?,?)", (value, "{}"))
        db.execute("UPDATE lifecycle_heads SET context_id=?", (value,))


def submit(service, selection, session, seq=0, ctx=None):
    frame = {"site_id": "house", "sequence": seq}
    if ctx:
        frame["_percepta_period"] = [seq * 900000000, 900000000]
    return observation_stream.step(
        service, session, selection["choice"], frame, percepta_context=ctx
    )


def test_quota_two_preserves_admin_and_recovers_obsolete_contexts_and_selections(
    service,
):
    selected = select(service)
    context(service, "first")
    admin = str(uuid4())
    submit(service, selected, admin)
    for index in range(5):
        ctx = "first" if index == 0 else str(index)
        if index:
            context(service, ctx)
        session = native_session(selected, ctx)
        submit(service, selected, session, ctx=ctx)
        with pytest.raises(PreparationError, match="active Percepta"):
            retire(service, session, selected=True)
        with pytest.raises(PreparationError, match="active Percepta"):
            submit(service, selected, session, seq=1)
        assert submit(service, selected, admin, seq=index + 1)["sequence"] == index + 1
        if index == 0:
            with service.store.connection() as db:
                # The installation used the pre-migration journal for these two sessions.
                db.execute("DELETE FROM observation_session_origins")
    with pytest.raises(PreparationError, match="retention limit"):
        submit(service, selected, str(uuid4()))
    for _ in range(4):
        selected = select(service)
        session = native_session(selected, ctx)
        submit(service, selected, session, ctx=ctx)
    with service.store.connection() as db:
        assert (
            db.execute(
                "SELECT COUNT(DISTINCT session) FROM observation_steps"
            ).fetchone()[0]
            == 2
        )


def test_retirement_releases_only_this_worker_and_the_last_generic_snapshot(service):
    selected = select(service)
    context(service, "first")
    native = native_session(selected, "first")
    submit(service, selected, native, ctx="first")
    admin = str(uuid4())
    submit(service, selected, admin)
    worker = service.observation_engines[("observation_steps", admin)][1]
    result = retire(service, admin, selected=True)
    assert result["retired"] and worker.closed
    assert not retire(service, admin, selected=True)["retired"]
    assert submit(service, selected, native, seq=1, ctx="first")["sequence"] == 1
    revision = canonical(["b" * 64, {"directory": "fixture"}])
    snapshot = bundle_directory(service, revision)
    snapshot.mkdir(parents=True)
    for session in (admin, native):
        observation_stream.advance(
            service,
            session,
            {"site_id": "house", "sequence": 0},
            "b" * 64,
            revision,
            table="typed_replay_steps",
            build=Engine,
        )
    worker = service.observation_engines[("typed_replay_steps", native)][1]
    assert retire(service, native, selected=False)["retired"] and worker.closed
    assert snapshot.is_dir()
    assert retire(service, admin, selected=False)["retired"] and not snapshot.exists()
    assert submit(service, selected, native, seq=2, ctx="first")["sequence"] == 2


def test_failed_new_context_rolls_back_reclamation_and_ownership(service, monkeypatch):
    selected = select(service)
    context(service, "first")
    old_native = native_session(selected, "first")
    admin = str(uuid4())
    submit(service, selected, old_native, ctx="first")
    submit(service, selected, admin)
    context(service, "second")
    new_native = native_session(selected, "second")

    def fail(_service, _digest):
        raise ValueError("unavailable worker")

    monkeypatch.setattr(observation_stream, "open_engine", fail)
    with pytest.raises(ValueError, match="unavailable worker"):
        submit(service, selected, new_native, ctx="second")
    with service.store.connection() as db:
        assert {r[0] for r in db.execute("SELECT session FROM observation_steps")} == {
            admin,
            old_native,
        }
        assert {
            r[0] for r in db.execute("SELECT session FROM observation_session_origins")
        } == {admin, old_native}
    assert retire(service, old_native, selected=True)["retired"]
    assert submit(service, selected, admin, seq=1)["sequence"] == 1
