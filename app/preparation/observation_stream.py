"""Incremental, observation-only decisions for a selected installation policy."""

import gzip
import hashlib
import json
import sqlite3
from datetime import datetime, timezone

from app.adapters.site_delivery import sealed_path
from app.preparation import observation_policy
from app.preparation.bundle import read_json
from app.preparation.storage import PreparationError, canonical
from app.services.runtimes.worker import Worker


class EntityEngine:
    def __init__(self, directory, manifest):
        contract = manifest["contract"]
        device = manifest["execution"]["device"]
        if device not in ("cpu", "gpu") or (
            contract == "algorithms.entity_site.v1" and device != "cpu"
        ):
            raise ValueError("Unsupported device for site policy")
        self.backend = (
            "algorithms_entity_cpu"
            if contract == "algorithms.entity_site.v1"
            else "torch_cuda"
            if device == "gpu"
            else "torch_cpu"
        )
        try:
            args = [directory]
            if contract == "algorithms.typed_site.v1":
                args.append("--resume-v1")
            self.worker = Worker("algorithms.export.entity_stream", args, cpu=device == "cpu")
            try:
                hello = self.worker.read()
                self.can_resume = hello == {"ready": True, "resume_version": 1}
                if not self.can_resume and hello != {"ready": True}:
                    raise ValueError("Site worker failed to initialize")
            except BaseException:
                self.close()
                raise
        except (OSError, ValueError) as exc:
            raise PreparationError(
                "worker_unavailable", "Selected policy worker could not start", status=503
            ) from exc

    def available(self):
        return self.worker.alive

    def close(self):
        self.worker.close()

    def checkpoint_before(self, sequence):
        result = self.worker.request({"checkpoint_before": sequence})
        if not isinstance(result.get("state"), dict):
            raise ValueError("Worker could not save the policy state")
        return result["state"]

    def restore_before(self, sequence, state):
        if self.worker.request({"restore_before": sequence, "state": state}) != {"restored": True}:
            raise ValueError("Worker could not restore the policy state")

    def predict(self, frame):
        try:
            result = self.worker.request({"predict": frame} if self.can_resume else frame)
        except (OSError, ValueError) as exc:
            raise PreparationError(
                "worker_unavailable", "Selected policy worker stopped", status=503
            ) from exc
        if "input_error" in result:
            raise PreparationError("invalid_frame", str(result["input_error"])[:500], "/frame")
        if not isinstance(result.get("commands"), list):
            raise ValueError("Invalid site worker response")
        return result["commands"]


def open_engine(service, digest):
    directory = service.store.root / ("observation-" + digest)
    return load_engine(service, directory, digest)


class RecordedStream:
    """Read the selected house's absolute source intervals in chronological order."""

    backend = "offline_recording"

    def __init__(self, directory, manifest):
        files = manifest["metadata"]["delivery_files"]
        if set(files) != {"site.jsonl.gz"} or manifest["execution"]["device"] != "cpu":
            raise ValueError("Invalid recorded site delivery")
        path = sealed_path(directory, "site.jsonl.gz")
        digest = hashlib.sha256()
        with path.open("rb") as source:
            for chunk in iter(lambda: source.read(1024 * 1024), b""):
                digest.update(chunk)
        if digest.hexdigest() != files["site.jsonl.gz"]:
            raise ValueError("Recorded source checksum changed")
        self.site = manifest["metadata"]["site_id"]
        self.rows = gzip.open(path, "rt", encoding="utf-8")

    def predict(self, frame):
        if set(frame) != {"site_id", "sequence"} or frame["site_id"] != self.site:
            raise PreparationError(
                "invalid_frame", "Submit a site and absolute source interval", "/frame"
            )
        sequence = frame["sequence"]
        for line in self.rows:
            step, actions = json.loads(line)
            if step == sequence:
                return actions
            if step > sequence:
                break
        raise PreparationError(
            "invalid_frame", "No recorded decision for this site and interval", "/frame/sequence"
        )

    def close(self):
        self.rows.close()


def load_engine(service, directory, digest, *, alias_path=None, allow_vectors=True):
    data = sealed_path(directory, "artifact_manifest.json").read_bytes()
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError("Policy manifest revision changed")
    manifest = read_json(data, "/manifest")
    if manifest["metadata"]["site_id"] != service.settings.installation_site_id:
        raise PreparationError("installation_mismatch", "Policy belongs to another installation")
    contract = manifest.get("contract")
    if contract == "algorithms.recorded_decisions.v1":
        return RecordedStream(directory, manifest)
    if contract in {"algorithms.entity_site.v1", "algorithms.typed_site.v1"}:
        return EntityEngine(directory, manifest)
    if contract is not None or not allow_vectors:
        raise PreparationError(
            "incompatible_typed_site", "Expected an entity, typed or recorded policy"
        )
    return observation_policy.vector_engine(service, directory, manifest, alias_path)


def discard(service, session):
    item = service.observation_engines.pop(session, None)
    if item is not None:
        item[1].close()


def verify_history(engine, db, table, session, first):
    from app.preparation.typed_replay import _matches_recorded

    count = 0
    for row in db.execute(
        f"SELECT frame,receipt FROM {table} WHERE session=? AND sequence>=? ORDER BY sequence",
        (session, first),
    ):
        commands = engine.predict(json.loads(row["frame"]))
        if not _matches_recorded(commands, json.loads(row["receipt"])["commands"]):
            raise PreparationError(
                "replay_diverged", "Recovered commands differ from the committed decisions", status=409
            )
        count += 1
    return count


def get_engine(service, key, revision, db, build):
    # The service-wide work gate serializes commits, eviction and selection changes.
    table, session = key
    cache = service.observation_engines
    item = cache.pop(key, None)
    if item is not None:
        if item[0] == revision and getattr(item[1], "available", lambda: True)():
            cache[key] = item
            return item[1], 0
        item[1].close()
    if len(cache) >= service.settings.max_concurrent_inferences:
        discard(service, next(iter(cache)))
    engine = build()
    try:
        checkpoint = None
        if getattr(engine, "can_resume", False):
            checkpoint = db.execute(
                "SELECT c.sequence,c.state,c.checksum FROM policy_checkpoints c "
                f"JOIN {table} s ON s.session=c.session AND s.sequence=c.sequence AND s.revision=c.revision "
                "WHERE c.journal=? AND c.session=? AND c.revision=?", (table, session, revision),
            ).fetchone()
        replayed = None
        if checkpoint:
            try:
                if hashlib.sha256(checkpoint["state"].encode()).hexdigest() != checkpoint["checksum"]:
                    raise ValueError("Invalid checkpoint checksum")
                first = checkpoint["sequence"]
                engine.restore_before(first, json.loads(checkpoint["state"]))
                replayed = verify_history(engine, db, table, session, first)
            except (PreparationError, KeyError, TypeError, ValueError, OSError):
                # The journal is authoritative. Never continue from a partly restored worker.
                engine.close()
                engine = build()
                db.execute(
                    "DELETE FROM policy_checkpoints WHERE journal=? AND session=?", (table, session)
                )
        if replayed is None:
            replayed = verify_history(engine, db, table, session, 0)
        cache[key] = revision, engine
        return engine, replayed
    except BaseException:
        engine.close()
        raise


def step(service, session, choice, frame, *, expected_selection=None, percepta_context=None):
    session = str(session)
    with service.work(reserve_snapshot=False):
        selected = observation_policy.selected(service)
        if (
            not selected
            or selected["choice"] != choice
            or (
                expected_selection is not None
                and selected.get("selection_id", selected["digest"]) != expected_selection
            )
        ):
            raise PreparationError(
                "selection_changed", "Refresh the observation policy", status=409
            )
        digest = selected["digest"]
        revision = canonical([choice, digest, selected.get("selection_id", digest)])
        receipt = advance(
            service,
            session,
            frame,
            digest,
            revision,
            table="observation_steps",
            selection=selected,
            percepta_context=percepta_context,
            build=lambda: open_engine(service, digest),
        )
        # A retry returns the original decision and cannot refresh its age or clear a later error.
        evaluated = receipt.get("evaluated_at")
        if evaluated is None or evaluated <= (selected.get("last_evaluation") or ""):
            return receipt
        observation_policy.write_summary(
            service.store.root,
            {
                **selected,
                "status": "evaluated",
                "last_error": None,
                "last_evaluation": evaluated,
                "last_frames": 1,
                "last_source": "percepta" if percepta_context else "recorded",
                **(
                    {"percepta_context_id": percepta_context, "percepta_status": "evaluated"}
                    if percepta_context
                    else {}
                ),
            },
        )
        return receipt


def check_backend(backend, typed_only):
    if typed_only and backend not in {
        "offline_recording",
        "algorithms_entity_cpu",
        "torch_cpu",
        "torch_cuda",
    }:
        raise PreparationError(
            "incompatible_typed_site", "Expected an entity, typed or recorded policy"
        )


def check_native_verification(service, db, context):
    if context is not None and service.lifecycle.store.installation_state_in(db) not in (None, "verified"):
        raise PreparationError("installation_unverified", "Runtime verification is no longer current", status=503)


def advance(service, session, frame, digest, revision, *, table, build, typed_only=False, selection=None, percepta_context=None):
    """Advance the journal under service.work(); keep the two public session namespaces distinct."""
    if table not in ("observation_steps", "typed_replay_steps"):
        raise ValueError("Unknown observation journal")
    if frame.get("site_id") != service.settings.installation_site_id:
        raise PreparationError(
            "installation_mismatch", "Frame belongs to another installation", "/frame/site_id"
        )
    sequence = frame.get("sequence")
    if type(sequence) is not int or not 0 <= sequence < 2**63 - 1:
        raise PreparationError("invalid_sequence", "Expected a nonnegative integer interval")
    try:
        body = canonical(frame)
    except (ValueError, TypeError) as exc:
        raise PreparationError("invalid_telemetry", "Telemetry must contain finite values") from exc
    if len(body.encode()) > 8 * 1024 * 1024:
        raise PreparationError("frame_too_large", "Telemetry exceeds 8 MiB", status=413)
    mutated = False
    try:
        with service.store.connection() as db:
            if selection is not None:
                db.execute("BEGIN IMMEDIATE")
            head = db.execute(
                f"SELECT sequence,revision FROM {table} WHERE session=? ORDER BY sequence DESC LIMIT 1",
                (session,),
            ).fetchone()
            if head and head["revision"] != revision:
                raise PreparationError(
                    "revision_conflict", "Session belongs to another selection", status=409
                )
            if selection is not None:
                from app.preparation.session_retention import check_origin

                check_origin(db, session, selection, percepta_context, exists=bool(head))
                check_native_verification(service, db, percepta_context)
            if head and sequence <= head["sequence"]:
                prior = db.execute(
                    f"SELECT frame,receipt FROM {table} WHERE session=? AND sequence=?",
                    (session, sequence),
                ).fetchone()
                if not prior or prior["frame"] != body:
                    raise PreparationError(
                        "sequence_conflict",
                        "Interval absent or recorded with another frame",
                        status=409,
                    )
                receipt = json.loads(prior["receipt"])
                check_backend(receipt.get("backend"), typed_only)
                return receipt
            if head and sequence != head["sequence"] + 1:
                raise PreparationError("sequence_gap", "Expected the next interval", status=409)
            while (
                not head
                and db.execute(f"SELECT COUNT(DISTINCT session) FROM {table}").fetchone()[0]
                >= service.settings.max_stored_candidates
            ):
                from app.preparation.session_retention import reclaim

                if selection is None or not reclaim(service, db, selection, revision):
                    raise PreparationError(
                        "session_limit", "Observation session retention limit reached", status=507
                    )
            engine, replayed = get_engine(service, (table, session), revision, db, build)
            check_backend(engine.backend, typed_only)
            mutated = True
            # Save the state *before* an anchored decision so recovery also verifies its commands.
            if head and getattr(engine, "can_resume", False) and sequence % 8 == 0:
                state = canonical(engine.checkpoint_before(sequence))
                db.execute(
                    "INSERT OR REPLACE INTO policy_checkpoints VALUES (?,?,?,?,?,?)",
                    (table, session, revision, sequence, state, hashlib.sha256(state.encode()).hexdigest()),
                )
            # Loading, replay or checkpointing can outlast the installation verification.
            check_native_verification(service, db, percepta_context)
            commands = engine.predict(frame)
            receipt = dict(
                site_id=service.settings.installation_site_id,
                manifest_sha256=digest,
                backend=engine.backend,
                session=session,
                sequence=sequence,
                commands=commands,
                dispatched=False,
                replayed_steps=replayed,
                evaluated_at=datetime.now(timezone.utc).isoformat(),
            )
            db.execute(
                f"INSERT INTO {table} VALUES (?,?,?,?,?)",
                (session, sequence, revision, body, canonical(receipt)),
            )
            check_native_verification(service, db, percepta_context)
    except BaseException as exc:
        # Prediction may have advanced the controller before validation or disk commit failed.
        if mutated:
            discard(service, (table, session))
        if isinstance(exc, sqlite3.Error):
            raise PreparationError(
                "session_storage_unavailable",
                "Could not commit or read the observation journal",
                status=503,
            ) from exc
        raise
    return receipt
