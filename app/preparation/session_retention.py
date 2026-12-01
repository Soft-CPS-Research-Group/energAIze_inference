"""Ownership and retirement of the selected-policy and explicit replay journals."""

import json
import shutil
from uuid import NAMESPACE_URL, uuid5

from app.preparation import observation_policy
from app.preparation.storage import PreparationError


def native_session(selection, context):
    selection_id = selection.get("selection_id", selection["digest"])
    return str(
        uuid5(NAMESPACE_URL, json.dumps([selection["site_id"], context, selection_id]))
    )


def active_context(db):
    # A store can hold administrative sessions before any installation is declared.
    if not db.execute(
        "SELECT 1 FROM sqlite_master WHERE name='lifecycle_heads'"
    ).fetchone():
        return None
    row = db.execute(
        "SELECT context_id FROM lifecycle_heads WHERE singleton=1"
    ).fetchone()
    return row[0] if row else None


def origin(db, session, selection):
    row = db.execute(
        "SELECT origin,context_id FROM observation_session_origins WHERE session=?",
        (session,),
    ).fetchone()
    if row:
        return row[0], row[1]
    # Pre-migration receipts had neither an origin nor a context column. Only
    # native frames have both the recorded period and the UUID of that context.
    first = db.execute(
        "SELECT frame FROM observation_steps WHERE session=? ORDER BY sequence LIMIT 1",
        (session,),
    ).fetchone()
    if (
        first
        and "_percepta_period" in json.loads(first[0])
        and db.execute(
            "SELECT 1 FROM sqlite_master WHERE name='installation_contexts'"
        ).fetchone()
    ):
        for (context,) in db.execute("SELECT id FROM installation_contexts"):
            if native_session(selection, context) == session:
                return "percepta", context
    return "administrative", None


def check_origin(db, session, selection, context, *, exists):
    current = active_context(db)
    if context is not None:
        if current != context or native_session(selection, context) != session:
            raise PreparationError(
                "context_changed", "Percepta installation context changed", status=409
            )
    elif current and native_session(selection, current) == session:
        raise PreparationError(
            "native_session", "Session belongs to the active Percepta route", status=409
        )
    expected = (
        ("percepta", context) if context is not None else ("administrative", None)
    )
    if exists and origin(db, session, selection) != expected:
        raise PreparationError(
            "session_origin_conflict",
            "Session belongs to another input route",
            status=409,
        )
    db.execute(
        "INSERT OR IGNORE INTO observation_session_origins VALUES (?,?,?)",
        (session, *expected),
    )


def reclaim(service, db, selection, revision):
    from app.preparation.observation_stream import discard

    current = active_context(db)
    for row in db.execute(
        "SELECT session,revision FROM observation_steps GROUP BY session"
    ):
        session = row["session"]
        obsolete = row["revision"] != revision
        if not obsolete:
            kind, context = origin(db, session, selection)
            obsolete = kind == "percepta" and context != current and current is not None
        if obsolete:
            db.execute("DELETE FROM observation_steps WHERE session=?", (session,))
            db.execute(
                "DELETE FROM observation_session_origins WHERE session=?", (session,)
            )
            discard(service, ("observation_steps", session))
            return True
    return False


def retire(service, session, *, selected):
    from app.preparation.observation_stream import discard
    from app.preparation.typed_replay import bundle_directory

    table = "observation_steps" if selected else "typed_replay_steps"
    session = str(session)
    with service.work(reserve_snapshot=False):
        snapshot = None
        with service.store.connection() as db:
            db.execute("BEGIN IMMEDIATE")
            selection = observation_policy.selected(service) if selected else None
            context = active_context(db) if selection else None
            if context and native_session(selection, context) == session:
                raise PreparationError(
                    "native_session",
                    "Cannot retire the active Percepta session",
                    status=409,
                )
            row = db.execute(
                f"SELECT revision FROM {table} WHERE session=? LIMIT 1", (session,)
            ).fetchone()
            if row:
                db.execute(f"DELETE FROM {table} WHERE session=?", (session,))
                if selected:
                    db.execute(
                        "DELETE FROM observation_session_origins WHERE session=?",
                        (session,),
                    )
                elif not db.execute(
                    "SELECT 1 FROM typed_replay_steps WHERE revision=? LIMIT 1",
                    (row[0],),
                ).fetchone():
                    snapshot = bundle_directory(service, row[0])
        discard(service, (table, session))
        if snapshot and snapshot.is_dir():
            shutil.rmtree(snapshot)
    return {"session": session, "retired": bool(row)}
