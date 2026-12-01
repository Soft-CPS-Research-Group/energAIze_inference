"""Serve a verified composition with optional durable recovery for active generations."""

import hashlib
import json
import math
import sqlite3
import threading
import time
from contextlib import closing

from app.core.errors import ExecutionError, InputError
from app.services.runtimes.common import _apply_aliases
from app.services.runtimes.worker import Worker


class AlgorithmsBundleRuntime:
    def __init__(self, index, root, building, names, actions, aliases):
        self.index, self.names, self.actions, self.aliases = index, names, actions, aliases
        self.root, self.building = root, building
        self.providers = ["AlgorithmsCPU"]
        self.lock = threading.Lock()
        self.closed = False
        self.journal = None
        self.next_repair = 0
        self.worker = self._start()

    def _start(self):
        worker = Worker("algorithms.export.serving_worker", [self.root, self.building])
        try:
            boundary = json.dumps([self.names, self.actions], separators=(",", ":")).encode()
            if worker.read() != {
                "ready": True,
                "interface_sha256": hashlib.sha256(boundary).hexdigest(),
            }:
                raise ValueError("Exported runtime and installation binding disagree")
            return worker
        except BaseException:
            worker.close()
            raise

    def close(self):
        self.closed = True
        self.worker.close()

    def _call(self, worker, values):
        message = worker.request(values)
        if "input_error" in message:
            raise InputError("invalid_interval", message["input_error"], "/features/episode_step")
        row = message["values"]
        if (
            not isinstance(row, list)
            or len(row) != len(self.actions)
            or not all(type(v) in (int, float) and math.isfinite(v) for v in row)
        ):
            raise ValueError("Invalid action values")
        return row

    def enable_journal(self, path):
        # The activation owns this SQLite file alongside its immutable artifact snapshot.
        self.journal = path
        with closing(sqlite3.connect(path)) as db, db:
            db.execute(
                "CREATE TABLE IF NOT EXISTS cycles(step INTEGER PRIMARY KEY, inputs TEXT NOT NULL, actions TEXT NOT NULL)"
            )
            self._replay(self.worker, db)

    def _replay(self, worker, db):
        for inputs, actions in db.execute("SELECT inputs,actions FROM cycles ORDER BY step"):
            if self._call(worker, json.loads(inputs)) != json.loads(actions):
                raise ValueError("Recovered policy diverged from committed decisions")

    def _restore(self):
        worker = self._start()
        try:
            with closing(sqlite3.connect(self.journal)) as db:
                self._replay(worker, db)
        except BaseException:
            worker.close()
            raise
        self.worker = worker
        if self.closed:
            worker.close()

    def available(self):
        if self.closed:
            return False
        if self.worker.alive:
            return True
        if (
            self.journal
            and time.monotonic() >= self.next_repair
            and self.lock.acquire(blocking=False)
        ):
            # Probes stay responsive while the worker verifies its bundle and restores history.
            self.next_repair = time.monotonic() + 5
            threading.Thread(target=self._repair, daemon=True).start()
        return False

    def _repair(self):
        try:
            if not self.worker.alive:
                self.worker.close()
                self._restore()
        except (RuntimeError, ValueError, KeyError, TypeError, OSError, sqlite3.Error):
            pass  # The readiness probe stays false and will retry.
        finally:
            self.lock.release()

    def propose(self, payload):
        payload = _apply_aliases(payload, self.aliases)
        try:
            values = [payload[n] for n in self.names]
            if not all(type(v) in (int, float) and math.isfinite(v) for v in values):
                raise ValueError("Expected finite numeric inputs")
        except (KeyError, ValueError, OverflowError) as exc:
            raise InputError(
                "invalid_model_inputs", "Missing or invalid Algorithms inputs", "/features"
            ) from exc
        with self.lock:
            if self.closed:
                raise ExecutionError(
                    "algorithms_runtime_closed", "Policy worker closed", "/runtime"
                )
            try:
                if self.journal is None:
                    row = self._call(self.worker, values)
                else:
                    if not self.worker.alive:
                        self.worker.close()
                        self._restore()
                    row = self._durable_call(values)
                return dict(zip(self.actions, row))
            except InputError:
                raise
            except (ValueError, KeyError, TypeError, OSError, sqlite3.Error) as exc:
                self.worker.close()
                raise ExecutionError(
                    "algorithms_runtime_failed", "Policy execution failed", "/runtime"
                ) from exc

    def _durable_call(self, values):
        step = values[0]
        if step != int(step) or not 0 <= step < 2**63:
            raise InputError(
                "invalid_interval",
                "Expected a nonnegative integer interval",
                "/features/episode_step",
            )
        with closing(sqlite3.connect(self.journal)) as db, db:
            prior = db.execute(
                "SELECT inputs,actions FROM cycles WHERE step=?", (int(step),)
            ).fetchone()
            if prior:
                if json.loads(prior[0]) != values:
                    raise InputError(
                        "interval_conflict",
                        "This interval already has different inputs",
                        "/features/episode_step",
                    )
                return json.loads(prior[1])
            row = self._call(self.worker, values)
            db.execute(
                "INSERT INTO cycles VALUES (?,?,?)",
                (int(step), json.dumps(values), json.dumps(row)),
            )
            return row

    infer = propose
