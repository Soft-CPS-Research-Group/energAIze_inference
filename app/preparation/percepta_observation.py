"""Evaluate the selected house controller on the observation-only Percepta route."""

import json
from dataclasses import replace
from pathlib import PurePosixPath
from uuid import NAMESPACE_URL, uuid5

from app.adapters.channel_message import ChannelMessageAdapter
from app.adapters.site_delivery import sealed_path
from app.core.execution import InputBinding
from app.core.errors import InferenceError
from app.preparation import observation_policy
from app.preparation.observation_stream import step
from app.preparation.storage import PreparationError


def vector_inputs(service, context_id, names, body, building=None):
    """Reuse the installation's verified signal bindings without running its live controller."""
    installation = service.lifecycle.store.context(context_id)
    channels = {
        c["channel_id"]: c
        for c in installation["channels"]
        if c["enabled"]
        and c["access"] in ("read", "read_write")
        and c["role"] in ("observation", "forecast")
        and c.get("message_path")
    }
    # Reuse a signal alias only while its verified channel still belongs to this context.
    with service.lifecycle.lock:
        generation = service.lifecycle.active
        bindings = {}
        if generation and generation.document["context_id"] == context_id:
            bindings = {
                binding.signal_name: binding
                for binding in generation.execution.context.inputs
                if binding.channel_id in channels
            }
    inputs = []
    for name in names:
        if name == "episode_step":
            continue
        local_name = name.removeprefix(f"raw/{building}/") if building else name
        binding = bindings.get(name) or bindings.get(local_name)
        if binding:
            inputs.append(replace(binding, signal_name=name))
            continue
        channel = channels.get(name) or channels.get(local_name)
        if channel is None:
            raise ValueError(f"Missing installation channel binding for {name}")
        meaning = channel["meaning"]
        inputs.append(
            InputBinding(
                name,
                channel["channel_id"],
                tuple(channel["message_path"]),
                meaning["value_type"],
                meaning["unit"],
                meaning.get("interval_seconds"),
            )
        )
    return ChannelMessageAdapter.prepare_inputs(body, inputs)[0]


def first_interval(directory, manifest):
    execution = manifest.get("execution") or {}
    if manifest.get("agent", {}).get("format") != "algorithms_bundle":
        return execution.get("initial_step", 0)
    # Stateful vector deliveries ship their captured start in the root node's reference.
    artifact = manifest["agent"]["artifacts"][0]["path"]
    members = manifest["metadata"]["delivery_files"]
    if artifact not in members:
        raise ValueError("Vector controller is absent from sealed inventory")
    source = json.loads(sealed_path(directory, artifact).read_bytes())
    graph = source["execution"]
    root = next((node for node in graph["nodes"] if node["id"] == graph["root"]), None)
    if root is None:
        raise ValueError("Missing stateful policy root")
    refs = str(PurePosixPath(artifact).parent / root["references"])
    if refs not in members:
        raise ValueError("Initial state reference is absent from sealed inventory")
    samples = json.loads(sealed_path(directory, refs).read_bytes())["samples"]
    if not samples:
        raise ValueError("Missing initial state reference")
    return samples[0]["episode_step"] or 0


def cycle_frame(service, selected, context, session, body, start, end):
    site = selected["site_id"]
    directory = service.store.root / ("observation-" + selected["digest"])
    manifest = json.loads((directory / "artifact_manifest.json").read_bytes())
    # Dates stay in integer microseconds for comparisons on both sides of a restart.
    tick = round(start.timestamp() * 1_000_000)
    duration = round((end - start).total_seconds() * 1_000_000)
    with service.store.connection() as db:
        first = db.execute(
            "SELECT sequence,frame FROM observation_steps WHERE session=? ORDER BY sequence LIMIT 1",
            (session,),
        ).fetchone()
    if body.get("site_id", site) != site:
        raise ValueError("Percepta message belongs to another installation")
    inventory = service.lifecycle.store.context(context)
    bound = manifest.get("bindings", {}).get("actuators") or manifest["metadata"].get(
        "equipment_by_action", {}
    )
    available = {
        e["equipment_id"] for e in inventory["equipment"] if e.get("lifecycle_status") != "retired"
    }
    if set(bound.values()) - available:
        raise ValueError("Selected policy addresses equipment absent from the current installation")
    derived = body.get("derived_data") or {}
    if not isinstance(derived, dict):
        raise ValueError("Expected an object for Percepta derived_data")
    envelope = derived.get("policy_frame")
    execution = manifest.get("execution") or {}
    cadence = execution.get("step_seconds") or manifest.get("environment", {}).get(
        "seconds_per_time_step"
    )
    if cadence is not None and duration != round(cadence * 1_000_000):
        raise ValueError("Percepta period differs from the trained decision interval")
    if first:
        base = json.loads(first["frame"])["_percepta_period"]
        elapsed = tick - base[0]
        if duration != base[1] or elapsed < 0 or elapsed % duration:
            raise ValueError("Percepta interval differs from this observation session's clock")
        sequence = first["sequence"] + elapsed // duration
    else:
        sequence = first_interval(directory, manifest)
    contract = manifest.get("contract")
    if envelope is not None:
        if not isinstance(envelope, dict) or envelope.get("manifest_sha256") != selected["digest"]:
            raise ValueError("Meter frame belongs to another bundle revision")
        frame = dict(envelope["frame"])
        if frame.get("site_id") != site or type(frame.get("sequence")) is not int:
            raise ValueError("Expected the bound house and a physical sequence in the meter frame")
        if "timestamp_seconds" in frame and frame["timestamp_seconds"] != end.timestamp():
            raise ValueError("Meter timestamp differs from the Percepta cycle")
        if not first and "initial_step" not in execution:
            sequence = frame["sequence"]
    elif contract == "algorithms.typed_site.v1":
        from app.preparation.percepta_typed import typed_frame

        frame = typed_frame(service, selected, context, manifest, body, end)
    elif contract == "algorithms.entity_site.v1":
        from app.preparation.percepta_entity import entity_frame

        frame = entity_frame(service, selected, context, manifest, body, end, sequence)
    else:
        names = manifest["environment"]["observation_names"][0]
        features = vector_inputs(service, context, names, body, manifest["metadata"].get("training_building"))
        if "episode_step" in names:
            features["episode_step"] = sequence
        frame = {"site_id": site, "features": features}
    if frame.get("site_id") != site or frame.get("sequence", sequence) != sequence:
        raise ValueError("Meter sequence or installation differs from the Percepta cycle")
    return {**frame, "sequence": sequence, "_percepta_period": [tick, duration]}


def native_session(selection, context):
    selection_id = selection.get("selection_id", selection["digest"])
    return str(uuid5(NAMESPACE_URL, json.dumps([selection["site_id"], context, selection_id])))


def native_status(service, selection, context):
    if selection.get("percepta_context_id") != context:
        return "awaiting_telemetry"
    status = selection.get("percepta_status", "awaiting_telemetry")
    if status == "evaluated":
        item = service.observation_engines.get(
            ("observation_steps", native_session(selection, context))
        )
        if item is None or not getattr(item[1], "available", lambda: True)():
            return "awaiting_recovery"
    return status


def observe(service, selection, context, body, start, end, cycle_id):
    selection_id = selection.get("selection_id", selection["digest"])
    session = native_session(selection, context)
    try:
        with service.work(reserve_snapshot=False):
            current = observation_policy.selected(service)
            if not current or current.get("selection_id", current["digest"]) != selection_id:
                raise PreparationError(
                    "selection_changed", "Observation selection changed", status=409
                )
            frame = cycle_frame(service, selection, context, session, body, start, end)
        result = step(
            service,
            session,
            selection["choice"],
            frame,
            expected_selection=selection_id,
            percepta_context=context,
        )
    except (ValueError, KeyError, TypeError, InferenceError, PreparationError) as exc:
        if isinstance(exc, PreparationError) and (
            exc.code == "selection_changed" or exc.status == 429
        ):
            raise
        detail = str(exc)[:300]
        status = (
            "runtime_error"
            if isinstance(exc, PreparationError) and exc.status >= 500
            else "input_error"
        )
        with service.work(reserve_snapshot=False):
            current = observation_policy.selected(service)
            if current and current.get("selection_id", current["digest"]) == selection_id:
                observation_policy.write_summary(
                    service.store.root,
                    {
                        **current,
                        "status": status,
                        "last_error": detail,
                        "percepta_status": status,
                        "percepta_context_id": context,
                    },
                )
        if isinstance(exc, PreparationError):
            raise
        raise PreparationError("observation_input_invalid", detail) from exc
    unavailable = (
        frame.get("_unavailable_forecasts")
        if not (body.get("derived_data") or {}).get("policy_frame")
        else None
    )
    return {
        "cycle_id": cycle_id,
        "context_id": context,
        "choice": selection["choice"],
        **result,
        **({"unavailable_forecasts": unavailable} if unavailable else {}),
    }
