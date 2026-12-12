"""Translate installation-bound Percepta telemetry into one TI-MARL V2 decision."""

from hashlib import sha256

from app.core.errors import InputError

from app.adapters.channel_message import (
    UNITS,
    finite_number,
    interval_hours,
    period_timestamp,
    physical_number,
    read_path,
    timestamp_evidence,
)


_SCALES = {
    **UNITS,
    "fraction": ("ratio", 1),
    "ratio": ("ratio", 1),
    "%": ("ratio", 0.01),
    "EUR/kWh": ("price", 1),
    "€/kWh": ("price", 1),
    "EUR/MWh": ("price", 0.001),
    "boolean": ("boolean", 1),
    "bool": ("boolean", 1),
}
_KINDS = {
    "storage": {"battery"},
    "charger": {"ev_charger"},
    "deferrable_appliance": {"appliance", "deferrable_appliance"},
}
_BOUNDS = {
    "CHARGE": (
        "available_charge_action_normalized",
        "available_charging_action_normalized",
    ),
    "DISCHARGE": (
        "available_discharge_action_normalized",
        "available_discharging_action_normalized",
    ),
    "START": ("available_start_action_normalized", "can_start"),
}


class ForecastUnavailable(ValueError):
    """The bound curve has no evidence it was available at this decision."""


def _seconds(value):
    if finite_number(value):
        return float(value)
    if isinstance(value, str):
        date = period_timestamp(value)
        if date.utcoffset() is not None:
            return date.timestamp()
    raise ValueError("A physical timestamp with a timezone is required")


def _number(value, source, target):
    if type(value) is bool and source in ("bool", "boolean"):
        value = float(value)
    if not finite_number(value):
        raise ValueError("Expected a finite numeric reading")
    if source == target:
        return float(value)
    old, new = _SCALES.get(source), _SCALES.get(target)
    if not old or not new or old[0] != new[0]:
        raise ValueError(f"No physical conversion from {source} to {target}")
    result = value * old[1] / new[1]
    if not finite_number(result):
        raise ValueError("Nonfinite converted reading")
    return result


def _observation(body, channel, unit, clock):
    meaning, path = channel["meaning"], channel["message_path"]
    if channel["role"] != "observation" or meaning["value_semantics"] not in (
        "state",
        "instantaneous",
        "interval",
    ):
        raise ValueError(f"Expected a measured observation for {channel['channel_id']}")
    value, descriptor = read_path(body, path)
    declared = meaning["unit"]
    if descriptor is not None:
        if descriptor.get("generated") is not False:
            raise ValueError(
                f"Unverified or generated observation: {channel['channel_id']}"
            )
        record = read_path(body, path[:-1])[0]
        if not isinstance(record, dict) or path[-1] != "value":
            raise ValueError("A measured observation must select one dated value")
        stamp = record.get(
            "observed_at_seconds", record.get("observed_at", record.get("period_end"))
        )
        source = descriptor.get("measurement_unit", declared)
    else:
        # Legacy scalar snapshots carry a message timestamp. An interval boundary
        # on its own does not date an instantaneous meter reading.
        stamp = timestamp_evidence(body)["timestamp"]
        source = declared
    measured = _seconds(stamp)
    if measured > clock:
        raise ValueError(f"Future meter reading: {channel['channel_id']}")
    vector = value if meaning["value_type"] == "number_vector" else [value]
    if not isinstance(vector, list) or not vector:
        raise ValueError("Expected a nonempty meter value")
    if source in UNITS and declared in UNITS and unit in UNITS:
        semantics = meaning["value_semantics"]
        seconds = meaning.get("interval_seconds")
        row = record if descriptor else None
        if UNITS[source][0] != UNITS[declared][0] and UNITS[source][0] == UNITS[unit][0]:
            # The physical reading still has to satisfy the declared installation contract.
            interval_hours(descriptor, row, semantics, source, seconds)
        if any(UNITS[source][0] != UNITS[u][0] for u in (declared, unit)) and row:
            if _seconds(row["period_end"]) > clock:
                raise ValueError("Source interval ends after the decision")
        values = [
            physical_number(v, source, unit, descriptor=descriptor, record=row, semantics=semantics, seconds=seconds)
            for v in vector
        ]
    else:
        values = [_number(_number(v, source, declared), declared, unit) for v in vector]
    reading = {
        "value": values,
        "timestamp_seconds": measured,
        "unit": unit,
        "source_entity_id": channel.get("equipment_id"),
        "provenance": "percepta",
    }
    if descriptor:
        for record_health in (descriptor, record):
            for field in ("quality", "availability", "fault_mode", "estimated"):
                if field in record_health:
                    if field in reading and reading[field] != record_health[field]:
                        raise ValueError(
                            f"Conflicting {field} for {channel['channel_id']}"
                        )
                    reading[field] = record_health[field]
    return reading


def _forecast(body, channel, key, clock):
    path, meaning = channel["message_path"], channel["meaning"]
    rows, desc = read_path(body, path)
    if (
        not desc
        or desc.get("generated") is not False
        or not isinstance(rows, list)
        or not rows
    ):
        raise ValueError(f"Missing sourced forecast intervals: {channel['channel_id']}")
    times = {}
    for field in ("issued_at", "received_at"):
        raw = desc.get(field + "_seconds", desc.get(field))
        if raw is None:
            raise ForecastUnavailable(
                f"Missing forecast {field} for {channel['channel_id']}"
            )
        times[field + "_seconds"] = _seconds(raw)
    if times["received_at_seconds"] < times["issued_at_seconds"]:
        raise ValueError("Forecast receipt precedes issue")
    if times["received_at_seconds"] > clock:
        raise ForecastUnavailable("Forecast was unavailable at decision time")
    source = desc.get("measurement_unit", meaning["unit"])
    interval = meaning.get("interval_seconds")
    if not finite_number(interval) or interval <= 0:
        raise ValueError("Expected a physical forecast interval")
    start = _seconds(rows[0]["period_start"])
    times.update(valid_from_seconds=start, interval_seconds=interval)
    series = []
    price = key == "price_eur_per_kwh"
    energy = meaning["quantity"] == "active_energy"
    if price:
        if meaning["quantity"] != "energy_price" or meaning["value_semantics"] not in (
            "forecast",
            "interval",
        ):
            raise ValueError("A price curve needs an energy-price binding")
    elif (
        meaning["value_semantics"] != "forecast"
        or meaning["quantity"] not in ("active_energy", "active_power")
        or meaning["positive_direction"]
        != ("production" if key == "solar_kw" else "consumption")
    ):
        raise ValueError(f"Forecast quantity or direction mismatch: {key}")
    for i, row in enumerate(rows):
        if (
            _seconds(row["period_start"]) != start + i * interval
            or _seconds(row["period_end"]) != start + (i + 1) * interval
        ):
            raise ValueError("Forecast periods differ from the installation grid")
        value = _number(row["value"], source, meaning["unit"])
        unit = "EUR/kWh" if price else "kWh" if energy else "kW"
        value = _number(value, meaning["unit"], unit)
        if not price and value < 0:
            raise ValueError("Forecast magnitude must be nonnegative")
        series.append(value * 3600 / interval if energy else value)
    return times, series


def _events(body, context, assets, bindings, owner, clock, observed):
    """Accept the public typed records only for known targets with a dated event."""
    health, feedback = [], []
    seen, seen_actuators = set(), set()
    reserved = {
        "faults",
        "fault_events",
        "health_evidence",
        "execution_feedback",
        "entity_action_execution",
        "runtime_status",
    }

    # Accept event declarations at the message boundary and in derived_data. An
    # indication buried in an equipment/parameter document must not disappear.
    def visit(document, boundary):
        if not isinstance(document, dict):
            return
        for key, value in document.items():
            if key in reserved and value:
                if (
                    not boundary
                    or key not in ("health_evidence", "execution_feedback")
                    or not isinstance(value, list)
                ):
                    raise ValueError(f"Unmapped Percepta event declaration: {key}")
                for row in value:
                    if not isinstance(row, dict) or row.get("agent_id") not in (
                        owner,
                        None,
                    ):
                        raise ValueError(f"Invalid event owner in {key}")
                    if key == "execution_feedback":
                        actuator = row.get("actuator_id")
                        if (
                            actuator not in bindings["actuators"]
                            or row.get("target_entity_id")
                            != bindings["actuators"][actuator]
                            or actuator in seen_actuators
                            or not row.get("action_name")
                            or row.get("agent_id") != owner
                            or not finite_number(row.get("timestamp_seconds"))
                            or row["timestamp_seconds"] > clock
                        ):
                            raise ValueError(
                                "Invalid equipment, time or identity in execution feedback"
                            )
                        fields = (
                            "requested_value",
                            "post_channel_value",
                            "limited_value",
                            "applied_value",
                            "applied_power_kw",
                        )
                        if not any(row.get(k) is not None for k in fields) or any(
                            v is not None and not finite_number(v)
                            for v in (row.get(k) for k in fields)
                        ):
                            raise ValueError(
                                "Execution feedback needs measured or recorded action values"
                            )
                        seen_actuators.add(actuator)
                        feedback.append({**dict.fromkeys(fields), **row})
                    else:
                        identity, target = row.get("evidence_id"), row.get("target_id")
                        sensor = row.get("sensor_id")
                        local_targets = {
                            owner,
                            context["site_id"],
                            *assets,
                            *bindings["actuators"],
                            *observed,
                            *bindings.get("observation_sources", {}).values(),
                        }
                        if target not in local_targets and target != context.get(
                            "community_id"
                        ):
                            raise ValueError("Unbound health evidence target")
                        dates = [
                            row[k]
                            for k in (
                                "started_at_seconds",
                                "last_update_seconds",
                                "last_fresh_seconds",
                            )
                            if row.get(k) is not None
                        ]
                        if (
                            not identity
                            or identity in seen
                            or not target
                            or not dates
                            or any(not finite_number(t) or t > clock for t in dates)
                            or not row.get("event_domain")
                            or not row.get("target_type")
                            or not row.get("target_feature")
                        ):
                            raise ValueError("Invalid or undated health evidence")
                        if sensor and sensor not in observed:
                            raise ValueError(
                                "Unknown observation sensor for health evidence"
                            )
                        seen.add(identity)
                        health.append(
                            {
                                **dict.fromkeys(
                                    (
                                        "agent_id",
                                        "sensor_id",
                                        "channel_id",
                                        "observation_id",
                                        "fault_mode",
                                    )
                                ),
                                **row,
                            }
                        )
            elif isinstance(value, dict):
                visit(value, boundary=key == "derived_data" and document is body)
            elif isinstance(value, list):
                for record in value:
                    if isinstance(record, dict):
                        visit(record, boundary=False)

    visit(body, boundary=True)
    return health, feedback


def typed_frame(service, selection, context_id, manifest, body, start):
    """Assemble evidence at the decision instant. Sequencing belongs to the cycle session."""
    context = service.lifecycle.store.context(context_id)
    meta, bindings = manifest["metadata"], manifest["bindings"]
    site, owner = meta["site_id"], meta["training_building"]
    if (
        context["site_id"] != site
        or selection["site_id"] != site
        or body.get("site_id", site) != site
    ):
        raise ValueError(
            "Typed installation, bundle and message must identify the same site"
        )
    schema = manifest["execution"].get("telemetry")
    if schema is None:
        raise ValueError(
            "Prepare the typed bundle again to publish its installed telemetry contract"
        )
    if start.utcoffset() is None:
        raise ValueError("A decision clock with a timezone is required")
    clock = start.timestamp()
    channels = {
        c["channel_id"]: c
        for c in context["channels"]
        if c.get("enabled")
        and c["access"] in ("read", "read_write")
        and c.get("message_path")
    }
    equipment = {e["equipment_id"]: e for e in context["equipment"]}
    assets, observations = {}, {}
    for actuator, spec in schema["actuators"].items():
        target = bindings["actuators"][actuator]
        asset = equipment.get(target)
        if (
            not asset
            or asset["kind"] not in _KINDS[spec["entity_type"]]
            or asset.get("lifecycle_status") != "installed"
        ):
            raise ValueError(
                f"Missing installed {spec['entity_type']} equipment: {target}"
            )
        assets[target] = {
            "entity_id": target,
            "entity_type": spec["entity_type"],
            "owner_agent_id": owner,
            "active": True,
            "values": {},
        }
    for key, spec in schema["observations"].items():
        path = spec["path"]
        sensor, _, feature = path.split(".", 2)
        source = bindings.get("observation_sources", {}).get(
            path, bindings["actuators"].get(sensor)
        )
        channel = channels.get(key)
        if channel is None and path not in bindings.get("observations", {}) and source:
            names = {feature, spec["source_feature"]}
            if feature == "soc":
                names.add("state_of_charge")
            candidates = [
                c
                for c in channels.values()
                if c["equipment_id"] == source
                and c["role"] == "observation"
                and c["meaning"]["quantity"] in names
            ]
            if len(candidates) > 1:
                raise ValueError(f"Ambiguous meter mapping for {path}")
            channel = next(iter(candidates), None)
        if channel is None:
            if spec["required"] or path in bindings.get("observations", {}):
                raise ValueError(f"Missing installed observation channel for {path}")
            continue
        if source and source != channel.get("equipment_id"):
            raise ValueError(f"Wrong source equipment for {path}")
        reading = _observation(body, channel, spec["unit"], clock)
        reading["source_feature"] = spec["source_feature"]
        observations[key] = reading
    for actuator, spec in schema["actuators"].items():
        target = bindings["actuators"][actuator]
        values = assets[target]["values"]
        for mode in spec["modes"]:
            aliases = _BOUNDS.get(mode.split("_")[0])
            if not aliases:
                continue
            candidates = [
                c
                for c in channels.values()
                if c["equipment_id"] == target
                and c["role"] == "observation"
                and c["meaning"]["quantity"] in aliases
            ]
            scale_kw = None
            if not candidates and mode.startswith(("CHARGE_", "DISCHARGE_")):
                scale_kw = spec.get("action_upper_kw", {}).get(mode)
                if finite_number(scale_kw) and scale_kw > 0:
                    power = aliases[0].replace("_action_normalized", "_power_kw")
                    candidates = [
                        c
                        for c in channels.values()
                        if c["equipment_id"] == target
                        and c["role"] == "observation"
                        and c["meaning"]["quantity"] == power
                    ]
            if len(candidates) != 1:
                raise ValueError(
                    f"Expected one measured {mode} bound for {target}, found {len(candidates)}"
                )
            channel = candidates[0]
            key = channel["meaning"]["quantity"]
            unit = (
                "kW"
                if scale_kw is not None
                else "boolean"
                if key == "can_start"
                else "fraction"
            )
            reading = _observation(body, channel, unit, clock)
            if (
                reading.get("estimated")
                or reading.get("fault_mode")
                or reading.get("availability", "AVAILABLE") != "AVAILABLE"
                or reading.get("quality", "NOMINAL") != "NOMINAL"
            ):
                raise ValueError(f"Unverified {mode} bound for {target}")
            sample = reading["value"]
            if len(sample) != 1 or sample[0] < 0:
                raise ValueError(f"Invalid measured {mode} bound")
            if scale_kw is not None:
                key = aliases[0]
                sample = [min(1.0, sample[0] / scale_kw)]
            if sample[0] > 1:
                raise ValueError(f"Invalid normalized {mode} bound")
            if (
                clock - reading["timestamp_seconds"]
                >= manifest["execution"]["step_seconds"]
            ):
                raise ValueError(f"Stale {mode} bound for {target}")
            values[key] = sample[0]

    curves, timing, published, unavailable = {}, None, None, {}
    for key, name in bindings.get("forecasts", {}).items():
        try:
            if name not in channels:
                raise ForecastUnavailable(
                    "Installation has no readable forecast channel"
                )
            times, series = _forecast(body, channels[name], key, clock)
        except (ForecastUnavailable, InputError) as exc:
            if isinstance(exc, InputError) and exc.code != "input_missing":
                raise
            if schema.get("forecasts", {}).get(key, {}).get("required"):
                raise ValueError(f"Required forecast {name}: {exc}") from exc
            unavailable[name] = str(exc)
        else:
            if timing is not None and times != timing:
                raise ValueError(
                    "Typed forecasts must share issue, receipt and interval grid"
                )
            timing, curves[name] = times, series
            meaning = channels[name]["meaning"]
            if key == "price_eur_per_kwh" and meaning["value_semantics"] == "interval":
                published = [True] * len(
                    series
                )  # Sourced, dated market intervals, already received.
    forecast = {**timing, "channels": curves} if timing else None
    if published is not None:
        forecast["published_price"] = published
    # The revision identifies the immutable installed topology, independently of the cycle sequence.
    version = int.from_bytes(sha256(context_id.encode()).digest()[:6], "big")
    health, feedback = _events(
        body,
        context,
        assets,
        bindings,
        owner,
        clock,
        {obs["path"].split(".")[0] for obs in schema["observations"].values()},
    )
    return {
        "site_id": site,
        "timestamp_seconds": clock,
        "frame_id": f"{context_id}:{clock}",
        "topology_version": version,
        "observations": observations,
        "entities": list(assets.values()),
        "health_evidence": health,
        "execution_feedback": feedback,
        "forecasts": forecast,
        "_unavailable_forecasts": unavailable,
    }
