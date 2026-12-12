"""Build the exported SoftCPS observation layout from bound Percepta readings."""

import hashlib
import json
import math
from app.adapters.channel_message import timestamp_evidence

from app.adapters.channel_message import UNITS, period_timestamp, physical_number, read_path
from app.adapters.site_delivery import sealed_path

VISITS = {"charger_to_ev_connected": "connected", "charger_to_ev_incoming": "incoming"}
SERIES = ("price_eur_per_kwh", "non_shiftable_kw", "solar_kw")
LEDGER = (
    "energy_cost_eur",
    "dr_cost_eur",
    "ev_deficit_kwh",
    "programme_deficit_kwh",
    "fixed_deficit_kwh",
    "ev_tolerance_kwh",
    "stationary_throughput_kwh",
)


def date(value):
    parsed = period_timestamp(value)
    if parsed.utcoffset() is None:
        raise ValueError("Percepta evidence needs a timezone")
    return parsed


def target_unit(kind, feature):
    if feature in ("electricity_pricing", "price_eur_per_kwh"):
        return "EUR/kWh"
    if feature.endswith("_kw"):
        return "kW"
    if (
        feature.endswith("_kwh")
        or feature in ("non_shiftable_load", "solar_generation")
        or (kind, feature) == ("ev", "soc")
    ):
        return "kWh"
    if feature.endswith("_eur"):
        return "EUR"
    if (
        feature in ("soc_ratio", "connected_ev_soc")
        or (kind, feature) == ("storage", "soc")
        or feature.endswith("_normalized")
    ):
        return "fraction"
    return None


def number(value, unit, expected, **interval):
    if type(value) is bool and unit in ("boolean", "bool", "1") and expected is None:
        return float(value)
    if type(value) not in (int, float) or not math.isfinite(value):
        raise ValueError("A finite numerical reading is required")
    if unit in UNITS and expected in UNITS:
        return physical_number(value, unit, expected, **interval)
    if not expected or expected == unit:
        return value
    if expected == "fraction" and unit in ("%", "percent", "1", "pu"):
        return value / 100 if unit in ("%", "percent") else value
    if expected == "EUR/kWh" and unit in ("€/kWh", "EUR/MWh"):
        return value / 1000 if unit == "EUR/MWh" else value
    raise ValueError(f"Cannot bind a {unit} reading to a {expected} training input")


class BoundReadings:
    def __init__(self, service, context, manifest, body, start):
        installation = service.lifecycle.store.context(context)
        self.body, self.start = body, start
        self.site = manifest["metadata"]["training_building"]
        if manifest["metadata"]["site_id"] != installation["site_id"]:
            raise ValueError("Selected policy belongs to a different installation context")
        self.actions = manifest["metadata"]["equipment_by_action"]
        self.site_inventory = installation
        self.assets = {
            e["equipment_id"]
            for e in installation["equipment"]
            if e.get("lifecycle_status") == "installed"
        }
        self.channels = [
            c
            for c in installation["channels"]
            if c.get("enabled")
            and c.get("access") in ("read", "read_write")
            and c.get("role") in ("observation", "forecast")
            and c.get("message_path")
        ]
        self.aliases = {}
        with service.lifecycle.lock:
            generation = service.lifecycle.active
            if generation and generation.document["context_id"] == context:
                self.aliases = {
                    b.signal_name: b.channel_id for b in generation.execution.context.inputs
                }
        self.seconds = manifest["execution"]["step_seconds"]

    def owner(self, kind, entity):
        if kind in ("building", "district"):
            return None
        if entity in self.assets:
            return entity
        name = entity.removeprefix(self.site + "/")
        action = {
            "storage": name,
            "charger": "electric_vehicle_storage_" + name,
            "deferrable_appliance": "deferrable_appliance_" + name,
        }.get(kind)
        if entity.startswith(self.site + "/") and self.actions.get(action) in self.assets:
            return self.actions[action]
        raise ValueError(f"Missing verified installation equipment for {kind}/{entity}")

    def channel(self, kind, entity, feature, *, role="observation", optional=False):
        owner = self.owner(kind, entity)
        coordinate = f"{kind}::{entity}::{feature}"
        alias = self.aliases.get(coordinate)
        same_site = kind == "building" and entity == self.site
        if (same_site or kind == "district") and alias is None:
            alias = self.aliases.get(feature if same_site else "district__" + feature)
        local_scope = "asset" if owner else "site" if same_site else "community"
        exact_matches, matches = [], []
        for c in self.channels:
            if c["role"] != role or c.get("equipment_id") != owner:
                continue
            scope = c.get("scope") or ("asset" if owner else "site")
            if scope != local_scope and not (
                kind == "district" and scope == "site" and feature == "electricity_pricing"
            ):
                continue
            meaning = c["meaning"]
            exact = coordinate == c["channel_id"] or alias == c["channel_id"]
            # A remote site's reading must have an explicit site-qualified binding.
            if kind == "building" and not same_site and not exact:
                continue
            matches_field = feature in (c["channel_id"], meaning["quantity"])
            if feature == "electricity_pricing":
                matches_field |= meaning["quantity"] == "energy_price"
            if feature in ("soc", "soc_ratio"):
                matches_field |= meaning["quantity"] == "state_of_charge"
            if exact:
                exact_matches.append(c)
            elif matches_field:
                matches.append(c)
        matches = exact_matches or matches
        if len(matches) > 1:
            raise ValueError(f"Ambiguous verified channels for {coordinate}")
        if not matches and not optional:
            raise ValueError(f"Missing verified {role} channel for {coordinate}")
        return matches[0] if matches else None

    def scalar(self, kind, entity, feature, *, text=False, previous=False, vector=False):
        channel = self.channel(kind, entity, feature, optional=True)
        if channel is None:
            asset = self.owner(kind, entity)
            aliases = {
                "max_charge_power_kw": "max_charge_kw",
                "max_discharge_power_kw": "max_discharge_kw",
                "max_charging_power_kw": "max_charging_power",
                "max_discharging_power_kw": "max_discharging_power",
            }
            if asset and (feature in aliases or feature in ("nominal_power_kw", "capacity_kwh")):
                ratings = [
                    v
                    for e in self.site_inventory["equipment"]
                    if e["equipment_id"] == asset
                    for v in e.get("technical_values", ())
                    if v["name"] in (feature, aliases.get(feature))
                ]
                if len(ratings) == 1:
                    return number(
                        ratings[0]["value"], ratings[0]["unit"], target_unit(kind, feature)
                    )
            raise ValueError(
                f"Missing verified observation channel for {kind}::{entity}::{feature}"
            )
        path, meaning = channel["message_path"], channel["meaning"]
        expected = target_unit(kind, feature)
        if feature == "applied_power_kw" and meaning.get("positive_direction") not in (
            "charge",
            "consumption",
        ):
            raise ValueError("Metered EV power requires a declared positive charging direction")
        if previous and meaning.get("value_semantics") != "interval":
            raise ValueError(f"Expected measured previous-interval evidence for {feature}")
        # Native Percepta paths may address the first element in a mixed-age array.
        # Select the unique dated reading on the decision boundary.
        interval = {}
        for key in ("final_values", "values"):
            if key not in path:
                continue
            descriptor = read_path(self.body, path[: path.index(key)])[0]
            if descriptor.get("generated") is not False:
                raise ValueError(f"Missing sourced Percepta reading for {feature}")
            values = descriptor[key]
            if feature == "electricity_pricing" and not previous:
                from app.preparation.percepta_typed import _seconds

                issue = descriptor.get("issued_at_seconds", descriptor.get("issued_at"))
                receipt = descriptor.get("received_at_seconds", descriptor.get("received_at"))
                if not _seconds(issue) <= _seconds(receipt) <= self.start.timestamp():
                    raise ValueError("Current tariff was unavailable at the decision")
                hits = [
                    v
                    for v in values
                    if date(v["period_start"]) <= self.start < date(v["period_end"])
                ]
            else:
                hits = [
                    v
                    for v in values
                    if date(v["period_end"]) == self.start
                    and (
                        meaning.get("value_semantics") != "interval"
                        or (self.start - date(v["period_start"])).total_seconds() == self.seconds
                    )
                ]
            if len(hits) != 1:
                raise ValueError(f"Missing unique decision-time reading for {entity}/{feature}")
            for evidence in (hits[0], descriptor):
                if (
                    evidence.get("estimated")
                    or evidence.get("fault_mode")
                    or str(evidence.get("availability", "AVAILABLE")).upper() != "AVAILABLE"
                    or str(evidence.get("quality", "NOMINAL")).upper()
                    not in ("NOMINAL", "VALID", "MEASURED", "GOOD")
                ):
                    raise ValueError(f"Missing usable measurement quality for {entity}/{feature}")
            interval = dict(descriptor=descriptor, record=hits[0], semantics=meaning.get("value_semantics"),
                            seconds=self.seconds)
            value, unit = hits[0]["value"], descriptor.get("measurement_unit", meaning["unit"])
            break
        else:
            if previous:
                raise ValueError(f"Previous interval needs a dated measurement for {feature}")
            stamp = timestamp_evidence(self.body)["timestamp"]
            if stamp is None or date(stamp) != self.start:
                raise ValueError(f"Expected a dated scalar on the decision boundary for {feature}")
            value, _ = read_path(self.body, path)
            unit = meaning["unit"]
        if vector:
            if not isinstance(value, list) or not value:
                raise ValueError(f"Missing measured programme vector for {entity}/{feature}")
            return [number(v, unit, expected, **interval) for v in value]
        if feature.endswith("_time_step"):
            if isinstance(value, str) or unit in ("unix_s", "unix_seconds"):
                stamp = date(value).timestamp() if isinstance(value, str) else value
                offset = (stamp - self.start.timestamp()) / self.seconds
                if not math.isfinite(offset) or not offset.is_integer():
                    raise ValueError(
                        f"Schedule time is outside the trained interval grid: {feature}"
                    )
                return self.model_step + int(offset)
            if unit not in ("step", "steps", "time_step", "count"):
                raise ValueError(f"Missing physical or model clock for {feature}")
        if text:
            if not isinstance(value, str) or not value:
                raise ValueError(f"Expected a measured identity for {feature}")
            return value
        return number(value, unit, expected, **interval)

    def forecasts(self, *, candidate, model_now, pv_required=True):
        from app.preparation.percepta_typed import ForecastUnavailable, _forecast

        record, timing = {}, None
        for key in SERIES:
            channel = self.channel("building", self.site, key, role="forecast", optional=True)
            if not channel and key == "price_eur_per_kwh":
                channel = self.channel(
                    "district", "district_0", "electricity_pricing", optional=True
                )
            if not channel:
                if candidate and (key != "solar_kw" or pv_required):
                    raise ValueError(f"Missing issued forecast for {key}")
                continue
            path = channel["message_path"]
            boundary = next((p for p in ("final_values", "values") if p in path), None)
            if boundary is None:
                if candidate:
                    raise ValueError(f"Missing dated forecast series for {key}")
                continue
            source = {**channel, "message_path": path[: path.index(boundary) + 1]}
            descriptor = read_path(self.body, source["message_path"])[1]
            try:
                times, values = _forecast(self.body, source, key, self.start.timestamp())
            except ForecastUnavailable:
                if candidate:
                    raise
                continue
            if times["interval_seconds"] != self.seconds:
                raise ValueError(f"Forecast {key} has a different decision grid")
            if timing is not None and times != timing:
                raise ValueError(
                    "Issued forecast curves must share their source clock and validity grid"
                )
            timing, record[key] = times, values
            if key == "price_eur_per_kwh" and channel["meaning"]["value_semantics"] == "interval":
                record["published_price"] = [True] * len(values)
            if candidate:
                if key != "price_eur_per_kwh" and descriptor.get("mpc_candidate") != candidate:
                    raise ValueError(f"Missing or different MPC forecast candidate for {key}")
                first = times["valid_from_seconds"]
                if (
                    first > self.start.timestamp() + self.seconds
                    or first + self.seconds * len(values) < self.start.timestamp() + 86400
                ):
                    raise ValueError(f"MPC requires {key} through the next 24 hours")
        if timing is None:
            return {}
        shift = model_now - self.start.timestamp()
        record.update({k: v if k == "interval_seconds" else v + shift for k, v in timing.items()})
        if candidate:
            record["mpc_candidate"] = candidate
        return {self.site: record}


def relations(readings, ids, names, local):
    edges, visitors = {}, []
    for name in names:
        if name.endswith("_mask"):
            continue
        pairs = []
        if name in VISITS:
            state = VISITS[name]
            for i, charger in enumerate(ids["charger"]):
                active = readings.scalar("charger", charger, state + "_state")
                if active not in (0, 1):
                    raise ValueError(f"Missing boolean {state} state for {charger}")
                if active:
                    vehicle = readings.scalar("charger", charger, state + "_ev_id", text=True)
                    if vehicle not in visitors:
                        visitors.append(vehicle)
                    assigned = visitors if local else ids["ev"]
                    if vehicle not in assigned:
                        raise ValueError(
                            f"Reported vehicle {vehicle} is outside the trained inventory"
                        )
                    pairs.append([i, assigned.index(vehicle)])
        elif name == "district_to_building" and len(ids["district"]) == 1:
            pairs = [[0, i] for i in range(len(ids["building"]))]
        elif name.startswith("building_to_"):
            kind = name.removeprefix("building_to_")
            for i, asset in enumerate(ids[kind]):
                readings.owner(kind, asset)
                building = asset.partition("/")[0]
                if building != readings.site or building not in ids["building"]:
                    raise ValueError(f"Missing verified building membership for {asset}")
                pairs.append([ids["building"].index(building), i])
        else:
            raise ValueError(f"Missing verified installation relation {name}")
        edges[name] = pairs
        if name + "_mask" in names:
            edges[name + "_mask"] = [1] * len(pairs)
    if local and "ev" in ids:
        ids["ev"] = visitors
    return edges


def appliance_programmes(service, selection, manifest, readings, ids, tables, values):
    """Package only an announced or running programme from this site's own meter."""
    filenames = None
    result = {}
    kind = "deferrable_appliance"
    for i, asset in enumerate(ids.get(kind, ())):
        fields = dict(zip(tables[kind]["features"], values[kind][i], strict=True))
        if fields.get("pending") == 0 and fields.get("running") == 0:
            continue
        required = ("earliest_start_time_step", "latest_start_time_step", "must_run")
        if any(f not in fields for f in required):
            raise ValueError(f"Missing announced schedule window or obligation for {asset}")
        profile = readings.scalar(kind, asset, "cycle_load_profile_kwh", vector=True)
        if any(v < 0 for v in profile) or fields.get("cycle_duration_steps") != len(profile):
            raise ValueError(f"Programme load profile differs from reported duration for {asset}")
        if filenames is None:
            directory = service.store.root / ("observation-" + selection["digest"])
            data = sealed_path(directory, "equipment.json").read_bytes()
            if hashlib.sha256(data).hexdigest() != manifest["metadata"]["delivery_files"].get(
                "equipment.json"
            ):
                raise ValueError("Changed MPC equipment declaration")
            filenames = json.loads(data)["buildings"][readings.site]["deferrable_appliances"]
        declaration = filenames[asset.removeprefix(readings.site + "/")]
        cycle = readings.scalar(kind, asset, "cycle_id", text=True)
        profile_id = readings.scalar(kind, asset, "profile_id", text=True)
        row = dict(cycle_id=cycle, profile_id=profile_id, **{k: fields[k] for k in required})
        for key, record in (
            (declaration["flexibility_schedule_file"], row),
            (
                declaration["cycle_profiles_file"],
                {"profile_id": profile_id, "load_profile": profile},
            ),
        ):
            table = result.setdefault(key, {"columns": list(record), "rows": []})
            if record not in table["rows"]:
                table["rows"].append(record)
    return result


def entity_frame(service, selection, context_id, manifest, body, start, sequence):
    execution, site = manifest["execution"], manifest["metadata"]["training_building"]
    if body.get("site_id", selection["site_id"]) != selection["site_id"]:
        raise ValueError("Percepta readings belong to a different house")
    if execution["buildings"] != [site]:
        raise ValueError(
            "Joint controller needs verified telemetry and topology for every trained building; this installation identifies only its own equipment"
        )
    if any(
        k not in execution
        for k in ("entity_tables", "entity_relations", "episode_start_time_step", "spec_version")
    ):
        raise ValueError(
            "Re-export the entity bundle with its input tables, relations and decision clock"
        )
    tables = execution["entity_tables"]
    r = BoundReadings(service, context_id, manifest, body, start)
    r.model_step = execution["episode_start_time_step"] + sequence
    ids = {k: list(table["ids"]) for k, table in tables.items()}
    local = execution.get("entity_scope") == "local"
    edges = relations(r, ids, execution["entity_relations"], local)

    def reading(kind, entity, field):
        if kind == "district" and field == "topology_version":
            return execution["topology_version"]
        return r.scalar(kind, entity, field)

    values = {
        k: [[reading(k, e, f) for f in tables[k]["features"]] for e in group]
        for k, group in ids.items()
    }

    def raw(field):
        if field.startswith("district__"):
            return reading("district", ids["district"][0], field.removeprefix("district__"))
        if "::" in field:
            k, e, f = field.split("::", 2)
            if e not in ids[k]:
                raise ValueError(f"Raw observation refers to absent entity {e}")
            return reading(k, e, f)
        return reading("building", site, field)

    observations = {site: {f: raw(f) for f in execution["raw_observation_names"][0]}}
    origin, cadence = execution["episode_start_time_step"], execution["step_seconds"]
    mpc = manifest["algorithm"]["name"] == "LocalMPC"
    candidate = execution.get("forecast_candidate") if mpc else None
    if mpc and not candidate:
        raise ValueError("Re-export the selected MPC with its forecast candidate")
    issued = r.forecasts(
        candidate=candidate,
        model_now=(origin + sequence) * cadence,
        pv_required=bool(ids.get("pv")),
    )
    meta = {
        "time_step": sequence,
        "seconds_per_time_step": cadence,
        "spec_version": execution["spec_version"],
        "topology_version": execution["topology_version"],
        "ti_marl_forecasts": issued,
    }
    # No declared facts means unknown health. The SoftCPS adapter requires a
    # facts-only status header and treats absent evidence separately from nominal.
    derived = body.get("derived_data") or {}
    status = derived.get("runtime_status", body.get("runtime_status"))
    if status is None:
        if execution.get("requires_runtime_status"):
            raise ValueError("Missing runtime status required by the exported site inventory")
        status = {"version": "runtime_status_v1", "emits_health_state": False}
    if (
        not isinstance(status, dict)
        or status.get("version") != "runtime_status_v1"
        or status.get("emits_health_state") is not False
    ):
        raise ValueError("Expected facts-only runtime_status_v1 for this house")
    if any(
        source.get(field)
        for source in (derived, body)
        for field in ("health_evidence", "fault_events", "execution_feedback", "faults")
    ):
        raise ValueError(
            "Unmapped health or execution evidence in the native cycle; supply the bound policy frame"
        )
    meta["runtime_status"] = status
    if local:
        meta["local_ev_ids"] = ids.get("ev", [])
    decision = {
        "episode_start_time_step": origin,
        "payload": {"tables": values, "edges": edges, "meta": meta},
    }
    if mpc:
        decision.update(
            issued=issued,
            appliance_tables={
                site: appliance_programmes(service, selection, manifest, r, ids, tables, values)
            },
        )
    if (
        "previous_feedback" in execution.get("after_first_frame", [])
        and sequence > execution["initial_step"]
    ):
        feedback = [
            {
                "agent_id": site,
                "owner_module_id": charger,
                "action_name": "electric_vehicle_storage",
                "applied_power_kw": r.scalar("charger", charger, "applied_power_kw", previous=True),
            }
            for charger in ids.get("charger", ())
        ]
        terms = {
            key: r.scalar("district", ids["district"][0], key, previous=True) for key in LEDGER
        }
        for key in ("proposal_exceedance_kwh", "stationary_terminal_deficit_kwh", "ev_excess_kwh"):
            if r.channel("district", ids["district"][0], key, optional=True):
                terms[key] = r.scalar("district", ids["district"][0], key, previous=True)
        decision["previous_feedback"] = {
            "entity_action_execution": {"entries": feedback},
            "thesis_reward_terms": terms,
        }
    return {
        "site_id": selection["site_id"],
        "sequence": sequence,
        "observations": observations,
        "entity_frame": decision,
    }
