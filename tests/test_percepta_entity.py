from datetime import datetime, timedelta, timezone
from threading import RLock
from types import SimpleNamespace
import pytest

from app.preparation.percepta_entity import LEDGER, entity_frame

NOW = datetime(2026, 9, 1, 14, tzinfo=timezone.utc)
QUARTER = timedelta(minutes=15)


def setup(name="ThesisLocalRBC"):
    ctx = {"site_id": "house", "equipment": [], "channels": []}
    service = SimpleNamespace(
        lifecycle=SimpleNamespace(
            store=SimpleNamespace(context=lambda _: ctx), lock=RLock(), active=None
        )
    )
    selection = {"site_id": "house"}
    execution = {
        "buildings": ["B"],
        "step_seconds": 900,
        "initial_step": 0,
        "episode_start_time_step": 42,
        "entity_tables": {
            "building": {"ids": ["B"], "features": ["non_shiftable_load"]},
            "district": {"ids": ["district_0"], "features": []},
        },
        "raw_observation_names": [["non_shiftable_load"]],
        "entity_scope": "local",
        "entity_relations": ["district_to_building"],
        "spec_version": "entity_v1",
        "topology_version": 3,
    }
    manifest = {
        "metadata": {"site_id": "house", "training_building": "B", "equipment_by_action": {}},
        "algorithm": {"name": name},
        "execution": execution,
    }
    body = {"site_id": "house", "entities": {}, "period_end": NOW.isoformat()}

    def meter(
        key, value, unit="kWh", quantity=None, *, role="observation", scope="site", source=None
    ):
        desc = {
            "measurement_unit": unit,
            "generated": False,
            "final_values": [
                {
                    "period_end": NOW.isoformat(),
                    "period_start": (NOW - QUARTER).isoformat(),
                    "value": value,
                }
            ],
        }
        body["entities"][key] = desc
        ctx["channels"].append(
            {
                "channel_id": key,
                "equipment_id": source,
                "scope": scope,
                "role": role,
                "enabled": True,
                "access": "read",
                "message_path": ["entities", key, "final_values"],
                "meaning": {
                    "quantity": quantity or key,
                    "value_type": "number",
                    "unit": unit,
                    "interval_seconds": 900,
                    "value_semantics": "forecast" if role == "forecast" else "interval",
                    "positive_direction": "production" if key == "solar_kw" else "consumption",
                },
            }
        )
        return desc

    load = meter("non_shiftable_load", 250, "Wh")

    def build(seq=0):
        return entity_frame(service, selection, "context", manifest, body, NOW, seq)

    return execution, manifest, body, ctx, meter, build, load


def test_native_rbc_uses_ended_window_and_measured_ev_link_only():
    e, manifest, body, ctx, meter, build, load = setup()
    load["final_values"].insert(
        0,
        {"period_start": NOW.isoformat(), "period_end": (NOW + QUARTER).isoformat(), "value": 1000},
    )
    ctx["equipment"] = [
        {"equipment_id": "ch", "lifecycle_status": "installed"},
        {"equipment_id": "ev", "lifecycle_status": "installed"},
    ]
    manifest["metadata"]["equipment_by_action"] = {"electric_vehicle_storage_port": "ch"}
    e["entity_tables"].update(
        charger={"ids": ["B/port"], "features": ["connected_state"]},
        ev={"ids": [], "features": ["soc_ratio"]},
    )
    e["entity_relations"] += [
        "building_to_charger",
        "charger_to_ev_connected",
        "charger_to_ev_connected_mask",
    ]
    meter("connected_state", 1, "boolean", scope="asset", source="ch")
    with pytest.raises(ValueError, match="connected_ev_id"):
        build()
    meter("connected_ev_id", "ev", "id", scope="asset", source="ch")
    meter("charge", 35, "%", quantity="state_of_charge", scope="asset", source="ev")
    frame = build()
    payload = frame["entity_frame"]["payload"]
    assert payload["tables"]["ev"] == [[0.35]]
    assert payload["meta"]["local_ev_ids"] == ["ev"]
    assert payload["edges"]["charger_to_ev_connected"] == [[0, 0]]
    assert payload["meta"]["runtime_status"] == {
        "version": "runtime_status_v1",
        "emits_health_state": False,
    }
    assert frame["observations"] == {"B": {"non_shiftable_load": 0.25}}
    load["generated"] = True
    with pytest.raises(ValueError, match="sourced"):
        build()


def test_mpc_uses_dated_candidate_curves_on_model_clock():
    e, _, _, _, meter, build, _ = setup("LocalMPC")
    e["forecast_candidate"] = "predictor-A"
    for k, unit, quantity in [
        ("non_shiftable_kw", "kWh", "active_energy"),
        ("price_eur_per_kwh", "EUR/kWh", "energy_price"),
    ]:
        d = meter(k, 1, unit, quantity=quantity, role="forecast")
        d["issued_at_seconds"] = (NOW - QUARTER).timestamp()
        d["received_at_seconds"] = NOW.timestamp()
        d["mpc_candidate"] = "predictor-A"
        d["final_values"] = [
            {
                "value": 1,
                "period_start": (NOW + i * QUARTER).isoformat(),
                "period_end": (NOW + (i + 1) * QUARTER).isoformat(),
            }
            for i in range(96)
        ]
    frame = build(7)["entity_frame"]
    issued = frame["issued"]["B"]
    assert issued["valid_from_seconds"] == 49 * 900
    assert issued["received_at_seconds"] == 49 * 900
    assert issued["non_shiftable_kw"] == [4.0] * 96
    assert "published_price" not in issued
    assert frame["appliance_tables"] == {"B": {}}
    d["received_at_seconds"] += 1
    with pytest.raises(ValueError, match="unavailable"):
        build(7)


def test_gnndt_requires_measured_feedback_and_completed_ledger():
    e, manifest, _, ctx, meter, build, _ = setup("GNNDT")
    e.pop("entity_scope")
    e["after_first_frame"] = ["previous_feedback"]
    e["entity_tables"]["charger"] = {"ids": ["B/port"], "features": []}
    manifest["metadata"]["equipment_by_action"] = {"electric_vehicle_storage_port": "ch"}
    ctx["equipment"].append({"equipment_id": "ch", "lifecycle_status": "installed"})
    assert "previous_feedback" not in build()["entity_frame"]
    with pytest.raises(ValueError, match="applied_power_kw"):
        build(1)
    meter("applied_power_kw", 500, "W", scope="asset", source="ch")
    with pytest.raises(ValueError, match="energy_cost_eur"):
        build(1)
    for k in LEDGER:
        meter(k, 0, "EUR" if k.endswith("_eur") else "kWh", scope="community")
    feedback = build(1)["entity_frame"]["previous_feedback"]
    assert feedback["entity_action_execution"]["entries"][0]["applied_power_kw"] == 0.5
    assert feedback["thesis_reward_terms"]["dr_cost_eur"] == 0
    e["buildings"].append("other")
    with pytest.raises(ValueError, match="every trained building"):
        build(2)


def test_mpc_builds_only_announced_programme_for_bound_equipment(tmp_path):
    import hashlib
    import json
    from app.preparation.percepta_entity import appliance_programmes

    digest = "c" * 64
    directory = tmp_path / ("observation-" + digest)
    directory.mkdir()
    equipment = {
        "buildings": {
            "B": {
                "deferrable_appliances": {
                    "washer": {
                        "flexibility_schedule_file": "requests.csv",
                        "cycle_profiles_file": "profiles.csv",
                    }
                }
            }
        }
    }
    data = json.dumps(equipment).encode()
    (directory / "equipment.json").write_bytes(data)
    manifest = {
        "metadata": {"delivery_files": {"equipment.json": hashlib.sha256(data).hexdigest()}}
    }
    fields = [
        "pending",
        "running",
        "must_run",
        "earliest_start_time_step",
        "latest_start_time_step",
        "cycle_duration_steps",
    ]
    layout = {"deferrable_appliance": {"features": fields}}
    values = {"deferrable_appliance": [[1, 0, 1, 5, 6, 2]]}

    def read(kind, asset, name, **kwargs):
        assert (kind, asset) == ("deferrable_appliance", "B/washer")
        return {"cycle_load_profile_kwh": [0.2, 0.3], "cycle_id": "wash-5", "profile_id": "eco"}[
            name
        ]

    args = (
        SimpleNamespace(store=SimpleNamespace(root=tmp_path)),
        {"digest": digest},
        manifest,
        SimpleNamespace(site="B", scalar=read),
        {"deferrable_appliance": ["B/washer"]},
        layout,
        values,
    )
    result = appliance_programmes(*args)
    assert result["requests.csv"]["rows"][0]["earliest_start_time_step"] == 5
    assert result["profiles.csv"]["rows"] == [{"profile_id": "eco", "load_profile": [0.2, 0.3]}]
    values["deferrable_appliance"][0][-1] = 3
    with pytest.raises(ValueError, match="duration"):
        appliance_programmes(*args)


def test_percepta_cycle_assembles_entity_at_end_and_starts_at_exported_step(tmp_path):
    import json
    from app.preparation.percepta_observation import cycle_frame
    from app.preparation.storage import LocalStore

    e, manifest, body, ctx, _, _, _ = setup()
    e["initial_step"] = 17
    manifest["contract"] = "algorithms.entity_site.v1"
    directory = tmp_path / ("observation-" + "a" * 64)
    directory.mkdir()
    (directory / "artifact_manifest.json").write_text(json.dumps(manifest))
    service = SimpleNamespace(
        store=LocalStore(tmp_path),
        lifecycle=SimpleNamespace(
            store=SimpleNamespace(context=lambda _: ctx), active=None, lock=RLock()
        ),
    )
    frame = cycle_frame(
        service,
        {"site_id": "house", "digest": "a" * 64},
        "context",
        "session",
        body,
        NOW - QUARTER,
        NOW,
    )
    assert frame["sequence"] == 17
    assert frame["entity_frame"]["payload"]["meta"]["time_step"] == 17
    assert frame["observations"]["B"]["non_shiftable_load"] == 0.25


def test_legacy_entity_bundle_reads_measured_energy_or_mean_power():
    execution, _, body, ctx, meter, build, load = setup()
    execution["entity_tables"]["building"]["features"].append("solar_generation")
    execution["raw_observation_names"][0].append("solar_generation")
    solar = meter("solar_generation", 0.125, "kWh")
    for reading in (load, solar):
        reading["aggregation_method"] = "sum"
    body["derived_data"] = {"solar_generation": solar, "non_shiftable_load": load}
    for channel in ctx["channels"]:
        channel["message_path"] = ["derived_data", channel["channel_id"], "values"]
    for reading in (load, solar):
        reading["values"] = reading.pop("final_values")
    # Extra meter twins are separate channels and must never increase the model inputs.
    meter("pv_energy", 250, "Wh")
    meter("pv_power", 1000, "W")
    frame = build()
    assert frame["observations"]["B"] == {"non_shiftable_load": 0.25, "solar_generation": 0.125}
    for reading, watts in ((load, 1000), (solar, 500)):
        reading.update(measurement_unit="W", aggregation_method="average")
        reading["values"][0]["value"] = watts
    assert build() == frame
    solar["values"][0]["estimated"] = True
    with pytest.raises(ValueError, match="quality"):
        build()
    solar["values"][0].pop("estimated")
    solar["values"][0]["period_start"] = NOW.isoformat()
    with pytest.raises(ValueError, match="reading"):
        build()
    solar["values"][0]["period_start"] = (NOW - QUARTER).isoformat()
    solar["aggregation_method"] = "last_value"
    with pytest.raises(ValueError, match="interval|aggregation"):
        build()
