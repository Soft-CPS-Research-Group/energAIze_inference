from datetime import datetime, timezone
from types import SimpleNamespace

import pytest

from app.preparation.percepta_typed import typed_frame


def setup_meter():
    now = datetime(2026, 12, 1, 0, 15, tzinfo=timezone.utc)
    clock = now.timestamp()
    equip = "installed-battery"
    context = {
        "site_id": "house",
        "equipment": [
            {"equipment_id": equip, "kind": "battery", "lifecycle_status": "installed"}
        ],
        "channels": [],
    }
    params = {}
    body = {"entities": {"B01": {"parameters": params}}}
    manifest = {
        "metadata": {"site_id": "house", "training_building": "A"},
        "execution": {
            "step_seconds": 900,
            "telemetry": {
                "actuators": {
                    "bess": {
                        "modes": ["IDLE", "CHARGE_STATIONARY"],
                        "entity_type": "storage",
                    }
                },
                "observations": {
                    "meter": {
                        "path": "bess.state.soc",
                        "required": True,
                        "source_feature": "soc",
                        "unit": "fraction",
                    }
                },
            },
        },
        "bindings": {
            "actuators": {"bess": equip},
            "observations": {"bess.state.soc": "meter"},
            "forecasts": {"solar_kw": "solar"},
        },
    }

    def add(key, quantity, unit, value):
        path = ["entities", "B01", "parameters", key, "final_values"]
        forecast = key == "solar"
        context["channels"].append(
            {
                "channel_id": key,
                "equipment_id": None if forecast else equip,
                "role": "forecast" if forecast else "observation",
                "access": "read",
                "enabled": True,
                "message_path": path if forecast else path + ["0", "value"],
                "meaning": {
                    "quantity": quantity,
                    "unit": unit,
                    "value_type": "number",
                    "value_semantics": "forecast" if forecast else "state",
                    "interval_seconds": 900,
                    "positive_direction": "production" if forecast else "none",
                },
            }
        )
        start = clock if forecast else clock - 900
        params[key] = {
            "measurement_unit": unit,
            "generated": False,
            "final_values": [
                {
                    "period_start": datetime.fromtimestamp(
                        start, timezone.utc
                    ).isoformat(),
                    "period_end": datetime.fromtimestamp(
                        start + 900, timezone.utc
                    ).isoformat(),
                    "value": value,
                }
            ],
        }

    add("meter", "state_of_charge", "%", 67)
    add("bound", "available_charge_action_normalized", "ratio", 0.4)
    add("solar", "active_energy", "kWh", 0.5)
    params["solar"].update(
        issued_at_seconds=clock - 100, received_at_seconds=clock - 10
    )
    service = SimpleNamespace(
        lifecycle=SimpleNamespace(store=SimpleNamespace(context=lambda _: context))
    )
    return (
        (service, {"site_id": "house"}, "revision", manifest, body, now),
        context,
        params,
    )


def test_native_completed_interval_matches_typed_contract():
    args, _, _ = setup_meter()
    frame = typed_frame(*args)
    assert "sequence" not in frame
    assert frame["observations"]["meter"]["value"] == [0.67]
    assert frame["observations"]["meter"]["timestamp_seconds"] == args[-1].timestamp()
    assert frame["entities"] == [
        {
            "entity_id": "installed-battery",
            "entity_type": "storage",
            "owner_agent_id": "A",
            "active": True,
            "values": {"available_charge_action_normalized": 0.4},
        }
    ]
    assert frame["forecasts"]["channels"] == {"solar": [2.0]}
    assert frame["forecasts"]["received_at_seconds"] == args[-1].timestamp() - 10
    assert frame["execution_feedback"] == []


@pytest.mark.parametrize(
    "defect,error",
    [
        ("issue", "Missing forecast issued_at"),
        ("future_receipt", "unavailable at decision"),
        ("generated", "generated"),
        ("future", "Future meter"),
        ("duplicate", "Expected one measured"),
        ("missing_bound", "Expected one measured"),
        ("foreign", "Wrong source"),
        ("expired_bound", "Stale"),
        ("disabled", "Missing installed observation"),
    ],
)
def test_native_frame_requires_source_evidence(defect, error):
    args, ctx, params = setup_meter()
    args[3]["execution"]["telemetry"]["forecasts"] = {"solar_kw": {"required": True}}
    if defect == "issue":
        del params["solar"]["issued_at_seconds"]
    elif defect == "future_receipt":
        params["solar"]["received_at_seconds"] = args[-1].timestamp() + 1
    elif defect == "generated":
        params["meter"]["generated"] = True
    elif defect == "future":
        params["meter"]["final_values"][0]["period_end"] = "2026-12-01T00:16:00Z"
    elif defect == "duplicate":
        ctx["channels"].append({**ctx["channels"][1], "channel_id": "other"})
    elif defect == "missing_bound":
        ctx["channels"].pop(1)
    elif defect == "foreign":
        ctx["channels"][0]["equipment_id"] = "neighbour"
    elif defect == "expired_bound":
        params["bound"]["final_values"][0]["period_end"] = "2026-12-01T00:00:00Z"
    elif defect == "disabled":
        ctx["channels"][0]["enabled"] = False
    with pytest.raises(ValueError, match=error):
        typed_frame(*args)


def test_optional_curve_without_publication_stays_missing_with_reason():
    args, _, params = setup_meter()
    del params["solar"]["issued_at_seconds"]
    frame = typed_frame(*args)
    assert frame["forecasts"] is None
    assert "issued_at" in frame["_unavailable_forecasts"]["solar"]


def test_native_health_and_actuator_receipts_preserve_local_evidence():
    args, _, params = setup_meter()
    params["meter"]["quality"] = "IMPAIRED"
    clock = args[-1].timestamp()
    body = args[4]
    body["derived_data"] = {
        "execution_feedback": [
            {
                "actuator_id": "bess",
                "agent_id": "A",
                "target_entity_id": "installed-battery",
                "action_name": "charge",
                "timestamp_seconds": clock - 60,
                "applied_power_kw": 1.5,
            }
        ],
        "health_evidence": [
            {
                "evidence_id": "alarm",
                "event_domain": "SENSOR_CHANNEL",
                "agent_id": "A",
                "sensor_id": "bess",
                "target_type": "storage",
                "target_id": "installed-battery",
                "target_feature": "soc",
                "last_update_seconds": clock - 1,
                "quality": "IMPAIRED",
            }
        ],
    }
    frame = typed_frame(*args)
    assert frame["health_evidence"][0]["evidence_id"] == "alarm"
    assert frame["execution_feedback"][0]["applied_power_kw"] == 1.5
    assert frame["execution_feedback"][0]["requested_value"] is None
    assert frame["observations"]["meter"]["quality"] == "IMPAIRED"
    body["derived_data"]["execution_feedback"][0]["target_entity_id"] = "foreign"
    with pytest.raises(ValueError, match="execution feedback"):
        typed_frame(*args)


def test_native_unknown_fault_declaration_cannot_disappear():
    args, _, params = setup_meter()
    params["meter"]["faults"] = ["timeout"]
    with pytest.raises(ValueError, match="Unmapped Percepta event"):
        typed_frame(*args)


def test_live_power_availability_is_scaled_against_trained_port():
    args, ctx, params = setup_meter()
    args[3]["execution"]["telemetry"]["actuators"]["bess"]["action_upper_kw"] = {
        "CHARGE_STATIONARY": 5
    }
    ctx["channels"][1]["meaning"].update(
        quantity="available_charge_power_kw", unit="kW"
    )
    params["bound"]["measurement_unit"] = "W"
    params["bound"]["final_values"][0]["value"] = 1500
    assert (
        typed_frame(*args)["entities"][0]["values"][
            "available_charge_action_normalized"
        ]
        == 0.3
    )
    ctx["channels"][1]["meaning"]["quantity"] = "nominal_power_kw"
    with pytest.raises(ValueError, match="Expected one measured"):
        typed_frame(*args)


def test_typed_observation_interval_units_require_dated_measurement():
    from app.preparation.percepta_typed import _observation

    args, ctx, params = setup_meter()
    channel = next(c for c in ctx["channels"] if c["channel_id"] == "meter")
    channel["meaning"].update(unit="kWh", value_semantics="interval", interval_seconds=900)
    meter = params["meter"]
    meter.update(measurement_unit="kWh", aggregation_method="sum")
    meter["final_values"][0]["value"] = 0.5
    body, now = args[-2:]

    def read(target):
        return _observation(body, channel, target, now.timestamp())["value"]

    assert read("kW") == [2]
    meter.update(measurement_unit="kW", aggregation_method="average")
    meter["final_values"][0]["value"] = 2
    assert read("kWh") == [0.5]
    channel["meaning"]["value_semantics"] = "instantaneous"
    with pytest.raises(ValueError, match="aggregation"):
        read("kWh")
    channel["meaning"]["value_semantics"] = "interval"
    meter["final_values"][0]["quality"] = "suspect"
    with pytest.raises(ValueError, match="measured interval"):
        read("kWh")
