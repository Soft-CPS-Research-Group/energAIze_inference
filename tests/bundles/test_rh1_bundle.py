from __future__ import annotations

import copy
import json
from datetime import datetime
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.main import app
from app.state import store
from app.utils.flatten import flatten_payload


BUNDLE_DIR = Path("examples/rh1_bundle")
MANIFEST_PATH = BUNDLE_DIR / "artifact_manifest.json"
ALIAS_PATH = BUNDLE_DIR / "aliases.json"
MESSAGE_PATH = BUNDLE_DIR / "exemplos_mensagem_R-H-01_2303.json"
ACTION_EV = "EVC01"
ACTION_BATTERY = "B01"
DECISION_INTERVAL_HOURS = 15.0 / 3600.0


def _kwh_for_interval(power_kw: float) -> float:
    return power_kw * DECISION_INTERVAL_HOURS


def _safe_float(value, default: float = 0.0) -> float:  # noqa: ANN001
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _price_curve(now: float, h1: float, h2: float, h6: float, h12: float, h24: float) -> dict:
    values = [now] * 96
    values[4] = h1
    values[8] = h2
    values[24] = h6
    values[48] = h12
    values[95] = h24
    return {
        "values": values,
        "measurement_unit": "€/kWh",
        "frequency_seconds": 900,
        "horizon_seconds": 86400,
    }


def _set_tariff_curve(
    observations: dict,
    now: float,
    h1: float,
    h2: float,
    h6: float,
    h12: float,
    h24: float,
) -> None:
    observations.setdefault("energy_tariffs", {}).setdefault("OMIE", {})["energy_price"] = _price_curve(
        now, h1, h2, h6, h12, h24
    )


def _set_site_forecasts(
    payload: dict,
    *,
    consumption_values: list[float] | None = None,
    production_values: list[float] | None = None,
    frequency_seconds: int = 900,
) -> None:
    forecasts = payload.setdefault("forecasts", {})
    if consumption_values is not None:
        forecasts["ConsumptionForecastService"] = {
            "consumption_total": {
                "values": consumption_values,
                "measurement_unit": "kWh",
                "frequency_seconds": frequency_seconds,
                "horizon_seconds": len(consumption_values) * frequency_seconds,
            }
        }
    if production_values is not None:
        forecasts["ProductionForecastService"] = {
            "production_total": {
                "values": production_values,
                "measurement_unit": "kWh",
                "frequency_seconds": frequency_seconds,
                "horizon_seconds": len(production_values) * frequency_seconds,
            }
        }


def _run(client: TestClient, payload: dict) -> dict[str, float]:
    response = client.post("/inference", json={"features": payload})
    assert response.status_code == 200
    return response.json()["actions"]["0"]


def _net_grid_kw(record: dict, actions: dict[str, float]) -> float:
    obs = record.get("observations", {})
    non_shiftable = max(0.0, _safe_float(obs.get("non_shiftable_load"), 0.0))
    solar = max(0.0, _safe_float(obs.get("solar_generation"), 0.0))
    return non_shiftable + _safe_float(actions.get(ACTION_EV), 0.0) + _safe_float(actions.get(ACTION_BATTERY), 0.0) - solar


def _step_cost_with_export(net_grid_kw: float, price: float, dt_hours: float, export_factor: float) -> float:
    imported = max(net_grid_kw, 0.0)
    exported = max(-net_grid_kw, 0.0)
    return imported * price * dt_hours - exported * price * export_factor * dt_hours


def _step_cost_baseline_no_export(net_grid_kw: float, price: float, dt_hours: float) -> float:
    imported = max(net_grid_kw, 0.0)
    return imported * price * dt_hours


def _baseline_actions(record: dict, cfg) -> dict[str, float]:  # noqa: ANN001
    obs = record.get("observations", {})
    threshold = float(cfg.baseline_price_threshold_eur_kwh)
    tariff_values = (
        obs.get("energy_tariffs", {})
        .get("OMIE", {})
        .get("energy_price", {})
        .get("values", [])
    )
    values = tariff_values or obs.get("energy_price", {}).get("values", [])
    price = _safe_float(values[0] if values else 0.0, 0.0)

    ev_id = str(obs.get("charging_sessions", {}).get("EVC01", {}).get("electric_vehicle") or "").strip()
    charger_meta = cfg.chargers.get("EVC01", {})
    ev_min = max(_safe_float(charger_meta.get("min_kw"), cfg.ev_min_connected_kw), cfg.ev_min_connected_kw)
    ev_max = max(_safe_float(charger_meta.get("max_kw"), 4.6), ev_min)
    ev_kw = 0.0
    if ev_id:
        ev_kw = ev_max if price <= threshold else ev_min

    soc = _safe_float(obs.get("batteries", {}).get("B01", {}).get("SoC"), 50.0)
    if soc > 1.0:
        soc /= 100.0
    soc = min(max(soc, 0.0), 1.0)

    dt_hours = max(float(cfg.control_interval_minutes) / 60.0, 1.0 / 60.0)
    cap = max(float(cfg.battery_capacity_kwh), 1e-6)
    eff = min(max(float(cfg.battery_efficiency), 1e-6), 1.0)
    soc_min = min(max(float(cfg.battery_soc_min), 0.0), 1.0)
    soc_max = min(max(float(cfg.battery_soc_max), 0.0), 1.0)
    nominal = max(float(cfg.battery_nominal_power_kw), 0.0)

    charge_room = max(soc_max - soc, 0.0) * cap
    discharge_room = max(soc - soc_min, 0.0) * cap
    batt_max = min(nominal, charge_room / max(dt_hours * eff, 1e-6))
    batt_min = -min(nominal, discharge_room * eff / max(dt_hours, 1e-6))
    battery_kw = batt_max if price <= threshold else batt_min

    return {ACTION_EV: float(ev_kw), ACTION_BATTERY: float(battery_kw)}


@pytest.fixture
def rh1_client():
    if store.is_configured():
        store.unload()
    store.load(MANIFEST_PATH, BUNDLE_DIR, 0, ALIAS_PATH)
    client = TestClient(app)
    try:
        yield client
    finally:
        if store.is_configured():
            store.unload()


def test_rh1_bundle_loads_and_strategy_selected(rh1_client):
    pipeline = store.get_pipeline()
    assert pipeline.agent.strategy == "rh1_house_rbc_v1"


def test_rh1_manifest_soc_key_matches_real_payload_schema(rh1_client):
    cfg = store.get_pipeline().agent._rh1_runtime.config  # noqa: SLF001
    assert cfg.battery_soc_keys[0] == "batteries.B01.SoC"
    assert cfg.forecast_support_enabled is True


def test_rh1_actions_contract_ev_battery_only(rh1_client):
    message = json.loads(MESSAGE_PATH.read_text(encoding="utf-8"))[0]
    actions = _run(rh1_client, message)
    assert set(actions.keys()) == {ACTION_EV, ACTION_BATTERY}


def test_rh1_replay_real_sequence_parses_and_runs(rh1_client):
    sequence = json.loads(MESSAGE_PATH.read_text(encoding="utf-8"))
    cfg = store.get_pipeline().agent._rh1_runtime.config  # noqa: SLF001

    for step in sequence:
        actions = _run(rh1_client, step)
        assert 0.0 <= actions[ACTION_EV] <= 4.6 + 1e-6
        assert -cfg.battery_nominal_power_kw - 1e-6 <= actions[ACTION_BATTERY] <= cfg.battery_nominal_power_kw + 1e-6


def test_rh1_soc_fraction_input_supported(rh1_client):
    payload = {
        "timestamp": "2026-03-01T10:00:00Z",
        "observations": {
            "non_shiftable_load": 0.4,
            "solar_generation": 0.0,
            "energy_price": _price_curve(0.12, 0.22, 0.21, 0.20, 0.19, 0.18),
            "batteries": {"B01": {"SoC": 0.89}},
            "charging_sessions": {"EVC01": {"power": 0.0, "electric_vehicle": ""}},
            "electric_vehicles": {},
        },
        "forecasts": {},
    }
    actions = _run(rh1_client, payload)
    assert -4.8 <= actions[ACTION_BATTERY] <= 4.8


def test_rh1_price_vector_normalization_affects_dispatch(rh1_client):
    common_obs = {
        "non_shiftable_load": 1.0,
        "solar_generation": 0.0,
        "batteries": {"B01": {"SoC": 0.55}},
        "charging_sessions": {"EVC01": {"power": 0.0, "electric_vehicle": ""}},
        "electric_vehicles": {},
    }

    cheap = {
        "timestamp": "2026-03-01T12:00:00Z",
        "observations": dict(common_obs),
        "forecasts": {},
    }
    cheap["observations"]["energy_price"] = _price_curve(0.05, 0.25, 0.24, 0.23, 0.22, 0.21)

    expensive = {
        "timestamp": "2026-03-01T13:00:00Z",
        "observations": dict(common_obs),
        "forecasts": {},
    }
    expensive["observations"]["energy_price"] = _price_curve(0.30, 0.10, 0.09, 0.08, 0.07, 0.06)

    cheap_actions = _run(rh1_client, cheap)
    expensive_actions = _run(rh1_client, expensive)

    assert cheap_actions[ACTION_BATTERY] > 0.0
    assert expensive_actions[ACTION_BATTERY] < 0.0


def test_rh1_tariff_vector_from_energy_tariffs_affects_dispatch(rh1_client):
    common_obs = {
        "non_shiftable_load": 1.0,
        "solar_generation": 0.0,
        "batteries": {"B01": {"SoC": 0.55}},
        "charging_sessions": {"EVC01": {"power": 0.0, "electric_vehicle": ""}},
        "electric_vehicles": {},
    }

    cheap = {
        "timestamp": "2026-03-01T12:00:00Z",
        "observations": dict(common_obs),
        "forecasts": {},
    }
    _set_tariff_curve(cheap["observations"], 0.05, 0.25, 0.24, 0.23, 0.22, 0.21)

    expensive = {
        "timestamp": "2026-03-01T13:00:00Z",
        "observations": dict(common_obs),
        "forecasts": {},
    }
    _set_tariff_curve(expensive["observations"], 0.30, 0.10, 0.09, 0.08, 0.07, 0.06)

    cheap_actions = _run(rh1_client, cheap)
    expensive_actions = _run(rh1_client, expensive)

    assert cheap_actions[ACTION_BATTERY] > 0.0
    assert expensive_actions[ACTION_BATTERY] < 0.0


def test_rh1_forecast_deficit_increases_battery_charge_bias(rh1_client):
    base = {
        "timestamp": "2026-03-01T12:00:00Z",
        "observations": {
            "non_shiftable_load": 0.0,
            "solar_generation": 0.0,
            "energy_price": _price_curve(0.20, 0.20, 0.20, 0.20, 0.20, 0.20),
            "batteries": {"B01": {"SoC": 0.30}},
            "charging_sessions": {"EVC01": {"power": 0.0, "electric_vehicle": ""}},
            "electric_vehicles": {},
        },
        "forecasts": {},
    }
    deficit = copy.deepcopy(base)
    _set_site_forecasts(
        deficit,
        consumption_values=[1.0] * 8,
        production_values=[0.0] * 8,
    )

    base_actions = _run(rh1_client, base)
    deficit_actions = _run(rh1_client, deficit)

    assert deficit_actions[ACTION_BATTERY] > base_actions[ACTION_BATTERY] + 0.1


def test_rh1_forecast_surplus_reduces_price_driven_charging(rh1_client):
    base = {
        "timestamp": "2026-03-01T12:00:00Z",
        "observations": {
            "non_shiftable_load": 0.0,
            "solar_generation": 0.0,
            "energy_price": _price_curve(0.05, 0.25, 0.24, 0.23, 0.22, 0.21),
            "batteries": {"B01": {"SoC": 0.85}},
            "charging_sessions": {"EVC01": {"power": 0.0, "electric_vehicle": ""}},
            "electric_vehicles": {},
        },
        "forecasts": {},
    }
    surplus = copy.deepcopy(base)
    _set_site_forecasts(
        surplus,
        consumption_values=[0.0] * 8,
        production_values=[1.0] * 8,
    )

    base_actions = _run(rh1_client, base)
    surplus_actions = _run(rh1_client, surplus)

    assert base_actions[ACTION_BATTERY] > 0.0
    assert surplus_actions[ACTION_BATTERY] < base_actions[ACTION_BATTERY] - 0.1


def test_rh1_grid_meter_is_used_as_primary_site_balance_signal(rh1_client):
    payload = {
        "timestamp": "2026-03-01T10:00:00Z",
        "observations": {
            "non_shiftable_load": 0.0,
            "solar_generation": 6.0,
            "grid_meters": {
                "GR01": {
                    "energy_in_total": _kwh_for_interval(3.0),
                    "energy_in_l1": _kwh_for_interval(1.0),
                    "energy_in_l2": _kwh_for_interval(1.0),
                    "energy_in_l3": _kwh_for_interval(1.0),
                    "energy_out_total": 0.0,
                    "energy_out_l1": 0.0,
                    "energy_out_l2": 0.0,
                    "energy_out_l3": 0.0,
                }
            },
            "batteries": {"B01": {"SoC": 0.8}},
            "charging_sessions": {"EVC01": {"power": 0.0, "electric_vehicle": ""}},
            "electric_vehicles": {},
        },
        "forecasts": {},
    }
    _set_tariff_curve(payload["observations"], 0.30, 0.10, 0.09, 0.08, 0.07, 0.06)
    actions = _run(rh1_client, payload)
    assert actions[ACTION_BATTERY] < 0.0


def test_rh1_grid_meter_phase_sum_fallback_works_without_totals(rh1_client):
    payload = {
        "timestamp": "2026-03-01T10:00:00Z",
        "observations": {
            "non_shiftable_load": 0.0,
            "solar_generation": 6.0,
            "grid_meters": {
                "GR01": {
                    "energy_in_l1": _kwh_for_interval(1.0),
                    "energy_in_l2": _kwh_for_interval(1.0),
                    "energy_in_l3": _kwh_for_interval(1.0),
                    "energy_out_l1": 0.0,
                    "energy_out_l2": 0.0,
                    "energy_out_l3": 0.0,
                }
            },
            "batteries": {"B01": {"SoC": 0.8}},
            "charging_sessions": {"EVC01": {"power": 0.0, "electric_vehicle": ""}},
            "electric_vehicles": {},
        },
        "forecasts": {},
    }
    _set_tariff_curve(payload["observations"], 0.30, 0.10, 0.09, 0.08, 0.07, 0.06)
    actions = _run(rh1_client, payload)
    assert actions[ACTION_BATTERY] < 0.0


def test_rh1_small_meter_energy_interval_drives_nonzero_battery_dispatch(rh1_client):
    payload = {
        "timestamp": "2026-03-01T10:00:00Z",
        "observations": {
            "non_shiftable_load": 0.0,
            "solar_generation": 0.0,
            "grid_meters": {
                "GR01": {
                    "energy_in_total": _kwh_for_interval(3.24),
                    "energy_out_total": 0.0,
                }
            },
            "batteries": {"B01": {"SoC": 0.8}},
            "charging_sessions": {"EVC01": {"power": 0.0, "electric_vehicle": ""}},
            "electric_vehicles": {},
        },
        "forecasts": {},
    }
    _set_tariff_curve(payload["observations"], 0.30, 0.10, 0.09, 0.08, 0.07, 0.06)
    actions = _run(rh1_client, payload)
    assert actions[ACTION_BATTERY] < -0.1


def test_rh1_pv_panel_energy_interval_converts_to_solar_power_kw(rh1_client):
    runtime = store.get_pipeline().agent._rh1_runtime  # noqa: SLF001
    assert runtime is not None

    payload = flatten_payload(
        {
            "pv_panels": {
                "PV01": {
                    "energy": _kwh_for_interval(6.0),
                }
            }
        }
    )
    warnings: list[str] = []
    solar_kw = runtime._extract_solar_generation(payload, warnings)  # noqa: SLF001

    assert solar_kw == pytest.approx(6.0, rel=1e-6)
    assert warnings == []


def test_rh1_quantization_keeps_grid_import_within_limit(rh1_client):
    payload = {
        "timestamp": "2026-03-01T10:00:00Z",
        "observations": {
            "non_shiftable_load": 8.970622904531151,
            "solar_generation": 0.14326037443006923,
            "batteries": {"B01": {"SoC": 0.203850795696542}},
            "charging_sessions": {"EVC01": {"power": 0.0, "electric_vehicle": ""}},
            "electric_vehicles": {},
        },
        "forecasts": {},
    }
    _set_tariff_curve(payload["observations"], 0.30, 0.10, 0.10, 0.10, 0.10, 0.10)

    actions = _run(rh1_client, payload)
    net_grid_kw = (
        payload["observations"]["non_shiftable_load"]
        + actions[ACTION_EV]
        + actions[ACTION_BATTERY]
        - payload["observations"]["solar_generation"]
    )
    assert net_grid_kw <= 8.0 + 1e-6


def test_rh1_real_payload_tariffs_drive_decisions(rh1_client):
    message = json.loads(MESSAGE_PATH.read_text(encoding="utf-8"))[0]
    payload = copy.deepcopy(message)
    payload["timestamp"] = "2026-03-01T10:00:00Z"
    payload["observations"]["charging_sessions"] = {
        "EVC01": {"power": 0.0, "electric_vehicle": "EV01"}
    }
    payload["observations"]["electric_vehicles"] = {
        "EV01": {
            "SoC": 0.5,
            "flexibility": {
                "estimated_soc_at_departure": 0.8,
                "estimated_time_at_departure": "2026-03-01T18:00:00Z",
            },
        }
    }
    payload["observations"]["batteries"] = {"B01": {"SoC": 0.55}}
    payload["observations"]["non_shiftable_load"] = 0.5
    payload["observations"]["solar_generation"] = 0.0

    expensive_now = copy.deepcopy(payload)
    _set_tariff_curve(
        expensive_now["observations"],
        now=0.30,
        h1=0.10,
        h2=0.09,
        h6=0.08,
        h12=0.07,
        h24=0.06,
    )
    expensive_actions = _run(rh1_client, expensive_now)

    cheap_now = copy.deepcopy(payload)
    _set_tariff_curve(
        cheap_now["observations"],
        now=0.05,
        h1=0.20,
        h2=0.22,
        h6=0.24,
        h12=0.23,
        h24=0.21,
    )
    cheap_actions = _run(rh1_client, cheap_now)

    assert expensive_actions[ACTION_BATTERY] < 0.0
    assert cheap_actions[ACTION_BATTERY] > 0.0


def test_rh1_ev_flexibility_fields_do_not_change_dispatch_when_disabled_in_bundle(rh1_client):
    payload = {
        "timestamp": "2026-03-01T10:00:00Z",
        "observations": {
            "non_shiftable_load": 0.5,
            "solar_generation": 0.0,
            "energy_price": _price_curve(0.25, 0.20, 0.18, 0.15, 0.14, 0.13),
            "batteries": {"B01": {"SoC": 0.5}},
            "charging_sessions": {"EVC01": {"power": 0.0, "electric_vehicle": "EV01"}},
            "electric_vehicles": {
                "EV01": {
                    "SoC": 0.30,
                    "flexibility": {
                        "estimated_soc_at_departure": 0.90,
                        "estimated_time_at_departure": "2026-03-01T11:00:00Z",
                    },
                }
            },
        },
        "forecasts": {},
    }

    payload_without_flex = copy.deepcopy(payload)
    payload_without_flex["observations"]["electric_vehicles"] = {}

    actions_with_flex_data = _run(rh1_client, payload)
    actions_without_flex_data = _run(rh1_client, payload_without_flex)

    assert actions_with_flex_data[ACTION_EV] == pytest.approx(
        actions_without_flex_data[ACTION_EV], rel=1e-6
    )
    assert actions_with_flex_data[ACTION_EV] >= 1.6 - 1e-6


def test_rh1_ev_without_flex_is_treated_as_non_flex(rh1_client):
    payload = {
        "timestamp": "2026-03-01T20:00:00Z",
        "observations": {
            "non_shiftable_load": 1.0,
            "solar_generation": 0.0,
            "energy_price": _price_curve(0.35, 0.32, 0.30, 0.28, 0.26, 0.24),
            "batteries": {"B01": {"SoC": 0.55}},
            "charging_sessions": {"EVC01": {"power": 0.0, "electric_vehicle": "EV01"}},
            "electric_vehicles": {
                "EV01": {
                    "SoC": 0.50,
                    "flexibility": {
                        "estimated_soc_at_departure": -1,
                        "estimated_time_at_departure": "",
                    },
                }
            },
        },
        "forecasts": {},
    }

    actions = _run(rh1_client, payload)
    assert actions[ACTION_EV] == pytest.approx(1.6, rel=1e-6)


def test_rh1_connected_ev_keeps_minimum_charge_even_with_high_price(rh1_client):
    payload = {
        "timestamp": "2026-03-01T20:00:00Z",
        "observations": {
            "non_shiftable_load": 2.0,
            "solar_generation": 0.0,
            "energy_price": _price_curve(0.45, 0.30, 0.28, 0.25, 0.22, 0.20),
            "batteries": {"B01": {"SoC": 0.7}},
            "charging_sessions": {"EVC01": {"power": 0.0, "electric_vehicle": "EV01"}},
            "electric_vehicles": {
                "EV01": {
                    "SoC": 0.50,
                    "flexibility": {
                        "estimated_soc_at_departure": 0.95,
                        "estimated_time_at_departure": "2026-03-01T21:00:00Z",
                    },
                }
            },
        },
        "forecasts": {},
    }

    actions = _run(rh1_client, payload)
    assert actions[ACTION_EV] >= 1.6 - 1e-6


def test_rh1_cost_is_better_than_baseline_on_synthetic_sequence(rh1_client):
    cfg = store.get_pipeline().agent._rh1_runtime.config  # noqa: SLF001
    sequence = [
        {
            "timestamp": "2026-03-01T09:00:00Z",
            "observations": {
                "non_shiftable_load": 2.8,
                "solar_generation": 0.0,
                "energy_price": _price_curve(0.06, 0.20, 0.22, 0.24, 0.23, 0.21),
                "batteries": {"B01": {"SoC": 0.55}},
                "charging_sessions": {"EVC01": {"power": 0.0, "electric_vehicle": ""}},
                "electric_vehicles": {},
            },
            "forecasts": {},
        },
        {
            "timestamp": "2026-03-01T12:00:00Z",
            "observations": {
                "non_shiftable_load": 0.5,
                "solar_generation": 2.5,
                "energy_price": _price_curve(0.07, 0.18, 0.20, 0.22, 0.21, 0.19),
                "batteries": {"B01": {"SoC": 0.65}},
                "charging_sessions": {"EVC01": {"power": 0.0, "electric_vehicle": ""}},
                "electric_vehicles": {},
            },
            "forecasts": {},
        },
        {
            "timestamp": "2026-03-01T18:00:00Z",
            "observations": {
                "non_shiftable_load": 3.0,
                "solar_generation": 0.0,
                "energy_price": _price_curve(0.30, 0.10, 0.09, 0.08, 0.08, 0.07),
                "batteries": {"B01": {"SoC": 0.7}},
                "charging_sessions": {"EVC01": {"power": 0.0, "electric_vehicle": ""}},
                "electric_vehicles": {},
            },
            "forecasts": {},
        },
        {
            "timestamp": "2026-03-01T21:00:00Z",
            "observations": {
                "non_shiftable_load": 2.9,
                "solar_generation": 0.0,
                "energy_price": _price_curve(0.28, 0.12, 0.10, 0.09, 0.08, 0.07),
                "batteries": {"B01": {"SoC": 0.6}},
                "charging_sessions": {"EVC01": {"power": 0.0, "electric_vehicle": ""}},
                "electric_vehicles": {},
            },
            "forecasts": {},
        },
    ]

    dt_hours = max(float(cfg.control_interval_minutes) / 60.0, 1.0 / 60.0)
    rbc_cost = 0.0
    baseline_cost = 0.0

    for step in sequence:
        rbc_actions = _run(rh1_client, step)
        obs_flat = flatten_payload(step["observations"])
        runtime = store.get_pipeline().agent._rh1_runtime  # noqa: SLF001
        prices = runtime._extract_price_points(obs_flat, [])  # noqa: SLF001
        price_now = prices[0.0]

        rbc_net = _net_grid_kw(step, rbc_actions)
        rbc_cost += _step_cost_with_export(rbc_net, price_now, dt_hours, float(cfg.export_price_factor))

        base_actions = _baseline_actions(step, cfg)
        base_net = _net_grid_kw(step, base_actions)
        baseline_cost += _step_cost_baseline_no_export(base_net, price_now, dt_hours)

    assert rbc_cost <= baseline_cost


def test_rh1_smoke_with_example_message(rh1_client):
    message = json.loads(MESSAGE_PATH.read_text(encoding="utf-8"))[0]
    response = rh1_client.post("/inference", json={"features": message})
    assert response.status_code == 200
    body = response.json()
    assert "actions" in body
    assert "0" in body["actions"]


def test_rh1_uses_dated_native_mean_or_interval_energy_with_historical_envelope(rh1_client):
    from app.adapters.legacy_input import prepare_legacy_input

    message = json.loads(MESSAGE_PATH.read_bytes())[0]
    message.update(period_start="2026-09-01 10:00:00 +0000", period_end="2026-09-01 10:01:00 +0000")
    native = {
        "generated": False,
        "measurement_unit": "kW",
        "aggregation_method": "average",
        "values": [{"period_start": message["period_start"], "period_end": message["period_end"], "value": 3.0}],
    }
    message["derived_data"] = {"solar_generation": native, "non_shiftable_load": copy.deepcopy(native)}
    message["derived_data"]["non_shiftable_load"]["values"][0]["value"] = 1.75
    message["entities"] = {"pv": {"parameters": {"energy": {"measurement_unit": "kWh"},
                                                 "power": {"measurement_unit": "kW"}}}}
    pipeline = store.get_pipeline()
    prepared = prepare_legacy_input(message, pipeline)
    assert prepared["derived_data.non_shiftable_load_kw"] == pytest.approx(1.75)
    assert pipeline.agent._rh1_runtime._extract_solar_generation(prepared, []) == pytest.approx(3.0)
    actions = _run(rh1_client, message)
    for parameter in message["derived_data"].values():
        parameter.update(measurement_unit="kWh", aggregation_method="sum")
        parameter["values"][0]["value"] /= 60
    assert _run(rh1_client, message) == pytest.approx(actions)
    for invalid in (
        {"generated": True},
        {"quality": "BAD"},
        {"aggregation_method": "last_value", "measurement_unit": "kW"},
        {"values": [dict(native["values"][0], period_end=message["period_start"])]},
    ):
        bad = copy.deepcopy(message)
        bad["derived_data"]["solar_generation"].update(invalid)
        response = rh1_client.post("/inference", json={"features": bad})
        assert response.status_code == 400
        assert response.json()["detail"]["code"] == "interval_unavailable"
