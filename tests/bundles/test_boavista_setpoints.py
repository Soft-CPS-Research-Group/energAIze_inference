"""One-minute candidates have separate setpoint and measured power semantics."""

import json
import math

import pytest
from fastapi.testclient import TestClient

from app.main import create_app
from app.services.rbc.icharging import (
    BreakerOnlyConfig, BreakerOnlyRuntime, IchargingBreakerRuntime, IchargingRuntimeConfig,
)
from app.settings import Settings
from scripts.prepare_boavista import VARIANTS, prepare
from tests.bundles._icharging_shared import LINE_GROUPS, TRI_PHASE, post_inference

OUTLETS = sorted(set().union(*LINE_GROUPS.values()))


def _check(actions):
    assert set(actions) == set(OUTLETS)
    assert math.fsum(actions.values()) <= 55.0
    for cid, value in actions.items():
        low, high = (8.0, 10.0) if cid in TRI_PHASE else (1.6, 4.6)
        assert low <= value <= high
    for ids in LINE_GROUPS.values():
        assert math.fsum(actions[cid] / TRI_PHASE.get(cid, 1) for cid in ids) <= 18.333


@pytest.mark.parametrize("variant", VARIANTS)
def test_boavista_minute_allocation(variant, tmp_path):
    directory = prepare(variant, tmp_path)
    manifest = directory / "artifact_manifest.json"
    data = json.loads(manifest.read_text())
    cfg = data["agent"]["artifacts"][0]["config"]
    assert cfg["control_interval_minutes"] == 1
    assert cfg["board_limit_scope"] == "charger_setpoints"
    env = data["environment"]
    assert set(env["action_names"]) == set(OUTLETS)
    assert env["action_bounds"][0][0]["high"][env["action_names"].index("BB000018_1")] == 10
    assert set(json.loads((directory / "policy_agent_0.json").read_text())["default_actions"]) == set(OUTLETS)
    with pytest.raises(FileExistsError):
        prepare(variant, tmp_path)

    application = create_app(
        config=Settings(_env_file=None, manifest_path=None, allowed_bundle_root=tmp_path),
        gpu_probe=lambda: False,
    )
    with TestClient(application) as client:
        loaded = client.post("/admin/load", json={"manifest_path": str(manifest)})
        assert loaded.status_code == 200, loaded.text
        for occupied in ([], ["AC000002_1"], OUTLETS[:12], OUTLETS):
            payload = {
                "timestamp": "2026-12-14T10:00:00Z",
                "community": {"energy_in_total": 0.0, "energy_out_total": 0.0},
                "observations": {
                    "charging_sessions": {
                        cid: {"power": 4.0 if cid in occupied else 0.0,
                              "electric_vehicle": cid if cid in occupied else ""}
                        for cid in OUTLETS
                    },
                    "electric_vehicles": {},
                    "energy_price": 0.0,
                    "non_shiftable_load": 0.0,
                    "solar_generation": 0.0,
                },
            }
            base = post_inference(client, payload)
            _check(base)
            if not occupied:
                assert sum(base.values()) == pytest.approx(36.8)
            elif len(occupied) == 1:
                assert base["AC000002_1"] == 4.4
            else:
                assert sum(base.values()) > 52
            payload["observations"].update(solar_generation=6.55, non_shiftable_load=90.0)
            assert post_inference(client, payload) == base
            payload["community"]["energy_out_total"] = 2.0
            _check(post_inference(client, payload))


@pytest.mark.parametrize("cls", [BreakerOnlyConfig, IchargingRuntimeConfig])
def test_reject_ambiguous_scopes(cls):
    with pytest.raises(ValueError, match="board_limit_scope"):
        cls.from_dict({"board_limit_scope": "typo"})
    with pytest.raises(ValueError, match="individually managed"):
        cls.from_dict({"board_limit_scope": "charger_setpoints", "max_board_kw": 55, "site_meter_import_key": "PT"})


@pytest.mark.parametrize("line", [False, True])
def test_infeasible_minimum_is_rejected(line):
    cfg = BreakerOnlyConfig.from_dict({
        "board_limit_scope": "charger_setpoints",
        "max_board_kw": 8 if line else 1,
        "chargers": {"outlet": {"line": "A", "max_kw": 4.6}},
        "line_limits": {"A": {"limit_kw": 1.0}} if line else {},
    })
    with pytest.raises(ValueError, match="Minimum charger allocations"):
        BreakerOnlyRuntime(cfg).allocate({})


def test_mixed_sessions_retain_limits_and_priority(tmp_path):
    directory = prepare("with_flex", tmp_path)
    data = json.loads((directory / "artifact_manifest.json").read_text())
    cfg = IchargingRuntimeConfig.from_dict(data["agent"]["artifacts"][0]["config"])
    runtime = IchargingBreakerRuntime(cfg)
    payload = {
        "timestamp": "2026-12-14T10:00:00Z",
        "solar_generation": 6.55,
        "electric_vehicles.urgent.SoC": 0.1,
        "electric_vehicles.urgent.flexibility.estimated_soc_at_departure": 0.9,
        "electric_vehicles.urgent.flexibility.estimated_time_at_departure": "2026-12-14T10:15:00Z",
    }
    for cid in LINE_GROUPS["L1"][:-1]:
        payload[f"charging_sessions.{cid}.electric_vehicle"] = cid
    payload["charging_sessions.AC000002_1.electric_vehicle"] = "urgent"
    actions = runtime.allocate(payload)
    _check(actions)
    assert actions["AC000002_1"] == 4.4
    assert actions["AC000005_1"] == 1.6


def test_reject_invalid_phase_and_unbounded_budget():
    with pytest.raises(ValueError, match="finite"):
        BreakerOnlyConfig.from_dict({"board_limit_scope": "charger_setpoints", "max_board_kw": math.inf})
    cfg = BreakerOnlyConfig.from_dict({
        "board_limit_scope": "charger_setpoints",
        "max_board_kw": 55,
        "chargers": {"miswired": {"line": "B", "max_kw": 4.6}},
        "line_limits": {"A": {"limit_kw": 18.333}},
    })
    with pytest.raises(ValueError, match="phase assignment"):
        BreakerOnlyRuntime(cfg).allocate({})
