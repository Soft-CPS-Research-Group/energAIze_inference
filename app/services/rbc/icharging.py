from __future__ import annotations

from dataclasses import dataclass, field
import math
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Optional, Set

from .forecasts import ForecastSocGuidance, build_forecast_soc_guidance, read_site_forecasts
from app.logging import get_logger


DEFAULT_FLEX_FIELDS = {
    "soc": "electric_vehicles.{ev_id}.SoC",
    "target_soc": "electric_vehicles.{ev_id}.flexibility.estimated_soc_at_departure",
    "departure_time": "electric_vehicles.{ev_id}.flexibility.estimated_time_at_departure",
}
MIN_CONTROL_INTERVAL_MINUTES = 1.0 / 60.0
VALID_SOC_UNIT_MODES = {"auto", "fraction", "percent"}


def _maybe_float(value: Any) -> Optional[float]:
    if value is None:
        return None
    if isinstance(value, (int, float)):
        numeric = float(value)
        if numeric != numeric:  # NaN check
            return None
        return numeric
    if isinstance(value, str):
        raw = value.strip()
        if not raw or raw.lower() in {"nan", "none"}:
            return None
        try:
            numeric = float(raw)
        except ValueError:
            return None
        if numeric != numeric:
            return None
        return numeric
    return None


def _safe_float(value: Any, default: float = 0.0) -> float:
    numeric = _maybe_float(value)
    if numeric is None:
        return default
    return numeric


def _normalize_ev_id(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, (int, float)):
        numeric = float(value)
        if numeric != numeric or abs(numeric) <= 1e-9:
            return ""
        if float(int(numeric)) == numeric:
            return str(int(numeric))
        return str(numeric)
    text = str(value).strip()
    if not text:
        return ""
    if text.lower() in {"none", "nan", "null"}:
        return ""
    if text in {"0", "0.0"}:
        return ""
    return text


def _clamp(value: float, lower: float, upper: float) -> float:
    return max(min(value, upper), lower)


def _normalize_soc_value(value: float, mode: str = "auto") -> float:
    normalized = value
    unit_mode = str(mode or "auto").strip().lower()
    if unit_mode == "percent":
        normalized = value / 100.0
    elif unit_mode == "auto" and 1.0 < value <= 100.0:
        normalized = value / 100.0
    return _clamp(normalized, 0.0, 1.0)


def _parse_datetime(raw: Any) -> Optional[datetime]:
    if isinstance(raw, datetime):
        return raw if raw.tzinfo else raw.replace(tzinfo=timezone.utc)
    if not isinstance(raw, str):
        return None
    text = raw.strip()
    if not text or text.lower() in {"nan", "none"}:
        return None
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    try:
        return datetime.fromisoformat(text)
    except ValueError:
        return None


def _current_timestamp(payload: Dict[str, Any]) -> datetime:
    candidates = [
        payload.get("timestamp"),
        payload.get("timestamp.$date"),
    ]
    for candidate in candidates:
        parsed = _parse_datetime(candidate)
        if parsed:
            return parsed.astimezone(timezone.utc)
    return datetime.now(timezone.utc)


def _clean_text(value: Any) -> str:
    if value is None:
        return ""
    text = str(value).strip()
    if not text or text.lower() in {"nan", "none", "null"}:
        return ""
    return text


def _extract_prefixed_fields(payload: Dict[str, Any], prefix: str) -> Dict[str, Any]:
    fields: Dict[str, Any] = {}
    for key, value in payload.items():
        if not isinstance(key, str) or not key.startswith(prefix):
            continue
        suffix = key[len(prefix) :]
        if suffix:
            fields[suffix] = value
    return dict(sorted(fields.items()))


def _build_ev_flex_snapshot(
    payload: Dict[str, Any],
    ev_id: str,
    *,
    soc_key: str,
    target_key: str,
    departure_key: str,
    capacity_kwh: Optional[float],
    now: Optional[datetime] = None,
    min_minutes: float = 0.0,
    allow_departure_fallback: bool = False,
    default_departure_buffer_minutes: float = 0.0,
    soc_unit_mode: str = "auto",
) -> Dict[str, Any]:
    if not ev_id:
        return {}

    flex_prefix = f"electric_vehicles.{ev_id}.flexibility."
    raw_flex_fields = _extract_prefixed_fields(payload, flex_prefix)

    soc_raw = _maybe_float(payload.get(soc_key))
    soc = _normalize_soc_value(soc_raw, soc_unit_mode) if soc_raw is not None else None

    target_soc_raw = _maybe_float(payload.get(target_key))
    if target_soc_raw is not None and target_soc_raw > 0.0:
        target_soc = _normalize_soc_value(target_soc_raw, soc_unit_mode)
        if soc is not None:
            target_soc = _clamp(target_soc, soc, 1.0)
    else:
        target_soc = None

    arrival_soc_raw = _maybe_float(raw_flex_fields.get("estimated_soc_at_arrival"))
    arrival_soc = (
        _normalize_soc_value(arrival_soc_raw, soc_unit_mode) if arrival_soc_raw is not None else None
    )
    departure_soc_raw = _maybe_float(raw_flex_fields.get("estimated_soc_at_departure"))
    departure_soc = (
        _normalize_soc_value(departure_soc_raw, soc_unit_mode)
        if departure_soc_raw is not None
        else None
    )

    arrival_time = _clean_text(raw_flex_fields.get("estimated_time_at_arrival"))
    departure_raw = _clean_text(payload.get(departure_key)) or _clean_text(
        raw_flex_fields.get("estimated_time_at_departure")
    )
    departure_dt = _parse_datetime(payload.get(departure_key)) or _parse_datetime(departure_raw)

    departure_fallback_used = False
    effective_departure_dt = departure_dt.astimezone(timezone.utc) if departure_dt else None
    if (
        effective_departure_dt is None
        and now is not None
        and allow_departure_fallback
    ):
        buffer_minutes = max(default_departure_buffer_minutes, min_minutes, 0.0)
        effective_departure_dt = now + timedelta(minutes=buffer_minutes)
        departure_fallback_used = True

    minutes_remaining = None
    if effective_departure_dt is not None and now is not None:
        minutes_remaining = max(
            (effective_departure_dt - now).total_seconds() / 60.0,
            max(min_minutes, 0.0),
        )

    capacity_norm = max(capacity_kwh, 0.0) if capacity_kwh is not None else None
    energy_gap_kwh = None
    if soc is not None and target_soc is not None and capacity_norm is not None and capacity_norm > 0.0:
        energy_gap_kwh = max(target_soc - soc, 0.0) * capacity_norm

    missing_fields: List[str] = []
    if soc_raw is None:
        missing_fields.append("soc")
    if target_soc_raw is None or target_soc_raw <= 0.0:
        missing_fields.append("target_soc")
    if departure_dt is None and not departure_raw:
        missing_fields.append("departure_time")

    return {
        "ev": ev_id,
        "soc_raw": soc_raw,
        "soc": soc,
        "target_soc_raw": target_soc_raw,
        "target_soc": target_soc,
        "arrival_soc_raw": arrival_soc_raw,
        "arrival_soc": arrival_soc,
        "departure_soc_raw": departure_soc_raw,
        "departure_soc": departure_soc,
        "arrival_time": arrival_time,
        "departure_time": departure_raw,
        "effective_departure_time": (
            effective_departure_dt.isoformat() if effective_departure_dt is not None else ""
        ),
        "minutes_remaining": minutes_remaining,
        "capacity_kwh": capacity_norm,
        "energy_gap_kwh": energy_gap_kwh,
        "mode": _clean_text(raw_flex_fields.get("mode")),
        "flex_charger": _clean_text(raw_flex_fields.get("charger")),
        "departure_fallback_used": departure_fallback_used,
        "missing_fields": missing_fields,
        "raw_flex_fields": raw_flex_fields,
    }


def _round_down_one_decimal(value: float) -> float:
    return math.floor(value * 10.0) / 10.0


def _round_one_decimal_towards_zero(value: float) -> float:
    scaled = value * 10.0
    if scaled >= 0.0:
        return math.floor(scaled) / 10.0
    return math.ceil(scaled) / 10.0


def _line_chargers(cfg: "IchargingRuntimeConfig | BreakerOnlyConfig", line_name: str) -> List[str]:
    info = cfg.line_limits.get(line_name, {})
    preconfigured = info.get("chargers")
    if preconfigured:
        return [str(c) for c in preconfigured]
    derived = []
    for cid, meta in cfg.chargers.items():
        phases = meta.get("phases")
        if phases:
            if line_name in phases:
                derived.append(str(cid))
            continue
        if meta.get("line") == line_name:
            derived.append(str(cid))
    return derived


def _reduce_actions(
    order: List[str],
    amount: float,
    actions: Dict[str, float],
    min_levels: Dict[str, float],
) -> None:
    remaining = amount
    while remaining > 1e-6:
        adjustable = [
            cid for cid in order if actions.get(cid, 0.0) - min_levels.get(cid, 0.0) > 1e-6
        ]
        if not adjustable:
            break
        share = remaining / len(adjustable)
        for cid in adjustable:
            current = actions.get(cid, 0.0)
            min_level = min_levels.get(cid, 0.0)
            reducible = max(current - min_level, 0.0)
            reduction = min(reducible, share, remaining)
            if reduction <= 0:
                continue
            actions[cid] = current - reduction
            remaining -= reduction
            if remaining <= 1e-6:
                break


def _reduce_actions_for_line(
    order: List[str],
    line_name: str,
    amount: float,
    actions: Dict[str, float],
    min_levels: Dict[str, float],
    states: Dict[str, "ChargerState"],
) -> None:
    """Reduce actions to remove per-line overflow, accounting for multi-phase chargers."""
    remaining = amount
    while remaining > 1e-6:
        adjustable: List[tuple[str, int, float]] = []
        for cid in order:
            state = states.get(cid)
            if state is None or not state.connected:
                continue
            phases = state.phases or ([state.line] if state.line else [])
            if line_name not in phases:
                continue
            phase_count = max(state.n_phases, 1)
            reducible_action = max(actions.get(cid, 0.0) - min_levels.get(cid, 0.0), 0.0)
            reducible_line = reducible_action / phase_count
            if reducible_line > 1e-6:
                adjustable.append((cid, phase_count, reducible_line))

        if not adjustable:
            break

        share = remaining / len(adjustable)
        for cid, phase_count, reducible_line in adjustable:
            reduction_line = min(reducible_line, share, remaining)
            if reduction_line <= 0.0:
                continue
            actions[cid] = actions.get(cid, 0.0) - (reduction_line * phase_count)
            remaining -= reduction_line
            if remaining <= 1e-6:
                break


def _board_limit_scope(data: Dict[str, Any]) -> str:
    scope = data.get("board_limit_scope", "site_import")
    if scope not in ("site_import", "charger_setpoints"):
        raise ValueError("Invalid board_limit_scope")
    if scope == "charger_setpoints":
        limit = _maybe_float(data.get("max_board_kw"))
        if limit is None or not math.isfinite(limit) or limit <= 0:
            raise ValueError("Charger setpoints require a positive finite max_board_kw")
    if scope == "charger_setpoints" and any(
        data.get(key) for key in (
            "site_available_headroom_key", "site_meter_import_key", "site_meter_export_key",
            "unmanaged_session_groups", "emit_session_source_actions",
        )
    ):
        raise ValueError("Charger setpoint limits require direct, individually managed outlets")
    return scope


@dataclass
class IchargingRuntimeConfig:
    max_board_kw: float
    charger_limit_kw: float
    chargers: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    line_limits: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    control_interval_minutes: float = 0.25
    default_capacity_kwh: float = 75.0
    default_departure_buffer_minutes: float = 60.0
    flexible_urgency_threshold: float = 0.7
    solar_generation_key: str = "solar_generation"
    min_connected_kw: float = 1.6
    per_phase_headroom_kw: float = 0.0
    vehicle_capacities: Dict[str, float] = field(default_factory=dict)
    flexible_ev_ids: Optional[List[str]] = None
    allow_departure_fallback: bool = False
    flexibility_fields: Dict[str, str] = field(default_factory=lambda: dict(DEFAULT_FLEX_FIELDS))
    inactive_power_threshold_kw: float = 0.5
    site_available_headroom_key: Optional[str] = None
    site_available_headroom_fallback_kw: float = 0.0
    site_available_headroom_includes_pv: bool = True
    site_meter_import_key: Optional[str] = None
    site_meter_export_key: Optional[str] = None
    community_participation_enabled: bool = False
    community_energy_in_key: str = "community.energy_in_total"
    community_energy_out_key: str = "community.energy_out_total"
    community_energy_deadband_kw: float = 0.2
    community_deficit_weight: float = 1.0
    community_surplus_weight: float = 1.0
    community_price_signal_key: str = "community.price_signal"
    virtual_battery_action_name: Optional[str] = None
    virtual_battery_log_label: str = "Virtual battery"
    virtual_battery_nominal_power_kw: float = 15.0
    virtual_battery_capacity_kwh: float = 20.0
    virtual_battery_capacity_min_kwh: float = 20.0
    virtual_battery_capacity_max_kwh: float = 20.0
    virtual_battery_charge_power_max_kw: float = 15.0
    virtual_battery_discharge_power_max_kw: float = 15.0
    virtual_battery_soc_key: str = "virtual_battery.soc"
    virtual_battery_soc_fallback_key: str = "electrical_storage.soc"
    virtual_battery_soc_unit_mode: str = "auto"
    virtual_battery_setpoint_key: str = "virtual_battery.setpoint_kw"
    virtual_battery_use_setpoint: bool = False
    virtual_battery_use_community_signals: bool = True
    virtual_battery_community_target_import_key: str = "community.target_net_import_kw"
    virtual_battery_community_current_import_key: str = "community.current_net_import_kw"
    virtual_battery_community_price_prefix: str = "community.price_signal"
    virtual_battery_local_price_prefix: str = "energy_price"
    forecast_support_enabled: bool = False
    forecast_consumption_prefix: str = "forecasts.ConsumptionForecastService.consumption_total"
    forecast_production_prefix: str = "forecasts.ProductionForecastService.production_total"
    forecast_window_hours: float = 2.0
    forecast_soc_bias_gain: float = 0.5
    forecast_soc_bias_max: float = 0.15
    forecast_dispatch_weight: float = 0.25
    price_quantile_cheap: float = 0.35
    price_quantile_expensive: float = 0.70
    reserve_soc_cheap: float = 0.35
    reserve_soc_neutral: float = 0.30
    reserve_soc_expensive: float = 0.25
    target_soc_cheap: float = 0.85
    target_soc_neutral: float = 0.70
    target_soc_expensive: float = 0.60
    virtual_battery_soc_min: float = 0.1
    virtual_battery_soc_max: float = 1.0
    virtual_battery_operating_soc_min: float = 0.20
    virtual_battery_operating_soc_max: float = 0.85
    virtual_battery_soc_hysteresis: float = 0.02
    virtual_battery_dispatch_deadband_kw: float = 0.5
    virtual_battery_community_weight: float = 0.5
    virtual_battery_price_weight: float = 0.35
    virtual_battery_soc_recovery_gain: float = 1.0
    virtual_battery_sign_flip_extra_kw: float = 0.3
    virtual_battery_block_community_discharge_when_price_unfavorable: bool = True
    virtual_battery_export_price_factor: float = 0.8
    virtual_battery_degradation_penalty_eur_per_kwh: float = 0.01
    emit_unmanaged_group_summary: bool = True
    virtual_battery_emit_policy_summary: bool = True
    virtual_battery_summary_before_chargers: bool = False
    session_merge_map: Dict[str, List[str]] = field(default_factory=dict)
    emit_session_source_actions: bool = False
    session_merge_power_key: str = "power"
    session_merge_ev_key: str = "electric_vehicle"
    unmanaged_session_groups: Dict[str, List[str]] = field(default_factory=dict)
    unmanaged_session_power_key: str = "power"
    exclusive_charger_groups: List[List[str]] = field(default_factory=list)
    exclusive_group_strategy: str = "highest_power"
    board_limit_scope: str = "site_import"

    @classmethod
    def from_dict(cls, payload: Dict[str, Any]) -> "IchargingRuntimeConfig":
        data = dict(payload)
        scope = _board_limit_scope(data)
        vehicle_capacities = {
            str(key): _safe_float(value, 0.0)
            for key, value in (data.pop("vehicle_capacities", {}) or {}).items()
            if _safe_float(value, 0.0) > 0.0
        }
        flexible_ev_ids_raw = data.pop("flexible_ev_ids", None)
        flexible_ev_ids = (
            [str(item) for item in flexible_ev_ids_raw if str(item)] if flexible_ev_ids_raw else None
        )
        flexibility_fields = data.pop("flexibility_fields", None)
        inactive_value = data.pop("inactive_power_threshold_kw", None)
        site_available_headroom_key = data.pop("site_available_headroom_key", None)
        site_meter_import_key = data.pop("site_meter_import_key", None)
        site_meter_export_key = data.pop("site_meter_export_key", None)
        community_energy_in_key = data.pop("community_energy_in_key", "community.energy_in_total")
        community_energy_out_key = data.pop("community_energy_out_key", "community.energy_out_total")
        community_price_signal_key = data.pop("community_price_signal_key", "community.price_signal")
        virtual_battery_action_name = data.pop("virtual_battery_action_name", None)
        virtual_battery_log_label = data.pop("virtual_battery_log_label", "Virtual battery")
        virtual_battery_soc_unit_mode = (
            str(data.pop("virtual_battery_soc_unit_mode", "auto")).strip().lower() or "auto"
        )
        if virtual_battery_soc_unit_mode not in VALID_SOC_UNIT_MODES:
            virtual_battery_soc_unit_mode = "auto"
        session_merge_map_raw = data.pop("session_merge_map", {}) or {}
        session_merge_map: Dict[str, List[str]] = {}
        if isinstance(session_merge_map_raw, dict):
            for key, value in session_merge_map_raw.items():
                target = str(key).strip()
                if not target:
                    continue
                if isinstance(value, list):
                    sources = [str(item).strip() for item in value if str(item).strip()]
                else:
                    source = str(value).strip()
                    sources = [source] if source else []
                if sources:
                    session_merge_map[target] = sources
        unmanaged_session_groups_raw = data.pop("unmanaged_session_groups", {}) or {}
        unmanaged_session_groups: Dict[str, List[str]] = {}
        if isinstance(unmanaged_session_groups_raw, dict):
            for key, value in unmanaged_session_groups_raw.items():
                target = str(key).strip()
                if not target:
                    continue
                if isinstance(value, list):
                    sources = [str(item).strip() for item in value if str(item).strip()]
                else:
                    source = str(value).strip()
                    sources = [source] if source else []
                if sources:
                    unmanaged_session_groups[target] = sources
        exclusive_groups_raw = data.pop("exclusive_charger_groups", []) or []
        exclusive_charger_groups: List[List[str]] = []
        if isinstance(exclusive_groups_raw, list):
            for group in exclusive_groups_raw:
                if not isinstance(group, list):
                    continue
                ids = [str(item).strip() for item in group if str(item).strip()]
                if len(ids) >= 2:
                    exclusive_charger_groups.append(ids)
        exclusive_group_strategy = (
            str(data.pop("exclusive_group_strategy", "highest_power")).strip().lower()
            or "highest_power"
        )
        if exclusive_group_strategy != "highest_power":
            exclusive_group_strategy = "highest_power"
        cfg = cls(
            board_limit_scope=scope,
            max_board_kw=_safe_float(data.pop("max_board_kw", 0.0)),
            charger_limit_kw=_safe_float(data.pop("charger_limit_kw", 0.0)),
            chargers=dict(data.pop("chargers", {})),
            line_limits=dict(data.pop("line_limits", {})),
            control_interval_minutes=_safe_float(data.pop("control_interval_minutes", 0.25)),
            default_capacity_kwh=_safe_float(data.pop("default_capacity_kwh", 75.0)),
            default_departure_buffer_minutes=_safe_float(
                data.pop("default_departure_buffer_minutes", 60.0)
            ),
            flexible_urgency_threshold=_safe_float(data.pop("flexible_urgency_threshold", 0.7)),
            solar_generation_key=data.pop("solar_generation_key", "solar_generation"),
            min_connected_kw=_safe_float(data.pop("min_connected_kw", 1.6)),
            per_phase_headroom_kw=_safe_float(data.pop("per_phase_headroom_kw", 0.0)),
            vehicle_capacities=vehicle_capacities or {},
            flexible_ev_ids=flexible_ev_ids,
            allow_departure_fallback=bool(data.pop("allow_departure_fallback", False)),
            flexibility_fields=dict(flexibility_fields or DEFAULT_FLEX_FIELDS),
            inactive_power_threshold_kw=_safe_float(inactive_value, 0.0)
            if inactive_value is not None
            else 0.0,
            site_available_headroom_key=str(site_available_headroom_key).strip()
            if site_available_headroom_key is not None and str(site_available_headroom_key).strip()
            else None,
            site_available_headroom_fallback_kw=max(
                _safe_float(data.pop("site_available_headroom_fallback_kw", 0.0), 0.0),
                0.0,
            ),
            site_available_headroom_includes_pv=bool(
                data.pop("site_available_headroom_includes_pv", True)
            ),
            site_meter_import_key=str(site_meter_import_key).strip()
            if site_meter_import_key is not None and str(site_meter_import_key).strip()
            else None,
            site_meter_export_key=str(site_meter_export_key).strip()
            if site_meter_export_key is not None and str(site_meter_export_key).strip()
            else None,
            community_participation_enabled=bool(
                data.pop("community_participation_enabled", False)
            ),
            community_energy_in_key=str(community_energy_in_key).strip()
            if str(community_energy_in_key).strip()
            else "community.energy_in_total",
            community_energy_out_key=str(community_energy_out_key).strip()
            if str(community_energy_out_key).strip()
            else "community.energy_out_total",
            community_energy_deadband_kw=max(
                _safe_float(data.pop("community_energy_deadband_kw", 0.2), 0.2),
                0.0,
            ),
            community_deficit_weight=max(
                _safe_float(data.pop("community_deficit_weight", 1.0), 1.0),
                0.0,
            ),
            community_surplus_weight=max(
                _safe_float(data.pop("community_surplus_weight", 1.0), 1.0),
                0.0,
            ),
            community_price_signal_key=str(community_price_signal_key).strip()
            if str(community_price_signal_key).strip()
            else "community.price_signal",
            virtual_battery_action_name=str(virtual_battery_action_name).strip()
            if virtual_battery_action_name is not None and str(virtual_battery_action_name).strip()
            else None,
            virtual_battery_log_label=str(virtual_battery_log_label).strip()
            if str(virtual_battery_log_label).strip()
            else "Virtual battery",
            virtual_battery_nominal_power_kw=max(
                _safe_float(data.pop("virtual_battery_nominal_power_kw", 15.0), 15.0),
                0.0,
            ),
            virtual_battery_capacity_kwh=max(
                _safe_float(data.pop("virtual_battery_capacity_kwh", 20.0), 20.0),
                0.0,
            ),
            virtual_battery_capacity_min_kwh=max(
                _safe_float(data.pop("virtual_battery_capacity_min_kwh", 20.0), 20.0),
                0.0,
            ),
            virtual_battery_capacity_max_kwh=max(
                _safe_float(data.pop("virtual_battery_capacity_max_kwh", 20.0), 20.0),
                0.0,
            ),
            virtual_battery_charge_power_max_kw=max(
                _safe_float(data.pop("virtual_battery_charge_power_max_kw", 15.0), 15.0),
                0.0,
            ),
            virtual_battery_discharge_power_max_kw=max(
                _safe_float(data.pop("virtual_battery_discharge_power_max_kw", 15.0), 15.0),
                0.0,
            ),
            virtual_battery_soc_key=str(
                data.pop("virtual_battery_soc_key", "virtual_battery.soc")
            ),
            virtual_battery_soc_fallback_key=str(
                data.pop("virtual_battery_soc_fallback_key", "electrical_storage.soc")
            ),
            virtual_battery_soc_unit_mode=virtual_battery_soc_unit_mode,
            virtual_battery_setpoint_key=str(
                data.pop("virtual_battery_setpoint_key", "virtual_battery.setpoint_kw")
            ),
            virtual_battery_use_setpoint=bool(
                data.pop("virtual_battery_use_setpoint", False)
            ),
            virtual_battery_use_community_signals=bool(
                data.pop("virtual_battery_use_community_signals", True)
            ),
            virtual_battery_community_target_import_key=str(
                data.pop("virtual_battery_community_target_import_key", "community.target_net_import_kw")
            ),
            virtual_battery_community_current_import_key=str(
                data.pop("virtual_battery_community_current_import_key", "community.current_net_import_kw")
            ),
            virtual_battery_community_price_prefix=str(
                data.pop("virtual_battery_community_price_prefix", community_price_signal_key)
            ),
            virtual_battery_local_price_prefix=str(
                data.pop("virtual_battery_local_price_prefix", "energy_price")
            ),
            forecast_support_enabled=bool(data.pop("forecast_support_enabled", False)),
            forecast_consumption_prefix=str(
                data.pop(
                    "forecast_consumption_prefix",
                    "forecasts.ConsumptionForecastService.consumption_total",
                )
            ).strip()
            or "forecasts.ConsumptionForecastService.consumption_total",
            forecast_production_prefix=str(
                data.pop(
                    "forecast_production_prefix",
                    "forecasts.ProductionForecastService.production_total",
                )
            ).strip()
            or "forecasts.ProductionForecastService.production_total",
            forecast_window_hours=max(
                _safe_float(data.pop("forecast_window_hours", 2.0), 2.0),
                0.0,
            ),
            forecast_soc_bias_gain=max(
                _safe_float(data.pop("forecast_soc_bias_gain", 0.5), 0.5),
                0.0,
            ),
            forecast_soc_bias_max=_clamp(
                _safe_float(data.pop("forecast_soc_bias_max", 0.15), 0.15),
                0.0,
                1.0,
            ),
            forecast_dispatch_weight=max(
                _safe_float(data.pop("forecast_dispatch_weight", 0.25), 0.25),
                0.0,
            ),
            price_quantile_cheap=_clamp(
                _safe_float(data.pop("price_quantile_cheap", 0.35), 0.35),
                0.0,
                1.0,
            ),
            price_quantile_expensive=_clamp(
                _safe_float(data.pop("price_quantile_expensive", 0.70), 0.70),
                0.0,
                1.0,
            ),
            reserve_soc_cheap=_clamp(
                _safe_float(data.pop("reserve_soc_cheap", 0.35), 0.35),
                0.0,
                1.0,
            ),
            reserve_soc_neutral=_clamp(
                _safe_float(data.pop("reserve_soc_neutral", 0.30), 0.30),
                0.0,
                1.0,
            ),
            reserve_soc_expensive=_clamp(
                _safe_float(data.pop("reserve_soc_expensive", 0.25), 0.25),
                0.0,
                1.0,
            ),
            target_soc_cheap=_clamp(
                _safe_float(data.pop("target_soc_cheap", 0.85), 0.85),
                0.0,
                1.0,
            ),
            target_soc_neutral=_clamp(
                _safe_float(data.pop("target_soc_neutral", 0.70), 0.70),
                0.0,
                1.0,
            ),
            target_soc_expensive=_clamp(
                _safe_float(data.pop("target_soc_expensive", 0.60), 0.60),
                0.0,
                1.0,
            ),
            virtual_battery_soc_min=_clamp(
                _safe_float(data.pop("virtual_battery_soc_min", 0.1), 0.1),
                0.0,
                1.0,
            ),
            virtual_battery_soc_max=_clamp(
                _safe_float(data.pop("virtual_battery_soc_max", 1.0), 1.0),
                0.0,
                1.0,
            ),
            virtual_battery_operating_soc_min=_clamp(
                _safe_float(data.pop("virtual_battery_operating_soc_min", 0.20), 0.20),
                0.0,
                1.0,
            ),
            virtual_battery_operating_soc_max=_clamp(
                _safe_float(data.pop("virtual_battery_operating_soc_max", 0.85), 0.85),
                0.0,
                1.0,
            ),
            virtual_battery_soc_hysteresis=max(
                _safe_float(data.pop("virtual_battery_soc_hysteresis", 0.02), 0.02),
                0.0,
            ),
            virtual_battery_dispatch_deadband_kw=max(
                _safe_float(data.pop("virtual_battery_dispatch_deadband_kw", 0.5), 0.5),
                0.0,
            ),
            virtual_battery_community_weight=max(
                _safe_float(data.pop("virtual_battery_community_weight", 0.5), 0.5),
                0.0,
            ),
            virtual_battery_price_weight=max(
                _safe_float(data.pop("virtual_battery_price_weight", 0.35), 0.35),
                0.0,
            ),
            virtual_battery_soc_recovery_gain=max(
                _safe_float(data.pop("virtual_battery_soc_recovery_gain", 1.0), 1.0),
                0.0,
            ),
            virtual_battery_sign_flip_extra_kw=max(
                _safe_float(data.pop("virtual_battery_sign_flip_extra_kw", 0.3), 0.3),
                0.0,
            ),
            virtual_battery_block_community_discharge_when_price_unfavorable=bool(
                data.pop(
                    "virtual_battery_block_community_discharge_when_price_unfavorable",
                    True,
                )
            ),
            virtual_battery_export_price_factor=_clamp(
                _safe_float(data.pop("virtual_battery_export_price_factor", 0.8), 0.8),
                0.0,
                1.0,
            ),
            virtual_battery_degradation_penalty_eur_per_kwh=max(
                _safe_float(
                    data.pop("virtual_battery_degradation_penalty_eur_per_kwh", 0.01),
                    0.01,
                ),
                0.0,
            ),
            emit_unmanaged_group_summary=bool(data.pop("emit_unmanaged_group_summary", True)),
            virtual_battery_emit_policy_summary=bool(
                data.pop("virtual_battery_emit_policy_summary", True)
            ),
            virtual_battery_summary_before_chargers=bool(
                data.pop("virtual_battery_summary_before_chargers", False)
            ),
            session_merge_map=session_merge_map,
            emit_session_source_actions=bool(data.pop("emit_session_source_actions", False)),
            session_merge_power_key=str(data.pop("session_merge_power_key", "power") or "power"),
            session_merge_ev_key=str(data.pop("session_merge_ev_key", "electric_vehicle") or "electric_vehicle"),
            unmanaged_session_groups=unmanaged_session_groups,
            unmanaged_session_power_key=str(
                data.pop("unmanaged_session_power_key", "power") or "power"
            ),
            exclusive_charger_groups=exclusive_charger_groups,
            exclusive_group_strategy=exclusive_group_strategy,
        )
        if cfg.virtual_battery_soc_max < cfg.virtual_battery_soc_min:
            cfg.virtual_battery_soc_max = cfg.virtual_battery_soc_min
        cfg.virtual_battery_operating_soc_min = _clamp(
            cfg.virtual_battery_operating_soc_min,
            cfg.virtual_battery_soc_min,
            cfg.virtual_battery_soc_max,
        )
        cfg.virtual_battery_operating_soc_max = _clamp(
            cfg.virtual_battery_operating_soc_max,
            cfg.virtual_battery_operating_soc_min,
            cfg.virtual_battery_soc_max,
        )
        cfg.price_quantile_cheap = _clamp(cfg.price_quantile_cheap, 0.0, 1.0)
        cfg.price_quantile_expensive = _clamp(cfg.price_quantile_expensive, 0.0, 1.0)
        if cfg.price_quantile_expensive < cfg.price_quantile_cheap:
            cfg.price_quantile_expensive = cfg.price_quantile_cheap
        cfg.reserve_soc_cheap = _clamp(
            cfg.reserve_soc_cheap,
            cfg.virtual_battery_soc_min,
            cfg.virtual_battery_soc_max,
        )
        cfg.reserve_soc_neutral = _clamp(
            cfg.reserve_soc_neutral,
            cfg.virtual_battery_soc_min,
            cfg.virtual_battery_soc_max,
        )
        cfg.reserve_soc_expensive = _clamp(
            cfg.reserve_soc_expensive,
            cfg.virtual_battery_soc_min,
            cfg.virtual_battery_soc_max,
        )
        cfg.target_soc_cheap = _clamp(
            cfg.target_soc_cheap,
            cfg.reserve_soc_cheap,
            cfg.virtual_battery_soc_max,
        )
        cfg.target_soc_neutral = _clamp(
            cfg.target_soc_neutral,
            cfg.reserve_soc_neutral,
            cfg.virtual_battery_soc_max,
        )
        cfg.target_soc_expensive = _clamp(
            cfg.target_soc_expensive,
            cfg.reserve_soc_expensive,
            cfg.virtual_battery_soc_max,
        )
        max_hysteresis = max(
            (cfg.virtual_battery_operating_soc_max - cfg.virtual_battery_operating_soc_min) / 2.0,
            0.0,
        )
        cfg.virtual_battery_soc_hysteresis = min(cfg.virtual_battery_soc_hysteresis, max_hysteresis)
        if cfg.virtual_battery_capacity_max_kwh < cfg.virtual_battery_capacity_min_kwh:
            cfg.virtual_battery_capacity_max_kwh = cfg.virtual_battery_capacity_min_kwh
        if cfg.virtual_battery_charge_power_max_kw <= 0.0 and cfg.virtual_battery_nominal_power_kw > 0.0:
            cfg.virtual_battery_charge_power_max_kw = cfg.virtual_battery_nominal_power_kw
        if cfg.virtual_battery_discharge_power_max_kw <= 0.0 and cfg.virtual_battery_nominal_power_kw > 0.0:
            cfg.virtual_battery_discharge_power_max_kw = cfg.virtual_battery_nominal_power_kw
        if inactive_value is None:
            cfg.inactive_power_threshold_kw = max(cfg.min_connected_kw - 0.2, 0.0)
        return cfg

    def resolve_field(self, key: str, ev_id: str) -> str:
        template = self.flexibility_fields.get(key)
        return template.replace("{ev_id}", ev_id) if template else ""


@dataclass
class ChargerState:
    id: str
    min_kw: float
    max_kw: float
    line: Optional[str]
    phases: Optional[List[str]] = None
    n_phases: int = 1
    ev_id: str = ""
    connected: bool = False
    allow_flex: bool = True
    session_power: float = 0.0
    session_source_id: str = ""
    flexible: bool = False
    required_kw: float = 0.0
    priority: float = 0.0
    is_active_nonflex: bool = False
    flex_log: Dict[str, Any] = field(default_factory=dict)


def _bound_setpoints(
    cfg: IchargingRuntimeConfig | BreakerOnlyConfig,
    states: Dict[str, ChargerState],
    actions: Dict[str, float],
    floors: Dict[str, float],
    per_phase_limit: float,
    preferred: Optional[Dict[str, float]] = None,
) -> None:
    """Reserve every idle offer, then curtail connected offers before rounding down."""
    active = [cid for cid, st in states.items() if st.connected]
    minima = [preferred, floors] if preferred is not None else [floors]
    for cid, st in states.items():
        phases = st.phases or []
        if cfg.line_limits and (
            len(set(phases)) != st.n_phases or not set(phases).issubset(cfg.line_limits)
        ):
            raise ValueError(f"Missing or invalid phase assignment for {cid}")
        if not math.isfinite(actions[cid]) or not 0 <= floors[cid] <= st.max_kw:
            raise ValueError(f"Invalid allocation for {cid}")
        actions[cid] = _clamp(actions[cid], floors[cid], st.max_kw)

    for line, info in cfg.line_limits.items():
        configured = float(info.get("limit_kw", per_phase_limit))
        if not math.isfinite(configured) or configured < 0:
            raise ValueError(f"Invalid limit for {line}")
        limit = min(per_phase_limit, configured)
        ids = [cid for cid, st in states.items() if line in (st.phases or [])]
        for minimum in minima:
            total = math.fsum(actions[cid] / states[cid].n_phases for cid in ids)
            _reduce_actions_for_line(active, line, total - limit, actions, minimum, states)
        if math.fsum(actions[cid] / states[cid].n_phases for cid in ids) > limit + 1e-6:
            raise ValueError(f"Minimum charger allocations exceed {line} capacity")

    for minimum in minima:
        overflow = math.fsum(actions.values()) - cfg.max_board_kw
        _reduce_actions(active, overflow, actions, minimum)
    if math.fsum(actions.values()) > cfg.max_board_kw + 1e-6:
        raise ValueError("Minimum charger allocations exceed board capacity")


class IchargingBreakerRuntime:
    def __init__(self, config: IchargingRuntimeConfig):
        self.config = config
        self._last_virtual_battery_dispatch_kw = 0.0

    def _decision_interval_hours(self) -> float:
        return max(self.config.control_interval_minutes, MIN_CONTROL_INTERVAL_MINUTES) / 60.0

    def _capture_ev_flex_log(
        self,
        cfg: IchargingRuntimeConfig,
        payload: Dict[str, Any],
        state: ChargerState,
        now: datetime,
        min_minutes: float,
    ) -> None:
        if not state.connected or not state.ev_id:
            state.flex_log = {}
            return

        capacity_kwh = cfg.vehicle_capacities.get(state.ev_id, cfg.default_capacity_kwh)
        state.flex_log = _build_ev_flex_snapshot(
            payload,
            state.ev_id,
            soc_key=cfg.resolve_field("soc", state.ev_id),
            target_key=cfg.resolve_field("target_soc", state.ev_id),
            departure_key=cfg.resolve_field("departure_time", state.ev_id),
            capacity_kwh=capacity_kwh,
            now=now,
            min_minutes=min_minutes,
            allow_departure_fallback=cfg.allow_departure_fallback and state.allow_flex,
            default_departure_buffer_minutes=cfg.default_departure_buffer_minutes,
        )
        state.flex_log.update(
            {
                "charger_id": state.id,
                "connected": state.connected,
                "allow_flex": state.allow_flex,
                "min_kw": state.min_kw,
                "max_kw": state.max_kw,
                "session_power_kw": state.session_power,
            }
        )

    def _site_meter_component_kwh(
        self,
        payload: Dict[str, Any],
        meter_key: Optional[str],
        component: str,
    ) -> Optional[float]:
        """Read site meter import/export energy with support for legacy and per-phase schemas."""
        if not meter_key:
            return None

        key = str(meter_key).strip()
        if not key:
            return None

        candidates: List[str] = [key]
        if component == "energy_in":
            if key.endswith(".energy_in_total"):
                candidates.append(f"{key[:-len('energy_in_total')]}energy_in")
            elif key.endswith(".energy_in"):
                candidates.append(f"{key[:-len('energy_in')]}energy_in_total")
        elif component == "energy_out":
            if key.endswith(".energy_out_total"):
                candidates.append(f"{key[:-len('energy_out_total')]}energy_out")
            elif key.endswith(".energy_out"):
                candidates.append(f"{key[:-len('energy_out')]}energy_out_total")

        seen: Set[str] = set()
        ordered_candidates: List[str] = []
        for candidate in candidates:
            if candidate in seen:
                continue
            seen.add(candidate)
            ordered_candidates.append(candidate)

        for candidate in ordered_candidates:
            value = _maybe_float(payload.get(candidate))
            if value is not None:
                return max(value, 0.0)

        prefix = key
        for suffix in (
            ".energy_in_total",
            ".energy_in",
            ".energy_out_total",
            ".energy_out",
        ):
            if key.endswith(suffix):
                prefix = key[: -len(suffix)]
                break
        if prefix == key:
            prefix = key.rsplit(".", 1)[0] if "." in key else key

        phase_suffixes = (
            ("energy_in_l1", "energy_in_l2", "energy_in_l3")
            if component == "energy_in"
            else ("energy_out_l1", "energy_out_l2", "energy_out_l3")
        )
        phase_values: List[float] = []
        for suffix in phase_suffixes:
            value = _maybe_float(payload.get(f"{prefix}.{suffix}"))
            if value is None:
                continue
            phase_values.append(max(value, 0.0))
        if phase_values:
            return sum(phase_values)

        return 0.0

    def _site_meter_component_kw(
        self,
        payload: Dict[str, Any],
        meter_key: Optional[str],
        component: str,
    ) -> Optional[float]:
        energy_kwh = self._site_meter_component_kwh(payload, meter_key, component)
        if energy_kwh is None:
            return None
        interval_hours = self._decision_interval_hours()
        return energy_kwh / max(interval_hours, 1e-9)

    def _community_component_kw(self, payload: Dict[str, Any], key: str) -> Optional[float]:
        if not key:
            return None
        energy_kwh = _maybe_float(payload.get(key))
        if energy_kwh is None:
            return None
        interval_hours = self._decision_interval_hours()
        return max(energy_kwh, 0.0) / max(interval_hours, 1e-9)

    def _community_net_kw(self, payload: Dict[str, Any]) -> Optional[float]:
        cfg = self.config
        if not cfg.community_participation_enabled:
            return None

        import_kw = self._community_component_kw(payload, cfg.community_energy_in_key)
        export_kw = self._community_component_kw(payload, cfg.community_energy_out_key)
        if import_kw is None or export_kw is None:
            return None
        return import_kw - export_kw

    def _effective_session_state(self, payload: Dict[str, Any], charger_id: str) -> tuple[str, float, str]:
        cfg = self.config
        sources = cfg.session_merge_map.get(charger_id) or [charger_id]
        session_rows: List[tuple[str, str, float]] = []
        for source_id in sources:
            ev_key = f"charging_sessions.{source_id}.{cfg.session_merge_ev_key}"
            power_key = f"charging_sessions.{source_id}.{cfg.session_merge_power_key}"
            ev_id = _normalize_ev_id(payload.get(ev_key))
            power = max(_safe_float(payload.get(power_key), 0.0), 0.0)
            session_rows.append((source_id, ev_id, power))

        if not session_rows:
            return "", 0.0, ""

        with_ev = [row for row in session_rows if row[1]]
        if with_ev:
            chosen = max(with_ev, key=lambda row: row[2])
        else:
            chosen = max(session_rows, key=lambda row: row[2])
        return chosen[1], chosen[2], chosen[0]

    def _project_actions_to_session_sources(
        self,
        actions: Dict[str, float],
        states: Dict[str, ChargerState],
        payload: Dict[str, Any],
    ) -> Dict[str, float]:
        cfg = self.config
        projected = {key: float(value) for key, value in actions.items()}
        if not cfg.emit_session_source_actions:
            return projected

        for charger_id, sources in cfg.session_merge_map.items():
            if charger_id not in projected:
                continue
            source_ids = [sid for sid in sources if sid]
            if not source_ids:
                continue

            charger_kw = float(projected.pop(charger_id))
            state = states.get(charger_id)
            idle_floor_kw = max(state.min_kw if state else 0.0, 0.0)
            for source_id in source_ids:
                source_ev_key = f"charging_sessions.{source_id}.{cfg.session_merge_ev_key}"
                source_has_ev = bool(_normalize_ev_id(payload.get(source_ev_key)))
                projected[source_id] = 0.0 if source_has_ev else idle_floor_kw

            # Only pick a selected source when there is at least one connected EV.
            if state and state.connected:
                preferred_source = state.session_source_id or ""
                target_source = preferred_source if preferred_source in source_ids else source_ids[0]
                projected[target_source] = charger_kw

        return projected

    def _unmanaged_session_load_kw(self, payload: Dict[str, Any]) -> float:
        cfg = self.config
        if not cfg.unmanaged_session_groups:
            return 0.0

        total_kw = 0.0
        for source_ids in cfg.unmanaged_session_groups.values():
            group_peak = 0.0
            for source_id in source_ids:
                power_key = f"charging_sessions.{source_id}.{cfg.unmanaged_session_power_key}"
                power_kw = max(_safe_float(payload.get(power_key), 0.0), 0.0)
                group_peak = max(group_peak, power_kw)
            total_kw += group_peak
        return total_kw

    def _apply_exclusive_groups(self, states: Dict[str, ChargerState]) -> None:
        cfg = self.config
        if not cfg.exclusive_charger_groups:
            return

        log = get_logger()
        for group in cfg.exclusive_charger_groups:
            group_ids = [cid for cid in group if cid in states]
            if len(group_ids) < 2:
                continue

            connected_ids = [cid for cid in group_ids if states[cid].connected]
            if len(connected_ids) <= 1:
                continue

            ranked = sorted(
                connected_ids,
                key=lambda cid: (
                    -states[cid].session_power,
                    0 if states[cid].ev_id else 1,
                    group_ids.index(cid),
                ),
            )
            winner = ranked[0]
            for cid in connected_ids:
                if cid == winner:
                    continue
                st = states[cid]
                st.connected = False
                st.ev_id = ""
                st.flexible = False
                st.required_kw = 0.0
                st.priority = 0.0
                st.is_active_nonflex = False
                st.flex_log = {}

            log.warning(
                "rbc.exclusive_group_conflict",
                strategy="icharging_breaker",
                group=group_ids,
                winner=winner,
                connected_candidates=[
                    {"charger": cid, "power_kw": states[cid].session_power}
                    for cid in connected_ids
                ],
            )

    def allocate(self, payload: Dict[str, Any]) -> Dict[str, float]:
        cfg = self.config
        control_minutes = max(cfg.control_interval_minutes, MIN_CONTROL_INTERVAL_MINUTES)
        min_minutes = control_minutes
        solar_kw = max(0.0, _safe_float(payload.get(cfg.solar_generation_key), 0.0))
        unmanaged_load_kw = self._unmanaged_session_load_kw(payload)
        community_import_kw = self._community_component_kw(payload, cfg.community_energy_in_key)
        community_export_kw = self._community_component_kw(payload, cfg.community_energy_out_key)
        community_net_kw = self._community_net_kw(payload)
        community_flex_adjust_kw = 0.0
        if cfg.board_limit_scope == "charger_setpoints":
            physical_board_limit = cfg.max_board_kw
        elif cfg.site_available_headroom_key:
            headroom_raw = _maybe_float(payload.get(cfg.site_available_headroom_key))
            if headroom_raw is None or headroom_raw < 0.0:
                physical_board_limit = max(cfg.site_available_headroom_fallback_kw, 0.0)
                get_logger().warning(
                    "rbc.site_headroom_fallback",
                    strategy="icharging_breaker",
                    key=cfg.site_available_headroom_key,
                    fallback_kw=physical_board_limit,
                )
            else:
                physical_board_limit = headroom_raw
            if not cfg.site_available_headroom_includes_pv:
                physical_board_limit += solar_kw
        else:
            physical_board_limit = cfg.max_board_kw + solar_kw
            site_import = self._site_meter_component_kw(
                payload, cfg.site_meter_import_key, "energy_in"
            )
            site_export = self._site_meter_component_kw(
                payload, cfg.site_meter_export_key, "energy_out"
            )
            if site_export is None:
                site_export = 0.0
            if site_import is not None:
                net_import = max(site_import - site_export, 0.0)
                physical_board_limit -= net_import
            elif unmanaged_load_kw > 1e-6:
                physical_board_limit -= unmanaged_load_kw
        if community_net_kw is not None:
            deadband_kw = max(cfg.community_energy_deadband_kw, 0.0)
            if community_net_kw > deadband_kw:
                deficit_kw = community_net_kw - deadband_kw
                relief_kw = min(
                    deficit_kw * max(cfg.community_deficit_weight, 0.0),
                    max(cfg.max_board_kw, 0.0),
                )
                community_flex_adjust_kw = -relief_kw
            elif community_net_kw < -deadband_kw:
                surplus_kw = (-community_net_kw) - deadband_kw
                lift_kw = min(
                    surplus_kw * max(cfg.community_surplus_weight, 0.0),
                    max(cfg.max_board_kw, 0.0),
                )
                community_flex_adjust_kw = lift_kw
        effective_board_limit = max(physical_board_limit, 0.0)
        per_phase_limit = (
            effective_board_limit / max(len(cfg.line_limits), 1)
            if cfg.line_limits
            else effective_board_limit
        )
        if cfg.line_limits and cfg.per_phase_headroom_kw > 0.0:
            per_phase_limit = max(per_phase_limit - cfg.per_phase_headroom_kw, 0.0)

        line_map: Dict[str, str] = {}
        for line_name in cfg.line_limits.keys():
            for cid in _line_chargers(cfg, line_name):
                line_map[cid] = line_name

        actions: Dict[str, float] = {}
        min_levels: Dict[str, float] = {}
        max_levels: Dict[str, float] = {}
        states: Dict[str, ChargerState] = {}
        flexible_chargers: List[str] = []
        nonflex_by_line: Dict[str, List[str]] = {}
        community_priority_mode = cfg.community_participation_enabled

        now = self._current_timestamp(payload)
        flexible_whitelist = (
            {str(ev_id) for ev_id in cfg.flexible_ev_ids} if cfg.flexible_ev_ids else None
        )

        for charger_id, meta in cfg.chargers.items():
            phases = meta.get("phases")
            n_phases = max(len(phases), 1) if phases else 1
            base_min_kw = max(_safe_float(meta.get("min_kw", 0.0), 0.0), 0.0)
            max_kw = max(
                _safe_float(meta.get("max_kw", cfg.charger_limit_kw), cfg.charger_limit_kw), base_min_kw
            )
            line = meta.get("line") or line_map.get(charger_id)
            ev_id, session_power, session_source_id = self._effective_session_state(payload, charger_id)
            session_power = _clamp(session_power, 0.0, max_kw)
            connected = bool(ev_id)
            min_kw = max(base_min_kw, cfg.min_connected_kw * (max(n_phases, 1) if connected else 1))
            state = ChargerState(
                id=charger_id,
                min_kw=min_kw,
                max_kw=max_kw,
                line=line,
                phases=phases if phases else ([line] if line else None),
                n_phases=n_phases,
                ev_id=ev_id,
                connected=connected,
                allow_flex=bool(meta.get("allow_flex_when_ev", True)),
                session_power=session_power,
                session_source_id=session_source_id,
            )
            states[charger_id] = state
            min_levels[charger_id] = min_kw
            max_levels[charger_id] = max_kw
            actions[charger_id] = min_kw

        self._apply_exclusive_groups(states)

        for charger_id in cfg.chargers.keys():
            state = states[charger_id]
            min_levels[charger_id] = state.min_kw
            actions[charger_id] = state.min_kw

            if not state.connected:
                continue

            self._capture_ev_flex_log(cfg, payload, state, now, min_minutes)

            if state.allow_flex:
                if self._populate_flexible_state(
                    cfg,
                    payload,
                    state,
                    now,
                    control_minutes,
                    min_minutes,
                    flexible_whitelist,
                ):
                    if not community_priority_mode:
                        actions[charger_id] = state.required_kw
                    min_levels[charger_id] = state.min_kw
                    flexible_chargers.append(charger_id)
                    continue

            state.is_active_nonflex = state.connected
            if state.phases and state.is_active_nonflex:
                for ln in state.phases:
                    nonflex_by_line.setdefault(ln, []).append(charger_id)

        self._distribute_nonflex(
            cfg=cfg,
            states=states,
            nonflex_by_line=nonflex_by_line,
            actions=actions,
            limit_per_line=per_phase_limit,
            include_existing_line_loads=not community_priority_mode,
        )
        if community_priority_mode:
            self._allocate_flex_budget(
                cfg=cfg,
                states=states,
                actions=actions,
                flexible_chargers=flexible_chargers,
                limit_per_line=per_phase_limit,
                board_limit=effective_board_limit,
                community_flex_adjust_kw=community_flex_adjust_kw,
            )
        else:
            self._apply_solar_bonus(states, flexible_chargers, solar_kw, actions, max_levels)
        self._enforce_line_limits(
            cfg, states, actions, min_levels, flexible_chargers, per_phase_limit
        )

        board_total = sum(
            value for cid, value in actions.items() if states.get(cid) and states[cid].connected
        )
        if board_total - effective_board_limit > 1e-6:
            order = self._ordered_chargers(states, flexible_chargers)
            preferred_min_levels = self._preferred_flex_min_levels(states, min_levels)
            _reduce_actions(order, board_total - effective_board_limit, actions, preferred_min_levels)
            board_total = sum(
                value for cid, value in actions.items() if states.get(cid) and states[cid].connected
            )
            if board_total - effective_board_limit > 1e-6:
                _reduce_actions(order, board_total - effective_board_limit, actions, min_levels)
            self._enforce_line_limits(
                cfg, states, actions, min_levels, flexible_chargers, per_phase_limit
            )

        if cfg.board_limit_scope == "charger_setpoints":
            _bound_setpoints(
                cfg, states, actions, min_levels, per_phase_limit,
                self._preferred_flex_min_levels(states, min_levels),
            )

        flex_shortfalls = {
            cid: state.required_kw - actions.get(cid, 0.0)
            for cid in flexible_chargers
            if (state := states.get(cid)) is not None
            and state.required_kw - actions.get(cid, 0.0) > 1e-6
        }
        if flex_shortfalls:
            get_logger().warning(
                "rbc.flex_requirement_shortfall",
                strategy="icharging_breaker",
                affected=len(flex_shortfalls),
                max_shortfall_kw=round(max(flex_shortfalls.values()), 3),
            )

        quantized: Dict[str, float] = {}
        for cid, value in actions.items():
            if cid not in states:
                quantized[cid] = float(_round_down_one_decimal(value))
                continue
            q = _round_down_one_decimal(value)
            q = _clamp(q, min_levels.get(cid, 0.0), max_levels.get(cid, states[cid].max_kw))
            quantized[cid] = float(q)

        virtual_battery_diagnostics: Dict[str, Any] = {}
        if cfg.virtual_battery_action_name:
            virtual_battery_dispatch_kw, virtual_battery_diagnostics = self._virtual_battery_dispatch(
                cfg,
                payload,
                quantized,
                states,
                effective_board_limit,
                community_net_kw,
            )
            quantized[cfg.virtual_battery_action_name] = virtual_battery_dispatch_kw

        # Runtime summary for debugging
        external_actions = self._project_actions_to_session_sources(quantized, states, payload)

        try:
            log = get_logger()
            log_actions = quantized
            line_totals: Dict[str, float] = {}
            connected: Dict[str, str] = {}
            for cid, state in states.items():
                if state.connected:
                    connected[cid] = state.ev_id
                elif cfg.board_limit_scope != "charger_setpoints":
                    continue
                phases = state.phases or ([state.line] if state.line else [])
                phases = [p for p in phases if p]
                n_phases = max(len(phases), 1)
                per_phase = log_actions.get(cid, 0.0) / n_phases
                for phase in phases or ["unknown"]:
                    line_totals[phase] = line_totals.get(phase, 0.0) + per_phase
            line_totals = dict(sorted(line_totals.items()))
            connected_board_total = sum(log_actions.get(cid, 0.0) for cid in connected)
            commanded_board_total = sum(log_actions.get(cid, 0.0) for cid in cfg.chargers)
            flex_summary = {
                cid: {
                    "ev": states[cid].ev_id,
                    "flexible": states[cid].flexible,
                    "required_kw": (
                        _round_down_one_decimal(states[cid].required_kw)
                        if states[cid].flexible
                        else None
                    ),
                    "priority": round(states[cid].priority, 3) if states[cid].flexible else None,
                    "reason": states[cid].flex_log.get("reason"),
                    "soc": states[cid].flex_log.get("soc"),
                    "target_soc": states[cid].flex_log.get("target_soc"),
                    "arrival_time": states[cid].flex_log.get("arrival_time"),
                    "departure_time": states[cid].flex_log.get("departure_time"),
                    "effective_departure_time": states[cid].flex_log.get(
                        "effective_departure_time"
                    ),
                    "minutes_remaining": states[cid].flex_log.get("minutes_remaining"),
                    "energy_gap_kwh": states[cid].flex_log.get("energy_gap_kwh"),
                    "capacity_kwh": states[cid].flex_log.get("capacity_kwh"),
                    "arrival_soc": states[cid].flex_log.get("arrival_soc"),
                    "departure_soc": states[cid].flex_log.get("departure_soc"),
                    "mode": states[cid].flex_log.get("mode"),
                    "flex_charger": states[cid].flex_log.get("flex_charger"),
                    "departure_fallback_used": states[cid].flex_log.get(
                        "departure_fallback_used", False
                    ),
                    "missing_fields": states[cid].flex_log.get("missing_fields") or [],
                    "raw_flex_fields": states[cid].flex_log.get("raw_flex_fields") or {},
                }
                for cid, state in states.items()
                if state.connected
            }
            site_import_kwh = self._site_meter_component_kwh(
                payload, cfg.site_meter_import_key, "energy_in"
            )
            site_export_kwh = self._site_meter_component_kwh(
                payload, cfg.site_meter_export_key, "energy_out"
            )
            site_net_kwh = (
                max(site_import_kwh - (site_export_kwh or 0.0), 0.0)
                if site_import_kwh is not None
                else None
            )
            site_import_kw = self._site_meter_component_kw(
                payload, cfg.site_meter_import_key, "energy_in"
            )
            site_export_kw = self._site_meter_component_kw(
                payload, cfg.site_meter_export_key, "energy_out"
            )
            site_net_kw = (
                max(site_import_kw - (site_export_kw or 0.0), 0.0)
                if site_import_kw is not None
                else None
            )
            community_import_kwh = (
                _maybe_float(payload.get(cfg.community_energy_in_key))
                if cfg.community_participation_enabled
                else None
            )
            community_export_kwh = (
                _maybe_float(payload.get(cfg.community_energy_out_key))
                if cfg.community_participation_enabled
                else None
            )
            community_net_kwh = (
                max(community_import_kwh or 0.0, 0.0) - max(community_export_kwh or 0.0, 0.0)
                if community_import_kwh is not None and community_export_kwh is not None
                else None
            )
            virtual_battery_kw = (
                log_actions.get(cfg.virtual_battery_action_name, 0.0)
                if cfg.virtual_battery_action_name
                else None
            )
            virtual_battery_soc_raw: Optional[float] = None
            virtual_battery_soc_key_used: Optional[str] = None
            virtual_battery_soc: Optional[float] = None
            virtual_battery_price_regime = str(
                virtual_battery_diagnostics.get("price_regime", "-")
            )
            virtual_battery_soc_target = _maybe_float(
                virtual_battery_diagnostics.get("soc_target")
            )
            virtual_battery_soc_reserve_floor = _maybe_float(
                virtual_battery_diagnostics.get("reserve_floor_soc")
            )
            virtual_battery_soc_recovery_signal_kw = _maybe_float(
                virtual_battery_diagnostics.get("soc_recovery_signal_kw")
            )
            virtual_battery_community_signal_raw_kw = _maybe_float(
                virtual_battery_diagnostics.get("community_signal_raw_kw")
            )
            virtual_battery_community_signal_limited_kw = _maybe_float(
                virtual_battery_diagnostics.get("community_signal_limited_kw")
            )
            virtual_battery_community_signal_applied_kw = _maybe_float(
                virtual_battery_diagnostics.get("community_signal_applied_kw")
            )
            virtual_battery_community_discharge_blocked_by_price = bool(
                virtual_battery_diagnostics.get("community_discharge_blocked_by_price", False)
            )
            virtual_battery_price_now_eur_kwh = _maybe_float(
                virtual_battery_diagnostics.get("price_now_eur_kwh")
            )
            virtual_battery_future_avg_price_eur_kwh = _maybe_float(
                virtual_battery_diagnostics.get("future_avg_price_eur_kwh")
            )
            virtual_battery_forecast_signal_kw = _maybe_float(
                virtual_battery_diagnostics.get("forecast_signal_kw")
            )
            virtual_battery_forecast_window_net_energy_kwh = _maybe_float(
                virtual_battery_diagnostics.get("forecast_window_net_energy_kwh")
            )
            virtual_battery_forecast_window_avg_net_kw = _maybe_float(
                virtual_battery_diagnostics.get("forecast_window_avg_net_kw")
            )
            virtual_battery_forecast_imbalance_ratio = _maybe_float(
                virtual_battery_diagnostics.get("forecast_imbalance_ratio")
            )
            virtual_battery_forecast_issues = list(
                virtual_battery_diagnostics.get("forecast_issues") or []
            )
            virtual_battery_sign_flip_blocked = bool(
                virtual_battery_diagnostics.get("sign_flip_blocked", False)
            )
            if cfg.virtual_battery_action_name:
                virtual_battery_soc_raw = _maybe_float(payload.get(cfg.virtual_battery_soc_key))
                if virtual_battery_soc_raw is not None:
                    virtual_battery_soc_key_used = cfg.virtual_battery_soc_key
                else:
                    virtual_battery_soc_raw = _maybe_float(payload.get(cfg.virtual_battery_soc_fallback_key))
                    if virtual_battery_soc_raw is not None:
                        virtual_battery_soc_key_used = cfg.virtual_battery_soc_fallback_key
                if virtual_battery_soc_raw is not None:
                    virtual_battery_soc = _normalize_soc_value(
                        virtual_battery_soc_raw,
                        cfg.virtual_battery_soc_unit_mode,
                    )
            log.debug(
                "rbc.actions",
                strategy="icharging_breaker",
                actions=log_actions,
                output_actions=external_actions,
                connected=connected,
                flex=flex_summary,
                phase_totals=line_totals,
                board_limit_scope=cfg.board_limit_scope,
                board_total=(
                    commanded_board_total
                    if cfg.board_limit_scope == "charger_setpoints" else connected_board_total
                ),
                command_total=commanded_board_total,
                effective_board_limit_kw=effective_board_limit,
                physical_board_limit_kw=physical_board_limit,
                community_flex_adjust_kw=community_flex_adjust_kw,
                per_phase_limit_kw=per_phase_limit,
                solar_kw=solar_kw,
                unmanaged_load_kw=unmanaged_load_kw,
                site_meter_import_kwh=site_import_kwh,
                site_meter_export_kwh=site_export_kwh,
                site_meter_net_kwh=site_net_kwh,
                site_meter_net_kw=site_net_kw,
                community_meter_import_kwh=community_import_kwh,
                community_meter_export_kwh=community_export_kwh,
                community_meter_net_kwh=community_net_kwh,
                community_meter_net_kw=community_net_kw,
                virtual_battery_kw=virtual_battery_kw,
                virtual_battery_soc_raw=virtual_battery_soc_raw,
                virtual_battery_soc_norm=virtual_battery_soc,
                virtual_battery_soc_key=virtual_battery_soc_key_used,
                virtual_battery_price_regime=virtual_battery_price_regime,
                virtual_battery_price_now_eur_kwh=virtual_battery_price_now_eur_kwh,
                virtual_battery_future_avg_price_eur_kwh=virtual_battery_future_avg_price_eur_kwh,
                virtual_battery_soc_target=virtual_battery_soc_target,
                virtual_battery_soc_reserve_floor=virtual_battery_soc_reserve_floor,
                virtual_battery_soc_recovery_signal_kw=virtual_battery_soc_recovery_signal_kw,
                virtual_battery_community_signal_raw_kw=virtual_battery_community_signal_raw_kw,
                virtual_battery_community_signal_limited_kw=virtual_battery_community_signal_limited_kw,
                virtual_battery_community_discharge_blocked_by_price=(
                    virtual_battery_community_discharge_blocked_by_price
                ),
                virtual_battery_forecast_signal_kw=virtual_battery_forecast_signal_kw,
                virtual_battery_forecast_window_net_energy_kwh=virtual_battery_forecast_window_net_energy_kwh,
                virtual_battery_forecast_window_avg_net_kw=virtual_battery_forecast_window_avg_net_kw,
                virtual_battery_forecast_imbalance_ratio=virtual_battery_forecast_imbalance_ratio,
                virtual_battery_forecast_issues=virtual_battery_forecast_issues,
                virtual_battery_sign_flip_blocked=virtual_battery_sign_flip_blocked,
            )

            def fmt_kw(value: float) -> str:
                return f"{_round_down_one_decimal(value):.1f}"

            def fmt_optional_kw(value: Optional[float]) -> str:
                return "-" if value is None else fmt_kw(value)

            def fmt_meter(energy_kwh: Optional[float], power_kw: Optional[float]) -> str:
                if energy_kwh is None or power_kw is None:
                    return "-"
                return f"{energy_kwh:.4f} kWh ({power_kw:.2f} kW)"

            def fmt_optional_pct(value: Optional[float]) -> str:
                if value is None:
                    return "-"
                return f"{value * 100.0:.1f}%"

            def fmt_optional_num(value: Optional[float]) -> str:
                if value is None:
                    return "-"
                return f"{value:.4f}"

            def fmt_optional_minutes(value: Optional[float]) -> str:
                if value is None:
                    return "-"
                return f"{value:.1f}"

            def fmt_optional_text(value: Any) -> str:
                text = _clean_text(value)
                return text or "-"

            line_chargers: Dict[str, List[str]] = {}
            for cid in cfg.chargers:
                state = states.get(cid)
                if not state:
                    continue
                phases = state.phases or ([state.line] if state.line else [])
                phases = [p for p in phases if p]
                if not phases:
                    phases = ["unknown"]
                for phase in phases:
                    line_chargers.setdefault(phase, []).append(cid)

            ordered_lines = list(cfg.line_limits.keys())
            for phase in line_chargers:
                if phase not in ordered_lines:
                    ordered_lines.append(phase)

            input_line = (
                f"Inputs: solar={fmt_kw(solar_kw)} kW unmanaged={fmt_kw(unmanaged_load_kw)} kW"
            )
            if site_import_kw is not None:
                input_line += (
                    f" meter_in={fmt_meter(site_import_kwh, site_import_kw)}"
                    f" meter_out={fmt_meter(site_export_kwh, site_export_kw)}"
                    f" meter_net={fmt_meter(site_net_kwh, site_net_kw)}"
                )
            if community_import_kw is not None and community_export_kw is not None:
                input_line += (
                    f" community_in={fmt_meter(community_import_kwh, community_import_kw)}"
                    f" community_out={fmt_meter(community_export_kwh, community_export_kw)}"
                    f" community_net={fmt_meter(community_net_kwh, community_net_kw)}"
                )

            summary_lines = [
                "Strategy: icharging_breaker",
                input_line,
                (
                    f"Limits: board_effective={fmt_kw(effective_board_limit)} kW"
                    f" community_flex_bias={fmt_kw(community_flex_adjust_kw)} kW"
                    f" per_line_effective={fmt_kw(per_phase_limit)} kW"
                ),
                (
                    f"Dispatch: connected_total={fmt_kw(connected_board_total)} kW"
                    f" commanded_total={fmt_kw(commanded_board_total)} kW"
                ),
            ]
            if (
                cfg.emit_unmanaged_group_summary
                and cfg.unmanaged_session_groups
            ):
                summary_lines.append(
                    f"Unmanaged groups: count={len(cfg.unmanaged_session_groups)} measured_peak_sum={fmt_kw(unmanaged_load_kw)} kW"
                )

            def append_virtual_battery_summary() -> None:
                if not cfg.virtual_battery_action_name:
                    return
                summary_lines.append(
                    (
                        f"{cfg.virtual_battery_log_label} ({cfg.virtual_battery_action_name}):"
                        f" action={fmt_optional_kw(virtual_battery_kw)} kW"
                        f" soc_raw={fmt_optional_num(virtual_battery_soc_raw)}"
                        f" soc_key={virtual_battery_soc_key_used or '-'}"
                        f" soc={fmt_optional_pct(virtual_battery_soc)}"
                        f" soc_unit_mode={cfg.virtual_battery_soc_unit_mode}"
                        f" charge_cap={fmt_kw(cfg.virtual_battery_charge_power_max_kw)} kW"
                        f" discharge_cap={fmt_kw(cfg.virtual_battery_discharge_power_max_kw)} kW"
                    )
                )
                if not cfg.virtual_battery_emit_policy_summary:
                    return
                summary_lines.append(
                    (
                        f"{cfg.virtual_battery_log_label} policy:"
                        f" price_regime={virtual_battery_price_regime}"
                        f" price_now={fmt_optional_num(virtual_battery_price_now_eur_kwh)}"
                        f" avg_24h={fmt_optional_num(virtual_battery_future_avg_price_eur_kwh)}"
                        f" reserve_floor_soc={fmt_optional_pct(virtual_battery_soc_reserve_floor)}"
                        f" soc_target={fmt_optional_pct(virtual_battery_soc_target)}"
                        f" soc_recovery_signal_kw={fmt_optional_kw(virtual_battery_soc_recovery_signal_kw)}"
                        f" community_signal_raw_kw={fmt_optional_kw(virtual_battery_community_signal_raw_kw)}"
                        f" community_signal_limited_kw={fmt_optional_kw(virtual_battery_community_signal_limited_kw)}"
                        f" community_signal_applied_kw={fmt_optional_kw(virtual_battery_community_signal_applied_kw)}"
                        f" community_discharge_blocked_by_price={'yes' if virtual_battery_community_discharge_blocked_by_price else 'no'}"
                        f" forecast_signal_kw={fmt_optional_kw(virtual_battery_forecast_signal_kw)}"
                        f" forecast_window_net_kwh={fmt_optional_num(virtual_battery_forecast_window_net_energy_kwh)}"
                        f" forecast_window_avg_kw={fmt_optional_kw(virtual_battery_forecast_window_avg_net_kw)}"
                        f" forecast_imbalance_ratio={fmt_optional_num(virtual_battery_forecast_imbalance_ratio)}"
                        f" sign_flip_blocked={'yes' if virtual_battery_sign_flip_blocked else 'no'}"
                    )
                )
                if virtual_battery_forecast_issues:
                    summary_lines.append(
                        f"{cfg.virtual_battery_log_label} forecast issues: {', '.join(virtual_battery_forecast_issues)}"
                    )

            if cfg.virtual_battery_summary_before_chargers:
                append_virtual_battery_summary()

            for phase in ordered_lines:
                if phase not in line_chargers:
                    continue
                phase_total = line_totals.get(phase, 0.0)
                manifest_limit = _maybe_float((cfg.line_limits.get(phase) or {}).get("limit_kw"))
                phase_line = (
                    f"{phase} - total={fmt_kw(phase_total)} kW"
                    f" runtime_limit={fmt_kw(per_phase_limit)} kW"
                )
                if manifest_limit is not None:
                    phase_line += f" manifest_limit={fmt_kw(manifest_limit)} kW"
                summary_lines.append(phase_line)
                for cid in line_chargers[phase]:
                    state = states[cid]
                    ev = state.ev_id or "-"
                    connected_flag = "yes" if state.connected else "no"
                    action_kw = log_actions.get(cid, 0.0)
                    action_text = fmt_kw(action_kw)
                    if state.n_phases > 1:
                        per_phase = action_kw / max(state.n_phases, 1)
                        action_text = f"{action_text} ({fmt_kw(per_phase)}/phase)"
                    if state.flexible:
                        arrival_soc = fmt_optional_pct((state.flex_log or {}).get("arrival_soc"))
                        mins_to_departure = fmt_optional_minutes(
                            (state.flex_log or {}).get("minutes_remaining")
                        )
                        energy_gap_kwh = fmt_optional_num((state.flex_log or {}).get("energy_gap_kwh"))
                        capacity_kwh = fmt_optional_num((state.flex_log or {}).get("capacity_kwh"))
                        req_soc_departure = fmt_optional_pct((state.flex_log or {}).get("target_soc"))
                        departure = fmt_optional_text((state.flex_log or {}).get("departure_time"))
                        soc_text = fmt_optional_pct((state.flex_log or {}).get("soc"))
                        flex_text = (
                            f"flex=yes req={fmt_kw(state.required_kw)}"
                            f" prio={state.priority:.2f}"
                            f" soc={soc_text}"
                            f" req_soc_at_departure={req_soc_departure}"
                            f" departure={departure}"
                            f" arrival_soc={arrival_soc}"
                            f" mins_to_departure={mins_to_departure}"
                            f" energy_gap_kwh={energy_gap_kwh}"
                            f" capacity_kwh={capacity_kwh}"
                        )
                    else:
                        flex_text = "flex=no"
                    summary_lines.append(
                        (
                            f"  {cid} - ev={ev} connected={connected_flag}"
                            f" action={action_text} min={fmt_kw(state.min_kw)} max={fmt_kw(state.max_kw)} {flex_text}"
                        )
                    )

            if not cfg.virtual_battery_summary_before_chargers:
                append_virtual_battery_summary()

            if cfg.emit_session_source_actions and cfg.session_merge_map:
                summary_lines.append("Session source actions:")
                for charger_id, source_ids in cfg.session_merge_map.items():
                    ids = [sid for sid in source_ids if sid]
                    if not ids:
                        continue
                    state = states.get(charger_id)
                    chosen_source = (state.session_source_id if state and state.connected else "") or "-"
                    source_parts = []
                    for sid in ids:
                        source_ev_key = f"charging_sessions.{sid}.{cfg.session_merge_ev_key}"
                        source_ev = _normalize_ev_id(payload.get(source_ev_key))
                        source_action = fmt_kw(external_actions.get(sid, 0.0))
                        if sid == chosen_source and chosen_source != "-":
                            role = "selected"
                        elif source_ev:
                            role = "not_selected"
                        else:
                            role = "idle_min_no_count"
                        source_parts.append(
                            f"{sid}={source_action} kW ev={source_ev or '-'} role={role}"
                        )
                    summary_lines.append(
                        f"  {charger_id} (selected_source={chosen_source}) -> " + ", ".join(source_parts)
                    )

            log.info("rbc.summary\n{}\n", "\n".join(summary_lines))
        except Exception:
            get_logger().exception("rbc.action_logging_failed")

        return external_actions

    def _extract_price_series(self, payload: Dict[str, Any], prefix: str) -> List[float]:
        prefixes = [prefix]
        nested_prefix = f"energy_tariffs.OMIE.{prefix}"
        if prefix and not prefix.startswith("energy_tariffs.") and nested_prefix not in prefixes:
            prefixes.append(nested_prefix)

        for candidate in prefixes:
            values: List[tuple[int, float]] = []
            values_prefix = f"{candidate}.values["
            for key, raw in payload.items():
                if not key.startswith(values_prefix):
                    continue
                idx_text = key[len(values_prefix) : -1] if key.endswith("]") else ""
                if not idx_text.isdigit():
                    continue
                value = _maybe_float(raw)
                if value is None:
                    continue
                values.append((int(idx_text), value))
            if values:
                return [value for _, value in sorted(values, key=lambda pair: pair[0])]

            scalar = _maybe_float(payload.get(candidate))
            if scalar is not None:
                return [scalar]

            current = _maybe_float(payload.get(f"{candidate}.current"))
            if current is not None:
                return [current]
        return []

    def _quantile(self, values: List[float], q: float) -> float:
        if not values:
            return 0.0
        ordered = sorted(values)
        if len(ordered) == 1:
            return ordered[0]
        quantile = _clamp(q, 0.0, 1.0)
        position = quantile * (len(ordered) - 1)
        lower = int(math.floor(position))
        upper = int(math.ceil(position))
        if lower == upper:
            return ordered[lower]
        alpha = position - lower
        return ordered[lower] + alpha * (ordered[upper] - ordered[lower])

    def _virtual_battery_price_regime(
        self,
        cfg: IchargingRuntimeConfig,
        payload: Dict[str, Any],
    ) -> str:
        series = self._extract_price_series(payload, cfg.virtual_battery_local_price_prefix)
        if not series:
            series = self._extract_price_series(payload, cfg.virtual_battery_community_price_prefix)
        if not series:
            return "neutral"

        current = series[0]
        cheap_threshold = self._quantile(series, cfg.price_quantile_cheap)
        expensive_threshold = self._quantile(series, cfg.price_quantile_expensive)
        if current <= cheap_threshold + 1e-9:
            return "cheap"
        if current >= expensive_threshold - 1e-9:
            return "expensive"
        return "neutral"

    def _virtual_battery_soc_profile(
        self,
        cfg: IchargingRuntimeConfig,
        price_regime: str,
    ) -> tuple[float, float]:
        if price_regime == "cheap":
            reserve_floor_soc = cfg.reserve_soc_cheap
            soc_target = cfg.target_soc_cheap
        elif price_regime == "expensive":
            reserve_floor_soc = cfg.reserve_soc_expensive
            soc_target = cfg.target_soc_expensive
        else:
            reserve_floor_soc = cfg.reserve_soc_neutral
            soc_target = cfg.target_soc_neutral

        reserve_floor_soc = _clamp(
            reserve_floor_soc,
            cfg.virtual_battery_soc_min,
            cfg.virtual_battery_soc_max,
        )
        soc_target = _clamp(soc_target, reserve_floor_soc, cfg.virtual_battery_soc_max)
        return reserve_floor_soc, soc_target

    def _virtual_battery_forecast_guidance(
        self,
        cfg: IchargingRuntimeConfig,
        payload: Dict[str, Any],
        *,
        soc: float,
        capacity_kwh: float,
        charge_limit_kw: float,
        discharge_limit_kw: float,
        reserve_floor_soc: float,
        soc_target: float,
    ) -> tuple[ForecastSocGuidance | None, List[str]]:
        if not cfg.forecast_support_enabled:
            return None, []

        read_result = read_site_forecasts(
            payload,
            consumption_prefix=cfg.forecast_consumption_prefix,
            production_prefix=cfg.forecast_production_prefix,
        )
        if read_result.snapshot is None:
            return None, list(read_result.issues)

        guidance = build_forecast_soc_guidance(
            read_result.snapshot,
            window_hours=cfg.forecast_window_hours,
            capacity_kwh=capacity_kwh,
            current_soc=soc,
            base_reserve_soc=reserve_floor_soc,
            base_target_soc=soc_target,
            soc_min=cfg.virtual_battery_soc_min,
            soc_max=cfg.virtual_battery_soc_max,
            charge_limit_kw=charge_limit_kw,
            discharge_limit_kw=discharge_limit_kw,
            soc_bias_gain=cfg.forecast_soc_bias_gain,
            soc_bias_max=cfg.forecast_soc_bias_max,
            dispatch_weight=cfg.forecast_dispatch_weight,
        )
        return guidance, list(read_result.issues)

    def _price_based_virtual_battery_dispatch(
        self,
        cfg: IchargingRuntimeConfig,
        payload: Dict[str, Any],
        charge_limit_kw: float,
        discharge_limit_kw: float,
    ) -> float:
        if charge_limit_kw <= 1e-6 and discharge_limit_kw <= 1e-6:
            return 0.0

        price_snapshot = self._virtual_battery_price_snapshot(cfg, payload)
        if price_snapshot is None:
            return 0.0

        current, future_avg = price_snapshot
        delta = future_avg - current
        threshold = max(abs(current) * 0.05, 0.01)
        if delta > threshold:
            return charge_limit_kw
        if delta < -threshold:
            return -discharge_limit_kw
        return 0.0

    def _virtual_battery_price_snapshot(
        self,
        cfg: IchargingRuntimeConfig,
        payload: Dict[str, Any],
    ) -> tuple[float, float] | None:
        series: List[float] = []
        if cfg.virtual_battery_use_community_signals:
            series = self._extract_price_series(payload, cfg.virtual_battery_community_price_prefix)
        if not series:
            series = self._extract_price_series(payload, cfg.virtual_battery_local_price_prefix)
        if not series:
            return None

        current = series[0]
        if len(series) > 1:
            horizon = series[1 : min(len(series), 25)]
            future_avg = sum(horizon) / max(len(horizon), 1)
        else:
            future_avg = current
        return float(current), float(future_avg)

    def _virtual_battery_dispatch(
        self,
        cfg: IchargingRuntimeConfig,
        payload: Dict[str, Any],
        charger_actions: Dict[str, float],
        states: Dict[str, ChargerState],
        effective_board_limit: float,
        community_net_kw: Optional[float],
    ) -> tuple[float, Dict[str, Any]]:
        charge_cap_kw = max(cfg.virtual_battery_charge_power_max_kw, 0.0)
        discharge_cap_kw = max(cfg.virtual_battery_discharge_power_max_kw, 0.0)
        if charge_cap_kw <= 1e-6 and discharge_cap_kw <= 1e-6:
            return 0.0, {}

        soc = _maybe_float(payload.get(cfg.virtual_battery_soc_key))
        if soc is None:
            soc = _maybe_float(payload.get(cfg.virtual_battery_soc_fallback_key))
        if soc is None:
            soc = 0.5
        soc = _normalize_soc_value(soc, cfg.virtual_battery_soc_unit_mode)

        capacity_kwh = _clamp(
            cfg.virtual_battery_capacity_kwh,
            cfg.virtual_battery_capacity_min_kwh,
            cfg.virtual_battery_capacity_max_kwh,
        )
        if capacity_kwh <= 1e-6:
            return 0.0, {}

        dt_hours = max(cfg.control_interval_minutes, MIN_CONTROL_INTERVAL_MINUTES) / 60.0
        charge_soc_cap = max((cfg.virtual_battery_soc_max - soc) * capacity_kwh / dt_hours, 0.0)
        discharge_soc_cap = max((soc - cfg.virtual_battery_soc_min) * capacity_kwh / dt_hours, 0.0)
        charge_limit_kw = min(charge_cap_kw, charge_soc_cap)
        discharge_limit_kw = min(discharge_cap_kw, discharge_soc_cap)

        board_total_kw = sum(
            charger_actions.get(cid, 0.0)
            for cid, state in states.items()
            if state.connected
        )
        board_headroom_kw = max(effective_board_limit - board_total_kw, 0.0)
        charge_limit_kw = min(charge_limit_kw, board_headroom_kw)

        non_shiftable_load_kw = _safe_float(payload.get("non_shiftable_load"), 0.0)
        solar_kw = max(0.0, _safe_float(payload.get(cfg.solar_generation_key), 0.0))
        modeled_local_net_kw = non_shiftable_load_kw + board_total_kw - solar_kw

        site_import = self._site_meter_component_kw(
            payload, cfg.site_meter_import_key, "energy_in"
        )
        site_export = self._site_meter_component_kw(
            payload, cfg.site_meter_export_key, "energy_out"
        )
        if site_export is None:
            site_export = 0.0
        candidate_nets_kw = [modeled_local_net_kw]
        if site_import is not None:
            # Project PCC meter net import to post-control setpoints so unmanaged loads
            # at the site are reflected in local battery policy.
            meter_net_import_kw = site_import - site_export
            controlled_now_kw = sum(
                state.session_power
                for state in states.values()
                if state.connected
            )
            meter_projected_net_kw = meter_net_import_kw + (board_total_kw - controlled_now_kw)
            candidate_nets_kw.append(meter_projected_net_kw)

        target_dispatch_kw: Optional[float] = None
        if cfg.virtual_battery_use_community_signals:
            target_import = _maybe_float(payload.get(cfg.virtual_battery_community_target_import_key))
            current_import = _maybe_float(payload.get(cfg.virtual_battery_community_current_import_key))
            if target_import is not None and current_import is not None:
                target_dispatch_kw = _clamp(
                    -(current_import - target_import),
                    -discharge_limit_kw,
                    charge_limit_kw,
                )

        price_dispatch_kw = self._price_based_virtual_battery_dispatch(
            cfg,
            payload,
            charge_limit_kw,
            discharge_limit_kw,
        )
        price_snapshot = self._virtual_battery_price_snapshot(cfg, payload)
        current_price = price_snapshot[0] if price_snapshot is not None else None
        future_avg_price = price_snapshot[1] if price_snapshot is not None else None

        setpoint_dispatch_kw: Optional[float] = None
        if cfg.virtual_battery_use_setpoint:
            setpoint_kw = _maybe_float(payload.get(cfg.virtual_battery_setpoint_key))
            if setpoint_kw is not None:
                setpoint_dispatch_kw = setpoint_kw

        price_regime = self._virtual_battery_price_regime(cfg, payload)
        reserve_floor_soc, soc_target = self._virtual_battery_soc_profile(cfg, price_regime)
        forecast_guidance, forecast_issues = self._virtual_battery_forecast_guidance(
            cfg,
            payload,
            soc=soc,
            capacity_kwh=capacity_kwh,
            charge_limit_kw=charge_limit_kw,
            discharge_limit_kw=discharge_limit_kw,
            reserve_floor_soc=reserve_floor_soc,
            soc_target=soc_target,
        )
        forecast_signal_kw = 0.0
        if forecast_guidance is not None:
            reserve_floor_soc = forecast_guidance.reserve_floor_soc
            soc_target = forecast_guidance.target_soc
            forecast_signal_kw = forecast_guidance.target_kw

        # Blended policy:
        # 1) local balancing (site import/export relief),
        # 2) community support,
        # 3) price signal,
        # 4) forecast bias,
        # 5) SOC target recovery.
        surplus_kw = max((-net for net in candidate_nets_kw if net < -1e-6), default=0.0)
        import_kw = max((net for net in candidate_nets_kw if net > 1e-6), default=0.0)
        if surplus_kw > 1e-6:
            local_signal_kw = min(charge_limit_kw, surplus_kw)
        elif import_kw > 1e-6:
            local_signal_kw = -min(discharge_limit_kw, import_kw)
        else:
            local_signal_kw = 0.0

        soc_recovery_signal_kw = 0.0
        if charge_limit_kw > 1e-6 and soc < soc_target - 1e-9:
            soc_gap = max(soc_target - soc, 0.0)
            soc_reference = max(soc_target - cfg.virtual_battery_soc_min, 1e-6)
            soc_gap_ratio = _clamp(soc_gap / soc_reference, 0.0, 1.0)
            soc_recovery_signal_kw = min(
                charge_limit_kw,
                max(cfg.virtual_battery_soc_recovery_gain, 0.0) * charge_limit_kw * soc_gap_ratio,
            )

        community_signal_raw_kw = 0.0
        community_signal_limited_kw = 0.0
        community_discharge_blocked_by_price = False
        if cfg.community_participation_enabled:
            if target_dispatch_kw is not None:
                community_signal_raw_kw = target_dispatch_kw
            elif community_net_kw is not None:
                deadband_kw = max(cfg.community_energy_deadband_kw, 0.0)
                if community_net_kw > deadband_kw:
                    deficit_kw = community_net_kw - deadband_kw
                    community_signal_raw_kw = -min(
                        discharge_limit_kw,
                        deficit_kw * max(cfg.community_deficit_weight, 0.0),
                    )
                elif community_net_kw < -deadband_kw:
                    community_surplus_kw = (-community_net_kw) - deadband_kw
                    community_signal_raw_kw = min(
                        charge_limit_kw,
                        community_surplus_kw * max(cfg.community_surplus_weight, 0.0),
                    )

        if community_signal_raw_kw < -1e-9:
            reserve_discharge_room_kwh = max(soc - reserve_floor_soc, 0.0) * capacity_kwh
            reserve_discharge_limit_kw = reserve_discharge_room_kwh / max(dt_hours, 1e-9)
            allowed_discharge_kw = min(discharge_limit_kw, max(reserve_discharge_limit_kw, 0.0))
            community_signal_limited_kw = -min(abs(community_signal_raw_kw), allowed_discharge_kw)
        elif community_signal_raw_kw > 1e-9:
            reserve_charge_room_kwh = max(soc_target - soc, 0.0) * capacity_kwh
            reserve_charge_limit_kw = reserve_charge_room_kwh / max(dt_hours, 1e-9)
            allowed_charge_kw = min(charge_limit_kw, max(reserve_charge_limit_kw, 0.0))
            community_signal_limited_kw = min(community_signal_raw_kw, allowed_charge_kw)

        operating_soc_min = _clamp(
            cfg.virtual_battery_operating_soc_min,
            cfg.virtual_battery_soc_min,
            cfg.virtual_battery_soc_max,
        )
        operating_soc_max = _clamp(
            cfg.virtual_battery_operating_soc_max,
            operating_soc_min,
            cfg.virtual_battery_soc_max,
        )
        hysteresis_soc = min(
            max(cfg.virtual_battery_soc_hysteresis, 0.0),
            max((operating_soc_max - operating_soc_min) / 2.0, 0.0),
        )
        if community_signal_limited_kw < 0.0 and soc < operating_soc_min:
            community_signal_limited_kw = 0.0
        elif community_signal_limited_kw > 0.0 and soc > operating_soc_max:
            community_signal_limited_kw = 0.0
        if (
            community_signal_limited_kw < -1e-9
            and cfg.virtual_battery_block_community_discharge_when_price_unfavorable
            and current_price is not None
            and future_avg_price is not None
        ):
            discharge_value_now = current_price
            if import_kw <= 1e-9:
                discharge_value_now = current_price * cfg.virtual_battery_export_price_factor
            if (
                discharge_value_now - future_avg_price
                <= cfg.virtual_battery_degradation_penalty_eur_per_kwh + 1e-9
            ):
                community_signal_limited_kw = 0.0
                community_discharge_blocked_by_price = True

        deadband_kw = max(cfg.virtual_battery_dispatch_deadband_kw, 0.0)
        community_signal_applied_kw = cfg.virtual_battery_community_weight * community_signal_limited_kw
        if abs(community_signal_applied_kw) < deadband_kw:
            community_signal_applied_kw = 0.0

        charge_soft_limit_kw = charge_limit_kw
        discharge_soft_limit_kw = discharge_limit_kw
        if soc <= operating_soc_min + 1e-9:
            discharge_soft_limit_kw = 0.0
        elif hysteresis_soc > 1e-9 and soc < operating_soc_min + hysteresis_soc:
            discharge_soft_limit_kw *= _clamp(
                (soc - operating_soc_min) / hysteresis_soc,
                0.0,
                1.0,
            )
        if soc >= operating_soc_max - 1e-9:
            charge_soft_limit_kw = 0.0
        elif hysteresis_soc > 1e-9 and soc > operating_soc_max - hysteresis_soc:
            charge_soft_limit_kw *= _clamp(
                (operating_soc_max - soc) / hysteresis_soc,
                0.0,
                1.0,
            )

        if setpoint_dispatch_kw is not None:
            raw_dispatch_kw = setpoint_dispatch_kw
        else:
            raw_dispatch_kw = (
                local_signal_kw
                + community_signal_applied_kw
                + (cfg.virtual_battery_price_weight * price_dispatch_kw)
                + forecast_signal_kw
                + soc_recovery_signal_kw
            )

        dispatch_kw = _clamp(raw_dispatch_kw, -discharge_soft_limit_kw, charge_soft_limit_kw)

        sign_flip_blocked = False
        if abs(dispatch_kw) < deadband_kw:
            dispatch_kw = 0.0
        else:
            last_dispatch_kw = self._last_virtual_battery_dispatch_kw
            flip_threshold_kw = deadband_kw + max(cfg.virtual_battery_sign_flip_extra_kw, 0.0)
            if (
                last_dispatch_kw * dispatch_kw < -1e-9
                and abs(dispatch_kw) < flip_threshold_kw
            ):
                dispatch_kw = 0.0
                sign_flip_blocked = True

        dispatch_kw = _round_one_decimal_towards_zero(dispatch_kw)
        if dispatch_kw > 0.0:
            dispatch_kw = min(dispatch_kw, charge_limit_kw)
        elif dispatch_kw < 0.0:
            dispatch_kw = max(dispatch_kw, -discharge_limit_kw)

        if abs(dispatch_kw) > 1e-9:
            self._last_virtual_battery_dispatch_kw = float(dispatch_kw)

        diagnostics = {
            "price_regime": price_regime,
            "reserve_floor_soc": reserve_floor_soc,
            "soc_target": soc_target,
            "soc_recovery_signal_kw": soc_recovery_signal_kw,
            "community_signal_raw_kw": community_signal_raw_kw,
            "community_signal_limited_kw": community_signal_limited_kw,
            "community_signal_applied_kw": community_signal_applied_kw,
            "community_discharge_blocked_by_price": community_discharge_blocked_by_price,
            "price_now_eur_kwh": current_price,
            "future_avg_price_eur_kwh": future_avg_price,
            "forecast_signal_kw": forecast_signal_kw,
            "forecast_window_net_energy_kwh": (
                forecast_guidance.window_net_energy_kwh if forecast_guidance else None
            ),
            "forecast_window_avg_net_kw": (
                forecast_guidance.window_avg_net_kw if forecast_guidance else None
            ),
            "forecast_imbalance_ratio": (
                forecast_guidance.imbalance_ratio if forecast_guidance else None
            ),
            "forecast_issues": forecast_issues,
            "sign_flip_blocked": sign_flip_blocked,
        }

        return float(dispatch_kw), diagnostics

    def _populate_flexible_state(
        self,
        cfg: IchargingRuntimeConfig,
        payload: Dict[str, Any],
        state: ChargerState,
        now: datetime,
        control_minutes: float,
        min_minutes: float,
        whitelist: Optional[Set[str]],
    ) -> bool:
        flex_log = state.flex_log if state.flex_log is not None else {}
        if flex_log:
            flex_log.update({"eligible": False, "required_kw": None, "priority": None})
        if not state.allow_flex or not state.connected:
            if flex_log:
                flex_log["reason"] = "disabled_or_disconnected"
            return False
        if whitelist is not None and state.ev_id not in whitelist:
            if flex_log:
                flex_log["reason"] = "not_in_whitelist"
            return False

        soc_key = cfg.resolve_field("soc", state.ev_id)
        target_key = cfg.resolve_field("target_soc", state.ev_id)
        departure_key = cfg.resolve_field("departure_time", state.ev_id)
        soc = _maybe_float(payload.get(soc_key))
        target_soc = _maybe_float(payload.get(target_key))
        if soc is None or target_soc is None or target_soc <= 0:
            if flex_log:
                flex_log["reason"] = "missing_soc_or_target"
            return False
        soc = _clamp(soc, 0.0, 1.0)
        target_soc = _clamp(target_soc, soc, 1.0)
        if target_soc <= soc + 1e-6:
            if flex_log:
                flex_log["reason"] = "target_already_met"
            return False

        capacity = cfg.vehicle_capacities.get(state.ev_id, cfg.default_capacity_kwh)
        energy_gap = max(target_soc - soc, 0.0) * capacity
        if energy_gap <= 1e-6:
            if flex_log:
                flex_log["reason"] = "no_energy_gap"
            return False

        departure_time = _parse_datetime(payload.get(departure_key))
        if not departure_time:
            if not cfg.allow_departure_fallback:
                if flex_log:
                    flex_log["reason"] = "missing_departure_time"
                return False
            departure_time = now + timedelta(minutes=cfg.default_departure_buffer_minutes)
        else:
            departure_time = departure_time.astimezone(timezone.utc)

        minutes_remaining = max((departure_time - now).total_seconds() / 60.0, min_minutes)
        if minutes_remaining <= control_minutes:
            required_kw = state.max_kw
        else:
            required_kw = energy_gap / (minutes_remaining / 60.0)

        required_kw = _clamp(required_kw, state.min_kw, state.max_kw)
        state.flexible = True
        state.required_kw = required_kw
        state.priority = required_kw / state.max_kw if state.max_kw > 0 else 1.0
        if flex_log:
            flex_log.update(
                {
                    "eligible": True,
                    "required_kw": required_kw,
                    "priority": state.priority,
                    "reason": "schedulable",
                }
            )
        return True

    def _distribute_nonflex(
        self,
        cfg: IchargingRuntimeConfig,
        states: Dict[str, ChargerState],
        nonflex_by_line: Dict[str, List[str]],
        actions: Dict[str, float],
        limit_per_line: float,
        include_existing_line_loads: bool = False,
    ) -> None:
        for line_name, charger_ids in nonflex_by_line.items():
            limit = limit_per_line
            if include_existing_line_loads:
                line_chargers = _line_chargers(cfg, line_name)
            else:
                line_chargers = charger_ids
            current = sum(
                actions.get(cid, 0.0) / max(states[cid].n_phases, 1)
                for cid in line_chargers
                if cid in states and states[cid].connected
            )
            remaining = max(limit - current, 0.0)
            alloc_queue = [cid for cid in charger_ids if states[cid].max_kw > 1e-6]
            assigned = {cid: 0.0 for cid in alloc_queue}
            while remaining > 1e-6 and alloc_queue:
                share = remaining / len(alloc_queue)
                next_queue: List[str] = []
                for cid in alloc_queue:
                    state = states[cid]
                    already_line = actions.get(cid, 0.0) / max(state.n_phases, 1)
                    per_line_cap = state.max_kw / max(state.n_phases, 1)
                    if cfg.board_limit_scope == "charger_setpoints":
                        # Earlier rounds in this line have already reserved this share.
                        already_line += assigned[cid]
                    capacity = max(per_line_cap - already_line, 0.0)
                    addition = min(share, capacity)
                    assigned[cid] += addition
                    remaining -= addition
                    if addition + 1e-6 < capacity:
                        next_queue.append(cid)
                if next_queue == alloc_queue:
                    break
                alloc_queue = next_queue
            for cid, value in assigned.items():
                actions[cid] = actions.get(cid, 0.0) + (value * max(states[cid].n_phases, 1))

    def _connected_board_total(
        self,
        states: Dict[str, ChargerState],
        actions: Dict[str, float],
    ) -> float:
        return sum(actions.get(cid, 0.0) for cid, st in states.items() if st.connected)

    def _line_addition_capacity_kw(
        self,
        cfg: IchargingRuntimeConfig,
        states: Dict[str, ChargerState],
        actions: Dict[str, float],
        charger_id: str,
        limit_per_line: float,
    ) -> float:
        state = states.get(charger_id)
        if state is None or not state.connected:
            return 0.0

        phases = [phase for phase in (state.phases or ([state.line] if state.line else [])) if phase]
        constrained_phases = [phase for phase in phases if phase in cfg.line_limits]
        if not constrained_phases:
            return float("inf")

        n_phases = max(state.n_phases, 1)
        line_capacity_kw = float("inf")
        for phase in constrained_phases:
            phase_total = 0.0
            for cid, candidate in states.items():
                if not candidate.connected:
                    continue
                candidate_phases = [
                    p for p in (candidate.phases or ([candidate.line] if candidate.line else [])) if p
                ]
                if phase not in candidate_phases:
                    continue
                phase_total += actions.get(cid, 0.0) / max(candidate.n_phases, 1)
            remaining_phase = max(limit_per_line - phase_total, 0.0)
            line_capacity_kw = min(line_capacity_kw, remaining_phase * n_phases)
        return max(line_capacity_kw, 0.0)

    def _allocate_flex_budget(
        self,
        cfg: IchargingRuntimeConfig,
        states: Dict[str, ChargerState],
        actions: Dict[str, float],
        flexible_chargers: List[str],
        limit_per_line: float,
        board_limit: float,
        community_flex_adjust_kw: float,
    ) -> None:
        flex_ids = [cid for cid in flexible_chargers if cid in states and states[cid].connected]
        if not flex_ids:
            return

        nonflex_total_kw = sum(
            actions.get(cid, 0.0)
            for cid, st in states.items()
            if st.connected and not st.flexible
        )
        flex_floor_total_kw = sum(states[cid].min_kw for cid in flex_ids)
        physical_flex_budget_kw = max(board_limit - nonflex_total_kw, 0.0)
        ordered_flex = sorted(flex_ids, key=lambda cid: states[cid].priority, reverse=True)

        def allocate_to_target(*, target_mode: str, budget_kw: float) -> float:
            remaining_budget = max(budget_kw, 0.0)
            if remaining_budget <= 1e-6:
                return 0.0
            for cid in ordered_flex:
                if remaining_budget <= 1e-6:
                    break
                state = states[cid]
                current_kw = actions.get(cid, 0.0)
                target_kw = state.required_kw if target_mode == "required" else state.max_kw
                if target_kw <= current_kw + 1e-6:
                    continue

                board_remaining_kw = max(board_limit - self._connected_board_total(states, actions), 0.0)
                line_remaining_kw = self._line_addition_capacity_kw(
                    cfg=cfg,
                    states=states,
                    actions=actions,
                    charger_id=cid,
                    limit_per_line=limit_per_line,
                )
                addition_kw = min(
                    target_kw - current_kw,
                    remaining_budget,
                    board_remaining_kw,
                    line_remaining_kw,
                )
                if addition_kw <= 1e-6:
                    continue
                actions[cid] = current_kw + addition_kw
                remaining_budget -= addition_kw
            return max(budget_kw - remaining_budget, 0.0)

        # Required flexibility should only be curtailed by physical constraints, not by community bias.
        required_additional_budget_kw = max(physical_flex_budget_kw - flex_floor_total_kw, 0.0)
        allocate_to_target(target_mode="required", budget_kw=required_additional_budget_kw)

        flex_budget_kw = _clamp(
            physical_flex_budget_kw + community_flex_adjust_kw,
            0.0,
            physical_flex_budget_kw,
        )
        current_flex_total_kw = sum(actions.get(cid, 0.0) for cid in flex_ids)
        if flex_budget_kw <= current_flex_total_kw + 1e-6:
            return
        max_additional_budget_kw = max(flex_budget_kw - current_flex_total_kw, 0.0)
        allocate_to_target(target_mode="max", budget_kw=max_additional_budget_kw)

    def _preferred_flex_min_levels(
        self,
        states: Dict[str, ChargerState],
        min_levels: Dict[str, float],
    ) -> Dict[str, float]:
        preferred = dict(min_levels)
        for cid, state in states.items():
            if not state.connected or not state.flexible:
                continue
            floor_kw = _clamp(
                state.required_kw,
                min_levels.get(cid, state.min_kw),
                state.max_kw,
            )
            preferred[cid] = floor_kw
        return preferred

    def _apply_solar_bonus(
        self,
        states: Dict[str, ChargerState],
        flexible_chargers: List[str],
        solar_kw: float,
        actions: Dict[str, float],
        max_levels: Dict[str, float],
    ) -> None:
        if solar_kw <= 1e-6:
            return
        remaining = solar_kw
        ordered = sorted(
            [cid for cid in flexible_chargers if cid in states and states[cid].connected],
            key=lambda cid: states[cid].priority,
        )
        for cid in ordered:
            headroom = max(max_levels.get(cid, states[cid].max_kw) - actions.get(cid, 0.0), 0.0)
            if headroom <= 1e-6:
                continue
            addition = min(headroom, remaining)
            if addition <= 1e-6:
                continue
            actions[cid] = actions.get(cid, 0.0) + addition
            remaining -= addition
            if remaining <= 1e-6:
                break

    def _enforce_line_limits(
        self,
        cfg: IchargingRuntimeConfig,
        states: Dict[str, ChargerState],
        actions: Dict[str, float],
        min_levels: Dict[str, float],
        flexible_chargers: List[str],
        limit_per_line: float,
    ) -> None:
        preferred_min_levels = self._preferred_flex_min_levels(states, min_levels)
        for line_name, info in cfg.line_limits.items():
            limit = limit_per_line
            chargers = _line_chargers(cfg, line_name)
            total = sum(
                actions.get(cid, 0.0) / max(states[cid].n_phases, 1)
                for cid in chargers
                if cid in states and states[cid].connected
            )
            overflow = total - limit
            if overflow > 1e-6:
                order = self._ordered_chargers(
                    states,
                    [cid for cid in flexible_chargers if states[cid].phases and line_name in states[cid].phases],
                    extra=[cid for cid in chargers if cid in states and not states[cid].flexible],
                )
                _reduce_actions_for_line(
                    order=order,
                    line_name=line_name,
                    amount=overflow,
                    actions=actions,
                    min_levels=preferred_min_levels,
                    states=states,
                )
                total = sum(
                    actions.get(cid, 0.0) / max(states[cid].n_phases, 1)
                    for cid in chargers
                    if cid in states and states[cid].connected
                )
                overflow = total - limit
                if overflow > 1e-6:
                    _reduce_actions_for_line(
                        order=order,
                        line_name=line_name,
                        amount=overflow,
                        actions=actions,
                        min_levels=min_levels,
                        states=states,
                    )

    def _ordered_chargers(
        self,
        states: Dict[str, ChargerState],
        flex_subset: Optional[List[str]] = None,
        extra: Optional[List[str]] = None,
    ) -> List[str]:
        order: List[str] = []
        flex_ids = flex_subset if flex_subset is not None else [
            cid for cid, st in states.items() if st.flexible
        ]
        order.extend(sorted(flex_ids, key=lambda cid: states[cid].priority))
        extra_ids = extra if extra is not None else [
            cid for cid, st in states.items() if not st.flexible
        ]
        order.extend(extra_ids)
        seen: Set[str] = set()
        filtered: List[str] = []
        for cid in order:
            if cid not in seen:
                seen.add(cid)
                filtered.append(cid)
        return filtered

    def _current_timestamp(self, payload: Dict[str, Any]) -> datetime:
        return _current_timestamp(payload)


@dataclass
class BreakerOnlyConfig:
    max_board_kw: float
    charger_limit_kw: float
    chargers: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    line_limits: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    min_connected_kw: float = 1.6
    solar_generation_key: str = "solar_generation"
    per_phase_headroom_kw: float = 0.0
    board_limit_scope: str = "site_import"

    @classmethod
    def from_dict(cls, payload: Dict[str, Any]) -> "BreakerOnlyConfig":
        data = dict(payload)
        scope = _board_limit_scope(data)
        return cls(
            board_limit_scope=scope,
            max_board_kw=_safe_float(data.pop("max_board_kw", 33.0)),
            charger_limit_kw=_safe_float(data.pop("charger_limit_kw", 4.6)),
            chargers=dict(data.pop("chargers", {})),
            line_limits=dict(data.pop("line_limits", {})),
            min_connected_kw=_safe_float(data.pop("min_connected_kw", 1.6)),
            solar_generation_key=data.pop("solar_generation_key", "solar_generation"),
            per_phase_headroom_kw=_safe_float(data.pop("per_phase_headroom_kw", 0.0)),
        )


class BreakerOnlyRuntime:
    def __init__(self, config: BreakerOnlyConfig):
        self.config = config

    def allocate(self, payload: Dict[str, Any]) -> Dict[str, float]:
        cfg = self.config
        now = _current_timestamp(payload)
        solar_kw = max(0.0, _safe_float(payload.get(cfg.solar_generation_key), 0.0))
        effective_board_limit = cfg.max_board_kw
        if cfg.board_limit_scope == "site_import":
            effective_board_limit += solar_kw
        per_phase_limit = (
            effective_board_limit / max(len(cfg.line_limits), 1)
            if cfg.line_limits
            else effective_board_limit
        )
        if cfg.line_limits and cfg.per_phase_headroom_kw > 0.0:
            per_phase_limit = max(per_phase_limit - cfg.per_phase_headroom_kw, 0.0)
        actions: Dict[str, float] = {}
        min_levels: Dict[str, float] = {}
        max_levels: Dict[str, float] = {}
        states: Dict[str, ChargerState] = {}
        nonflex_by_line: Dict[str, List[str]] = {}

        line_map: Dict[str, str] = {}
        for line_name in cfg.line_limits.keys():
            for cid in _line_chargers(cfg, line_name):
                line_map[cid] = line_name

        for charger_id, meta in cfg.chargers.items():
            phases = meta.get("phases")
            n_phases = max(len(phases), 1) if phases else 1
            base_min_kw = max(_safe_float(meta.get("min_kw", 0.0), 0.0), 0.0)
            max_kw = max(
                _safe_float(meta.get("max_kw", cfg.charger_limit_kw), cfg.charger_limit_kw), base_min_kw
            )
            line = meta.get("line") or line_map.get(charger_id)
            ev_raw = payload.get(f"charging_sessions.{charger_id}.electric_vehicle")
            ev_id = str(ev_raw).strip() if ev_raw is not None else ""
            session_power = _safe_float(payload.get(f"charging_sessions.{charger_id}.power"), 0.0)
            session_power = _clamp(session_power, 0.0, max_kw)
            connected = bool(ev_id)
            min_kw = max(base_min_kw, cfg.min_connected_kw * (n_phases if connected else 1))
            state = ChargerState(
                id=charger_id,
                min_kw=min_kw,
                max_kw=max_kw,
                line=line,
                phases=phases if phases else ([line] if line else None),
                n_phases=n_phases,
                ev_id=ev_id,
                connected=connected,
                allow_flex=False,
                session_power=session_power,
            )
            if connected:
                state.flex_log = _build_ev_flex_snapshot(
                    payload,
                    ev_id,
                    soc_key=DEFAULT_FLEX_FIELDS["soc"].replace("{ev_id}", ev_id),
                    target_key=DEFAULT_FLEX_FIELDS["target_soc"].replace("{ev_id}", ev_id),
                    departure_key=DEFAULT_FLEX_FIELDS["departure_time"].replace("{ev_id}", ev_id),
                    capacity_kwh=None,
                    now=now,
                    min_minutes=0.0,
                    allow_departure_fallback=False,
                )
                state.flex_log.update(
                    {
                        "charger_id": charger_id,
                        "connected": connected,
                        "allow_flex": False,
                        "min_kw": min_kw,
                        "max_kw": max_kw,
                        "session_power_kw": session_power,
                        "reason": "breaker_only_no_flex_dispatch",
                    }
                )
            states[charger_id] = state
            min_levels[charger_id] = min_kw
            max_levels[charger_id] = max_kw
            actions[charger_id] = min_kw

            if not state.connected:
                continue
            if state.phases:
                for ln in state.phases:
                    nonflex_by_line.setdefault(ln, []).append(charger_id)

        if cfg.board_limit_scope == "charger_setpoints":
            for cid, state in states.items():
                if state.connected:
                    actions[cid] = state.max_kw
            _bound_setpoints(cfg, states, actions, min_levels, per_phase_limit)
        else:
            self._distribute_nonflex(cfg, states, nonflex_by_line, actions, per_phase_limit)
            self._enforce_line_limits(cfg, states, actions, min_levels, per_phase_limit)

            board_total = sum(value for cid, value in actions.items() if states.get(cid) and states[cid].connected)
            if board_total - effective_board_limit > 1e-6:
                order = [cid for cid, state in states.items() if state.connected]
                if not order:
                    order = list(actions.keys())
                _reduce_actions(order, board_total - effective_board_limit, actions, min_levels)

        for cid, value in actions.items():
            value = _round_down_one_decimal(value)
            actions[cid] = _clamp(value, min_levels[cid], max_levels[cid])
        quantized = {cid: float(val) for cid, val in actions.items()}

        try:
            log = get_logger()
            line_totals: Dict[str, float] = {}
            connected: Dict[str, str] = {}
            for cid, state in states.items():
                if state.connected:
                    connected[cid] = state.ev_id
                elif cfg.board_limit_scope != "charger_setpoints":
                    continue
                phases = state.phases or ([state.line] if state.line else [])
                phases = [p for p in phases if p]
                n_phases = max(len(phases), 1)
                per_phase = quantized.get(cid, 0.0) / n_phases
                for phase in phases or ["unknown"]:
                    line_totals[phase] = line_totals.get(phase, 0.0) + per_phase
            line_totals = dict(sorted(line_totals.items()))
            board_total = sum(quantized.get(cid, 0.0) for cid in connected)
            log.info(
                "rbc.actions",
                strategy="breaker_only",
                actions=quantized,
                connected=connected,
                ev_flex={
                    cid: state.flex_log
                    for cid, state in states.items()
                    if state.connected and state.flex_log
                },
                phase_totals=line_totals,
                board_limit_scope=cfg.board_limit_scope,
                board_total=(
                    math.fsum(quantized.values())
                    if cfg.board_limit_scope == "charger_setpoints" else board_total
                ),
            )
        except Exception:
            get_logger().exception("rbc.action_logging_failed")

        return quantized

    def _distribute_nonflex(
        self,
        cfg: BreakerOnlyConfig,
        states: Dict[str, ChargerState],
        nonflex_by_line: Dict[str, List[str]],
        actions: Dict[str, float],
        limit_per_line: float,
    ) -> None:
        for line_name, charger_ids in nonflex_by_line.items():
            limit = limit_per_line
            line_chargers = _line_chargers(cfg, line_name)
            current = sum(
                actions.get(cid, 0.0) / max(states[cid].n_phases, 1)
                for cid in line_chargers
                if cid in states and states[cid].connected
            )
            remaining = max(limit - current, 0.0)
            alloc_queue = [cid for cid in charger_ids if states[cid].max_kw > 1e-6]
            assigned = {cid: 0.0 for cid in alloc_queue}
            while remaining > 1e-6 and alloc_queue:
                share = remaining / len(alloc_queue)
                next_queue: List[str] = []
                for cid in alloc_queue:
                    state = states[cid]
                    per_line_cap = state.max_kw / max(state.n_phases, 1)
                    addition = min(share, per_line_cap)
                    assigned[cid] += addition
                    remaining -= addition
                    if addition + 1e-6 < per_line_cap:
                        next_queue.append(cid)
                if next_queue == alloc_queue:
                    break
                alloc_queue = next_queue
            for cid, value in assigned.items():
                actions[cid] = max(actions.get(cid, 0.0), value * max(states[cid].n_phases, 1))

    def _enforce_line_limits(
        self,
        cfg: BreakerOnlyConfig,
        states: Dict[str, ChargerState],
        actions: Dict[str, float],
        min_levels: Dict[str, float],
        limit_per_line: float,
    ) -> None:
        for line_name in cfg.line_limits.keys():
            limit = limit_per_line
            chargers = _line_chargers(cfg, line_name)
            total = sum(
                actions.get(cid, 0.0) / max(states[cid].n_phases, 1)
                for cid in chargers
                if cid in states and states[cid].connected
            )
            overflow = total - limit
            if overflow > 1e-6:
                order = [cid for cid in chargers if cid in states and states[cid].connected]
                if not order:
                    continue
                _reduce_actions_for_line(
                    order=order,
                    line_name=line_name,
                    amount=overflow,
                    actions=actions,
                    min_levels=min_levels,
                    states=states,
                )

    def _current_timestamp(self, payload: Dict[str, Any]) -> datetime:
        return _current_timestamp(payload)
