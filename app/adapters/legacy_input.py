"""Current Percepta envelope/flat payload behavior, preserved for compatibility.

This adapter is not the future versioned installation/message contract.
"""

from typing import Any, Dict

from app.adapters.channel_message import UNITS, interval_hours, period_timestamp, physical_number
from app.core.contracts import Features, Pipeline
from app.core.errors import InputError
from app.utils.flatten import flatten_payload


def _select_agent_features(features: Dict[str, Any], pipeline) -> Dict[str, Any]:
    _ = pipeline
    return dict(features)


def native_house_power(features, field):
    """Read the unique, measured mean on this house controller's cycle."""
    try:
        start, end = (period_timestamp(features[k]) for k in ("period_start", "period_end"))
        if start.utcoffset() is None or end.utcoffset() is None or end <= start:
            raise ValueError("Invalid cycle interval")
        parameter = features["derived_data"][field]
        rows = [
            row for row in parameter["values"]
            if period_timestamp(row["period_start"]) == start and period_timestamp(row["period_end"]) == end
        ]
        if len(rows) != 1:
            raise ValueError("Expected one measured value for the cycle")
        source = parameter["measurement_unit"]
        if source not in UNITS:
            raise ValueError(f"Unknown energy or power unit {source}")
        row = rows[0]
        interval = dict(descriptor=parameter, record=row, semantics="interval")
        # Validate source quality and the stated aggregation even for native kW.
        if UNITS[source][0] == "power":
            interval_hours(parameter, row, "interval", source)
        return physical_number(row["value"], source, "kW", **interval)
    except (AttributeError, KeyError, TypeError, ValueError, OverflowError) as exc:
        raise InputError("interval_unavailable", f"Invalid {field}: {exc}", f"/features/derived_data/{field}") from exc


def _normalize_agent_input(selected_features: Dict[str, Any], pipeline) -> Dict[str, Any]:
    artifact_cfg = pipeline.manifest.get_artifact(pipeline.agent_index).config or {}
    require_observations = bool(artifact_cfg.get("require_observations_envelope", False))
    if not require_observations:
        return dict(selected_features)

    observations = selected_features.get("observations")
    if not isinstance(observations, dict):
        raise KeyError("Missing required object 'observations' for this bundle")

    normalized = dict(observations)
    if artifact_cfg.get("strategy") == "rh1_house_rbc_v1" and "derived_data" in selected_features:
        if not isinstance(selected_features["derived_data"], dict):
            raise InputError("input_type_invalid", "Expected a derived_data object", "/features/derived_data")
        for field in ("non_shiftable_load", "solar_generation"):
            if field in selected_features["derived_data"]:
                normalized[f"derived_data.{field}_kw"] = native_house_power(selected_features, field)
    top_forecasts = selected_features.get("forecasts")
    if isinstance(top_forecasts, dict) and "forecasts" not in normalized:
        normalized["forecasts"] = dict(top_forecasts)
    top_community = selected_features.get("community")
    if isinstance(top_community, dict) and "community" not in normalized:
        normalized["community"] = dict(top_community)
    top_timestamp = selected_features.get("timestamp")
    if "timestamp" not in normalized and top_timestamp is not None:
        normalized["timestamp"] = top_timestamp
    top_timestamp_date = selected_features.get("timestamp.$date")
    if (
        "timestamp" not in normalized
        and "timestamp.$date" not in normalized
        and top_timestamp_date is not None
    ):
        normalized["timestamp.$date"] = top_timestamp_date
    return normalized


def _validate_required_community_fields(flattened: Dict[str, Any], pipeline) -> None:
    artifact_cfg = pipeline.manifest.get_artifact(pipeline.agent_index).config or {}
    if not bool(artifact_cfg.get("community_participation_enabled", False)):
        return

    in_key = str(artifact_cfg.get("community_energy_in_key", "community.energy_in_total")).strip()
    out_key = str(artifact_cfg.get("community_energy_out_key", "community.energy_out_total")).strip()
    if not in_key:
        in_key = "community.energy_in_total"
    if not out_key:
        out_key = "community.energy_out_total"

    missing: list[str] = []
    for key in (in_key, out_key):
        value = flattened.get(key)
        if value is None:
            missing.append(key)
            continue
        if isinstance(value, str) and not value.strip():
            missing.append(key)

    if missing:
        quoted = ", ".join(repr(key) for key in missing)
        raise KeyError(f"Missing required community field(s): {quoted}")


def prepare_legacy_input(features: Features, pipeline: Pipeline) -> Features:
    selected = _select_agent_features(features, pipeline)
    normalized = _normalize_agent_input(selected, pipeline)
    flattened = flatten_payload(normalized)
    _validate_required_community_fields(flattened, pipeline)
    return flattened
