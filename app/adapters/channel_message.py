"""Provisional Percepta/Mongo adapter using exact, explicitly bound JSON paths.

Only selected signals become features. There is no recursive flattening, alias
fallback, equipment discovery, inferred freshness threshold or implicit zero.
"""

from datetime import datetime, timezone
import math

from app.core.errors import InputError
from app.core.execution import ExecutionContext

PROFILE = "percepta.mongo-message.v0"
REVISION = "channels-1"
UNITS = {"W": ("power", 1), "kW": ("power", 1000), "MW": ("power", 1000000),
         "Wh": ("energy", 1), "kWh": ("energy", 1000), "MWh": ("energy", 1000000)}


def pointer(parts):
    return "/features/" + "/".join(str(p).replace("~", "~0").replace("/", "~1") for p in parts)


def finite_number(value):
    try:
        return type(value) in (int, float) and math.isfinite(value)
    except OverflowError:
        return False


def read_path(features, path):
    value = features
    descriptor = None
    for index, key in enumerate(path):
        if isinstance(value, dict) and key in ("values", "final_values") and key in value:
            if not isinstance(value[key], list):
                raise InputError("forecast_invalid", "Forecast values must be an array", pointer(path[:index + 1]))
            descriptor = value if key == "values" else {**value, "values": value[key]}
        if isinstance(value, dict) and key in value:
            value = value[key]
        elif isinstance(value, list) and key.isascii() and key.isdecimal() and len(key) <= len(str(len(value))) and str(int(key)) == key and int(key) < len(value):
            value = value[int(key)]
        else:
            raise InputError("input_missing", "Required bound input is absent", pointer(path[:index + 1]))
    return value, descriptor


def timestamp_evidence(features):
    if "timestamp" not in features:
        return {"timestamp": None, "freshness": "unknown"}
    value = features["timestamp"]
    try:
        if isinstance(value, dict) and set(value) == {"$date"}:
            value = value["$date"]
            if isinstance(value, dict) and set(value) == {"$numberLong"}:
                value = int(value["$numberLong"])
            if finite_number(value):
                value = datetime.fromtimestamp(value / 1000, timezone.utc).isoformat()
        if not isinstance(value, str):
            raise ValueError("Expected a timestamp string or Mongo date")
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
        if parsed.tzinfo is None or parsed.utcoffset() is None:
            raise ValueError("Timestamp must include timezone")
        return {"timestamp": parsed.astimezone(timezone.utc).isoformat(), "freshness": "not_assessed"}
    except (TypeError, ValueError, OverflowError, OSError) as exc:
        raise InputError("timestamp_invalid", "Expected an ISO timestamp with timezone or Mongo $date", "/features/timestamp") from exc


def period_timestamp(value):
    try:
        return datetime.strptime(value, "%Y-%m-%d %H:%M:%S %z")
    except ValueError:
        return datetime.fromisoformat(value.replace("Z", "+00:00"))


def interval_hours(descriptor, record, semantics, source, expected_seconds=None):
    """Prove the source is an interval total or mean before changing its dimension."""
    operation = (descriptor or {}).get("aggregation_method")
    accepted = ("sum",) if UNITS[source][0] == "energy" else ("average", "mean")
    if semantics != "interval" or operation not in accepted:
        raise ValueError(f"Expected a measured interval with {accepted} aggregation for {source}")
    if descriptor.get("generated") is not False:
        raise ValueError("A sourced interval is required")
    for evidence in (record, descriptor):
        if (
            not isinstance(evidence, dict)
            or evidence.get("estimated")
            or evidence.get("fault_mode")
            or str(evidence.get("availability", "AVAILABLE")).upper() != "AVAILABLE"
            or str(evidence.get("quality", "NOMINAL")).upper() not in ("NOMINAL", "VALID", "MEASURED", "GOOD")
        ):
            raise ValueError("A usable measured interval is required")
    try:
        start, end = (period_timestamp(record[key]) for key in ("period_start", "period_end"))
        if start.utcoffset() is None or end.utcoffset() is None:
            raise ValueError
        seconds = (end - start).total_seconds()
    except (AttributeError, KeyError, TypeError, ValueError) as exc:
        raise ValueError("A dated interval with timezone offsets is required") from exc
    if seconds <= 0 or (expected_seconds is not None and seconds != expected_seconds):
        raise ValueError("Invalid source interval duration")
    return seconds / 3600


class NonfiniteConversion(ValueError):
    """The input was finite but conversion overflowed."""


def physical_number(value, source, target, *, descriptor=None, record=None, semantics=None, seconds=None):
    old_dimension, old_scale = UNITS[source]
    new_dimension, new_scale = UNITS[target]
    if not finite_number(value):
        raise ValueError("A finite numerical reading is required")
    if old_dimension == "power" and descriptor:
        operation = descriptor.get("aggregation_method")
        if ((semantics == "instantaneous" and operation in ("average", "mean"))
                or (semantics == "interval" and operation == "last_value")):
            raise ValueError("Measured power aggregation differs from the channel semantics")
    if source == target:
        return value
    if old_dimension != new_dimension:
        hours = interval_hours(descriptor, record, semantics, source, seconds)
        value = value * hours if old_dimension == "power" else value / hours
    result = value * (old_scale / new_scale)
    if not finite_number(result):
        raise NonfiniteConversion("Unit conversion produced a nonfinite value")
    return result


def interval_record(readings, descriptor, features, seconds, path):
    """Select the sourced interval covering the cycle start, even if prior values are present."""
    def timestamp(key, record):
        date = period_timestamp(record[key])
        if date.utcoffset() is None:
            raise ValueError
        return date

    try:
        anchor = timestamp("period_start", features)
        matches = []
        if descriptor.get("generated") is not True:
            for reading in readings:
                start = timestamp("period_start", reading)
                end = timestamp("period_end", reading)
                if "value" in reading and start <= anchor < end and (end - start).total_seconds() == seconds:
                    matches.append(reading)
        if len(matches) == 1:
            return matches[0]
    except (AttributeError, KeyError, TypeError, ValueError):
        pass
    raise InputError("interval_unavailable", "A unique sourced interval covering the cycle start is required", path)


class ChannelMessageAdapter:
    def __init__(self, context: ExecutionContext):
        if context.identity.message_profile != PROFILE or context.identity.adapter_revision != REVISION:
            raise ValueError("Unsupported message profile/adapter revision")
        self.context = context

    def prepare(self, features):
        return self.prepare_inputs(features, self.context.inputs)

    @staticmethod
    def prepare_inputs(features, inputs):
        if not isinstance(features, dict):
            raise InputError("message_invalid", "Expected a message object", "/features")
        time = timestamp_evidence(features)
        prepared, evidence = {}, []
        for binding in inputs:
            value, descriptor = read_path(features, binding.path)
            path = pointer(binding.path)
            record = None
            if descriptor is not None and binding.path[-1] == "value":
                record = read_path(features, binding.path[:-1])[0]
            if binding.path[-1] in ("final_values", "values") and binding.interval_seconds is not None:
                record = interval_record(value, descriptor, features, binding.interval_seconds, path)
                value = record["value"]
            valid = {
                "number": finite_number,
                "boolean": lambda x: type(x) is bool,
                "string": lambda x: type(x) is str,
            }.get(binding.value_type)
            if valid is None or not valid(value):
                raise InputError("input_type_invalid", f"Expected finite {binding.value_type} for channel {binding.channel_id}", path)
            source_unit = binding.unit
            source_interval = binding.interval_seconds
            interval_origin = "configuration" if source_interval is not None else "unknown"
            origin = "configuration"
            converted = False
            if descriptor is not None:
                if "measurement_unit" in descriptor:
                    origin = "message"
                    source_unit = descriptor["measurement_unit"]
                    if not isinstance(source_unit, str) or not source_unit:
                        raise InputError("unit_invalid", "Invalid measurement_unit", path)
                if "frequency_seconds" in descriptor:
                    interval_origin = "message"
                    source_interval = descriptor["frequency_seconds"]
                    if not finite_number(source_interval) or source_interval <= 0:
                        raise InputError("interval_invalid", "frequency_seconds must be positive and finite", path)
                    if binding.interval_seconds is not None and source_interval != binding.interval_seconds:
                        raise InputError("interval_mismatch", "Message frequency differs from the channel contract", path)
                if "horizon_seconds" in descriptor:
                    horizon = descriptor["horizon_seconds"]
                    if not finite_number(horizon) or horizon <= 0:
                        raise InputError("horizon_invalid", "Forecast horizon must be positive and finite", path)
                    # A declared frequency is evidence; the configured interval
                    # alone cannot prove the producer's forecast horizon.
                    if "frequency_seconds" in descriptor and not math.isclose(horizon, source_interval * len(descriptor["values"]), rel_tol=1e-9):
                        raise InputError("horizon_mismatch", "Horizon differs from frequency times forecast length", path)
            if binding.value_type == "number" and source_unit in UNITS and binding.unit in UNITS:
                try:
                    value = physical_number(
                        value, source_unit, binding.unit, descriptor=descriptor, record=record,
                        semantics=binding.value_semantics, seconds=binding.interval_seconds,
                    )
                except (NonfiniteConversion, OverflowError) as exc:
                    raise InputError("input_nonfinite", str(exc), path) from exc
                except ValueError as exc:
                    raise InputError("unit_mismatch", str(exc), path) from exc
                converted = source_unit != binding.unit
            elif source_unit != binding.unit:
                raise InputError("unit_mismatch", "No supported conversion between message and channel units", path)
            if binding.classes is not None and not any(type(value) is type(item) and value == item for item in binding.classes):
                # JSON integers and floats represent the same numerical class.
                if not (finite_number(value) and any(finite_number(item) and value == item for item in binding.classes)):
                    raise InputError("category_unknown", "Input is outside the declared encoder classes", path)
            prepared[binding.signal_name] = value
            evidence.append({"signal_name": binding.signal_name, "channel_id": binding.channel_id,
                             "source_unit": source_unit, "unit": binding.unit, "unit_source": origin,
                             "interval_seconds": source_interval, "interval_source": interval_origin, "converted": converted})
        return prepared, {**time, "inputs": evidence}
