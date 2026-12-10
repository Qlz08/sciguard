"""Portable identity functions shared by ingestion and the sandbox runtimes."""

import hashlib
import json
import math


def identity_digest(value):
    payload = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:24]


def validate_entity_mapping(mapping, expected):
    if (not isinstance(mapping, dict) or not set(expected).issubset(mapping)
            or any(not isinstance(key, str) or not key.strip() for key in mapping.values())
            or len(set(mapping.values())) != len(mapping)):
        raise ValueError("entity_mapping must assign one distinct stable key to every measurement column")
    return mapping


def load_runtime_identity(path, plan):
    mapping = json.loads(path.read_text(encoding="utf-8"))
    names = [spec["channel_name"] for spec in plan["channel_plans"]]
    keys = validate_entity_mapping(mapping.get("entity_mapping"), names)
    if mapping.get("primary_channel_entity_key") not in {keys[name] for name in names}:
        raise ValueError("Primary channel key must be registered for this calculation")
    return mapping


def primary_entity_key(quantity):
    return "primary:" + {"period": "period_T", "angular_frequency": "omega"}.get(quantity, quantity)


def match_spectral_peaks(channel_key, peaks, references=(), tolerance=0.0):
    """Inherit only reciprocal singleton candidates in the same physical unit."""
    if type(tolerance) not in (int, float) or not math.isfinite(tolerance) or tolerance < 0:
        raise ValueError("Peak tolerance must be a finite nonnegative number in the peak position unit")
    reference_keys = [peak["entity_key"] for peak in references]
    if len(set(reference_keys)) != len(references) or any(not isinstance(key, str) or not key for key in reference_keys):
        raise ValueError("Reference peak keys must be nonempty and distinct")
    candidates = [
        [ref["entity_key"] for ref in references
         if peak["peak_position_unit"] == ref["peak_position_unit"]
         and abs(peak["peak_position"] - ref["peak_position"]) <= tolerance]
        for peak in peaks
    ]
    counts = {key: sum(key in matches for matches in candidates) for key in reference_keys}
    result = []
    used = set(reference_keys)
    for peak, matches in zip(peaks, candidates):
        if len(matches) == 1 and counts[matches[0]] == 1:
            key, status = matches[0], "matched"
        else:
            status = "undetermined" if references else "initial"
            signature = [channel_key, status, peak["peak_position"], peak["peak_position_unit"], sorted(reference_keys)]
            key = "peak:" + identity_digest(signature)
            if sum(other["peak_position"] == peak["peak_position"] and
                   other["peak_position_unit"] == peak["peak_position_unit"] for other in peaks) > 1:
                status = "undetermined"
                key = "peak:" + identity_digest([*signature, peak.get("fwhm"), peak.get("peak_height")])
            occurrence = 0
            while key in used:
                status = "undetermined"
                occurrence += 1
                key = "peak:" + identity_digest([*signature, peak.get("fwhm"), peak.get("peak_height"), occurrence])
            used.add(key)
        result.append({**peak, "entity_key": key, "identity_status": status})
    return result
