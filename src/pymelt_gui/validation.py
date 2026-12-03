"""Field validation for GUI payloads (phase 10).

Two halves:

  - `NUMERIC_FIELDS` + `PAIR_RULES` are the canonical rule registry, serialized
    to the frontend via `GET /api/validation/rules` so the client can do inline
    red-border / tooltip feedback (`validation.js` mirrors the logic).

  - `hard_validate_file()` / `hard_validate_sim_globals()` are the *server-side*
    re-validation paths. The melt-config and simulate adapters call these
    before constructing dataclasses so bad input never reaches pyMELT — the
    routes return 400 with the error string, and the frontend shows it as a
    toast (defense in depth: even a hand-crafted payload that bypassed the
    client validator gets blocked).

Bounds are intentionally *soft*: the GUI only enforces the dtype + positivity
constraint, and surfaces an out-of-bounds value as a yellow warning rather
than a hard reject. Users who know what they're doing should still be able to
push values past the typical sweep range from [batch_params.PARAM_DEFINITIONS].
"""

from __future__ import annotations


# --- field rules -----------------------------------------------------------
#
# `dtype`: "int" or "float" (hard check).
# `positive`: True → value must be > 0 (hard check).
# `non_negative`: True → value must be >= 0 (hard check).
# `min`/`max`: soft bounds for the yellow-warning hint (NOT enforced server-
#              side; the rules registry ships them so the client can highlight
#              fields without us re-deriving anything).
NUMERIC_FIELDS: dict[str, dict] = {
    # From batch_params.PARAM_DEFINITIONS (cache key axes)
    "Ntau":            {"dtype": "int",   "positive": True,    "min": 50,    "max": 1000},
    "cutoff":          {"dtype": "float", "positive": True,    "min": 1e-12, "max": 1.0},
    "entweight_start": {"dtype": "float", "positive": True,    "min": 1e-10, "max": 1.0},
    "entweight_end":   {"dtype": "float", "positive": True,    "min": 1e-15, "max": 1.0},
    "cutoff_chi2":     {"dtype": "float", "positive": True,    "min": 1.0,   "max": 10.0},
    "binning":         {"dtype": "int",   "positive": True,    "min": 1,     "max": 100},
    # Data tab (pinned, not part of cache key but still validated)
    "stop_data":       {"dtype": "int",   "positive": True,    "min": 100,   "max": 200_000},
    "left_of_max":     {"dtype": "int",   "non_negative": True, "min": 0,    "max": 1000},
    "left_of_max_t0":  {"dtype": "int",   "non_negative": True, "min": 0,    "max": 1000},
    "psperchannel":    {"dtype": "float", "positive": True,    "min": 0.001, "max": 1000.0},
    # Background tab
    "start_bg":        {"dtype": "int",   "positive": True,    "min": 1,     "max": 200_000},
    "stop_bg":         {"dtype": "int",   "positive": True,    "min": 1,     "max": 200_000},
    # Simulator
    "counts":          {"dtype": "int",   "positive": True,    "min": 1000,  "max": 10_000_000_000},
    "data_end":        {"dtype": "int",   "positive": True,    "min": 100,   "max": 200_000},
    "sim_smoothness":  {"dtype": "int",   "positive": True,    "min": 10,    "max": 100_000},
    "const_background":{"dtype": "float", "non_negative": True, "min": 0,    "max": 1_000_000},
    "tau_start":       {"dtype": "float", "positive": True,    "min": 1,     "max": 10_000},
    "tau_end":         {"dtype": "float", "positive": True,    "min": 1,     "max": 100_000},
    "tau_n":           {"dtype": "int",   "positive": True,    "min": 10,    "max": 10_000},
    "seed":            {"dtype": "int",   "non_negative": True, "min": 0,    "max": 2_147_483_647},
}

# Cross-field rules (client + server). `rule` is the relation between
# `keys[0]` and `keys[1]`.
PAIR_RULES: list[dict] = [
    {"keys": ["start_bg", "stop_bg"], "rule": "lt",
     "message": "start_bg must be < stop_bg"},
    {"keys": ["tau_start", "tau_end"], "rule": "lt",
     "message": "tau_start must be < tau_end"},
]


def rules_payload() -> dict:
    """JSON-serializable rules dump for `GET /api/validation/rules`."""
    return {"fields": NUMERIC_FIELDS, "pairs": PAIR_RULES}


# --- server-side hard validation ------------------------------------------

def _coerce(value, dtype: str):
    """Coerce; raise ValueError on failure."""
    if dtype == "int":
        # Reject non-integer floats (e.g. binning=7.5)
        fv = float(value)
        iv = int(fv)
        if iv != fv:
            raise ValueError("must be an integer")
        return iv
    return float(value)


def _check_one(key: str, value, errs: list[str]) -> None:
    rule = NUMERIC_FIELDS.get(key)
    if rule is None or value is None or value == "":
        return
    try:
        v = _coerce(value, rule["dtype"])
    except (TypeError, ValueError) as exc:
        errs.append(f"{key}: {exc if str(exc) else 'must be a number'}")
        return
    if rule.get("positive") and v <= 0:
        errs.append(f"{key}: must be > 0 (got {v})")
    elif rule.get("non_negative") and v < 0:
        errs.append(f"{key}: must be >= 0 (got {v})")


def _check_pair(payload: dict, errs: list[str]) -> None:
    for pair in PAIR_RULES:
        a, b = pair["keys"]
        if a not in payload or b not in payload:
            continue
        if payload[a] is None or payload[b] is None or payload[a] == "" or payload[b] == "":
            continue
        try:
            av = float(payload[a])
            bv = float(payload[b])
        except (TypeError, ValueError):
            continue
        if pair["rule"] == "lt" and not (av < bv):
            errs.append(pair["message"] + f" (got {av} vs {bv})")


def hard_validate_file(file_payload: dict) -> list[str]:
    """Strict validation for an experimental file payload.

    Walks `data`, `background`, `melt` sub-dicts; runs single-field checks
    plus the pair rules within those sub-dicts. Returns the list of error
    strings; empty means valid.
    """
    errs: list[str] = []
    flat: dict = {}
    for section in ("data", "background", "melt"):
        block = file_payload.get(section) or {}
        for k, v in block.items():
            _check_one(k, v, errs)
            flat[k] = v
    _check_pair(flat, errs)
    return errs


def hard_validate_sim_payload(sample: dict, globals_dict: dict) -> list[str]:
    """Strict validation for a single simulator sample + the shared sim globals."""
    errs: list[str] = []
    flat: dict = {}
    for block_name in ("data", "background", "melt"):
        block = sample.get(block_name) or {}
        for k, v in block.items():
            _check_one(k, v, errs)
            flat[k] = v
    if "seed" in sample:
        _check_one("seed", sample["seed"], errs)
    for k in ("tau_start", "tau_end", "tau_n"):
        if k in globals_dict:
            _check_one(k, globals_dict[k], errs)
            flat[k] = globals_dict[k]
    # Per-component sanity
    for i, comp in enumerate(sample.get("components") or []):
        for k in ("mean", "fwhm", "intensity"):
            val = comp.get(k)
            if val is None:
                continue
            try:
                fv = float(val)
            except (TypeError, ValueError):
                errs.append(f"component[{i}].{k}: must be a number")
                continue
            if k in ("mean", "fwhm") and fv <= 0:
                errs.append(f"component[{i}].{k}: must be > 0 (got {fv})")
            if k == "intensity" and fv < 0:
                errs.append(f"component[{i}].intensity: must be >= 0 (got {fv})")
    _check_pair(flat, errs)
    return errs
