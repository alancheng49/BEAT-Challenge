# bess_contest/scenario_set.py
"""A scenario SET: `manifest.yaml` plus one ordinary format-4 scenario directory per
building (spec 2026-10-21 §2).

Each building keeps its own `scenario.yaml` + `timeseries.parquet`, its own config
(contract, battery) and its own `config_hash`; `load_scenario` on a building directory
behaves exactly as on any other scenario. The manifest only says which directories
belong together and which role each plays:

    training set   is_public: true    roles: training only       (what participants download)
    graded set     is_public: false   roles: public then private (what the server scores)

`load_set` reads the manifest and every building's `scenario.yaml` (plus the parquet's
row count) and validates the whole arrangement up front; the timeseries themselves are
read only by `load_building`, one building at a time, through `load_scenario` -- which
re-validates that building's hash over its parquet bytes.

This module ships in the participant kit, so it depends on nothing outside the kit:
stdlib, pandas, yaml, `bess_contest.loader`, `bess_contest.datamodel`.
"""
from __future__ import annotations
import hashlib
import os
from dataclasses import dataclass
import pandas as pd
import yaml
from bess_contest.datamodel import CARBON_METADATA_FIELDS, Scenario
from bess_contest.loader import load_scenario

MANIFEST_NAME = "manifest.yaml"
MANIFEST_FORMAT = 1
#: The config fields that follow the building. Every other field must be identical
#: across a set, so a participant can rely on the shared rules while reading these
#: from `config` per building: the battery/contract sizing (contract_capacity_kw,
#: capacity_kwh, power_max_kw) plus the real-deployment site sheet and last year's
#: bills (building_type, climate_zone, state, floor_area_class, latitude_deg,
#: longitude_deg, pv_kwp, last_year_bills) -- every building in a set is a
#: different site, so these can never be shared (spec amendments 16-21, ruling R-B).
PER_BUILDING_FIELDS = frozenset({
    "contract_capacity_kw", "capacity_kwh", "power_max_kw",
    "building_type", "climate_zone", "state", "floor_area_class",
    "latitude_deg", "longitude_deg", "pv_kwp", "last_year_bills",
    "carbon_intensity_schedule_kg_per_kwh", *CARBON_METADATA_FIELDS,
    "retail_tariff", "demand_period_schedule", "last_year_retail_bills",
})
ROLES_BY_KIND = {
    "training": frozenset({"training"}),
    "graded": frozenset({"public", "private"}),
}


class SetError(ValueError):
    """The manifest or one of its buildings is not a valid set. The message names the
    set directory and, where there is one, the building."""


@dataclass(frozen=True)
class SetBuilding:
    name: str
    role: str
    path: str            # relative to the set root
    config_hash: str
    labels: dict


@dataclass(frozen=True)
class ScenarioSet:
    root: str
    family: str
    set_id: str
    set_hash: str
    is_public: bool
    kind: str            # "training" | "graded"
    buildings: tuple[SetBuilding, ...]

    def building_dir(self, b: SetBuilding) -> str:
        return os.path.join(self.root, b.path)

    def by_role(self, role: str) -> tuple[SetBuilding, ...]:
        return tuple(b for b in self.buildings if b.role == role)


def is_set_dir(path: str) -> bool:
    return os.path.isfile(os.path.join(path, MANIFEST_NAME))


def compute_set_hash(buildings) -> str:
    key = tuple(sorted((b.name, b.role, b.config_hash) for b in buildings))
    return hashlib.sha256(repr(key).encode()).hexdigest()[:16]


def write_manifest(root: str, *, family: str, set_id: str, is_public: bool,
                   buildings) -> str:
    buildings = tuple(buildings)
    set_hash = compute_set_hash(buildings)
    doc = {
        "format": MANIFEST_FORMAT,
        "family": family,
        "set_id": set_id,
        "set_hash": set_hash,
        "is_public": bool(is_public),
        "buildings": [
            {"name": b.name, "role": b.role, "path": b.path,
             "config_hash": b.config_hash, "labels": dict(b.labels)}
            for b in buildings
        ],
    }
    with open(os.path.join(root, MANIFEST_NAME), "w") as fh:
        yaml.safe_dump(doc, fh, sort_keys=False)
    return set_hash


def _kind_of(is_public: bool) -> str:
    return "training" if is_public else "graded"


def load_set(path: str) -> ScenarioSet:
    mpath = os.path.join(path, MANIFEST_NAME)
    if not os.path.isfile(mpath):
        raise SetError(f"{path}: no {MANIFEST_NAME} -- not a scenario set")
    with open(mpath) as fh:
        m = yaml.safe_load(fh) or {}
    if not isinstance(m, dict):
        raise SetError(f"{path}: manifest.yaml must be a mapping")
    try:
        manifest_format_ok = int(m.get("format", 0)) == MANIFEST_FORMAT
    except (TypeError, ValueError):
        manifest_format_ok = False
    if not manifest_format_ok:
        raise SetError(f"{path}: manifest format {m.get('format')!r}; this engine reads format {MANIFEST_FORMAT}")
    for key in ("family", "set_id", "set_hash", "is_public", "buildings"):
        if key not in m:
            raise SetError(f"{path}: manifest is missing `{key}`")
    if not isinstance(m["is_public"], bool):
        raise SetError(f"{path}: is_public must be true or false, got {m['is_public']!r}")
    is_public = m["is_public"]
    kind = _kind_of(is_public)
    allowed = ROLES_BY_KIND[kind]
    raw = m["buildings"]
    if not isinstance(raw, list) or not raw:
        raise SetError(f"{path}: manifest lists no buildings")

    root_abs = os.path.realpath(path)
    buildings: list[SetBuilding] = []
    seen: set[str] = set()
    seen_dirs: dict[str, str] = {}
    shared_ref: tuple[str, dict] | None = None
    for entry in raw:
        try:
            name, role, rel = str(entry["name"]), str(entry["role"]), str(entry["path"])
            manifest_hash = str(entry["config_hash"])
        except (KeyError, TypeError):
            raise SetError(f"{path}: every building entry needs name, role, path, config_hash; got {entry!r}")
        if name in seen:
            raise SetError(f"{path}: building name {name!r} appears twice")
        seen.add(name)
        raw_labels = entry.get("labels") or {}
        if not isinstance(raw_labels, dict):
            raise SetError(f"{path}: building {name}: labels must be a mapping")
        if role not in allowed:
            raise SetError(f"{path}: building {name} has role {role!r}; a {kind} set allows {sorted(allowed)}")
        if os.path.isabs(rel) or rel in ("", ".", ".."):
            raise SetError(f"{path}: building {name}: path {rel!r} must be a relative directory inside the set")
        bdir = os.path.realpath(os.path.join(path, rel))
        if bdir in seen_dirs:
            raise SetError(f"{path}: buildings {seen_dirs[bdir]} and {name} share the directory {rel!r}")
        seen_dirs[bdir] = name
        if os.path.commonpath([root_abs, bdir]) != root_abs or bdir == root_abs:
            raise SetError(f"{path}: building {name}: path {rel!r} is outside the set root")
        ypath = os.path.join(bdir, "scenario.yaml")
        if not os.path.isfile(ypath):
            raise SetError(f"{path}: building {name}: {ypath} not found")
        with open(ypath) as fh:
            y = yaml.safe_load(fh) or {}
        if not isinstance(y, dict):
            raise SetError(f"{path}: building {name}: scenario.yaml must be a mapping")
        try:
            building_format_ok = int(y.get("format", 0)) == 4
        except (TypeError, ValueError):
            building_format_ok = False
        if not building_format_ok:
            raise SetError(f"{path}: building {name}: scenario format {y.get('format')!r}, a set needs format 4")
        if str(y.get("config_hash")) != manifest_hash:
            raise SetError(f"{path}: building {name}: manifest config_hash {manifest_hash} "
                           f"but scenario.yaml says {y.get('config_hash')}")
        if not isinstance(y.get("is_public"), bool):
            raise SetError(f"{path}: building {name}: is_public must be true or false, "
                           f"got {y.get('is_public')!r}")
        if y["is_public"] != is_public:
            raise SetError(f"{path}: building {name}: is_public={y['is_public']!r} "
                           f"disagrees with the set's is_public={is_public}")
        try:
            n = len(pd.read_parquet(os.path.join(bdir, "timeseries.parquet"), columns=["slot"]))
        except Exception as exc:
            raise SetError(f"{path}: building {name}: cannot read timeseries.parquet: {exc}")
        try:
            segments = {str(k): [int(v[0]), int(v[1])] for k, v in dict(y.get("segments") or {}).items()}
        except (TypeError, ValueError):
            raise SetError(f"{path}: building {name}: segments must be a mapping of name to [start, end]")
        if segments != {role: [0, n]}:
            raise SetError(f"{path}: building {name}: segments {segments} -- a set building has "
                           f"exactly one segment named by its role spanning [0, {n}]")
        shared = {k: v for k, v in dict(y.get("config") or {}).items() if k not in PER_BUILDING_FIELDS}
        if shared_ref is None:
            shared_ref = (name, shared)
        elif shared != shared_ref[1]:
            diff = sorted(k for k in set(shared) | set(shared_ref[1])
                          if shared.get(k) != shared_ref[1].get(k))
            raise SetError(f"{path}: shared config differs between {shared_ref[0]} and {name} "
                           f"on {diff}; only {sorted(PER_BUILDING_FIELDS)} may vary per building")
        buildings.append(SetBuilding(name=name, role=role, path=rel, config_hash=manifest_hash,
                                     labels=dict(raw_labels)))

    if kind == "graded":
        roles = [b.role for b in buildings]
        if "public" not in roles or "private" not in roles:
            raise SetError(f"{path}: a graded set needs at least one public and one private building")
        if roles != sorted(roles, key=lambda r: 0 if r == "public" else 1):
            raise SetError(f"{path}: public buildings must come before private ones in the manifest")
    expected = compute_set_hash(buildings)
    if str(m["set_hash"]) != expected:
        raise SetError(f"{path}: set_hash mismatch: manifest={m['set_hash']} recomputed={expected}")
    return ScenarioSet(root=path, family=str(m["family"]), set_id=str(m["set_id"]),
                       set_hash=expected, is_public=is_public, kind=kind,
                       buildings=tuple(buildings))


def load_building(s: ScenarioSet, b: SetBuilding) -> Scenario:
    return load_scenario(s.building_dir(b))
