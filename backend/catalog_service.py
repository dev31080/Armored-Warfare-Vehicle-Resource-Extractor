"""Vehicle catalog loader, query filter, sorter, and detail lookup service."""

from __future__ import annotations

import copy
import json
import math
from pathlib import Path
import threading
from typing import Any

DEFAULT_CLASSES: list[dict[str, str]] = [
    {"id": "MBT", "name": "Main Battle Tank", "icon_file": "classes/MBT.png"},
    {"id": "LT", "name": "Light Tank", "icon_file": "classes/LT.png"},
    {"id": "TD", "name": "Tank Destroyer", "icon_file": "classes/TD.png"},
    {"id": "AFV", "name": "Armored Fighting Vehicle", "icon_file": "classes/AFV.png"},
    {"id": "SPG", "name": "Self-Propelled Gun", "icon_file": "classes/SPG.png"},
]

CLASS_ORDER: dict[str, int] = {
    "MBT": 0,
    "LT": 1,
    "TD": 2,
    "AFV": 3,
    "SPG": 4,
}


def _to_icon_url(icon_file: str | None, fallback_rel: str) -> str:
    rel = (icon_file or fallback_rel).strip().replace("\\", "/").lstrip("/")
    return f"/icons/{rel}"


def _count_exclusive_skins(vehicle: dict[str, Any]) -> int:
    skins = vehicle.get("skins")
    if not isinstance(skins, list):
        return 0
    return sum(
        1
        for s in skins
        if isinstance(s, dict)
        and not bool(s.get("is_default_skin"))
        and s.get("skin_tag") != "__default__"
    )


def _has_geometry_modules(vehicle: dict[str, Any]) -> bool:
    if bool(vehicle.get("has_selectable_geometry_modules")):
        return True
    tags = vehicle.get("tags") or []
    return "has_geometry_modules" in tags


def _has_skins(vehicle: dict[str, Any]) -> bool:
    if bool(vehicle.get("has_skins")):
        return True
    if _count_exclusive_skins(vehicle) > 0:
        return True
    tags = vehicle.get("tags") or []
    return "has_skins" in tags


def _resolve_default_skin_tag(vehicle: dict[str, Any]) -> str:
    explicit = str(vehicle.get("default_skin_tag") or "").strip()
    if explicit:
        return explicit
    for skin in vehicle.get("skins") or []:
        if not isinstance(skin, dict):
            continue
        stag = str(skin.get("skin_tag") or "").strip()
        if stag and stag != "__default__" and bool(skin.get("is_default_skin")):
            return stag
    return "__default__"


class CatalogService:
    """Loads vehicles_343.json and serves filtered/paginated queries and vehicle details."""

    def __init__(self, data_dir: str | Path) -> None:
        self._lock = threading.RLock()
        self._data_dir = Path(data_dir)
        self._loaded_mtime: tuple[int, int | None] | None = None
        self._nation_by_tag: dict[str, str] = {}
        self._nations: list[dict[str, Any]] = []
        self._schema_version: str = "1.0"
        self._source_version: str = ""
        self._dealers: list[dict[str, Any]] = []
        self._classes: list[dict[str, Any]] = list(DEFAULT_CLASSES)
        self._vehicles: list[dict[str, Any]] = []
        self._by_tag: dict[str, dict[str, Any]] = {}
        self._by_tag_lower: dict[str, dict[str, Any]] = {}
        self._dealer_map: dict[str, dict[str, Any]] = {}
        self._class_map: dict[str, dict[str, Any]] = {}
        self._reload_if_needed(force=True)

    @property
    def data_dir(self) -> Path:
        with self._lock:
            return self._data_dir

    def set_data_dir(self, data_dir: str | Path) -> None:
        new_dir = Path(data_dir)
        with self._lock:
            if new_dir != self._data_dir:
                self._data_dir = new_dir
                self._loaded_mtime = None
                self._reload_if_needed(force=True)

    def _reload_if_needed(self, force: bool = False) -> None:
        catalog_path = self._data_dir / "vehicles_343.json"
        if not catalog_path.is_file():
            if force or self._vehicles:
                self._loaded_mtime = None
                self._dealers = []
                self._classes = list(DEFAULT_CLASSES)
                self._vehicles = []
                self._by_tag = {}
                self._by_tag_lower = {}
                self._dealer_map = {}
                self._nation_by_tag = {}
                self._nations = []
                self._class_map = {c["id"]: c for c in self._classes}
            return

        nation_path = self._data_dir / "nationalities.json"
        nation_mtime = nation_path.stat().st_mtime_ns if nation_path.is_file() else None
        mtime = (catalog_path.stat().st_mtime_ns, nation_mtime)
        if not force and self._loaded_mtime is not None and mtime == self._loaded_mtime:
            return

        raw = json.loads(catalog_path.read_text(encoding="utf-8"))
        vehicles = raw.get("vehicles", []) if isinstance(raw, dict) else []
        dealers = raw.get("dealers", []) if isinstance(raw, dict) else []
        classes = raw.get("classes", []) if isinstance(raw, dict) else []

        self._schema_version = str(raw.get("schema_version", "1.0")) if isinstance(raw, dict) else "1.0"
        self._source_version = str(raw.get("source_version", "")) if isinstance(raw, dict) else ""
        self._dealers = [dict(d) for d in dealers if isinstance(d, dict)]
        self._classes = [dict(c) for c in classes if isinstance(c, dict)] or list(DEFAULT_CLASSES)
        self._vehicles = [v for v in vehicles if isinstance(v, dict) and v.get("vehicle_tag")]
        self._by_tag = {str(v["vehicle_tag"]): v for v in self._vehicles}
        self._by_tag_lower = {str(v["vehicle_tag"]).lower(): v for v in self._vehicles}
        # Keep national origin separate from the resolver's per-skin flags.
        by_tag = {}
        nations = []
        if nation_mtime is not None:
            for nation in json.loads(nation_path.read_text(encoding="utf-8")):
                code = nation["id"]
                tags = [tag for tag in nation["vehicles"] if tag in self._by_tag]
                for tag in tags:
                    if tag in by_tag:
                        raise ValueError(f"Duplicate nationality for {tag}")
                    by_tag[tag] = code
                if tags:
                    nations.append({"id": code, "name": nation["name"], "count": len(tags),
                                    "icon_url": f"/icons/nations/{code}.png"})
        self._nation_by_tag = by_tag
        self._nations = nations
        self._dealer_map = {str(d["id"]): d for d in self._dealers if d.get("id")}
        for dealer_id, dealer in self._dealer_map.items():
            # Both API views use the same emblem, including with older catalogs.
            dealer["icon_file"] = f"dealer_emblems/{dealer_id}.svg"
            dealer["icon_url"] = f"/icons/{dealer['icon_file']}"
        self._class_map = {str(c["id"]): c for c in self._classes if c.get("id")}
        self._loaded_mtime = mtime

    def get_vehicle_map(self) -> dict[str, dict[str, Any]]:
        with self._lock:
            self._reload_if_needed()
            return dict(self._by_tag)

    def get_detail_lib_meta(self) -> dict[str, Any]:
        with self._lock:
            detail_path = self._data_dir / "detail_lib_meta.json"
            if not detail_path.is_file():
                return {}
            loaded = json.loads(detail_path.read_text(encoding="utf-8"))
            if isinstance(loaded, list):
                return {
                    str(item.get("index", idx)): item
                    for idx, item in enumerate(loaded)
                    if isinstance(item, dict)
                }
            return loaded if isinstance(loaded, dict) else {}

    def get_vehicle(self, vehicle_tag: str) -> dict[str, Any] | None:
        with self._lock:
            self._reload_if_needed()
            record = self._by_tag.get(vehicle_tag)
            if record is None:
                record = self._by_tag_lower.get(vehicle_tag.lower())
            if record is None:
                return None

            enriched = copy.deepcopy(record)
            tag = str(enriched["vehicle_tag"])
            enriched["nationality"] = self._nation_by_tag.get(tag)
            enriched["icon_url"] = _to_icon_url(enriched.get("icon_file"), f"{tag}.png")
            enriched["default_skin_tag"] = _resolve_default_skin_tag(enriched)

            # Region availability is separate from geometry classification and
            # the source bundle's selection flags. Do not enrich the resolver map.
            regions_path = self._data_dir / "skin_regions.json"
            if regions_path.is_file():
                regions = json.loads(regions_path.read_text(encoding="utf-8"))
                by_skin = {
                    row["skin_tag"]: row
                    for row in regions.get("records", [])
                    if row.get("vehicle_tag") == tag
                }
                for skin in enriched.get("skins", []):
                    region = by_skin.get(skin.get("skin_tag"))
                    if region:
                        skin["region_availability"] = copy.deepcopy(region)

            dealer_id = str(enriched.get("dealer", ""))
            dealer_obj = self._dealer_map.get(dealer_id)
            if dealer_obj:
                enriched["dealer_name"] = dealer_obj.get("name", dealer_id)
                enriched["dealer_icon_url"] = dealer_obj["icon_url"]

            class_id = str(enriched.get("vehicle_class", ""))
            class_obj = self._class_map.get(class_id)
            if class_obj:
                enriched["class_name"] = class_obj.get("name", class_id)
                enriched["class_icon_url"] = _to_icon_url(
                    class_obj.get("icon_file"),
                    f"classes/{class_id}.png",
                )
            return enriched

    @staticmethod
    def _parse_bool_param(val: str | bool | None, param_name: str) -> bool | None:
        if val is None or val == "":
            return None
        if isinstance(val, bool):
            return val
        lowered = str(val).strip().lower()
        if lowered in ("true", "1", "yes"):
            return True
        if lowered in ("false", "0", "no"):
            return False
        raise ValueError(f"Invalid boolean value for '{param_name}': {val}")

    @staticmethod
    def _parse_csv(val: str | None) -> list[str]:
        if not val:
            return []
        return [part.strip() for part in str(val).split(",") if part.strip()]

    def _matches_tag(self, vehicle: dict[str, Any], req_tag: str) -> bool:
        low = req_tag.lower()
        if low == "has_skins":
            return _has_skins(vehicle)
        if low in ("has_geometry_modules", "has_geom_modules", "has_selectable_geometry_modules"):
            return _has_geometry_modules(vehicle)
        v_tags = {str(t).lower() for t in (vehicle.get("tags") or [])}
        return low in v_tags

    def _summarize_vehicle(self, v: dict[str, Any]) -> dict[str, Any]:
        tag = str(v["vehicle_tag"])
        icon_file = v.get("icon_file") or f"{tag}.png"
        return {
            "id": v.get("id"),
            "vehicle_tag": tag,
            "nationality": self._nation_by_tag.get(tag),
            "name": v.get("name", tag),
            "tier": int(v.get("tier", 0)),
            "vehicle_class": v.get("vehicle_class", ""),
            "dealer": v.get("dealer", ""),
            "dealer_block": v.get("dealer_block", ""),
            "tags": list(v.get("tags") or []),
            "icon_file": icon_file,
            "icon_url": _to_icon_url(icon_file, f"{tag}.png"),
            "icon_status": v.get("icon_status", "fallback"),
            "supported_modes": list(v.get("supported_modes") or ["intact", "armor", "wreck"]),
            "has_skins": _has_skins(v),
            "has_selectable_geometry_modules": _has_geometry_modules(v),
            "skin_count": _count_exclusive_skins(v),
            "default_skin_tag": _resolve_default_skin_tag(v),
        }

    def _build_facets(self, all_vehicles: list[dict[str, Any]]) -> dict[str, Any]:
        dealer_counts: dict[str, int] = {}
        class_counts: dict[str, int] = {}
        other_counts = {
            "premium": 0,
            "special": 0,
            "progression": 0,
            "overprogression": 0,
            "has_skins": 0,
            "has_geometry_modules": 0,
        }
        tiers_present: set[int] = set()

        for v in all_vehicles:
            d = str(v.get("dealer", ""))
            if d:
                dealer_counts[d] = dealer_counts.get(d, 0) + 1
            c = str(v.get("vehicle_class", ""))
            if c:
                class_counts[c] = class_counts.get(c, 0) + 1
            tier_val = v.get("tier")
            if isinstance(tier_val, int):
                tiers_present.add(tier_val)
            v_tags = {str(t).lower() for t in (v.get("tags") or [])}
            for tag_key in ("premium", "special", "progression", "overprogression"):
                if tag_key in v_tags:
                    other_counts[tag_key] += 1
            if _has_skins(v):
                other_counts["has_skins"] += 1
            if _has_geometry_modules(v):
                other_counts["has_geometry_modules"] += 1

        dealers_out = []
        for d in sorted(self._dealers, key=lambda item: (item.get("order", 999), str(item.get("id", "")))):
            did = str(d.get("id", ""))
            d_copy = dict(d)
            d_copy["count"] = dealer_counts.get(did, 0)
            dealers_out.append(d_copy)

        classes_out = []
        for c in self._classes:
            cid = str(c.get("id", ""))
            c_copy = dict(c)
            c_copy["icon_url"] = _to_icon_url(c.get("icon_file"), f"classes/{cid}.png")
            c_copy["count"] = class_counts.get(cid, 0)
            classes_out.append(c_copy)

        return {
            "dealers": dealers_out,
            "nationalities": [dict(nation) for nation in self._nations],
            "classes": classes_out,
            "tiers": sorted(tiers_present) if tiers_present else list(range(1, 11)),
            "other_counts": other_counts,
        }

    def list_vehicles(
        self,
        *,
        q: str | None = None,
        dealer: str | None = None,
        nationality: str | None = None,
        tier: str | None = None,
        vehicle_class: str | None = None,
        tags: str | None = None,
        has_skins: str | bool | None = None,
        has_geometry_modules: str | bool | None = None,
        sort: str = "tier",
        order: str | None = None,
        page: int = 1,
        page_size: int = 40,
    ) -> dict[str, Any]:
        with self._lock:
            self._reload_if_needed()
            all_vehicles = self._vehicles

        query = (q or "").strip().lower()
        dealer_filter = {d.lower() for d in self._parse_csv(dealer)}
        nation_filter = {n.lower() for n in self._parse_csv(nationality)}
        class_filter = {c.lower() for c in self._parse_csv(vehicle_class)}
        tag_filter = self._parse_csv(tags)

        tier_filter: set[int] = set()
        for t_raw in self._parse_csv(tier):
            try:
                tier_val = int(t_raw)
            except ValueError as exc:
                raise ValueError(f"Invalid tier value: {t_raw}") from exc
            if tier_val < 1 or tier_val > 10:
                raise ValueError(f"Tier out of range (1..10): {tier_val}")
            tier_filter.add(tier_val)

        has_skins_bool = self._parse_bool_param(has_skins, "has_skins")
        has_geom_bool = self._parse_bool_param(has_geometry_modules, "has_geometry_modules")

        sort_key = (sort or "tier").strip().lower()
        if sort_key not in ("tier", "class", "name"):
            raise ValueError(f"Invalid sort field: {sort}. Expected one of: tier, class, name")

        if order is None or order == "":
            sort_order = "desc" if sort_key == "tier" else "asc"
        else:
            sort_order = str(order).strip().lower()
            if sort_order not in ("asc", "desc"):
                raise ValueError(f"Invalid sort order: {order}. Expected 'asc' or 'desc'")

        if page < 1:
            raise ValueError("Parameter 'page' must be >= 1")
        if page_size < 1 or page_size > 500:
            raise ValueError("Parameter 'page_size' must be between 1 and 500")

        filtered: list[dict[str, Any]] = []
        for v in all_vehicles:
            if query:
                haystack_parts = [
                    str(v.get("name", "")),
                    str(v.get("previous_name", "")),
                    str(v.get("vehicle_tag", "")),
                    str(v.get("dealer", "")),
                    str(v.get("vehicle_class", "")),
                    " ".join(str(t) for t in (v.get("tags") or [])),
                ]
                if query not in " ".join(haystack_parts).lower():
                    continue
            if dealer_filter and str(v.get("dealer", "")).lower() not in dealer_filter:
                continue
            if nation_filter and self._nation_by_tag.get(v["vehicle_tag"]) not in nation_filter:
                continue
            if tier_filter and int(v.get("tier", 0)) not in tier_filter:
                continue
            if class_filter and str(v.get("vehicle_class", "")).lower() not in class_filter:
                continue
            if tag_filter and not all(self._matches_tag(v, t) for t in tag_filter):
                continue
            if has_skins_bool is not None and _has_skins(v) != has_skins_bool:
                continue
            if has_geom_bool is not None and _has_geometry_modules(v) != has_geom_bool:
                continue
            filtered.append(v)

        reverse = sort_order == "desc"
        if sort_key == "tier":
            filtered.sort(
                key=lambda v: (
                    -int(v.get("tier", 0)) if reverse else int(v.get("tier", 0)),
                    str(v.get("name", "")).lower(),
                    str(v.get("vehicle_tag", "")).lower(),
                )
            )
        elif sort_key == "class":
            filtered.sort(
                key=lambda v: (
                    -CLASS_ORDER.get(str(v.get("vehicle_class", "")), 99)
                    if reverse
                    else CLASS_ORDER.get(str(v.get("vehicle_class", "")), 99),
                    -int(v.get("tier", 0)),
                    str(v.get("name", "")).lower(),
                    str(v.get("vehicle_tag", "")).lower(),
                )
            )
        else:  # name
            filtered.sort(
                key=lambda v: (
                    str(v.get("name", "")).lower(),
                    str(v.get("vehicle_tag", "")).lower(),
                ),
                reverse=reverse,
            )

        total_catalog = len(all_vehicles)
        total_filtered = len(filtered)
        total_pages = math.ceil(total_filtered / page_size) if total_filtered > 0 else 0
        start = (page - 1) * page_size
        end = start + page_size
        page_items = [self._summarize_vehicle(v) for v in filtered[start:end]]

        return {
            "total_catalog": total_catalog,
            "total_filtered": total_filtered,
            "page": page,
            "page_size": page_size,
            "total_pages": total_pages,
            "facets": self._build_facets(all_vehicles),
            "items": page_items,
        }
