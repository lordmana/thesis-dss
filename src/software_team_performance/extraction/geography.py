from __future__ import annotations

import json
from pathlib import Path
from typing import Final

import polars as pl
import pycountry
import pycountry_convert as pc

from software_team_performance.extraction.org_metadata import ORG_METADATA_MAP
from software_team_performance.extraction.schemas import (
    GeographicSubregion,
    OrganizationMetadataRecord,
    PartitionRole,
    is_restricted_path,
)

SOUTH_ASIA_COUNTRIES: Final[frozenset[str]] = frozenset(
    {"India", "Sri Lanka", "Pakistan", "Bangladesh", "Nepal", "Bhutan", "Maldives"}
)

SOUTHEAST_ASIA_COUNTRIES: Final[frozenset[str]] = frozenset(
    {
        "Singapore",
        "Indonesia",
        "Vietnam",
        "Thailand",
        "Malaysia",
        "Philippines",
        "Myanmar",
        "Cambodia",
        "Laos",
        "Brunei",
    }
)

SOUTHEAST_ASIA_ORG_OVERRIDES: Final[frozenset[str]] = frozenset({"fossasia"})

DISCOVERED_ORG_METADATA: Final[dict[str, dict[str, str]]] = {
    "atlassian": {
        "enterprise": "Atlassian",
        "continent": "Oceania",
        "country": "Australia",
        "org_category": "Tech Enterprise",
    },
    "frappe": {
        "enterprise": "Frappe Technologies",
        "continent": "Asia",
        "country": "India",
        "org_category": "Tech Enterprise",
    },
    "buildkite": {
        "enterprise": "Buildkite",
        "continent": "Oceania",
        "country": "Australia",
        "org_category": "Tech Enterprise",
    },
}

LOCATION_HINT_TO_ALPHA2: Final[dict[str, str]] = {
    "uk": "GB",
    "united kingdom": "GB",
    "england": "GB",
    "london": "GB",
    "usa": "US",
    "united states": "US",
    "san francisco": "US",
    "seattle": "US",
    "new york": "US",
    "california": "US",
    "south korea": "KR",
    "korea": "KR",
    "seoul": "KR",
    "taiwan": "TW",
    "taipei": "TW",
    "china": "CN",
    "beijing": "CN",
    "hangzhou": "CN",
    "shenzhen": "CN",
    "japan": "JP",
    "tokyo": "JP",
    "india": "IN",
    "mumbai": "IN",
    "bengaluru": "IN",
    "bangalore": "IN",
    "singapore": "SG",
    "indonesia": "ID",
    "jakarta": "ID",
    "australia": "AU",
    "sydney": "AU",
    "melbourne": "AU",
    "new zealand": "NZ",
    "brazil": "BR",
    "argentina": "AR",
    "south africa": "ZA",
    "tunisia": "TN",
}

INTERNATIONAL_LABELS: Final[frozenset[str]] = frozenset(
    {"international", "international (asia)", "international / africa", "unknown", ""}
)


def _lookup_alpha2(raw_text: str) -> str | None:
    cleaned = raw_text.strip()
    lowered = cleaned.lower()
    if lowered in INTERNATIONAL_LABELS:
        return None
    if lowered in LOCATION_HINT_TO_ALPHA2:
        return LOCATION_HINT_TO_ALPHA2[lowered]
    try:
        country_obj = pycountry.countries.lookup(cleaned)
        return str(country_obj.alpha_2)
    except LookupError:
        pass
    parts = [segment.strip() for segment in cleaned.replace("/", ",").split(",") if segment.strip()]
    for part in reversed(parts):
        part_low = part.lower()
        if part_low in LOCATION_HINT_TO_ALPHA2:
            return LOCATION_HINT_TO_ALPHA2[part_low]
        try:
            country_obj = pycountry.countries.lookup(part)
            return str(country_obj.alpha_2)
        except LookupError:
            continue
    for hint, alpha2 in LOCATION_HINT_TO_ALPHA2.items():
        if hint in lowered:
            return alpha2
    return None


def normalize_country_and_continent(
    raw_country_or_location: str,
    fallback_continent: str = "Unknown",
) -> tuple[str, str, str]:
    alpha2 = _lookup_alpha2(raw_country_or_location)
    if alpha2 is None:
        preserved_country = raw_country_or_location.strip() or "Unknown"
        return preserved_country, "INTL", fallback_continent
    country_obj = pycountry.countries.get(alpha_2=alpha2)
    canonical_country = (
        getattr(country_obj, "common_name", None)
        or getattr(country_obj, "name", raw_country_or_location.strip())
    )
    if alpha2 == "TW":
        canonical_country = "Taiwan"
    elif alpha2 == "KR":
        canonical_country = "South Korea"
    continent_code = pc.country_alpha2_to_continent_code(alpha2)
    canonical_continent = pc.convert_continent_code_to_continent_name(continent_code)
    return str(canonical_country), alpha2, str(canonical_continent)


def classify_subregion(
    country: str,
    continent: str,
    org_name: str = "",
) -> GeographicSubregion:
    if org_name in SOUTHEAST_ASIA_ORG_OVERRIDES or country in SOUTHEAST_ASIA_COUNTRIES:
        return GeographicSubregion.SOUTHEAST_ASIA
    if country in SOUTH_ASIA_COUNTRIES:
        return GeographicSubregion.SOUTH_ASIA
    if continent == "Asia":
        return GeographicSubregion.EAST_ASIA
    if continent == "North America":
        return GeographicSubregion.NORTH_AMERICA
    if continent == "Europe":
        return GeographicSubregion.EUROPE
    if continent == "Oceania":
        return GeographicSubregion.OCEANIA
    if continent == "Africa":
        return GeographicSubregion.AFRICA
    if continent == "South America":
        return GeographicSubregion.SOUTH_AMERICA
    return GeographicSubregion.UNKNOWN


def assign_candidate_partition_role(subregion: GeographicSubregion) -> PartitionRole:
    if subregion in {
        GeographicSubregion.SOUTHEAST_ASIA,
        GeographicSubregion.SOUTH_ASIA,
        GeographicSubregion.OCEANIA,
    }:
        return PartitionRole.EXTERNAL_OOS
    return PartitionRole.CORE


def resolve_organization_metadata(
    org_name: str,
    api_profile: dict[str, object] | None = None,
) -> OrganizationMetadataRecord:
    curated = ORG_METADATA_MAP.get(org_name) or DISCOVERED_ORG_METADATA.get(org_name)
    account_type = str((api_profile or {}).get("type") or ("Organization" if curated else "Unknown"))
    raw_location = str((api_profile or {}).get("location") or "")
    if curated is not None:
        raw_country = curated["country"]
        fallback_continent = curated["continent"]
        enterprise = curated["enterprise"]
        org_category = curated["org_category"]
    else:
        raw_country = raw_location or "Unknown"
        fallback_continent = "Unknown"
        enterprise = str((api_profile or {}).get("name") or org_name)
        org_category = "Other"

    country_source = raw_country if raw_country != "Unknown" else raw_location
    canonical_country, iso2, canonical_continent = normalize_country_and_continent(
        country_source,
        fallback_continent=fallback_continent,
    )
    subregion = classify_subregion(canonical_country, canonical_continent, org_name=org_name)
    return {
        "org_name": org_name,
        "account_type": account_type,
        "enterprise": enterprise,
        "org_category": org_category,
        "country": canonical_country,
        "country_iso2": iso2,
        "continent": canonical_continent,
        "subregion": subregion.value,
    }


def _load_json_org_names(path: Path) -> list[str]:
    if not path.exists() or is_restricted_path(path):
        return []
    raw = json.loads(path.read_text(encoding="utf-8"))
    names: list[str] = []
    if isinstance(raw, list):
        for item in raw:
            if isinstance(item, dict) and item.get("org_name"):
                name = str(item["org_name"]).strip()
                if name and not is_restricted_path(name):
                    names.append(name)
    return names


def build_verified_org_registry(project_root: Path) -> pl.DataFrame:
    scripts_dir = project_root / "scripts"
    cache_path = project_root / "data" / "raw" / "github_events" / "_cache" / "org_profiles_cache.json"
    api_profiles: dict[str, dict[str, object]] = {}
    if cache_path.exists() and not is_restricted_path(cache_path):
        loaded = json.loads(cache_path.read_text(encoding="utf-8"))
        if isinstance(loaded, dict):
            api_profiles = loaded

    ordered_orgs = list(
        dict.fromkeys(
            _load_json_org_names(scripts_dir / "top_100_github_orgs.json")
            + _load_json_org_names(scripts_dir / "top_regional_github_orgs.json")
            + _load_json_org_names(scripts_dir / "atlassian.json")
            + [org for org in DISCOVERED_ORG_METADATA if not is_restricted_path(org)]
        )
    )

    records = [
        resolve_organization_metadata(org_name, api_profiles.get(org_name))
        for org_name in ordered_orgs
    ]
    return pl.DataFrame(records)
