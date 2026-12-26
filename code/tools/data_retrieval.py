"""Cached dataset loader and dynamic data retrieval tools (Phase 3)."""

from __future__ import annotations

import csv
import re
import sqlite3
from collections import defaultdict
from functools import lru_cache
from pathlib import Path
from typing import Any

from code.config.settings import DATASET_DIR
from code.tools.metrics import (
    calculate_marketing_metrics,
    resolve_delivery_outcome,
    resolve_delivery_secondary,
    select_latest_by_cutoff,
)
from code.tools.validation import validate_budget_allocation, validate_client_constraints


def _load_sqlite_table(db_path: Path, table_name: str) -> list[dict[str, Any]]:
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    try:
        rows = [dict(r) for r in conn.execute(f"SELECT * FROM {table_name}").fetchall()]
    finally:
        conn.close()
    return rows


def _parse_brief_markdown(path: Path) -> dict[str, Any]:
    text = path.read_text(encoding="utf-8")
    title_m = re.search(r"^#\s+(.+)$", text, re.MULTILINE)
    cid_m = re.search(r"\*\*Campaign ID\*\*\s+`([^`]+)`", text)
    primary_m = re.search(r"\*\*Primary metric\*\*\s+(.+)", text)
    outcome_m = re.search(r"\*\*Qualifying outcome\*\*\s+(.+)", text)
    budget_m = re.search(r"\*\*Total budget\*\*\s+USD\s+([0-9.,]+)", text)
    testing_m = re.search(r"\*\*Testing allowance\*\*\s+(.+)", text)
    deadline_m = re.search(r"\*\*Decision deadline\*\*\s+(.+)", text)
    about_m = re.search(r"## What the campaign is about\s+(.+?)(?=\n## |\Z)", text, re.DOTALL)

    title = title_m.group(1).strip() if title_m else path.stem
    brand = title.split("·")[0].strip() if "·" in title else title
    return {
        "campaign_id": cid_m.group(1).strip() if cid_m else path.stem,
        "client_name": brand,
        "slug": path.stem,
        "title": title,
        "about": about_m.group(1).strip() if about_m else "",
        "primary_metric_text": primary_m.group(1).strip() if primary_m else "",
        "qualifying_outcome_text": outcome_m.group(1).strip() if outcome_m else "",
        "campaign_total_budget_usd": float(budget_m.group(1).replace(",", "")) if budget_m else None,
        "testing_allowance_text": testing_m.group(1).strip() if testing_m else "",
        "decision_deadline_text": deadline_m.group(1).strip() if deadline_m else "",
        "raw_markdown": text,
        "file_path": str(path),
    }


class DataStore:
    """In-memory indexed cache of all SQLite tables, briefs, and request CSVs."""

    def __init__(self, dataset_dir: Path = DATASET_DIR) -> None:
        self.dataset_dir = dataset_dir

        self.briefs_by_campaign: dict[str, dict[str, Any]] = {}
        self.briefs_by_client: dict[str, dict[str, Any]] = {}
        for md_path in sorted((dataset_dir / "campaign_briefs").glob("*.md")):
            brief = _parse_brief_markdown(md_path)
            self.briefs_by_campaign[brief["campaign_id"]] = brief
            self.briefs_by_client[brief["slug"].lower()] = brief
            self.briefs_by_client[brief["client_name"].lower()] = brief

        self.ads_by_id: dict[str, dict[str, Any]] = {}
        self.ads_by_campaign: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for ad in _load_sqlite_table(dataset_dir / "ads.sqlite", "ads"):
            self.ads_by_id[ad["ad_id"]] = ad
            self.ads_by_campaign[ad["campaign_id"]].append(ad)

        self.scopes_by_id: dict[str, dict[str, Any]] = {}
        self.scopes_by_case: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for sc in _load_sqlite_table(dataset_dir / "case_scopes.sqlite", "case_scopes"):
            self.scopes_by_id[sc["scope_id"]] = sc
            if sc.get("case_id"):
                self.scopes_by_case[sc["case_id"]].append(sc)

        self.deliveries_by_id: dict[str, dict[str, Any]] = {}
        self.deliveries_by_scope: dict[str, list[dict[str, Any]]] = defaultdict(list)
        self.deliveries_by_ad: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for d in _load_sqlite_table(dataset_dir / "delivery_report.sqlite", "delivery_report"):
            self.deliveries_by_id[d["delivery_id"]] = d
            self.deliveries_by_scope[d["scope_id"]].append(d)
            self.deliveries_by_ad[d["ad_id"]].append(d)

        self.outcomes_by_delivery: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for o in _load_sqlite_table(dataset_dir / "outcome_reports.sqlite", "outcome_reports"):
            self.outcomes_by_delivery[o["delivery_id"]].append(o)

        self.secondaries_by_delivery: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for s in _load_sqlite_table(dataset_dir / "secondary_reports.sqlite", "secondary_reports"):
            self.secondaries_by_delivery[s["delivery_id"]].append(s)

        self.limits_by_scope: dict[str, list[dict[str, Any]]] = defaultdict(list)
        self.limits_by_scope_ad: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
        for lim in _load_sqlite_table(dataset_dir / "ad_limits.sqlite", "ad_limits"):
            self.limits_by_scope[lim["scope_id"]].append(lim)
            self.limits_by_scope_ad[(lim["scope_id"], lim["ad_id"])].append(lim)

        self.ab_tests_by_id: dict[str, list[dict[str, Any]]] = defaultdict(list)
        self.ab_tests_by_delivery: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for ab in _load_sqlite_table(dataset_dir / "ab_tests.sqlite", "ab_tests"):
            self.ab_tests_by_id[ab["comparison_id"]].append(ab)
            self.ab_tests_by_delivery[ab["delivery_id"]].append(ab)

        self.video_segments_by_delivery: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for vs in _load_sqlite_table(dataset_dir / "video_segment_metrics.sqlite", "video_segment_metrics"):
            self.video_segments_by_delivery[vs["delivery_id"]].append(vs)

        self.requests: list[dict[str, Any]] = self._load_requests(dataset_dir / "marketing_requests.csv")
        self.sample_requests: list[dict[str, Any]] = self._load_requests(dataset_dir / "sample_marketing_requests.csv")
        self.requests_by_id: dict[str, dict[str, Any]] = {
            r["case_id"]: r for r in (self.sample_requests + self.requests)
        }

    @staticmethod
    def _load_requests(path: Path) -> list[dict[str, Any]]:
        if not path.exists():
            return []
        with path.open("r", encoding="utf-8", newline="") as f:
            return list(csv.DictReader(f))


@lru_cache(maxsize=1)
def get_datastore() -> DataStore:
    """Return a cached DataStore singleton."""
    return DataStore(DATASET_DIR)


def _resolve_campaign_id(client_id: str, store: DataStore) -> str | None:
    if client_id in store.briefs_by_campaign:
        return client_id
    brief = store.briefs_by_client.get(client_id.strip().lower())
    if brief:
        return brief["campaign_id"]
    return None


def get_client_brief(client_id: str) -> dict[str, Any] | None:
    """Retrieve a client's campaign brief by campaign_id, slug, or client name."""
    store = get_datastore()
    cid = _resolve_campaign_id(client_id, store)
    if cid is None:
        return None
    return dict(store.briefs_by_campaign[cid])


def get_creative_details(ad_id: str, creative_id: str | None = None) -> dict[str, Any] | None:
    """Retrieve copy, CTA, brand, source type, and resolved media file paths for an ad."""
    store = get_datastore()
    ad = store.ads_by_id.get(ad_id)
    if ad is None:
        return None
    raw_media = ad.get("media_path") or ""
    media_rel_paths = [line.strip() for line in raw_media.splitlines() if line.strip()]
    media_abs_paths = [str(store.dataset_dir / rel) for rel in media_rel_paths]
    return {
        "ad_id": ad["ad_id"],
        "creative_id": creative_id or ad["ad_id"],
        "campaign_id": ad["campaign_id"],
        "ad_source": ad["ad_source"],
        "brand": ad["brand"],
        "ad_copy": ad.get("ad_copy") or "",
        "cta": ad.get("cta"),
        "media_rel_paths": media_rel_paths,
        "media_abs_paths": media_abs_paths,
        "has_media": len(media_rel_paths) > 0,
        "is_carousel": len(media_rel_paths) > 1,
        "is_video": any(p.lower().endswith(".mp4") for p in media_rel_paths),
        "is_image": any(p.lower().endswith((".jpg", ".jpeg", ".png", ".webp")) for p in media_rel_paths),
    }


def get_ad_performance(
    ad_id: str,
    market: str | None = None,
    as_of: str | None = None,
) -> list[dict[str, Any]]:
    """Retrieve delivery, outcome, and secondary performance records for an ad."""
    store = get_datastore()
    results: list[dict[str, Any]] = []
    for d in store.deliveries_by_ad.get(ad_id, []):
        scope = store.scopes_by_id.get(d["scope_id"], {})
        if market and market.lower() not in (scope.get("region") or "").lower() and market.lower() != (scope.get("country") or "").lower():
            continue
        cutoff = as_of or "9999-12-31"
        out = resolve_delivery_outcome(store.outcomes_by_delivery.get(d["delivery_id"], []), cutoff)
        sec = resolve_delivery_secondary(store.secondaries_by_delivery.get(d["delivery_id"], []), cutoff)
        vsegs = [
            v for v in store.video_segments_by_delivery.get(d["delivery_id"], [])
            if (v.get("reported_on") or "") <= cutoff
        ]
        results.append({
            "delivery": d,
            "scope": scope,
            "outcome": out,
            "secondary": sec,
            "video_segments": vsegs,
        })
    return results


def get_campaign_performance(
    client_id: str,
    campaign_id: str | None = None,
    as_of: str | None = None,
) -> dict[str, Any]:
    """Retrieve performance across all ads belonging to a client campaign."""
    store = get_datastore()
    resolved = campaign_id or _resolve_campaign_id(client_id, store)
    if not resolved:
        return {"campaign_id": campaign_id or client_id, "ads": [], "records": []}
    ads = store.ads_by_campaign.get(resolved, [])
    records: list[dict[str, Any]] = []
    for ad in ads:
        records.extend(get_ad_performance(ad["ad_id"], as_of=as_of))
    return {"campaign_id": resolved, "ads": ads, "records": records}


def get_market_performance(
    client_id: str,
    market: str,
    as_of: str | None = None,
) -> dict[str, Any]:
    """Retrieve all performance records for a client campaign within a specific market/region."""
    store = get_datastore()
    resolved = _resolve_campaign_id(client_id, store) or client_id
    records: list[dict[str, Any]] = []
    for ad in store.ads_by_campaign.get(resolved, []):
        records.extend(get_ad_performance(ad["ad_id"], market=market, as_of=as_of))
    return {"campaign_id": resolved, "market": market, "records": records}


def compare_ad_variants(
    ad_id: str,
    variant_ids: list[str] | None = None,
    case_id: str | None = None,
    as_of: str | None = None,
) -> dict[str, Any]:
    """Retrieve A/B test comparisons and side-by-side variant evidence involving ad_id or variant_ids."""
    store = get_datastore()
    target_ads = set([ad_id] + (variant_ids or []))
    cutoff = as_of or "9999-12-31"
    comp_ids: set[str] = set()
    for aid in target_ads:
        for d in store.deliveries_by_ad.get(aid, []):
            if case_id:
                sc = store.scopes_by_id.get(d["scope_id"], {})
                if sc.get("case_id") != case_id:
                    continue
            for ab in store.ab_tests_by_delivery.get(d["delivery_id"], []):
                if (ab.get("reported_on") or "") <= cutoff:
                    comp_ids.add(ab["comparison_id"])

    comparisons: list[dict[str, Any]] = []
    for comp_id in sorted(comp_ids):
        arms = store.ab_tests_by_id[comp_id]
        enriched_arms = []
        for arm in arms:
            if (arm.get("reported_on") or "") > cutoff:
                continue
            d = store.deliveries_by_id.get(arm["delivery_id"], {})
            sc = store.scopes_by_id.get(d.get("scope_id", ""), {})
            enriched_arms.append({
                **arm,
                "ad_id": d.get("ad_id"),
                "scope_id": d.get("scope_id"),
                "spend_usd": d.get("spend_usd"),
                "scope": sc,
                "outcome": resolve_delivery_outcome(store.outcomes_by_delivery.get(arm["delivery_id"], []), cutoff),
                "secondary": resolve_delivery_secondary(store.secondaries_by_delivery.get(arm["delivery_id"], []), cutoff),
            })
        comparisons.append({"comparison_id": comp_id, "arms": enriched_arms})

    creatives = {aid: get_creative_details(aid) for aid in sorted(target_ads) if aid in store.ads_by_id}
    return {"comparisons": comparisons, "creatives": creatives}


def get_active_ad_limits(scope_id: str, ad_id: str, as_of: str) -> dict[str, Any]:
    """Return all visible ad_limits and the latest active limit for (scope_id, ad_id) at as_of."""
    store = get_datastore()
    all_lims = store.limits_by_scope_ad.get((scope_id, ad_id), [])
    visible = [l for l in all_lims if (l.get("reported_on") or "") <= as_of]
    active_candidates = [
        l for l in visible
        if (l.get("effective_on") is None or str(l.get("effective_on")) <= as_of)
    ]
    latest = select_latest_by_cutoff(active_candidates, as_of, "limit_id", date_fields=("effective_on", "reported_on"))
    return {
        "latest_active": latest,
        "all_visible": visible,
    }


def retrieve_relevant_evidence(request: dict[str, Any]) -> dict[str, Any]:
    """Retrieve complete, cutoff-safe evidence bundle for a marketing request."""
    store = get_datastore()
    case_id = request["case_id"]
    campaign_id = request["campaign_id"]
    as_of = request["as_of"]
    question = request.get("question") or ""

    brief = get_client_brief(campaign_id)
    scopes = list(store.scopes_by_case.get(case_id, []))

    deliveries: list[dict[str, Any]] = []
    for sc in scopes:
        deliveries.extend(store.deliveries_by_scope.get(sc["scope_id"], []))

    # Explicitly referenced deliveries in question (e.g., delivery_1963) regardless of scope membership
    explicit_deliv_ids = sorted(set(re.findall(r"\bdelivery_\d+\b", question)))
    explicit_deliveries: list[dict[str, Any]] = []
    for did in explicit_deliv_ids:
        d = store.deliveries_by_id.get(did)
        if d:
            sc = store.scopes_by_id.get(d["scope_id"])
            explicit_deliveries.append({
                "delivery": d,
                "scope": sc,
                "ad": get_creative_details(d["ad_id"]),
                "outcome": resolve_delivery_outcome(store.outcomes_by_delivery.get(did, []), as_of, request.get("success_event")),
                "secondary": resolve_delivery_secondary(store.secondaries_by_delivery.get(did, []), as_of, request.get("secondary_metric")),
            })

    explicit_ad_ids = sorted(set(re.findall(r"\bad_\d+\b", question)))

    limits_map: dict[tuple[str, str], dict[str, Any]] = {}
    for sc in scopes:
        sid = sc["scope_id"]
        ad_ids_in_scope = {d["ad_id"] for d in store.deliveries_by_scope.get(sid, [])}
        ad_ids_in_scope.update(lim["ad_id"] for lim in store.limits_by_scope.get(sid, []))
        for aid in sorted(ad_ids_in_scope):
            lim_info = get_active_ad_limits(sid, aid, as_of)
            if lim_info["latest_active"] or lim_info["all_visible"]:
                limits_map[(sid, aid)] = lim_info

    comp_ids: set[str] = set()
    for d in deliveries:
        for ab in store.ab_tests_by_delivery.get(d["delivery_id"], []):
            if (ab.get("reported_on") or "") <= as_of:
                comp_ids.add(ab["comparison_id"])

    ab_tests: list[dict[str, Any]] = []
    for comp_id in sorted(comp_ids):
        arms = [a for a in store.ab_tests_by_id[comp_id] if (a.get("reported_on") or "") <= as_of]
        ab_tests.append({"comparison_id": comp_id, "arms": arms})

    video_segments: dict[str, list[dict[str, Any]]] = {}
    for d in deliveries:
        vsegs = [
            v for v in store.video_segments_by_delivery.get(d["delivery_id"], [])
            if (v.get("reported_on") or "") <= as_of
        ]
        if vsegs:
            video_segments[d["delivery_id"]] = sorted(vsegs, key=lambda x: x["segment_start_ms"])

    peer_ads: list[dict[str, Any]] = []
    for ad in store.ads_by_campaign.get(campaign_id, []):
        if ad.get("ad_source") == "peer":
            peer_delivs = []
            for pd in store.deliveries_by_ad.get(ad["ad_id"], []):
                psc = store.scopes_by_id.get(pd["scope_id"], {})
                peer_delivs.append({
                    "delivery": pd,
                    "scope": psc,
                    "outcome": resolve_delivery_outcome(store.outcomes_by_delivery.get(pd["delivery_id"], []), as_of),
                    "secondary": resolve_delivery_secondary(store.secondaries_by_delivery.get(pd["delivery_id"], []), as_of),
                })
            peer_ads.append({
                "creative": get_creative_details(ad["ad_id"]),
                "deliveries": peer_delivs,
            })

    involved_ad_ids = sorted({d["ad_id"] for d in deliveries} | set(explicit_ad_ids))
    creatives = {aid: get_creative_details(aid) for aid in involved_ad_ids if aid in store.ads_by_id}

    return {
        "request": request,
        "brief": brief,
        "scopes": scopes,
        "deliveries": deliveries,
        "explicit_deliveries": explicit_deliveries,
        "explicit_ad_ids": explicit_ad_ids,
        "limits_map": limits_map,
        "ab_tests": ab_tests,
        "video_segments": video_segments,
        "peer_ads": peer_ads,
        "creatives": creatives,
        "outcomes_by_delivery": store.outcomes_by_delivery,
        "secondaries_by_delivery": store.secondaries_by_delivery,
    }


__all__ = [
    "DataStore",
    "get_datastore",
    "get_client_brief",
    "get_campaign_performance",
    "get_ad_performance",
    "get_creative_details",
    "get_market_performance",
    "compare_ad_variants",
    "calculate_marketing_metrics",
    "validate_budget_allocation",
    "validate_client_constraints",
    "get_active_ad_limits",
    "retrieve_relevant_evidence",
]
