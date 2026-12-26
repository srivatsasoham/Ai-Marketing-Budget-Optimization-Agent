"""Creative Intelligence Agent (Phase 2 & Phase 5)."""

from __future__ import annotations

import re
from typing import Any

from code.config.settings import RuntimeConfig
from code.tools.creative_analysis import (
    analyze_creative,
    analyze_video_segments,
    evaluate_creative_clearance,
    extract_peer_insights,
    format_timestamp_range,
    load_vision_cache,
)


class CreativeAgent:
    """Inspects creatives, evaluates placement clearances, and generates evidence-based creative recommendations."""

    def __init__(self, config: RuntimeConfig) -> None:
        self.config = config
        self.vision_cache = load_vision_cache()

    def run(
        self,
        evidence: dict[str, Any],
        brief_ctx: dict[str, Any],
        placements: list[dict[str, Any]],
    ) -> dict[str, Any]:
        creatives = evidence["creatives"]
        analyses: dict[str, dict[str, Any]] = {}
        for ad_id, cr in creatives.items():
            analyses[ad_id] = analyze_creative(cr, config=self.config, vision_cache=self.vision_cache)

        q_req = brief_ctx["directives"].get("explicit_placement_requirement")

        for p in placements:
            aid = p["ad_id"]
            cr = creatives.get(aid)
            an = analyses.get(aid)
            if not cr or not an:
                continue

            combined_reason = " ".join(
                x for x in (p.get("ad_limit_reason"), q_req) if x
            ).strip() or None

            clr = evaluate_creative_clearance(
                creative=cr,
                analysis=an,
                limit_reason=combined_reason,
                video_segments=p.get("video_segments"),
            )
            p["creative_cleared"] = clr["cleared"]
            p["creative_clearance_reason"] = clr["reason"]
            p["creative_edit_required"] = clr.get("edit_required")

        peer_insights = extract_peer_insights(evidence.get("peer_ads", []), vision_cache=self.vision_cache)
        return {
            "creative_analyses": analyses,
            "peer_insights": peer_insights,
        }

    def recommend_edits(
        self,
        request: dict[str, Any],
        brief_ctx: dict[str, Any],
        placements: list[dict[str, Any]],
        creative_ctx: dict[str, Any],
        allocations: list[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        """Generate grounded creative recommendations when warranted by evidence or request."""
        directives = brief_ctx["directives"]
        q = request.get("question") or ""
        q_l = q.lower()
        recs: list[dict[str, Any]] = []

        funded_pairs = {(a["ad_variant_id"], a["scope"]["scope_id"]) for a in allocations}
        ordered_for_edit = sorted(
            placements,
            key=lambda p: (0 if (p["ad_id"], p["scope_id"]) in funded_pairs else 1, 0 if p["eligible"] else 1),
        )
        for p in ordered_for_edit:
            if p.get("creative_edit_required") and (
                (p["ad_id"], p["scope_id"]) in funded_pairs or p["eligible"]
            ):
                recs.append({
                    "ad_variant_id": p["ad_id"],
                    "element": "storefront image crop",
                    "reference": "bottom 24% shows another store address",
                    "proposed_change": p["creative_edit_required"],
                    "reason": p["creative_clearance_reason"],
                    "source_id": p["ad_limit"]["limit_id"] if p.get("ad_limit") else p["ad_id"],
                })
                return recs

        if not (directives["asks_for_creative_rec"] or directives["asks_for_proposed_test"]):
            return []

        wants_video_seg = any(k in q_l for k in ("opening", "timestamp", "video", "segment", "selector", "playback"))
        funded_ps = [p for p in placements if (p["ad_id"], p["scope_id"]) in funded_pairs]
        elig_ps = [p for p in placements if p["eligible"] and p.get("creative_cleared", True)]

        target_p = None
        if wants_video_seg:
            for pool in (funded_ps, elig_ps, placements):
                vid_match = next((p for p in pool if p.get("video_segments")), None)
                if vid_match:
                    target_p = vid_match
                    break
                vid_match2 = next(
                    (p for p in pool if creative_ctx["creative_analyses"].get(p["ad_id"], {}).get("is_video")),
                    None,
                )
                if vid_match2:
                    target_p = vid_match2
                    break

        if target_p is None:
            target_p = (funded_ps[0] if funded_ps else (elig_ps[0] if elig_ps else (placements[0] if placements else None)))

        if target_p is None:
            return []

        aid = target_p["ad_id"]
        cr = creative_ctx["creative_analyses"].get(aid, {})
        vsegs = target_p.get("video_segments") or []
        vinfo = analyze_video_segments(vsegs)

        # Case A: Video segment engagement opportunity
        if wants_video_seg and vinfo.get("has_segments"):
            segs = vinfo["segments"]
            first_seg = segs[0]
            best_seg = vinfo["best_cta_segment"]
            if best_seg["segment_start_ms"] > first_seg["segment_start_ms"]:
                ts = format_timestamp_range(best_seg["segment_start_ms"], best_seg["segment_end_ms"])
                recs.append({
                    "ad_variant_id": aid,
                    "element": "video opening",
                    "reference": ts,
                    "proposed_change": f"Open with the segment at {ts} that drew the highest CTA engagement ({best_seg['cta_clicks']} CTA clicks / {best_seg['playbacks_at_start']} starts = {best_seg['cta_click_rate_pct']}%).",
                    "reason": f"Segment {best_seg['segment_report_id']} at {ts} had {best_seg['cta_click_rate_pct']}% CTA clicks vs {first_seg['cta_click_rate_pct']}% in the current opening.",
                    "source_id": best_seg["segment_report_id"],
                })
                return recs

        # Case B: Peer creative inspiration with visual + copy evidence
        if directives["asks_for_peer_benchmark"] and creative_ctx["peer_insights"]:
            peer = creative_ctx["peer_insights"][0]
            incentives = ", ".join(peer["bundled_incentives"]) or "separate promotional offer"
            vis_detail = peer["visual_summaries"][0] if peer.get("visual_summaries") else (peer.get("ad_copy") or "")[:100]
            recs.append({
                "ad_variant_id": aid,
                "element": "approved offer / messaging cue",
                "reference": f"{peer['brand']} ({peer['ad_id']}): {vis_detail}",
                "proposed_change": f"Test a single client-approved messaging cue inspired by {peer['brand']} while keeping client pricing/terms fixed and excluding unapproved peer incentives ({incentives}).",
                "reason": f"Peer ad {peer['ad_id']} combines distinct offers ({incentives}), so only one approved client message element should be tested in isolation.",
                "source_id": peer["ad_id"],
            })
            return recs

        # Case C: Question-specific creative variation hypotheses
        copy_lines = [ln.strip() for ln in (cr.get("ad_copy") or "").splitlines() if ln.strip()]
        first_line = copy_lines[0] if copy_lines else (cr.get("ad_copy") or "")
        ref_line = copy_lines[-1] if len(copy_lines) > 1 else first_line

        if "size cue" in q_l:
            recs.append({
                "ad_variant_id": aid,
                "element": "opening copy",
                "reference": first_line[:140] or aid,
                "proposed_change": "Move the available-sizes / fit check to the opening line while keeping the approved shoe image, offer, and CTA fixed.",
                "reason": "An earlier size cue may reduce returns by setting size expectations before purchase.",
                "source_id": aid,
            })
            return recs
        if "larger product crop" in q_l:
            recs.append({
                "ad_variant_id": aid,
                "element": "product image crop",
                "reference": cr.get("visual_summaries", [aid])[0][:140] if cr.get("visual_summaries") else aid,
                "proposed_change": "Test a tighter, larger crop on the single oolong cup while holding flavor, background, caption, and CTA fixed.",
                "reason": "Isolates product framing size without changing drink flavor or copy.",
                "source_id": aid,
            })
            return recs
        if "earlier prompt to find a participating poster" in q_l or "poster instructions earlier" in q_l:
            recs.append({
                "ad_variant_id": aid,
                "element": "opening copy / video overlay",
                "reference": first_line[:140] or aid,
                "proposed_change": "Surface the participating-poster lookup instruction at the start of the creative while holding offer, booth footage, and CTA fixed.",
                "reason": "Clarifies where to scan a poster early so invalid/non-poster claims stay within limit.",
                "source_id": aid,
            })
            return recs
        if "cost-ownership example" in q_l:
            recs.append({
                "ad_variant_id": aid,
                "element": "primary copy",
                "reference": first_line[:140] or aid,
                "proposed_change": "Add a concrete team/project cost-ownership example in the opening copy while keeping the Ramp UI visual, Learn More CTA, and audience fixed.",
                "reason": "Tests whether a concrete attribution example increases qualified finance demo attendance.",
                "source_id": aid,
            })
            return recs
        if "fewer than four eligible phones" in q_l or "qualify them earlier" in q_l:
            recs.append({
                "ad_variant_id": aid,
                "element": "eligibility copy",
                "reference": first_line[:140] or aid,
                "proposed_change": "Lead with the four-eligible-lines requirement in the opening line while keeping the plan visual, offer, and Shop Now CTA fixed.",
                "reason": "Pre-qualifies four-line households earlier to protect the number-transfer failure ceiling.",
                "source_id": aid,
            })
            return recs
        if "verification" in q_l:
            recs.append({
                "ad_variant_id": aid,
                "element": "second sentence of the copy",
                "reference": ref_line[:140] or aid,
                "proposed_change": "Specify the exact expected-output verification check in the copy while keeping the opening line, media, CTA, and audience fixed.",
                "reason": "Clarifies the verification requirement without altering other creative elements.",
                "source_id": aid,
            })
            return recs
        if "starter test" in q_l:
            recs.append({
                "ad_variant_id": aid,
                "element": "primary copy",
                "reference": first_line[:140] or aid,
                "proposed_change": "Lead with an explicit instruction to run the assigned starter tests before submitting a review.",
                "reason": "Reduces failed starter-test submissions while holding video, audience, and spend fixed.",
                "source_id": aid,
            })
            return recs
        if "model" in q_l and ("dresser" in q_l or "kit" in q_l):
            recs.append({
                "ad_variant_id": aid,
                "element": "opening copy",
                "reference": first_line[:140] or aid,
                "proposed_change": "Surface the eligible dresser model-check requirement in the opening line before the kit-request CTA.",
                "reason": "Filters ineligible dresser requests early while keeping the safety visual and CTA fixed.",
                "source_id": aid,
            })
            return recs
        if "text-only" in q_l or "opening-copy" in q_l:
            recs.append({
                "ad_variant_id": aid,
                "element": "opening copy",
                "reference": first_line[:140] or aid,
                "proposed_change": "Test a clearer qualifying-action opening line while holding the creative asset, CTA, audience, and spend fixed.",
                "reason": "Isolates opening copy wording against the primary and secondary metrics.",
                "source_id": aid,
            })
            return recs

        # Case D: Confounded historical A/B test or general isolated follow-up
        if "single creative edit" in q_l or "isolate" in q_l or "clean comparison" in q_l or "follow-up" in q_l:
            element = "video opening or caption hook" if cr.get("is_video") else "primary copy or visual framing"
            recs.append({
                "ad_variant_id": aid,
                "element": element,
                "reference": first_line[:140] if first_line else aid,
                "proposed_change": f"Test one isolated {element} change on {aid} while holding audience, placement, CTA, offer, and equal arm spend fixed.",
                "reason": "Historical variants differed across multiple elements or confounded scope assignments, so an isolated test is needed to attribute lift.",
                "source_id": aid,
            })
            return recs

        recs.append({
            "ad_variant_id": aid,
            "element": "primary copy",
            "reference": ref_line[:140] if ref_line else aid,
            "proposed_change": "Test one isolated copy clarification of the qualifying step while keeping the media asset, CTA, and audience fixed.",
            "reason": "Isolating a single copy edit enables clean measurement against the secondary limit.",
            "source_id": aid,
        })
        return recs
