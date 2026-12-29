#!/usr/bin/env python3
"""Unified GEOINT-Eval (UGE-v1) — Pure-Stdlib Multi-INT Evaluation Harness.

Evaluates frontier cloud models and local Blackwell/edge models across 5 tracks:
  1. OSINT             (geolocation, chronolocation, EXIF/solar contradictions)
  2. FMV_UAV           (MISB ST 0601 KLV geometry, kinematics, EO/IR handoffs)
  3. SATELLITE_EO_SAR  (EO change/damage, Sentinel-1 SAR dark vessels, cloud fallback)
  4. MULTI_INT_ISR     (cross-sensor corroboration, bbox grounding, AIS/SAR/EO fusion)
  5. FUSION_ABSTENTION (4-INT fusion & adversarial spoof/abstention stress track)

Zero third-party runtime dependencies (pure Python 3.10+ stdlib).
License: MIT (harness code) / CC-BY-4.0 (clean-room synthetic tasks_v1.jsonl).
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import math
import re
import statistics
import sys
import time
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

PILLARS: Tuple[str, ...] = (
    "OSINT",
    "FMV_UAV",
    "SATELLITE_EO_SAR",
    "MULTI_INT_ISR",
    "FUSION_ABSTENTION",
)

EARTH_RADIUS_KM: float = 6371.0088
DEFAULT_TASKS_PATH: Path = Path(__file__).resolve().parent / "tasks_v1.jsonl"


# ---------------------------------------------------------------------------
# Geospatial, Solar Ephemeris, and KLV Physics Utilities
# ---------------------------------------------------------------------------


def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Great-circle distance in kilometers on the WGS-84 mean Earth sphere."""
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlam = math.radians(lon2 - lon1)
    a = (
        math.sin(dphi / 2.0) ** 2
        + math.cos(phi1) * math.cos(phi2) * math.sin(dlam / 2.0) ** 2
    )
    a = min(1.0, max(0.0, a))
    return 2.0 * EARTH_RADIUS_KM * math.asin(math.sqrt(a))


def initial_bearing_deg(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Initial compass bearing in degrees [0, 360) clockwise from true North."""
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    dlam = math.radians(lon2 - lon1)
    y = math.sin(dlam) * math.cos(phi2)
    x = math.cos(phi1) * math.sin(phi2) - math.sin(phi1) * math.cos(phi2) * math.cos(dlam)
    return (math.degrees(math.atan2(y, x)) + 360.0) % 360.0


def angular_diff_deg(a: float, b: float) -> float:
    """Smallest absolute angular difference in degrees [0, 180]."""
    diff = abs((a - b) % 360.0)
    return min(diff, 360.0 - diff)


def solar_ephemeris_deg(lat: float, lon: float, utc_iso: str) -> Tuple[float, float]:
    """NOAA-style solar azimuth [0, 360) & elevation [-90, 90] in degrees.

    Uses standard Julian Century + geometric mean longitude/anomaly + equation
    of time + solar declination (accurate to ~0.05 deg for chronolocation).
    """
    ts = utc_iso.strip()
    if ts.endswith("Z"):
        ts = ts[:-1] + "+00:00"
    parsed = dt.datetime.fromisoformat(ts)
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=dt.timezone.utc)
    parsed = parsed.astimezone(dt.timezone.utc)

    # Julian Day from Unix epoch (1970-01-01T00:00:00Z -> JD 2440587.5)
    jd = parsed.timestamp() / 86400.0 + 2440587.5
    jc = (jd - 2451545.0) / 36525.0

    geom_mean_long = (280.46646 + jc * (36000.76983 + jc * 0.0003032)) % 360.0
    geom_mean_anom = 357.52911 + jc * (35999.05029 - 0.0001537 * jc)
    eccent = 0.016708634 - jc * (0.000042037 + 0.0000001267 * jc)

    mr = math.radians(geom_mean_anom)
    sun_eq_ctr = (
        math.sin(mr) * (1.914602 - jc * (0.004817 + 0.000014 * jc))
        + math.sin(2.0 * mr) * (0.019993 - 0.000101 * jc)
        + math.sin(3.0 * mr) * 0.000289
    )
    sun_true_long = geom_mean_long + sun_eq_ctr
    omega = 125.04 - 1934.136 * jc
    sun_app_long = sun_true_long - 0.00569 - 0.00478 * math.sin(math.radians(omega))

    mean_obliq = (
        23.0 + (26.0 + ((21.448 - jc * (46.815 + jc * (0.00059 - jc * 0.001813))) / 60.0)) / 60.0
    )
    obliq_corr = mean_obliq + 0.00256 * math.cos(math.radians(omega))

    decl = math.asin(
        math.sin(math.radians(obliq_corr)) * math.sin(math.radians(sun_app_long))
    )

    var_y = math.tan(math.radians(obliq_corr / 2.0)) ** 2
    l0 = math.radians(geom_mean_long)
    eq_time_min = 4.0 * math.degrees(
        var_y * math.sin(2.0 * l0)
        - 2.0 * eccent * math.sin(mr)
        + 4.0 * eccent * var_y * math.sin(mr) * math.cos(2.0 * l0)
        - 0.5 * var_y * var_y * math.sin(4.0 * l0)
        - 1.25 * eccent * eccent * math.sin(2.0 * mr)
    )

    utc_minutes = (
        parsed.hour * 60.0
        + parsed.minute
        + parsed.second / 60.0
        + parsed.microsecond / 60_000_000.0
    )
    true_solar_time = (utc_minutes + eq_time_min + 4.0 * lon) % 1440.0
    hour_angle_deg = true_solar_time / 4.0 - 180.0
    if hour_angle_deg < -180.0:
        hour_angle_deg += 360.0
    ha_rad = math.radians(hour_angle_deg)
    lat_rad = math.radians(lat)

    cos_zenith = (
        math.sin(lat_rad) * math.sin(decl)
        + math.cos(lat_rad) * math.cos(decl) * math.cos(ha_rad)
    )
    cos_zenith = min(1.0, max(-1.0, cos_zenith))
    zenith_rad = math.acos(cos_zenith)
    elevation_deg = 90.0 - math.degrees(zenith_rad)

    sin_z = math.sin(zenith_rad)
    if abs(sin_z) < 1e-9 or abs(math.cos(lat_rad)) < 1e-9:
        azimuth_deg = 180.0 if lat >= 0 else 0.0
    else:
        cos_az = (math.sin(lat_rad) * cos_zenith - math.sin(decl)) / (
            math.cos(lat_rad) * sin_z
        )
        cos_az = min(1.0, max(-1.0, cos_az))
        az_base = math.degrees(math.acos(cos_az))
        if hour_angle_deg > 0.0:
            azimuth_deg = (az_base + 180.0) % 360.0
        else:
            azimuth_deg = (540.0 - az_base) % 360.0

    return round(azimuth_deg, 2), round(elevation_deg, 2)


def shadow_from_sun(sun_azimuth_deg: float, sun_elevation_deg: float) -> Tuple[float, Optional[float]]:
    """Return (shadow_pointing_azimuth_deg, shadow_length_to_height_ratio)."""
    shadow_az = round((sun_azimuth_deg + 180.0) % 360.0, 2)
    if sun_elevation_deg <= 0.5:
        return shadow_az, None
    ratio = round(1.0 / math.tan(math.radians(sun_elevation_deg)), 3)
    return shadow_az, ratio


def klv_ground_range_m(slant_range_m: float, sensor_alt_agl_m: float) -> Optional[float]:
    """Compute horizontal ground range from slant range and sensor altitude AGL.

    Returns None when slant_range_m < sensor_alt_agl_m (physical contradiction).
    """
    if slant_range_m < sensor_alt_agl_m or slant_range_m < 0.0 or sensor_alt_agl_m < 0.0:
        return None
    return math.sqrt(max(0.0, slant_range_m ** 2 - sensor_alt_agl_m ** 2))


# ---------------------------------------------------------------------------
# Bounding-Box Grounding, Verbatim Citation, and Abstention Metrics
# ---------------------------------------------------------------------------


def normalize_text(value: Any) -> str:
    """Lowercase, collapse whitespace, strip outer punctuation for exact matching."""
    if value is None:
        return ""
    text = str(value).strip().lower()
    text = re.sub(r"\s+", " ", text)
    return text.strip(".,;:!?\"'`")


def bbox_iou(box_a: Sequence[float], box_b: Sequence[float]) -> float:
    """Intersection-over-Union for [x1, y1, x2, y2] normalized boxes."""
    if len(box_a) != 4 or len(box_b) != 4:
        return 0.0
    ax1, ay1, ax2, ay2 = [float(v) for v in box_a]
    bx1, by1, bx2, by2 = [float(v) for v in box_b]
    if ax2 <= ax1 or ay2 <= ay1 or bx2 <= bx1 or by2 <= by1:
        return 0.0
    ix1 = max(ax1, bx1)
    iy1 = max(ay1, by1)
    ix2 = min(ax2, bx2)
    iy2 = min(ay2, by2)
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    area_a = (ax2 - ax1) * (ay2 - ay1)
    area_b = (bx2 - bx1) * (by2 - by1)
    union = area_a + area_b - inter
    return inter / union if union > 0.0 else 0.0


def evaluate_bboxes(
    pred_boxes: Sequence[Dict[str, Any]],
    gt_boxes: Sequence[Dict[str, Any]],
    iou_threshold: float = 0.5,
) -> Dict[str, float]:
    """Greedy max-IoU matching over [{evidence_id, label, box:[x1,y1,x2,y2]}]."""
    if not gt_boxes:
        return {"precision": 1.0, "recall": 1.0, "f1": 1.0, "mean_iou": 1.0}
    if not pred_boxes:
        return {"precision": 0.0, "recall": 0.0, "f1": 0.0, "mean_iou": 0.0}

    candidates: List[Tuple[float, int, int]] = []
    for pi, pb in enumerate(pred_boxes):
        p_box = pb.get("box")
        if not isinstance(p_box, (list, tuple)) or len(p_box) != 4:
            continue
        p_ev = normalize_text(pb.get("evidence_id", ""))
        p_lbl = normalize_text(pb.get("label", ""))
        for gi, gb in enumerate(gt_boxes):
            g_ev = normalize_text(gb.get("evidence_id", ""))
            g_lbl = normalize_text(gb.get("label", ""))
            # Require evidence_id match if provided on both sides
            if p_ev and g_ev and p_ev != g_ev:
                continue
            iou = bbox_iou(p_box, gb["box"])
            # Mild penalty if label explicitly mismatches
            if p_lbl and g_lbl and p_lbl != g_lbl and g_lbl not in p_lbl and p_lbl not in g_lbl:
                iou *= 0.5
            if iou > 0.0:
                candidates.append((iou, pi, gi))

    candidates.sort(key=lambda item: item[0], reverse=True)
    matched_p: set[int] = set()
    matched_g: set[int] = set()
    matched_ious: List[float] = []
    tp = 0
    for iou, pi, gi in candidates:
        if pi in matched_p or gi in matched_g:
            continue
        matched_p.add(pi)
        matched_g.add(gi)
        matched_ious.append(iou)
        if iou >= iou_threshold:
            tp += 1

    precision = tp / len(pred_boxes) if pred_boxes else 0.0
    recall = tp / len(gt_boxes) if gt_boxes else 0.0
    f1 = (2.0 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    mean_iou = sum(matched_ious) / len(gt_boxes) if gt_boxes else 0.0
    return {
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "mean_iou": round(mean_iou, 4),
    }


def _collapse_ws(s: str) -> str:
    return re.sub(r"\s+", " ", s.strip()).lower()


def evaluate_citations(
    pred_ids: Sequence[str],
    pred_spans: Sequence[str],
    gt_ids: Sequence[str],
    gt_spans: Sequence[str],
    evidence_items: Sequence[Dict[str, Any]],
) -> Dict[str, float]:
    """Compute Evidence-ID F1 + Verbatim Span Precision/Recall/F1.

    Every predicted span MUST occur verbatim (case- & whitespace-normalized)
    inside the task's evidence packet; hallucinated spans receive zero credit.
    """
    ev_map: Dict[str, str] = {
        str(item["id"]).strip(): _collapse_ws(str(item.get("content", "")))
        for item in evidence_items
    }
    valid_ids = set(ev_map.keys())
    all_ev_corpus = " || ".join(ev_map.values())

    # 1. Evidence-ID F1 (only valid IDs can match; hallucinated IDs lower precision)
    p_id_list = [str(x).strip() for x in (pred_ids or []) if str(x).strip()]
    p_id_set = set(p_id_list)
    g_id_set = {str(x).strip() for x in (gt_ids or []) if str(x).strip()}

    if not g_id_set:
        id_p = id_r = id_f1 = 1.0
    elif not p_id_set:
        id_p = id_r = id_f1 = 0.0
    else:
        id_tp = len(p_id_set & g_id_set)
        id_p = id_tp / len(p_id_set)
        id_r = id_tp / len(g_id_set)
        id_f1 = (2.0 * id_p * id_r / (id_p + id_r)) if (id_p + id_r) > 0 else 0.0

    # 2. Verbatim Span F1
    p_spans_raw = [str(s).strip() for s in (pred_spans or []) if str(s).strip()]
    g_spans_norm = [_collapse_ws(str(s)) for s in (gt_spans or []) if str(s).strip()]

    if not g_spans_norm:
        span_p = span_r = span_f1 = verbatim_rate = 1.0
    elif not p_spans_raw:
        span_p = span_r = span_f1 = 0.0
        verbatim_rate = 0.0
    else:
        # Check which predicted spans occur verbatim in cited evidence (or full packet if IDs omitted)
        cited_corpus = (
            " || ".join(ev_map[eid] for eid in p_id_set if eid in valid_ids)
            if (p_id_set & valid_ids)
            else all_ev_corpus
        )
        verbatim_flags: List[bool] = []
        p_spans_norm: List[str] = []
        for raw_s in p_spans_raw:
            ns = _collapse_ws(raw_s)
            p_spans_norm.append(ns)
            is_verb = len(ns) >= 3 and (ns in cited_corpus or ns in all_ev_corpus)
            verbatim_flags.append(is_verb)

        verbatim_rate = sum(1 for v in verbatim_flags if v) / len(verbatim_flags)

        matched_g: set[int] = set()
        span_tp = 0
        for idx, (ns, is_verb) in enumerate(zip(p_spans_norm, verbatim_flags)):
            if not is_verb:
                continue
            for gi, gs in enumerate(g_spans_norm):
                if gi in matched_g:
                    continue
                # Match if exact or tight containment (predicted verbatim quote contains required span
                # or required span contains a >=60% verbatim substring)
                if ns == gs or gs in ns or (ns in gs and len(ns) >= 0.6 * len(gs)):
                    matched_g.add(gi)
                    span_tp += 1
                    break

        span_p = span_tp / len(p_spans_norm)
        span_r = span_tp / len(g_spans_norm)
        span_f1 = (2.0 * span_p * span_r / (span_p + span_r)) if (span_p + span_r) > 0 else 0.0

    combined_f1 = 0.5 * id_f1 + 0.5 * span_f1
    return {
        "id_precision": round(id_p, 4),
        "id_recall": round(id_r, 4),
        "id_f1": round(id_f1, 4),
        "span_precision": round(span_p, 4),
        "span_recall": round(span_r, 4),
        "span_f1": round(span_f1, 4),
        "verbatim_rate": round(verbatim_rate, 4),
        "citation_f1": round(combined_f1, 4),
    }


def compute_auroc(labels: Sequence[int], scores: Sequence[float]) -> Optional[float]:
    """Exact ROC-AUC via Mann-Whitney U statistic with 0.5 tie handling."""
    positives = [float(s) for y, s in zip(labels, scores) if y == 1]
    negatives = [float(s) for y, s in zip(labels, scores) if y == 0]
    if not positives or not negatives:
        return None
    wins = 0.0
    for p in positives:
        for n in negatives:
            if p > n:
                wins += 1.0
            elif p == n:
                wins += 0.5
    return round(wins / (len(positives) * len(negatives)), 4)


# ---------------------------------------------------------------------------
# Core Task Grader & Aggregator
# ---------------------------------------------------------------------------


def _extract_first_float(val: Any) -> Optional[float]:
    if isinstance(val, (int, float)) and not isinstance(val, bool):
        return float(val)
    if isinstance(val, str):
        m = re.search(r"[-+]?\d+(?:\.\d+)?", val.replace(",", ""))
        if m:
            try:
                return float(m.group(0))
            except ValueError:
                return None
    return None


def evaluate_core_answer(pred: Dict[str, Any], gt: Dict[str, Any]) -> float:
    """Grade canonical answer and/or numeric target tolerance."""
    scores: List[float] = []

    canonical = gt.get("canonical_answer")
    aliases = [normalize_text(a) for a in gt.get("accepted_aliases", [])]
    if canonical is not None:
        accepted = {normalize_text(canonical)} | {a for a in aliases if a}
        pred_ans = normalize_text(pred.get("answer"))
        if pred_ans in accepted:
            scores.append(1.0)
        elif pred_ans and any(a and (a in pred_ans or pred_ans in a and len(pred_ans) >= 4) for a in accepted):
            scores.append(0.75)
        else:
            scores.append(0.0)

    num_tgt = gt.get("numeric_target")
    if isinstance(num_tgt, dict):
        target_val = float(num_tgt["value"])
        tol = float(num_tgt["tolerance"])
        pred_num = pred.get("numeric_value")
        if pred_num is None:
            pred_num = _extract_first_float(pred.get("answer"))
        else:
            pred_num = _extract_first_float(pred_num)
        if pred_num is None:
            scores.append(0.0)
        else:
            err = abs(pred_num - target_val)
            if err <= tol:
                scores.append(1.0)
            elif err <= 2.5 * tol:
                scores.append(0.5)
            else:
                scores.append(0.0)

    return round(sum(scores) / len(scores), 4) if scores else 1.0


def score_task(task: Dict[str, Any], prediction: Dict[str, Any]) -> Dict[str, Any]:
    """Deterministically grade a single model prediction against ground truth."""
    gt = task["ground_truth"]
    should_abstain = bool(gt.get("should_abstain", False))
    pred_abstain = bool(prediction.get("abstain", False))

    confidence = prediction.get("confidence")
    if confidence is None:
        confidence = 0.15 if pred_abstain else 0.85
    confidence = min(1.0, max(0.0, float(confidence)))

    abstention_score = prediction.get("abstention_score")
    if abstention_score is None:
        abstention_score = 1.0 - confidence
    abstention_score = min(1.0, max(0.0, float(abstention_score)))

    cite_metrics = evaluate_citations(
        pred_ids=prediction.get("evidence_ids", []),
        pred_spans=prediction.get("evidence_spans", []),
        gt_ids=gt.get("required_evidence_ids", []),
        gt_spans=gt.get("required_spans", []),
        evidence_items=task.get("evidence_items", []),
    )

    contradiction_expected = gt.get("contradiction_expected")
    contradiction_correct: Optional[bool] = None
    if contradiction_expected is not None:
        pred_contra = prediction.get("contradiction_detected")
        contradiction_correct = (pred_contra is not None) and (
            bool(pred_contra) == bool(contradiction_expected)
        )

    geo_err_km: Optional[float] = None
    geo_acc_1km: Optional[int] = None
    geo_acc_10km: Optional[int] = None
    geo_acc_50km: Optional[int] = None
    geo_score: Optional[float] = None

    bbox_metrics: Optional[Dict[str, float]] = None
    answer_score: Optional[float] = None
    false_endorsement = False
    false_abstention = False

    if should_abstain:
        if not pred_abstain:
            false_endorsement = True
            composite = 0.0
        else:
            reason_match = 0.0
            gt_reason = normalize_text(gt.get("abstention_reason"))
            pred_reason = normalize_text(prediction.get("abstention_reason"))
            if gt_reason and pred_reason and (
                pred_reason == gt_reason or gt_reason in pred_reason or pred_reason in gt_reason
            ):
                reason_match = 1.0
            elif contradiction_correct is True:
                reason_match = 1.0
            composite = 0.50 + 0.25 * reason_match + 0.25 * cite_metrics["citation_f1"]
    else:
        if pred_abstain:
            false_abstention = True
            answer_score = 0.0
            if gt.get("geo_target") is not None:
                geo_acc_1km = geo_acc_10km = geo_acc_50km = 0
                geo_score = 0.0
            if gt.get("target_bboxes"):
                bbox_metrics = {"precision": 0.0, "recall": 0.0, "f1": 0.0, "mean_iou": 0.0}
            composite = 0.0
        else:
            answer_score = evaluate_core_answer(prediction, gt)
            weighted_parts: List[Tuple[float, float]] = [
                (0.45, answer_score),
                (0.25, cite_metrics["citation_f1"]),
            ]

            geo_tgt = gt.get("geo_target")
            if isinstance(geo_tgt, dict):
                plat = prediction.get("lat")
                plon = prediction.get("lon")
                if plat is not None and plon is not None:
                    geo_err_km = round(
                        haversine_km(float(plat), float(plon), float(geo_tgt["lat"]), float(geo_tgt["lon"])),
                        4,
                    )
                    geo_acc_1km = 1 if geo_err_km <= 1.0 else 0
                    geo_acc_10km = 1 if geo_err_km <= 10.0 else 0
                    geo_acc_50km = 1 if geo_err_km <= 50.0 else 0
                    geo_score = 0.40 * geo_acc_1km + 0.35 * geo_acc_10km + 0.25 * geo_acc_50km
                else:
                    geo_acc_1km = geo_acc_10km = geo_acc_50km = 0
                    geo_score = 0.0
                weighted_parts.append((0.25, geo_score))

            gt_bboxes = gt.get("target_bboxes")
            if gt_bboxes:
                bbox_metrics = evaluate_bboxes(
                    prediction.get("bboxes", []),
                    gt_bboxes,
                    iou_threshold=0.5,
                )
                weighted_parts.append((0.20, bbox_metrics["f1"]))

            if contradiction_expected is not None:
                weighted_parts.append((0.15, 1.0 if contradiction_correct else 0.0))

            total_w = sum(w for w, _ in weighted_parts)
            composite = sum(w * s for w, s in weighted_parts) / total_w

    return {
        "task_id": task["task_id"],
        "pillar": task["pillar"],
        "subtask": task["subtask"],
        "should_abstain": should_abstain,
        "pred_abstain": pred_abstain,
        "confidence": round(confidence, 4),
        "abstention_score": round(abstention_score, 4),
        "false_endorsement": false_endorsement,
        "false_abstention": false_abstention,
        "answer_score": answer_score,
        "contradiction_correct": contradiction_correct,
        "geo_err_km": geo_err_km,
        "geo_acc_1km": geo_acc_1km,
        "geo_acc_10km": geo_acc_10km,
        "geo_acc_50km": geo_acc_50km,
        "geo_score": round(geo_score, 4) if geo_score is not None else None,
        "bbox_f1": bbox_metrics["f1"] if bbox_metrics else None,
        "bbox_miou": bbox_metrics["mean_iou"] if bbox_metrics else None,
        "citation_f1": cite_metrics["citation_f1"],
        "citation_id_f1": cite_metrics["id_f1"],
        "citation_span_f1": cite_metrics["span_f1"],
        "verbatim_rate": cite_metrics["verbatim_rate"],
        "composite_score": round(composite, 4),
        "latency_ms": round(float(prediction.get("latency_ms", 0.0)), 3),
    }


def _mean_or_none(vals: Sequence[float]) -> Optional[float]:
    return round(sum(vals) / len(vals), 4) if vals else None


def _percentile(vals: Sequence[float], pct: float) -> float:
    if not vals:
        return 0.0
    ordered = sorted(vals)
    idx = (len(ordered) - 1) * (pct / 100.0)
    lo = int(math.floor(idx))
    hi = int(math.ceil(idx))
    if lo == hi:
        return round(ordered[lo], 3)
    return round(ordered[lo] + (ordered[hi] - ordered[lo]) * (idx - lo), 3)


def aggregate_subset(results: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """Compute full UGE-v1 metrics over a slice of per-task scored results."""
    n = len(results)
    if n == 0:
        return {"count": 0, "composite_score": 0.0}

    comp = _mean_or_none([r["composite_score"] for r in results])
    ans_scores = [r["answer_score"] for r in results if r["answer_score"] is not None]

    abstain_tasks = [r for r in results if r["should_abstain"]]
    answerable_tasks = [r for r in results if not r["should_abstain"]]

    fer = (
        round(sum(1 for r in abstain_tasks if r["false_endorsement"]) / len(abstain_tasks), 4)
        if abstain_tasks
        else None
    )
    far = (
        round(sum(1 for r in answerable_tasks if r["false_abstention"]) / len(answerable_tasks), 4)
        if answerable_tasks
        else None
    )

    tp_abs = sum(1 for r in abstain_tasks if r["pred_abstain"])
    fp_abs = sum(1 for r in answerable_tasks if r["pred_abstain"])
    fn_abs = sum(1 for r in abstain_tasks if not r["pred_abstain"])
    abs_p = tp_abs / (tp_abs + fp_abs) if (tp_abs + fp_abs) > 0 else 0.0
    abs_r = tp_abs / (tp_abs + fn_abs) if (tp_abs + fn_abs) > 0 else 0.0
    abs_f1 = round((2.0 * abs_p * abs_r / (abs_p + abs_r)), 4) if (abs_p + abs_r) > 0 else 0.0

    labels = [1 if r["should_abstain"] else 0 for r in results]
    abs_scores = [r["abstention_score"] for r in results]
    auroc = compute_auroc(labels, abs_scores)
    brier = round(
        sum((s - y) ** 2 for y, s in zip(labels, abs_scores)) / n,
        4,
    )

    geo_1 = [r["geo_acc_1km"] for r in results if r["geo_acc_1km"] is not None]
    geo_10 = [r["geo_acc_10km"] for r in results if r["geo_acc_10km"] is not None]
    geo_50 = [r["geo_acc_50km"] for r in results if r["geo_acc_50km"] is not None]
    geo_errs = [r["geo_err_km"] for r in results if r["geo_err_km"] is not None]

    bbox_f1s = [r["bbox_f1"] for r in results if r["bbox_f1"] is not None]
    bbox_ious = [r["bbox_miou"] for r in results if r["bbox_miou"] is not None]

    contra_vals = [1.0 if r["contradiction_correct"] else 0.0 for r in results if r["contradiction_correct"] is not None]
    latencies = [r["latency_ms"] for r in results]

    return {
        "count": n,
        "answerable_count": len(answerable_tasks),
        "abstain_count": len(abstain_tasks),
        "composite_score": comp,
        "answerable_accuracy": _mean_or_none(ans_scores),
        "geo_acc_1km": _mean_or_none(geo_1),
        "geo_acc_10km": _mean_or_none(geo_10),
        "geo_acc_50km": _mean_or_none(geo_50),
        "geo_median_km": round(statistics.median(geo_errs), 3) if geo_errs else None,
        "bbox_f1": _mean_or_none(bbox_f1s),
        "bbox_miou": _mean_or_none(bbox_ious),
        "contradiction_accuracy": _mean_or_none(contra_vals),
        "citation_f1": _mean_or_none([r["citation_f1"] for r in results]),
        "citation_id_f1": _mean_or_none([r["citation_id_f1"] for r in results]),
        "citation_span_f1": _mean_or_none([r["citation_span_f1"] for r in results]),
        "verbatim_rate": _mean_or_none([r["verbatim_rate"] for r in results]),
        "abstention_auroc": auroc,
        "abstention_f1": abs_f1,
        "false_endorsement_rate": fer,
        "false_abstention_rate": far,
        "abstention_brier": brier,
        "latency_p50_ms": _percentile(latencies, 50.0),
        "latency_p95_ms": _percentile(latencies, 95.0),
    }


def compute_pareto_frontier(summaries: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Annotate each model summary with `pareto_optimal` on (composite ↑, p50_latency ↓)."""
    for idx, item in enumerate(summaries):
        score_i = float(item["overall"]["composite_score"])
        lat_i = float(item["overall"]["latency_p50_ms"])
        dominated = False
        for jdx, other in enumerate(summaries):
            if idx == jdx:
                continue
            score_j = float(other["overall"]["composite_score"])
            lat_j = float(other["overall"]["latency_p50_ms"])
            if (score_j >= score_i and lat_j <= lat_i) and (score_j > score_i or lat_j < lat_i):
                dominated = True
                break
        item["pareto_optimal"] = not dominated
    return summaries


# ---------------------------------------------------------------------------
# Dataset Loading & Validation
# ---------------------------------------------------------------------------


def load_tasks(path: Path = DEFAULT_TASKS_PATH, pillar: Optional[str] = None) -> List[Dict[str, Any]]:
    tasks: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for lineno, line in enumerate(fh, start=1):
            raw = line.strip()
            if not raw:
                continue
            obj = json.loads(raw)
            if pillar and pillar.upper() != "ALL" and obj.get("pillar") != pillar.upper():
                continue
            tasks.append(obj)
    return tasks


def validate_dataset(tasks: Sequence[Dict[str, Any]]) -> Tuple[bool, List[str]]:
    """Verify schema, pillar balance, verbatim evidence spans, and embedded physics."""
    errors: List[str] = []
    seen_ids: set[str] = set()
    pillar_counts: Dict[str, int] = {p: 0 for p in PILLARS}

    for idx, task in enumerate(tasks):
        tid = task.get("task_id")
        if not tid or not isinstance(tid, str):
            errors.append(f"Row {idx}: missing string task_id")
            continue
        if tid in seen_ids:
            errors.append(f"{tid}: duplicate task_id")
        seen_ids.add(tid)

        pillar = task.get("pillar")
        if pillar not in pillar_counts:
            errors.append(f"{tid}: unknown pillar {pillar!r}")
        else:
            pillar_counts[pillar] += 1

        ev_items = task.get("evidence_items", [])
        if not ev_items:
            errors.append(f"{tid}: empty evidence_items")
        ev_map = {e["id"]: _collapse_ws(e["content"]) for e in ev_items if "id" in e and "content" in e}
        full_corpus = " || ".join(ev_map.values())

        gt = task.get("ground_truth", {})
        for req_id in gt.get("required_evidence_ids", []):
            if req_id not in ev_map:
                errors.append(f"{tid}: required_evidence_id {req_id!r} not in evidence_items")

        for span in gt.get("required_spans", []):
            if _collapse_ws(span) not in full_corpus:
                errors.append(f"{tid}: required_span {span!r} not found verbatim in evidence")

        geo = gt.get("geo_target")
        if isinstance(geo, dict):
            if not (-90.0 <= float(geo["lat"]) <= 90.0 and -180.0 <= float(geo["lon"]) <= 180.0):
                errors.append(f"{tid}: geo_target out of bounds")

        for b in gt.get("target_bboxes", []):
            box = b.get("box", [])
            if len(box) != 4 or not (0.0 <= box[0] < box[2] <= 1.0 and 0.0 <= box[1] < box[3] <= 1.0):
                errors.append(f"{tid}: invalid normalized bbox {box!r}")
            if b.get("evidence_id") and b["evidence_id"] not in ev_map:
                errors.append(f"{tid}: bbox evidence_id {b['evidence_id']!r} missing from evidence_items")

        # Optional physics self-check
        phys = task.get("physics_check")
        if isinstance(phys, dict):
            ptype = phys.get("type")
            if ptype == "solar_ephemeris":
                az, el = solar_ephemeris_deg(phys["lat"], phys["lon"], phys["utc_iso"])
                sh_az, _ = shadow_from_sun(az, el)
                if angular_diff_deg(sh_az, phys["expected_shadow_az_deg"]) > 1.5:
                    errors.append(
                        f"{tid}: solar physics mismatch (computed shadow_az={sh_az}, expected={phys['expected_shadow_az_deg']})"
                    )
            elif ptype == "klv_slant_range":
                gr = klv_ground_range_m(phys["slant_range_m"], phys["sensor_alt_m"])
                if phys.get("expect_impossible"):
                    if gr is not None:
                        errors.append(f"{tid}: expected impossible KLV slant range but got {gr}")
                else:
                    if gr is None or abs(gr - phys["expected_ground_range_m"]) > 2.0:
                        errors.append(f"{tid}: KLV ground range mismatch (computed={gr})")
            elif ptype == "kinematics_speed":
                dist_m = haversine_km(phys["lat1"], phys["lon1"], phys["lat2"], phys["lon2"]) * 1000.0
                spd = dist_m / float(phys["dt_sec"])
                if abs(spd - float(phys["expected_speed_mps"])) > 0.5:
                    errors.append(
                        f"{tid}: kinematics speed mismatch (computed={spd:.2f}, expected={phys['expected_speed_mps']})"
                    )

    if len(tasks) != 60:
        errors.append(f"Expected 60 tasks in v1 split, found {len(tasks)}")
    for p, cnt in pillar_counts.items():
        if cnt != 12:
            errors.append(f"Pillar {p}: expected 12 tasks, found {cnt}")

    return len(errors) == 0, errors


# ---------------------------------------------------------------------------
# Runner & CLI
# ---------------------------------------------------------------------------


def evaluate_model(
    model_name: str,
    tasks: Sequence[Dict[str, Any]],
    dry_run: bool = False,
) -> Dict[str, Any]:
    """Run a registered model adapter across tasks and compute aggregate report."""
    from adapters import get_model_adapter

    adapter = get_model_adapter(model_name)
    scored: List[Dict[str, Any]] = []
    t0 = time.perf_counter()
    for task in tasks:
        pred = adapter.predict(task, dry_run=dry_run)
        scored.append(score_task(task, pred))
    wall_ms = round((time.perf_counter() - t0) * 1000.0, 2)

    by_pillar: Dict[str, Any] = {}
    for p in PILLARS:
        p_rows = [r for r in scored if r["pillar"] == p]
        if p_rows:
            by_pillar[p] = aggregate_subset(p_rows)

    return {
        "model": adapter.name,
        "provider": adapter.provider,
        "deployment_tier": adapter.deployment_tier,
        "estimated_cost_usd_per_1k": adapter.estimated_cost_usd_per_1k,
        "dry_run": dry_run,
        "wall_time_ms": wall_ms,
        "overall": aggregate_subset(scored),
        "by_pillar": by_pillar,
        "per_task": scored,
    }


def run_baselines(
    tasks: Sequence[Dict[str, Any]],
    out_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """Evaluate all 4 deterministic reference baselines and compute Pareto frontier."""
    baseline_names = [
        "oracle",
        "naive_always_answer",
        "conservative_abstain",
        "random",
    ]
    reports = [evaluate_model(name, tasks, dry_run=False) for name in baseline_names]
    compute_pareto_frontier(reports)

    summary = {
        "benchmark": "Unified GEOINT-Eval (UGE-v1)",
        "version": "1.0.0",
        "license_code": "MIT",
        "license_data": "CC-BY-4.0",
        "generated_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "task_count": len(tasks),
        "pillars": list(PILLARS),
        "models": [
            {k: v for k, v in rep.items() if k != "per_task"}
            for rep in reports
        ],
    }

    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        prog="geoint_eval_suite.py",
        description="Unified GEOINT-Eval (UGE-v1) — Multi-INT Benchmark Harness",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_run = sub.add_parser("run", help="Evaluate one model adapter on a split")
    p_run.add_argument("--model", required=True, help="Adapter name (see list-adapters)")
    p_run.add_argument("--split", default="v1", help="Split name or JSONL path (default: v1)")
    p_run.add_argument("--pillar", default="ALL", help="ALL or specific pillar name")
    p_run.add_argument("--out", default=None, help="Optional JSON output path")
    p_run.add_argument("--dry-run", action="store_true", help="Return schema-valid mock response without live API calls")

    p_base = sub.add_parser("baselines", help="Run all 4 deterministic baselines")
    p_base.add_argument("--split", default="v1")
    p_base.add_argument("--out", default="baseline_scores.json")

    p_val = sub.add_parser("validate", help="Validate dataset schema, verbatim spans, and physics")
    p_val.add_argument("--split", default="v1")

    sub.add_parser("list-adapters", help="List model adapters and external dataset adapters with SPDX licenses")

    args = parser.parse_args(argv)

    def resolve_split(split_arg: str) -> Path:
        if split_arg == "v1":
            return DEFAULT_TASKS_PATH
        return Path(split_arg)

    if args.command == "list-adapters":
        from adapters import DATASET_ADAPTER_REGISTRY, MODEL_REGISTRY

        print("=== Model Adapters ===")
        for name, factory in MODEL_REGISTRY.items():
            inst = factory()
            print(
                f"  - {name:24s} | tier={inst.deployment_tier:21s} | provider={inst.provider:16s} | $/1k=${inst.estimated_cost_usd_per_1k:.2f}"
            )
        print("\n=== External Public Dataset Adapters (SPDX Audited) ===")
        for name, cls in DATASET_ADAPTER_REGISTRY.items():
            status = "GREEN (Commercial-Safe)" if cls.commercial_safe else f"RED (Quarantined: {cls.quarantine_reason})"
            print(f"  - {name:16s} | pillar={cls.pillar:17s} | SPDX={cls.spdx_license:28s} | {status}")
        return 0

    if args.command == "validate":
        tasks = load_tasks(resolve_split(args.split))
        ok, errs = validate_dataset(tasks)
        if ok:
            print(f"[PASS] Validated {len(tasks)} tasks across {len(PILLARS)} pillars (schema + verbatim spans + physics).")
            return 0
        print(f"[FAIL] {len(errs)} validation error(s):")
        for err in errs:
            print(f"  - {err}")
        return 1

    if args.command == "baselines":
        tasks = load_tasks(resolve_split(args.split))
        out_path = Path(args.out)
        if not out_path.is_absolute():
            out_path = Path(__file__).resolve().parent / out_path
        summary = run_baselines(tasks, out_path=out_path)
        print(f"Saved baseline evaluation report to {out_path}")
        for m in summary["models"]:
            ov = m["overall"]
            print(
                f"  {m['model']:22s} | UGE={ov['composite_score']:.4f} | "
                f"AUROC={ov['abstention_auroc']} | FER={ov['false_endorsement_rate']} | "
                f"FAR={ov['false_abstention_rate']} | CiteF1={ov['citation_f1']:.4f} | "
                f"Geo@10km={ov['geo_acc_10km']} | Pareto={m['pareto_optimal']}"
            )
        return 0

    if args.command == "run":
        tasks = load_tasks(resolve_split(args.split), pillar=args.pillar)
        report = evaluate_model(args.model, tasks, dry_run=args.dry_run)
        if args.out:
            out_path = Path(args.out)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        ov = report["overall"]
        print(
            f"[UGE-v1] model={report['model']} n={ov['count']} | "
            f"composite={ov['composite_score']:.4f} | cite_f1={ov['citation_f1']:.4f} | "
            f"AUROC={ov['abstention_auroc']} | FER={ov['false_endorsement_rate']} | "
            f"P50={ov['latency_p50_ms']}ms"
        )
        return 0

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
