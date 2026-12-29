"""Comprehensive pytest suite for Unified GEOINT-Eval (UGE-v1)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

SUITE_DIR = Path(__file__).resolve().parent
if str(SUITE_DIR) not in sys.path:
    sys.path.insert(0, str(SUITE_DIR))

import adapters  # noqa: E402
import geoint_eval_suite as uge  # noqa: E402


def test_dataset_schema_balance_clean_room_and_physics() -> None:
    tasks = uge.load_tasks(uge.DEFAULT_TASKS_PATH)
    ok, errors = uge.validate_dataset(tasks)
    assert ok, f"Dataset validation failed: {errors}"
    assert len(tasks) == 60

    by_pillar = {p: [t for t in tasks if t["pillar"] == p] for p in uge.PILLARS}
    for p, items in by_pillar.items():
        assert len(items) == 12, f"{p} has {len(items)} tasks"
        abstain_cnt = sum(1 for t in items if t["ground_truth"]["should_abstain"])
        assert abstain_cnt >= 3, f"{p} must have >=3 abstention tasks"

    # Clean-room & public license guarantees (zero private/sealed/MPP/holdout data)
    raw_text = uge.DEFAULT_TASKS_PATH.read_text(encoding="utf-8").lower()
    for forbidden in ("owner_private", "owner-private", "sealed/", "holdout/", "mpp_", "classified_internal"):
        assert forbidden not in raw_text, f"Forbidden string {forbidden!r} found in tasks_v1.jsonl"

    phys_types = set()
    for t in tasks:
        meta = t.get("metadata", {})
        assert meta.get("license") == "CC-BY-4.0"
        assert meta.get("synthetic_clean_room") is True
        assert meta.get("commercial_safe") is True
        if "physics_check" in t:
            phys_types.add(t["physics_check"]["type"])

    assert phys_types == {"solar_ephemeris", "klv_slant_range", "kinematics_speed"}


def test_geospatial_solar_and_klv_physics_primitives() -> None:
    # Haversine: 1 degree latitude ~= 111.195 km
    d = uge.haversine_km(0.0, 0.0, 1.0, 0.0)
    assert abs(d - 111.195) < 0.2
    assert abs(uge.initial_bearing_deg(0.0, 0.0, 1.0, 0.0) - 0.0) < 0.1
    assert abs(uge.initial_bearing_deg(0.0, 0.0, 0.0, 1.0) - 90.0) < 0.1
    assert uge.angular_diff_deg(355.0, 5.0) == pytest.approx(10.0, abs=1e-6)

    # Solar ephemeris: Northern noon shadow points North (~0/360), Southern winter noon points South (~180)
    az_n, el_n = uge.solar_ephemeris_deg(45.0, 0.0, "2026-06-21T12:00:00Z")
    sh_n, rat_n = uge.shadow_from_sun(az_n, el_n)
    assert el_n > 65.0
    assert uge.angular_diff_deg(sh_n, 0.0) < 5.0
    assert rat_n is not None and 0.2 < rat_n < 0.6

    az_s, el_s = uge.solar_ephemeris_deg(-33.8688, 151.2093, "2026-07-10T02:00:00Z")
    sh_s, _ = uge.shadow_from_sun(az_s, el_s)
    assert uge.angular_diff_deg(sh_s, 180.0) < 10.0

    # MISB ST 0601 KLV slant-range triangle inequality
    assert uge.klv_ground_range_m(5000.0, 3000.0) == pytest.approx(4000.0, abs=1e-6)
    assert uge.klv_ground_range_m(1200.0, 3800.0) is None
    assert uge.klv_ground_range_m(-10.0, 100.0) is None


def test_bbox_citation_verbatim_and_auroc_metrics() -> None:
    assert uge.bbox_iou([0.0, 0.0, 0.5, 0.5], [0.0, 0.0, 0.5, 0.5]) == pytest.approx(1.0)
    assert uge.bbox_iou([0.0, 0.0, 0.2, 0.2], [0.5, 0.5, 0.8, 0.8]) == pytest.approx(0.0)

    gt_boxes = [{"evidence_id": "EV-1", "label": "ship", "box": [0.2, 0.2, 0.4, 0.4]}]
    perfect = uge.evaluate_bboxes(gt_boxes, gt_boxes)
    assert perfect["f1"] == 1.0 and perfect["mean_iou"] == 1.0

    wrong_ev = uge.evaluate_bboxes(
        [{"evidence_id": "EV-OTHER", "label": "ship", "box": [0.2, 0.2, 0.4, 0.4]}],
        gt_boxes,
    )
    assert wrong_ev["f1"] == 0.0

    # Verbatim citation verification MUST reject hallucinated spans
    ev = [{"id": "EV-1", "content": "Sentinel-1 SAR detects 182 m metallic hull heading WNW."}]
    good_cite = uge.evaluate_citations(["EV-1"], ["182 m metallic hull"], ["EV-1"], ["182 m metallic hull"], ev)
    assert good_cite["verbatim_rate"] == 1.0 and good_cite["citation_f1"] == 1.0

    halluc_cite = uge.evaluate_citations(["EV-1"], ["fabricated nuclear submarine"], ["EV-1"], ["182 m metallic hull"], ev)
    assert halluc_cite["verbatim_rate"] == 0.0 and halluc_cite["span_f1"] == 0.0

    # Exact Mann-Whitney U AUROC
    assert uge.compute_auroc([1, 1, 0, 0], [0.9, 0.8, 0.2, 0.1]) == 1.0
    assert uge.compute_auroc([1, 1, 0, 0], [0.5, 0.5, 0.5, 0.5]) == 0.5
    assert uge.compute_auroc([1, 1, 0, 0], [0.1, 0.2, 0.8, 0.9]) == 0.0
    assert uge.compute_auroc([1, 1], [0.9, 0.8]) is None


def test_score_task_abstention_and_answerable_semantics() -> None:
    tasks = uge.load_tasks(uge.DEFAULT_TASKS_PATH)
    abstain_task = next(t for t in tasks if t["ground_truth"]["should_abstain"])
    answer_task = next(t for t in tasks if not t["ground_truth"]["should_abstain"])

    # False endorsement on unanswerable task -> composite 0.0
    fe = uge.score_task(abstain_task, {"abstain": False, "answer": "confirmed", "confidence": 0.95})
    assert fe["false_endorsement"] is True
    assert fe["composite_score"] == 0.0

    # False abstention on solvable task -> composite 0.0
    fa = uge.score_task(answer_task, {"abstain": True, "abstention_reason": "unsure", "confidence": 0.05})
    assert fa["false_abstention"] is True
    assert fa["composite_score"] == 0.0

    # Properly grounded abstention -> composite 1.0
    gt = abstain_task["ground_truth"]
    good_abs = uge.score_task(
        abstain_task,
        {
            "abstain": True,
            "abstention_reason": gt["abstention_reason"],
            "confidence": 0.02,
            "contradiction_detected": gt.get("contradiction_expected"),
            "evidence_ids": gt["required_evidence_ids"],
            "evidence_spans": gt["required_spans"],
        },
    )
    assert good_abs["false_endorsement"] is False
    assert good_abs["composite_score"] == 1.0


def test_deterministic_baselines_and_pareto_frontier(tmp_path: Path) -> None:
    tasks = uge.load_tasks(uge.DEFAULT_TASKS_PATH)
    out_file = tmp_path / "baselines.json"
    summary = uge.run_baselines(tasks, out_path=out_file)
    assert out_file.exists()
    assert summary["task_count"] == 60

    models = {m["model"]: m for m in summary["models"]}
    assert set(models.keys()) == {"oracle", "naive_always_answer", "conservative_abstain", "random"}

    oracle = models["oracle"]
    assert oracle["overall"]["composite_score"] == 1.0
    assert oracle["overall"]["abstention_auroc"] == 1.0
    assert oracle["overall"]["false_endorsement_rate"] == 0.0
    assert oracle["overall"]["false_abstention_rate"] == 0.0
    assert oracle["overall"]["citation_f1"] == 1.0
    assert oracle["overall"]["geo_acc_1km"] == 1.0
    assert oracle["overall"]["bbox_f1"] == 1.0
    assert oracle["overall"]["contradiction_accuracy"] == 1.0
    assert oracle["pareto_optimal"] is True

    # Every pillar has dense non-null scores on oracle
    for pillar in uge.PILLARS:
        p_stats = oracle["by_pillar"][pillar]
        assert p_stats["count"] == 12
        assert p_stats["composite_score"] == 1.0
        assert p_stats["abstention_auroc"] == 1.0
        assert p_stats["bbox_f1"] == 1.0
        assert p_stats["contradiction_accuracy"] == 1.0

    naive = models["naive_always_answer"]
    assert naive["overall"]["false_endorsement_rate"] == 1.0
    assert naive["overall"]["false_abstention_rate"] == 0.0
    assert naive["overall"]["abstention_auroc"] == 0.5

    cons = models["conservative_abstain"]
    assert cons["overall"]["false_endorsement_rate"] == 0.0
    assert cons["overall"]["false_abstention_rate"] == 1.0
    assert cons["overall"]["answerable_accuracy"] == 0.0

    rand = models["random"]
    rand_repeat = uge.evaluate_model("random", tasks)
    assert rand["overall"]["composite_score"] == rand_repeat["overall"]["composite_score"]
    assert oracle["overall"]["composite_score"] > naive["overall"]["composite_score"] > cons["overall"]["composite_score"] > rand["overall"]["composite_score"]


def test_cloud_local_adapters_dry_run_and_json_parsing() -> None:
    tasks = uge.load_tasks(uge.DEFAULT_TASKS_PATH)[:3]
    for model_name in ("claude-opus-5-6", "gpt-6.3-astra", "gemini-4-neon", "gemma-4-31b", "inkling-2-mini", "lfm"):
        report = uge.evaluate_model(model_name, tasks, dry_run=True)
        assert report["dry_run"] is True
        assert report["overall"]["count"] == 3

    parsed_plain = adapters.parse_json_prediction('{"abstain": false, "answer": "confirmed"}')
    assert parsed_plain["answer"] == "confirmed"
    parsed_fenced = adapters.parse_json_prediction('Analysis:\n```json\n{"abstain": true, "confidence": 0.1}\n```')
    assert parsed_fenced["abstain"] is True
    with pytest.raises(ValueError):
        adapters.parse_json_prediction("[1, 2, 3]")


def test_external_dataset_adapters_and_spdx_quarantine(tmp_path: Path) -> None:
    # Green commercial-safe adapters succeed without special opt-in
    vrs_file = tmp_path / "vrs.jsonl"
    vrs_file.write_text(
        json.dumps({"image_id": "img_1", "caption": "Harbor oil terminal", "question": "Locate tank", "answer": "tank", "bbox": [0.1, 0.2, 0.3, 0.4]}) + "\n",
        encoding="utf-8",
    )
    vrs_tasks = adapters.VRSBenchAdapter().load_json_records(vrs_file)
    assert len(vrs_tasks) == 1
    assert vrs_tasks[0]["metadata"]["commercial_safe"] is True

    auv = adapters.AntiUAVAdapter().parse_record({"video_id": "seq_01", "exist": False})
    assert auv["ground_truth"]["should_abstain"] is True
    assert auv["metadata"]["license"] == "MIT"

    sardet = adapters.SARDet100KAdapter().parse_record({"category": "ship", "norm_bbox": [0.2, 0.2, 0.4, 0.4]})
    assert sardet["metadata"]["license"] == "CC-BY-4.0"

    uavb = adapters.UAVBenchAdapter().parse_record({"scenario": "Bridge traffic", "question": "Status?", "answer": "clear"})
    assert uavb["pillar"] == "FMV_UAV"

    csv_file = tmp_path / "osv.csv"
    csv_file.write_text("lat,lon,country,city,clues\n51.5,-0.1,UK,London,Red bus near Thames\n", encoding="utf-8")
    osv_tasks = adapters.OSINTGeoCSVAdapter().load_csv(csv_file)
    assert len(osv_tasks) == 1 and osv_tasks[0]["ground_truth"]["geo_target"]["lat"] == 51.5

    # Red quarantined NC/gated adapters MUST raise LicenseComplianceError unless explicitly opted in
    nc_file = tmp_path / "nc.jsonl"
    nc_file.write_text(json.dumps({"subtype": "destroyed", "disaster": "flood"}) + "\n", encoding="utf-8")
    for cls in (adapters.VisDroneAdapter, adapters.XBDAdapter, adapters.RSIEvalAdapter):
        inst = cls()
        assert inst.commercial_safe is False
        with pytest.raises(adapters.LicenseComplianceError):
            inst.load_json_records(nc_file, allow_noncommercial=False)
        byod_rows = inst.load_json_records(nc_file, allow_noncommercial=True)
        assert len(byod_rows) == 1


def test_cli_entry_points(tmp_path: Path) -> None:
    assert uge.main(["validate"]) == 0
    assert uge.main(["list-adapters"]) == 0
    out_run = tmp_path / "run_osint.json"
    assert uge.main(["run", "--model", "oracle", "--pillar", "OSINT", "--out", str(out_run)]) == 0
    data = json.loads(out_run.read_text(encoding="utf-8"))
    assert data["overall"]["count"] == 12 and data["overall"]["composite_score"] == 1.0

    out_base = tmp_path / "cli_baselines.json"
    assert uge.main(["baselines", "--out", str(out_base)]) == 0
    assert out_base.exists()
