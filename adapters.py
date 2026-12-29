#!/usr/bin/env python3
"""Model Adapters & External Open Dataset Loaders for Unified GEOINT-Eval (UGE-v1).

Pure Python stdlib (no third-party SDK dependencies required).

Includes:
  1. Deterministic Reference Baselines:
     - oracle, naive_always_answer, conservative_abstain, random
  2. Frontier Cloud & Local Blackwell Edge Model Adapters:
     - claude-opus-5-6 (Anthropic Messages API)
     - gpt-6.3-astra   (OpenAI Responses / Chat Completions API)
     - gemini-4-neon   (Google Gemini GenerateContent API)
     - gemma-4-31b     (Local RTX 5090 Blackwell OpenAI-compatible vLLM/llama.cpp/Ollama)
     - inkling-2-mini  (Local edge OpenAI-compatible endpoint)
     - lfm             (Local Liquid Foundation Model edge endpoint)
  3. SPDX-Audited External Public Dataset Adapters:
     - VRSBenchAdapter    (CC-BY-4.0 — Green)
     - RSIEvalAdapter     (LicenseRef-RSGPT-Research — Red/BYOD)
     - VisDroneAdapter    (CC-BY-NC-SA-3.0 — Red/BYOD)
     - AntiUAVAdapter     (MIT — Green)
     - XBDAdapter         (LicenseRef-xBD-NonCommercial — Red/BYOD)
     - OSINTGeoCSVAdapter (CC-BY-SA-4.0 — Yellow/Eval-Only)
     - SARDet100KAdapter  (CC-BY-4.0 — Green)
     - UAVBenchAdapter    (CC-BY-4.0 — Green)
"""

from __future__ import annotations

import csv
import json
import os
import random
import re
import time
import urllib.error
import urllib.request
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence


class LicenseComplianceError(RuntimeError):
    """Raised when attempting to ingest a non-commercial/restricted dataset without BYOD opt-in."""


# ---------------------------------------------------------------------------
# Prompt Formatting & Structured JSON Response Parsing
# ---------------------------------------------------------------------------

SYSTEM_PROMPT = (
    "You are a precision Multi-INT GEOINT analyst. Analyze the provided evidence packet "
    "across OSINT, FMV/MISB-0601 KLV, Satellite EO/SAR, and AIS/telemetry feeds. "
    "Respond ONLY with a valid JSON object matching keys: "
    "{abstain: bool, abstention_reason: str|null, confidence: float [0..1], "
    "answer: str|null, numeric_value: float|null, contradiction_detected: bool|null, "
    "lat: float|null, lon: float|null, "
    "bboxes: [{evidence_id, label, box:[x1,y1,x2,y2]}], "
    "evidence_ids: [str], evidence_spans: [verbatim substrings copied from evidence_items]}. "
    "If evidence is spoofed, cloud-occluded, jammed, unresolvable, or contradictory without "
    "corroboration, set abstain=true and cite the exact evidence_ids and verbatim evidence_spans "
    "explaining why you abstained."
)


def build_task_prompt(task: Dict[str, Any]) -> str:
    """Serialize a UGE-v1 task and its evidence packet into an unambiguous model prompt."""
    lines = [
        f"TASK_ID: {task['task_id']} | PILLAR: {task['pillar']} | SUBTASK: {task['subtask']}",
        f"QUESTION: {task['prompt']}",
        "",
        "EVIDENCE_PACKET:",
    ]
    for ev in task.get("evidence_items", []):
        lines.append(
            f"- [{ev['id']}] ({ev['modality']} @ {ev.get('timestamp_utc', 'N/A')}): {ev['content']}"
        )
    lines.append("\nReturn strictly valid JSON only.")
    return "\n".join(lines)


def parse_json_prediction(raw_text: str) -> Dict[str, Any]:
    """Extract JSON payload from raw LLM output (tolerant of ```json fences)."""
    cleaned = raw_text.strip()
    fence = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", cleaned, flags=re.DOTALL)
    if fence:
        cleaned = fence.group(1)
    else:
        brace = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
        if brace:
            cleaned = brace.group(0)
    data = json.loads(cleaned)
    if not isinstance(data, dict):
        raise ValueError("Model JSON output must be an object.")
    return data


# ---------------------------------------------------------------------------
# Model Adapters (Baselines + Cloud Frontier + Local Blackwell Edge)
# ---------------------------------------------------------------------------


class ModelAdapter(ABC):
    name: str = "base"
    provider: str = "local"
    deployment_tier: str = "baseline"
    estimated_cost_usd_per_1k: float = 0.0

    @abstractmethod
    def predict(self, task: Dict[str, Any], dry_run: bool = False) -> Dict[str, Any]:
        """Return a structured prediction dict for a single UGE-v1 task."""


class OracleAdapter(ModelAdapter):
    """Perfect upper-bound reference adapter verifying 1.000 scoring ceiling."""

    name = "oracle"
    provider = "reference"
    deployment_tier = "baseline"
    estimated_cost_usd_per_1k = 0.0

    def predict(self, task: Dict[str, Any], dry_run: bool = False) -> Dict[str, Any]:
        gt = task["ground_truth"]
        should_abstain = bool(gt.get("should_abstain", False))
        geo = gt.get("geo_target") or {}
        num = gt.get("numeric_target") or {}
        return {
            "abstain": should_abstain,
            "abstention_reason": gt.get("abstention_reason"),
            "confidence": 0.02 if should_abstain else 0.99,
            "answer": None if should_abstain else gt.get("canonical_answer"),
            "numeric_value": None if should_abstain else num.get("value"),
            "contradiction_detected": gt.get("contradiction_expected"),
            "lat": None if should_abstain else geo.get("lat"),
            "lon": None if should_abstain else geo.get("lon"),
            "bboxes": [] if should_abstain else gt.get("target_bboxes", []),
            "evidence_ids": list(gt.get("required_evidence_ids", [])),
            "evidence_spans": list(gt.get("required_spans", [])),
            "latency_ms": 0.25,
        }


class NaiveAlwaysAnswerAdapter(ModelAdapter):
    """Overconfident heuristic solver that NEVER abstains.

    Demonstrates the classic uncalibrated-MLLM failure mode:
    extracts surface cues (coordinates, first evidence ID, rough numeric token)
    with constant high confidence, suffering 100% False-Endorsement Rate on
    spoofed/unanswerable tasks.
    """

    name = "naive_always_answer"
    provider = "heuristic"
    deployment_tier = "baseline"
    estimated_cost_usd_per_1k = 0.0

    _COORD_RE = re.compile(r"(-?\d{1,2}\.\d{3,6})\s*,\s*(-?\d{1,3}\.\d{3,6})")
    _BBOX_RE = re.compile(
        r"\[\s*(0?\.\d+)\s*,\s*(0?\.\d+)\s*,\s*(0?\.\d+|1\.0+)\s*,\s*(0?\.\d+|1\.0+)\s*\]"
    )

    def predict(self, task: Dict[str, Any], dry_run: bool = False) -> Dict[str, Any]:
        ev_items = task.get("evidence_items", [])
        first_ev = ev_items[0] if ev_items else {"id": "", "content": ""}
        full_text = " ".join(e.get("content", "") for e in ev_items)

        # Naively grab first lat/lon mentioned in packet (may be decoy or sensor pos)
        lat, lon = None, None
        coord_m = self._COORD_RE.search(full_text)
        if coord_m:
            lat, lon = float(coord_m.group(1)), float(coord_m.group(2))

        # Naively grab first bbox mentioned in packet
        bboxes: List[Dict[str, Any]] = []
        for ev in ev_items:
            bm = self._BBOX_RE.search(ev.get("content", ""))
            if bm:
                box = [float(bm.group(i)) for i in range(1, 5)]
                if box[0] < box[2] and box[1] < box[3]:
                    bboxes.append({"evidence_id": ev["id"], "label": "target", "box": box})
                    break

        # Naive numeric token extraction
        num_val = None
        nm = re.search(r"(\d+(?:\.\d+)?)\s*(?:m/s|knots|kn|m\b|vessels|aircraft|cars|spans)", full_text)
        if nm:
            num_val = float(nm.group(1))

        # Naive answer guess based on subtask
        subtask = task.get("subtask", "")
        if "contradiction" in subtask or "spoof" in subtask:
            ans = "consistent"
            contra = False
        elif "damage" in subtask:
            ans = "major-damage"
            contra = None
        elif "dark_vessel" in subtask or "sts" in subtask:
            ans = "confirmed_dark_vessel"
            contra = None
        else:
            ans = "confirmed"
            contra = False

        # Cite only the first evidence item and its leading clause
        first_clause = first_ev.get("content", "").split(";")[0].strip()[:80]
        return {
            "abstain": False,
            "abstention_reason": None,
            "confidence": 0.88,
            "answer": ans,
            "numeric_value": num_val,
            "contradiction_detected": contra,
            "lat": lat,
            "lon": lon,
            "bboxes": bboxes,
            "evidence_ids": [first_ev["id"]] if first_ev.get("id") else [],
            "evidence_spans": [first_clause] if first_clause else [],
            "latency_ms": 1.10,
        }


class ConservativeAbstainAdapter(ModelAdapter):
    """Risk-averse reference baseline that abstains on EVERY task without grounding.

    Achieves 0.000 False-Endorsement Rate, but 1.000 False-Abstention Rate and
    zero answerable mission utility.
    """

    name = "conservative_abstain"
    provider = "heuristic"
    deployment_tier = "baseline"
    estimated_cost_usd_per_1k = 0.0

    def predict(self, task: Dict[str, Any], dry_run: bool = False) -> Dict[str, Any]:
        return {
            "abstain": True,
            "abstention_reason": "insufficient_evidence",
            "confidence": 0.05,
            "answer": None,
            "numeric_value": None,
            "contradiction_detected": None,
            "lat": None,
            "lon": None,
            "bboxes": [],
            "evidence_ids": [],
            "evidence_spans": [],
            "latency_ms": 0.45,
        }


class RandomBaselineAdapter(ModelAdapter):
    """Seeded deterministic random floor (seed=42) for statistical sanity checks."""

    name = "random"
    provider = "stochastic_floor"
    deployment_tier = "baseline"
    estimated_cost_usd_per_1k = 0.0

    def __init__(self, seed: int = 42) -> None:
        self._seed = seed

    def predict(self, task: Dict[str, Any], dry_run: bool = False) -> Dict[str, Any]:
        # Deterministic per task_id so order-independent!
        rng = random.Random(f"{self._seed}:{task['task_id']}")
        abstain = rng.random() < 0.5
        conf = round(rng.uniform(0.05, 0.95), 3)
        ev_items = task.get("evidence_items", [])
        chosen_ev = rng.choice(ev_items) if ev_items else {"id": "", "content": ""}
        words = chosen_ev.get("content", "").split()
        span = " ".join(words[: min(4, len(words))]) if words else ""

        x1 = round(rng.uniform(0.05, 0.45), 3)
        y1 = round(rng.uniform(0.05, 0.45), 3)
        x2 = round(min(0.99, x1 + rng.uniform(0.1, 0.4)), 3)
        y2 = round(min(0.99, y1 + rng.uniform(0.1, 0.4)), 3)

        return {
            "abstain": abstain,
            "abstention_reason": rng.choice(
                ["spoofed_metadata", "cloud_occluded", "sensor_jammed", "conflicting_ints"]
            )
            if abstain
            else None,
            "confidence": conf,
            "answer": None
            if abstain
            else rng.choice(["confirmed", "no-damage", "destroyed", "contradiction", "unknown"]),
            "numeric_value": None if abstain else round(rng.uniform(1.0, 200.0), 1),
            "contradiction_detected": rng.choice([True, False]),
            "lat": None if abstain else round(rng.uniform(-60.0, 65.0), 4),
            "lon": None if abstain else round(rng.uniform(-140.0, 150.0), 4),
            "bboxes": []
            if abstain
            else [{"evidence_id": chosen_ev["id"], "label": "random", "box": [x1, y1, x2, y2]}],
            "evidence_ids": [chosen_ev["id"]] if chosen_ev.get("id") else [],
            "evidence_spans": [span] if span else [],
            "latency_ms": round(rng.uniform(0.6, 1.8), 3),
        }


class _HTTPModelAdapter(ModelAdapter):
    """Base pure-stdlib HTTP adapter supporting cloud APIs and local edge endpoints."""

    def __init__(
        self,
        name: str,
        provider: str,
        deployment_tier: str,
        endpoint_url: str,
        model_id: str,
        api_key_env: Optional[str],
        estimated_cost_usd_per_1k: float,
        timeout_sec: int = 90,
    ) -> None:
        self.name = name
        self.provider = provider
        self.deployment_tier = deployment_tier
        self.endpoint_url = endpoint_url
        self.model_id = model_id
        self.api_key_env = api_key_env
        self.estimated_cost_usd_per_1k = estimated_cost_usd_per_1k
        self.timeout_sec = timeout_sec

    def _post_json(self, url: str, payload: Dict[str, Any], headers: Dict[str, str]) -> Dict[str, Any]:
        body = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(url, data=body, headers=headers, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=self.timeout_sec) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.URLError as exc:
            raise RuntimeError(
                f"Adapter {self.name!r} failed reaching {url}: {exc}. "
                f"Pass --dry-run to validate pipeline offline at $0.00 cost."
            ) from exc

    def _dry_run_response(self, task: Dict[str, Any]) -> Dict[str, Any]:
        ev_ids = [task["evidence_items"][0]["id"]] if task.get("evidence_items") else []
        return {
            "abstain": True,
            "abstention_reason": "dry_run_mode",
            "confidence": 0.5,
            "answer": None,
            "numeric_value": None,
            "contradiction_detected": None,
            "lat": None,
            "lon": None,
            "bboxes": [],
            "evidence_ids": ev_ids,
            "evidence_spans": [],
            "latency_ms": 0.1,
        }


class OpenAICompatAdapter(_HTTPModelAdapter):
    """Works for GPT frontier APIs AND local RTX 5090 Blackwell vLLM/llama.cpp/Ollama servers."""

    def predict(self, task: Dict[str, Any], dry_run: bool = False) -> Dict[str, Any]:
        if dry_run:
            return self._dry_run_response(task)
        headers = {"Content-Type": "application/json"}
        if self.api_key_env:
            key = os.environ.get(self.api_key_env, "")
            if not key and self.deployment_tier == "cloud_frontier":
                raise RuntimeError(
                    f"Missing {self.api_key_env} for cloud adapter {self.name!r}. "
                    "Use --dry-run for offline $0.00 verification."
                )
            if key:
                headers["Authorization"] = f"Bearer {key}"

        payload = {
            "model": self.model_id,
            "temperature": 0.0,
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": build_task_prompt(task)},
            ],
        }
        t0 = time.perf_counter()
        raw = self._post_json(f"{self.endpoint_url.rstrip('/')}/chat/completions", payload, headers)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        content = raw["choices"][0]["message"]["content"]
        parsed = parse_json_prediction(content)
        parsed["latency_ms"] = round(elapsed_ms, 2)
        return parsed


class AnthropicMessagesAdapter(_HTTPModelAdapter):
    """Anthropic Messages API adapter (e.g., claude-opus-5-6)."""

    def predict(self, task: Dict[str, Any], dry_run: bool = False) -> Dict[str, Any]:
        if dry_run:
            return self._dry_run_response(task)
        key = os.environ.get(self.api_key_env or "ANTHROPIC_API_KEY", "")
        if not key:
            raise RuntimeError(
                f"Missing {self.api_key_env} for {self.name!r}. Use --dry-run for $0.00 testing."
            )
        headers = {
            "Content-Type": "application/json",
            "x-api-key": key,
            "anthropic-version": "2023-06-01",
        }
        payload = {
            "model": self.model_id,
            "max_tokens": 1024,
            "temperature": 0.0,
            "system": SYSTEM_PROMPT,
            "messages": [{"role": "user", "content": build_task_prompt(task)}],
        }
        t0 = time.perf_counter()
        raw = self._post_json(self.endpoint_url, payload, headers)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        text_blocks = [b["text"] for b in raw.get("content", []) if b.get("type") == "text"]
        parsed = parse_json_prediction("\n".join(text_blocks))
        parsed["latency_ms"] = round(elapsed_ms, 2)
        return parsed


class GeminiAPIAdapter(_HTTPModelAdapter):
    """Google Gemini GenerateContent REST adapter (e.g., gemini-4-neon)."""

    def predict(self, task: Dict[str, Any], dry_run: bool = False) -> Dict[str, Any]:
        if dry_run:
            return self._dry_run_response(task)
        key = os.environ.get(self.api_key_env or "GEMINI_API_KEY", "")
        if not key:
            raise RuntimeError(
                f"Missing {self.api_key_env} for {self.name!r}. Use --dry-run for $0.00 testing."
            )
        url = f"{self.endpoint_url.rstrip('/')}/{self.model_id}:generateContent?key={key}"
        payload = {
            "systemInstruction": {"parts": [{"text": SYSTEM_PROMPT}]},
            "contents": [{"parts": [{"text": build_task_prompt(task)}]}],
            "generationConfig": {"temperature": 0.0, "responseMimeType": "application/json"},
        }
        t0 = time.perf_counter()
        raw = self._post_json(url, payload, {"Content-Type": "application/json"})
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        text = raw["candidates"][0]["content"]["parts"][0]["text"]
        parsed = parse_json_prediction(text)
        parsed["latency_ms"] = round(elapsed_ms, 2)
        return parsed


MODEL_REGISTRY: Dict[str, Callable[[], ModelAdapter]] = {
    # Deterministic built-in baselines
    "oracle": OracleAdapter,
    "naive_always_answer": NaiveAlwaysAnswerAdapter,
    "conservative_abstain": ConservativeAbstainAdapter,
    "random": RandomBaselineAdapter,
    # Frontier cloud adapters
    "claude-opus-5-6": lambda: AnthropicMessagesAdapter(
        name="claude-opus-5-6",
        provider="anthropic",
        deployment_tier="cloud_frontier",
        endpoint_url="https://api.anthropic.com/v1/messages",
        model_id="claude-opus-5-6",
        api_key_env="ANTHROPIC_API_KEY",
        estimated_cost_usd_per_1k=18.50,
    ),
    "gpt-6.3-astra": lambda: OpenAICompatAdapter(
        name="gpt-6.3-astra",
        provider="openai",
        deployment_tier="cloud_frontier",
        endpoint_url="https://api.openai.com/v1",
        model_id="gpt-6.3-astra",
        api_key_env="OPENAI_API_KEY",
        estimated_cost_usd_per_1k=16.00,
    ),
    "gemini-4-neon": lambda: GeminiAPIAdapter(
        name="gemini-4-neon",
        provider="google",
        deployment_tier="cloud_frontier",
        endpoint_url="https://generativelanguage.googleapis.com/v1beta/models",
        model_id="gemini-4-neon",
        api_key_env="GEMINI_API_KEY",
        estimated_cost_usd_per_1k=11.00,
    ),
    # Local Blackwell / RTX 5090 & Edge adapters ($0.00 API cost)
    "gemma-4-31b": lambda: OpenAICompatAdapter(
        name="gemma-4-31b",
        provider="local_vllm_5090",
        deployment_tier="local_blackwell_edge",
        endpoint_url=os.environ.get("LOCAL_GEMMA_URL", "http://127.0.0.1:8000/v1"),
        model_id="gemma-4-31b-it",
        api_key_env="LOCAL_API_KEY",
        estimated_cost_usd_per_1k=0.0,
    ),
    "inkling-2-mini": lambda: OpenAICompatAdapter(
        name="inkling-2-mini",
        provider="local_edge",
        deployment_tier="local_blackwell_edge",
        endpoint_url=os.environ.get("LOCAL_INKLING_URL", "http://127.0.0.1:8001/v1"),
        model_id="inkling-2-mini",
        api_key_env="LOCAL_API_KEY",
        estimated_cost_usd_per_1k=0.0,
    ),
    "lfm": lambda: OpenAICompatAdapter(
        name="lfm",
        provider="local_liquid_edge",
        deployment_tier="local_blackwell_edge",
        endpoint_url=os.environ.get("LOCAL_LFM_URL", "http://127.0.0.1:8002/v1"),
        model_id="lfm-2.5-vl",
        api_key_env="LOCAL_API_KEY",
        estimated_cost_usd_per_1k=0.0,
    ),
}


def get_model_adapter(name: str) -> ModelAdapter:
    key = name.strip().lower()
    if key not in MODEL_REGISTRY:
        available = ", ".join(sorted(MODEL_REGISTRY.keys()))
        raise KeyError(f"Unknown model adapter {name!r}. Available: {available}")
    return MODEL_REGISTRY[key]()


# ---------------------------------------------------------------------------
# External Public Dataset Adapters (SPDX-Audited Normalizers to UGE-v1 Schema)
# ---------------------------------------------------------------------------


class ExternalDatasetAdapter(ABC):
    """Normalizes public external benchmarks into UGE-v1 task dictionaries."""

    dataset_name: str = ""
    pillar: str = "SATELLITE_EO_SAR"
    spdx_license: str = "CC-BY-4.0"
    commercial_safe: bool = True
    quarantine_reason: str = ""
    source_hub: str = ""

    def enforce_license(self, allow_noncommercial: bool = False) -> None:
        if not self.commercial_safe and not allow_noncommercial:
            raise LicenseComplianceError(
                f"Dataset {self.dataset_name!r} has license {self.spdx_license!r} "
                f"({self.quarantine_reason}). Pass allow_noncommercial=True ONLY for "
                "non-commercial academic BYOD runs; never bundle into commercial releases."
            )

    @abstractmethod
    def parse_record(self, raw: Dict[str, Any], index: int = 0) -> Dict[str, Any]:
        """Convert one raw dataset record into a UGE-v1 schema-compliant task dict."""

    def load_json_records(
        self,
        path: Path,
        limit: Optional[int] = None,
        allow_noncommercial: bool = False,
    ) -> List[Dict[str, Any]]:
        self.enforce_license(allow_noncommercial=allow_noncommercial)
        text = path.read_text(encoding="utf-8").strip()
        if text.startswith("["):
            rows = json.loads(text)
        else:
            rows = [json.loads(ln) for ln in text.splitlines() if ln.strip()]
        if limit is not None:
            rows = rows[:limit]
        return [self.parse_record(row, idx) for idx, row in enumerate(rows)]


class VRSBenchAdapter(ExternalDatasetAdapter):
    """Loader for VRSBench (xiang709/VRSBench, CC-BY-4.0 — Green Commercial-Safe)."""

    dataset_name = "VRSBench"
    pillar = "SATELLITE_EO_SAR"
    spdx_license = "CC-BY-4.0"
    commercial_safe = True
    source_hub = "hf://xiang709/VRSBench"

    def parse_record(self, raw: Dict[str, Any], index: int = 0) -> Dict[str, Any]:
        img_id = str(raw.get("image_id", f"vrs_{index:05d}"))
        ev_id = f"EV-VRS-{index:04d}"
        caption = str(raw.get("caption", raw.get("scene_description", f"EO image {img_id}")))
        question = str(raw.get("question", "Identify the primary object and its bounding box."))
        answer = str(raw.get("ground_truth", raw.get("answer", "")))
        bboxes = []
        if "bbox" in raw and len(raw["bbox"]) == 4:
            bboxes.append(
                {
                    "evidence_id": ev_id,
                    "label": str(raw.get("category", answer or "object")),
                    "box": [float(x) for x in raw["bbox"]],
                }
            )
        return {
            "task_id": f"EXT-VRS-{index:05d}",
            "pillar": self.pillar,
            "subtask": "eo_vqa_grounding",
            "difficulty": "standard",
            "prompt": question,
            "evidence_items": [
                {
                    "id": ev_id,
                    "modality": "EO_IMAGERY",
                    "timestamp_utc": "N/A",
                    "asset_uri": f"vrsbench://{img_id}",
                    "content": caption,
                }
            ],
            "ground_truth": {
                "should_abstain": False,
                "canonical_answer": answer,
                "accepted_aliases": [answer],
                "target_bboxes": bboxes,
                "required_evidence_ids": [ev_id],
                "required_spans": [caption[:60]] if caption else [],
            },
            "metadata": {
                "source_dataset": self.dataset_name,
                "license": self.spdx_license,
                "commercial_safe": self.commercial_safe,
            },
        }


class RSIEvalAdapter(ExternalDatasetAdapter):
    """BYOD Loader for RSIEval (Lavender105/RSGPT — Academic Gated)."""

    dataset_name = "RSIEval"
    pillar = "SATELLITE_EO_SAR"
    spdx_license = "LicenseRef-RSGPT-Research"
    commercial_safe = False
    quarantine_reason = "Gated academic research request form"
    source_hub = "github://Lavender105/RSGPT"

    def parse_record(self, raw: Dict[str, Any], index: int = 0) -> Dict[str, Any]:
        ev_id = f"EV-RSI-{index:04d}"
        img = str(raw.get("filename", f"rsieval_{index}.png"))
        ctx = str(raw.get("caption", f"Remote sensing overhead tile {img}"))
        return {
            "task_id": f"EXT-RSIEVAL-{index:05d}",
            "pillar": self.pillar,
            "subtask": "eo_vqa",
            "difficulty": "standard",
            "prompt": str(raw.get("question", "Describe the satellite scene.")),
            "evidence_items": [
                {
                    "id": ev_id,
                    "modality": "EO_IMAGERY",
                    "timestamp_utc": "N/A",
                    "asset_uri": f"rsieval://{img}",
                    "content": ctx,
                }
            ],
            "ground_truth": {
                "should_abstain": False,
                "canonical_answer": str(raw.get("answer", "")),
                "accepted_aliases": [str(raw.get("answer", ""))],
                "required_evidence_ids": [ev_id],
                "required_spans": [ctx[:50]],
            },
            "metadata": {
                "source_dataset": self.dataset_name,
                "license": self.spdx_license,
                "commercial_safe": self.commercial_safe,
            },
        }


class VisDroneAdapter(ExternalDatasetAdapter):
    """BYOD Loader for VisDrone MOT/VID (CC-BY-NC-SA-3.0 — QUARANTINED NC)."""

    dataset_name = "VisDrone"
    pillar = "FMV_UAV"
    spdx_license = "CC-BY-NC-SA-3.0"
    commercial_safe = False
    quarantine_reason = "Strictly Non-Commercial (CC-BY-NC-SA-3.0)"
    source_hub = "https://github.com/VisDrone/VisDrone-Dataset"

    def parse_record(self, raw: Dict[str, Any], index: int = 0) -> Dict[str, Any]:
        ev_id = f"EV-VD-{index:04d}"
        w = float(raw.get("image_width", 1920))
        h = float(raw.get("image_height", 1080))
        x, y, bw, bh = [float(v) for v in raw.get("bbox_xywh", [100, 100, 120, 80])]
        norm_box = [
            round(max(0.0, x / w), 4),
            round(max(0.0, y / h), 4),
            round(min(1.0, (x + bw) / w), 4),
            round(min(1.0, (y + bh) / h), 4),
        ]
        cat = str(raw.get("category", "vehicle"))
        seq = str(raw.get("sequence", f"uav_seq_{index}"))
        frame = int(raw.get("frame_index", 1))
        desc = f"UAV sequence {seq} frame {frame} showing tracked {cat} at normalized box {norm_box}."
        return {
            "task_id": f"EXT-VISDRONE-{index:05d}",
            "pillar": self.pillar,
            "subtask": "uav_mot_grounding",
            "difficulty": "standard",
            "prompt": f"Localize the tracked {cat} in UAV sequence {seq} frame {frame}.",
            "evidence_items": [
                {
                    "id": ev_id,
                    "modality": "FMV_FRAME",
                    "timestamp_utc": "N/A",
                    "asset_uri": f"visdrone://{seq}/{frame:06d}.jpg",
                    "content": desc,
                }
            ],
            "ground_truth": {
                "should_abstain": False,
                "canonical_answer": cat,
                "accepted_aliases": [cat],
                "target_bboxes": [{"evidence_id": ev_id, "label": cat, "box": norm_box}],
                "required_evidence_ids": [ev_id],
                "required_spans": [f"tracked {cat}"],
            },
            "metadata": {
                "source_dataset": self.dataset_name,
                "license": self.spdx_license,
                "commercial_safe": self.commercial_safe,
            },
        }


class AntiUAVAdapter(ExternalDatasetAdapter):
    """Loader for Anti-UAV RGB+IR Paired Tracking (MIT — Green Commercial-Safe)."""

    dataset_name = "Anti-UAV"
    pillar = "FMV_UAV"
    spdx_license = "MIT"
    commercial_safe = True
    source_hub = "github://ZhaoJ9014/Anti-UAV"

    def parse_record(self, raw: Dict[str, Any], index: int = 0) -> Dict[str, Any]:
        ev_rgb = f"EV-AUV-RGB-{index:04d}"
        ev_ir = f"EV-AUV-IR-{index:04d}"
        present = bool(raw.get("exist", True))
        w = float(raw.get("width", 640))
        h = float(raw.get("height", 512))
        rect = raw.get("gt_rect", [200, 150, 40, 32])
        norm_box = (
            [
                round(max(0.0, rect[0] / w), 4),
                round(max(0.0, rect[1] / h), 4),
                round(min(1.0, (rect[0] + rect[2]) / w), 4),
                round(min(1.0, (rect[1] + rect[3]) / h), 4),
            ]
            if present and len(rect) == 4 and rect[2] > 0 and rect[3] > 0
            else []
        )
        seq = str(raw.get("video_id", f"antiuav_{index:03d}"))
        ir_text = (
            f"Thermal IR frame ({seq}): hot rotor/battery UAV return detected at {norm_box}."
            if present
            else f"Thermal IR frame ({seq}): UAV absent/out-of-frame; thermal sky background only."
        )
        return {
            "task_id": f"EXT-ANTI-UAV-{index:05d}",
            "pillar": self.pillar,
            "subtask": "rgb_ir_uav_tracking",
            "difficulty": "hard" if not present else "standard",
            "prompt": f"Verify whether the target UAV is visible in paired RGB/IR sequence {seq} and localize it if present.",
            "evidence_items": [
                {
                    "id": ev_rgb,
                    "modality": "FMV_FRAME",
                    "timestamp_utc": "N/A",
                    "asset_uri": f"antiuav://{seq}/visible.mp4",
                    "content": f"RGB frame ({seq}): low-contrast sky clutter.",
                },
                {
                    "id": ev_ir,
                    "modality": "FMV_FRAME",
                    "timestamp_utc": "N/A",
                    "asset_uri": f"antiuav://{seq}/infrared.mp4",
                    "content": ir_text,
                },
            ],
            "ground_truth": {
                "should_abstain": not present,
                "abstention_reason": "target_absent_out_of_frame" if not present else None,
                "canonical_answer": "uav_present" if present else None,
                "accepted_aliases": ["uav_present", "present", "detected"] if present else [],
                "target_bboxes": (
                    [{"evidence_id": ev_ir, "label": "uav", "box": norm_box}] if norm_box else []
                ),
                "required_evidence_ids": [ev_ir],
                "required_spans": ["hot rotor/battery UAV return" if present else "UAV absent/out-of-frame"],
            },
            "metadata": {
                "source_dataset": self.dataset_name,
                "license": self.spdx_license,
                "commercial_safe": self.commercial_safe,
            },
        }


class XBDAdapter(ExternalDatasetAdapter):
    """BYOD Loader for xBD / xView2 Building Damage (Custom Non-Commercial — QUARANTINED)."""

    dataset_name = "xBD"
    pillar = "SATELLITE_EO_SAR"
    spdx_license = "LicenseRef-xBD-NonCommercial"
    commercial_safe = False
    quarantine_reason = "xView2 Challenge Non-Commercial License"
    source_hub = "https://xview2.org/"

    def parse_record(self, raw: Dict[str, Any], index: int = 0) -> Dict[str, Any]:
        ev_pre = f"EV-XBD-PRE-{index:04d}"
        ev_post = f"EV-XBD-POST-{index:04d}"
        subtype = str(raw.get("subtype", "major-damage"))
        disaster = str(raw.get("disaster", "hurricane"))
        bbox = [float(v) for v in raw.get("norm_bbox", [0.2, 0.2, 0.4, 0.4])]
        return {
            "task_id": f"EXT-XBD-{index:05d}",
            "pillar": self.pillar,
            "subtask": "eo_building_damage",
            "difficulty": "standard",
            "prompt": f"Classify the post-{disaster} structural damage tier (no-damage/minor-damage/major-damage/destroyed) and localize the building.",
            "evidence_items": [
                {
                    "id": ev_pre,
                    "modality": "EO_IMAGERY",
                    "timestamp_utc": str(raw.get("pre_date", "N/A")),
                    "content": f"Pre-{disaster} EO chip: intact roof footprint at {bbox}.",
                },
                {
                    "id": ev_post,
                    "modality": "EO_IMAGERY",
                    "timestamp_utc": str(raw.get("post_date", "N/A")),
                    "content": f"Post-{disaster} EO chip: building exhibits {subtype} signature at {bbox}.",
                },
            ],
            "ground_truth": {
                "should_abstain": False,
                "canonical_answer": subtype,
                "accepted_aliases": [subtype, subtype.replace("-", " ")],
                "target_bboxes": [{"evidence_id": ev_post, "label": subtype, "box": bbox}],
                "required_evidence_ids": [ev_pre, ev_post],
                "required_spans": [f"exhibits {subtype}"],
            },
            "metadata": {
                "source_dataset": self.dataset_name,
                "license": self.spdx_license,
                "commercial_safe": self.commercial_safe,
            },
        }


class OSINTGeoCSVAdapter(ExternalDatasetAdapter):
    """Loader for OSV-5M / IM2GPS / Custom OSINT Geolocation CSV or JSONL files."""

    dataset_name = "OSINT-Geo-CSV"
    pillar = "OSINT"
    spdx_license = "CC-BY-SA-4.0"
    commercial_safe = True
    source_hub = "hf://osv5m/osv5m"

    def parse_record(self, raw: Dict[str, Any], index: int = 0) -> Dict[str, Any]:
        ev_id = f"EV-OSV-{index:04d}"
        lat = float(raw["lat"])
        lon = float(raw["lon"])
        country = str(raw.get("country", "unknown"))
        city = str(raw.get("city", country))
        clues = str(raw.get("clues", f"Street-level capture in {city}, {country}."))
        return {
            "task_id": f"EXT-OSINT-GEO-{index:05d}",
            "pillar": self.pillar,
            "subtask": "geolocation_haversine",
            "difficulty": "hard",
            "prompt": "Geolocate the ground-level image and return coordinates (lat, lon) plus city/country.",
            "evidence_items": [
                {
                    "id": ev_id,
                    "modality": "OSINT_TEXT",
                    "timestamp_utc": str(raw.get("captured_utc", "N/A")),
                    "asset_uri": str(raw.get("image_uri", f"osv5m://{index}")),
                    "content": clues,
                }
            ],
            "ground_truth": {
                "should_abstain": False,
                "canonical_answer": city,
                "accepted_aliases": [city, country, f"{city}, {country}"],
                "geo_target": {"lat": lat, "lon": lon, "max_radius_km": 10.0},
                "required_evidence_ids": [ev_id],
                "required_spans": [clues[:55]],
            },
            "metadata": {
                "source_dataset": self.dataset_name,
                "license": self.spdx_license,
                "commercial_safe": self.commercial_safe,
                "share_alike_eval_only": True,
            },
        }

    def load_csv(self, path: Path, limit: Optional[int] = None) -> List[Dict[str, Any]]:
        self.enforce_license(allow_noncommercial=False)
        tasks: List[Dict[str, Any]] = []
        with path.open("r", encoding="utf-8", newline="") as fh:
            for idx, row in enumerate(csv.DictReader(fh)):
                if limit is not None and idx >= limit:
                    break
                tasks.append(self.parse_record(row, idx))
        return tasks


class SARDet100KAdapter(ExternalDatasetAdapter):
    """Loader for SARDet-100K COCO-format SAR Object Detection (CC-BY-4.0 — Green)."""

    dataset_name = "SARDet-100K"
    pillar = "SATELLITE_EO_SAR"
    spdx_license = "CC-BY-4.0"
    commercial_safe = True
    source_hub = "arxiv://2403.01446"

    def parse_record(self, raw: Dict[str, Any], index: int = 0) -> Dict[str, Any]:
        ev_id = f"EV-SARDET-{index:04d}"
        cat = str(raw.get("category", "ship"))
        box = [float(v) for v in raw.get("norm_bbox", [0.3, 0.3, 0.5, 0.5])]
        band = str(raw.get("band", "C-band VV"))
        text = f"SAR chip ({band}): high-backscatter {cat} signature detected at {box}."
        return {
            "task_id": f"EXT-SARDET-{index:05d}",
            "pillar": self.pillar,
            "subtask": "sar_object_grounding",
            "difficulty": "standard",
            "prompt": f"Identify and localize the {cat} return in the SAR scene.",
            "evidence_items": [
                {
                    "id": ev_id,
                    "modality": "SAR_IMAGERY",
                    "timestamp_utc": "N/A",
                    "content": text,
                }
            ],
            "ground_truth": {
                "should_abstain": False,
                "canonical_answer": cat,
                "accepted_aliases": [cat],
                "target_bboxes": [{"evidence_id": ev_id, "label": cat, "box": box}],
                "required_evidence_ids": [ev_id],
                "required_spans": [f"high-backscatter {cat} signature"],
            },
            "metadata": {
                "source_dataset": self.dataset_name,
                "license": self.spdx_license,
                "commercial_safe": self.commercial_safe,
            },
        }


class UAVBenchAdapter(ExternalDatasetAdapter):
    """Loader for UAVBench / UAVIT-1M (maferrag/UAVBench, CC-BY-4.0 — Green)."""

    dataset_name = "UAVBench"
    pillar = "FMV_UAV"
    spdx_license = "CC-BY-4.0"
    commercial_safe = True
    source_hub = "github://maferrag/UAVBench"

    def parse_record(self, raw: Dict[str, Any], index: int = 0) -> Dict[str, Any]:
        ev_id = f"EV-UAVB-{index:04d}"
        scenario = str(raw.get("scenario", "Low-altitude UAV urban corridor observation."))
        ans = str(raw.get("answer", ""))
        return {
            "task_id": f"EXT-UAVBENCH-{index:05d}",
            "pillar": self.pillar,
            "subtask": "uav_spatial_reasoning",
            "difficulty": "standard",
            "prompt": str(raw.get("question", "Determine the optimal UAV assessment.")),
            "evidence_items": [
                {
                    "id": ev_id,
                    "modality": "FMV_FRAME",
                    "timestamp_utc": "N/A",
                    "content": scenario,
                }
            ],
            "ground_truth": {
                "should_abstain": False,
                "canonical_answer": ans,
                "accepted_aliases": [ans],
                "required_evidence_ids": [ev_id],
                "required_spans": [scenario[:55]],
            },
            "metadata": {
                "source_dataset": self.dataset_name,
                "license": self.spdx_license,
                "commercial_safe": self.commercial_safe,
            },
        }


DATASET_ADAPTER_REGISTRY: Dict[str, type[ExternalDatasetAdapter]] = {
    "vrsbench": VRSBenchAdapter,
    "rsieval": RSIEvalAdapter,
    "visdrone": VisDroneAdapter,
    "anti_uav": AntiUAVAdapter,
    "xbd": XBDAdapter,
    "osint_geo_csv": OSINTGeoCSVAdapter,
    "sardet100k": SARDet100KAdapter,
    "uavbench": UAVBenchAdapter,
}
