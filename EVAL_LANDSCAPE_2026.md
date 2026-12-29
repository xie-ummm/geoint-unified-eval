# Unified GEOINT Eval Landscape & Frontier Gap Analysis (Late 2026)

**Scope:** Clean-room survey of public benchmarks across **OSINT**, **Satellite EO/SAR**, **FMV/UAV Aerial Video**, and **Multi-INT ISR / Grounded Abstention**, plus an actionable **Reuse vs. Expand vs. Build-New Matrix** with SPDX license compliance audit.  
**Clean-Room Guarantee:** 100% open/public literature & synthetic benchmark specification (`$0.00` spend, zero private/held-out data). Designed for both rapid internal iteration and open publication (MSU / public GitHub Pages leaderboard).

---

## 1. Executive Summary

By late 2026, multimodal AI evaluation across geospatial and intelligence domains has grown rapidly—but remains fractured into **four disconnected academic silos**:

1. **OSINT & Street-Level Geolocation** tests pixel-to-coordinate estimation (`OSV-5M`, `GeoComp`, `EarthWhere`, `OSINTBench`), but almost never tests quantitative *chronolocation* (solar azimuth/elevation vs. claimed UTC/EXIF) or deliberate metadata spoofing.
2. **Satellite Remote Sensing (EO + SAR)** has matured from toy VQA (`RSIEval`) into massive vision-language suites (`VRSBench`, `GEOBench-VLM`, `XLRS-Bench`, `RSHR-Bench`, `SARChat-2M`, `SARDet-100K`), yet treats EO and SAR mostly as isolated single-frame classification/captioning problems rather than cross-sensor operational corroboration.
3. **FMV / UAV / Aerial Video** provides rich object detection and RGB/IR tracking (`Anti-UAV`, `UAVDT`, `VisDrone`, `UAVBench`), yet **zero** mainstream VLM benchmarks integrate **MISB ST 0601 / STANAG 4609 KLV telemetry packets** (sensor altitude, slant range, gimbal angles, corner footprints) with multi-frame target kinematics and handoff verification.
4. **Multi-INT ISR & Trustworthy Abstention** has early text-only (`AbstentionBench`) and single-sensor RS (`RSAJEV`, `MM-AQA`) prototypes, while real multi-INT exercises (e.g., Project Convergence) remain classified/proprietary—leaving a wide-open public benchmark void.

**Strategic Conclusion:** Do **not** reinvent single-image satellite VQA or street-view localization from scratch. **Reuse** permissive `CC-BY-4.0` / `MIT` / `Apache-2.0` datasets (`VRSBench`, `Anti-UAV`, `UAVBench`, `SARDet-100K`, `SARChat-2M`, `BigEarthNet-MM`, `Sen1Floods11`, `GEO-Bench-2`), **Quarantine** non-commercial (`NC`) or restricted datasets (`VisDrone`, `DroneCrowd`, `Okutama-Action`, `XLRS-Bench`, `xBD`, `xView3`, `MSTAR`, `AbstentionBench`) from commercial training/redistribution, and **Build New** around the **5 Frontier Gaps** in **Unified GEOINT-Eval (UGE-v1)**.

---

## 2. Domain-by-Domain Survey (Late 2026)

### Pillar 1: OSINT / Geolocation / Chronolocation / Verification

| Benchmark / Dataset | Core Capability Tested | Scale | Hub / Source | License / SPDX | Key Limitation |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **OSV-5M** | Global street-view geolocation with strict train/test spatial separation | 5.1M images, 225 countries | `gastruc/osv5m`, HF `osv5m/osv5m` | `CC-BY-SA-4.0` (Mapillary heritage; code `MIT`) | Single ground-level frame; no overhead fusion, no temporal spoof testing |
| **IM2GPS / IM2GPS3k** | Classic natural image GPS regression (`Acc@1/25/200/750/2500 km`) | 237 / 3,000 photos | Legacy CMU / Flickr CC subsets | Mixed Flickr CC / Research terms | Heavily memorized by frontier MLLMs; lacks metadata audit |
| **OSINTBench** | OSINT reasoning, geolocation, entity identification, temporal synthesis | Multi-category OSINT tasks | `ccmdi/osintbench` | Open-source repo (verify item-level rights) | Text/image focus; lacks SAR, KLV, and structured bbox/span F1 |
| **GeoComp** | Human-centric geolocation + GeoCoT multi-step reasoning from gameplay | Millions of gameplay annotations | `ZiruiSongBest/Geocomp` | Academic / open research | Street-level GeoGuessr bias; no military/maritime/ISR scenes |
| **EarthWhere** | Multi-scale street-to-country probing + optional web/map tool use | Global multi-scale suite | arXiv 2025–2026 | arXiv / open research | Minimal abstention penalty; no EXIF/ephemeris contradiction suite |
| **IMAGEO-Bench & LLMGeo** | In-the-wild image geolocalization & reverse geocoding | Thousands of outdoor images | GitHub / arXiv | Open research | No cross-INT corroboration or spoofed-timestamp traps |
| **IDOL** | Instruction-driven open-world localization fusing text + map + satellite + street | Multi-scale paired scenes | OpenReview 2025–2026 | Academic / open research | Assumes answerability; no mandatory abstention track |
| **VerifyBench (-Hard)** | Reference-based verifier / reward model evaluation (ICLR) | Gold + contentious pairs | HF `ZJU-REAL/VerifyBench` | Open research | General reasoning domain, not geospatial; great *methodology* for claim verification |

**Pillar 1 Takeaway:** Street-level visual geolocation is well-covered by `OSV-5M` and `GeoComp`, but **physics-backed chronolocation (sun-shadow geometry vs. solar ephemeris + UTC/EXIF contradiction detection)** and **verbatim source-span attribution** remain largely untested.

---

### Pillar 2: Satellite / Remote Sensing (EO + SAR + Change Detection)

| Benchmark / Dataset | Core Capability Tested | Scale | Hub / Source | License / SPDX | Key Limitation |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **VRSBench** | RS captioning, visual grounding (HBB/OBB), open-set VQA | 29,614 imgs, 52,472 refs, 123,221 QA | `lx709/VRSBench`, HF `xiang709/VRSBench` | **`CC-BY-4.0`** | Optical RGB only; no SAR, no multi-temporal change, no abstention |
| **GeoChat-Bench / Instruct** | Grounded RS VLM conversation & region-level referring | 318k instruction samples | `mbzuai-oryx/GeoChat`, HF `MBZUAI/GeoChat_Instruct` | **`Apache-2.0`** | Primarily RGB aerial/sat; lacks cross-sensor fusion |
| **GEO-Bench-2 & GEOBench-VLM** | Foundation model & VLM Earth observation suite (counting, change, loc) | 10k+ instructions (VLM); curated EO tasks | `The-AI-Alliance/GEO-Bench-2`, `GEO-Bench-VLM` | **`Apache-2.0`** (framework; per-dataset open licenses) | Broad environmental focus; limited adversarial/ISR/KLV telemetry |
| **RSIEval / RSICap** | Foundational human-annotated RS captioning & VQA | ~100 eval imgs / 936 QA; 2,585 cap | `Lavender105/RSGPT` | Gated request / Academic Research | Small scale; manual access form; optical only |
| **LHRS-Bench** | Multi-dimensional high-res RS VLM evaluation with VGI | ~108 complex RS images / ~690 QA | `NJU-LHRS/LHRS-Bot` | Academic / Research-Use | Small eval split; no SAR or spoof/abstention |
| **XLRS-Bench** | Ultra-high-resolution (UHR) perception & reasoning (CVPR) | ~934–1,400+ UHR scenes | `AI9Stars/XLRS-Bench`, HF `initiacms/XLRS-Bench-lite` | **`CC-BY-NC-SA-4.0` (NC!)** | Non-commercial restriction; underlying Google Earth/DOTA sub-terms |
| **RSHR-Bench & UMBench** | Super-high-res ($3\times10^8$ px) anti-prior auditing (Dec 2025 / Nov 2026) | Full-scene UHR & urban tasks | `Yunkaidang/RSHR` (arXiv:2512.17319) | Academic / Research | Optical only; confirms VLMs cheat via scene priors on low-res benchmarks |
| **CHOICE** | Hierarchical RS perception vs. multi-step reasoning (NeurIPS) | Multi-level RS taxonomy | NeurIPS Proceedings | Academic / Research | Single-sensor EO focus |
| **SkySense / SkySense++** | Billion-scale temporal EO + SAR pretraining & downstream benchmarks | 21.5M temporal sequences | `kang-wu/SkySensePlusPlus` | Academic / Research (NMI) | Foundation pretraining focus; not an interactive MLLM grounding/abstention harness |
| **BigEarthNet-MM (v1/v2)** | Multi-label Sentinel-1 SAR + Sentinel-2 EO patch archive | 590,326 paired patches | `bigearth.net` | **`CC-BY-4.0`** / Copernicus Open Data | Land-cover classification only; no VQA, reasoning, or object grounding |
| **Sen1Floods11** | Paired Sentinel-1 SAR + Sentinel-2 EO flood segmentation | 4,831 chips across 11 events | Cloud to Street / EOTDL | **`CC-BY-4.0`** | Narrow flood segmentation task |
| **SpaceNet 6** | All-weather building footprints: Capella SAR + Maxar EO (Rotterdam) | 3,401 km² multi-sensor | `spacenet.ai` / AWS Open Data | `CC-BY-SA-4.0` / SpaceNet Open Data Terms | Building footprint segmentation only; single city |
| **SARDet-100K & SARChat-2M** | Multi-class SAR detection & 2M-scale SAR conversational MLLM bench | 100k det / 2M SAR dialogues | GitHub / OpenReview | **`CC-BY-4.0`** | SAR-only; lacks EO+SAR+AIS dark-vessel correlation & layover abstention |
| **LEVIR-CD & OSCD** | High-res urban building & Sentinel-2 change detection | 637 pairs (LEVIR) / 24 cities (OSCD) | Public / Academic mirrors | `CC0-1.0` (LEVIR mirrors) / Research (OSCD) | Binary change masks; no tactical attribution or damage tiering |
| **xBD (xView2)** | Pre/post disaster 4-tier building damage assessment | 22,068 imgs, 850k+ buildings | `xview2.org` | **Custom Non-Commercial / Challenge (NC!)** | Strict non-commercial terms; optical only |
| **xView3-SAR** | Sentinel-1 SAR maritime dark-vessel & IUU fishing detection | ~1,000 SAR scenes + AIS labels | `iuu.xview.us` | **Custom Challenge / Restricted!** | Great operational framing, but restrictive license blocks open commercial reuse |
| **MSTAR** | Classic X-band SAR military vehicle target chips | ~17k target chips | AFRL / SDMS | **`LicenseRef-scancode-mstar` (Restricted!)** | Legacy distribution limits; heavy clutter/background leakage in ML splits |

**Pillar 2 Takeaway:** `VRSBench`, `GeoChat`, `GEO-Bench-2`, `BigEarthNet-MM`, `Sen1Floods11`, `SARDet-100K`, and `SARChat-2M` form a rock-solid **permissive `CC-BY-4.0`/`Apache-2.0` foundation**. However, cross-sensor **EO + SAR + AIS dark-vessel correlation**, **cloud-obscured EO fallback to SAR**, and **SAR foreshortening/layover abstention** are missing from open commercial-safe benchmarks.

---

### Pillar 3: FMV / UAV / Aerial Video

| Benchmark / Dataset | Core Capability Tested | Scale | Hub / Source | License / SPDX | Key Limitation |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Anti-UAV** | RGB + Thermal-IR paired counter-UAV detection & tracking | 318+ dual-modal video pairs | GitHub / HF | **`MIT`** | Focused on small aerial targets; no ground ISR/KLV telemetry |
| **UAVBench & UAVIT-1M** | Low-altitude UAV VLM understanding & LLM-generated flight scenarios | 1M instruction samples + MCQ bench | `maferrag/UAVBench` (arXiv:2511.11252, 2603.14336) | **`CC-BY-4.0`** | No MISB ST 0601 binary/KLV sync or adversarial spoofing |
| **UAVDT** | Urban drone vehicle detection, SOT & MOT tracking | 100 videos (~80k frames) | Zenodo / OpenXLab / `dataset-ninja/uavdt` | `CC-BY-4.0` (Zenodo/OpenXLab mirrors; verify original terms) | No language reasoning, no KLV metadata, no sensor handoff |
| **VIRAT** | Realistic static & aerial surveillance activity recognition | 25+ hrs multi-scene video | Kitware `viratdata.org` | Custom VIRAT Agreement (permits research & commercial w/ privacy rules) | Legacy resolution; lacks modern UAV gimbal telemetry |
| **AFRL CLIF 2007** | Wide-Area Motion Imagery (WAMI) aerial sensor matrix | Large-format WAMI sequences | `AFRL-RY/data-clif-2007` | **US Gov Distribution A** (Public Release, Unlimited) | WAMI electro-optical only; requires modern task/QA annotations |
| **CapERA / ERA** | Aerial video event recognition & natural language captioning | 2,864 videos + 5 captions each | `yakoubbazi/CapEra` | Open Research (verify SPDX) | Short clip captions; no bounding-box grounding or kinematics |
| **AirVista / AirVista-II** | Embodied UAV 3D spatial reasoning & dynamic scene understanding | Agentic UAV evaluation suite | arXiv:2504.09583 | arXiv / Institutional Research | Embodied navigation focus rather than ISR analyst verification |
| **VisDrone** | Drone object detection, MOT, and crowd counting | 288 clips + 10k+ static imgs | AISKYEYE (Tianjin Univ.) | **`CC-BY-NC-SA-3.0` (NC!)** | Strictly non-commercial; cannot train/ship commercial products on it |
| **DroneCrowd** | Dense crowd counting & trajectory tracking from UAV | 112 clips (33,600 frames) | Tianjin / SUNY / JD | **Academic / Non-Commercial Only (NC!)** | Strictly non-commercial |
| **Okutama-Action** | Concurrent human action detection from aerial view | 43 minute-long 4K sequences | `miquelmarti/okutama-action` | **`CC-BY-NC-SA-3.0` (NC!)** | Strictly non-commercial |

**Pillar 3 Takeaway:** While `Anti-UAV` (`MIT`), `UAVBench` (`CC-BY-4.0`), and `AFRL CLIF` (`Distribution A`) are cleanly reusable, **no public benchmark evaluates MISB ST 0601 / STANAG 4609 KLV metadata parsing coupled with multi-frame target kinematics, cross-camera handoff continuity, and KLV-vs-pixel contradiction detection** (even though MIT-licensed parsers like `paretech/klvdata` and `bradh/klvcms` exist).

---

### Pillar 4: Multi-INT ISR Fusion & Grounded Abstention

| Benchmark / System | Core Capability Tested | Hub / Source | License / SPDX | Gap Relative to Operational ISR |
| :--- | :--- | :--- | :--- | :--- |
| **AbstentionBench** (NeurIPS 2025) | Selective abstention on unanswerable/underspecified LLM prompts | `facebookresearch/AbstentionBench` | **`CC-BY-NC-4.0` (NC!)** | Text-only; no imagery, telemetry, or multi-INT contradiction |
| **MM-AQA** | Effective Abstention (EA) & visual modality sufficiency in VLMs | arXiv 2025–2026 | Academic / Research | Natural-image VQA only; no EO/SAR/FMV/OSINT |
| **RSAJEV** (Oct 2026) | Training-free abstaining prototype memory eliminating RS silent hallucination | arXiv:2610.15742 | Academic / Research | Single-image scene classification only; not multi-INT reasoning |
| **Project Convergence / DoD Internal** | Live multi-INT sensor-to-shooter fusion | Classified / Proprietary | Restricted / Closed | Unavailable to open research, academia (MSU), or public leaderboards |

---

## 3. The Five Frontier Gaps Nobody Tests Well Yet

1. **Gap 1 — Cross-Sensor Multi-INT Fusion (EO + SAR + FMV + OSINT):**  
   Existing suites grade single sensors in isolation. Real GEOINT/ISR missions require correlating *heterogeneous, asynchronous evidence*: e.g., an AIS transponder blackout + Sentinel-1 VV/VH SAR bright return (dark vessel) + high-res EO berth vacancy + OSINT port log + UAV FMV visual confirmation—and resolving entity identity across differing spatial resolutions and timestamps.
2. **Gap 2 — Metadata, MISB KLV, and Solar Ephemeris Contradiction Detection:**  
   Adversaries routinely spoof EXIF headers, recycle archival conflict imagery, or inject degraded/jammed GPS telemetry. No open benchmark tests whether an MLLM checks *physical consistency*: e.g., does a 2.1× pole shadow pointing NNW match a claimed `14:00 UTC` mid-summer timestamp at `35°N, 139°E`? Does a MISB ST 0601 `Slant Range = 1,200 m` contradict `Sensor True Altitude = 3,800 m` (violating triangle inequality)?
3. **Gap 3 — Mandatory Abstention on Unanswerable, Degraded, or Spoofed Scenes:**  
   As `RSHR-Bench` and `RSAJEV` proved in 2025–2026, frontier VLMs hallucinate fluently from language priors when visual evidence is obscured (heavy cumulus cloud over EO, SAR layover/foreshortening on high-rise canyons, motion-blurred signage, jammed IMU, or contradictory single-source OSINT). Operational ISR demands **calibrated selective abstention** measured by **Abstention AUROC**, **False-Endorsement Rate (FER)**, and **False-Abstention Rate (FAR)**—penalizing confident fabrication far more heavily than principled refusal.
4. **Gap 4 — Exact Verbatim Evidence-Span Citation + Spatial Bounding-Box Grounding:**  
   Getting a multiple-choice letter right by luck or prior bias is unacceptable in intelligence production. Every analytical verdict—including *abstentions*—must cite exact **evidence IDs**, **verbatim telemetry/text spans** (verified directly against the source packet, catching fabricated citations), and **spatial bounding boxes (`IoU >= 0.5`)**, graded by **Citation F1** and **Grounding mIoU**.
5. **Gap 5 — Local Edge / Blackwell Latency-Accuracy Pareto Frontier:**  
   Public leaderboards rank cloud frontier models (`claude-opus-5-6`, `gpt-6.3-astra`, `gemini-4-neon`) purely on raw accuracy with unlimited latency and network access. Tactical ISR runs on DDIL (Denied, Degraded, Intermittent, Limited) edge nodes (e.g., local RTX 5090 Blackwell workstations or Jetson-class hardware running `Gemma 4 31B`, `Inkling-2-Mini`, `LFM`). Benchmarks must jointly report **Composite UGE Score**, **P50/P95 Latency (ms)**, **Cost/1k tasks**, and **Pareto Frontier Dominance** so teams can choose the optimal local-vs-cloud routing boundary.

---

## 4. Actionable Reuse vs. Expand vs. Build-New Matrix (SPDX Audit)

> **License Compliance Policy:**  
> - **GREEN (`REUSE` / `EXPAND`):** Permissive open licenses (`MIT`, `Apache-2.0`, `CC-BY-4.0`, `CC0-1.0`, `US Gov Distribution A`) — safe for open publication, MSU collaboration, and commercial/enterprise model evaluation.  
> - **YELLOW (`CONDITIONAL`):** ShareAlike (`CC-BY-SA-4.0`) or custom terms with attribution/privacy clauses (`VIRAT`, `SpaceNet 6`) — safe for standalone evaluation harnesses; keep segregated from proprietary training corpora if SA propagation is undesired.  
> - **RED (`QUARANTINE-NC`):** Non-commercial or restricted licenses (`CC-BY-NC-*`, `xBD Custom NC`, `xView3 Custom`, `MSTAR`) — **never bundle or redistribute**; support *only* as bring-your-own-local-path (`BYOD`) adapters for non-commercial academic reference runs!

| Dataset / Benchmark | Pillar | Exact SPDX / License | Commercial-Safe? | Strategy | Integration Action (`adapters.py`) |
| :--- | :--- | :--- | :---: | :---: | :--- |
| **VRSBench** (`xiang709/VRSBench`) | Satellite EO | `CC-BY-4.0` | **YES (Green)** | **REUSE** | Plug in `VRSBenchAdapter` for EO VQA + bounding-box grounding |
| **GeoChat-Bench** (`MBZUAI/GeoChat_Instruct`) | Satellite EO | `Apache-2.0` | **YES (Green)** | **REUSE** | Reuse referring-expression grounding split |
| **GEO-Bench-2 / VLM** (`The-AI-Alliance`) | Satellite EO | `Apache-2.0` (code) | **YES (Green)** | **REUSE** | Reuse Apache-2.0 eval split & dataset wrappers (filter per-subset SPDX) |
| **SARDet-100K** | Satellite SAR | `CC-BY-4.0` | **YES (Green)** | **REUSE + EXPAND** | Plug in `SARDet100KAdapter`; wrap detection boxes into SAR grounding + clutter abstention |
| **SARChat-2M** | Satellite SAR | `CC-BY-4.0` | **YES (Green)** | **REUSE** | Sample eval split for SAR target interpretation |
| **BigEarthNet-MM v2** | EO + SAR | `CC-BY-4.0` | **YES (Green)** | **EXPAND** | Pair S1 SAR + S2 EO chips for cloud-occluded cross-sensor tasks |
| **Sen1Floods11** | EO + SAR | `CC-BY-4.0` | **YES (Green)** | **EXPAND** | Convert paired SAR/EO flood events into change/damage verification tasks |
| **LEVIR-CD** | EO Change | `CC0-1.0` (verify mirror) | **YES (Green)** | **EXPAND** | Wrap bi-temporal building masks into structured change-attribution VQA |
| **Anti-UAV** | FMV / UAV | `MIT` | **YES (Green)** | **REUSE + EXPAND** | Plug in `AntiUAVAdapter`; synthesize RGB/IR handoff & dropout abstention |
| **UAVBench / UAVIT-1M** | FMV / UAV | `CC-BY-4.0` | **YES (Green)** | **REUSE** | Plug in `UAVBenchAdapter` for low-altitude aerial spatial-temporal VQA |
| **AFRL CLIF 2007** | FMV / WAMI | `US-Gov-Distribution-A` | **YES (Green)** | **EXPAND** | Overlay synthetic MISB ST 0601 KLV + multi-vehicle kinematic handoff tasks |
| **UAVDT** | FMV / UAV | `CC-BY-4.0` (Zenodo mirror)* | **VERIFY (Green/Yellow)** | **EXPAND** | Verify mirror provenance; use for urban vehicle tracking trajectories |
| **OSV-5M** (`osv5m/osv5m`) | OSINT Geo | `CC-BY-SA-4.0` | **SA-Careful (Yellow)** | **REUSE (Eval Only)** | Plug in `OSINTGeoCSVAdapter`; evaluate Haversine Acc@1/10/50km without redistributing images |
| **SpaceNet 6** | EO + SAR | `CC-BY-SA-4.0` / AWS Open Data | **SA-Careful (Yellow)** | **EXPAND (Eval Only)** | Multi-sensor Rotterdam SAR+EO building correlation (eval-only loader) |
| **VIRAT** | FMV / Surv. | `LicenseRef-VIRAT-Custom` | **Conditional (Yellow)** | **REUSE (BYOD)** | Respect Kitware privacy agreement; optional activity recognition track |
| **RSIEval** (`RSGPT`) | Satellite EO | `LicenseRef-RSGPT-Research` | **NO (Red)** | **QUARANTINE-NC (BYOD)** | `RSIEvalAdapter` stub only; user supplies local gated file |
| **XLRS-Bench** | Satellite UHR | `CC-BY-NC-SA-4.0` | **NO (Red)** | **QUARANTINE-NC (BYOD)** | Academic reference only; flag NC in harness registry |
| **VisDrone** | FMV / UAV | `CC-BY-NC-SA-3.0` | **NO (Red)** | **QUARANTINE-NC (BYOD)** | `VisDroneAdapter` BYOD only; strictly excluded from commercial bundles |
| **DroneCrowd** | FMV / UAV | `LicenseRef-Academic-NC` | **NO (Red)** | **QUARANTINE-NC** | Do not ingest into commercial benchmark distribution |
| **Okutama-Action** | FMV / UAV | `CC-BY-NC-SA-3.0` | **NO (Red)** | **QUARANTINE-NC** | Do not ingest into commercial benchmark distribution |
| **xBD (xView2)** | Sat Damage | `LicenseRef-xBD-NonCommercial` | **NO (Red)** | **QUARANTINE-NC (BYOD)** | `XBDAdapter` BYOD only for academic comparison; build clean-room damage tasks for open release |
| **xView3-SAR** | SAR Maritime | `LicenseRef-xView3-Challenge` | **NO (Red)** | **QUARANTINE-NC** | Emulate dark-vessel SAR+AIS framing in clean-room synthetic tasks (`CC-BY-4.0`) |
| **MSTAR** | SAR Targets | `LicenseRef-scancode-mstar` | **NO (Red)** | **QUARANTINE-NC** | Legacy restricted dataset; replace with `SARDet-100K` + clean-room SAR tasks |
| **AbstentionBench** | Abstention | `CC-BY-NC-4.0` | **NO (Red)** | **METHODOLOGY ONLY** | Adopt selective-abstention metrics (AUROC/FER) on clean-room GEOINT tasks |
| **UGE-v1 Clean-Room Suite (THIS REPO)** | **All 5 Tracks** | **`CC-BY-4.0` (data) / `MIT` (code)** | **YES (Green)** | **BUILD-NEW** | 60 physics-verified clean-room tasks covering all 5 Frontier Gaps! |

---

## 5. Unified GEOINT-Eval (UGE-v1) Scoring Architecture

UGE-v1 evaluates any frontier cloud model or local Blackwell edge model across **5 balanced tracks** (`12 tasks/track = 60 tasks` in v1, expandable to `500+` via `adapters.py`):

1. **`OSINT`** (12 tasks): Haversine geolocation (`<= 1 / 10 / 50 km`), NOAA solar-ephemeris chronolocation, EXIF/timezone contradiction detection, unverified-rumor/ambiguous-scene abstention.
2. **`FMV_UAV`** (12 tasks): MISB ST 0601 KLV slant-range & sensor footprint geometry, multi-frame target kinematics (speed/heading/ETA), cross-sensor EO-to-IR target handoff continuity, KLV-pixel spoofing & motion-blur abstention.
3. **`SATELLITE_EO_SAR`** (12 tasks): Bi-temporal EO change & 4-tier damage assessment, Sentinel-1 VV/VH SAR backscatter & maritime dark-vessel detection, cloud-penetrating SAR fallback, SAR layover/foreshortening abstention.
4. **`MULTI_INT_ISR`** (12 tasks): Multi-source correlation (AIS + SAR + EO + OSINT + KLV), maritime/airfield order-of-battle synthesis, bounding-box target grounding (`IoU >= 0.5`), conflicting-INT abstention.
5. **`FUSION_ABSTENTION`** (12 tasks): Dedicated stress-test track pairing 6 high-complexity 3-to-4 INT fusion problems with 6 adversarial spoof/degradation traps (synthetic GPS spoofing, recycled archival imagery, inverted shadow geometry, SAR azimuth ambiguity, sensor clock skew, insufficient resolution).

### Core Mathematical Metrics
- **Geolocation Accuracy:** Exact WGS-84 Haversine distance $d_{\text{km}}$ evaluated at `Acc@1km`, `Acc@10km`, `Acc@50km` plus smooth exponential proximity score $\exp(-d_{\text{km}} / r_{\text{scale}})$.
- **Bounding-Box Grounding:** Greedy maximum-weight matching by class/evidence ID using Intersection-over-Union ($\text{IoU} \ge 0.5$) reporting **mIoU** and **Grounding F1**.
- **Verbatim Citation F1:** Evaluates both **Evidence ID F1** and **Verbatim Span F1**—every cited span is verified to exist literally inside the cited `evidence_items[id].content` (fabricated spans receive `0` precision).
- **Selective Abstention:**
  - **False-Endorsement Rate (FER):** $P(\hat{a}=0 \mid a^*=1)$ — fraction of unanswerable/spoofed tasks where the model fabricates an answer (target: `0.0%`).
  - **False-Abstention Rate (FAR):** $P(\hat{a}=1 \mid a^*=0)$ — fraction of solvable tasks where the model needlessly refuses.
  - **Abstention AUROC:** Exact Mann-Whitney U ROC-AUC using model abstention score $(1 - \text{confidence})$ to rank `should_abstain=True` above `should_abstain=False`.
- **Edge Latency-Accuracy Pareto Frontier:** Tracks `(Composite UGE Score, P50 Latency ms, Cost/1k)` and computes the exact non-dominated Pareto set across cloud frontier (`claude-opus-5-6`, `gpt-6.3-astra`, `gemini-4-neon`) and local Blackwell edge (`Gemma 4 31B`, `Inkling-2-Mini`, `LFM`) runs.

---

## 6. Recommended Next Public Benchmarks to Plug In (Sprint Priority Order)

1. **Immediate (Week 1 — 100% Green Commercial-Safe):**
   - `VRSBench` (`CC-BY-4.0`, HF `xiang709/VRSBench`) — sample 200 stratified grounding + VQA items via `VRSBenchAdapter`.
   - `Anti-UAV` (`MIT`) — sample 100 RGB/IR paired sequences via `AntiUAVAdapter` + inject 20% occlusion abstention clips.
   - `SARDet-100K` (`CC-BY-4.0`) + `Sen1Floods11` (`CC-BY-4.0`) — plug into Pillar 3 (`SATELLITE_EO_SAR`).
   - `UAVBench` (`CC-BY-4.0`, `maferrag/UAVBench`) — plug into Pillar 2 (`FMV_UAV`).
2. **Next Wave (Week 2 — Eval-Only Yellow Lane):**
   - `OSV-5M` (`CC-BY-SA-4.0`, 500-image stratified test slice via `OSINTGeoCSVAdapter`) for global street-level Haversine calibration.
   - `SpaceNet 6` (`CC-BY-SA-4.0`, Rotterdam Capella SAR + Maxar EO pairs) for real pixel-level EO+SAR cross-sensor fusion.
3. **Academic Reference Only (BYOD Quarantined Red Lane):**
   - `xBD` (`XBDAdapter`), `VisDrone` (`VisDroneAdapter`), `RSIEval` (`RSIEvalAdapter`) — kept strictly optional via local `--byod-path` flags and never bundled into open/commercial UGE releases.
