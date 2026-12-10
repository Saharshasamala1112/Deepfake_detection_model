# IndicDeepGuard — Phase 0 Baseline + Phases 1–3G.2A Software and Readiness

IndicDeepGuard is a planned multimodal deepfake detection system for Indian languages. **This repository implements a runnable image-only EfficientNet-B0 baseline (Phase 0), dataset engineering tooling (Phase 1), acquisition/governance/readiness tooling (Phase 2), Phase 3A architecture contracts/interfaces, Phase 3B modular visual software, Phase 3C gated visual benchmarking infrastructure, Phase 3D read-only dataset-integration findings, Phase 3E deterministic visual-forensics software, Phase 3F end-to-end forensic integration through the existing `/analyze` API and React UI, Phase 3G authorized real-data readiness documentation and gate-refusal tests, Phase 3G.1 read-only FaceForensics++ specification, adapter, onboarding and frame-preparation tooling, and Phase 3G.2A read-only DFDC Preview specification, adapter, onboarding, frame-preparation and readiness tooling, and Phase 3G.4 read-only ForgeryNet specification, adapter, onboarding and readiness tooling. The first real-data visual benchmark is BLOCKED: no eligible dataset, accepted terms, provenance/consent package, protected split or explicit scoped approval were supplied. Generalization, Indic-language detection, audio detection, temporal detection, localization, robustness validation and multimodal detection are not implemented or evaluated.**

This README describes what is implemented and verified. Earlier documents in the repository contain aspirational or historical claims and are not authoritative.

---

## Current status

| Capability | Status | Notes |
|---|---|---|
| Image detection | Implemented and tested | EfficientNet-B0, one-logit sigmoid output |
| Checkpoint safety | Implemented and tested | `weights_only=True` loading and strict key/shape validation |
| Shared preprocessing | Implemented and tested | RGB conversion, 128×128 resize, ImageNet normalization |
| CLI inference | Implemented and tested | `python main.py <image> [--json-only]` |
| FastAPI backend | Implemented and tested | `/health`, `/analyze` |
| React frontend | Implemented; build/lint tested | Live browser-to-backend flow not verified here |
| Grad-CAM | Implemented and tested | Pure PyTorch/OpenCV heatmap; no external package |
| Training | Implemented and smoke-tested | Folder convention `data/train/{real,fake}`, `data/val/{real,fake}` |
| Evaluation | Implemented; BLOCKED without real test data | Writes JSON metrics report; no fabricated numbers |
| Video | Experimental frame-based scoring only | No temporal model; clearly labelled in output |
| Audio | Not supported | No heuristic fallback |
| Documents | Not supported | No word-count heuristic fallback |
| Webcam | Not supported | No real-time claim |
| Multimodal fusion | Software interface only | Routing is tested; no validated fusion model or score combination |
| Phase 3A typed contracts | Implemented and tested | Modality results, evidence items and capability declarations |
| Phase 3A frame planning/aggregation | Implemented and tested | Deterministic sampling and caller-score summaries; not temporal detection |
| Phase 3A forensic evidence reports | Implemented and tested | Serializes only supplied evidence with explicit limitations |
| Video temporal detection | Not implemented | No learned temporal model |
| Indic-language evaluation | Dataset protocol added; no model evaluation | See `docs/PHASE_1_DATASET_ENGINEERING.md` |
| Calibration/uncertainty | Not implemented | Raw sigmoid probabilities are not calibrated |
| Dataset manifests | Implemented and tested | Versioned JSONL with explicit sentinels and strict validation |
| Group-aware splitting | Implemented and tested | Identity/speaker/source/split-group policies with leakage checks |
| Dataset audit reports | Implemented and tested | JSON and Markdown reports |
| Dataset adapters | Implemented and tested | Generic local folder plus read-only FaceForensics++, DFDC Preview and ForgeryNet adapters; other external datasets remain documented BLOCKED interfaces |
| Swecha safeguards | Implemented and tested | Consent/label rules and separate Telugu protocol; no synthesis |
| Acquisition registry | Implemented and tested | All external datasets `BLOCKED`; no downloads or licence acceptance performed |
| Governance classification | Implemented and tested | Technical-valid / licence-review / consent-review / rejected / research-eligible |
| Research split protocols | Implemented and tested | In-domain, cross-dataset, cross-manipulation, Telugu, speaker-disjoint and pair integrity |
| Training-pipeline readiness | Partially implemented | Interfaces and loader smoke-tested; no real training run; checkpoints untouched |
| Real dataset acquisition | Blocked | No authorised local data, accepted terms, consent or annotation provenance |
| Research-grade evaluation | Blocked | No real labelled held-out dataset |
| Phase 2.5 real-dataset onboarding | Blocked | Read-only discovery found no user-supplied real dataset; no integration attempted |
| Phase 3B Xception-style detector | Implemented and tested | From-scratch one-logit forward pass; no weights bundled |
| Phase 3B frequency features | Implemented and tested | FFT/DCT/high-frequency descriptors; not predictions |
| Phase 3B spatial artifact features | Implemented and tested | Texture/boundary/resampling/compression descriptors; not localization |
| Phase 3B explicit model catalog | Implemented and tested | Versioned IDs, safe local loading, unsupported-model errors |
| Phase 3B training infrastructure | Implemented and tested; runs BLOCKED | Dataset + approval gates required; no real training run |
| Phase 3B evaluation framework | Implemented and tested | Metrics/threshold/calibration/group breakdowns; no benchmark result |
| Phase 3C versioned experiment config | Implemented and tested | Catalog-validated model IDs, seeds, split references and frozen thresholds |
| Phase 3C dataset/approval gate | Implemented and tested; runs BLOCKED | No eligible local dataset or scoped approval exists |
| Phase 3C gated experiment runner | Implemented and tested; runs BLOCKED | Validation-only selection, one-time held-out access, isolated artifacts |
| Phase 3C descriptor analysis | Implemented and tested | Distributions and single-feature separation; not a classifier |
| Phase 3D dataset integration | Blocked | Read-only discovery found no eligible local real dataset or scoped approval |
| Phase 3D visual benchmark | Blocked | No authorised real-data run; no result table or performance numbers |
| Visual benchmark result | Not implemented | No EfficientNet/Xception comparison was executed or reviewed |
| Phase 3E deterministic forensic descriptors | IMPLEMENTED AND TESTED | Extends existing FFT/DCT/spatial extractors; no decision score |
| Phase 3E suspicious-region heuristics | IMPLEMENTED AND TESTED | Pixel-coordinate patch grid with explicitly non-probabilistic scores |
| Phase 3E localization contracts | IMPLEMENTED AND TESTED | Validated masks/regions; model localization remains NOT IMPLEMENTED |
| Phase 3E robustness transforms | IMPLEMENTED AND TESTED | Seeded in-memory transforms; no accuracy or degradation metrics |
| Phase 3E uncertainty review | IMPLEMENTED AND TESTED | Non-calibrated, explicitly inconclusive outcome; calibration NOT IMPLEMENTED |
| Phase 3E visual forensic reports | IMPLEMENTED AND TESTED | Unified JSON serialization with provenance and component availability |
| Phase 3E research interpretation | BLOCKED | No authorised labelled data, real masks, calibration or benchmark |
| Phase 3F end-to-end orchestration | IMPLEMENTED AND TESTED | One orchestrator reuses the cached classifier and existing forensic report schema |
| Phase 3F additive `/analyze` forensics | IMPLEMENTED AND TESTED | Legacy fields and error codes unchanged; nested evidence and component statuses added |
| Phase 3F upload hardening | IMPLEMENTED AND TESTED | Magic-byte signature, extension/MIME agreement and decoded pixel limits; residual deployment limits documented |
| Phase 3F forensic React UI | IMPLEMENTED; lint/build tested | Overlays, component states, robustness preview and JSON export; live browser flow not verified here |
| Phase 3F exploratory robustness preview | IMPLEMENTED AND TESTED | Deterministic transforms and prediction comparison; no accuracy or degradation metric |
| Phase 3F research validation | BLOCKED | No authorised data, calibration, ground-truth masks or validated robustness benchmark |
| Phase 3G real-dataset discovery | BLOCKED | Zero eligible local real datasets; six named external candidates remain `BLOCKED` in registry |
| Phase 3G governance/manifest preservation | IMPLEMENTED AND TESTED | Manifest `1.0` and registry/governance `2.0` unchanged; no competing schema or registry |
| Phase 3G onboarding tooling | IMPLEMENTED AND TESTED | Existing adapter/validate/audit/split/protocol CLI reused; no real onboarding performed |
| Phase 3G split readiness | IMPLEMENTED AND TESTED for tooling; BLOCKED for research | Synthetic fixture split reproducible and group-disjoint; no real identity/source metadata |
| Phase 3G training authorization gate | IMPLEMENTED AND TESTED; training BLOCKED | Non-writing real-data probe returns explicit blockers; no approval generated |
| Phase 3G EfficientNet/Xception benchmark | BLOCKED | No eligible data, protected holdout or scoped approval; no metrics produced |
| Phase 3G.1 official specification review | Implemented and tested | Authoritative facts separated from tooling assumptions; no terms accepted |
| Phase 3G.1 FaceForensics++ adapter | Implemented and tested | Read-only annotated-layout mapping; unknown layouts and conflicts rejected |
| Phase 3G.1 local discovery | BLOCKED | Environment variable and configured paths found no eligible local copy |
| Phase 3G.1 frame preparation | Implemented and tested | Deterministic, versioned, bounded extraction from synthetic videos only |
| Phase 3G.1 integrity/group splits | Implemented and tested | SHA-256, duplicate/contradiction detection and group-disjoint synthetic splits |
| Phase 3G.1 training and benchmark | BLOCKED | No accepted terms, provenance, protected holdout or scoped authorization |
| Phase 3G.2A official specification review | IMPLEMENTED AND TESTED | Two authoritative DFDC sources only; verified facts separated from assumptions; no terms accepted |
| Phase 3G.2A DFDC Preview adapter and CLI | IMPLEMENTED AND TESTED | Dedicated `dfdc-preview` registry entry, strict metadata cross-checks and five readiness commands |
| Phase 3G.2A local discovery | BLOCKED | Environment variable and configured paths found no eligible local copy |
| Phase 3G.2A frames and group splits | IMPLEMENTED AND TESTED | Deterministic synthetic-video frames, SHA-256 checks and group-disjoint synthetic splits only |
| Phase 3G.2A governance, gates and research | BLOCKED | Registry remains `BLOCKED`; no licence acceptance, consent package, protected holdout, scoped authorization, training or evaluation |
| Phase 3G.3 local DFDC Preview onboarding | BLOCKED | No configured local root; environment and documented candidate paths absent; no real files inspected |
| Phase 3G.3 governance/readiness probes | IMPLEMENTED AND TESTED | Read-only registry, discovery, inventory and gate probes produced explicit blockers; five documentation reports added |
| Phase 3G.4 ForgeryNet official-source review | IMPLEMENTED AND TESTED | Four official sources reviewed; OpenDataLab content unreadable; official facts, conflicts and assumptions separated |
| Phase 3G.4 ForgeryNet adapter/CLI/readiness | IMPLEMENTED AND TESTED | Read-only adapter, onboarding, three CLI commands and synthetic-only tests; registry remains `BLOCKED` |
| Phase 3G.4 local discovery | BLOCKED | `INDICDEEPGUARD_FORGERYNET_ROOT` unset; documented candidate roots absent; expected `NOT_CONFIGURED` |
| Phase 3G.4 real ForgeryNet research/training | BLOCKED | No authorized copy, checksum manifest, terms acceptance, provenance/consent package, protected split or scoped authorization |
| Phase 3H.1 video ingestion/subsystem | IMPLEMENTED AND TESTED for synthetic fixtures; BLOCKED for real use | Video validation, metadata, deterministic sampling, frame preprocessing and clip construction implemented and tested; no temporal detector implemented |
| Phase 3H.2 temporal architecture | IMPLEMENTED AND TESTED (software only); BLOCKED for real-data validation | Temporal Transformer + GRU architectures, spatial feature extraction, masking, clip inference interfaces and catalog integration implemented and tested; no training/evaluation and no temporal detection performance claim |
| Phase 3H.3 temporal localization | IMPLEMENTED AND TESTED (software only); BLOCKED for real-data validation | Per-frame localization head over 3H.2 embeddings, deterministic suspicious-segment decoding and an additive evidence adapter implemented and tested; no trained localizer, no annotations and no localization accuracy claim |
| Phase 3H.4 video forensic integration | IMPLEMENTED AND TESTED (software only); BLOCKED for real-data validation | End-to-end internal orchestration of 3H.1 ingestion, 3H.2 features/encoders, 3H.3 localization/decoding and existing evidence items with explicit model readiness; no API change, no trained model and no accuracy claim |
| Phase 3H.5 experimental video API | IMPLEMENTED AND TESTED (software only); BLOCKED for production | Token-gated, disabled-by-default `POST /analyze/video` over the 3H.4 pipeline with bounded streaming upload, sanitized errors and no FAKE/REAL verdict; no trained model, no dataset and no frontend change |
| Phase 3J dataset intake audit | IMPLEMENTED AND TESTED (read-only audit); all datasets BLOCKED | Bounded local-root discovery found no dataset, media, archive or annotation file; DFDC work confirmed as code-only; governance and integrity remain unverified; no eligibility state changed |
| Phase 3K research evaluation framework | IMPLEMENTED AND TESTED (software only); DATA_BLOCKED | Metrics, calibration/uncertainty, temporal localization evaluation, cross-dataset and robustness protocols, group-aware bootstrap and research-claim gates implemented and tested on synthetic inputs; no trained model, no real-data evaluation and no accuracy claim |
| Phase 3L reproducibility and release controls | IMPLEMENTED AND TESTED (software only); research/production release BLOCKED | Provenance manifest, read-only checkpoint audit, reproducibility auditor, hash-chained audit trail and three-level release gates implemented and tested; software controls ready, research and production release blocked |
| Phase 3I temporal annotation governance | IMPLEMENTED AND TESTED (software only); BLOCKED for real-data readiness | Versioned temporal annotation schema, validation, review protocol, provenance/licence/consent gates A–I and leakage-safe split audit; no dataset acquired and no eligibility state changed |
| Research-validated visual model | Not implemented | No authorised real-data trained and independently evaluated model |

**No accuracy, precision, recall, F1, speedup, cross-dataset generalization or production-readiness claims are made for this repository.**

Phase 1 dataset tooling is documented in [`docs/PHASE_1_DATASET_ENGINEERING.md`](docs/PHASE_1_DATASET_ENGINEERING.md). Phase 2 documents:

- [`docs/PHASE_2_DATA_INVENTORY.md`](docs/PHASE_2_DATA_INVENTORY.md) — verified local inventory and environment
- [`data_engineering/dataset_registry.json`](data_engineering/dataset_registry.json) — machine-readable acquisition registry
- [`docs/DATASET_ACQUISITION_GUIDE.md`](docs/DATASET_ACQUISITION_GUIDE.md) — manual access workflow and source claims
- [`docs/SWECHA_DATA_GOVERNANCE.md`](docs/SWECHA_DATA_GOVERNANCE.md) — community-data safeguards
- [`docs/RESEARCH_EVALUATION_PROTOCOL.md`](docs/RESEARCH_EVALUATION_PROTOCOL.md) — split and leakage protocol
- [`docs/PHASE_2_TRAINING_READINESS.md`](docs/PHASE_2_TRAINING_READINESS.md) — training interface readiness
- [`docs/PHASE_2_IMPLEMENTATION_REPORT.md`](docs/PHASE_2_IMPLEMENTATION_REPORT.md) — final evidence-backed report
- [`docs/PHASE_2_5_DATASET_ONBOARDING.md`](docs/PHASE_2_5_DATASET_ONBOARDING.md) — first real-dataset discovery result: `BLOCKED`, no real dataset found

Phase 3A documents:

- [`docs/PHASE_3A_ARCHITECTURE_DESIGN.md`](docs/PHASE_3A_ARCHITECTURE_DESIGN.md) — modular design and capability boundaries
- [`docs/PHASE_3A_MODEL_SELECTION.md`](docs/PHASE_3A_MODEL_SELECTION.md) — qualitative comparison and first research recommendation
- [`docs/PHASE_3A_MULTIMODAL_PROTOCOL.md`](docs/PHASE_3A_MULTIMODAL_PROTOCOL.md) — future evaluation scenarios and metric applicability
- [`docs/PHASE_3A_IMPLEMENTATION_REPORT.md`](docs/PHASE_3A_IMPLEMENTATION_REPORT.md) — final evidence-backed report

Phase 3B documents:

- [`docs/PHASE_3B_VISUAL_ARCHITECTURE.md`](docs/PHASE_3B_VISUAL_ARCHITECTURE.md) — EfficientNet preservation, Xception-style detector, frequency/spatial interfaces and explicit model catalog
- [`docs/PHASE_3B_TRAINING_PIPELINE.md`](docs/PHASE_3B_TRAINING_PIPELINE.md) — gated, reproducible training infrastructure (no real run executed)
- [`docs/PHASE_3B_EVALUATION_FRAMEWORK.md`](docs/PHASE_3B_EVALUATION_FRAMEWORK.md) — metrics, threshold/calibration analysis and grouped reports
- [`docs/PHASE_3B_IMPLEMENTATION_REPORT.md`](docs/PHASE_3B_IMPLEMENTATION_REPORT.md) — final evidence-backed report

Phase 3C documents:

- [`docs/PHASE_3C_EXPERIMENT_PROTOCOL.md`](docs/PHASE_3C_EXPERIMENT_PROTOCOL.md) — eligibility gate, versioned config, leakage rules and exact unblock requirements
- [`docs/PHASE_3C_VISUAL_BENCHMARKING.md`](docs/PHASE_3C_VISUAL_BENCHMARKING.md) — fair EfficientNet/Xception comparison plan and descriptor boundaries
- [`docs/PHASE_3C_IMPLEMENTATION_REPORT.md`](docs/PHASE_3C_IMPLEMENTATION_REPORT.md) — final evidence-backed report
- [`experiments/visual/README.md`](experiments/visual/README.md) — empty experiment root; no results stored

Phase 3D documents:

- [`docs/PHASE_3D_DATASET_INTEGRATION.md`](docs/PHASE_3D_DATASET_INTEGRATION.md) — read-only discovery, missing eligibility evidence and manual onboarding steps
- [`docs/PHASE_3D_VISUAL_BENCHMARK_RESULTS.md`](docs/PHASE_3D_VISUAL_BENCHMARK_RESULTS.md) — explicit `BLOCKED` result record; no benchmark table
- [`docs/PHASE_3D_IMPLEMENTATION_REPORT.md`](docs/PHASE_3D_IMPLEMENTATION_REPORT.md) — final evidence-backed status report

Phase 3E documents:

- [`docs/PHASE_3E_VISUAL_FORENSICS.md`](docs/PHASE_3E_VISUAL_FORENSICS.md) — deterministic descriptors and heuristic suspicious-region boundaries
- [`docs/PHASE_3E_LOCALIZATION_DESIGN.md`](docs/PHASE_3E_LOCALIZATION_DESIGN.md) — mask/region contracts, model status and ground-truth prohibition
- [`docs/PHASE_3E_ROBUSTNESS_PROTOCOL.md`](docs/PHASE_3E_ROBUSTNESS_PROTOCOL.md) — seeded transforms, metadata and absence of robustness metrics
- [`docs/PHASE_3E_IMPLEMENTATION_REPORT.md`](docs/PHASE_3E_IMPLEMENTATION_REPORT.md) — final evidence-backed status report

Phase 3F documents:

- [`docs/PHASE_3F_INTEGRATION_ARCHITECTURE.md`](docs/PHASE_3F_INTEGRATION_ARCHITECTURE.md) — orchestration boundaries, status separation and data flow
- [`docs/PHASE_3F_API_CONTRACT.md`](docs/PHASE_3F_API_CONTRACT.md) — additive `/analyze` options, response fields and error codes
- [`docs/PHASE_3F_FRONTEND_GUIDE.md`](docs/PHASE_3F_FRONTEND_GUIDE.md) — forensic UI components, overlays, states and export
- [`docs/PHASE_3F_SECURITY_REVIEW.md`](docs/PHASE_3F_SECURITY_REVIEW.md) — upload-to-inference controls and unresolved deployment limitations
- [`docs/PHASE_3F_IMPLEMENTATION_REPORT.md`](docs/PHASE_3F_IMPLEMENTATION_REPORT.md) — final evidence-backed status report

Phase 3G documents:

- [`docs/PHASE_3G_DATASET_ONBOARDING.md`](docs/PHASE_3G_DATASET_ONBOARDING.md) — read-only candidate discovery and blocked onboarding decision
- [`docs/PHASE_3G_DATA_GOVERNANCE.md`](docs/PHASE_3G_DATA_GOVERNANCE.md) — preserved governance contracts and candidate classification
- [`docs/PHASE_3G_EXPERIMENT_PROTOCOL.md`](docs/PHASE_3G_EXPERIMENT_PROTOCOL.md) — controlled EfficientNet/Xception benchmark requirements and gate checklist
- [`docs/PHASE_3G_BENCHMARK_RESULTS.md`](docs/PHASE_3G_BENCHMARK_RESULTS.md) — explicit `BLOCKED` result record; no performance numbers
- [`docs/PHASE_3G_IMPLEMENTATION_REPORT.md`](docs/PHASE_3G_IMPLEMENTATION_REPORT.md) — final evidence-backed status report

Phase 3G.1 documents:

- [`docs/PHASE_3G_1_FACEFORENSICS_SPECIFICATION.md`](docs/PHASE_3G_1_FACEFORENSICS_SPECIFICATION.md) — verified official facts, assumptions and local discovery result
- [`docs/PHASE_3G_1_ONBOARDING_GUIDE.md`](docs/PHASE_3G_1_ONBOARDING_GUIDE.md) — exact user-supplied inputs and read-only CLI workflow
- [`docs/PHASE_3G_1_VIDEO_FRAME_PROTOCOL.md`](docs/PHASE_3G_1_VIDEO_FRAME_PROTOCOL.md) — deterministic, versioned and provenance-linked frame extraction
- [`docs/PHASE_3G_1_GOVERNANCE_AUDIT.md`](docs/PHASE_3G_1_GOVERNANCE_AUDIT.md) — annotation, integrity, split and gate evidence
- [`docs/PHASE_3G_1_IMPLEMENTATION_REPORT.md`](docs/PHASE_3G_1_IMPLEMENTATION_REPORT.md) — final Phase 3G.1 evidence report

Phase 3G.2A documents:

- [`docs/PHASE_3G_2A_DFDC_SPECIFICATION.md`](docs/PHASE_3G_2A_DFDC_SPECIFICATION.md) — official DFDC Preview facts, assumptions and Preview/full-DFDC boundary
- [`docs/PHASE_3G_2A_ONBOARDING_GUIDE.md`](docs/PHASE_3G_2A_ONBOARDING_GUIDE.md) — exact user inputs and read-only `dfdc-*` CLI workflow
- [`docs/PHASE_3G_2A_METADATA_PROTOCOL.md`](docs/PHASE_3G_2A_METADATA_PROTOCOL.md) — explicit metadata, cross-checks and manifest mapping
- [`docs/PHASE_3G_2A_VIDEO_FRAME_PROTOCOL.md`](docs/PHASE_3G_2A_VIDEO_FRAME_PROTOCOL.md) — deterministic bounded frame extraction and provenance
- [`docs/PHASE_3G_2A_GOVERNANCE_AUDIT.md`](docs/PHASE_3G_2A_GOVERNANCE_AUDIT.md) — registry, integrity, leakage and twelve gate conditions
- [`docs/PHASE_3G_2A_IMPLEMENTATION_REPORT.md`](docs/PHASE_3G_2A_IMPLEMENTATION_REPORT.md) — final Phase 3G.2A evidence report

Phase 3G.3 documents:

- [`docs/PHASE_3G_3_DFDC_ONBOARDING_REPORT.md`](docs/PHASE_3G_3_DFDC_ONBOARDING_REPORT.md) — dataset presence, inventory and read-only onboarding result
- [`docs/PHASE_3G_3_DFDC_GOVERNANCE_AUDIT.md`](docs/PHASE_3G_3_DFDC_GOVERNANCE_AUDIT.md) — terms, permission, consent and provenance evidence matrix
- [`docs/PHASE_3G_3_DFDC_INTEGRITY_REPORT.md`](docs/PHASE_3G_3_DFDC_INTEGRITY_REPORT.md) — hashes, duplicate checks, leakage and frame-readiness findings
- [`docs/PHASE_3G_3_EXPERIMENT_READINESS.md`](docs/PHASE_3G_3_EXPERIMENT_READINESS.md) — dataset/experiment gate result and exact remaining approvals
- [`docs/PHASE_3G_3_IMPLEMENTATION_REPORT.md`](docs/PHASE_3G_3_IMPLEMENTATION_REPORT.md) — final Phase 3G.3 evidence report

Phase 3G.4 documents:

- [`docs/PHASE_3G_4_FORGERYNET_SPECIFICATION.md`](docs/PHASE_3G_4_FORGERYNET_SPECIFICATION.md) — verified official facts, source conflicts, assumptions and local discovery result
- [`docs/PHASE_3G_4_FORGERYNET_ACCESS_GUIDE.md`](docs/PHASE_3G_4_FORGERYNET_ACCESS_GUIDE.md) — exact user-supplied inputs and read-only `forgerynet-*` workflow
- [`docs/PHASE_3G_4_FORGERYNET_METADATA_PROTOCOL.md`](docs/PHASE_3G_4_FORGERYNET_METADATA_PROTOCOL.md) — explicit metadata mapping, cross-checks and localization annotation readiness
- [`docs/PHASE_3G_4_FORGERYNET_GOVERNANCE_AUDIT.md`](docs/PHASE_3G_4_FORGERYNET_GOVERNANCE_AUDIT.md) — registry, twelve-dimension licence/integrity/gate evidence matrix
- [`docs/PHASE_3G_4_FORGERYNET_INTEGRITY_REPORT.md`](docs/PHASE_3G_4_FORGERYNET_INTEGRITY_REPORT.md) — hashes, duplicate checks, leakage and presence findings
- [`docs/PHASE_3G_4_FORGERYNET_IMPLEMENTATION_REPORT.md`](docs/PHASE_3G_4_FORGERYNET_IMPLEMENTATION_REPORT.md) — final Phase 3G.4 evidence report

Phase 3H.1 documents:

- [`docs/PHASE_3H_1_VIDEO_PREPROCESSING_SPECIFICATION.md`](docs/PHASE_3H_1_VIDEO_PREPROCESSING_SPECIFICATION.md) — video ingestion, validation, metadata, deterministic sampling, frame preprocessing and clip contracts
- [`docs/PHASE_3H_1_VIDEO_SAMPLING_PROTOCOL.md`](docs/PHASE_3H_1_VIDEO_SAMPLING_PROTOCOL.md) — deterministic frame sampling strategies and clip planning protocol
- [`docs/PHASE_3H_1_VIDEO_PREPROCESSING_REPORT.md`](docs/PHASE_3H_1_VIDEO_PREPROCESSING_REPORT.md) — Phase 3H.1 implementation, testing and final status report

Phase 3H.2 documents:

- [`docs/PHASE_3H_2_TEMPORAL_ARCHITECTURE_SPECIFICATION.md`](docs/PHASE_3H_2_TEMPORAL_ARCHITECTURE_SPECIFICATION.md) — temporal transformer/GRU architecture, contracts, masking and evidence boundaries
- [`docs/PHASE_3H_2_TEMPORAL_MODEL_PROTOCOL.md`](docs/PHASE_3H_2_TEMPORAL_MODEL_PROTOCOL.md) — temporal input/inference/checkpoint/evidence protocol
- [`docs/PHASE_3H_2_IMPLEMENTATION_REPORT.md`](docs/PHASE_3H_2_IMPLEMENTATION_REPORT.md) — Phase 3H.2 implementation, tests, regressions and status report

Phase 3H.3 documents:

- [`docs/PHASE_3H_3_TEMPORAL_LOCALIZATION_SPECIFICATION.md`](docs/PHASE_3H_3_TEMPORAL_LOCALIZATION_SPECIFICATION.md) — localization architecture, data flow, contracts and schema boundaries
- [`docs/PHASE_3H_3_LOCALIZATION_MODEL_PROTOCOL.md`](docs/PHASE_3H_3_LOCALIZATION_MODEL_PROTOCOL.md) — localization input/output, configuration, checkpoint and evidence protocol
- [`docs/PHASE_3H_3_SEGMENT_DECODING_PROTOCOL.md`](docs/PHASE_3H_3_SEGMENT_DECODING_PROTOCOL.md) — thresholding, gap merging, filtering, interval conventions and worked examples
- [`docs/PHASE_3H_3_IMPLEMENTATION_REPORT.md`](docs/PHASE_3H_3_IMPLEMENTATION_REPORT.md) — Phase 3H.3 implementation, tests, regressions and status report

Phase 3H.4 documents:

- [`docs/PHASE_3H_4_VIDEO_ANALYSIS_INTEGRATION_SPECIFICATION.md`](docs/PHASE_3H_4_VIDEO_ANALYSIS_INTEGRATION_SPECIFICATION.md) — end-to-end integration architecture, reused components and contracts
- [`docs/PHASE_3H_4_VIDEO_ANALYSIS_PROTOCOL.md`](docs/PHASE_3H_4_VIDEO_ANALYSIS_PROTOCOL.md) — stages, model readiness, checkpoint, error and evidence protocol
- [`docs/PHASE_3H_4_API_INTEGRATION_AND_COMPATIBILITY.md`](docs/PHASE_3H_4_API_INTEGRATION_AND_COMPATIBILITY.md) — inspected API surface, no-change decision and proposed future video endpoint
- [`docs/PHASE_3H_4_IMPLEMENTATION_REPORT.md`](docs/PHASE_3H_4_IMPLEMENTATION_REPORT.md) — Phase 3H.4 implementation, tests, regressions and final report

Phase 3H.5 documents:

- [`docs/PHASE_3H_5_VIDEO_API_SPECIFICATION.md`](docs/PHASE_3H_5_VIDEO_API_SPECIFICATION.md) — experimental video API architecture, route, request/response contract and statuses
- [`docs/PHASE_3H_5_VIDEO_API_SECURITY_PROTOCOL.md`](docs/PHASE_3H_5_VIDEO_API_SECURITY_PROTOCOL.md) — authentication, upload validation, temporary files, path safety and threat model
- [`docs/PHASE_3H_5_VIDEO_API_MODEL_READINESS.md`](docs/PHASE_3H_5_VIDEO_API_MODEL_READINESS.md) — readiness states, verdict gating and checkpoint lifecycle
- [`docs/PHASE_3H_5_IMPLEMENTATION_REPORT.md`](docs/PHASE_3H_5_IMPLEMENTATION_REPORT.md) — Phase 3H.5 implementation, tests, regressions and final report

Phase 3I documents:

- [`docs/PHASE_3I_TEMPORAL_ANNOTATION_SPECIFICATION.md`](docs/PHASE_3I_TEMPORAL_ANNOTATION_SPECIFICATION.md) — temporal annotation schema, interval semantics, validation and 3H.3 mapping
- [`docs/PHASE_3I_ANNOTATION_REVIEW_PROTOCOL.md`](docs/PHASE_3I_ANNOTATION_REVIEW_PROTOCOL.md) — review statuses, adjudication and deterministic multi-annotation comparison
- [`docs/PHASE_3I_DATA_GOVERNANCE_PROTOCOL.md`](docs/PHASE_3I_DATA_GOVERNANCE_PROTOCOL.md) — governance evidence requirements and readiness gates A–I
- [`docs/PHASE_3I_LEAKAGE_AND_SPLIT_PROTOCOL.md`](docs/PHASE_3I_LEAKAGE_AND_SPLIT_PROTOCOL.md) — group-aware leakage checks and future localization metrics
- [`docs/PHASE_3I_DATASET_READINESS_REPORT.md`](docs/PHASE_3I_DATASET_READINESS_REPORT.md) — per-dataset governance state and missing temporal evidence
- [`docs/PHASE_3I_IMPLEMENTATION_REPORT.md`](docs/PHASE_3I_IMPLEMENTATION_REPORT.md) — Phase 3I implementation, tests, regressions and final report

Phase 3J documents:

- [`docs/PHASE_3J_DATASET_INVENTORY.md`](docs/PHASE_3J_DATASET_INVENTORY.md) — bounded local dataset inventory and DFDC acquisition-claim resolution
- [`docs/PHASE_3J_GOVERNANCE_AND_AUTHORIZATION_AUDIT.md`](docs/PHASE_3J_GOVERNANCE_AND_AUTHORIZATION_AUDIT.md) — provenance, licence, consent and authorization evidence audit
- [`docs/PHASE_3J_INTEGRITY_VERIFICATION_REPORT.md`](docs/PHASE_3J_INTEGRITY_VERIFICATION_REPORT.md) — dataset integrity findings and protected checkpoint verification
- [`docs/PHASE_3J_ANNOTATION_COMPATIBILITY_REPORT.md`](docs/PHASE_3J_ANNOTATION_COMPATIBILITY_REPORT.md) — annotation format and 3I schema compatibility assessment
- [`docs/PHASE_3J_READINESS_DECISION.md`](docs/PHASE_3J_READINESS_DECISION.md) — per-dataset gate decisions, blockers and unblocking evidence
- [`docs/PHASE_3J_IMPLEMENTATION_REPORT.md`](docs/PHASE_3J_IMPLEMENTATION_REPORT.md) — Phase 3J implementation, findings, verification and final report

Phase 3K documents:

- [`docs/PHASE_3K_EVALUATION_PROTOCOL.md`](docs/PHASE_3K_EVALUATION_PROTOCOL.md) — reproducible evaluation protocol, leakage prevention and report contract
- [`docs/PHASE_3K_METRICS_SPECIFICATION.md`](docs/PHASE_3K_METRICS_SPECIFICATION.md) — binary classification metric definitions and undefined-metric handling
- [`docs/PHASE_3K_TEMPORAL_LOCALIZATION_EVALUATION.md`](docs/PHASE_3K_TEMPORAL_LOCALIZATION_EVALUATION.md) — frame-level and segment-level localization metrics
- [`docs/PHASE_3K_CALIBRATION_AND_UNCERTAINTY.md`](docs/PHASE_3K_CALIBRATION_AND_UNCERTAINTY.md) — temperature scaling, calibration metrics, selective prediction
- [`docs/PHASE_3K_CROSS_DATASET_GENERALIZATION.md`](docs/PHASE_3K_CROSS_DATASET_GENERALIZATION.md) — source-to-target protocol and leakage enforcement
- [`docs/PHASE_3K_ROBUSTNESS_PROTOCOL.md`](docs/PHASE_3K_ROBUSTNESS_PROTOCOL.md) — deterministic transformation registry and methodology
- [`docs/PHASE_3K_RESEARCH_READINESS_GATES.md`](docs/PHASE_3K_RESEARCH_READINESS_GATES.md) — research-claim statuses, evidence requirements and report statuses
- [`docs/PHASE_3K_IMPLEMENTATION_REPORT.md`](docs/PHASE_3K_IMPLEMENTATION_REPORT.md) — Phase 3K implementation, tests, regressions and final report

Phase 3L documents:

- [`docs/PHASE_3L_EXPERIMENT_PROVENANCE_SPECIFICATION.md`](docs/PHASE_3L_EXPERIMENT_PROVENANCE_SPECIFICATION.md) — provenance manifest structure, validation and fingerprinting
- [`docs/PHASE_3L_CHECKPOINT_AUDIT_PROTOCOL.md`](docs/PHASE_3L_CHECKPOINT_AUDIT_PROTOCOL.md) — read-only checkpoint hashing, protected baselines and calibration compatibility
- [`docs/PHASE_3L_REPRODUCIBILITY_PROTOCOL.md`](docs/PHASE_3L_REPRODUCIBILITY_PROTOCOL.md) — reproducibility checks, status precedence and non-goals
- [`docs/PHASE_3L_AUDIT_TRAIL_SPECIFICATION.md`](docs/PHASE_3L_AUDIT_TRAIL_SPECIFICATION.md) — hash-chained append-only events, verification and trusted-root limitation
- [`docs/PHASE_3L_RELEASE_READINESS_PROTOCOL.md`](docs/PHASE_3L_RELEASE_READINESS_PROTOCOL.md) — software, research-artifact and production release separation
- [`docs/PHASE_3L_IMPLEMENTATION_REPORT.md`](docs/PHASE_3L_IMPLEMENTATION_REPORT.md) — Phase 3L implementation, tests, regressions and final report

Synthetic fixtures are in [`examples/`](examples/README.md).

---

## Verified model and checkpoints

- `model.py` / `core/model.py`: EfficientNet-B0 backbone with `classifier[1]` replaced by a single output logit.
- `best_model.pth`: verified as a raw PyTorch state dict with 360 tensors and keys matching the wrapper model (`model.*`); classifier shape is `(1, 1280)`. It strictly loads with `load_state_dict(..., strict=True)`.
- `training/model.pth`: a small serialized `Sequential` model. It **cannot** be safely loaded with `torch.load(weights_only=True)` and is not compatible with the current architecture. It is preserved but not used.
- No optimizer state, epoch number or dataset provenance was found in `best_model.pth`.

The original checkpoint files are never overwritten by this code. New training checkpoints go to `checkpoints/efficientnet_b0_best.pth` by default and require an explicit flag to replace an existing file.

---

## Architecture

```text
Deepfake_detection_model/
├── core/
│   ├── model.py            EfficientNet-B0 classifier
│   ├── dataset.py          folder-based real/fake image loader
│   ├── preprocessing.py    shared RGB/resize/tensor/normalize logic
│   ├── checkpoint.py       safe load/inspect/save utilities
│   ├── metrics.py          dependency-free binary metrics
│   ├── gradcam.py          pure-PyTorch Grad-CAM
│   ├── config.py           environment-backed settings
│   ├── gradcam_utils.py    compatibility wrapper
│   ├── interfaces/         Phase 3A typed contracts and capability declarations
│   ├── models/             visual architecture catalog and safe factory
│   ├── modalities/         image adapter; video/audio plans and NOT_SUPPORTED stubs
│   ├── temporal/           frame sampling and caller-score aggregation
│   ├── fusion/             software-tested fusion interface, not a fusion model
│   ├── explainability/     evidence helpers that do not invent localization
│   ├── forensics/          forensic reports, heuristics, localization contracts and robustness probes
│   ├── visual/             frequency and spatial artifact feature extractors
│   ├── training/           gated, reproducible Phase 3B training infrastructure
│   ├── evaluation/         Phase 3B metrics and evaluation reports
│   └── experiments/        Phase 3C versioned, gated benchmarking runner
├── pipelines/
│   ├── model_cache.py      thread-safe model cache
│   ├── image_pipeline.py   model-based image inference
│   ├── video_pipeline.py   experimental frame-based scoring
│   ├── audio_pipeline.py   explicit NOT_SUPPORTED response
│   ├── document_pipeline.py explicit NOT_SUPPORTED response
│   └── webcam_pipeline.py  explicit NOT_SUPPORTED response
├── system/
│   ├── router.py           extension routing
│   ├── inference.py        lazy dispatcher and timing
│   └── explain.py          human-readable result text
├── backend/
│   ├── app.py              FastAPI app, CORS, artifact mount
│   ├── routes/inference.py /health and /analyze
│   ├── schemas/inference.py response schemas
│   └── services/inference_service.py upload validation and inference
├── frontend-react/         React + Vite UI
├── train.py                reproducible image training
├── evaluate.py             honest evaluation with JSON report
├── main.py                 CLI entry point
├── tests/                  pytest suite
├── data_engineering/       Phase 1 manifests/adapters/splits and Phase 2 registry/governance/protocols
├── examples/               synthetic manifest fixtures
├── experiments/visual/     empty Phase 3C experiment root; no results stored
├── docs/                   Phase 1–3G.2A dataset/model/experiment/forensics documentation
├── best_model.pth          verified compatible checkpoint
└── training/model.pth      preserved incompatible legacy file
```

---

## Setup

Python 3.10+ is recommended. The implementation was verified with Python 3.13, PyTorch 2.14 CPU and torchvision 0.29.

```bash
python -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate
python -m pip install -r requirements.txt
```

Frontend:

```bash
cd frontend-react
npm ci
cp .env.example .env.local       # optional; edit VITE_API_BASE_URL if needed
```

Environment variables:

| Variable | Default | Purpose |
|---|---|---|
| `INDICDEEPGUARD_CHECKPOINT` | `best_model.pth` | Checkpoint to load |
| `INDICDEEPGUARD_THRESHOLD` | `0.5` | Fake-probability decision threshold |
| `INDICDEEPGUARD_OUTPUT_DIR` | `outputs/` | Grad-CAM artifact directory |
| `INDICDEEPGUARD_REPORT_DIR` | `reports/` | Evaluation report directory |
| `INDICDEEPGUARD_MAX_UPLOAD_MB` | `25` | API upload limit |
| `INDICDEEPGUARD_FORCE_CPU` | `false` | Force CPU inference |
| `INDICDEEPGUARD_CORS_ORIGINS` | local Vite origins | Comma-separated CORS allowlist |
| `VITE_API_BASE_URL` | `http://127.0.0.1:8000` | Frontend backend URL |
| `VITE_MAX_UPLOAD_MB` | `25` | Frontend upload limit |

No secrets or credentials are required or defined.

---

## CLI inference

```bash
python main.py /path/to/image.jpg
python main.py /path/to/image.jpg --no-gradcam --json-only
```

The result is JSON with fields including:

```json
{
  "status": "success",
  "type": "image",
  "filename": "sample.jpg",
  "prediction": "FAKE",
  "fake_probability": 0.12,
  "real_probability": 0.88,
  "confidence": 0.88,
  "threshold": 0.5,
  "model": "EfficientNet-B0",
  "inference_time_ms": 0.0,
  "explanation": "Model-based EfficientNet-B0 classification of a single image.",
  "artifacts": {"gradcam": null}
}
```

The values shown are schema examples, not measured results. Invalid images return `status: "error"` and never a REAL/FAKE fallback.

---

## Training

Prepare this folder structure:

```text
data/
├── train/
│   ├── real/
│   └── fake/
└── val/
    ├── real/
    └── fake/
```

Run:

```bash
python train.py \
  --train-dir data/train \
  --val-dir data/val \
  --epochs 10 \
  --batch-size 16 \
  --lr 1e-4 \
  --seed 42 \
  --init-from best_model.pth
```

To replace an existing destination checkpoint:

```bash
python train.py --checkpoint checkpoints/efficientnet_b0_best.pth \
  --allow-checkpoint-overwrite
```

A timestamped backup is created before replacement. Training logs one JSON line per epoch to `checkpoints/training_history.jsonl`.

---

## Evaluation

```bash
python evaluate.py --data-dir data/test
```

If `data/test/real` and `data/test/fake` are absent, evaluation is BLOCKED and no metrics are written. When valid data exists, a timestamped JSON report is written under `reports/` with accuracy, precision, recall/sensitivity, specificity, F1, ROC-AUC when both classes are present, confusion matrix and class distribution.

These numbers describe only the supplied dataset. Cross-dataset generalization is not established in Phase 0.

---

## Phase 3B visual software (no training run)

The canonical inference path still uses EfficientNet-B0 from `core/model.py`. Phase 3B adds separately importable software modules; none is wired into the default API response and none produces a research result.

```python
from core.models import build_visual_model, XceptionConfig
from core.visual import extract_frequency_features, extract_spatial_artifact_features

model = build_visual_model("xception_v1", config=XceptionConfig())
logits = model(images)                     # (B, 1); higher logit means FAKE
frequency = extract_frequency_features(images)
spatial = extract_spatial_artifact_features(images)
```

`build_visual_model` refuses unknown IDs, unimplemented models (`vision_transformer_v1`) and feature extractors used as classifiers. `pretrained=True` requires an explicit local verified `pretrained_weights_path`; no weights are downloaded.

Training is gated and no real-data run is possible in this checkout:

```python
from core.training import TrainingConfig, check_dataset_gate

report = check_dataset_gate(gate_evidence)  # BLOCKED until complete evidence is supplied
config = TrainingConfig(experiment_id="...")  # explicit_training_approval defaults to False
```

`VisualTrainer.fit()` returns `BLOCKED` without both a passing dataset gate and a scoped `TrainingAuthorization`; no optimizer step or protected checkpoint write occurs. See `docs/PHASE_3B_TRAINING_PIPELINE.md`.

Evaluation utilities accept caller-supplied labels and scores only:

```python
from core.evaluation import EvaluationSample, build_evaluation_report

report = build_evaluation_report(
    samples, experiment_id="...", model_id="xception_v1",
    checkpoint_path=None, split_name="...", software_test=True,
)
```

The report marks software tests explicitly and disclaims accuracy, calibration, cross-dataset and Indic-language claims. See `docs/PHASE_3B_EVALUATION_FRAMEWORK.md`.

---

## Phase 3C visual benchmarking infrastructure (no real experiment run)

Phase 3C adds a versioned, gated experiment runner. It does not execute a benchmark: no eligible local dataset, licence/consent/provenance package, protected holdout or scoped approval exists.

```python
from core.experiments import (
    VisualExperimentConfig, load_split_set, check_experiment_gate,
    VisualExperimentRunner, build_experiment_model,
)
from core.models import XceptionConfig
from core.training import TrainingAuthorization

config = VisualExperimentConfig.from_mapping(versioned_config_mapping)
split = load_split_set(config.split_manifest_path)
gate = check_experiment_gate(
    config,
    split_set=split,
    governance_report=governance_report,
    dataset_gate_evidence=dataset_gate_evidence,
    authorization=TrainingAuthorization(...),
)
if gate.status in {"READY", "READY_SOFTWARE_TEST"}:
    result = VisualExperimentRunner(
        config,
        gate_report=gate,
        split_set=split,
        authorization=authorization,
        dataset_gate_evidence=dataset_gate_evidence,
        model=build_experiment_model(config, model_config=XceptionConfig()),
        train_dataset=train_dataset,
        val_dataset=val_dataset,
        test_dataset=test_dataset,
    ).run()
```

Every run writes to a new `experiments/visual/<experiment_id>/` directory with config, split/dataset references, history, validation-selected checkpoint plus SHA-256, validation and one-time held-out evaluation, error analysis and a machine-readable result. The runner refuses to touch the held-out set when the gate is blocked, refuses existing directories and never writes to `best_model.pth` or `training/model.pth`.

Frequency and spatial descriptors can be analysed independently with `frequency_descriptor_report` and `spatial_descriptor_report`; these are distributions, not classifiers. See `docs/PHASE_3C_EXPERIMENT_PROTOCOL.md` and `docs/PHASE_3C_VISUAL_BENCHMARKING.md`.

---

## Phase 3D first real-data benchmark (blocked)

Phase 3D completed a read-only audit and dataset-discovery pass. No eligible local real dataset, accepted terms, consent/provenance package, verified labels/hashes, protected group-disjoint holdout or explicit scoped `TrainingAuthorization` was supplied. The Phase 3C gate probe returned `BLOCKED` with 21 blockers and created no output directory.

Consequently, no EfficientNet-B0 versus Xception training run, held-out evaluation, checkpoint, result JSON or performance table exists. Both models remain `IMPLEMENTED AND TESTED` software components; their real-data benchmark is `BLOCKED`. Protected checkpoints are unchanged. See `docs/PHASE_3D_DATASET_INTEGRATION.md`, `docs/PHASE_3D_VISUAL_BENCHMARK_RESULTS.md` and `docs/PHASE_3D_IMPLEMENTATION_REPORT.md`.

---

## Backend

```bash
uvicorn backend.app:app --host 127.0.0.1 --port 8000 --reload
```

Endpoints:

- `GET /health` (unchanged)
- `POST /analyze?gradcam=true|false&threshold=0.5` with optional Phase 3F parameters: `forensics`, `include_regions`, `include_descriptors`, `include_uncertainty`, `include_localization`, `include_robustness`, `robustness_transform`, `robustness_value`, `robustness_seed`, `compare_transformed_prediction`
- `GET /artifacts/<filename>` for generated Grad-CAM and robustness preview images

Examples:

```bash
# Canonical analysis (legacy fields plus nested forensic evidence)
curl -X POST "http://127.0.0.1:8000/analyze?gradcam=false" \
  -F "file=@/path/to/image.jpg"

# Legacy-only response shape
curl -X POST "http://127.0.0.1:8000/analyze?forensics=false" \
  -F "file=@/path/to/image.jpg"

# Exploratory robustness preview (not a benchmark)
curl -X POST "http://127.0.0.1:8000/analyze?include_robustness=true&robustness_transform=jpeg&robustness_value=80&robustness_seed=7&compare_transformed_prediction=true" \
  -F "file=@/path/to/image.jpg"
```

Supported uploads: JPG, JPEG, PNG, BMP, TIFF with matching declared MIME type and leading-byte signature. Other modalities return explicit errors or `NOT_SUPPORTED`. Inference runs off the event loop; uploads are streamed to temporary files with a byte-size cap, and decoded images must satisfy configurable dimension/pixel limits. Model-generated localization, calibrated uncertainty and validated robustness metrics are not available. See [`docs/PHASE_3F_API_CONTRACT.md`](docs/PHASE_3F_API_CONTRACT.md).

---

## Frontend

```bash
cd frontend-react
npm run dev
```

The UI posts to `${VITE_API_BASE_URL}/analyze`, shows fake probability, real probability, selected-class confidence, inference time and a Grad-CAM image only when a real artifact URL exists. Phase 3F adds an upload preview, forensic options, heuristic region overlays in original pixel coordinates, per-component runtime/implementation statuses, descriptor and uncertainty summaries, an exploratory robustness preview, a structured report view and JSON export. Heuristic scores are labelled as review aids, never as probabilities or localization masks. Hardcoded demo authentication was removed. See [`docs/PHASE_3F_FRONTEND_GUIDE.md`](docs/PHASE_3F_FRONTEND_GUIDE.md).

---

## Tests

```bash
python -m pytest -q
cd frontend-react && npm run lint && npm run build
```

The Python suite uses synthetic images only for software verification. It does not download datasets or pretrained weights and does not require a GPU. Phase 3F integration coverage is in `tests/test_phase3f.py` (orchestration, status separation, failure isolation, cache reuse, upload validation, robustness preview, API contract preservation and protected checkpoint hashes). Phase 3G readiness coverage is in `tests/test_phase3g.py` (registry classification, manifest/governance preservation, reproducible synthetic splits, blocked cross-dataset/Telugu protocols, gate refusal, CLI exit codes, model catalog boundaries and protected checkpoint hashes). Phase 3G.1 coverage is in `tests/test_phase3g_1.py` (recognized and unknown layouts, missing annotations/root, label and source-relationship preservation, SHA-256 checks, deterministic frame replay and timestamps, group-disjoint splits, integrity blockers, governance/gate refusal, model compatibility and protected checkpoints). Phase 3G.2A coverage is in `tests/test_phase3g_2a.py` (scoped discovery statuses, unknown/ambiguous metadata rejection, explicit metadata preservation, SHA-256 integrity, deterministic synthetic-video frames, group-disjoint splits, all twelve dataset-gate conditions, governance/experiment-gate refusal, machine-readable CLI output and nonzero invalid-input exit codes). Phase 3G.4 coverage is in `tests/test_phase3g_4.py` (all seven discovery states, official-line and checksum rejection, explicit annotation mapping, registry/adapter/CLI surface preservation, inventory, gate refusal and blocked CLI exit codes). Frontend verification is ESLint plus a production Vite build; no frontend test runner is configured.

Dataset tooling checks (no download, training or checkpoint writes):

```bash
python -m data_engineering.cli validate --manifest examples/synthetic_manifest.jsonl --check-files
python -m data_engineering.cli audit --manifest examples/synthetic_manifest.jsonl
python -m data_engineering.cli adapters
python -m data_engineering.cli registry
python -m data_engineering.cli governance \
  --manifest examples/synthetic_manifest.jsonl \
  --json-report /tmp/opencode/governance.json --force
python -m data_engineering.cli research-report \
  --manifest examples/synthetic_manifest.jsonl \
  --output /tmp/opencode/research_readiness.json --force
python -m data_engineering.cli split \
  --manifest examples/synthetic_manifest.jsonl --base-dir examples \
  --output-dir /tmp/opencode/phase3g_splits \
  --ratios 0.5 0.25 0.25 --seed 20261129 \
  --group-policy identity --force
python -m data_engineering.cli protocol \
  --manifest examples/synthetic_manifest.jsonl --base-dir examples \
  --scenario cross_dataset --output /tmp/opencode/phase3g_cross_dataset.json \
  --seed 20261129 --force
python -m data_engineering.cli training-readiness \
  --manifest examples/synthetic_manifest.jsonl
```

`governance`, `protocol --scenario cross_dataset`, `research-report` and `training-readiness` return exit code `2` with an explicit `BLOCKED` status on the current checkout; that is the expected, honest result until authorised real data is supplied. The synthetic `split` command succeeds as tooling verification only and must never be cited as research data.

### Phase 3G.1 FaceForensics++ onboarding — user-supplied inputs required

No FaceForensics++ data is present. The following inputs must be supplied by the user; this repository does not download data, accept terms, contact the owners, upload anything or generate authorization:

1. an authorized local root containing `original_sequences/` and `manipulated_sequences/` (passed with `--root` or `INDICDEEPGUARD_FACEFORENSICS_ROOT`);
2. an explicit opaque dataset version (`--dataset-version`);
3. per-file annotations with `label`, `manipulation_type`, `identity_id`, `original_source_id`, `source_video_id`, `split_group`, `license`, `consent_status`, `collection_source`, `dataset_version`, `annotation_provenance` and `target_sequence_id`;
4. owner-supplied authorization evidence (JSON) recording terms acceptance and permitted-use scope — the workflow only summarizes it;
5. provenance and consent evidence for the specific local copy;
6. a reviewed registry update changing the existing FaceForensics++ entry from `BLOCKED`;
7. a protected, group-disjoint split keeping originals and manipulated derivatives together;
8. a scoped written `TrainingAuthorization` matching a versioned `VisualExperimentConfig`.

Verified read-only workflow (run only after inputs 1–5 exist):

```bash
export INDICDEEPGUARD_FACEFORENSICS_ROOT="/absolute/path/to/authorized/FaceForensics++"
export FF_ANNOTATIONS="/absolute/path/to/owner_annotations.jsonl"
export FF_AUTHORIZATION="/absolute/path/to/owner_authorization_evidence.json"
export FF_VERSION="OWNER_VERSION_TOKEN"
export FF_OUTPUT="/tmp/opencode/phase3g1_faceforensics"

python -m data_engineering.cli ff-discover \
  --root "$INDICDEEPGUARD_FACEFORENSICS_ROOT" \
  --annotation-path "$FF_ANNOTATIONS" \
  --authorization-path "$FF_AUTHORIZATION" \
  --dataset-version "$FF_VERSION" \
  --media-subdir videos --modality video \
  --output-dir "$FF_OUTPUT" --force

python -m data_engineering.cli ff-audit \
  --manifest "$FF_OUTPUT/faceforensics_manifest.jsonl" \
  --base-dir "$INDICDEEPGUARD_FACEFORENSICS_ROOT" \
  --root "$INDICDEEPGUARD_FACEFORENSICS_ROOT" \
  --authorization-path "$FF_AUTHORIZATION" \
  --output-dir "$FF_OUTPUT" --force

python -m data_engineering.cli ff-frames \
  --manifest "$FF_OUTPUT/faceforensics_manifest.jsonl" \
  --base-dir "$INDICDEEPGUARD_FACEFORENSICS_ROOT" \
  --output-dir "$FF_OUTPUT/frames" --max-frames 8 \
  --version faceforensics_frame_v1 --force

python -m data_engineering.cli ff-split \
  --manifest "$FF_OUTPUT/faceforensics_manifest.jsonl" \
  --base-dir "$INDICDEEPGUARD_FACEFORENSICS_ROOT" \
  --output-dir "$FF_OUTPUT/splits" \
  --ratios 0.7 0.15 0.15 --seed 42 \
  --group-policy source_video --force
```

`ff-discover` writes a candidate manifest only; `ff-audit` remains blocked while the registry is `BLOCKED`; `ff-frames` never modifies source media; `ff-split` has no unknown-group escape hatch. See [`docs/PHASE_3G_1_ONBOARDING_GUIDE.md`](docs/PHASE_3G_1_ONBOARDING_GUIDE.md) for the full annotation and evidence schemas.

### Phase 3G.2A DFDC Preview onboarding — user-supplied inputs required

Phase 3G.2A uses only Meta's DFDC dataset page and arXiv:1910.08854 as authoritative dataset sources. DFDC Preview (a separate 5K-video, two-algorithm release) is **not** treated as the 124K-video full DFDC competition dataset. ForgeryNet has a separate Phase 3G.4 readiness workflow and is never merged with DFDC. No DFDC Preview data is present; the user must supply:

1. an authorized local Preview root with root-level `dataset.json` (passed with `--root` or `INDICDEEPGUARD_DFDC_PREVIEW_ROOT`);
2. an explicit opaque dataset version (`--dataset-version`);
3. per-file annotations with `label`, `manipulation_type`, target and swapped identities, original/source/target-video and clip IDs, split assignment/group, `license`, `consent_status`, `collection_source`, `dataset_version`, `annotation_provenance` and `target_sequence_id`;
4. owner-supplied authorization evidence recording the user's own terms review and permitted-use scope — the workflow only summarizes it;
5. provenance and consent evidence for that specific local copy;
6. a reviewed registry update changing the `dfdc-preview` entry from `BLOCKED`;
7. a protected group-disjoint split keeping target videos, swaps and related identities together;
8. a versioned `VisualExperimentConfig` plus a scoped written `TrainingAuthorization` matching the dataset, split, model and experiment.

Verified read-only workflow (run only after inputs 1–5 exist):

```bash
export INDICDEEPGUARD_DFDC_PREVIEW_ROOT="/absolute/path/to/authorized/DFDC Preview"
export DFDC_ANNOTATIONS="/absolute/path/to/owner_annotations.jsonl"
export DFDC_AUTHORIZATION="/absolute/path/to/owner_authorization_evidence.json"
export DFDC_VERSION="OWNER_VERSION_TOKEN"
export DFDC_OUTPUT="/tmp/opencode/phase3g2a_dfdc_preview"

python -m data_engineering.cli dfdc-discover \
  --root "$INDICDEEPGUARD_DFDC_PREVIEW_ROOT" \
  --annotation-path "$DFDC_ANNOTATIONS" \
  --authorization-path "$DFDC_AUTHORIZATION" \
  --dataset-version "$DFDC_VERSION" \
  --output-dir "$DFDC_OUTPUT" --force

python -m data_engineering.cli dfdc-audit \
  --manifest "$DFDC_OUTPUT/dfdc_preview_manifest.jsonl" \
  --base-dir "$INDICDEEPGUARD_DFDC_PREVIEW_ROOT" \
  --root "$INDICDEEPGUARD_DFDC_PREVIEW_ROOT" \
  --authorization-path "$DFDC_AUTHORIZATION" \
  --output-dir "$DFDC_OUTPUT" --force

python -m data_engineering.cli dfdc-frames \
  --manifest "$DFDC_OUTPUT/dfdc_preview_manifest.jsonl" \
  --base-dir "$INDICDEEPGUARD_DFDC_PREVIEW_ROOT" \
  --output-dir "$DFDC_OUTPUT/frames" --max-frames 8 \
  --version dfdc_preview_frame_v1 --force

python -m data_engineering.cli dfdc-split \
  --manifest "$DFDC_OUTPUT/dfdc_preview_manifest.jsonl" \
  --base-dir "$INDICDEEPGUARD_DFDC_PREVIEW_ROOT" \
  --output-dir "$DFDC_OUTPUT/splits" \
  --ratios 0.7 0.15 0.15 --seed 42 \
  --group-policy source_video --force

python -m data_engineering.cli dfdc-readiness \
  --manifest "$DFDC_OUTPUT/dfdc_preview_manifest.jsonl" \
  --base-dir "$INDICDEEPGUARD_DFDC_PREVIEW_ROOT" \
  --root "$INDICDEEPGUARD_DFDC_PREVIEW_ROOT" \
  --authorization-path "$DFDC_AUTHORIZATION" \
  --split-dir "$DFDC_OUTPUT/splits" \
  --split-reference "$DFDC_OUTPUT/splits/split_report.json" \
  --experiment-config "/absolute/path/to/visual_experiment_config.json" \
  --output "$DFDC_OUTPUT/dfdc_readiness.json" --force
```

`dfdc-discover` writes a candidate manifest only; `dfdc-audit` and `dfdc-readiness` are expected to return exit `2` with `BLOCKED` while the registry entry is blocked. `dfdc-frames` never modifies source media, and `dfdc-split` has no unknown-group escape hatch. No command downloads data, accepts terms, creates a `TrainingAuthorization`, trains a model or writes a protected checkpoint. See [`docs/PHASE_3G_2A_ONBOARDING_GUIDE.md`](docs/PHASE_3G_2A_ONBOARDING_GUIDE.md) for exact file schemas.

### Phase 3G.4 ForgeryNet onboarding — user-supplied inputs required

ForgeryNet is an independent candidate, not an extension of DFDC Preview, full DFDC or FaceForensics++. Only the official project page, repository, OpenDataLab catalogue and arXiv:2103.05630 were used; OpenDataLab page content could not be read and no mirror claim is made. No ForgeryNet root is configured, so real discovery is `BLOCKED` (`NOT_CONFIGURED`). The user must supply:

- an authorized local copy through the documented public download route;
- an explicit root, preferably `INDICDEEPGUARD_FORGERYNET_ROOT`;
- a caller-verified `sha256`/`md5` checksum manifest for that exact copy;
- authoritative official list files plus a per-file owner annotation file naming each list line;
- explicit labels, manipulation methods, opaque identity/source/split-group metadata and source-video IDs;
- licence, consent, collection-source, dataset-version and annotation-provenance evidence;
- a protected group-disjoint split, versioned `VisualExperimentConfig` and scoped written authorization.

```bash
export INDICDEEPGUARD_FORGERYNET_ROOT="/absolute/path/to/authorized/ForgeryNet"

python -m data_engineering.cli forgerynet-discover \
  --root "$INDICDEEPGUARD_FORGERYNET_ROOT" \
  --annotation-path /absolute/path/to/annotations.jsonl \
  --integrity-path /absolute/path/to/integrity.json \
  --dataset-version OWNER_VERSION_TOKEN \
  --output-dir /absolute/path/to/forgerynet_output --force

python -m data_engineering.cli forgerynet-audit \
  --manifest /absolute/path/to/forgerynet_output/forgerynet_manifest.jsonl \
  --base-dir "$INDICDEEPGUARD_FORGERYNET_ROOT" \
  --root "$INDICDEEPGUARD_FORGERYNET_ROOT" \
  --integrity-path /absolute/path/to/integrity.json \
  --output-dir /absolute/path/to/forgerynet_audit --force

python -m data_engineering.cli forgerynet-readiness \
  --manifest /absolute/path/to/forgerynet_output/forgerynet_manifest.jsonl \
  --base-dir "$INDICDEEPGUARD_FORGERYNET_ROOT" \
  --root "$INDICDEEPGUARD_FORGERYNET_ROOT" \
  --integrity-path /absolute/path/to/integrity.json \
  --split-dir /absolute/path/to/split_manifests \
  --experiment-config /absolute/path/to/visual_experiment_config.json \
  --output /absolute/path/to/forgerynet_readiness.json --force
```

`forgerynet-discover` writes a candidate manifest only; `forgerynet-audit` and `forgerynet-readiness` are expected to return exit `2` with `BLOCKED` while the registry entry is blocked. No command downloads data, accepts terms, creates a `TrainingAuthorization`, trains a model or writes a protected checkpoint. See [`docs/PHASE_3G_4_FORGERYNET_ACCESS_GUIDE.md`](docs/PHASE_3G_4_FORGERYNET_ACCESS_GUIDE.md) for exact schemas and all seven discovery states.

---

## Known limitations

- Only images are genuinely supported. Video is experimental frame scoring; audio/documents/webcam are not supported.
- The checkpoint has no documented dataset provenance or verification metadata.
- Raw sigmoid probabilities are not calibrated; no ECE, abstention or uncertainty estimates exist.
- No face detection, identity grouping, temporal model, audio model or multimodal fusion.
- No real datasets are included. Only synthetic software-test manifests and flat-colour PNG fixtures exist; they must never produce research metrics or be used as training evidence.
- No verified licence acceptance, consent record, annotation provenance or language-labelled holdout is included; see the Phase 2 registry and governance documents.
- The Phase 3B Xception-style model is from scratch and untrained; it is a forward-pass software component, not a detector.
- Frequency and spatial outputs are descriptors, not predictions, proof of manipulation or localization.
- Phase 3B training requires separate dataset documentation and scoped human approval; real-data training and research evaluation remain `BLOCKED`.
- Phase 3C provides only gated infrastructure and software tests; no EfficientNet/Xception benchmark, held-out result or research-validated model exists.
- Phase 3D dataset integration and the first real-data visual benchmark are `BLOCKED`; no result table was fabricated.
- Phase 3G real-data discovery found zero eligible datasets; registry/governance and manifest schemas were preserved, but no dataset was onboarded, no licence was accepted and no training authorization exists.
- Phase 3G.1 adds read-only FaceForensics++ mapping and frame tooling, but no authorized local copy, accepted terms, provenance/consent package, protected split or scoped training approval exists; synthetic fixture tests are not research evidence.
- Phase 3G.2A adds read-only DFDC Preview mapping, frames, splits and readiness tooling, but no authorized local copy, accepted terms, provenance/consent package, protected split or scoped training approval exists. Preview facts are not transferred to full DFDC, ForgeryNet or FaceForensics++; synthetic fixture tests are not research evidence.
- Phase 3G.4 adds read-only ForgeryNet mapping and readiness tooling, but no authorized local copy, caller-verified checksums, accepted terms, provenance/consent package, protected split or scoped training approval exists. Its official facts and source conflicts are not research evidence; synthetic fixture tests are not ForgeryNet data.
- No authentication, database or public deployment hardening; `/artifacts` remains an unauthenticated static mount with residual collision/lifetime issues documented in [`docs/PHASE_3F_SECURITY_REVIEW.md`](docs/PHASE_3F_SECURITY_REVIEW.md).
- Grad-CAM is a visualization aid, not proof of manipulation.
- Forensic region boxes are deterministic heuristic rankings, not model-generated manipulation masks or probabilities; robustness previews are exploratory transforms, not validated accuracy/degradation measurements.

---

## Later work (not implemented or blocked)

1. **Complete Phase 3G.2A — first DFDC Preview onboarding:** manually supply an authorized local Preview copy, explicit annotations, owner-recorded terms/provenance evidence and an opaque version; run the read-only `dfdc-*` workflow; update the registry from `BLOCKED`; create a protected group-disjoint split; obtain scoped approval; then run a separately approved training/evaluation job. See [`docs/PHASE_3G_2A_IMPLEMENTATION_REPORT.md`](docs/PHASE_3G_2A_IMPLEMENTATION_REPORT.md).
2. **Complete Phase 3G.1 — FaceForensics++ onboarding:** use the separate read-only `ff-*` workflow with its own authorized root, annotations and governance evidence. See [`docs/PHASE_3G_1_IMPLEMENTATION_REPORT.md`](docs/PHASE_3G_1_IMPLEMENTATION_REPORT.md).
3. **Complete Phase 3G.4 — ForgeryNet onboarding:** independently supply an authorized local copy, caller-verified checksums, official list files with per-file line annotations, explicit identity/source metadata, accepted permitted-use evidence, a protected split and scoped approval; run the read-only `forgerynet-*` workflow before any registry change. See [`docs/PHASE_3G_4_FORGERYNET_IMPLEMENTATION_REPORT.md`](docs/PHASE_3G_4_FORGERYNET_IMPLEMENTATION_REPORT.md).
4. Face-aware visual training and genuine cross-dataset evaluation on real held-out data.
5. Speech-aware audio detection and Telugu/Indic evaluation (no audio model or verified Telugu corpus exists yet).
6. Temporal modelling and reliability-aware multimodal fusion.
7. Calibrated uncertainty and research-validated forensic interpretation (the Phase 3F report is software evidence only).
8. Hardened deployment and authenticated UI.

**Exact next recommended action:** Supply an authorized DFDC Preview root, an opaque dataset version, authoritative `dataset.json` metadata and per-file annotations, owner-recorded terms acceptance and permitted-use scope, consent/provenance evidence for that copy, opaque target/swapped identity and source-video/clip tokens, a protected group-disjoint split and a scoped written `TrainingAuthorization` matching a versioned `VisualExperimentConfig`. ForgeryNet, if chosen instead, needs its own independent root, caller-verified checksums, official list-line annotations, identity/source metadata, accepted permitted-use evidence, protected split and scoped authorization; no DFDC evidence transfers to it. No research claim is permitted before an independently reviewed held-out result exists.

9. After those prerequisites exist, run the Phase 3C protocol with authorised data, a protected holdout and scoped approval, then independently evaluate and compare the EfficientNet-B0 and Xception models under identical conditions. DFDC Preview, ForgeryNet and FaceForensics++ must not be merged as one dataset.

Swecha Corpus, if used later, must be treated as authentic Indic-language media unless the data owner supplies separate manipulation labels, permissions, consent and language metadata. It must not be described as containing deepfake-labelled samples by default, and private community data must not be uploaded externally.
