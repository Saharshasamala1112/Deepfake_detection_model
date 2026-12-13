/**
 * Reference snapshot of the capability declarations returned by the live
 * analysis API under `forensics.component_availability.existing_capability_declarations`
 * (schema `indicdeepguard_phase3e_component_availability_v1`).
 *
 * This snapshot is used for static orientation only. The Evidence explorer
 * renders the authoritative per-run declarations from the API response.
 * It is a Phase 3L mirror of `core/interfaces/contracts.py`.
 */

export const CAPABILITY_SNAPSHOT_SCHEMA = "indicdeepguard_phase3e_component_availability_v1";

export const capabilities = [
  {
    id: "image_classification",
    modality: "image",
    implementation: "IMPLEMENTED AND TESTED",
    runtime: "SUCCESS",
    description: "Existing EfficientNet-B0 one-logit image classifier and shared preprocessing.",
    boundary: "No research accuracy, calibration, Indic-language or cross-dataset claim.",
  },
  {
    id: "image_gradcam_heatmap",
    modality: "image",
    implementation: "IMPLEMENTED AND TESTED",
    runtime: "SUCCESS",
    description: "Pure-PyTorch Grad-CAM artifact for the existing image model.",
    boundary: "A heatmap is not a validated forensic localization or causal explanation.",
  },
  {
    id: "visual_frequency_features",
    modality: "image",
    implementation: "IMPLEMENTED AND TESTED",
    runtime: "SUCCESS",
    description: "Deterministic FFT, DCT and high-frequency descriptor extraction.",
    boundary: "Features are not predictions and frequency anomalies are not proof of manipulation.",
  },
  {
    id: "visual_spatial_artifact_features",
    modality: "image",
    implementation: "IMPLEMENTED AND TESTED",
    runtime: "SUCCESS",
    description: "Texture, boundary, resampling and compression-related descriptors.",
    boundary: "Descriptors are not exact manipulation localization or method attribution.",
  },
  {
    id: "descriptor_distribution_analysis",
    modality: "image",
    implementation: "IMPLEMENTED AND TESTED",
    runtime: "SUCCESS",
    description: "Per-descriptor distributions and single-feature rank separation for caller-supplied features and labels.",
    boundary: "Descriptors are not trained detectors, predictions or manipulation evidence.",
  },
  {
    id: "video_frame_scoring",
    modality: "video",
    implementation: "IMPLEMENTED AND TESTED",
    runtime: "SUCCESS",
    description: "Experimental frame-by-frame scoring using the image model.",
    boundary: "Frame-level scoring is not temporal deepfake detection.",
  },
  {
    id: "video_temporal_model",
    modality: "video",
    implementation: "IMPLEMENTED AND TESTED",
    runtime: "NOT_SUPPORTED",
    description: "Temporal architecture software: transformer/GRU sequence models, feature extraction, masking and clip inference interfaces.",
    boundary: "Architecture software only. No trained temporal weights, no real-data evaluation, and no temporal detection accuracy claim is permitted.",
  },
  {
    id: "forensic_evidence_report",
    modality: "multimodal",
    implementation: "IMPLEMENTED AND TESTED",
    runtime: "SUCCESS",
    description: "Serializes only caller-supplied evidence and explicit claim boundaries.",
    boundary: "The report format does not create localization, timestamp or interval evidence.",
  },
  {
    id: "fusion_interface",
    modality: "multimodal",
    implementation: "PARTIALLY IMPLEMENTED",
    runtime: "NOT_SUPPORTED",
    description: "Software-tested contract that routes declared modality results and refuses unvalidated combination.",
    boundary: "This is a fusion interface, not a scientifically validated fusion model.",
  },
  {
    id: "visual_evaluation_framework",
    modality: "image",
    implementation: "IMPLEMENTED AND TESTED",
    runtime: "SUCCESS",
    description: "Metric calculations, threshold/calibration analysis and grouped reports.",
    boundary: "Software metric verification is not research evaluation or a benchmark result.",
  },
  {
    id: "visual_benchmark_protocol",
    modality: "image",
    implementation: "IMPLEMENTED AND TESTED",
    runtime: "BLOCKED",
    description: "Documented protocol for fair EfficientNet/Xception comparison using identical splits and frozen thresholds.",
    boundary: "A protocol is not a benchmark result or superiority evidence.",
  },
  {
    id: "visual_experiment_runner",
    modality: "image",
    implementation: "IMPLEMENTED AND TESTED",
    runtime: "BLOCKED",
    description: "Versioned, gated runner with validation-based checkpoint selection, held-out isolation and machine-readable artifacts.",
    boundary: "Infrastructure only. No real-data experiment ran without an eligible dataset and scoped approval.",
  },
  {
    id: "visual_training_infrastructure",
    modality: "image",
    implementation: "IMPLEMENTED AND TESTED",
    runtime: "BLOCKED",
    description: "Gated, reproducible experiment config, seed control, optimizer/scheduler and history.",
    boundary: "Training requires dataset gate evidence and explicit scoped approval; no real run was performed.",
  },
  {
    id: "visual_xception_forward",
    modality: "image",
    implementation: "IMPLEMENTED AND TESTED",
    runtime: "SUCCESS",
    description: "Modular from-scratch Xception-style forward pass with one FAKE logit.",
    boundary: "Software forward pass only; no pretrained or researched weights are supplied.",
  },
  {
    id: "audio_spoof_detection",
    modality: "audio",
    implementation: "NOT IMPLEMENTED",
    runtime: "NOT_SUPPORTED",
    description: "No log-Mel/LFCC/CQCC CNN, audio embedding classifier or spoof detector exists.",
    boundary: "Audio energy, duration and spectrogram-through-image-model are not classifiers.",
  },
  {
    id: "audio_video_consistency",
    modality: "multimodal",
    implementation: "NOT IMPLEMENTED",
    runtime: "NOT_SUPPORTED",
    description: "No synchronization, lip-motion or cross-modal alignment model exists.",
    boundary: "Pair provenance checks are not evidence of audio-video consistency.",
  },
  {
    id: "descriptor_based_classifier",
    modality: "image",
    implementation: "NOT IMPLEMENTED",
    runtime: "NOT_SUPPORTED",
    description: "No frequency/spatial descriptor classifier was trained or evaluated as a separate experimental model.",
    boundary: "Descriptor summaries must not be presented as detection decisions.",
  },
  {
    id: "validated_multimodal_fusion_model",
    modality: "multimodal",
    implementation: "NOT IMPLEMENTED",
    runtime: "NOT_SUPPORTED",
    description: "No trained or calibrated multimodal fusion model exists.",
    boundary: "No multimodal detection or reliability-weighted combination is claimed.",
  },
  {
    id: "validated_visual_research_model",
    modality: "image",
    implementation: "NOT IMPLEMENTED",
    runtime: "NOT_SUPPORTED",
    description: "No authorised real-data trained and independently evaluated visual model exists.",
    boundary: "No accuracy, generalization, Telugu/Indic or production claim is permitted.",
  },
  {
    id: "validated_visual_benchmark",
    modality: "image",
    implementation: "NOT IMPLEMENTED",
    runtime: "NOT_SUPPORTED",
    description: "No authorised, trained and independently evaluated visual model comparison exists.",
    boundary: "No accuracy, robustness or architecture-superiority claim is permitted.",
  },
];

export const capabilityCounts = capabilities.reduce((counts, capability) => {
  counts[capability.implementation] = (counts[capability.implementation] || 0) + 1;
  return counts;
}, {});

export const NAV_ITEMS = [
  { path: "/overview", label: "Overview", icon: "overview" },
  {
    path: "/investigate/image",
    label: "Investigations",
    icon: "scan",
    children: [
      { path: "/investigate/image", label: "Image analysis", icon: "image" },
      { path: "/investigate/video", label: "Video analysis", icon: "video", badge: "gated" },
      { path: "/investigate/audio", label: "Audio analysis", icon: "wave", badge: "unavailable" },
      { path: "/multimodal", label: "Multimodal preview", icon: "layers" },
      { path: "/evidence", label: "Evidence explorer", icon: "fingerprint" },
    ],
  },
  { path: "/research", label: "Research", icon: "flask" },
  { path: "/datasets", label: "Datasets", icon: "database" },
  { path: "/reports", label: "Reports", icon: "file" },
  { path: "/system", label: "Settings", icon: "cpu" },
];

export const NAV_GROUPS = [
  { label: "Primary", items: NAV_ITEMS },
];

export const ROUTE_META = {
  "/overview": { title: "Overview", section: "Overview" },
  "/investigate/image": { title: "Image analysis", section: "Investigations" },
  "/investigate/video": { title: "Video analysis", section: "Investigations" },
  "/investigate/audio": { title: "Audio analysis", section: "Investigations" },
  "/multimodal": { title: "Multimodal preview", section: "Investigations" },
  "/evidence": { title: "Evidence explorer", section: "Investigations" },
  "/datasets": { title: "Dataset laboratory", section: "Datasets" },
  "/research": { title: "Research laboratory", section: "Research" },
  "/reports": { title: "Reports", section: "Reports" },
  "/system": { title: "System & access", section: "Settings" },
};
