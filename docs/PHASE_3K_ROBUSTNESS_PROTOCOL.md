# Phase 3K — Robustness Protocol

**Status:** IMPLEMENTED AND TESTED (software framework only)  
**Date:** 2026-12-10  
**Module:** `core/evaluation/protocol.py`

## 1. Purpose

Define a reproducible methodology for evaluating detection under realistic distribution shifts. Synthetic robustness tests establish software behavior only; they are not evidence of real-world robustness.

## 2. Transformation Registry

Every transformation is documented with: name, kind, fixed parameters, parameter range, whether it preserves the semantic label, description and limitation. `robustness_matrix()` returns the full registry.

### Pixel transforms (implemented, deterministic)

| Name | Fixed parameter | Range | Label-preserving | Limitation |
|---|---|---|---|---|
| `jpeg_compression` | quality 30 | 10–95 | yes | fixed quality; not a real codec chain |
| `resolution_scale` | 0.5 | 0.25–0.9 | yes | proxy for capture/transcode loss |
| `brightness_shift` | +20 | −60–60 | yes | no sensor-specific exposure model |
| `contrast_scale` | 0.8 | 0.4–1.6 | yes | global affine change only |
| `gaussian_blur` | kernel 5 | 3–15 | yes | radius not tied to a device |
| `gaussian_noise` | sigma 8.0 | 1–30 | yes | synthetic noise |
| `center_crop` | 0.8 | 0.5–0.95 | yes | assumes content survives a central crop |

### Temporal / multimodal transforms (documented, not applied at frame level)

| Name | Kind | Why not applied |
|---|---|---|
| `frame_rate_resample` | temporal | Requires the full video ingestion pipeline |
| `av_desynchronization` | multimodal | Requires supported audio and multimodal inference |

## 3. Determinism Requirements

- Pixel transforms are pure functions of the frame and parameters.
- `gaussian_noise` uses `numpy.random.default_rng(seed)`; the same seed and frame give identical output, different seeds give different noise.
- No transform uses wall-clock time or global RNG state.
- Every robustness report must record the transformation name, parameters, seed and code version.

## 4. Evaluation Design (Methodology)

For an authorized dataset:
1. Fix the clean evaluation set and its protocol fingerprint.
2. Apply each transformation to the same held-out samples; never re-select checkpoints on transformed data.
3. Report clean and transformed metrics side by side, with group-aware confidence intervals on the paired difference.
4. Degradation is `transformed − clean`, reported per metric; undefined metrics stay `None`.
5. Never report only the worst case or only the best case.

## 5. Label Preservation

All registered transforms declare `preserves_semantic_label = true`, but this is an assumption, not a measurement. Crop and heavy compression can remove the manipulation signal; a report must state that the assumption may fail and must not silently relabel samples.

## 6. What Synthetic Tests Establish

- Transform determinism and shape/dtype preservation.
- Registry completeness and documentation.
- Seeded reproducibility.

They do **not** establish robustness, accuracy or generalization.

## 7. Limitations

- No real shifted data was evaluated.
- Parameters are fixed illustrative values, not tuned to any deployment.
- Audio and multimodal shifts remain unimplemented.
