# Phase 3F Frontend Guide

The React 19 + Vite frontend is extended, not replaced. Phase 0 result fields and the existing Grad-CAM URL behavior remain unchanged.

## 1. Files

| File | Role |
|---|---|
| `frontend-react/src/pages/Dashboard.jsx` | Upload, validation, options, loading/error state and API request |
| `frontend-react/src/api.js` | Query construction and JSON/error handling for `/analyze` |
| `frontend-react/src/components/UploadBox.jsx` | Drag/drop, file picker, client-side MIME/extension/size validation |
| `frontend-react/src/components/ResultCard.jsx` | Original classifier result, original image preview, Grad-CAM and report mount |
| `frontend-react/src/components/ForensicReport.jsx` | Component statuses, overlays, descriptors, uncertainty, robustness and JSON export |
| `frontend-react/src/App.css` | Additional forensic and responsive styling |
| `frontend-react/src/config.js` | Existing `API_BASE_URL`, `MAX_UPLOAD_MB` and `artifactUrl` helpers |

## 2. Upload-to-result flow

```text
UploadBox -> Dashboard file state -> object URL preview
  -> options fieldset -> analyzeImage(file, queryOptions)
  -> POST /analyze multipart
  -> ResultCard (classifier result)
  -> ForensicReport (nested evidence)
```

`Dashboard.jsx` revokes object URLs when the selected file changes or the component unmounts. The analysis button is disabled until a valid file is selected and during loading.

## 3. User controls

- Grad-CAM artifact generation.
- Forensic evidence report on/off.
- Heuristic region overlay on/off.
- Frequency/spatial descriptors on/off.
- Uncertainty review on/off.
- Explicit localization-availability reporting on/off.
- Decision threshold (optional, validated client-side as `0..1`).
- Exploratory robustness preview on/off.
- Transform name, parameter and seed.
- Exploratory transformed-prediction comparison on/off.

Forensic sub-options are disabled when `forensics=false`. Robustness fields are shown only when the preview is enabled.

## 4. Result presentation

### 4.1 Prediction section

The existing fake/real probability, selected-class confidence, threshold, inference time, explanation, model and device fields are retained. Grad-CAM is shown only when a real artifact URL exists.

A boundary note states that the classifier result is authoritative and review aids do not change it.

### 4.2 Component availability

`ForensicReport.jsx` renders each `components` entry with:

- human-readable name;
- runtime status pill;
- reason for that specific run;
- implementation status in small text.

Runtime and implementation vocabularies are kept visually distinct.

### 4.3 Heuristic region overlays

Boxes are positioned using `region.normalized` values `[x1, y1, x2, y2]` from the original-pixel-space report. The overlay is layered over the locally generated object URL of the original upload, so no server round trip is required for the preview.

Each box is labelled and each list row shows:

- patch id;
- heuristic anomaly score (explicitly not a probability);
- original pixel coordinates.

The UI text states that boxes are review aids, not manipulation masks or model-generated localization.

### 4.4 Descriptors

Scalar frequency and spatial summary values are shown in two columns. Array/map values are omitted from the compact view; the complete payload remains available in the structured report and JSON export. Descriptors are labelled as non-predictive features.

### 4.5 Uncertainty and review

The UI shows the outcome, heuristic margin, classifier confidence, reasons and the explicit `NOT IMPLEMENTED` calibration status. It never presents the heuristic margin as calibrated confidence.

### 4.6 Grad-CAM state

A successful Grad-CAM result is summarized with its explicit boundary. Unavailable or disabled states are shown as neutral notes. The private artifact path is never used by the frontend; only URLs are rendered.

### 4.7 Robustness preview

When present, the transformed artifact is shown with:

- transform name, seed and transform count;
- before/after dimensions;
- source immutability;
- reproducibility hashes and parameters in a collapsible section;
- optional exploratory original/transformed prediction comparison;
- explicit claim boundary.

No accuracy, degradation percentage or benchmark comparison is computed or displayed.

### 4.8 Structured view and export

A `<details>` section shows the exact nested forensic report JSON. **Export JSON** downloads the whole `/analyze` response with a sanitized filename. Export is deterministic with respect to the received response and performs no re-analysis.

## 5. Accessibility

- File validation and fetch errors use `role="alert"`.
- Loading state uses `role="status"` and `aria-live="polite"`.
- Option controls use native labels and native checkboxes/selects.
- Overlay images have descriptive `alt` text; decorative icon is `aria-hidden`.
- `<fieldset>`/`<legend>` group analysis options.
- Status pills are text, not color-only indicators.
- Blob export uses a temporary anchor and revokes its URL immediately.

## 6. Styling

All new styles are appended to `App.css`. The unused `styles.css` is left untouched because its broad global rules conflict with the active design. The layout uses CSS grid with responsive breakpoints at 900px and 768px.

## 7. Configuration and verification

```bash
cd frontend-react
npm ci
npm run lint
npm run build
```

`VITE_API_BASE_URL` must point to the backend and the backend CORS allowlist must include the frontend origin. `VITE_MAX_UPLOAD_MB` must match `INDICDEEPGUARD_MAX_UPLOAD_MB`.

Verified in this checkout: ESLint passed and Vite produced a production build. A live browser-to-backend session was not performed; API behavior was verified with `fastapi.testclient.TestClient` and synthetic images.

## 8. Boundaries

The frontend does not implement training, research evaluation, real-data benchmarking, calibrated uncertainty, model-generated localization, ground-truth masks or validated robustness metrics. It presents software evidence with explicit limitations and never upgrades heuristics to predictions.
