import { useEffect, useState } from "react";
import UploadBox from "../components/UploadBox";
import ResultCard from "../components/ResultCard";
import { analyzeImage } from "../api";
import { MAX_UPLOAD_MB } from "../config";

const ROBUSTNESS_TRANSFORMS = [
  "jpeg",
  "resize",
  "downscale",
  "upscale",
  "blur",
  "noise",
  "brightness",
  "contrast",
  "sharpen",
];

const DEFAULT_OPTIONS = {
  gradcam: true,
  forensics: true,
  includeRegions: true,
  includeDescriptors: true,
  includeUncertainty: true,
  includeLocalization: false,
  includeRobustness: false,
  robustnessTransform: "jpeg",
  robustnessValue: "",
  robustnessSeed: 0,
  compareTransformedPrediction: false,
  threshold: "",
};

export default function Dashboard() {
  const [file, setFile] = useState(null);
  const [result, setResult] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState(null);
  const [options, setOptions] = useState(DEFAULT_OPTIONS);
  const [previewUrl, setPreviewUrl] = useState("");

  useEffect(() => {
    if (!file) {
      setPreviewUrl("");
      return undefined;
    }
    const url = URL.createObjectURL(file);
    setPreviewUrl(url);
    return () => URL.revokeObjectURL(url);
  }, [file]);

  const setOption = (name, value) => {
    setOptions((current) => ({ ...current, [name]: value }));
  };

  const validateOptions = () => {
    if (options.threshold !== "") {
      const parsed = Number(options.threshold);
      if (!Number.isFinite(parsed) || parsed < 0 || parsed > 1) {
        return "Threshold must be between 0 and 1.";
      }
    }
    if (!Number.isInteger(options.robustnessSeed) || options.robustnessSeed < 0 || options.robustnessSeed > 2 ** 32 - 1) {
      return "Robustness seed must be an integer between 0 and 2^32-1.";
    }
    return null;
  };

  const analyzeFile = async () => {
    if (!file || loading) return;

    const optionError = validateOptions();
    if (optionError) {
      setError(optionError);
      return;
    }

    setLoading(true);
    setError(null);
    setResult(null);

    const queryOptions = {
      gradcam: options.gradcam,
      forensics: options.forensics,
      include_regions: options.includeRegions,
      include_descriptors: options.includeDescriptors,
      include_uncertainty: options.includeUncertainty,
      include_localization: options.includeLocalization,
      include_robustness: options.includeRobustness,
      robustness_transform: options.includeRobustness ? options.robustnessTransform : undefined,
      robustness_value: options.includeRobustness ? options.robustnessValue : undefined,
      robustness_seed: options.includeRobustness ? options.robustnessSeed : undefined,
      compare_transformed_prediction:
        options.includeRobustness && options.compareTransformedPrediction,
      threshold: options.threshold,
    };

    try {
      const data = await analyzeImage(file, queryOptions);
      setResult(data);
    } catch (err) {
      setError(`Analysis failed: ${err.message}`);
    } finally {
      setLoading(false);
    }
  };

  const resetAnalysis = () => {
    if (loading) return;
    setFile(null);
    setResult(null);
    setError(null);
    setOptions(DEFAULT_OPTIONS);
  };

  return (
    <div className="dashboard">
      <header className="dashboard-header">
        <h1>IndicDeepGuard</h1>
        <p>Image deepfake detection baseline with forensic evidence review</p>
      </header>

      <main className="dashboard-main">
        {!result ? (
          <div className="upload-section">
            <div className="upload-container">
              <h2>Analyze an image</h2>
              <p>
                Supported: JPG, JPEG, PNG, BMP, TIFF (maximum {MAX_UPLOAD_MB} MB). Audio,
                video, documents and webcam detection are not supported.
              </p>

              <UploadBox onSelect={setFile} disabled={loading} />

              {file && (
                <div className="file-info">
                  {previewUrl && (
                    <img src={previewUrl} alt="Selected image preview" className="file-preview" />
                  )}
                  <div>
                    <p><strong>Selected:</strong> {file.name}</p>
                    <p><strong>Size:</strong> {(file.size / 1024 / 1024).toFixed(2)} MB</p>
                    <p><strong>Type:</strong> {file.type || "unknown"}</p>
                  </div>
                </div>
              )}

              {error && <div className="error-message" role="alert">{error}</div>}
              {loading && (
                <div className="loading-state" role="status" aria-live="polite">
                  <div className="loading-spinner" aria-hidden="true" />
                  <p>Decoding, classifying and preparing forensic evidence…</p>
                </div>
              )}

              <fieldset className="analysis-options" disabled={loading}>
                <legend>Analysis options</legend>
                <div className="option-grid">
                  <label className="option-toggle">
                    <input
                      type="checkbox"
                      checked={options.gradcam}
                      onChange={(e) => setOption("gradcam", e.target.checked)}
                    />
                    Grad-CAM artifact
                  </label>
                  <label className="option-toggle">
                    <input
                      type="checkbox"
                      checked={options.forensics}
                      onChange={(e) => setOption("forensics", e.target.checked)}
                    />
                    Forensic evidence report
                  </label>
                  <label className="option-toggle">
                    <input
                      type="checkbox"
                      checked={options.includeRegions}
                      onChange={(e) => setOption("includeRegions", e.target.checked)}
                      disabled={!options.forensics}
                    />
                    Heuristic region overlay
                  </label>
                  <label className="option-toggle">
                    <input
                      type="checkbox"
                      checked={options.includeDescriptors}
                      onChange={(e) => setOption("includeDescriptors", e.target.checked)}
                      disabled={!options.forensics}
                    />
                    Frequency/spatial descriptors
                  </label>
                  <label className="option-toggle">
                    <input
                      type="checkbox"
                      checked={options.includeUncertainty}
                      onChange={(e) => setOption("includeUncertainty", e.target.checked)}
                      disabled={!options.forensics}
                    />
                    Uncertainty review
                  </label>
                  <label className="option-toggle">
                    <input
                      type="checkbox"
                      checked={options.includeLocalization}
                      onChange={(e) => setOption("includeLocalization", e.target.checked)}
                      disabled={!options.forensics}
                    />
                    Report localization availability
                  </label>
                  <label className="option-field">
                    Decision threshold
                    <input
                      type="number"
                      min="0"
                      max="1"
                      step="0.01"
                      value={options.threshold}
                      placeholder="server default"
                      onChange={(e) => setOption("threshold", e.target.value)}
                    />
                  </label>
                </div>

                <div className="robustness-options">
                  <label className="option-toggle">
                    <input
                      type="checkbox"
                      checked={options.includeRobustness}
                      onChange={(e) => setOption("includeRobustness", e.target.checked)}
                      disabled={!options.forensics}
                    />
                    Exploratory robustness preview
                  </label>
                  {options.includeRobustness && options.forensics && (
                    <div className="option-grid robustness-fields">
                      <label className="option-field">
                        Transform
                        <select
                          value={options.robustnessTransform}
                          onChange={(e) => setOption("robustnessTransform", e.target.value)}
                        >
                          {ROBUSTNESS_TRANSFORMS.map((name) => (
                            <option key={name} value={name}>{name}</option>
                          ))}
                        </select>
                      </label>
                      <label className="option-field">
                        Parameter (optional)
                        <input
                          type="number"
                          step="any"
                          value={options.robustnessValue}
                          placeholder="default"
                          onChange={(e) => setOption("robustnessValue", e.target.value)}
                        />
                      </label>
                      <label className="option-field">
                        Seed
                        <input
                          type="number"
                          min="0"
                          step="1"
                          value={options.robustnessSeed}
                          onChange={(e) => setOption("robustnessSeed", Number(e.target.value))}
                        />
                      </label>
                      <label className="option-toggle">
                        <input
                          type="checkbox"
                          checked={options.compareTransformedPrediction}
                          onChange={(e) => setOption("compareTransformedPrediction", e.target.checked)}
                        />
                        Compare transformed prediction
                      </label>
                    </div>
                  )}
                  <p className="muted-note">
                    Robustness previews are deterministic transforms, not validated accuracy or degradation metrics.
                  </p>
                </div>
              </fieldset>

              <div className="action-buttons">
                <button
                  onClick={analyzeFile}
                  disabled={!file || loading}
                  className="analyze-btn"
                >
                  {loading ? "Analyzing…" : "Analyze Image"}
                </button>
                {file && (
                  <button onClick={resetAnalysis} className="reset-btn" disabled={loading}>
                    Clear
                  </button>
                )}
              </div>
            </div>
          </div>
        ) : (
          <div className="results-section">
            <ResultCard data={result} previewUrl={previewUrl} />
            <button onClick={resetAnalysis} className="new-analysis-btn">
              Analyze Another Image
            </button>
          </div>
        )}
      </main>

      <footer className="dashboard-footer">
        <p>IndicDeepGuard Phase 3F integration · Local research baseline · No authentication</p>
      </footer>
    </div>
  );
}
