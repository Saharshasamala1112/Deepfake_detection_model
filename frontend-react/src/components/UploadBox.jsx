import { useRef, useState } from "react";
import { MAX_UPLOAD_MB } from "../config";

const ALLOWED_TYPES = [
  "image/jpeg",
  "image/png",
  "image/bmp",
  "image/tiff",
];
const ALLOWED_EXTENSIONS = [".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"];

export default function UploadBox({ onSelect, disabled = false }) {
  const [dragActive, setDragActive] = useState(false);
  const [error, setError] = useState(null);
  const inputRef = useRef(null);

  const validateAndSetFile = (candidate) => {
    if (!candidate) return;
    const name = candidate.name.toLowerCase();
    const hasAllowedExtension = ALLOWED_EXTENSIONS.some((ext) => name.endsWith(ext));
    if (!hasAllowedExtension || !ALLOWED_TYPES.includes(candidate.type)) {
      setError("Choose a JPG, PNG, BMP or TIFF image.");
      onSelect(null);
      return;
    }
    if (candidate.size === 0) {
      setError("The selected image is empty.");
      onSelect(null);
      return;
    }
    if (candidate.size > MAX_UPLOAD_MB * 1024 * 1024) {
      setError(`Image must be smaller than ${MAX_UPLOAD_MB} MB.`);
      onSelect(null);
      return;
    }
    setError(null);
    onSelect(candidate);
  };

  const handleDrop = (event) => {
    event.preventDefault();
    setDragActive(false);
    if (!disabled) {
      validateAndSetFile(event.dataTransfer.files?.[0]);
    }
  };

  const handleChange = (event) => {
    if (!disabled) {
      validateAndSetFile(event.target.files?.[0]);
    }
    // Allow the same file to be selected again after a validation error.
    event.target.value = "";
  };

  return (
    <div
      className={`upload-box ${dragActive ? "drag-active" : ""}`}
      onDragEnter={(e) => { e.preventDefault(); if (!disabled) setDragActive(true); }}
      onDragLeave={(e) => { e.preventDefault(); setDragActive(false); }}
      onDragOver={(e) => e.preventDefault()}
      onDrop={handleDrop}
    >
      <div className="upload-content">
        <div className="upload-icon" aria-hidden="true">📁</div>
        <p className="upload-text">
          Drag &amp; drop an image here, or{" "}
          <label className="upload-link">
            browse
            <input
              ref={inputRef}
              type="file"
              accept=".jpg,.jpeg,.png,.bmp,.tif,.tiff,image/jpeg,image/png,image/bmp,image/tiff"
              onChange={handleChange}
              disabled={disabled}
              style={{ display: "none" }}
            />
          </label>
        </p>
        <p className="upload-hint">JPG, PNG, BMP, TIFF · max {MAX_UPLOAD_MB} MB</p>
        {error && <p className="error-message" role="alert">{error}</p>}
      </div>
    </div>
  );
}
