import { useRef, useState } from "react";
import Icon from "./Icon";
import { formatBytes } from "../lib/format";

const IMAGE_TYPES = ["image/jpeg", "image/png", "image/bmp", "image/tiff"];
const IMAGE_EXTENSIONS = [".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"];

const VIDEO_TYPES = [
  "video/mp4",
  "video/x-msvideo",
  "video/quicktime",
  "video/x-matroska",
  "video/webm",
];
const VIDEO_EXTENSIONS = [".mp4", ".avi", ".mov", ".mkv", ".webm"];

export default function UploadBox({
  kind = "image",
  onSelect,
  disabled = false,
  disabledReason,
  maxBytes,
  title,
  hint,
}) {
  const inputRef = useRef(null);
  const [dragActive, setDragActive] = useState(false);
  const [error, setError] = useState(null);

  const isVideo = kind === "video";
  const allowedTypes = isVideo ? VIDEO_TYPES : IMAGE_TYPES;
  const allowedExtensions = isVideo ? VIDEO_EXTENSIONS : IMAGE_EXTENSIONS;
  const accept = isVideo
    ? `${VIDEO_EXTENSIONS.join(",")},${VIDEO_TYPES.join(",")}`
    : `${IMAGE_EXTENSIONS.join(",")},${IMAGE_TYPES.join(",")}`;

  const validate = (candidate) => {
    if (!candidate) return "No file selected.";
    const name = candidate.name.toLowerCase();
    const extensionOk = allowedExtensions.some((extension) => name.endsWith(extension));
    const typeOk = !candidate.type || allowedTypes.includes(candidate.type);
    if (!extensionOk || !typeOk) {
      return isVideo
        ? "Choose an MP4, AVI, MOV, MKV or WebM video."
        : "Choose a JPG, PNG, BMP or TIFF image.";
    }
    if (candidate.size === 0) return "The selected file is empty.";
    if (maxBytes && candidate.size > maxBytes) {
      return `The selected file is ${formatBytes(candidate.size)}. The limit is ${formatBytes(maxBytes)}.`;
    }
    return null;
  };

  const acceptFile = (candidate) => {
    if (disabled) return;
    const validationError = validate(candidate);
    if (validationError) {
      setError(validationError);
      onSelect(null);
      return;
    }
    setError(null);
    onSelect(candidate);
  };

  const onDrop = (event) => {
    event.preventDefault();
    setDragActive(false);
    if (disabled) return;
    acceptFile(event.dataTransfer.files?.[0]);
  };

  return (
    <div className="upload">
      <label
        className={`upload__zone ${dragActive ? "is-dragging" : ""} ${disabled ? "is-disabled" : ""}`.trim()}
        onDragOver={(event) => {
          event.preventDefault();
          if (!disabled) setDragActive(true);
        }}
        onDragLeave={() => setDragActive(false)}
        onDrop={onDrop}
      >
        <input
          ref={inputRef}
          type="file"
          className="sr-only"
          accept={accept}
          disabled={disabled}
          onChange={(event) => {
            acceptFile(event.target.files?.[0]);
            event.target.value = "";
          }}
        />
        <span className="upload__icon" aria-hidden="true">
          <Icon name={disabled ? "lock" : "upload"} size={22} />
        </span>
        <span className="upload__title">
          {title || (isVideo ? "Drop a video or browse" : "Drop an image or browse")}
        </span>
        <span className="upload__hint">
          {disabled && disabledReason
            ? disabledReason
            : hint ||
              (isVideo
                ? "MP4, AVI, MOV, MKV, WebM · experimental analysis only"
                : "JPG, PNG, BMP, TIFF · the file stays on this workstation")}
        </span>
      </label>
      {error ? (
        <p className="field-error" role="alert">
          <Icon name="alert" size={14} /> {error}
        </p>
      ) : null}
    </div>
  );
}
