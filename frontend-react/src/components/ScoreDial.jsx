import { formatFixed } from "../lib/format";

const CX = 80;
const CY = 96;
const R = 66;

function arcPoint(t, radius = R) {
  const angle = Math.PI * (1 - t);
  return {
    x: CX + radius * Math.cos(angle),
    y: CY - radius * Math.sin(angle),
  };
}

export default function ScoreDial({ value, threshold, tone = "accent" }) {
  const safe =
    typeof value === "number" && Number.isFinite(value)
      ? Math.min(1, Math.max(0, value))
      : 0;
  const thresholdSafe =
    typeof threshold === "number" && Number.isFinite(threshold)
      ? Math.min(1, Math.max(0, threshold))
      : null;

  const start = arcPoint(0);
  const end = arcPoint(1);
  const path = `M ${start.x} ${start.y} A ${R} ${R} 0 0 1 ${end.x} ${end.y}`;

  let tick = null;
  if (thresholdSafe !== null) {
    const inner = arcPoint(thresholdSafe, R - 9);
    const outer = arcPoint(thresholdSafe, R + 3);
    tick = { x1: inner.x, y1: inner.y, x2: outer.x, y2: outer.y };
  }

  const percent = Math.round(safe * 100);

  return (
    <div
      className={`dial dial--${tone}`}
      role="img"
      aria-label={`Fake-class sigmoid score ${formatFixed(safe, 6)} out of 1${
        thresholdSafe !== null ? `, decision threshold ${formatFixed(thresholdSafe, 4)}` : ""
      }. Uncalibrated.`}
    >
      <svg className="dial__svg" viewBox="0 0 160 112" aria-hidden="true">
        <path className="dial__track" d={path} pathLength="100" />
        <path
          className="dial__fill"
          d={path}
          pathLength="100"
          strokeDasharray="100"
          strokeDashoffset="100"
          style={{ "--dial-target": 100 - safe * 100 }}
        />
        {tick ? (
          <line
            className="dial__threshold"
            x1={tick.x1}
            y1={tick.y1}
            x2={tick.x2}
            y2={tick.y2}
          />
        ) : null}
      </svg>
      <div className="dial__center">
        <span className="dial__value">{formatFixed(safe, 3)}</span>
        <span className="dial__caption">fake-class</span>
      </div>
      <div className="dial__scale" aria-hidden="true">
        <span>0.0</span>
        <span>{percent}%</span>
        <span>1.0</span>
      </div>
    </div>
  );
}
