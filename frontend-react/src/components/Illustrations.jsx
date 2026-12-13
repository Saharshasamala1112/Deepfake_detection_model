export function HeroSignature() {
  return (
    <svg className="hero-art__svg" viewBox="0 0 520 360" role="img" aria-labelledby="hero-art-title">
      <title id="hero-art-title">Abstract layered forensic structure with a signal pulse</title>
      <defs>
        <linearGradient id="hero-bg" x1="0" y1="0" x2="1" y2="1">
          <stop offset="0%" stopColor="#1a2027" />
          <stop offset="55%" stopColor="#11151b" />
          <stop offset="100%" stopColor="#0b0d10" />
        </linearGradient>
        <linearGradient id="hero-slab" x1="0" y1="0" x2="0" y2="1">
          <stop offset="0%" stopColor="#2a333f" />
          <stop offset="100%" stopColor="#161b22" />
        </linearGradient>
        <linearGradient id="hero-glass" x1="0" y1="0" x2="1" y2="1">
          <stop offset="0%" stopColor="#39434f" stopOpacity="0.85" />
          <stop offset="100%" stopColor="#1c232c" stopOpacity="0.55" />
        </linearGradient>
        <radialGradient id="hero-glow" cx="50%" cy="50%" r="50%">
          <stop offset="0%" stopColor="#ff5a36" stopOpacity="0.55" />
          <stop offset="45%" stopColor="#ff5a36" stopOpacity="0.18" />
          <stop offset="100%" stopColor="#ff5a36" stopOpacity="0" />
        </radialGradient>
        <linearGradient id="hero-pulse" x1="0" y1="0" x2="1" y2="0">
          <stop offset="0%" stopColor="#ff5a36" stopOpacity="0" />
          <stop offset="18%" stopColor="#ff5a36" />
          <stop offset="82%" stopColor="#ff7355" />
          <stop offset="100%" stopColor="#ff7355" stopOpacity="0" />
        </linearGradient>
      </defs>

      <rect x="1" y="1" width="518" height="358" rx="16" fill="url(#hero-bg)" stroke="#2b323b" />
      <circle cx="260" cy="178" r="150" fill="url(#hero-glow)" />
      <ellipse cx="260" cy="298" rx="168" ry="20" fill="#000000" opacity="0.45" />

      <g className="hero-art__ring" aria-hidden="true">
        <circle cx="260" cy="178" r="118" fill="none" stroke="#3c4551" strokeWidth="1" strokeDasharray="3 7" opacity="0.8" />
      </g>
      <g className="hero-art__ring hero-art__ring--reverse" aria-hidden="true">
        <circle cx="260" cy="178" r="142" fill="none" stroke="#2b323b" strokeWidth="1" strokeDasharray="26 14" opacity="0.7" />
      </g>

      <g className="hero-art__float">
        <polygon points="118,258 342,258 392,208 168,208" fill="url(#hero-slab)" stroke="#454f5c" strokeWidth="1.2" />
        <polygon points="118,258 168,208 168,176 118,226" fill="#10141a" stroke="#2b323b" />
        <polygon points="168,208 392,208 392,176 168,176" fill="url(#hero-glass)" stroke="#4a545f" strokeWidth="1.2" />

        <polygon points="148,222 330,222 364,188 182,188" fill="#141a21" stroke="#39434f" />
        <polygon points="182,188 364,188 364,162 182,162" fill="url(#hero-glass)" stroke="#4a545f" />

        <rect x="196" y="120" width="128" height="42" rx="6" fill="url(#hero-glass)" stroke="#59636f" strokeWidth="1.2" />
        <line x1="214" y1="141" x2="306" y2="141" stroke="#0b0d10" strokeWidth="2" opacity="0.55" />

        <path
          d="M168 222 L208 222 L222 196 L240 244 L256 210 L268 222 L352 222"
          fill="none"
          stroke="url(#hero-pulse)"
          strokeWidth="2.6"
          strokeLinejoin="round"
          strokeLinecap="round"
        />
        <circle cx="222" cy="196" r="4" fill="#ff5a36" />
        <circle cx="240" cy="244" r="4" fill="#ff7355" />
        <circle cx="256" cy="210" r="4" fill="#ff5a36" />

        <g stroke="#59636f" strokeWidth="1" opacity="0.8">
          <line x1="214" y1="120" x2="214" y2="96" />
          <line x1="260" y1="120" x2="260" y2="88" />
          <line x1="306" y1="120" x2="306" y2="96" />
        </g>
        <circle cx="214" cy="92" r="3.5" fill="#a4a9b2" />
        <circle cx="260" cy="84" r="4.5" fill="#ff5a36" />
        <circle cx="306" cy="92" r="3.5" fill="#a4a9b2" />
      </g>

      <g className="hero-art__scan" aria-hidden="true">
        <rect x="238" y="52" width="3" height="250" rx="1.5" fill="#ff5a36" opacity="0.75" />
        <rect x="228" y="52" width="22" height="250" fill="#ff5a36" opacity="0.08" />
      </g>

      <g stroke="#59636f" strokeWidth="2" fill="none" opacity="0.9" aria-hidden="true">
        <path d="M34 58 V34 H58" />
        <path d="M462 34 H486 V58" />
        <path d="M34 302 V326 H58" />
        <path d="M462 326 H486 V302" />
      </g>
      <g fill="#727b86" fontFamily="ui-monospace, monospace" fontSize="10" aria-hidden="true">
        <text x="36" y="72">IDG · FORENSIC SIGNAL</text>
        <text x="388" y="344">EV-01 / LAYERED MEDIA</text>
      </g>
    </svg>
  );
}

export function VisualForensicArt() {
  return (
    <svg className="art-svg" viewBox="0 0 320 190" role="img" aria-labelledby="art-visual-title">
      <title id="art-visual-title">Abstract facial mesh illustration</title>
      <g fill="none" stroke="currentColor" strokeWidth="1">
        <ellipse cx="160" cy="96" rx="58" ry="74" opacity="0.7" />
        <ellipse cx="160" cy="96" rx="40" ry="56" opacity="0.45" />
        <ellipse cx="160" cy="96" rx="22" ry="38" opacity="0.3" />
        <path d="M102 96 H218 M160 22 V170" opacity="0.35" />
        <path d="M112 62 C140 44 180 44 208 62" opacity="0.55" />
        <path d="M112 132 C140 150 180 150 208 132" opacity="0.55" />
      </g>
      <g fill="var(--accent)">
        <circle cx="160" cy="30" r="2.6" /><circle cx="128" cy="52" r="2.2" /><circle cx="192" cy="52" r="2.2" />
        <circle cx="112" cy="92" r="2.6" /><circle cx="208" cy="92" r="2.6" />
        <circle cx="132" cy="128" r="2.2" /><circle cx="188" cy="128" r="2.2" /><circle cx="160" cy="162" r="2.6" />
        <circle cx="160" cy="96" r="3" />
      </g>
      <g stroke="var(--accent)" strokeWidth="1.4" opacity="0.85">
        <path d="M52 40 V22 H70 M250 22 H268 V40 M268 152 V170 H250 M70 170 H52 V152" fill="none" />
      </g>
      <line x1="72" y1="96" x2="248" y2="96" stroke="var(--accent)" strokeWidth="1.6" strokeDasharray="5 4" opacity="0.8" />
      <g fill="currentColor" opacity="0.55" fontFamily="ui-monospace, monospace" fontSize="9">
        <text x="54" y="184">MESH / SCAN — ILLUSTRATION</text>
      </g>
    </svg>
  );
}

export function TemporalArt() {
  const bars = [34, 52, 44, 68, 58, 80, 64, 92, 72, 84, 60, 74];
  return (
    <svg className="art-svg" viewBox="0 0 320 190" role="img" aria-labelledby="art-temporal-title">
      <title id="art-temporal-title">Layered frames over a timeline illustration</title>
      <g fill="none" stroke="currentColor">
        <rect x="70" y="34" width="180" height="96" rx="8" opacity="0.3" transform="translate(18 -10)" />
        <rect x="70" y="34" width="180" height="96" rx="8" opacity="0.5" transform="translate(9 -5)" />
        <rect x="70" y="34" width="180" height="96" rx="8" fill="var(--surface)" opacity="0.95" />
        <path d="M82 118 L126 72 L158 100 L188 64 L238 110" stroke="var(--accent)" strokeWidth="2" fill="none" />
        <circle cx="126" cy="72" r="3" fill="var(--accent)" stroke="none" />
        <circle cx="188" cy="64" r="3" fill="var(--accent)" stroke="none" />
      </g>
      <line x1="48" y1="150" x2="272" y2="150" stroke="currentColor" strokeWidth="1.4" opacity="0.6" />
      {bars.map((h, i) => (
        <rect key={i} x={56 + i * 18} y={150 - h * 0.32} width="7" height={h * 0.32} rx="2" fill="var(--accent)" opacity={i === 7 ? "1" : "0.45"} />
      ))}
      <g fill="currentColor" opacity="0.55" fontFamily="ui-monospace, monospace" fontSize="9">
        <text x="52" y="172">FRAME SEQUENCE / TIME</text>
        <text x="228" y="172">t →</text>
      </g>
    </svg>
  );
}

export function AudioArt() {
  const bars = [18, 34, 52, 28, 64, 84, 46, 96, 58, 76, 38, 68, 92, 44, 62, 30, 54, 78, 40, 58];
  return (
    <svg className="art-svg" viewBox="0 0 320 190" role="img" aria-labelledby="art-audio-title">
      <title id="art-audio-title">Sculptural waveform illustration</title>
      <line x1="40" y1="102" x2="280" y2="102" stroke="currentColor" strokeWidth="1" opacity="0.35" />
      {bars.map((h, i) => (
        <rect
          key={i}
          x={48 + i * 11.4}
          y={102 - h / 2}
          width="5.5"
          height={h}
          rx="2.75"
          fill="var(--accent)"
          opacity={i % 5 === 0 ? "1" : "0.55"}
        />
      ))}
      <g fill="none" stroke="currentColor" opacity="0.4">
        <path d="M40 142 C110 128 210 156 280 140" />
        <path d="M40 58 C110 72 210 44 280 62" />
      </g>
      <g fill="currentColor" opacity="0.55" fontFamily="ui-monospace, monospace" fontSize="9">
        <text x="52" y="182">WAVEFORM / SPECTRAL LAYERS</text>
      </g>
    </svg>
  );
}

export function MultimodalArt() {
  return (
    <svg className="art-svg" viewBox="0 0 320 190" role="img" aria-labelledby="art-multimodal-title">
      <title id="art-multimodal-title">Three modality signals converging illustration</title>
      <g stroke="currentColor" strokeWidth="1.3" fill="none" opacity="0.75">
        <path d="M72 52 C120 52 140 84 160 88" />
        <path d="M72 138 C120 138 140 106 160 102" />
        <path d="M258 95 C220 95 196 94 172 95" />
      </g>
      <g fill="var(--surface)" stroke="currentColor" strokeWidth="1.4">
        <rect x="44" y="30" width="56" height="44" rx="7" />
        <rect x="44" y="116" width="56" height="44" rx="7" />
        <rect x="230" y="73" width="56" height="44" rx="7" />
      </g>
      <rect x="136" y="66" width="48" height="58" rx="8" fill="var(--accent)" opacity="0.16" stroke="var(--accent)" strokeWidth="1.6" />
      <g stroke="var(--accent)" strokeWidth="2" fill="none">
        <path d="M52 52 L66 52 L72 40 L80 64 L86 52 L92 52" />
        <path d="M52 138 H92 M60 130 V146 M72 126 V150 M84 130 V146" />
        <path d="M238 95 H250 L256 82 L264 108 L270 95 H278" />
      </g>
      <circle cx="160" cy="95" r="5" fill="var(--accent)" />
      <g fill="currentColor" opacity="0.55" fontFamily="ui-monospace, monospace" fontSize="9">
        <text x="52" y="184">VISUAL · TEMPORAL · AUDIO → FUSION</text>
      </g>
    </svg>
  );
}
