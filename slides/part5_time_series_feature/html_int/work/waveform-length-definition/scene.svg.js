const ART = `
<svg id="waveform-length-definition-svg" viewBox="0 236 1920 628" xmlns="http://www.w3.org/2000/svg">
  <g id="waveform-length-definition-plot-back">
    <g id="waveform-length-definition-grid-layer"></g>
    <rect id="waveform-length-definition-pair-frame" x="0" y="0" width="0" height="0" rx="14" fill="var(--sk-pale-strong)" stroke="var(--sk-blue-border)" stroke-width="3" stroke-dasharray="9 6" opacity="0"/>
  </g>

  <g id="waveform-length-definition-tape-mechanism">
    <ellipse cx="1416" cy="548" rx="258" ry="9" fill="var(--sk-pale-strong)"/>
    <g id="waveform-length-definition-tape-body">
      <rect x="1181" y="487" width="472" height="56" rx="8" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="4" stroke-linejoin="round"/>
      <rect x="1185" y="495" width="462" height="40" rx="4" fill="var(--sk-pale)" stroke="var(--sk-pale-border)" stroke-width="2"/>
      <g id="waveform-length-definition-tape-dividers"></g>
    </g>

    <g id="waveform-length-definition-zero-stop">
      <rect x="1161" y="479" width="24" height="72" rx="6" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="4" stroke-linejoin="round"/>
      <rect x="1164" y="482" width="7" height="66" rx="3" fill="var(--sk-blue-mid)"/>
      <circle cx="1173" cy="493" r="3.5" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="2"/>
      <circle cx="1173" cy="537" r="3.5" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="2"/>
      <line x1="1185" y1="487" x2="1185" y2="543" stroke="var(--sk-navy)" stroke-width="3"/>
    </g>

    <g id="waveform-length-definition-end-stop">
      <rect x="1647" y="479" width="20" height="72" rx="6" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="4" stroke-linejoin="round"/>
      <rect x="1655" y="482" width="7" height="66" rx="3" fill="var(--sk-pale)"/>
      <circle cx="1657" cy="493" r="3.5" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2"/>
      <circle cx="1657" cy="537" r="3.5" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2"/>
      <line x1="1647" y1="487" x2="1647" y2="543" stroke="var(--sk-navy)" stroke-width="3"/>
    </g>

    <line x1="1667" y1="515" x2="1692" y2="515" stroke="var(--sk-blue-border)" stroke-width="3.5" stroke-dasharray="5 5" stroke-linecap="round"/>

    <g id="waveform-length-definition-tape-ticks-layer"></g>

    <g id="waveform-length-definition-total-group">
      <text id="waveform-length-definition-total-text" x="1732" y="542" text-anchor="middle" font-family="inherit" font-weight="650" font-size="76" fill="var(--sk-navy)">–</text>
      <line id="waveform-length-definition-total-underline" x1="1696" y1="556" x2="1768" y2="556" stroke="var(--sk-accent)" stroke-width="6" stroke-linecap="round" opacity="0"/>
    </g>
  </g>

  <g id="waveform-length-definition-axes">
    <line x1="246" y1="740" x2="246" y2="401" stroke="var(--sk-navy)" stroke-width="4.5" stroke-linecap="round"/>
    <path d="M237 407 L246 391 L255 407" fill="none" stroke="var(--sk-navy)" stroke-width="4" stroke-linecap="round" stroke-linejoin="round"/>
    <line x1="246" y1="740" x2="1062" y2="740" stroke="var(--sk-navy)" stroke-width="4.5" stroke-linecap="round"/>
    <path d="M1055 731 L1071 740 L1055 749" fill="none" stroke="var(--sk-navy)" stroke-width="4" stroke-linecap="round" stroke-linejoin="round"/>
    <g id="waveform-length-definition-axis-ticks-layer"></g>
    <text x="152" y="575" text-anchor="middle" font-family="inherit" font-weight="650" font-size="40" fill="var(--sk-navy)" transform="rotate(-90 152 575)">Acceleration m/s²</text>
    <text x="668" y="840" text-anchor="middle" font-family="inherit" font-weight="650" font-size="40" fill="var(--sk-navy)">Sample index</text>
  </g>

  <g id="waveform-length-definition-plot-data">
    <g id="waveform-length-definition-stems-layer"></g>
    <path id="waveform-length-definition-staircase" d="" fill="none" stroke="var(--sk-blue-line)" stroke-width="4" stroke-linecap="round" stroke-linejoin="round"/>
    <g id="waveform-length-definition-traces-layer"></g>
    <g id="waveform-length-definition-dots-layer"></g>
  </g>

  <g id="waveform-length-definition-flip-guide" opacity="0">
    <path id="waveform-length-definition-flip-arc" d="" fill="none" stroke="var(--sk-accent)" stroke-width="3.5" stroke-dasharray="6 5" stroke-linecap="round"/>
    <path id="waveform-length-definition-flip-head" d="" fill="var(--sk-accent)" stroke="var(--sk-navy)" stroke-width="2" stroke-linejoin="round"/>
  </g>

  <g id="waveform-length-definition-pieces-layer"></g>

  <g id="waveform-length-definition-cursor" transform="translate(1185 0)">
    <rect x="-2" y="483" width="4" height="64" rx="2" fill="var(--sk-accent)"/>
    <polygon points="-8,476 8,476 0,487" fill="var(--sk-accent)" stroke="var(--sk-navy)" stroke-width="2" stroke-linejoin="round"/>
  </g>

  <g id="waveform-length-definition-walkers">
    <g id="waveform-length-definition-walker" opacity="0">
      <circle cx="0" cy="0" r="14" fill="var(--sk-accent-soft)" stroke="var(--sk-accent)" stroke-width="2.5"/>
      <circle cx="0" cy="0" r="7.5" fill="var(--sk-accent)" stroke="var(--sk-card)" stroke-width="3"/>
    </g>
    <g id="waveform-length-definition-tape-walker" opacity="0">
      <circle cx="0" cy="0" r="11" fill="var(--sk-accent-soft)" stroke="var(--sk-accent)" stroke-width="2.5"/>
      <circle cx="0" cy="0" r="6" fill="var(--sk-accent)" stroke="var(--sk-card)" stroke-width="2.5"/>
    </g>
  </g>

  <g id="waveform-length-definition-labels-layer"></g>
</svg>
`;
