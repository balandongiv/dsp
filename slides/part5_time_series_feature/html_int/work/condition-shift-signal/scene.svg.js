const ART = `<svg id="condition-shift-signal-svg" viewBox="0 236 1920 628" width="1920" height="628" xmlns="http://www.w3.org/2000/svg">
  <defs>
    <clipPath id="condition-shift-signal-plot-clip">
      <rect x="186" y="314" width="554" height="404" />
    </clipPath>
  </defs>
  <g transform="translate(110 267) scale(.94) translate(-108 -236)">


  <!-- Ground shadow beneath the marionette rig -->
  <ellipse id="condition-shift-signal-shadow" cx="468" cy="854" rx="348" ry="8" fill="var(--sk-pale-strong)" />

  <!-- Plot backdrop field -->
  <rect id="condition-shift-signal-stage" x="186" y="348" width="554" height="352" rx="10" fill="var(--sk-card)" stroke="var(--sk-pale-border)" stroke-width="2.5" />

  <!-- Subtle horizontal reference gridlines at ±4 and ±2 -->
  <g id="condition-shift-signal-grid" stroke="var(--sk-pale-border)" stroke-width="2" stroke-dasharray="8 8">
    <line x1="186" y1="348" x2="740" y2="348" />
    <line x1="186" y1="436" x2="740" y2="436" />
    <line x1="186" y1="612" x2="740" y2="612" />
    <line x1="186" y1="700" x2="740" y2="700" />
  </g>

  <!-- Vertical side guide-rods of the marionette frame (left rod is the y-axis spine) -->
  <g id="condition-shift-signal-frame">
    <!-- Left guide-rod / Y-axis spine -->
    <line x1="186" y1="286" x2="186" y2="742" stroke="var(--sk-navy)" stroke-width="4.5" stroke-linecap="round" />
    <rect x="176" y="280" width="20" height="10" rx="4" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="2.5" />
    <rect x="176" y="738" width="20" height="10" rx="4" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="2.5" />

    <!-- Right guide-rod with tension cord connecting upper and lower yokes -->
    <line x1="740" y1="286" x2="740" y2="742" stroke="var(--sk-blue-line)" stroke-width="4" stroke-linecap="round" />
    <line x1="748" y1="302" x2="748" y2="728" stroke="var(--sk-navy)" stroke-width="2.5" stroke-dasharray="6 4" />
    <rect x="730" y="280" width="20" height="10" rx="4" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="2.5" />
    <rect x="730" y="738" width="20" height="10" rx="4" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="2.5" />
  </g>

  <!-- Prominent zero line -->
  <line id="condition-shift-signal-zero-line" x1="186" y1="524" x2="740" y2="524" stroke="var(--sk-navy)" stroke-width="4" stroke-linecap="round" />

  <!-- Y-axis ticks and numbers (built in setup) -->
  <g id="condition-shift-signal-y-ticks"></g>

  <!-- X-axis ticks and numbers (built in setup) -->
  <g id="condition-shift-signal-x-ticks"></g>

  <!-- Allowed axis labels -->
  <text id="condition-shift-signal-y-label" x="108" y="272" font-family="inherit" font-size="43" font-weight="650" fill="var(--sk-navy)">Acceleration m/s²</text>
  <text id="condition-shift-signal-x-label" x="463" y="840" text-anchor="middle" font-family="inherit" font-size="43" font-weight="650" fill="var(--sk-navy)">Sample index</text>

  <!-- RMS guide lines (positions updated from Signals.D in setup/draw) -->
  <g id="condition-shift-signal-rms1-guide">
    <line id="condition-shift-signal-rms1-pos" x1="186" y1="454.5" x2="754" y2="454.5" stroke="var(--sk-blue-mid)" stroke-width="3.5" stroke-dasharray="10 7" stroke-linecap="round" />
    <line id="condition-shift-signal-rms1-neg" x1="186" y1="593.5" x2="740" y2="593.5" stroke="var(--sk-blue-mid)" stroke-width="2.5" stroke-dasharray="10 7" stroke-linecap="round" opacity="0.6" />
    <circle id="condition-shift-signal-rms1-dot" cx="754" cy="454.5" r="5" fill="var(--sk-blue-mid)" />
  </g>

  <g id="condition-shift-signal-rms2-guide">
    <line id="condition-shift-signal-rms2-pos" x1="186" y1="385" x2="754" y2="385" stroke="var(--sk-accent)" stroke-width="4" stroke-dasharray="10 7" stroke-linecap="round" />
    <line id="condition-shift-signal-rms2-neg" x1="186" y1="663" x2="740" y2="663" stroke="var(--sk-accent)" stroke-width="2.5" stroke-dasharray="10 7" stroke-linecap="round" opacity="0.6" />
    <circle id="condition-shift-signal-rms2-dot" cx="754" cy="385" r="5.5" fill="var(--sk-accent)" />
  </g>

  <!-- Trailing eight-sample window bracket (built/animated in setup & draw) -->
  <g id="condition-shift-signal-bracket"></g>

  <!-- Marionette strings connecting pegs on upper/lower bars to each moving tip (built in setup) -->
  <g id="condition-shift-signal-strings"></g>

  <!-- Base signal D stems and beads (built in setup) -->
  <g id="condition-shift-signal-stems-d"></g>

  <!-- Scaled signal 2*D stems and puppet-beads (built in setup) -->
  <g id="condition-shift-signal-stems-2d"></g>

  <!-- Upper marionette control bar (moves smoothly with scaling/standardization) -->
  <g id="condition-shift-signal-upper-bar">
    <!-- Sculpted right-side lifting handle (clear of y-axis label) -->
    <path d="M582 292 L592 260 Q596 250 608 250 L680 250 Q692 250 696 260 L706 292 Z" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="4" stroke-linejoin="round" />
    <path d="M604 292 L610 268 Q612 264 618 264 L670 264 Q676 264 678 268 L684 292 Z" fill="#f2f6fb" stroke="var(--sk-blue-line)" stroke-width="2.5" stroke-linejoin="round" />
    <!-- Main upper cross-beam (two-tone flat textbook finish) -->
    <rect x="192" y="292" width="552" height="20" rx="8" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="4" />
    <rect x="196" y="302" width="544" height="8" rx="4" fill="var(--sk-pale-border)" />
    <!-- Left and right sliding guide collars + rivets -->
    <rect x="178" y="290" width="22" height="24" rx="5" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="3.5" />
    <circle cx="189" cy="302" r="3.5" fill="var(--sk-card)" />
    <rect x="728" y="290" width="26" height="24" rx="5" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="3.5" />
    <circle cx="741" cy="302" r="5" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2" />
    <!-- 8 upper spool pegs (built in setup at exact sample x positions) -->
    <g id="condition-shift-signal-upper-pegs"></g>
  </g>

  <!-- Lower marionette counter-yoke bar (moves symmetrically with upper bar) -->
  <g id="condition-shift-signal-lower-bar">
    <!-- Central balance weight beneath lower bar -->
    <path d="M446 736 L480 736 L474 748 L452 748 Z" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="3" stroke-linejoin="round" />
    <!-- Main lower beam -->
    <rect x="192" y="720" width="552" height="16" rx="7" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="4" />
    <rect x="196" y="728" width="544" height="6" rx="3" fill="var(--sk-pale-border)" />
    <!-- Left and right sliding guide collars -->
    <rect x="178" y="718" width="22" height="20" rx="5" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="3.5" />
    <circle cx="189" cy="728" r="3" fill="var(--sk-card)" />
    <rect x="728" y="718" width="26" height="20" rx="5" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="3.5" />
    <circle cx="741" cy="728" r="4.5" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2" />
    <!-- 8 lower spool pegs (built in setup at exact sample x positions) -->
    <g id="condition-shift-signal-lower-pegs"></g>
  </g>

  <!-- "Same pattern" white plate badge (revealed in Step 2 when D/RMS and 2D/RMS overlap) -->
  <g id="condition-shift-signal-same-badge" opacity="0">
    <rect x="314" y="366" width="298" height="58" rx="12" fill="var(--sk-card)" stroke="var(--sk-blue-line)" stroke-width="3.5" />
    <text x="463" y="408" text-anchor="middle" font-family="inherit" font-size="43" font-weight="650" fill="var(--sk-navy)">Same pattern</text>
  </g>

  <!-- Calculated results standing beside the RMS guides and standardized pattern -->
  <g id="condition-shift-signal-readouts">
    <text x="766" y="355" font-size="43" font-weight="650" fill="var(--sk-navy)">RMS</text>
    <text id="condition-shift-signal-rms2-val" x="766" y="426" font-family="inherit" font-size="56" font-weight="650" fill="var(--sk-accent)">–</text>
    <text id="condition-shift-signal-rms1-val" x="766" y="506" font-family="inherit" font-size="56" font-weight="650" fill="var(--sk-navy)">–</text>
    <text id="condition-shift-signal-k-val" x="766" y="604" font-family="inherit" font-size="56" font-weight="650" fill="var(--sk-navy)">–</text>
    <text id="condition-shift-signal-cf-val" x="766" y="694" font-family="inherit" font-size="56" font-weight="650" fill="var(--sk-navy)">–</text>
  </g>

  </g>
</svg>`;
