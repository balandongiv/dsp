const ART = `
<svg viewBox="0 236 1920 628" width="1920" height="628" xmlns="http://www.w3.org/2000/svg">
  <defs>
    <clipPath id="willison-signal-chart-clip">
      <rect x="240" y="246" width="570" height="148" />
    </clipPath>
    <clipPath id="willison-signal-ruler-clip">
      <rect x="240" y="724" width="560" height="52" />
    </clipPath>
  </defs>

  <!-- Ground shadow and workshop bench edge -->
  <g id="willison-signal-ground">
    <ellipse cx="560" cy="852" rx="510" ry="11" fill="var(--sk-pale-strong)" />
    <line x1="0" y1="848" x2="1040" y2="848" stroke="var(--sk-pale-border)" stroke-width="2.5" stroke-linecap="round" />
  </g>

  <g transform="translate(0 18)">
  <!-- Left paper-feed recorder spool (reaches left slide edge) -->
  <g id="willison-signal-feed-spool">
    <rect x="0" y="294" width="44" height="56" fill="var(--sk-pale-strong)" stroke="var(--sk-blue-line)" stroke-width="3" />
    <rect x="34" y="264" width="46" height="118" rx="14" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="4" />
    <rect x="64" y="264" width="16" height="118" rx="7" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="3" />
    <line x1="46" y1="286" x2="46" y2="360" stroke="var(--sk-pale-border)" stroke-width="2.5" stroke-linecap="round" />
    <line x1="55" y1="286" x2="55" y2="360" stroke="var(--sk-pale-border)" stroke-width="2.5" stroke-linecap="round" />
    <circle cx="72" cy="323" r="8" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="2.5" />
    <rect x="44" y="252" width="24" height="14" rx="4" fill="var(--sk-blue-line)" stroke="var(--sk-navy)" stroke-width="3" />
    <rect x="44" y="380" width="24" height="14" rx="4" fill="var(--sk-blue-line)" stroke="var(--sk-navy)" stroke-width="3" />
  </g>

  <!-- Top Tier: Signal S recorder chart -->
  <g id="willison-signal-s-chart">
    <rect x="240" y="252" width="570" height="138" rx="6" fill="var(--sk-card)" stroke="var(--sk-pale-border)" stroke-width="2.5" />
    <!-- Subtle horizontal reference gridlines for S (values 2 and 4) -->
    <line x1="240" y1="338" x2="810" y2="338" stroke="var(--sk-pale-border)" stroke-width="2" stroke-dasharray="6 8" />
    <line x1="240" y1="286" x2="810" y2="286" stroke="var(--sk-pale-border)" stroke-width="2" stroke-dasharray="6 8" />
    <!-- Zero line and vertical axis -->
    <line x1="240" y1="252" x2="240" y2="390" stroke="var(--sk-navy)" stroke-width="4" stroke-linecap="round" />
    <line x1="240" y1="390" x2="810" y2="390" stroke="var(--sk-navy)" stroke-width="4" stroke-linecap="round" />
    <!-- Right chart guide clamp -->
    <rect x="806" y="252" width="12" height="138" rx="4" fill="var(--sk-pale-strong)" stroke="var(--sk-blue-line)" stroke-width="2.5" />
    <circle cx="812" cy="270" r="3.5" fill="var(--sk-navy)" />
    <circle cx="812" cy="372" r="3.5" fill="var(--sk-navy)" />
  </g>

  <!-- Empty groups for Signal S data (populated in setup) -->
  <g id="willison-signal-s-axis-ticks"></g>
  <g id="willison-signal-s-links"></g>
  <g id="willison-signal-s-stems" clip-path="url(#willison-signal-chart-clip)"></g>

  <!-- Moving recorder stylus / playhead (rest position at sample 1, x=300) -->
  <g id="willison-signal-s-playhead" transform="translate(300 0)">
    <line x1="0" y1="252" x2="0" y2="390" stroke="var(--sk-blue-line)" stroke-width="2.5" stroke-dasharray="5 5" />
    <polygon points="-9,246 9,246 0,258" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="2.5" stroke-linejoin="round" />
  </g>

  <!-- Middle Tier: Four-Cylinder Piston Manifold & Guideposts -->
  <g id="willison-signal-piston-frame">
    <!-- Subtle reference gridlines for thresholds 2 (y=552) and 3 (y=502) -->
    <line x1="240" y1="552" x2="792" y2="552" stroke="var(--sk-pale-border)" stroke-width="2" stroke-dasharray="6 8" />
    <line x1="240" y1="502" x2="792" y2="502" stroke="var(--sk-pale-border)" stroke-width="2" stroke-dasharray="6 8" />

    <!-- Left vertical guidepost with detent notches at 2 (552) and 3 (502) -->
    <rect x="234" y="472" width="14" height="180" rx="5" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="4" />
    <line x1="234" y1="502" x2="248" y2="502" stroke="var(--sk-navy)" stroke-width="3" />
    <line x1="234" y1="552" x2="248" y2="552" stroke="var(--sk-navy)" stroke-width="3" />
    <rect x="228" y="466" width="26" height="10" rx="4" fill="var(--sk-blue-line)" stroke="var(--sk-navy)" stroke-width="3" />

    <!-- Right stepped selector tower with notches at 2 (552) and 3 (502) -->
    <rect x="786" y="472" width="16" height="180" rx="5" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="4" />
    <path d="M802 496 L812 502 L802 508 Z" fill="var(--sk-blue-line)" stroke="var(--sk-navy)" stroke-width="2.5" stroke-linejoin="round" />
    <path d="M802 546 L812 552 L802 558 Z" fill="var(--sk-blue-line)" stroke="var(--sk-navy)" stroke-width="2.5" stroke-linejoin="round" />
    <rect x="781" y="466" width="26" height="10" rx="4" fill="var(--sk-blue-line)" stroke="var(--sk-navy)" stroke-width="3" />

    <!-- Cylinder manifold base block (zero line y=652) -->
    <rect x="230" y="652" width="578" height="32" rx="8" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="4" />
    <rect x="234" y="654" width="570" height="9" rx="3" fill="var(--sk-pale)" />
    <!-- Manifold bolts -->
    <circle cx="246" cy="668" r="4.5" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2.5" />
    <circle cx="420" cy="668" r="4.5" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2.5" />
    <circle cx="540" cy="668" r="4.5" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2.5" />
    <circle cx="660" cy="668" r="4.5" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2.5" />
    <circle cx="792" cy="668" r="4.5" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2.5" />
    <!-- Four piston cylinder collars at x = 360, 480, 600, 720 -->
    <rect x="328" y="644" width="64" height="12" rx="4" fill="var(--sk-blue-line)" stroke="var(--sk-navy)" stroke-width="3" />
    <rect x="448" y="644" width="64" height="12" rx="4" fill="var(--sk-blue-line)" stroke="var(--sk-navy)" stroke-width="3" />
    <rect x="568" y="644" width="64" height="12" rx="4" fill="var(--sk-blue-line)" stroke="var(--sk-navy)" stroke-width="3" />
    <rect x="688" y="644" width="64" height="12" rx="4" fill="var(--sk-blue-line)" stroke="var(--sk-navy)" stroke-width="3" />
  </g>

  <!-- Empty groups for piston axis ticks and four data-driven pistons -->
  <g id="willison-signal-piston-ticks"></g>
  <g id="willison-signal-pistons"></g>

  <!-- Moving Threshold Rail (rest position at threshold 2, contact bottom edge y=552; translate(0, -50) for threshold 3) -->
  <g id="willison-signal-rail-group" transform="translate(0 0)">
    <!-- Horizontal rail beam -->
    <rect x="248" y="538" width="538" height="14" rx="5" fill="var(--sk-accent)" stroke="var(--sk-navy)" stroke-width="3.5" />
    <line x1="256" y1="543" x2="778" y2="543" stroke="var(--sk-accent-soft)" stroke-width="2.5" stroke-linecap="round" />
    <!-- Left sliding carriage sleeve -->
    <rect x="226" y="532" width="30" height="26" rx="6" fill="var(--sk-accent-soft)" stroke="var(--sk-navy)" stroke-width="3.5" />
    <circle cx="241" cy="545" r="4" fill="var(--sk-accent)" stroke="var(--sk-navy)" stroke-width="2" />
    <!-- Right sliding carriage sleeve and mechanical toggle handle -->
    <rect x="778" y="532" width="30" height="26" rx="6" fill="var(--sk-accent-soft)" stroke="var(--sk-navy)" stroke-width="3.5" />
    <circle cx="793" cy="545" r="4" fill="var(--sk-accent)" stroke="var(--sk-navy)" stroke-width="2" />
    <g id="willison-signal-rail-lever">
      <line x1="808" y1="545" x2="836" y2="545" stroke="var(--sk-navy)" stroke-width="4" stroke-linecap="round" />
      <circle cx="842" cy="545" r="9" fill="var(--sk-accent)" stroke="var(--sk-navy)" stroke-width="3" />
    </g>
    <!-- Contact switch lamps above each piston (populated in setup) -->
    <g id="willison-signal-rail-contacts"></g>
  </g>

  <!-- Mechanical Step Counter Register (at right of rail) -->
  <g id="willison-signal-counter-box">
    <!-- Signal conduit from right tower to counter -->
    <path d="M802 598 L870 598" fill="none" stroke="var(--sk-blue-line)" stroke-width="4" stroke-linecap="round" />
    <polygon points="862,591 874,598 862,605" fill="var(--sk-blue-line)" stroke="var(--sk-navy)" stroke-width="2" stroke-linejoin="round" />
    <!-- Counter frame -->
    <rect x="870" y="552" width="150" height="94" rx="14" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="4" />
    <rect x="884" y="564" width="122" height="70" rx="8" fill="var(--sk-card)" stroke="var(--sk-blue-line)" stroke-width="2.5" />
    <circle cx="878" cy="560" r="3" fill="var(--sk-navy)" />
    <circle cx="1012" cy="560" r="3" fill="var(--sk-navy)" />
    <circle cx="878" cy="638" r="3" fill="var(--sk-navy)" />
    <circle cx="1012" cy="638" r="3" fill="var(--sk-navy)" />
    <text id="willison-signal-count-value" x="945" y="622" text-anchor="middle" font-family="inherit" font-size="72" font-weight="650" fill="var(--sk-navy)">–</text>
  </g>

  <!-- Transfer guide layer (animated travelling lengths from pistons to ruler) -->
  <g id="willison-signal-transfer-group"></g>

  <!-- Bottom Tier: Fixed Path-Length Ruler (0 to 7, never moves) -->
  <g id="willison-signal-ruler-frame">
    <!-- Outer ruler bed -->
    <rect x="234" y="720" width="572" height="60" rx="8" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="4" />
    <!-- Recessed track slot (x=240..800, 560 px = 7 * 80 px) -->
    <rect x="240" y="726" width="560" height="48" rx="4" fill="var(--sk-card)" stroke="var(--sk-blue-line)" stroke-width="2.5" />
    <!-- Fixed bolted left zero-stop -->
    <rect x="220" y="714" width="20" height="72" rx="5" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="4" />
    <circle cx="230" cy="726" r="3.5" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2" />
    <circle cx="230" cy="774" r="3.5" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2" />
    <!-- Fixed bolted right 7-anvil stop -->
    <rect x="800" y="714" width="24" height="72" rx="5" fill="var(--sk-blue-deep)" stroke="var(--sk-navy)" stroke-width="4" />
    <circle cx="812" cy="726" r="3.5" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2" />
    <circle cx="812" cy="774" r="3.5" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2" />
  </g>

  <!-- Empty groups for ruler segments and scale ticks (populated in setup) -->
  <g id="willison-signal-ruler-segments" clip-path="url(#willison-signal-ruler-clip)"></g>
  <g id="willison-signal-ruler-ticks"></g>

  <!-- Fixed Path-Length Readout Housing (locked to 7-anvil stop) -->
  <g id="willison-signal-wl-box">
    <!-- Rigid bolted bracket from 7-stop to readout -->
    <rect x="824" y="742" width="46" height="16" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="3.5" />
    <circle cx="838" cy="750" r="3.5" fill="var(--sk-navy)" />
    <circle cx="856" cy="750" r="3.5" fill="var(--sk-navy)" />
    <!-- Readout frame -->
    <rect x="870" y="704" width="150" height="94" rx="14" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="4" />
    <rect x="884" y="716" width="122" height="70" rx="8" fill="var(--sk-card)" stroke="var(--sk-blue-line)" stroke-width="2.5" />
    <circle cx="878" cy="712" r="3" fill="var(--sk-navy)" />
    <circle cx="1012" cy="712" r="3" fill="var(--sk-navy)" />
    <circle cx="878" cy="790" r="3" fill="var(--sk-navy)" />
    <circle cx="1012" cy="790" r="3" fill="var(--sk-navy)" />
    <text id="willison-signal-wl-value" x="945" y="774" text-anchor="middle" font-family="inherit" font-size="72" font-weight="650" fill="var(--sk-navy)">–</text>
  </g>

  <!-- Allowed SVG text labels (all >= 40 px, navy, clear air) -->
  <g id="willison-signal-labels">
    <text x="152" y="465" text-anchor="middle" transform="rotate(-90 152 465)" font-family="inherit" font-size="40" font-weight="650" fill="var(--sk-navy)">Acceleration m/s²</text>
    <text x="825" y="440" text-anchor="start" font-family="inherit" font-size="40" font-weight="650" fill="var(--sk-navy)">Sample index</text>
    <text x="978" y="528" text-anchor="middle" font-family="inherit" font-size="40" font-weight="650" fill="var(--sk-navy)">Counted step</text>
  </g>
  </g>
</svg>
`;
