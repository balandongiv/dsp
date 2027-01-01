const ART = `<svg id="matched-motor-comparison-svg" xmlns="http://www.w3.org/2000/svg" viewBox="0 236 1920 628" width="1920" height="628">
  <defs>
    <clipPath id="matched-motor-comparison-clip-0">
      <rect id="matched-motor-comparison-reveal-0" x="440" y="408" width="880" height="68" />
    </clipPath>
    <clipPath id="matched-motor-comparison-clip-1">
      <rect id="matched-motor-comparison-reveal-1" x="440" y="484" width="880" height="68" />
    </clipPath>
    <clipPath id="matched-motor-comparison-clip-2">
      <rect id="matched-motor-comparison-reveal-2" x="440" y="560" width="880" height="68" />
    </clipPath>
    <clipPath id="matched-motor-comparison-shaft-clip">
      <rect x="296" y="422" width="16" height="192" rx="4" />
    </clipPath>
  </defs>
  <g transform="translate(0 32)">

  <!-- Soft flat ground shadow under recorder chassis -->
  <ellipse cx="166" cy="642" rx="116" ry="12" fill="var(--sk-pale-strong)" />
  <ellipse cx="880" cy="644" rx="460" ry="10" fill="var(--sk-pale-strong)" />

  <!-- Recorder chassis backplate linking strips and summary bank -->
  <rect x="292" y="398" width="1052" height="240" rx="16" fill="var(--sk-pale)" stroke="var(--sk-pale-border)" stroke-width="3" />

  <!-- Three aligned paper strips (extend from feed rollers through both gates) -->
  <g id="matched-motor-comparison-strips-bg">
    <rect x="318" y="408" width="1014" height="68" rx="6" fill="var(--sk-card)" stroke="var(--sk-blue-line)" stroke-width="3" />
    <rect x="318" y="484" width="1014" height="68" rx="6" fill="var(--sk-card)" stroke="var(--sk-blue-line)" stroke-width="3" />
    <rect x="318" y="560" width="1014" height="68" rx="6" fill="var(--sk-card)" stroke="var(--sk-blue-line)" stroke-width="3" />

    <!-- Zero lines (visible across all three strips) -->
    <line x1="440" y1="442" x2="1320" y2="442" stroke="var(--sk-pale-border)" stroke-width="2.5" stroke-dasharray="10 8" />
    <line x1="440" y1="518" x2="1320" y2="518" stroke="var(--sk-pale-border)" stroke-width="2.5" stroke-dasharray="10 8" />
    <line x1="440" y1="594" x2="1320" y2="594" stroke="var(--sk-pale-border)" stroke-width="2.5" stroke-dasharray="10 8" />
  </g>

  <!-- Clipped strip data layers: scrolling grids + signal paths -->
  <g clip-path="url(#matched-motor-comparison-clip-0)">
    <g id="matched-motor-comparison-grid-0"></g>
    <path id="matched-motor-comparison-trace-0" d="" fill="none" stroke="var(--sk-blue-mid)" stroke-width="2.6" stroke-linejoin="round" stroke-linecap="round" />
  </g>

  <g clip-path="url(#matched-motor-comparison-clip-1)">
    <g id="matched-motor-comparison-grid-1"></g>
    <path id="matched-motor-comparison-trace-1" d="" fill="none" stroke="var(--sk-blue-band)" stroke-width="2.6" stroke-linejoin="round" stroke-linecap="round" />
  </g>

  <g clip-path="url(#matched-motor-comparison-clip-2)">
    <g id="matched-motor-comparison-grid-2"></g>
    <path id="matched-motor-comparison-trace-2" d="" fill="none" stroke="var(--sk-navy)" stroke-width="2.6" stroke-linejoin="round" stroke-linecap="round" />
  </g>

  <!-- Horizontal lead-screw / carriage guide rail along top of strip bed -->
  <g id="matched-motor-comparison-guide-rail">
    <rect x="304" y="400" width="1028" height="8" rx="4" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="2.5" />
    <rect x="1326" y="396" width="14" height="16" rx="4" fill="var(--sk-blue-line)" stroke="var(--sk-navy)" stroke-width="2.5" />
  </g>

  <!-- Clock drum pedestal and horizontal coupling gearbox -->
  <g id="matched-motor-comparison-clock-stand">
    <path d="M98 638 L122 574 L210 574 L234 638 Z" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="4.5" stroke-linejoin="round" />
    <rect x="82" y="626" width="168" height="16" rx="6" fill="var(--sk-blue-deep)" stroke="var(--sk-navy)" stroke-width="4" />
    <circle cx="100" cy="634" r="3.5" fill="var(--sk-pale)" />
    <circle cx="232" cy="634" r="3.5" fill="var(--sk-pale)" />

    <!-- Horizontal drive axle from clock drum to vertical common shaft -->
    <rect x="242" y="510" width="54" height="16" rx="4" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="4" />
    <rect x="256" y="504" width="14" height="28" rx="4" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="3" />
    <!-- Bevel coupling gear -->
    <g id="matched-motor-comparison-coupling-gear" transform="translate(284 518)">
      <rect x="-8" y="-22" width="16" height="44" rx="4" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="3.5" />
      <line x1="-6" y1="-12" x2="6" y2="-12" stroke="var(--sk-blue-line)" stroke-width="2.5" />
      <line x1="-6" y1="0" x2="6" y2="0" stroke="var(--sk-blue-line)" stroke-width="2.5" />
      <line x1="-6" y1="12" x2="6" y2="12" stroke="var(--sk-blue-line)" stroke-width="2.5" />
    </g>
  </g>

  <!-- Large clock drum with toothed rim, dial, rotor and crank -->
  <g id="matched-motor-comparison-clock-drum">
    <!-- Outer toothed timing drum -->
    <g id="matched-motor-comparison-drum-teeth" transform="translate(166 518)">
      <circle cx="0" cy="0" r="92" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="4.5" />
      <rect x="-8" y="-100" width="16" height="12" rx="3" fill="var(--sk-blue-line)" stroke="var(--sk-navy)" stroke-width="3" />
      <rect x="-8" y="88" width="16" height="12" rx="3" fill="var(--sk-blue-line)" stroke="var(--sk-navy)" stroke-width="3" />
      <rect x="-100" y="-8" width="12" height="16" rx="3" fill="var(--sk-blue-line)" stroke="var(--sk-navy)" stroke-width="3" />
      <rect x="88" y="-8" width="12" height="16" rx="3" fill="var(--sk-blue-line)" stroke="var(--sk-navy)" stroke-width="3" />
      <rect x="-8" y="-100" width="16" height="12" rx="3" fill="var(--sk-blue-line)" stroke="var(--sk-navy)" stroke-width="3" transform="rotate(45)" />
      <rect x="-8" y="-100" width="16" height="12" rx="3" fill="var(--sk-blue-line)" stroke="var(--sk-navy)" stroke-width="3" transform="rotate(135)" />
      <rect x="-8" y="-100" width="16" height="12" rx="3" fill="var(--sk-blue-line)" stroke="var(--sk-navy)" stroke-width="3" transform="rotate(225)" />
      <rect x="-8" y="-100" width="16" height="12" rx="3" fill="var(--sk-blue-line)" stroke="var(--sk-navy)" stroke-width="3" transform="rotate(315)" />
    </g>

    <!-- Recessed clock face -->
    <circle cx="166" cy="518" r="74" fill="var(--sk-card)" stroke="var(--sk-blue-line)" stroke-width="3.5" />
    <circle cx="166" cy="518" r="64" fill="none" stroke="var(--sk-pale-border)" stroke-width="2" />

    <!-- 12 clock ticks -->
    <g id="matched-motor-comparison-clock-ticks" transform="translate(166 518)" stroke="var(--sk-navy)" stroke-linecap="round">
      <line x1="0" y1="-68" x2="0" y2="-54" stroke-width="4" />
      <line x1="0" y1="54" x2="0" y2="68" stroke-width="4" />
      <line x1="-68" y1="0" x2="-54" y2="0" stroke-width="4" />
      <line x1="54" y1="0" x2="68" y2="0" stroke-width="4" />
      <line x1="0" y1="-66" x2="0" y2="-58" stroke-width="2.5" transform="rotate(30)" />
      <line x1="0" y1="-66" x2="0" y2="-58" stroke-width="2.5" transform="rotate(60)" />
      <line x1="0" y1="-66" x2="0" y2="-58" stroke-width="2.5" transform="rotate(120)" />
      <line x1="0" y1="-66" x2="0" y2="-58" stroke-width="2.5" transform="rotate(150)" />
      <line x1="0" y1="-66" x2="0" y2="-58" stroke-width="2.5" transform="rotate(210)" />
      <line x1="0" y1="-66" x2="0" y2="-58" stroke-width="2.5" transform="rotate(240)" />
      <line x1="0" y1="-66" x2="0" y2="-58" stroke-width="2.5" transform="rotate(300)" />
      <line x1="0" y1="-66" x2="0" y2="-58" stroke-width="2.5" transform="rotate(330)" />
    </g>

    <!-- Rotating clock pointer + crank assembly -->
    <g id="matched-motor-comparison-clock-rotor" transform="translate(166 518)">
      <!-- Timing sweep needle -->
      <line x1="0" y1="16" x2="0" y2="-56" stroke="var(--sk-accent)" stroke-width="4.5" stroke-linecap="round" />
      <polygon points="0,-64 -7,-48 7,-48" fill="var(--sk-accent)" />
      <!-- Crank arm & handle bolted to drum -->
      <g id="matched-motor-comparison-crank">
        <path d="M-8 -8 L-58 -36 C-66 -40 -72 -32 -66 -24 L-12 8 Z" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="3.5" stroke-linejoin="round" />
        <circle cx="-60" cy="-32" r="14" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="3.5" />
        <circle cx="-60" cy="-32" r="6" fill="var(--sk-blue-deep)" />
      </g>
      <!-- Center hub & bolts -->
      <circle cx="0" cy="0" r="16" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="4" />
      <circle cx="0" cy="0" r="6" fill="var(--sk-navy)" />
    </g>
  </g>

  <!-- Common vertical drive shaft driving all three strips & pens -->
  <g id="matched-motor-comparison-common-shaft">
    <!-- Top and bottom pillow-block bearings -->
    <rect x="288" y="406" width="32" height="18" rx="5" fill="var(--sk-blue-deep)" stroke="var(--sk-navy)" stroke-width="3.5" />
    <circle cx="295" cy="415" r="2.5" fill="var(--sk-pale)" />
    <circle cx="313" cy="415" r="2.5" fill="var(--sk-pale)" />
    <rect x="288" y="612" width="32" height="18" rx="5" fill="var(--sk-blue-deep)" stroke="var(--sk-navy)" stroke-width="3.5" />
    <circle cx="295" cy="621" r="2.5" fill="var(--sk-pale)" />
    <circle cx="313" cy="621" r="2.5" fill="var(--sk-pale)" />

    <!-- Vertical shaft rod -->
    <rect x="296" y="422" width="16" height="192" rx="4" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="4" />
    <!-- Animated helical stripes inside shaft clip -->
    <g id="matched-motor-comparison-shaft-stripes" clip-path="url(#matched-motor-comparison-shaft-clip)"></g>

    <!-- Three synchronized feed rollers / drive cams on the common shaft -->
    <g id="matched-motor-comparison-roller-0" transform="translate(304 442)">
      <rect x="-14" y="-14" width="28" height="28" rx="5" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="3.5" />
      <line x1="-10" y1="0" x2="10" y2="0" stroke="var(--sk-pale)" stroke-width="3" stroke-linecap="round" />
    </g>
    <g id="matched-motor-comparison-roller-1" transform="translate(304 518)">
      <rect x="-14" y="-14" width="28" height="28" rx="5" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="3.5" />
      <line x1="-10" y1="0" x2="10" y2="0" stroke="var(--sk-pale)" stroke-width="3" stroke-linecap="round" />
    </g>
    <g id="matched-motor-comparison-roller-2" transform="translate(304 594)">
      <rect x="-14" y="-14" width="28" height="28" rx="5" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="3.5" />
      <line x1="-10" y1="0" x2="10" y2="0" stroke="var(--sk-pale)" stroke-width="3" stroke-linecap="round" />
    </g>
  </g>

  <!-- Y-axis unit and zero label (with small white plates over strip margin) -->
  <g id="matched-motor-comparison-y-axis">
<text x="405" y="456" text-anchor="end" font-family="inherit" font-size="40" font-weight="650" fill="var(--sk-navy)">0</text>
<text x="405" y="532" text-anchor="end" font-family="inherit" font-size="40" font-weight="650" fill="var(--sk-navy)">0</text>
<text x="405" y="608" text-anchor="end" font-family="inherit" font-size="40" font-weight="650" fill="var(--sk-navy)">0</text>
<text x="280" y="664" text-anchor="start" font-family="inherit" font-size="40" font-weight="650" fill="var(--sk-navy)">m/s²</text>
</g>

  <!-- Two vertical window gates spanning all three strips -->
  <g id="matched-motor-comparison-gate-left">
    <line x1="440" y1="366" x2="440" y2="636" stroke="var(--sk-navy)" stroke-width="4.5" stroke-linecap="round" />
    <rect x="431" y="396" width="18" height="12" rx="3" fill="var(--sk-blue-deep)" stroke="var(--sk-navy)" stroke-width="2.5" />
    <rect x="431" y="628" width="18" height="10" rx="3" fill="var(--sk-blue-deep)" stroke="var(--sk-navy)" stroke-width="2.5" />
  </g>

  <g id="matched-motor-comparison-gate-right">
    <line x1="1320" y1="366" x2="1320" y2="636" stroke="var(--sk-navy)" stroke-width="4.5" stroke-linecap="round" />
    <rect x="1311" y="396" width="18" height="12" rx="3" fill="var(--sk-blue-deep)" stroke="var(--sk-navy)" stroke-width="2.5" />
    <rect x="1311" y="628" width="18" height="10" rx="3" fill="var(--sk-blue-deep)" stroke="var(--sk-navy)" stroke-width="2.5" />
  </g>

  <!-- Ganged vertical pen carriage carrying all three synchronized pens (rest at x=440) -->
  <g id="matched-motor-comparison-pen-carriage" transform="translate(0 0)">
    <!-- Carriage slider block on top guide rail -->
    <rect x="414" y="395" width="24" height="18" rx="4" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="3" />
    <!-- Vertical ganged pen rod linking all three pens -->
    <line x1="422" y1="413" x2="422" y2="614" stroke="var(--sk-navy)" stroke-width="4" stroke-linecap="round" />

    <!-- Pen 0 (healthy) -->
    <g id="matched-motor-comparison-pen-0" transform="translate(440 442)">
      <rect x="-24" y="-8" width="12" height="16" rx="3" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="2.5" />
      <polygon points="-12,-5 0,0 -12,5" fill="var(--sk-blue-deep)" stroke="var(--sk-navy)" stroke-width="2.5" stroke-linejoin="round" />
      <circle cx="0" cy="0" r="4.5" fill="var(--sk-accent)" stroke="var(--sk-navy)" stroke-width="2" />
    </g>

    <!-- Pen 1 (early) -->
    <g id="matched-motor-comparison-pen-1" transform="translate(440 518)">
      <rect x="-24" y="-8" width="12" height="16" rx="3" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="2.5" />
      <polygon points="-12,-5 0,0 -12,5" fill="var(--sk-blue-deep)" stroke="var(--sk-navy)" stroke-width="2.5" stroke-linejoin="round" />
      <circle cx="0" cy="0" r="4.5" fill="var(--sk-accent)" stroke="var(--sk-navy)" stroke-width="2" />
    </g>

    <!-- Pen 2 (clipped) -->
    <g id="matched-motor-comparison-pen-2" transform="translate(440 594)">
      <rect x="-24" y="-8" width="12" height="16" rx="3" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="2.5" />
      <polygon points="-12,-5 0,0 -12,5" fill="var(--sk-blue-deep)" stroke="var(--sk-navy)" stroke-width="2.5" stroke-linejoin="round" />
      <circle cx="0" cy="0" r="4.5" fill="var(--sk-accent)" stroke="var(--sk-navy)" stroke-width="2" />
    </g>
  </g>

  <!-- Dimension arrow between the two vertical gates -->
  <g id="matched-motor-comparison-window-arrow">
    <line x1="452" y1="380" x2="1308" y2="380" stroke="var(--sk-navy)" stroke-width="3.5" />
    <polygon points="442,380 462,371 462,389" fill="var(--sk-navy)" />
    <polygon points="1318,380 1298,371 1298,389" fill="var(--sk-navy)" />
  </g>

  <!-- Label: Same window (on white plate over dimension arrow) -->
  <g id="matched-motor-comparison-window-label-group">
    <rect x="726" y="354" width="308" height="46" rx="8" fill="var(--sk-card)" />
    <text id="matched-motor-comparison-window-label" x="880" y="391" font-family="inherit" font-size="40" font-weight="650" fill="var(--sk-navy)" text-anchor="middle">Same window</text>
  </g>

  <!-- Step 2 duration division readout on the dimension arrow (hidden at rest) -->
  <g id="matched-motor-comparison-division-group" opacity="0">
    <rect x="590" y="352" width="580" height="48" rx="10" fill="var(--sk-accent-soft)" stroke="var(--sk-accent)" stroke-width="3" />
    <text id="matched-motor-comparison-division-text" x="880" y="390" font-family="inherit" font-size="40" font-weight="650" fill="var(--sk-accent)" text-anchor="middle">10,000 ÷ 10,000/s = 1 s</text>
  </g>

  <!-- Travelling count & rate tokens for Step 2 animation (hidden at rest) -->
  <g id="matched-motor-comparison-token-count" opacity="0">
    <rect x="-78" y="-22" width="156" height="44" rx="8" fill="var(--sk-accent-soft)" stroke="var(--sk-accent)" stroke-width="3" />
    <text x="0" y="13" font-family="inherit" font-size="40" font-weight="650" fill="var(--sk-accent)" text-anchor="middle">10,000</text>
  </g>
  <g id="matched-motor-comparison-token-rate" opacity="0">
    <rect x="-98" y="-22" width="196" height="44" rx="8" fill="var(--sk-accent-soft)" stroke="var(--sk-accent)" stroke-width="3" />
    <text x="0" y="13" font-family="inherit" font-size="40" font-weight="650" fill="var(--sk-accent)" text-anchor="middle">10,000/s</text>
  </g>

  <!-- Label: Same sample rate (above clock drum) -->
  <text id="matched-motor-comparison-rate-label" textLength="298" lengthAdjust="spacingAndGlyphs" x="110" y="391" font-family="inherit" font-size="40" font-weight="650" fill="var(--sk-navy)" text-anchor="start">Same sample rate</text>

  <!-- Bottom time axis ticks (0 s, 0.5 s, 1 s) -->
  <g id="matched-motor-comparison-time-axis" transform="translate(0 -10)">
    <line x1="880" y1="628" x2="880" y2="638" stroke="var(--sk-navy)" stroke-width="3.5" stroke-linecap="round" />
    <text id="matched-motor-comparison-tick-0" x="440" y="678" font-family="inherit" font-size="40" font-weight="650" fill="var(--sk-navy)" text-anchor="middle">0 s</text>
    <text id="matched-motor-comparison-tick-1" x="880" y="678" font-family="inherit" font-size="40" font-weight="650" fill="var(--sk-navy)" text-anchor="middle">0.5 s</text>
    <text id="matched-motor-comparison-tick-2" x="1320" y="678" font-family="inherit" font-size="40" font-weight="650" fill="var(--sk-navy)" text-anchor="middle">1 s</text>
  </g>

  <!-- Right side: Three summaries register bank -->
  <g id="matched-motor-comparison-summaries">
    <!-- Leader conduits from Right Gate to the three summary rows -->
    <line x1="1322" y1="442" x2="1360" y2="442" stroke="var(--sk-blue-line)" stroke-width="3.5" />
    <line x1="1322" y1="518" x2="1360" y2="518" stroke="var(--sk-blue-line)" stroke-width="3.5" />
    <line x1="1322" y1="594" x2="1360" y2="594" stroke="var(--sk-blue-line)" stroke-width="3.5" />

    <!-- Animated transfer pulses from strips into summaries -->
    <circle id="matched-motor-comparison-transfer-0" cx="1322" cy="442" r="7" fill="var(--sk-accent)" opacity="0" />
    <circle id="matched-motor-comparison-transfer-1" cx="1322" cy="518" r="7" fill="var(--sk-accent)" opacity="0" />
    <circle id="matched-motor-comparison-transfer-2" cx="1322" cy="594" r="7" fill="var(--sk-accent)" opacity="0" />

    <!-- Section label and column headers -->
    <text x="1586" y="338" font-family="inherit" font-size="40" font-weight="650" fill="var(--sk-navy)" text-anchor="middle">Three summaries</text>
    <text x="1434" y="392" font-family="inherit" font-size="40" font-weight="650" fill="var(--sk-blue-line)" text-anchor="middle">RMS</text>
    <text x="1586" y="392" font-family="inherit" font-size="40" font-weight="650" fill="var(--sk-blue-line)" text-anchor="middle">K</text>
    <text x="1738" y="392" font-family="inherit" font-size="40" font-weight="650" fill="var(--sk-blue-line)" text-anchor="middle">Crest</text>

    <!-- Row 0 slots (healthy) -->
    <rect id="matched-motor-comparison-slot-0-rms" x="1364" y="412" width="140" height="60" rx="10" fill="var(--sk-card)" stroke="var(--sk-pale-border)" stroke-width="3" />
    <rect id="matched-motor-comparison-slot-0-k" x="1516" y="412" width="140" height="60" rx="10" fill="var(--sk-card)" stroke="var(--sk-pale-border)" stroke-width="3" />
    <rect id="matched-motor-comparison-slot-0-cf" x="1668" y="412" width="140" height="60" rx="10" fill="var(--sk-card)" stroke="var(--sk-pale-border)" stroke-width="3" />
    <text id="matched-motor-comparison-val-0-rms" x="1434" y="460" font-family="inherit" font-size="56" font-weight="650" fill="var(--sk-navy)" text-anchor="middle">–</text>
    <text id="matched-motor-comparison-val-0-k" x="1586" y="460" font-family="inherit" font-size="56" font-weight="650" fill="var(--sk-navy)" text-anchor="middle">–</text>
    <text id="matched-motor-comparison-val-0-cf" x="1738" y="460" font-family="inherit" font-size="56" font-weight="650" fill="var(--sk-navy)" text-anchor="middle">–</text>

    <!-- Row 1 slots (early) -->
    <rect id="matched-motor-comparison-slot-1-rms" x="1364" y="488" width="140" height="60" rx="10" fill="var(--sk-card)" stroke="var(--sk-pale-border)" stroke-width="3" />
    <rect id="matched-motor-comparison-slot-1-k" x="1516" y="488" width="140" height="60" rx="10" fill="var(--sk-card)" stroke="var(--sk-pale-border)" stroke-width="3" />
    <rect id="matched-motor-comparison-slot-1-cf" x="1668" y="488" width="140" height="60" rx="10" fill="var(--sk-card)" stroke="var(--sk-pale-border)" stroke-width="3" />
    <text id="matched-motor-comparison-val-1-rms" x="1434" y="536" font-family="inherit" font-size="56" font-weight="650" fill="var(--sk-navy)" text-anchor="middle">–</text>
    <text id="matched-motor-comparison-val-1-k" x="1586" y="536" font-family="inherit" font-size="56" font-weight="650" fill="var(--sk-navy)" text-anchor="middle">–</text>
    <text id="matched-motor-comparison-val-1-cf" x="1738" y="536" font-family="inherit" font-size="56" font-weight="650" fill="var(--sk-navy)" text-anchor="middle">–</text>

    <!-- Row 2 slots (clipped) -->
    <rect id="matched-motor-comparison-slot-2-rms" x="1364" y="564" width="140" height="60" rx="10" fill="var(--sk-card)" stroke="var(--sk-pale-border)" stroke-width="3" />
    <rect id="matched-motor-comparison-slot-2-k" x="1516" y="564" width="140" height="60" rx="10" fill="var(--sk-card)" stroke="var(--sk-pale-border)" stroke-width="3" />
    <rect id="matched-motor-comparison-slot-2-cf" x="1668" y="564" width="140" height="60" rx="10" fill="var(--sk-card)" stroke="var(--sk-pale-border)" stroke-width="3" />
    <text id="matched-motor-comparison-val-2-rms" x="1434" y="612" font-family="inherit" font-size="56" font-weight="650" fill="var(--sk-navy)" text-anchor="middle">–</text>
    <text id="matched-motor-comparison-val-2-k" x="1586" y="612" font-family="inherit" font-size="56" font-weight="650" fill="var(--sk-navy)" text-anchor="middle">–</text>
    <text id="matched-motor-comparison-val-2-cf" x="1738" y="612" font-family="inherit" font-size="56" font-weight="650" fill="var(--sk-navy)" text-anchor="middle">–</text>
  </g>
  </g>
</svg>`;
