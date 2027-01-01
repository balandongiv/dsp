const ART = `
<svg viewBox="0 236 1920 628" xmlns="http://www.w3.org/2000/svg">
  <defs>
    <clipPath id="deadband-definition-track-clip">
      <rect x="206" y="424" width="1576" height="252"/>
    </clipPath>
    <pattern id="deadband-definition-beam-stripes" width="24" height="24" patternUnits="userSpaceOnUse" patternTransform="rotate(45)">
      <rect width="24" height="24" fill="var(--sk-pale)"/>
      <rect width="10" height="24" fill="var(--sk-pale-strong)"/>
    </pattern>
  </defs>

  <!-- Ground shadow beneath the rail -->
  <ellipse cx="995" cy="677" rx="810" ry="4" fill="var(--sk-pale-strong)"/>

  <!-- Small-stepped trace of S above the barrier (top-right) -->
  <g id="deadband-definition-s-panel">
    <line x1="1334" y1="264" x2="1334" y2="414" stroke="var(--sk-blue-line)" stroke-width="3" stroke-linecap="round"/>
    <line x1="1334" y1="414" x2="1780" y2="414" stroke="var(--sk-navy)" stroke-width="3.5" stroke-linecap="round"/>
    <line x1="1326" y1="304" x2="1334" y2="304" stroke="var(--sk-blue-line)" stroke-width="3" stroke-linecap="round"/>
    <line x1="1326" y1="370" x2="1334" y2="370" stroke="var(--sk-blue-line)" stroke-width="3" stroke-linecap="round"/>
    <text x="1313" y="318" text-anchor="end" font-size="40" fill="var(--sk-navy)">5</text>
    <text x="1313" y="384" text-anchor="end" font-size="40" fill="var(--sk-navy)">2</text>
    <!-- Populated in setup from Signals.S -->
    <g id="deadband-definition-s-trace"></g>
    <!-- Active turn marker (rest position at sample 2: x=1465, y=348) -->
    <g id="deadband-definition-turn-marker" transform="translate(1465 348)">
      <circle cx="0" cy="0" r="18" fill="var(--sk-accent-soft)" stroke="var(--sk-accent)" stroke-width="4"/>
      <path d="M-24 -26 L-24 -32 L24 -32 L24 -26" fill="none" stroke="var(--sk-accent)" stroke-width="3" stroke-linecap="round" stroke-linejoin="round"/>
    </g>
  </g>

  <!-- Main 0-to-5 Step Magnitude Axis & Threshold Reference -->
  <g id="deadband-definition-axes">
    <!-- Vertical scale axis: y(0)=644, pxPerUnit=38, y(2)=568, y(5)=454 -->
    <line x1="200" y1="454" x2="200" y2="644" stroke="var(--sk-navy)" stroke-width="4" stroke-linecap="round"/>
    <!-- Zero line at wagon deck height y=644 -->
    <line x1="200" y1="644" x2="1786" y2="644" stroke="var(--sk-pale-border)" stroke-width="2.5" stroke-dasharray="8 8"/>
    <!-- Dashed threshold reference line at height 2 (y=568) -->
    <line x1="200" y1="568" x2="1004" y2="568" stroke="var(--sk-blue-line)" stroke-width="3" stroke-dasharray="10 8"/>
    <line x1="1276" y1="568" x2="1596" y2="568" stroke="var(--sk-pale-border)" stroke-width="2.5" stroke-dasharray="8 8"/>

    <!-- Ticks: 0, 2, 5 -->
    <line x1="186" y1="644" x2="200" y2="644" stroke="var(--sk-navy)" stroke-width="4" stroke-linecap="round"/>
    <line x1="186" y1="568" x2="200" y2="568" stroke="var(--sk-navy)" stroke-width="4" stroke-linecap="round"/>
    <line x1="186" y1="454" x2="200" y2="454" stroke="var(--sk-navy)" stroke-width="4" stroke-linecap="round"/>

    <!-- Tick numbers (40 px, >= 24 px air from axis line) -->
    <text x="174" y="657" text-anchor="end" font-family="inherit" font-size="40" font-weight="650" fill="var(--sk-navy)">0</text>
    <text x="174" y="581" text-anchor="end" font-family="inherit" font-size="40" font-weight="650" fill="var(--sk-navy)">2</text>
    <text x="174" y="467" text-anchor="end" font-family="inherit" font-size="40" font-weight="650" fill="var(--sk-navy)">5</text>

    <!-- Axis label with unit -->
    <text x="224" y="503" text-anchor="start" font-family="inherit" font-size="40" font-weight="650" fill="var(--sk-navy)">Step magnitude (m/s²)</text>
  </g>

  <!-- Barrier Gantry Back Frame (posts, header, latch housing) -->
  <g id="deadband-definition-gantry-back">
    <!-- Left post -->
    <rect x="984" y="440" width="20" height="224" rx="3" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="4" stroke-linejoin="round"/>
    <rect x="974" y="654" width="40" height="10" rx="2" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="3"/>
    <!-- Right post -->
    <rect x="1276" y="440" width="20" height="224" rx="3" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="4" stroke-linejoin="round"/>
    <rect x="1266" y="654" width="40" height="10" rx="2" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="3"/>
    <!-- Top gantry header beam -->
    <rect x="974" y="432" width="332" height="22" rx="6" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="4" stroke-linejoin="round"/>
    <!-- Header rivets -->
    <circle cx="994" cy="443" r="3" fill="var(--sk-navy)"/>
    <circle cx="1012" cy="443" r="3" fill="var(--sk-navy)"/>
    <circle cx="1268" cy="443" r="3" fill="var(--sk-navy)"/>
    <circle cx="1286" cy="443" r="3" fill="var(--sk-navy)"/>
    <!-- Center latch guide housing -->
    <rect x="1126" y="454" width="28" height="32" rx="4" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="3"/>
    <!-- Push-rod guide sleeves -->
    <rect x="1057" y="514" width="16" height="34" rx="3" fill="var(--sk-pale-strong)" stroke="var(--sk-blue-line)" stroke-width="2.5"/>
    <rect x="1207" y="514" width="16" height="34" rx="3" fill="var(--sk-pale-strong)" stroke="var(--sk-blue-line)" stroke-width="2.5"/>
  </g>

  <!-- Steel Rail & Sleepers -->
  <g id="deadband-definition-rail">
    <!-- Rail sleepers -->
    <rect x="240" y="670" width="24" height="7" rx="2" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="2.5"/>
    <rect x="370" y="670" width="24" height="7" rx="2" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="2.5"/>
    <rect x="500" y="670" width="24" height="7" rx="2" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="2.5"/>
    <rect x="630" y="670" width="24" height="7" rx="2" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="2.5"/>
    <rect x="760" y="670" width="24" height="7" rx="2" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="2.5"/>
    <rect x="890" y="670" width="24" height="7" rx="2" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="2.5"/>
    <rect x="1065" y="670" width="24" height="7" rx="2" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="2.5"/>
    <rect x="1195" y="670" width="24" height="7" rx="2" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="2.5"/>
    <rect x="1350" y="670" width="24" height="7" rx="2" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="2.5"/>
    <rect x="1480" y="670" width="24" height="7" rx="2" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="2.5"/>
    <rect x="1610" y="670" width="24" height="7" rx="2" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="2.5"/>
    <rect x="1740" y="670" width="24" height="7" rx="2" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="2.5"/>
    <!-- Main steel rail top bar -->
    <rect x="196" y="663" width="1596" height="9" rx="3" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="3.5" stroke-linejoin="round"/>
  </g>

  <!-- Clipped Track Layer: Rolling Wagons & Coupling Yoke -->
  <g clip-path="url(#deadband-definition-track-clip)">
    <!-- Populated in setup with the 4 step-magnitude wagons from Signals.S -->
    <g id="deadband-definition-wagons"></g>

    <!-- Coupling yoke linking the active neighbouring pair (dx=150 px, rest centered at x=1140) -->
    <g id="deadband-definition-pair-yoke" transform="translate(1140 650)">
      <path d="M-75 0 L-75 11 L75 11 L75 0" fill="none" stroke="var(--sk-navy)" stroke-width="5" stroke-linecap="round" stroke-linejoin="round"/>
      <line x1="-68" y1="11" x2="68" y2="11" stroke="var(--sk-accent)" stroke-width="2.5" stroke-linecap="round"/>
      <circle cx="-75" cy="0" r="6" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="3"/>
      <circle cx="75" cy="0" r="6" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="3"/>
      <rect x="-18" y="6" width="36" height="10" rx="3" fill="var(--sk-blue-deep)" stroke="var(--sk-navy)" stroke-width="2.5"/>
    </g>
  </g>

  <!-- Barrier Beam, Twin Contact Shoes & AND-Latch Rocker -->
  <g id="deadband-definition-barrier-mechanism">
    <!-- Left contact shoe + push-rod (x=1065, contact face at y=568 = height 2) -->
    <g id="deadband-definition-beam-left" transform="translate(0 0)">
      <line x1="1065" y1="494" x2="1065" y2="562" stroke="var(--sk-navy)" stroke-width="5" stroke-linecap="round"/>
      <rect x="1035" y="558" width="60" height="10" rx="3" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="3.5" stroke-linejoin="round"/>
      <circle cx="1065" cy="494" r="5" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="3"/>
    </g>

    <!-- Right contact shoe + push-rod (x=1215, contact face at y=568 = height 2) -->
    <g id="deadband-definition-beam-right" transform="translate(0 0)">
      <line x1="1215" y1="494" x2="1215" y2="562" stroke="var(--sk-navy)" stroke-width="5" stroke-linecap="round"/>
      <rect x="1185" y="558" width="60" height="10" rx="3" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="3.5" stroke-linejoin="round"/>
      <circle cx="1215" cy="494" r="5" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="3"/>
    </g>

    <!-- Main horizontal barrier beam at height 2 (y=548..568) -->
    <g id="deadband-definition-beam-bar">
      <rect x="1004" y="546" width="272" height="16" rx="4" fill="url(#deadband-definition-beam-stripes)" stroke="var(--sk-navy)" stroke-width="4" stroke-linejoin="round"/>
      <circle cx="1016" cy="554" r="2.5" fill="var(--sk-navy)"/>
      <circle cx="1264" cy="554" r="2.5" fill="var(--sk-navy)"/>
    </g>

    <!-- Center gate-release pin (moves up ONLY if both shoes lift) -->
    <g id="deadband-definition-release-pin" transform="translate(0 0)">
      <rect x="1134" y="458" width="12" height="36" rx="3" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="3"/>
      <circle cx="1140" cy="494" r="6" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="3"/>
    </g>

    <!-- Balanced AND-latch rocker bar connecting left and right rods -->
    <g id="deadband-definition-rocker" transform="translate(1140 494)">
      <rect x="-82" y="-6" width="164" height="12" rx="6" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="3.5" stroke-linejoin="round"/>
      <circle cx="-75" cy="0" r="3.5" fill="var(--sk-navy)"/>
      <circle cx="0" cy="0" r="4" fill="var(--sk-accent)"/>
      <circle cx="75" cy="0" r="3.5" fill="var(--sk-navy)"/>
    </g>

    <!-- Orange shortfall gap bracket (shown by script when a short bar fails to reach y=568) -->
    <g id="deadband-definition-gap-indicator" transform="translate(1215 0)" opacity="0">
      <line x1="0" y1="572" x2="0" y2="602" stroke="var(--sk-accent)" stroke-width="4" stroke-linecap="round"/>
      <line x1="-10" y1="572" x2="10" y2="572" stroke="var(--sk-accent)" stroke-width="3.5" stroke-linecap="round"/>
      <line x1="-10" y1="602" x2="10" y2="602" stroke="var(--sk-accent)" stroke-width="3.5" stroke-linecap="round"/>
    </g>
  </g>

  <!-- Gate Arm & Latch Post (right of gantry) -->
  <g id="deadband-definition-gate-assembly">
    <!-- Latch post at x=1494 -->
    <rect x="1488" y="544" width="16" height="120" rx="3" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="3.5"/>
    <rect x="1480" y="654" width="32" height="10" rx="2" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="3"/>
    <!-- Mechanical linkage rod to tally counter -->
    <line x1="1504" y1="556" x2="1604" y2="556" stroke="var(--sk-blue-line)" stroke-width="4" stroke-linecap="round"/>
    <circle cx="1504" cy="556" r="4.5" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="3"/>

    <!-- Pivoting gate arm (hinged at 1296, 556; stays closed when no pair qualifies) -->
    <g id="deadband-definition-gate-arm" transform="translate(1296 556)">
      <rect x="0" y="-7" width="194" height="14" rx="5" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="4" stroke-linejoin="round"/>
      <rect x="34" y="-5" width="22" height="10" fill="var(--sk-blue-mid)"/>
      <rect x="90" y="-5" width="22" height="10" fill="var(--sk-blue-mid)"/>
      <rect x="146" y="-5" width="22" height="10" fill="var(--sk-blue-mid)"/>
      <circle cx="0" cy="0" r="9" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="3.5"/>
      <circle cx="0" cy="0" r="3" fill="var(--sk-card)"/>
    </g>
  </g>

  <!-- Threshold 2 Label on clean white plate (clear of S trace, gantry, bars and tally) -->
  <g id="deadband-definition-threshold-label">
    <rect x="1316" y="454" width="262" height="54" rx="10" fill="var(--sk-card)" stroke="var(--sk-pale-border)" stroke-width="2.5"/>
    <text x="1447" y="495" text-anchor="middle" font-family="inherit" font-size="40" font-weight="650" fill="var(--sk-navy)">Threshold 2</text>
  </g>

  <!-- Mechanical Tally Counter mounted on post (x=1604..1776) -->
  <g id="deadband-definition-tally-unit">
    <!-- Support post -->
    <rect x="1682" y="558" width="16" height="106" rx="2" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="3.5"/>
    <rect x="1668" y="654" width="44" height="10" rx="2" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="3"/>
    <g transform="translate(0 -52)">
    <!-- Mechanical side crank -->
    <g id="deadband-definition-tally-crank" transform="translate(1776 550)">
      <path d="M0 0 L14 0 L14 -24" fill="none" stroke="var(--sk-navy)" stroke-width="4" stroke-linecap="round" stroke-linejoin="round"/>
      <circle cx="14" cy="-24" r="6" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="3"/>
    </g>
    <!-- Counter housing -->
    <rect x="1604" y="486" width="172" height="126" rx="14" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="4.5" stroke-linejoin="round"/>
    <!-- Corner rivets -->
    <circle cx="1618" cy="500" r="3" fill="var(--sk-navy)"/>
    <circle cx="1762" cy="500" r="3" fill="var(--sk-navy)"/>
    <circle cx="1618" cy="598" r="3" fill="var(--sk-navy)"/>
    <circle cx="1762" cy="598" r="3" fill="var(--sk-navy)"/>
    <!-- Flip-drum display window -->
    <rect x="1628" y="506" width="124" height="86" rx="8" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="3.5"/>
    <line x1="1628" y1="549" x2="1752" y2="549" stroke="var(--sk-pale-border)" stroke-width="2"/>
    <!-- Tally readout: starts as "–" until calculated -->
    <text id="deadband-definition-tally" x="1690" y="575" text-anchor="middle" font-family="inherit" font-size="76" font-weight="650" fill="var(--sk-navy)">–</text>
    </g>
  </g>
</svg>
`;
