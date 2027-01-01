const ART = `
<svg viewBox="0 236 1920 628" width="1920" height="628" xmlns="http://www.w3.org/2000/svg">
  <defs>
    <clipPath id="late-vibration-signal-early-clip">
      <rect x="342" y="306" width="1276" height="116" rx="5"/>
    </clipPath>
    <clipPath id="late-vibration-signal-late-clip">
      <rect x="342" y="510" width="1276" height="116" rx="5"/>
    </clipPath>

    <g id="late-vibration-signal-ball">
      <circle cx="0" cy="0" r="9.5" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2.5"/>
      <path d="M-5.5 -4 A7 7 0 0 1 5 -5.5" fill="none" stroke="var(--sk-pale-border)" stroke-width="2.2" stroke-linecap="round"/>
    </g>

    <g id="late-vibration-signal-cage-assembly">
      <circle cx="0" cy="0" r="42" fill="none" stroke="var(--sk-blue-line)" stroke-width="6.5"/>
      <circle cx="0" cy="0" r="42" fill="none" stroke="var(--sk-pale-strong)" stroke-width="2.5" stroke-dasharray="14 19"/>
      <use href="#late-vibration-signal-ball" x="42" y="0"/>
      <use href="#late-vibration-signal-ball" x="29.7" y="29.7"/>
      <use href="#late-vibration-signal-ball" x="0" y="42"/>
      <use href="#late-vibration-signal-ball" x="-29.7" y="29.7"/>
      <use href="#late-vibration-signal-ball" x="-42" y="0"/>
      <use href="#late-vibration-signal-ball" x="-29.7" y="-29.7"/>
      <use href="#late-vibration-signal-ball" x="0" y="-42"/>
      <use href="#late-vibration-signal-ball" x="29.7" y="-29.7"/>
    </g>

    <g id="late-vibration-signal-shaft-assembly">
      <circle cx="0" cy="0" r="32" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="3"/>
      <circle cx="0" cy="0" r="21" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="3.5"/>
      <rect x="-5" y="-25" width="10" height="9" rx="1.5" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="2.5"/>
      <line x1="0" y1="-16" x2="0" y2="-6" stroke="var(--sk-blue-line)" stroke-width="2.5" stroke-linecap="round"/>
      <circle cx="0" cy="0" r="4.5" fill="var(--sk-navy)"/>
    </g>
  </defs>
  <g transform="translate(0 30)">

  <!-- ==================== ROW 1 HEADERS ==================== -->
  <text id="late-vibration-signal-label-early" x="174" y="270" text-anchor="middle" font-family="inherit" font-size="40" font-weight="650" fill="var(--sk-navy)">Early</text>
  <text id="late-vibration-signal-label-rms" x="1810" y="270" text-anchor="end" font-family="inherit" font-size="40" font-weight="650" fill="var(--sk-navy)">RMS in m/s²</text>

  <!-- ==================== EARLY LANE (UPPER HALF) ==================== -->
  <g id="late-vibration-signal-early-lane">
    <!-- Ground shadow under early bearing -->
    <ellipse cx="174" cy="436" rx="52" ry="6" fill="var(--sk-pale-strong)"/>

    <!-- Sensor cable from early bearing accelerometer to early scope -->
    <path id="late-vibration-signal-early-cable" d="M236 332 L340 332" fill="none" stroke="var(--sk-blue-line)" stroke-width="3" stroke-linecap="round"/>
    <circle cx="340" cy="332" r="4.5" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="2"/>

    <!-- Early Bearing at (174, 364) -->
    <g id="late-vibration-signal-early-bearing" transform="translate(174 364)">
      <!-- Accelerometer pickup mounted at 2 o'clock -->
      <g transform="translate(53 -32)">
        <rect x="-4" y="-8" width="14" height="16" rx="2" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="2.5"/>
        <rect x="10" y="-4" width="6" height="8" rx="1" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="2"/>
      </g>

      <!-- Fixed outer race body -->
      <circle cx="0" cy="0" r="66" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="4.5"/>
      <!-- Housing mounting bolts -->
      <circle cx="42" cy="-42" r="3.5" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2"/>
      <circle cx="42" cy="42" r="3.5" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2"/>
      <circle cx="-42" cy="42" r="3.5" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2"/>
      <circle cx="-42" cy="-42" r="3.5" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2"/>

      <!-- Outer raceway bore with fixed 6 o'clock notch -->
      <path d="M 7 51.5 A 52 52 0 1 0 -7 51.5 L -4 59 L 0 61 L 4 59 Z" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="3.5" stroke-linejoin="round"/>

      <!-- Highlighted 6 o'clock notch defect -->
      <path id="late-vibration-signal-early-notch" d="M -7 51.5 L -4 59 L 0 61 L 4 59 L 7 51.5 Z" fill="var(--sk-accent-soft)" stroke="var(--sk-accent)" stroke-width="3" stroke-linejoin="round"/>

      <!-- Rotating cage and 8 steel balls (0.42x shaft speed) -->
      <g id="late-vibration-signal-early-cage">
        <use href="#late-vibration-signal-cage-assembly"/>
      </g>

      <!-- Rotating inner race and keyed shaft (1 rev per 2 s clockwise) -->
      <g id="late-vibration-signal-early-shaft">
        <use href="#late-vibration-signal-shaft-assembly"/>
      </g>

      <!-- Impact pulse marker at 6 o'clock notch (animated by scene.js) -->
      <g id="late-vibration-signal-early-impact" transform="translate(0 54)" opacity="0">
        <circle cx="0" cy="0" r="8" fill="none" stroke="var(--sk-accent)" stroke-width="3"/>
        <line x1="-13" y1="6" x2="-7" y2="2" stroke="var(--sk-accent)" stroke-width="2.5" stroke-linecap="round"/>
        <line x1="13" y1="6" x2="7" y2="2" stroke="var(--sk-accent)" stroke-width="2.5" stroke-linecap="round"/>
        <line x1="0" y1="14" x2="0" y2="8" stroke="var(--sk-accent)" stroke-width="2.5" stroke-linecap="round"/>
      </g>
    </g>

    <!-- Early Scope Y-axis Ticks (±26 m/s²) -->
    <g id="late-vibration-signal-early-yticks">
      <line x1="332" y1="304" x2="340" y2="304" stroke="var(--sk-navy)" stroke-width="2.5"/>
      <line x1="332" y1="364" x2="340" y2="364" stroke="var(--sk-navy)" stroke-width="2.5"/>
      <line x1="332" y1="424" x2="340" y2="424" stroke="var(--sk-navy)" stroke-width="2.5"/>
      <text x="320" y="317" text-anchor="end" font-family="inherit" font-size="40" font-weight="650" fill="var(--sk-navy)">26</text>
      <text x="320" y="377" text-anchor="end" font-family="inherit" font-size="40" font-weight="650" fill="var(--sk-navy)">0</text>
      <text x="320" y="437" text-anchor="end" font-family="inherit" font-size="40" font-weight="650" fill="var(--sk-navy)">−26</text>
    </g>

    <!-- Early Scope Frame (x: 340..1620, width: 1280, y: 304..424, height: 120, zero: 364) -->
    <rect x="340" y="304" width="1280" height="120" rx="8" fill="var(--sk-card)" stroke="var(--sk-blue-line)" stroke-width="3.5"/>

    <!-- Vertical time gridlines (0.25 s, 0.5 s, 0.75 s) -->
    <line x1="660" y1="306" x2="660" y2="422" stroke="var(--sk-pale-border)" stroke-width="1.5" stroke-dasharray="5 6"/>
    <line x1="980" y1="306" x2="980" y2="422" stroke="var(--sk-pale-border)" stroke-width="1.5" stroke-dasharray="5 6"/>
    <line x1="1300" y1="306" x2="1300" y2="422" stroke="var(--sk-pale-border)" stroke-width="1.5" stroke-dasharray="5 6"/>

    <!-- Clipped Early Trace & RMS Band -->
    <g clip-path="url(#late-vibration-signal-early-clip)">
      <rect id="late-vibration-signal-early-rms-band" x="340" y="364" width="1280" height="0" fill="var(--sk-pale)"/>
      <line x1="340" y1="364" x2="1620" y2="364" stroke="var(--sk-navy)" stroke-width="2"/>
      <line id="late-vibration-signal-early-rms-line-pos" x1="340" y1="364" x2="1620" y2="364" stroke="var(--sk-blue-line)" stroke-width="2" stroke-dasharray="7 6"/>
      <line id="late-vibration-signal-early-rms-line-neg" x1="340" y1="364" x2="1620" y2="364" stroke="var(--sk-pale-border)" stroke-width="1.8" stroke-dasharray="7 6"/>
      <g id="late-vibration-signal-early-burst-markers"></g>
      <path id="late-vibration-signal-early-trace" d="" fill="none" stroke="var(--sk-blue-mid)" stroke-width="2.2" stroke-linejoin="round" stroke-linecap="round"/>
    </g>

    <!-- Live sample entry pen dot at right edge -->
    <circle id="late-vibration-signal-early-pen" cx="1620" cy="364" r="5" fill="var(--sk-accent)" stroke="var(--sk-navy)" stroke-width="2"/>

    <!-- Guide line connecting Early +RMS level to vertical RMS column -->
    <line id="late-vibration-signal-early-rms-guide" x1="1620" y1="364" x2="1644" y2="364" stroke="var(--sk-blue-line)" stroke-width="2.2" stroke-dasharray="4 4"/>

    <!-- Early RMS Column (both columns use the same 0 to 8 scale) & Readouts -->
    <g id="late-vibration-signal-early-metrics">
      <rect x="1644" y="304" width="30" height="60" rx="3" fill="var(--sk-pale)" stroke="var(--sk-pale-border)" stroke-width="1.8"/>
      <rect id="late-vibration-signal-early-rms-bar" x="1644" y="364" width="30" height="0" rx="2" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="2.5"/>
      <line x1="1636" y1="364" x2="1682" y2="364" stroke="var(--sk-navy)" stroke-width="2.5" stroke-linecap="round"/>
      <text id="late-vibration-signal-early-rms-val" x="1685" y="356" text-anchor="start" font-family="inherit" font-size="56" font-weight="650" fill="var(--sk-navy)">–</text>
      <text id="late-vibration-signal-early-k-val" x="1644" y="409" text-anchor="start" font-family="inherit" font-size="40" font-weight="650" fill="var(--sk-navy)">–</text>
      <text id="late-vibration-signal-early-cf-val" x="1644" y="468" text-anchor="start" font-family="inherit" font-size="40" font-weight="650" fill="var(--sk-navy)">–</text>
    </g>
  </g>

  <!-- ==================== LATE LANE (LOWER HALF) ==================== -->
  <g id="late-vibration-signal-late-lane">
    <text id="late-vibration-signal-label-late" x="174" y="478" text-anchor="middle" font-family="inherit" font-size="40" font-weight="650" fill="var(--sk-navy)">Late</text>

    <!-- Ground shadow under late bearing -->
    <ellipse cx="174" cy="640" rx="52" ry="6" fill="var(--sk-pale-strong)"/>

    <!-- Sensor cable from late bearing accelerometer to late scope -->
    <g id="late-vibration-signal-late-mechanism" opacity="0">
    <path id="late-vibration-signal-late-cable" d="M236 536 L340 536" fill="none" stroke="var(--sk-blue-line)" stroke-width="3" stroke-linecap="round"/>
    <circle cx="340" cy="536" r="4.5" fill="var(--sk-accent)" stroke="var(--sk-navy)" stroke-width="2"/>

    <!-- Late Bearing at (174, 568) -->
    <g id="late-vibration-signal-late-bearing" transform="translate(174 568)">
      <!-- Accelerometer pickup mounted at 2 o'clock -->
      <g transform="translate(53 -32)">
        <rect x="-4" y="-8" width="14" height="16" rx="2" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="2.5"/>
        <rect x="10" y="-4" width="6" height="8" rx="1" fill="var(--sk-accent)" stroke="var(--sk-navy)" stroke-width="2"/>
      </g>

      <!-- Fixed outer race body -->
      <circle cx="0" cy="0" r="66" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="4.5"/>
      <!-- Housing mounting bolts -->
      <circle cx="42" cy="-42" r="3.5" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2"/>
      <circle cx="42" cy="42" r="3.5" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2"/>
      <circle cx="-42" cy="42" r="3.5" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2"/>
      <circle cx="-42" cy="-42" r="3.5" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2"/>

      <!-- Outer raceway bore -->
      <circle cx="0" cy="0" r="52" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="3.5"/>

      <!-- Broad rough spalled track along outer raceway -->
      <path id="late-vibration-signal-late-rough-track" d="M 50 14 L 56 20 L 48 25 L 54 32 L 43 36 L 47 43 L 36 45 L 38 52 L 27 50 L 26 57 L 15 53 L 12 60 L 2 54 L -3 60 L -12 53 L -18 59 L -25 51 L -33 55 L -37 46 L -46 47 L -46 37 L -54 36 L -50 26 L -56 21 L -50 14 A 52 52 0 0 0 50 14 Z" fill="var(--sk-accent-soft)" stroke="var(--sk-accent)" stroke-width="2.8" stroke-linejoin="round"/>
      <!-- Secondary wear patches on upper flanks -->
      <path d="M 46 -24 L 53 -21 L 49 -13 L 55 -8 L 51 -1" fill="none" stroke="var(--sk-accent)" stroke-width="2.5" stroke-linejoin="round"/>
      <path d="M -46 -24 L -53 -21 L -49 -13 L -55 -8 L -51 -1" fill="none" stroke="var(--sk-accent)" stroke-width="2.5" stroke-linejoin="round"/>

      <!-- Rotating cage and 8 steel balls (0.42x shaft speed) -->
      <g id="late-vibration-signal-late-cage">
        <use href="#late-vibration-signal-cage-assembly"/>
      </g>

      <!-- Rotating inner race and keyed shaft (1 rev per 2 s clockwise) -->
      <g id="late-vibration-signal-late-shaft">
        <use href="#late-vibration-signal-shaft-assembly"/>
      </g>

      <!-- Broadband contact chatter indicators along rough track (animated by scene.js) -->
      <g id="late-vibration-signal-late-impact" opacity="0.85">
        <line x1="-34" y1="45" x2="-41" y2="54" stroke="var(--sk-accent)" stroke-width="2.5" stroke-linecap="round"/>
        <line x1="-14" y1="53" x2="-17" y2="62" stroke="var(--sk-accent)" stroke-width="2.5" stroke-linecap="round"/>
        <line x1="12" y1="53" x2="15" y2="62" stroke="var(--sk-accent)" stroke-width="2.5" stroke-linecap="round"/>
        <line x1="34" y1="45" x2="41" y2="54" stroke="var(--sk-accent)" stroke-width="2.5" stroke-linecap="round"/>
      </g>
    </g>

    </g>

    <!-- Late Scope Y-axis Ticks (±26 m/s²) -->
    <g id="late-vibration-signal-late-yticks">
      <line x1="332" y1="508" x2="340" y2="508" stroke="var(--sk-navy)" stroke-width="2.5"/>
      <line x1="332" y1="568" x2="340" y2="568" stroke="var(--sk-navy)" stroke-width="2.5"/>
      <line x1="332" y1="628" x2="340" y2="628" stroke="var(--sk-navy)" stroke-width="2.5"/>
      <text x="320" y="521" text-anchor="end" font-family="inherit" font-size="40" font-weight="650" fill="var(--sk-navy)">26</text>
      <text x="320" y="581" text-anchor="end" font-family="inherit" font-size="40" font-weight="650" fill="var(--sk-navy)">0</text>
      <text x="320" y="641" text-anchor="end" font-family="inherit" font-size="40" font-weight="650" fill="var(--sk-navy)">−26</text>
    </g>

    <!-- Late Scope Frame (x: 340..1620, width: 1280, y: 508..628, height: 120, zero: 568) -->
    <rect x="340" y="508" width="1280" height="120" rx="8" fill="var(--sk-card)" stroke="var(--sk-blue-line)" stroke-width="3.5"/>

    <!-- Vertical time gridlines (0.25 s, 0.5 s, 0.75 s) -->
    <line x1="660" y1="510" x2="660" y2="626" stroke="var(--sk-pale-border)" stroke-width="1.5" stroke-dasharray="5 6"/>
    <line x1="980" y1="510" x2="980" y2="626" stroke="var(--sk-pale-border)" stroke-width="1.5" stroke-dasharray="5 6"/>
    <line x1="1300" y1="510" x2="1300" y2="626" stroke="var(--sk-pale-border)" stroke-width="1.5" stroke-dasharray="5 6"/>

    <!-- Clipped Late Trace & RMS Band -->
    <g clip-path="url(#late-vibration-signal-late-clip)">
      <rect id="late-vibration-signal-late-rms-band" x="340" y="568" width="1280" height="0" fill="var(--sk-accent-soft)"/>
      <line x1="340" y1="568" x2="1620" y2="568" stroke="var(--sk-navy)" stroke-width="2"/>
      <line id="late-vibration-signal-late-rms-line-pos" x1="340" y1="568" x2="1620" y2="568" stroke="var(--sk-accent)" stroke-width="2.2" stroke-dasharray="7 6"/>
      <line id="late-vibration-signal-late-rms-line-neg" x1="340" y1="568" x2="1620" y2="568" stroke="var(--sk-accent)" stroke-width="1.8" stroke-dasharray="7 6" opacity="0.65"/>
      <path id="late-vibration-signal-late-trace" d="" fill="none" stroke="var(--sk-blue-deep)" stroke-width="2.2" stroke-linejoin="round" stroke-linecap="round"/>
    </g>

    <!-- Live sample entry pen dot at right edge -->
    <circle id="late-vibration-signal-late-pen" cx="1620" cy="568" r="5" fill="var(--sk-accent)" stroke="var(--sk-navy)" stroke-width="2"/>

    <!-- Guide line connecting Late +RMS level to vertical RMS column -->
    <line id="late-vibration-signal-late-rms-guide" x1="1620" y1="568" x2="1644" y2="568" stroke="var(--sk-accent)" stroke-width="2.2" stroke-dasharray="4 4"/>

    <!-- Late RMS Column (both columns use the same 0 to 8 scale) & Readouts -->
    <g id="late-vibration-signal-late-metrics">
      <rect x="1644" y="508" width="30" height="60" rx="3" fill="var(--sk-pale)" stroke="var(--sk-pale-border)" stroke-width="1.8"/>
      <rect id="late-vibration-signal-late-rms-bar" x="1644" y="568" width="30" height="0" rx="2" fill="var(--sk-accent)" stroke="var(--sk-navy)" stroke-width="2.5"/>
      <line x1="1636" y1="568" x2="1682" y2="568" stroke="var(--sk-navy)" stroke-width="2.5" stroke-linecap="round"/>
      <text id="late-vibration-signal-late-rms-val" x="1685" y="560" text-anchor="start" font-family="inherit" font-size="56" font-weight="650" fill="var(--sk-navy)">–</text>
      <text id="late-vibration-signal-late-k-val" x="1644" y="613" text-anchor="start" font-family="inherit" font-size="40" font-weight="650" fill="var(--sk-navy)">–</text>
      <text id="late-vibration-signal-late-cf-val" x="1644" y="672" text-anchor="start" font-family="inherit" font-size="40" font-weight="650" fill="var(--sk-navy)">–</text>
    </g>
  </g>

  <!-- ==================== SHARED TIME AXIS (0–1 s) ==================== -->
  <g id="late-vibration-signal-time-axis">
    <line x1="340" y1="628" x2="340" y2="637" stroke="var(--sk-navy)" stroke-width="2.5"/>
    <line x1="980" y1="628" x2="980" y2="637" stroke="var(--sk-navy)" stroke-width="2.5"/>
    <line x1="1620" y1="628" x2="1620" y2="637" stroke="var(--sk-navy)" stroke-width="2.5"/>
    <text x="340" y="678" text-anchor="start" font-family="inherit" font-size="40" font-weight="650" fill="var(--sk-navy)">0</text>
    <text x="980" y="678" text-anchor="middle" font-family="inherit" font-size="40" font-weight="650" fill="var(--sk-navy)">0.5</text>
    <text x="1300" y="678" text-anchor="middle" font-family="inherit" font-size="40" font-weight="650" fill="var(--sk-navy)">Time s</text>
    <text x="1620" y="678" text-anchor="end" font-family="inherit" font-size="40" font-weight="650" fill="var(--sk-navy)">1</text>
  </g>
  </g>
</svg>
`;
