const ART = `<svg id="diagnostic-pattern-first-svg" viewBox="0 236 1920 628" width="1920" height="628" xmlns="http://www.w3.org/2000/svg">
  <defs>
    <!-- Chart paper sprocket-hole pattern -->
    <pattern id="diagnostic-pattern-first-pat-sprocket" width="24" height="68" patternUnits="userSpaceOnUse">
      <circle cx="12" cy="5" r="2" fill="var(--sk-pale-border)" />
      <circle cx="12" cy="63" r="2" fill="var(--sk-pale-border)" />
    </pattern>

    <!-- Chart paper vertical 0.1 s grid pattern (115.2 px per 0.1 s) -->
    <pattern id="diagnostic-pattern-first-pat-grid" width="115.2" height="68" patternUnits="userSpaceOnUse">
      <line x1="0" y1="0" x2="0" y2="68" stroke="var(--sk-pale-strong)" stroke-width="2" />
      <line x1="57.6" y1="0" x2="57.6" y2="68" stroke="var(--sk-pale)" stroke-width="1.5" />
    </pattern>

    <!-- Clip paths for the three 1 s aligned paper strips (x: 448..1600, width: 1152 = 60% of 1920) -->
    <clipPath id="diagnostic-pattern-first-clip-healthy">
      <rect x="448" y="406" width="1152" height="68" rx="4" />
    </clipPath>
    <clipPath id="diagnostic-pattern-first-clip-early">
      <rect x="448" y="482" width="1152" height="68" rx="4" />
    </clipPath>
    <clipPath id="diagnostic-pattern-first-clip-glitch">
      <rect x="448" y="558" width="1152" height="68" rx="4" />
    </clipPath>

    <!-- Reusable Fixed Outer Race (outer r=32, inner bore r=25.5, mounting lugs at 9 and 3 o'clock) -->
    <g id="diagnostic-pattern-first-def-outer-race">
      <rect x="-38" y="-8" width="8" height="16" rx="3" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="3" />
      <rect x="30" y="-8" width="8" height="16" rx="3" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="3" />
      <circle cx="-34" cy="0" r="2" fill="var(--sk-navy)" />
      <circle cx="34" cy="0" r="2" fill="var(--sk-navy)" />
      <path d="M 0 -32 A 32 32 0 1 0 0 32 A 32 32 0 1 0 0 -32 Z M 0 -25.5 A 25.5 25.5 0 1 1 0 25.5 A 25.5 25.5 0 1 1 0 -25.5 Z" fill="var(--sk-pale-strong)" fill-rule="evenodd" stroke="var(--sk-navy)" stroke-width="3.5" stroke-linejoin="round" />
    </g>

    <!-- Reusable Cage + 8 Steel Balls (pitch radius = 21, ball r = 4.2) -->
    <g id="diagnostic-pattern-first-def-cage-balls">
      <circle cx="0" cy="0" r="21" fill="none" stroke="var(--sk-blue-band)" stroke-width="3.5" />
      <!-- 8 cage rivets midway between balls -->
      <circle cx="19.4" cy="8.0" r="1.5" fill="var(--sk-navy)" />
      <circle cx="8.0" cy="19.4" r="1.5" fill="var(--sk-navy)" />
      <circle cx="-8.0" cy="19.4" r="1.5" fill="var(--sk-navy)" />
      <circle cx="-19.4" cy="8.0" r="1.5" fill="var(--sk-navy)" />
      <circle cx="-19.4" cy="-8.0" r="1.5" fill="var(--sk-navy)" />
      <circle cx="-8.0" cy="-19.4" r="1.5" fill="var(--sk-navy)" />
      <circle cx="8.0" cy="-19.4" r="1.5" fill="var(--sk-navy)" />
      <circle cx="19.4" cy="-8.0" r="1.5" fill="var(--sk-navy)" />
      <!-- Exactly 8 steel balls at 0, 45, 90, 135, 180, 225, 270, 315 deg -->
      <g>
        <circle cx="21" cy="0" r="4.2" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2.2" />
        <circle cx="14.85" cy="14.85" r="4.2" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2.2" />
        <circle cx="0" cy="21" r="4.2" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2.2" />
        <circle cx="-14.85" cy="14.85" r="4.2" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2.2" />
        <circle cx="-21" cy="0" r="4.2" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2.2" />
        <circle cx="-14.85" cy="-14.85" r="4.2" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2.2" />
        <circle cx="0" cy="-21" r="4.2" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2.2" />
        <circle cx="14.85" cy="-14.85" r="4.2" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2.2" />
      </g>
    </g>

    <!-- Reusable Inner Race + Shaft with Keyway at 12 o'clock -->
    <g id="diagnostic-pattern-first-def-shaft">
      <circle cx="0" cy="0" r="16.5" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="3" />
      <circle cx="0" cy="0" r="10" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="2.8" />
      <!-- Keyway slot spanning shaft and inner race bore at 12 o'clock -->
      <rect x="-2.4" y="-13" width="4.8" height="5.5" rx="1" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2" />
      <circle cx="0" cy="0" r="2.2" fill="var(--sk-navy)" />
    </g>

    <!-- Reusable Chart Recorder Stylus / Pen Nib (points left onto x=1600 strip edge) -->
    <g id="diagnostic-pattern-first-def-pen">
      <polygon points="0,0 11,-5 16,-5 16,5 11,5" fill="var(--sk-navy)" stroke="var(--sk-navy)" stroke-width="1.5" stroke-linejoin="round" />
      <circle cx="11" cy="0" r="2" fill="var(--sk-card)" />
    </g>

    <!-- Reusable Feature Change Arrows (level, modestly up, strongly up) -->
    <g id="diagnostic-pattern-first-def-arrow-level">
      <line x1="-14" y1="0" x2="10" y2="0" stroke="var(--sk-blue-line)" stroke-width="5" stroke-linecap="round" />
      <polyline points="3,-8 13,0 3,8" fill="none" stroke="var(--sk-blue-line)" stroke-width="5" stroke-linecap="round" stroke-linejoin="round" />
    </g>
    <g id="diagnostic-pattern-first-def-arrow-up-mild">
      <line x1="-10" y1="10" x2="9" y2="-9" stroke="var(--sk-blue-mid)" stroke-width="5" stroke-linecap="round" />
      <polyline points="-2,-10 10,-10 10,2" fill="none" stroke="var(--sk-blue-mid)" stroke-width="5" stroke-linecap="round" stroke-linejoin="round" />
    </g>
    <g id="diagnostic-pattern-first-def-arrow-up-accent">
      <line x1="0" y1="15" x2="0" y2="-13" stroke="var(--sk-accent)" stroke-width="5.5" stroke-linecap="round" />
      <polyline points="-10,-4 0,-15 10,-4" fill="none" stroke="var(--sk-accent)" stroke-width="5.5" stroke-linecap="round" stroke-linejoin="round" />
    </g>
    <g id="diagnostic-pattern-first-def-arrow-up-blue">
      <line x1="0" y1="15" x2="0" y2="-13" stroke="var(--sk-blue-deep)" stroke-width="5.5" stroke-linecap="round" />
      <polyline points="-10,-4 0,-15 10,-4" fill="none" stroke="var(--sk-blue-deep)" stroke-width="5.5" stroke-linecap="round" stroke-linejoin="round" />
    </g>
  </defs>

  <!-- Subtle ground shadow beneath the chart recorder bank -->
  <ellipse cx="1024" cy="632" rx="590" ry="7" fill="var(--sk-pale-strong)" />

  <!-- Right-side stylus guide rail spanning all three strips -->
  <rect x="1540" y="390" width="12" height="260" rx="4" fill="var(--sk-pale-strong)" stroke="var(--sk-blue-line)" stroke-width="2.5" />

  <!-- ==================== ROW 1: HEALTHY ==================== -->
  <g id="diagnostic-pattern-first-row-healthy" transform="translate(0 -8)">
    <!-- Bearing at left end (cx=142, cy=440) -->
    <g id="diagnostic-pattern-first-bearing-healthy" transform="translate(142 440)">
      <use href="#diagnostic-pattern-first-def-outer-race" />
      <g id="diagnostic-pattern-first-cage-healthy">
        <use href="#diagnostic-pattern-first-def-cage-balls" />
      </g>
      <g id="diagnostic-pattern-first-shaft-healthy">
        <use href="#diagnostic-pattern-first-def-shaft" />
      </g>
    </g>

    <!-- Row label -->
    <text x="190" y="453" font-family="inherit" font-size="40" font-weight="650" fill="var(--sk-navy)">Healthy</text>

    <g transform="matrix(0.921875 0 0 1.15 65 -66.0)">
    <!-- Chart paper strip -->
    <rect x="448" y="406" width="1152" height="68" rx="4" fill="var(--sk-card)" />
    <g clip-path="url(#diagnostic-pattern-first-clip-healthy)">
      <g id="diagnostic-pattern-first-paper-healthy">
        <rect x="448" y="406" width="1267.2" height="68" fill="url(#diagnostic-pattern-first-pat-grid)" />
        <rect x="448" y="406" width="1267.2" height="68" fill="url(#diagnostic-pattern-first-pat-sprocket)" />
      </g>
      <!-- Zero line and 0.5 s center alignment guide -->
      <line x1="448" y1="440" x2="1600" y2="440" stroke="var(--sk-pale-border)" stroke-width="2" />
      <line x1="1024" y1="406" x2="1024" y2="474" stroke="var(--sk-pale-border)" stroke-width="2" stroke-dasharray="5 5" />
      <!-- Waveform trace populated by scene.js -->
      <path id="diagnostic-pattern-first-trace-healthy" d="" fill="none" stroke="var(--sk-blue-deep)" stroke-width="2.2" stroke-linejoin="round" />
    </g>
    <rect x="448" y="406" width="1152" height="68" rx="4" fill="none" stroke="var(--sk-blue-line)" stroke-width="3.5" />

    <!-- Moving recording pen at right edge -->
    <g id="diagnostic-pattern-first-pen-healthy" transform="translate(1598 440)">
      <use href="#diagnostic-pattern-first-def-pen" />
    </g>

    </g>
    <!-- Feature arrows: RMS level, K level, CF level -->
    <g id="diagnostic-pattern-first-arrow-healthy-rms" transform="translate(1638 440)">
      <use href="#diagnostic-pattern-first-def-arrow-level" />
    </g>
    <g id="diagnostic-pattern-first-arrow-healthy-k" transform="translate(1723 440)">
      <use href="#diagnostic-pattern-first-def-arrow-level" />
    </g>
    <g id="diagnostic-pattern-first-arrow-healthy-cf" transform="translate(1784 440)">
      <use href="#diagnostic-pattern-first-def-arrow-level" />
    </g>
  </g>

  <!-- ==================== ROW 2: EARLY IMPACTS ==================== -->
  <g id="diagnostic-pattern-first-row-early" transform="translate(0 4)">
    <!-- Bearing at left end (cx=142, cy=516) with fixed outer-race notch at 6 o'clock -->
    <g id="diagnostic-pattern-first-bearing-early" transform="translate(142 516)">
      <use href="#diagnostic-pattern-first-def-outer-race" />
      <!-- Fixed notch at 6 o'clock in outer race -->
      <path id="diagnostic-pattern-first-notch" d="M -5 25 L 0 32.5 L 5 25 Z" fill="var(--sk-accent-soft)" stroke="var(--sk-accent)" stroke-width="3" stroke-linejoin="round" />
      <!-- Impact pulse marker shown when a ball crosses 6 o'clock -->
      <g id="diagnostic-pattern-first-impact-flash" opacity="0">
        <line x1="-11" y1="31" x2="-16" y2="35" stroke="var(--sk-accent)" stroke-width="3" stroke-linecap="round" />
        <line x1="0" y1="35" x2="0" y2="41" stroke="var(--sk-accent)" stroke-width="3" stroke-linecap="round" />
        <line x1="11" y1="31" x2="16" y2="35" stroke="var(--sk-accent)" stroke-width="3" stroke-linecap="round" />
      </g>
      <g id="diagnostic-pattern-first-cage-early">
        <use href="#diagnostic-pattern-first-def-cage-balls" />
      </g>
      <g id="diagnostic-pattern-first-shaft-early">
        <use href="#diagnostic-pattern-first-def-shaft" />
      </g>
    </g>

    <!-- Row label -->
    <text x="190" y="529" font-family="inherit" font-size="40" font-weight="650" fill="var(--sk-navy)">Early impacts</text>

    <g transform="matrix(0.921875 0 0 1.15 65 -77.4)">
    <!-- Chart paper strip -->
    <rect x="448" y="482" width="1152" height="68" rx="4" fill="var(--sk-card)" />
    <g clip-path="url(#diagnostic-pattern-first-clip-early)">
      <g id="diagnostic-pattern-first-paper-early">
        <rect x="448" y="482" width="1267.2" height="68" fill="url(#diagnostic-pattern-first-pat-grid)" />
        <rect x="448" y="482" width="1267.2" height="68" fill="url(#diagnostic-pattern-first-pat-sprocket)" />
      </g>
      <line x1="448" y1="516" x2="1600" y2="516" stroke="var(--sk-pale-border)" stroke-width="2" />
      <line x1="1024" y1="482" x2="1024" y2="550" stroke="var(--sk-pale-border)" stroke-width="2" stroke-dasharray="5 5" />
      <!-- Waveform trace + optional burst highlight populated by scene.js -->
      <path id="diagnostic-pattern-first-trace-early" d="" fill="none" stroke="var(--sk-blue-deep)" stroke-width="2.2" stroke-linejoin="round" />
      <path id="diagnostic-pattern-first-trace-early-accent" d="" fill="none" stroke="var(--sk-accent)" stroke-width="2.4" stroke-linejoin="round" opacity="0" />
    </g>
    <rect x="448" y="482" width="1152" height="68" rx="4" fill="none" stroke="var(--sk-blue-line)" stroke-width="3.5" />

    <!-- Moving recording pen at right edge -->
    <g id="diagnostic-pattern-first-pen-early" transform="translate(1598 516)">
      <use href="#diagnostic-pattern-first-def-pen" />
    </g>

    </g>
    <!-- Feature arrows: RMS modestly up, K up, CF up -->
    <g id="diagnostic-pattern-first-arrow-early-rms" transform="translate(1638 516)">
      <use href="#diagnostic-pattern-first-def-arrow-up-mild" />
    </g>
    <g id="diagnostic-pattern-first-arrow-early-k" transform="translate(1723 516)">
      <use href="#diagnostic-pattern-first-def-arrow-up-blue" />
    </g>
    <g id="diagnostic-pattern-first-arrow-early-cf" transform="translate(1784 516)">
      <use href="#diagnostic-pattern-first-def-arrow-up-blue" />
    </g>
  </g>

  <!-- ==================== ROW 3: ONE GLITCH ==================== -->
  <g id="diagnostic-pattern-first-row-glitch" transform="translate(0 16)">
    <!-- Unnotched bearing at left end (cx=142, cy=592) -->
    <g id="diagnostic-pattern-first-bearing-glitch" transform="translate(142 592)">
      <use href="#diagnostic-pattern-first-def-outer-race" />
      <g id="diagnostic-pattern-first-cage-glitch">
        <use href="#diagnostic-pattern-first-def-cage-balls" />
      </g>
      <g id="diagnostic-pattern-first-shaft-glitch">
        <use href="#diagnostic-pattern-first-def-shaft" />
      </g>
    </g>

    <!-- Row label -->
    <text x="190" y="605" font-family="inherit" font-size="40" font-weight="650" fill="var(--sk-navy)">One glitch</text>

    <g transform="matrix(0.921875 0 0 1.15 65 -88.8)">
    <!-- Chart paper strip -->
    <rect x="448" y="558" width="1152" height="68" rx="4" fill="var(--sk-card)" />
    <g clip-path="url(#diagnostic-pattern-first-clip-glitch)">
      <g id="diagnostic-pattern-first-paper-glitch">
        <rect x="448" y="558" width="1267.2" height="68" fill="url(#diagnostic-pattern-first-pat-grid)" />
        <rect x="448" y="558" width="1267.2" height="68" fill="url(#diagnostic-pattern-first-pat-sprocket)" />
      </g>
      <line x1="448" y1="592" x2="1600" y2="592" stroke="var(--sk-pale-border)" stroke-width="2" />
      <line x1="1024" y1="558" x2="1009" y2="648" stroke="var(--sk-pale-border)" stroke-width="2" stroke-dasharray="5 5" />
      <!-- Baseline healthy trace + single orange glitch spike populated by scene.js -->
      <path id="diagnostic-pattern-first-trace-glitch" d="" fill="none" stroke="var(--sk-blue-deep)" stroke-width="2.2" stroke-linejoin="round" />
      <path id="diagnostic-pattern-first-glitch-spike" d="" fill="none" stroke="var(--sk-accent)" stroke-width="4" stroke-linecap="round" />
      <circle id="diagnostic-pattern-first-glitch-dot" cx="1024" cy="562" r="5" fill="var(--sk-accent)" opacity="0" />
    </g>
    <rect x="448" y="558" width="1152" height="68" rx="4" fill="none" stroke="var(--sk-blue-line)" stroke-width="3.5" />

    <!-- Moving recording pen at right edge -->
    <g id="diagnostic-pattern-first-pen-glitch" transform="translate(1598 592)">
      <use href="#diagnostic-pattern-first-def-pen" />
    </g>

    </g>
    <!-- Feature arrows: RMS level, K up (orange), CF up (orange) -->
    <g id="diagnostic-pattern-first-arrow-glitch-rms" transform="translate(1638 592)">
      <use href="#diagnostic-pattern-first-def-arrow-level" />
    </g>
    <g id="diagnostic-pattern-first-arrow-glitch-k" transform="translate(1723 592)">
      <use href="#diagnostic-pattern-first-def-arrow-up-accent" />
    </g>
    <g id="diagnostic-pattern-first-arrow-glitch-cf" transform="translate(1784 592)">
      <use href="#diagnostic-pattern-first-def-arrow-up-accent" />
    </g>
  </g>

  <!-- ==================== ALIGNED AXIS & FEATURE FOOTER ==================== -->
  <g id="diagnostic-pattern-first-axis-footer">
    <!-- Small tick marks under bottom strip -->
    <line x1="478" y1="648" x2="478" y2="658" stroke="var(--sk-navy)" stroke-width="3" />
    <line x1="1009" y1="648" x2="1009" y2="658" stroke="var(--sk-navy)" stroke-width="3" />
    <line x1="1540" y1="648" x2="1540" y2="658" stroke="var(--sk-navy)" stroke-width="3" />

    <!-- Scale & unit label, time ticks, and feature column labels (all 40 px, >=22 px air below strips) -->
    <text x="108" y="698" font-family="inherit" font-size="40" font-weight="650" fill="var(--sk-navy)">±26 m/s²</text>
    <text x="478" y="698" text-anchor="middle" font-family="inherit" font-size="40" font-weight="650" fill="var(--sk-navy)">0</text>
    <text x="605" y="698" font-family="inherit" font-size="40" font-weight="650" fill="var(--sk-navy)">Window time (s)</text>
    <text x="1009" y="698" text-anchor="middle" font-family="inherit" font-size="40" font-weight="650" fill="var(--sk-navy)">0.5</text>
    <text x="1540" y="698" text-anchor="middle" font-family="inherit" font-size="40" font-weight="650" fill="var(--sk-navy)">1.0</text>

    <text x="1638" y="698" text-anchor="middle" font-family="inherit" font-size="40" font-weight="650" fill="var(--sk-navy)">RMS</text>
    <text x="1723" y="698" text-anchor="middle" font-family="inherit" font-size="40" font-weight="650" fill="var(--sk-navy)">K</text>
    <text x="1784" y="698" text-anchor="middle" font-family="inherit" font-size="40" font-weight="650" fill="var(--sk-navy)">CF</text>
  </g>
</svg>`;
