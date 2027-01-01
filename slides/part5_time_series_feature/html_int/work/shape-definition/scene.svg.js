const ART = `<svg id="shape-definition-svg" viewBox="0 236 1920 628" xmlns="http://www.w3.org/2000/svg">
  <defs>
    <clipPath id="shape-definition-plot-clip">
      <rect x="222" y="310" width="826" height="364" />
    </clipPath>
    <clipPath id="shape-definition-rms-clip">
      <rect x="1128" y="326" width="84" height="164" rx="2" />
    </clipPath>
    <clipPath id="shape-definition-mav-clip">
      <rect x="1308" y="326" width="84" height="164" rx="2" />
    </clipPath>
  </defs>
  <g transform="translate(0 29)">

  <!-- Soft flat ground shadows under apparatus -->
  <ellipse cx="635" cy="676" rx="400" ry="6" fill="var(--sk-pale-strong)" />
  <ellipse cx="1260" cy="522" rx="160" ry="6" fill="var(--sk-pale-strong)" />

  <!-- Plot backing & trailing 8-sample frame chamber -->
  <g id="shape-definition-plot-frame">
    <rect x="220" y="316" width="830" height="352" rx="10" fill="var(--sk-card)" stroke="var(--sk-pale-border)" stroke-width="3" />
    <!-- Subtle inner tone for upper positive half -->
    <rect x="222" y="318" width="826" height="174" fill="var(--sk-pale)" opacity="0.45" />
    <!-- Horizontal reference lines at +4, +2, -2, -4 -->
    <line x1="220" y1="324" x2="1050" y2="324" stroke="var(--sk-pale-border)" stroke-width="2" stroke-dasharray="8 8" />
    <line x1="220" y1="408" x2="1050" y2="408" stroke="var(--sk-pale-border)" stroke-width="2" stroke-dasharray="6 10" />
    <line x1="220" y1="576" x2="1050" y2="576" stroke="var(--sk-pale-border)" stroke-width="2" stroke-dasharray="6 10" />
    <line x1="220" y1="660" x2="1050" y2="660" stroke="var(--sk-pale-border)" stroke-width="2" stroke-dasharray="8 8" />

    <!-- Machined top and bottom frame caliper rails -->
    <path d="M220 316 H1050" fill="none" stroke="var(--sk-blue-line)" stroke-width="4" stroke-linecap="round" />
    <path d="M220 668 H1050" fill="none" stroke="var(--sk-blue-line)" stroke-width="4" stroke-linecap="round" />
    <!-- Corner mounting bolts -->
    <circle cx="236" cy="332" r="4" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="2" />
    <circle cx="1034" cy="332" r="4" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="2" />
    <circle cx="236" cy="652" r="4" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="2" />
    <circle cx="1034" cy="652" r="4" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="2" />

    <!-- Repeated 8-sample slot notches built in setup -->
    <g id="shape-definition-frame-ticks"></g>
  </g>

  <!-- Flow conduits connecting right edge of trace frame to gauge intakes -->
  <g id="shape-definition-conduits">
    <!-- Upper conduit to RMS gauge intake -->
    <path d="M1050 472 H1114 V498 H1124" fill="none" stroke="var(--sk-pale-border)" stroke-width="10" stroke-linecap="round" stroke-linejoin="round" />
    <path d="M1050 472 H1114 V498 H1124" fill="none" stroke="var(--sk-blue-line)" stroke-width="3" stroke-linecap="round" stroke-linejoin="round" />
    <!-- Lower conduit to MAV gauge intake -->
    <path d="M1050 512 H1278 V502 H1304" fill="none" stroke="var(--sk-pale-border)" stroke-width="10" stroke-linecap="round" stroke-linejoin="round" />
    <path d="M1050 512 H1278 V502 H1304" fill="none" stroke="var(--sk-blue-line)" stroke-width="3" stroke-linecap="round" stroke-linejoin="round" />
    <!-- Intake flange on trace right wall -->
    <rect x="1044" y="460" width="12" height="64" rx="4" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="3" />
  </g>

  <!-- Continuous zero-line datum & gauge base manifold (y = 492) -->
  <g id="shape-definition-zero-datum">
    <line x1="210" y1="492" x2="1424" y2="492" stroke="var(--sk-navy)" stroke-width="4.5" stroke-linecap="round" />
  </g>

  <!-- Y-axis, ticks and labels -->
  <g id="shape-definition-yaxis">
    <line x1="220" y1="312" x2="220" y2="672" stroke="var(--sk-navy)" stroke-width="4.5" stroke-linecap="round" />
    <!-- Major ticks (+4, 0, -4) -->
    <line x1="208" y1="324" x2="220" y2="324" stroke="var(--sk-navy)" stroke-width="4" stroke-linecap="round" />
    <line x1="208" y1="492" x2="220" y2="492" stroke="var(--sk-navy)" stroke-width="4" stroke-linecap="round" />
    <line x1="208" y1="660" x2="220" y2="660" stroke="var(--sk-navy)" stroke-width="4" stroke-linecap="round" />
    <!-- Minor ticks (+2, -2) -->
    <line x1="212" y1="408" x2="220" y2="408" stroke="var(--sk-blue-line)" stroke-width="3" stroke-linecap="round" />
    <line x1="212" y1="576" x2="220" y2="576" stroke="var(--sk-blue-line)" stroke-width="3" stroke-linecap="round" />

    <!-- Tick numbers (40 px) and unit -->
    <text x="196" y="338" text-anchor="end" font-family="inherit" font-weight="650" font-size="40" fill="var(--sk-navy)">+4</text>
    <text x="196" y="422" text-anchor="end" font-family="inherit" font-weight="650" font-size="40" fill="var(--sk-blue-line)">m/s²</text>
    <text x="196" y="506" text-anchor="end" font-family="inherit" font-weight="650" font-size="40" fill="var(--sk-navy)">0</text>
    <text x="196" y="674" text-anchor="end" font-family="inherit" font-weight="650" font-size="40" fill="var(--sk-navy)">−4</text>
  </g>

  <!-- Dynamic stems & dots for Signal B (built in setup, animated in draw) -->
  <g id="shape-definition-stems" clip-path="url(#shape-definition-plot-clip)"></g>

  <!-- Animated flow droplets from stems into gauges (built in setup) -->
  <g id="shape-definition-flow-rms"></g>
  <g id="shape-definition-flow-mav"></g>

  <!-- Horizontal Level Guide Rulers (at rest: RMS = 2.00 -> y=408, MAV = 1.00 -> y=450) -->
  <g id="shape-definition-guide-rms" transform="translate(0 0)">
    <line x1="224" y1="408" x2="1122" y2="408" stroke="var(--sk-blue-mid)" stroke-width="3.5" stroke-dasharray="12 8" stroke-linecap="round" />
    <!-- Left ruler index pointer -->
    <polygon points="220,408 236,400 236,416" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="2" stroke-linejoin="round" />
    <!-- Right gauge collar pointer -->
    <polygon points="1124,408 1108,400 1108,416" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="2" stroke-linejoin="round" />
  </g>

  <g id="shape-definition-guide-mav" transform="translate(0 0)">
    <line x1="224" y1="450" x2="1302" y2="450" stroke="var(--sk-blue-band)" stroke-width="3.5" stroke-dasharray="6 8" stroke-linecap="round" />
    <!-- Left ruler index pointer -->
    <polygon points="220,450 236,442 236,458" fill="var(--sk-pale-border)" stroke="var(--sk-navy)" stroke-width="2" stroke-linejoin="round" />
    <!-- Right gauge collar pointer -->
    <polygon points="1304,450 1288,442 1288,458" fill="var(--sk-pale-border)" stroke="var(--sk-navy)" stroke-width="2" stroke-linejoin="round" />
  </g>

  <!-- RMS Column Gauge (centered at x = 1170, standing on zero line y = 492) -->
  <g id="shape-definition-gauge-rms">
    <!-- Glass cylinder backing -->
    <rect x="1126" y="324" width="88" height="168" rx="4" fill="var(--sk-card)" />
    <rect x="1128" y="326" width="18" height="164" fill="var(--sk-pale)" />
    <!-- Clipped liquid column (at rest: 2.00 -> y = 408 to 492, height = 84) -->
    <g clip-path="url(#shape-definition-rms-clip)">
      <g id="shape-definition-rms-liquid">
        <rect id="shape-definition-rms-rect" x="1126" y="408" width="88" height="86" fill="var(--sk-blue-mid)" />
        <rect x="1128" y="408" width="16" height="86" fill="var(--sk-blue-line)" opacity="0.55" />
        <path id="shape-definition-rms-wave" d="M1126 408 Q1148 403 1170 408 T1214 408" fill="none" stroke="var(--sk-navy)" stroke-width="3" />
      </g>
    </g>
    <!-- Glass tube graduation ticks (1, 2, 3, 4) -->
    <line x1="1196" y1="450" x2="1212" y2="450" stroke="var(--sk-navy)" stroke-width="2.5" stroke-linecap="round" />
    <line x1="1190" y1="408" x2="1212" y2="408" stroke="var(--sk-navy)" stroke-width="3" stroke-linecap="round" />
    <line x1="1196" y1="366" x2="1212" y2="366" stroke="var(--sk-navy)" stroke-width="2.5" stroke-linecap="round" />
    <!-- Outer glass tube frame -->
    <rect x="1126" y="324" width="88" height="168" rx="4" fill="none" stroke="var(--sk-navy)" stroke-width="4" stroke-linejoin="round" />
    <!-- Top breather cap -->
    <rect x="1118" y="314" width="104" height="12" rx="4" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="3.5" stroke-linejoin="round" />
    <rect x="1160" y="308" width="20" height="6" rx="2" fill="var(--sk-pale-border)" stroke="var(--sk-navy)" stroke-width="2.5" />
    <!-- Base flange sitting on zero line -->
    <rect x="1114" y="492" width="112" height="22" rx="5" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="4" stroke-linejoin="round" />
    <circle cx="1126" cy="503" r="3.5" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2" />
    <circle cx="1214" cy="503" r="3.5" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2" />

    <!-- Label & live value -->
    <text x="1170" y="568" text-anchor="middle" font-family="inherit" font-weight="650" font-size="40" fill="var(--sk-navy)">RMS</text>
    <text id="shape-definition-rms-val" x="1170" y="638" text-anchor="middle" font-family="inherit" font-weight="650" font-size="56" fill="var(--sk-navy)">–</text>
  </g>

  <!-- MAV Column Gauge (centered at x = 1350, standing on zero line y = 492) -->
  <g id="shape-definition-gauge-mav">
    <!-- Glass cylinder backing -->
    <rect x="1306" y="324" width="88" height="168" rx="4" fill="var(--sk-card)" />
    <rect x="1308" y="326" width="18" height="164" fill="var(--sk-pale)" />
    <!-- Clipped liquid column (at rest: 1.00 -> y = 450 to 492, height = 42) -->
    <g clip-path="url(#shape-definition-mav-clip)">
      <g id="shape-definition-mav-liquid">
        <rect id="shape-definition-mav-rect" x="1306" y="450" width="88" height="44" fill="var(--sk-pale-border)" />
        <rect x="1308" y="450" width="16" height="44" fill="var(--sk-pale-strong)" opacity="0.7" />
        <path id="shape-definition-mav-wave" d="M1306 450 Q1328 446 1350 450 T1394 450" fill="none" stroke="var(--sk-navy)" stroke-width="3" />
      </g>
    </g>
    <!-- Glass tube graduation ticks (1, 2, 3, 4) -->
    <line x1="1376" y1="450" x2="1392" y2="450" stroke="var(--sk-navy)" stroke-width="2.5" stroke-linecap="round" />
    <line x1="1370" y1="408" x2="1392" y2="408" stroke="var(--sk-navy)" stroke-width="3" stroke-linecap="round" />
    <line x1="1376" y1="366" x2="1392" y2="366" stroke="var(--sk-navy)" stroke-width="2.5" stroke-linecap="round" />
    <!-- Outer glass tube frame -->
    <rect x="1306" y="324" width="88" height="168" rx="4" fill="none" stroke="var(--sk-navy)" stroke-width="4" stroke-linejoin="round" />
    <!-- Top breather cap -->
    <rect x="1298" y="314" width="104" height="12" rx="4" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="3.5" stroke-linejoin="round" />
    <rect x="1340" y="308" width="20" height="6" rx="2" fill="var(--sk-pale-border)" stroke="var(--sk-navy)" stroke-width="2.5" />
    <!-- Base flange sitting on zero line -->
    <rect x="1294" y="492" width="112" height="22" rx="5" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="4" stroke-linejoin="round" />
    <circle cx="1306" cy="503" r="3.5" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2" />
    <circle cx="1394" cy="503" r="3.5" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2" />

    <!-- Label & live value -->
    <text x="1350" y="568" text-anchor="middle" font-family="inherit" font-weight="650" font-size="40" fill="var(--sk-navy)">MAV</text>
    <text id="shape-definition-mav-val" x="1350" y="638" text-anchor="middle" font-family="inherit" font-weight="650" font-size="56" fill="var(--sk-navy)">–</text>
  </g>

  <!-- Orange height-difference caliper between RMS (408) and MAV (450), highlighted in Step 3 -->
  <g id="shape-definition-diff-bracket" opacity="0">
    <path d="M1236 408 H1260 V450 H1236" fill="none" stroke="var(--sk-accent)" stroke-width="4" stroke-linecap="round" stroke-linejoin="round" />
    <line x1="1260" y1="429" x2="1276" y2="429" stroke="var(--sk-accent)" stroke-width="4" stroke-linecap="round" />
  </g>

  <!-- Fraction & Quotient Stage (x = 1476 to x = 1800, centered on y = 492) -->
  <g id="shape-definition-frac-group">
    <!-- Subtle guide tracks from gauges into fraction -->
    <path id="shape-definition-track-num" d="M1214 408 H1490" fill="none" stroke="var(--sk-pale-border)" stroke-width="2.5" stroke-dasharray="6 8" opacity="0.7" />
    <path id="shape-definition-track-den" d="M1394 472 H1444 V530 H1490" fill="none" stroke="var(--sk-pale-border)" stroke-width="2.5" stroke-dasharray="6 8" opacity="0.7" />

    <!-- Numerator column (RMS liquid block in stacked rest position: height 84, y = 392..476) -->
    <g id="shape-definition-frac-num" transform="translate(0 0)">
      <rect id="shape-definition-frac-num-rect" x="1496" y="392" width="88" height="84" rx="4" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="3.5" stroke-linejoin="round" />
      <rect x="1498" y="394" width="16" height="80" fill="var(--sk-blue-line)" opacity="0.55" />
      <!-- Midline showing 2x unit height -->
      <line x1="1502" y1="434" x2="1578" y2="434" stroke="var(--sk-card)" stroke-width="2.5" stroke-dasharray="6 6" opacity="0.85" />
      <path id="shape-definition-frac-num-wave" d="M1496 396 Q1518 391 1540 396 T1584 396" fill="none" stroke="var(--sk-navy)" stroke-width="2.5" />
    </g>

    <!-- Fraction bar aligned with zero line (y = 492) -->
    <line id="shape-definition-frac-bar" x1="1476" y1="492" x2="1604" y2="492" stroke="var(--sk-navy)" stroke-width="6" stroke-linecap="round" />

    <!-- Denominator column (MAV liquid block in stacked rest position: height 42, y = 508..550) -->
    <g id="shape-definition-frac-den" transform="translate(0 0)">
      <rect id="shape-definition-frac-den-rect" x="1496" y="508" width="88" height="42" rx="4" fill="var(--sk-pale-border)" stroke="var(--sk-navy)" stroke-width="3.5" stroke-linejoin="round" />
      <rect x="1498" y="510" width="16" height="38" fill="var(--sk-pale-strong)" opacity="0.7" />
      <path id="shape-definition-frac-den-wave" d="M1496 512 Q1518 508 1540 512 T1584 512" fill="none" stroke="var(--sk-navy)" stroke-width="2.5" />
    </g>

    <!-- Equals sign & live Quotient (large 64 px, starts as "–" until calculated) -->
    <text id="shape-definition-eq" x="1634" y="511" text-anchor="middle" font-family="inherit" font-weight="650" font-size="56" fill="var(--sk-navy)">=</text>
    <text id="shape-definition-quotient" x="1668" y="514" text-anchor="start" font-family="inherit" font-weight="650" font-size="64" fill="var(--sk-accent)">–</text>
  </g>
  </g>
</svg>`;
