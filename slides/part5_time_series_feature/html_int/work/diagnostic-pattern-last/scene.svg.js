const ART = `<svg viewBox="0 236 1920 628" width="1920" height="628" xmlns="http://www.w3.org/2000/svg">
  <defs>
    <clipPath id="diagnostic-pattern-last-clip-strong">
      <rect x="200" y="402" width="580" height="80"/>
    </clipPath>
    <clipPath id="diagnostic-pattern-last-clip-clipped">
      <rect x="200" y="502" width="580" height="80"/>
    </clipPath>
    <clipPath id="diagnostic-pattern-last-clip-early">
      <rect x="1144" y="402" width="580" height="80"/>
    </clipPath>
    <clipPath id="diagnostic-pattern-last-clip-late">
      <rect x="1144" y="502" width="580" height="80"/>
    </clipPath>
  </defs>

  <g transform="matrix(1 0 0 0.84 0 98)">
  <!-- ==================== CENTER: MATCHED AXES CONNECTOR ==================== -->
  <g id="diagnostic-pattern-last-matched-axes">
    <path d="M 792 424 L 824 424" fill="none" stroke="var(--sk-blue-line)" stroke-width="3" stroke-linecap="round"/>
    <path d="M 800 416 L 792 424 L 800 432" fill="none" stroke="var(--sk-blue-line)" stroke-width="3" stroke-linecap="round" stroke-linejoin="round"/>
    <path id="diagnostic-pattern-last-right-axis-link" d="M 1100 424 L 1132 424 M 1124 416 L 1132 424 L 1124 432"
      fill="none" stroke="var(--sk-blue-line)" stroke-width="3" stroke-linecap="round" opacity="0"/>
    <text x="962" y="436" text-anchor="middle" font-family="inherit" font-size="40" font-weight="650" fill="var(--sk-navy)" transform="translate(0 -83.048) scale(1 1.190476)">Matched axes</text>
    <text x="962" y="484" text-anchor="middle" font-family="inherit" font-size="40" font-weight="650" fill="var(--sk-navy)" transform="translate(0 -92.190) scale(1 1.190476)">m/s²</text>
  </g>

  <!-- ==================== SENSOR CABLES FROM BEARINGS TO SCOPES ==================== -->
  <g id="diagnostic-pattern-last-cables" fill="none" stroke="var(--sk-blue-line)" stroke-width="3" stroke-linecap="round" stroke-linejoin="round">
    <!-- Left bearing notch pickup to left scopes right edge (newest sample cursor) -->
    <path d="M 848 528 L 848 492 L 780 492"/>
    <path d="M 780 442 L 792 442 L 792 542 L 780 542" stroke="var(--sk-pale-border)" stroke-width="2.5"/>
    <!-- Right bearing rough-track pickup to right scopes -->
    <path id="diagnostic-pattern-last-right-cable" d="M 1076 528 L 1076 492 L 1144 492" opacity="0"/>
  </g>
  <g id="diagnostic-pattern-last-left-feed-pulse">
    <circle cx="848" cy="528" r="6" fill="var(--sk-accent)" stroke="var(--sk-navy)" stroke-width="2" opacity="0"/>
  </g>
  <g id="diagnostic-pattern-last-right-feed-pulse">
    <circle cx="1076" cy="528" r="6" fill="var(--sk-accent)" stroke="var(--sk-navy)" stroke-width="2" opacity="0"/>
  </g>

  <!-- ==================== LEFT PAIR: CLIPPED VERSUS TRUE (±40 m/s²) ==================== -->
  <g id="diagnostic-pattern-last-left-pair">
    <text x="200" y="376" font-family="inherit" font-size="40" font-weight="650" fill="var(--sk-navy)" transform="translate(0 -71.619) scale(1 1.190476)">Clipped versus true</text>

    <!-- Top Scope: Signals.strong (±40) -->
    <rect x="200" y="402" width="580" height="80" rx="6" fill="var(--sk-card)" stroke="var(--sk-blue-line)" stroke-width="3"/>
    <line x1="200" y1="442" x2="780" y2="442" stroke="var(--sk-pale-border)" stroke-width="2"/>
    <!-- Left Y-axis & ticks (top) -->
    <line x1="200" y1="402" x2="200" y2="482" stroke="var(--sk-navy)" stroke-width="4"/>
    <path d="M 190 402 L 200 402 M 192 442 L 200 442 M 190 482 L 200 482" stroke="var(--sk-navy)" stroke-width="3"/>
    <text x="182" y="428" text-anchor="end" font-family="inherit" font-size="40" font-weight="650" fill="var(--sk-navy)" transform="translate(0 -81.524) scale(1 1.190476)">40</text>
    <text x="182" y="480" text-anchor="end" font-family="inherit" font-size="40" font-weight="650" fill="var(--sk-navy)" transform="translate(0 -91.429) scale(1 1.190476)">−40</text>

    <!-- Bottom Scope: Signals.clipped (±40 scale, clipped at ±6) -->
    <rect x="200" y="502" width="580" height="80" rx="6" fill="var(--sk-card)" stroke="var(--sk-blue-line)" stroke-width="3"/>
    <rect x="200" y="536" width="580" height="12" fill="var(--sk-accent-soft)"/>
    <line x1="200" y1="542" x2="780" y2="542" stroke="var(--sk-pale-border)" stroke-width="2"/>
    <!-- Left Y-axis & ticks (bottom) -->
    <line x1="200" y1="502" x2="200" y2="582" stroke="var(--sk-navy)" stroke-width="4"/>
    <path d="M 190 502 L 200 502 M 192 542 L 200 542 M 190 582 L 200 582" stroke="var(--sk-navy)" stroke-width="3"/>
    <text x="182" y="530" text-anchor="end" font-family="inherit" font-size="40" font-weight="650" fill="var(--sk-navy)" transform="translate(0 -100.952) scale(1 1.190476)">40</text>
    <text x="182" y="582" text-anchor="end" font-family="inherit" font-size="40" font-weight="650" fill="var(--sk-navy)" transform="translate(0 -110.857) scale(1 1.190476)">−40</text>

    <!-- Clip rails at ±6 (y = 542 ± 6) -->
    <g id="diagnostic-pattern-last-clip-rails">
      <line x1="200" y1="536" x2="780" y2="536" stroke="var(--sk-accent)" stroke-width="3" stroke-dasharray="10 6"/>
      <line x1="200" y1="548" x2="780" y2="548" stroke="var(--sk-accent)" stroke-width="3" stroke-dasharray="10 6"/>
      <path d="M 365 548 V 602 H 354" fill="none" stroke="var(--sk-accent)" stroke-width="2.5" stroke-linecap="round"/>
      <text x="292" y="612" font-family="inherit" font-size="40" font-weight="650" fill="var(--sk-accent)" transform="translate(0 -116.571) scale(1 1.190476)">±6</text>
    </g>

    <!-- Dynamic dashed peak connectors between strong and clipped (populated by scene.js) -->
    <g id="diagnostic-pattern-last-peak-links"></g>

    <!-- Data traces (populated by scene.js from Signals.strong and Signals.clipped) -->
    <g clip-path="url(#diagnostic-pattern-last-clip-strong)">
      <path id="diagnostic-pattern-last-trace-strong" d="" fill="none" stroke="var(--sk-blue-deep)" stroke-width="2.5" stroke-linejoin="round"/>
    </g>
    <g clip-path="url(#diagnostic-pattern-last-clip-clipped)">
      <path id="diagnostic-pattern-last-trace-clipped" d="" fill="none" stroke="var(--sk-accent)" stroke-width="2.5" stroke-linejoin="round"/>
    </g>

    <!-- Newest sample cursor at right edge (x = 780) -->
    <g id="diagnostic-pattern-last-left-cursor">
      <line x1="780" y1="402" x2="780" y2="582" stroke="var(--sk-navy)" stroke-width="3"/>
      <circle id="diagnostic-pattern-last-dot-strong" cx="780" cy="442" r="5.5" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="2"/>
      <circle id="diagnostic-pattern-last-dot-clipped" cx="780" cy="542" r="5.5" fill="var(--sk-accent)" stroke="var(--sk-navy)" stroke-width="2"/>
    </g>

    <!-- Left Footer: Pointer Balance for K and CF -->
    <g id="diagnostic-pattern-last-left-balance">
      <text x="112" y="660" font-family="inherit" font-size="40" font-weight="650" fill="var(--sk-navy)" transform="translate(0 -125.714) scale(1 1.190476)">K</text>
      <text id="diagnostic-pattern-last-left-k-val" x="168" y="664" font-family="inherit" font-size="56" font-weight="650" fill="var(--sk-navy)" transform="translate(0 -126.476) scale(1 1.190476)">–</text>

      <!-- Balance stand & calibrated arc -->
      <ellipse cx="445" cy="683" rx="64" ry="4" fill="var(--sk-pale-strong)"/>
      <path d="M 405 628 A 48 48 0 0 1 485 628" fill="none" stroke="var(--sk-pale-border)" stroke-width="3" stroke-linecap="round"/>
      <line x1="445" y1="610" x2="445" y2="620" stroke="var(--sk-navy)" stroke-width="3" stroke-linecap="round"/>
      <line x1="418" y1="618" x2="423" y2="626" stroke="var(--sk-blue-line)" stroke-width="2.5" stroke-linecap="round"/>
      <line x1="472" y1="618" x2="467" y2="626" stroke="var(--sk-blue-line)" stroke-width="2.5" stroke-linecap="round"/>
      <!-- Moving beam + pointer (pivot at 445, 664) -->
      <g id="diagnostic-pattern-last-left-balance-beam" transform="translate(445 664)">
        <line x1="-82" y1="0" x2="82" y2="0" stroke="var(--sk-navy)" stroke-width="5" stroke-linecap="round"/>
        <!-- Left & right balance pans -->
        <path d="M -82 0 L -94 14 L -70 14 Z" fill="var(--sk-pale)" stroke="var(--sk-blue-line)" stroke-width="2.5" stroke-linejoin="round"/>
        <path d="M 82 0 L 70 14 L 94 14 Z" fill="var(--sk-accent-soft)" stroke="var(--sk-accent)" stroke-width="2.5" stroke-linejoin="round"/>
        <!-- Pointer needle -->
        <polygon points="0,-52 -5,-4 5,-4" fill="var(--sk-accent)" stroke="var(--sk-navy)" stroke-width="2" stroke-linejoin="round"/>
        <circle cx="0" cy="0" r="7" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="3"/>
      </g>
      <!-- Fulcrum base -->
      <polygon points="445,664 429,682 461,682" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="3.5" stroke-linejoin="round"/>

      <text x="560" y="660" font-family="inherit" font-size="40" font-weight="650" fill="var(--sk-navy)" transform="translate(0 -125.714) scale(1 1.190476)">CF</text>
      <text id="diagnostic-pattern-last-left-cf-val" x="628" y="664" font-family="inherit" font-size="56" font-weight="650" fill="var(--sk-navy)" transform="translate(0 -126.476) scale(1 1.190476)">–</text>
    </g>
  </g>

  <!-- ==================== RIGHT PAIR: LATE VERSUS EARLY (±26 m/s²) ==================== -->
  <g id="diagnostic-pattern-last-right-pair" opacity="0">
    <text x="1724" y="376" text-anchor="end" font-family="inherit" font-size="40" font-weight="650" fill="var(--sk-navy)" transform="translate(0 -71.619) scale(1 1.190476)">Late versus early</text>

    <!-- Top Scope: Signals.early (±26) -->
    <rect x="1144" y="402" width="580" height="80" rx="6" fill="var(--sk-card)" stroke="var(--sk-blue-line)" stroke-width="3"/>
    <line x1="1144" y1="442" x2="1724" y2="442" stroke="var(--sk-pale-border)" stroke-width="2"/>
    <!-- Right Y-axis & ticks (top) -->
    <line x1="1724" y1="402" x2="1724" y2="482" stroke="var(--sk-navy)" stroke-width="4"/>
    <path d="M 1724 402 L 1734 402 M 1724 442 L 1732 442 M 1724 482 L 1734 482" stroke="var(--sk-navy)" stroke-width="3"/>
    <text x="1810" y="428" text-anchor="end" font-family="inherit" font-size="40" font-weight="650" fill="var(--sk-navy)" transform="translate(0 -81.524) scale(1 1.190476)">26</text>
    <text x="1810" y="480" text-anchor="end" font-family="inherit" font-size="40" font-weight="650" fill="var(--sk-navy)" transform="translate(0 -91.429) scale(1 1.190476)">−26</text>

    <!-- Bottom Scope: Signals.late (±26) -->
    <rect x="1144" y="502" width="580" height="80" rx="6" fill="var(--sk-card)" stroke="var(--sk-blue-line)" stroke-width="3"/>
    <line x1="1144" y1="542" x2="1724" y2="542" stroke="var(--sk-pale-border)" stroke-width="2"/>
    <!-- Right Y-axis & ticks (bottom) -->
    <line x1="1724" y1="502" x2="1724" y2="582" stroke="var(--sk-navy)" stroke-width="4"/>
    <path d="M 1724 502 L 1734 502 M 1724 542 L 1732 542 M 1724 582 L 1734 582" stroke="var(--sk-navy)" stroke-width="3"/>
    <text x="1810" y="530" text-anchor="end" font-family="inherit" font-size="40" font-weight="650" fill="var(--sk-navy)" transform="translate(0 -100.952) scale(1 1.190476)">26</text>
    <text x="1810" y="582" text-anchor="end" font-family="inherit" font-size="40" font-weight="650" fill="var(--sk-navy)" transform="translate(0 -110.857) scale(1 1.190476)">−26</text>

    <!-- Data traces (populated by scene.js from Signals.early and Signals.late) -->
    <g clip-path="url(#diagnostic-pattern-last-clip-early)">
      <path id="diagnostic-pattern-last-trace-early" d="" fill="none" stroke="var(--sk-blue-deep)" stroke-width="2.5" stroke-linejoin="round"/>
    </g>
    <g clip-path="url(#diagnostic-pattern-last-clip-late)">
      <path id="diagnostic-pattern-last-trace-late" d="" fill="none" stroke="var(--sk-blue-mid)" stroke-width="2.5" stroke-linejoin="round"/>
    </g>

    <!-- Newest sample cursor at right edge (x = 1724) -->
    <g id="diagnostic-pattern-last-right-cursor">
      <line x1="1724" y1="402" x2="1724" y2="582" stroke="var(--sk-navy)" stroke-width="3"/>
      <circle id="diagnostic-pattern-last-dot-early" cx="1724" cy="442" r="5.5" fill="var(--sk-blue-deep)" stroke="var(--sk-navy)" stroke-width="2"/>
      <circle id="diagnostic-pattern-last-dot-late" cx="1724" cy="542" r="5.5" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="2"/>
    </g>

    <!-- Right Footer: Pointer Balance for K and CF + RMS Up-Arrow -->
    <g id="diagnostic-pattern-last-right-balance">
      <text x="1144" y="660" font-family="inherit" font-size="40" font-weight="650" fill="var(--sk-navy)" transform="translate(0 -125.714) scale(1 1.190476)">K</text>
      <text id="diagnostic-pattern-last-right-k-val" x="1186" y="664" font-family="inherit" font-size="56" font-weight="650" fill="var(--sk-navy)" transform="translate(0 -130.857) scale(1 1.190476)">–</text>

      <!-- Balance stand & calibrated arc -->
      <ellipse cx="1358" cy="683" rx="54" ry="4" fill="var(--sk-pale-strong)"/>
      <path d="M 1322 628 A 44 44 0 0 1 1394 628" fill="none" stroke="var(--sk-pale-border)" stroke-width="3" stroke-linecap="round"/>
      <line x1="1358" y1="612" x2="1358" y2="622" stroke="var(--sk-navy)" stroke-width="3" stroke-linecap="round"/>
      <line x1="1334" y1="620" x2="1339" y2="627" stroke="var(--sk-blue-line)" stroke-width="2.5" stroke-linecap="round"/>
      <line x1="1382" y1="620" x2="1377" y2="627" stroke="var(--sk-blue-line)" stroke-width="2.5" stroke-linecap="round"/>
      <!-- Moving beam + pointer (pivot at 1358, 664) -->
      <g id="diagnostic-pattern-last-right-balance-beam" transform="translate(1358 664)">
        <line x1="-64" y1="0" x2="64" y2="0" stroke="var(--sk-navy)" stroke-width="5" stroke-linecap="round"/>
        <path d="M -64 0 L -75 13 L -53 13 Z" fill="var(--sk-pale)" stroke="var(--sk-blue-line)" stroke-width="2.5" stroke-linejoin="round"/>
        <path d="M 64 0 L 53 13 L 75 13 Z" fill="var(--sk-accent-soft)" stroke="var(--sk-accent)" stroke-width="2.5" stroke-linejoin="round"/>
        <polygon points="0,-50 -5,-4 5,-4" fill="var(--sk-accent)" stroke="var(--sk-navy)" stroke-width="2" stroke-linejoin="round"/>
        <circle cx="0" cy="0" r="6.5" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="3"/>
      </g>
      <!-- Fulcrum base -->
      <polygon points="1358,664 1343,682 1373,682" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="3.5" stroke-linejoin="round"/>

      <text x="1434" y="660" font-family="inherit" font-size="40" font-weight="650" fill="var(--sk-navy)" transform="translate(0 -125.714) scale(1 1.190476)">CF</text>
      <text id="diagnostic-pattern-last-right-cf-val" x="1509" y="664" font-family="inherit" font-size="56" font-weight="650" fill="var(--sk-navy)" transform="translate(0 -126.476) scale(1 1.190476)">–</text>

      <!-- RMS Upward Arrow (only in right pair) -->
      <g id="diagnostic-pattern-last-right-rms-arrow" transform="translate(1787 642)">
        <polygon points="0,-38 -18,-10 -8,-10 -8,34 8,34 8,-10 18,-10" fill="var(--sk-accent)" stroke="var(--sk-navy)" stroke-width="3" stroke-linejoin="round"/>
      </g>
      <text x="1672" y="622" font-family="inherit" font-size="40" font-weight="650" fill="var(--sk-navy)" transform="translate(0 -118.476) scale(1 1.190476)">RMS</text>
      <text id="diagnostic-pattern-last-right-rms-val" x="1672" y="698" font-family="inherit" font-size="56" font-weight="650" fill="var(--sk-navy)" transform="translate(0 -132.952) scale(1 1.190476)">–</text>
    </g>
  </g>

  <!-- ==================== TWO DETAILED BEARINGS (BOTTOM CENTER) ==================== -->

  <!-- Left Bearing: Fixed outer race with sharp NOTCH, 8 balls in cage, shaft with keyway -->
  <g id="diagnostic-pattern-last-bearing-left" transform="translate(870 602) scale(0.86 1.0238)">
    <ellipse cx="0" cy="80" rx="62" ry="6" fill="var(--sk-pale-strong)"/>
    <!-- Fixed mounting feet with bolts -->
    <path d="M -72 44 L -80 68 L -50 74 L -40 58 Z M 72 44 L 80 68 L 50 74 L 40 58 Z" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="3.5" stroke-linejoin="round"/>
    <circle cx="-63" cy="61" r="5" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2.2"/>
    <circle cx="63" cy="61" r="5" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2.2"/>
    <!-- Sensor pickup block on outer race -->
    <rect x="-32" y="-82" width="18" height="12" rx="2" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="2.5"/>

    <!-- Fixed Outer Race -->
    <circle cx="0" cy="0" r="76" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="4.5"/>
    <circle cx="0" cy="0" r="58" fill="var(--sk-card)" stroke="var(--sk-blue-line)" stroke-width="3"/>

    <!-- Sharp Notch (spall) on top of fixed outer raceway -->
    <path d="M -11 -57 L -5 -68 L 1 -63 L 7 -69 L 11 -57 Z" fill="var(--sk-accent-soft)" stroke="var(--sk-accent)" stroke-width="3.5" stroke-linejoin="round"/>
    <g id="diagnostic-pattern-last-notch-flash" opacity="0">
      <path d="M -16 -52 L -24 -64 M 0 -48 L 0 -64 M 16 -52 L 24 -64" stroke="var(--sk-accent)" stroke-width="3.5" stroke-linecap="round"/>
    </g>

    <!-- Rotating Cage + 8 Steel Balls (0.42x shaft speed) -->
    <g id="diagnostic-pattern-last-bearing-left-cage">
      <circle cx="0" cy="0" r="46" fill="none" stroke="var(--sk-blue-band)" stroke-width="5"/>
      <!-- 8 Cage rivets -->
      <circle cx="42.5" cy="17.6" r="2.6" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="1.8"/>
      <circle cx="17.6" cy="42.5" r="2.6" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="1.8"/>
      <circle cx="-17.6" cy="42.5" r="2.6" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="1.8"/>
      <circle cx="-42.5" cy="17.6" r="2.6" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="1.8"/>
      <circle cx="-42.5" cy="-17.6" r="2.6" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="1.8"/>
      <circle cx="-17.6" cy="-42.5" r="2.6" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="1.8"/>
      <circle cx="17.6" cy="-42.5" r="2.6" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="1.8"/>
      <circle cx="42.5" cy="-17.6" r="2.6" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="1.8"/>
      <!-- 8 Steel Balls -->
      <g fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="3">
        <circle cx="46" cy="0" r="11"/>
        <circle cx="32.5" cy="32.5" r="11"/>
        <circle cx="0" cy="46" r="11"/>
        <circle cx="-32.5" cy="32.5" r="11"/>
        <circle cx="-46" cy="0" r="11"/>
        <circle cx="-32.5" cy="-32.5" r="11"/>
        <circle cx="0" cy="-46" r="11"/>
        <circle cx="32.5" cy="-32.5" r="11"/>
      </g>
      <g fill="var(--sk-card)">
        <circle cx="43" cy="-3" r="3"/>
        <circle cx="29.5" cy="29.5" r="3"/>
        <circle cx="-3" cy="43" r="3"/>
        <circle cx="-35.5" cy="29.5" r="3"/>
        <circle cx="-49" cy="-3" r="3"/>
        <circle cx="-35.5" cy="-35.5" r="3"/>
        <circle cx="-3" cy="-49" r="3"/>
        <circle cx="29.5" cy="-35.5" r="3"/>
      </g>
    </g>

    <!-- Rotating Inner Race + Shaft with Keyway (1 rev / 2 s clockwise) -->
    <g id="diagnostic-pattern-last-bearing-left-shaft">
      <circle cx="0" cy="0" r="34" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="3.5"/>
      <circle cx="0" cy="0" r="22" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="3.5"/>
      <!-- Keyway & steel key -->
      <rect x="-5" y="-27" width="10" height="10" rx="1.5" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2.5"/>
      <!-- Shaft rotation reference mark -->
      <line x1="0" y1="-12" x2="0" y2="12" stroke="var(--sk-pale)" stroke-width="2.5" stroke-linecap="round"/>
      <line x1="-12" y1="0" x2="12" y2="0" stroke="var(--sk-pale)" stroke-width="2.5" stroke-linecap="round"/>
    </g>
  </g>

  <!-- Right Bearing: Fixed outer race with BROAD ROUGH TRACK, 8 balls in cage, shaft with keyway -->
  <g id="diagnostic-pattern-last-bearing-right" opacity="0" transform="translate(1054 602) scale(0.86 1.0238)">
    <ellipse cx="0" cy="80" rx="62" ry="6" fill="var(--sk-pale-strong)"/>
    <!-- Fixed mounting feet with bolts -->
    <path d="M -72 44 L -80 68 L -50 74 L -40 58 Z M 72 44 L 80 68 L 50 74 L 40 58 Z" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="3.5" stroke-linejoin="round"/>
    <circle cx="-63" cy="61" r="5" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2.2"/>
    <circle cx="63" cy="61" r="5" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2.2"/>
    <!-- Sensor pickup block on outer race -->
    <rect x="14" y="-82" width="18" height="12" rx="2" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="2.5"/>

    <!-- Fixed Outer Race -->
    <circle cx="0" cy="0" r="76" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="4.5"/>
    <circle cx="0" cy="0" r="58" fill="var(--sk-card)" stroke="var(--sk-blue-line)" stroke-width="3"/>

    <!-- Broad Rough Track across upper 130 deg of outer raceway -->
    <path d="M -52 -26 L -57 -33 L -48 -37 L -51 -44 L -41 -46 L -41 -54 L -31 -53 L -29 -61 L -19 -58 L -15 -65 L -6 -60 L 0 -66 L 7 -60 L 15 -65 L 20 -57 L 29 -61 L 32 -52 L 42 -53 L 42 -45 L 51 -43 L 49 -36 L 57 -32 L 52 -26 A 58 58 0 0 0 -52 -26 Z" fill="var(--sk-accent-soft)" stroke="var(--sk-accent)" stroke-width="3" stroke-linejoin="round"/>
    <g id="diagnostic-pattern-last-rough-flash" opacity="0">
      <path d="M -46 -42 A 63 63 0 0 1 46 -42" fill="none" stroke="var(--sk-accent)" stroke-width="3.5" stroke-dasharray="6 6" stroke-linecap="round"/>
    </g>

    <!-- Rotating Cage + 8 Steel Balls (0.42x shaft speed) -->
    <g id="diagnostic-pattern-last-bearing-right-cage">
      <circle cx="0" cy="0" r="46" fill="none" stroke="var(--sk-blue-band)" stroke-width="5"/>
      <!-- 8 Cage rivets -->
      <circle cx="42.5" cy="17.6" r="2.6" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="1.8"/>
      <circle cx="17.6" cy="42.5" r="2.6" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="1.8"/>
      <circle cx="-17.6" cy="42.5" r="2.6" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="1.8"/>
      <circle cx="-42.5" cy="17.6" r="2.6" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="1.8"/>
      <circle cx="-42.5" cy="-17.6" r="2.6" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="1.8"/>
      <circle cx="-17.6" cy="-42.5" r="2.6" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="1.8"/>
      <circle cx="17.6" cy="-42.5" r="2.6" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="1.8"/>
      <circle cx="42.5" cy="-17.6" r="2.6" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="1.8"/>
      <!-- 8 Steel Balls -->
      <g fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="3">
        <circle cx="46" cy="0" r="11"/>
        <circle cx="32.5" cy="32.5" r="11"/>
        <circle cx="0" cy="46" r="11"/>
        <circle cx="-32.5" cy="32.5" r="11"/>
        <circle cx="-46" cy="0" r="11"/>
        <circle cx="-32.5" cy="-32.5" r="11"/>
        <circle cx="0" cy="-46" r="11"/>
        <circle cx="32.5" cy="-32.5" r="11"/>
      </g>
      <g fill="var(--sk-card)">
        <circle cx="43" cy="-3" r="3"/>
        <circle cx="29.5" cy="29.5" r="3"/>
        <circle cx="-3" cy="43" r="3"/>
        <circle cx="-35.5" cy="29.5" r="3"/>
        <circle cx="-49" cy="-3" r="3"/>
        <circle cx="-35.5" cy="-35.5" r="3"/>
        <circle cx="-3" cy="-49" r="3"/>
        <circle cx="29.5" cy="-35.5" r="3"/>
      </g>
    </g>

    <!-- Rotating Inner Race + Shaft with Keyway (1 rev / 2 s clockwise) -->
    <g id="diagnostic-pattern-last-bearing-right-shaft">
      <circle cx="0" cy="0" r="34" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="3.5"/>
      <circle cx="0" cy="0" r="22" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="3.5"/>
      <!-- Keyway & steel key -->
      <rect x="-5" y="-27" width="10" height="10" rx="1.5" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2.5"/>
      <!-- Shaft rotation reference mark -->
      <line x1="0" y1="-12" x2="0" y2="12" stroke="var(--sk-pale)" stroke-width="2.5" stroke-linecap="round"/>
      <line x1="-12" y1="0" x2="12" y2="0" stroke="var(--sk-pale)" stroke-width="2.5" stroke-linecap="round"/>
    </g>
  </g>
  </g>
</svg>`;
