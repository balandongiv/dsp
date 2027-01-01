const ART = `<svg id="turns-signal-svg" viewBox="0 236 1920 628" xmlns="http://www.w3.org/2000/svg">
  <defs>
    <clipPath id="turns-signal-basin-clip">
      <rect x="182" y="524" width="901" height="208"/>
    </clipPath>
    <g id="turns-signal-flag-icon">
      <line x1="0" y1="0" x2="0" y2="-46" stroke="var(--sk-navy)" stroke-width="3.5" stroke-linecap="round"/>
      <path d="M0 -44 L30 -34 L0 -23 Z" fill="var(--sk-accent)" stroke="var(--sk-navy)" stroke-width="2.5" stroke-linejoin="round"/>
      <circle cx="0" cy="-46" r="3" fill="var(--sk-navy)"/>
    </g>
  </defs>

  <!-- Subtle flat ground shadow under the tide basin and tally piers -->
  <ellipse cx="632" cy="756" rx="488" ry="12" fill="var(--sk-pale-strong)"/>
  <ellipse cx="1472" cy="566" rx="336" ry="9" fill="var(--sk-pale-strong)"/>

  <!-- ==================== UPPER ZONE: SIGNAL S PLOT ==================== -->
  <g transform="translate(60 48) scale(0.94)">
  <g id="turns-signal-plot-frame">
    <!-- Subtle horizontal guide lines at y = 2, 4 m/s^2 (scale: y0 = 486, 38 px per m/s^2) -->
    <line x1="180" y1="410" x2="1085" y2="410" stroke="var(--sk-pale-border)" stroke-width="2" stroke-dasharray="7 7"/>
    <line x1="180" y1="334" x2="1085" y2="334" stroke="var(--sk-pale-border)" stroke-width="2" stroke-dasharray="7 7"/>

    <!-- Vertical plumb guides aligning turns (samples 2, 3, 4) to the tide basin posts -->
    <line x1="440" y1="486" x2="440" y2="532" stroke="var(--sk-pale-border)" stroke-width="2.5" stroke-dasharray="5 5"/>
    <line x1="640" y1="486" x2="640" y2="532" stroke="var(--sk-pale-border)" stroke-width="2.5" stroke-dasharray="5 5"/>
    <line x1="840" y1="486" x2="840" y2="532" stroke="var(--sk-pale-border)" stroke-width="2.5" stroke-dasharray="5 5"/>

    <!-- Signal Y-axis and zero line -->
    <line x1="180" y1="286" x2="180" y2="486" stroke="var(--sk-navy)" stroke-width="4" stroke-linecap="round"/>
    <line x1="180" y1="486" x2="1085" y2="486" stroke="var(--sk-navy)" stroke-width="4" stroke-linecap="round"/>

    <!-- Signal Y-axis ticks (0, 2, 4 m/s^2) -->
    <line x1="168" y1="486" x2="180" y2="486" stroke="var(--sk-navy)" stroke-width="3.5" stroke-linecap="round"/>
    <line x1="168" y1="410" x2="180" y2="410" stroke="var(--sk-navy)" stroke-width="3.5" stroke-linecap="round"/>
    <line x1="168" y1="334" x2="180" y2="334" stroke="var(--sk-navy)" stroke-width="3.5" stroke-linecap="round"/>

    <text x="152" y="499" text-anchor="end" font-family="inherit" font-size="43" font-weight="650" fill="var(--sk-navy)">0</text>
    <text x="152" y="423" text-anchor="end" font-family="inherit" font-size="43" font-weight="650" fill="var(--sk-navy)">2</text>
    <text x="152" y="347" text-anchor="end" font-family="inherit" font-size="43" font-weight="650" fill="var(--sk-navy)">4</text>

    <!-- Axis label (top-left, clear of all samples) -->
    <text x="108" y="268" text-anchor="start" font-family="inherit" font-size="43" font-weight="650" fill="var(--sk-navy)">Acceleration m/s²</text>

    <!-- Legend key for Accepted turn -->
    <g id="turns-signal-legend" transform="translate(502 272)">
      <use href="#turns-signal-flag-icon" transform="scale(0.82)"/>
      <text x="34" y="-4" text-anchor="start" font-family="inherit" font-size="43" font-weight="650" fill="var(--sk-navy)">Accepted turn</text>
    </g>
  </g>

  <!-- Script-built signal S elements -->
  <g id="turns-signal-stems"></g>
  <g id="turns-signal-trace"></g>
  <g id="turns-signal-turn-arrows"></g>
  <g id="turns-signal-dots"></g>
  <g id="turns-signal-step-drops"></g>

  <!-- ==================== LOWER ZONE: RISING TIDE BASIN ==================== -->
  <g id="turns-signal-basin-back">
    <!-- Interior pale chamber background (0 to 4 m/s^2 -> y=732 down to y=532, 50 px per m/s^2) -->
    <rect x="180" y="524" width="905" height="208" fill="var(--sk-card)"/>

    <!-- Horizontal threshold level lines at 1, 2, 3, 4 m/s^2 -->
    <line x1="180" y1="682" x2="1085" y2="682" stroke="var(--sk-pale-border)" stroke-width="2" stroke-dasharray="6 8"/>
    <line x1="180" y1="632" x2="1085" y2="632" stroke="var(--sk-pale-border)" stroke-width="2" stroke-dasharray="6 8"/>
    <line x1="180" y1="582" x2="1085" y2="582" stroke="var(--sk-pale-border)" stroke-width="2" stroke-dasharray="6 8"/>
    <line x1="180" y1="532" x2="1085" y2="532" stroke="var(--sk-pale-border)" stroke-width="2"/>

    <!-- Anchor base plates on the common seabed under turns 2, 3, 4 -->
    <g fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="2.5" stroke-linejoin="round">
      <rect x="392" y="724" width="96" height="8" rx="2"/>
      <rect x="592" y="724" width="96" height="8" rx="2"/>
      <rect x="792" y="724" width="96" height="8" rx="2"/>
    </g>
  </g>

  <!-- Script-built pairs of step-magnitude posts (drawn behind translucent water so submerged parts show through) -->
  <g id="turns-signal-posts"></g>

  <!-- Animated rising tide water inside the lock chamber -->
  <g clip-path="url(#turns-signal-basin-clip)">
    <g id="turns-signal-water-level" transform="translate(0 682)">
      <!-- Back gentle wave layer -->
      <path id="turns-signal-wave-back" d="M120 -3 Q165 -9 210 -3 T300 -3 T390 -3 T480 -3 T570 -3 T660 -3 T750 -3 T840 -3 T930 -3 T1020 -3 T1110 -3 T1200 -3 V260 H120 Z" fill="var(--sk-pale-strong)" opacity="0.65"/>
      <!-- Main water body (translucent so submerged posts stay clearly legible) -->
      <path id="turns-signal-wave-front" d="M120 0 Q165 6 210 0 T300 0 T390 0 T480 0 T570 0 T660 0 T750 0 T840 0 T930 0 T1020 0 T1110 0 T1200 0 V260 H120 Z" fill="var(--sk-blue-mid)" opacity="0.30"/>
      <!-- Crisp wave surface line -->
      <path id="turns-signal-water-crest" d="M120 0 Q165 6 210 0 T300 0 T390 0 T480 0 T570 0 T660 0 T750 0 T840 0 T930 0 T1020 0 T1110 0 T1200 0" fill="none" stroke="var(--sk-blue-mid)" stroke-width="4" stroke-linecap="round"/>
      <!-- Exact threshold rail line -->
      <line id="turns-signal-threshold-rail" x1="180" y1="0" x2="1085" y2="0" stroke="var(--sk-accent)" stroke-width="3.5" stroke-dasharray="10 6"/>
      <!-- Floating harbour gauge buoy near left wall -->
      <g id="turns-signal-buoy" transform="translate(214 0)">
        <path d="M-16 0 C-16 10 16 10 16 0 Z" fill="var(--sk-blue-deep)" stroke="var(--sk-navy)" stroke-width="2.5" stroke-linejoin="round"/>
        <path d="M-13 0 L-8 -16 L8 -16 L13 0 Z" fill="var(--sk-accent-soft)" stroke="var(--sk-navy)" stroke-width="2.5" stroke-linejoin="round"/>
        <line x1="0" y1="-16" x2="0" y2="-28" stroke="var(--sk-navy)" stroke-width="2.5" stroke-linecap="round"/>
        <circle cx="0" cy="-30" r="4" fill="var(--sk-accent)" stroke="var(--sk-navy)" stroke-width="2"/>
        <!-- Pointer arrow toward left tide-gauge ticks -->
        <polygon points="-32,0 -20,-7 -20,7" fill="var(--sk-accent)" stroke="var(--sk-navy)" stroke-width="2" stroke-linejoin="round"/>
      </g>
    </g>
  </g>

  <!-- Script-built flags over turns 2, 3, 4 (above water clip so flags fly freely) -->
  <g id="turns-signal-turn-flags"></g>

  <!-- Basin masonry walls, tide-gauge staff, and sluice handwheel (foreground frame) -->
  <g id="turns-signal-basin-walls">
    <!-- Left masonry lock wall -->
    <rect x="160" y="524" width="20" height="224" rx="3" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="4" stroke-linejoin="round"/>
    <rect x="155" y="520" width="30" height="12" rx="3" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="3.5" stroke-linejoin="round"/>
    <line x1="160" y1="572" x2="180" y2="572" stroke="var(--sk-pale-border)" stroke-width="2.5"/>
    <line x1="160" y1="622" x2="180" y2="622" stroke="var(--sk-pale-border)" stroke-width="2.5"/>
    <line x1="160" y1="672" x2="180" y2="672" stroke="var(--sk-pale-border)" stroke-width="2.5"/>

    <!-- Right masonry lock wall -->
    <rect x="1085" y="524" width="22" height="224" rx="3" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="4" stroke-linejoin="round"/>
    <rect x="1080" y="520" width="32" height="12" rx="3" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="3.5" stroke-linejoin="round"/>
    <line x1="1085" y1="572" x2="1107" y2="572" stroke="var(--sk-pale-border)" stroke-width="2.5"/>
    <line x1="1085" y1="622" x2="1107" y2="622" stroke="var(--sk-pale-border)" stroke-width="2.5"/>
    <line x1="1085" y1="672" x2="1107" y2="672" stroke="var(--sk-pale-border)" stroke-width="2.5"/>

    <!-- Common seabed foundation slab -->
    <rect x="160" y="732" width="947" height="16" rx="3" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="4" stroke-linejoin="round"/>
    <!-- Foundation bolts -->
    <circle cx="240" cy="740" r="3" fill="var(--sk-navy)"/>
    <circle cx="440" cy="740" r="3" fill="var(--sk-navy)"/>
    <circle cx="640" cy="740" r="3" fill="var(--sk-navy)"/>
    <circle cx="840" cy="740" r="3" fill="var(--sk-navy)"/>
    <circle cx="1040" cy="740" r="3" fill="var(--sk-navy)"/>

    <!-- Tide-gauge ticks on left wall (0, 1, 2, 3, 4 m/s^2) -->
    <line x1="160" y1="732" x2="180" y2="732" stroke="var(--sk-navy)" stroke-width="3.5"/>
    <line x1="160" y1="682" x2="180" y2="682" stroke="var(--sk-navy)" stroke-width="3.5"/>
    <line x1="160" y1="632" x2="180" y2="632" stroke="var(--sk-navy)" stroke-width="3.5"/>
    <line x1="160" y1="582" x2="180" y2="582" stroke="var(--sk-navy)" stroke-width="3.5"/>
    <line x1="160" y1="532" x2="180" y2="532" stroke="var(--sk-navy)" stroke-width="3.5"/>

    <text x="152" y="745" text-anchor="end" font-family="inherit" font-size="43" font-weight="650" fill="var(--sk-navy)">0</text>
    <text x="152" y="695" text-anchor="end" font-family="inherit" font-size="43" font-weight="650" fill="var(--sk-navy)">1</text>
    <text x="152" y="645" text-anchor="end" font-family="inherit" font-size="43" font-weight="650" fill="var(--sk-navy)">2</text>
    <text x="152" y="595" text-anchor="end" font-family="inherit" font-size="43" font-weight="650" fill="var(--sk-navy)">3</text>

    <!-- Sluice valve mechanism on right lock wall -->
    <g id="turns-signal-sluice">
      <line id="turns-signal-sluice-rod" x1="1096" y1="490" x2="1096" y2="682" stroke="var(--sk-navy)" stroke-width="3.5" stroke-linecap="round"/>
      <rect x="1086" y="504" width="20" height="16" rx="3" fill="var(--sk-blue-deep)" stroke="var(--sk-navy)" stroke-width="3" stroke-linejoin="round"/>
      <g id="turns-signal-sluice-wheel" transform="translate(1096 488)">
        <circle cx="0" cy="0" r="16" fill="none" stroke="var(--sk-navy)" stroke-width="4"/>
        <line x1="-15" y1="0" x2="15" y2="0" stroke="var(--sk-navy)" stroke-width="3"/>
        <line x1="0" y1="-15" x2="0" y2="15" stroke="var(--sk-navy)" stroke-width="3"/>
        <circle cx="0" cy="0" r="4.5" fill="var(--sk-accent)" stroke="var(--sk-navy)" stroke-width="2.5"/>
      </g>
    </g>
  </g>

  <!-- Sample index ticks & label along the bottom -->
  <g id="turns-signal-x-labels">
    <text x="240" y="796" text-anchor="middle" font-family="inherit" font-size="43" font-weight="650" fill="var(--sk-navy)">1</text>
    <text x="440" y="796" text-anchor="middle" font-family="inherit" font-size="43" font-weight="650" fill="var(--sk-navy)">2</text>
    <text x="640" y="796" text-anchor="middle" font-family="inherit" font-size="43" font-weight="650" fill="var(--sk-navy)">3</text>
    <text x="840" y="796" text-anchor="middle" font-family="inherit" font-size="43" font-weight="650" fill="var(--sk-navy)">4</text>
    <text x="1040" y="796" text-anchor="middle" font-family="inherit" font-size="43" font-weight="650" fill="var(--sk-navy)">5</text>
    <text x="640" y="852" text-anchor="middle" font-family="inherit" font-size="43" font-weight="650" fill="var(--sk-navy)">Sample index</text>
  </g>

  <!-- ==================== RIGHT ZONE: THREE RESULT COLUMNS (THRESHOLDS 1, 2, 3) ==================== -->
  <g id="turns-signal-result-columns">
    <!-- Column 1: Threshold 1 m/s^2 -->
    <g id="turns-signal-col-1" transform="translate(1244 486)">
      <rect id="turns-signal-col-hi-1" pointer-events="all" x="-102" y="-66" width="204" height="140" rx="12" fill="var(--sk-accent-soft)" stroke="var(--sk-accent)" stroke-width="3.5" opacity="0"/>
      <!-- Mini tide well below deck (level 1 of 3) -->
      <rect x="-86" y="12" width="76" height="54" rx="4" fill="var(--sk-card)" stroke="var(--sk-blue-line)" stroke-width="3"/>
      <path d="M-84 51.5 Q-65 48.5 -48 51.5 T-12 51.5 V64 H-84 Z" fill="var(--sk-blue-mid)" opacity="0.35"/>
      <line x1="-84" y1="51.5" x2="-12" y2="51.5"
        stroke="var(--sk-accent)" stroke-width="3" stroke-dasharray="6 4"/>
      <!-- Pier deck with 3 flag sockets -->
      <rect x="-94" y="0" width="188" height="12" rx="3" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="3.5" stroke-linejoin="round"/>
      <circle cx="-74" cy="0" r="4" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="2.5"/>
      <circle cx="-42" cy="0" r="4" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="2.5"/>
      <circle cx="-10" cy="0" r="4" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="2.5"/>
      <!-- Script-populated landed flags -->
      <g id="turns-signal-col-flags-1"></g>
      <!-- Large result count -->
      <text id="turns-signal-count-1" x="56" y="-12" text-anchor="middle" font-family="inherit" font-size="60" font-weight="650" fill="var(--sk-navy)">–</text>
      <!-- Threshold stop number -->
      <text x="44" y="54" text-anchor="middle" font-family="inherit" font-size="43" font-weight="650" fill="var(--sk-navy)">1</text>
    </g>

    <!-- Column 2: Threshold 2 m/s^2 -->
    <g id="turns-signal-col-2" transform="translate(1472 486)">
      <rect id="turns-signal-col-hi-2" pointer-events="all" x="-102" y="-66" width="204" height="140" rx="12" fill="var(--sk-accent-soft)" stroke="var(--sk-accent)" stroke-width="3.5" opacity="0"/>
      <!-- Mini tide well below deck (level 2 of 3) -->
      <rect x="-86" y="12" width="76" height="54" rx="4" fill="var(--sk-card)" stroke="var(--sk-blue-line)" stroke-width="3"/>
      <path d="M-84 39 Q-65 36 -48 39 T-12 39 V64 H-84 Z" fill="var(--sk-blue-mid)" opacity="0.35"/>
      <line x1="-84" y1="39" x2="-12" y2="39"
        stroke="var(--sk-accent)" stroke-width="3" stroke-dasharray="6 4"/>
      <!-- Pier deck with 3 flag sockets -->
      <rect x="-94" y="0" width="188" height="12" rx="3" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="3.5" stroke-linejoin="round"/>
      <circle cx="-74" cy="0" r="4" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="2.5"/>
      <circle cx="-42" cy="0" r="4" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="2.5"/>
      <circle cx="-10" cy="0" r="4" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="2.5"/>
      <!-- Script-populated landed flags -->
      <g id="turns-signal-col-flags-2"></g>
      <!-- Large result count -->
      <text id="turns-signal-count-2" x="56" y="-12" text-anchor="middle" font-family="inherit" font-size="60" font-weight="650" fill="var(--sk-navy)">–</text>
      <!-- Threshold stop number -->
      <text x="44" y="54" text-anchor="middle" font-family="inherit" font-size="43" font-weight="650" fill="var(--sk-navy)">2</text>
    </g>

    <!-- Column 3: Threshold 3 m/s^2 -->
    <g id="turns-signal-col-3" transform="translate(1700 486)">
      <rect id="turns-signal-col-hi-3" pointer-events="all" x="-102" y="-66" width="204" height="140" rx="12" fill="var(--sk-accent-soft)" stroke="var(--sk-accent)" stroke-width="3.5" opacity="0"/>
      <!-- Mini tide well below deck (level 3 of 3) -->
      <rect x="-86" y="12" width="76" height="54" rx="4" fill="var(--sk-card)" stroke="var(--sk-blue-line)" stroke-width="3"/>
      <path d="M-84 26.5 Q-65 23.5 -48 26.5 T-12 26.5 V64 H-84 Z" fill="var(--sk-blue-mid)" opacity="0.35"/>
      <line x1="-84" y1="26.5" x2="-12" y2="26.5"
        stroke="var(--sk-accent)" stroke-width="3" stroke-dasharray="6 4"/>
      <!-- Pier deck with 3 flag sockets -->
      <rect x="-94" y="0" width="188" height="12" rx="3" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="3.5" stroke-linejoin="round"/>
      <circle cx="-74" cy="0" r="4" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="2.5"/>
      <circle cx="-42" cy="0" r="4" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="2.5"/>
      <circle cx="-10" cy="0" r="4" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="2.5"/>
      <!-- Script-populated landed flags -->
      <g id="turns-signal-col-flags-3"></g>
      <!-- Large result count -->
      <text id="turns-signal-count-3" x="56" y="-12" text-anchor="middle" font-family="inherit" font-size="60" font-weight="650" fill="var(--sk-navy)">–</text>
      <!-- Threshold stop number -->
      <text x="44" y="54" text-anchor="middle" font-family="inherit" font-size="43" font-weight="650" fill="var(--sk-navy)">3</text>
    </g>
  </g>

  <!-- Script-built travelling flags flying from accepted turns to the active result column -->
  <g id="turns-signal-travel-flags"></g>
  </g>
</svg>`;
