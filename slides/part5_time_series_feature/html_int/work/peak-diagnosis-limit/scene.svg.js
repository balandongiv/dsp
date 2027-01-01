const ART = `<svg id="peak-diagnosis-limit-svg" xmlns="http://www.w3.org/2000/svg" viewBox="0 236 1920 628">
  <defs>
    <clipPath id="peak-diagnosis-limit-plot-clip">
      <rect x="278" y="258" width="1200" height="220"/>
    </clipPath>
  </defs>
  <g id="peak-diagnosis-limit-art" transform="translate(48 72) scale(.95)">

  <!--
    Coordinate contract for scene.js:
    Plot x-range: i in [0, 599] (displayed as samples 1..600)
      x(i) = 278 + i * 2   (plotLeft = 278, plotRight = 1478, plotWidth = 1200 px)
    Plot y-range: v in [-10, +10] m/s^2
      y(v) = 368 - v * 11  (plotTop = 258, zeroY = 368, plotBottom = 478, plotHeight = 220 px)
      +6 rail measurement edge: y = 302 (top ruler body y = 276..302)
      -6 rail measurement edge: y = 434 (bottom ruler body y = 434..460)
    Tag tray inner slot bounds: x = 634..1322, y = 562..614 (center y = 588)
    Caliper rest position: translate(378, 0) (sample index 50)
  -->

  <!-- Static workshop stage and edge-to-edge bench geometry -->
  <g id="peak-diagnosis-limit-stage">
    <!-- Left bench wing extending off-edge -->
    <rect x="-6" y="276" width="88" height="350" rx="6" fill="var(--sk-pale)" stroke="var(--sk-pale-border)" stroke-width="2.5"/>
    <line x1="18" y1="276" x2="18" y2="626" stroke="var(--sk-pale-border)" stroke-width="2"/>
    <line x1="-6" y1="302" x2="82" y2="302" stroke="var(--sk-pale-border)" stroke-width="2"/>
    <line x1="-6" y1="434" x2="82" y2="434" stroke="var(--sk-pale-border)" stroke-width="2"/>
    <line x1="-6" y1="460" x2="82" y2="460" stroke="var(--sk-pale-border)" stroke-width="2"/>
    <circle cx="52" cy="289" r="3.5" fill="var(--sk-card)" stroke="var(--sk-pale-border)" stroke-width="2"/>
    <circle cx="52" cy="447" r="3.5" fill="var(--sk-card)" stroke="var(--sk-pale-border)" stroke-width="2"/>
    <circle cx="52" cy="588" r="3.5" fill="var(--sk-card)" stroke="var(--sk-pale-border)" stroke-width="2"/>

    <!-- Right cabinet wing extending off-edge -->
    <rect x="1838" y="264" width="88" height="362" rx="6" fill="var(--sk-pale)" stroke="var(--sk-pale-border)" stroke-width="2.5"/>
    <line x1="1856" y1="310" x2="1906" y2="310" stroke="var(--sk-pale-border)" stroke-width="2.5" stroke-linecap="round"/>
    <line x1="1856" y1="330" x2="1906" y2="330" stroke="var(--sk-pale-border)" stroke-width="2.5" stroke-linecap="round"/>
    <line x1="1856" y1="350" x2="1906" y2="350" stroke="var(--sk-pale-border)" stroke-width="2.5" stroke-linecap="round"/>
    <line x1="1856" y1="504" x2="1926" y2="504" stroke="var(--sk-pale-border)" stroke-width="2"/>
    <line x1="1856" y1="564" x2="1926" y2="564" stroke="var(--sk-pale-border)" stroke-width="2"/>
    <circle cx="1856" cy="284" r="3.5" fill="var(--sk-card)" stroke="var(--sk-pale-border)" stroke-width="2"/>
    <circle cx="1856" cy="606" r="3.5" fill="var(--sk-card)" stroke="var(--sk-pale-border)" stroke-width="2"/>

    <!-- Subtle flat ground shadow under the lower instrument row -->
    <ellipse cx="960" cy="624" rx="856" ry="5" fill="var(--sk-pale-strong)"/>

    <!-- Full-bleed horizontal bench horizon separating mechanism from reading room -->
    <line x1="0" y1="626" x2="1920" y2="626" stroke="var(--sk-pale-border)" stroke-width="2.5"/>
  </g>

  <!-- Main Plot Backing, Axes, Ticks & Signal Layers -->
  <g id="peak-diagnosis-limit-plot">
    <!-- Pure white chart field -->
    <rect x="278" y="258" width="1200" height="220" fill="var(--sk-card)"/>

    <!-- Pale headroom strips outside ±6 rails inside ±10 scale -->
    <rect x="278" y="258" width="1200" height="18" fill="var(--sk-pale)"/>
    <rect x="278" y="460" width="1200" height="18" fill="var(--sk-pale)"/>

    <!-- Top and bottom ±10 boundary guides + right border -->
    <line x1="278" y1="258" x2="1478" y2="258" stroke="var(--sk-pale-border)" stroke-width="2"/>
    <line x1="1478" y1="258" x2="1478" y2="478" stroke="var(--sk-pale-border)" stroke-width="2.5"/>

    <!-- Zero reference line -->
    <line id="peak-diagnosis-limit-zero-line" x1="278" y1="368" x2="1478" y2="368" stroke="var(--sk-pale-border)" stroke-width="2.5" stroke-dasharray="10 8"/>

    <!-- Signal layer populated by setup/draw from Signals.clipped -->
    <g id="peak-diagnosis-limit-signal-layer" clip-path="url(#peak-diagnosis-limit-plot-clip)">
      <rect id="peak-diagnosis-limit-sweep-veil" x="278" y="258" width="0" height="220" fill="var(--sk-pale)" opacity="0.45"/>
      <path id="peak-diagnosis-limit-signal-trace" d="" fill="none" stroke="var(--sk-blue-mid)" stroke-width="3.5" stroke-linecap="round" stroke-linejoin="round"/>
      <g id="peak-diagnosis-limit-flat-tops"></g>
    </g>

    <!-- Primary Y and X axis spines -->
    <line x1="278" y1="256" x2="278" y2="480" stroke="var(--sk-navy)" stroke-width="4" stroke-linecap="round"/>
    <line x1="278" y1="478" x2="1480" y2="478" stroke="var(--sk-navy)" stroke-width="4" stroke-linecap="round"/>

    <!-- Y-axis major tick marks -->
    <line x1="262" y1="258" x2="278" y2="258" stroke="var(--sk-navy)" stroke-width="3.5" stroke-linecap="round"/>
    <line x1="262" y1="368" x2="278" y2="368" stroke="var(--sk-navy)" stroke-width="3.5" stroke-linecap="round"/>
    <line x1="262" y1="478" x2="278" y2="478" stroke="var(--sk-navy)" stroke-width="3.5" stroke-linecap="round"/>

    <!-- Y-axis tick numbers and unit -->
    <text x="240" y="272" text-anchor="end" font-family="inherit" font-size="42.3" font-weight="650" fill="var(--sk-navy)">10</text>
    <text x="240" y="382" text-anchor="end" font-family="inherit" font-size="42.3" font-weight="650" fill="var(--sk-navy)">0</text>
    <text x="240" y="492" text-anchor="end" font-family="inherit" font-size="42.3" font-weight="650" fill="var(--sk-navy)">&#8722;10</text>
    <text x="140" y="368" transform="rotate(-90 140 368)" text-anchor="middle" font-family="inherit" font-size="42.3" font-weight="650" fill="var(--sk-navy)">m/s&#178;</text>

    <!-- X-axis minor ticks populated by setup -->
    <g id="peak-diagnosis-limit-x-ticks"></g>

    <!-- X-axis major tick marks -->
    <line x1="278" y1="478" x2="278" y2="490" stroke="var(--sk-navy)" stroke-width="3.5" stroke-linecap="round"/>
    <line x1="676" y1="478" x2="676" y2="490" stroke="var(--sk-navy)" stroke-width="3.5" stroke-linecap="round"/>
    <line x1="1076" y1="478" x2="1076" y2="490" stroke="var(--sk-navy)" stroke-width="3.5" stroke-linecap="round"/>
    <line x1="1476" y1="478" x2="1476" y2="490" stroke="var(--sk-navy)" stroke-width="3.5" stroke-linecap="round"/>

    <!-- X-axis tick numbers and unit label -->
    <text x="278" y="528" text-anchor="middle" font-family="inherit" font-size="42.3" font-weight="650" fill="var(--sk-navy)">1</text>
    <text x="676" y="528" text-anchor="middle" font-family="inherit" font-size="42.3" font-weight="650" fill="var(--sk-navy)">200</text>
    <text x="876" y="528" text-anchor="middle" font-family="inherit" font-size="42.3" font-weight="650" fill="var(--sk-navy)">samples</text>
    <text x="1076" y="528" text-anchor="middle" font-family="inherit" font-size="42.3" font-weight="650" fill="var(--sk-navy)">400</text>
    <text x="1476" y="528" text-anchor="middle" font-family="inherit" font-size="42.3" font-weight="650" fill="var(--sk-navy)">600</text>
  </g>

  <!-- Vertical steel tie bar linking +6 and -6 rulers into one rigid range fixture -->
  <g id="peak-diagnosis-limit-rail-tie">
    <rect x="1486" y="308" width="10" height="120" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="3" stroke-linejoin="round"/>
    <!-- Midpoint contact anvil block for inspector dial gauge -->
    <rect x="1482" y="352" width="22" height="32" rx="3" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="3" stroke-linejoin="round"/>
    <circle cx="1493" cy="360" r="2.8" fill="var(--sk-pale-strong)"/>
    <circle cx="1493" cy="376" r="2.8" fill="var(--sk-pale-strong)"/>
  </g>

  <!-- Top Steel Ruler at +6 m/s^2 (measurement edge y = 302) -->
  <g id="peak-diagnosis-limit-ruler-top">
    <rect x="278" y="276" width="1200" height="26" rx="3" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="4" stroke-linejoin="round"/>
    <!-- Flat upper bevel face tone -->
    <rect x="280" y="278" width="1196" height="9" fill="var(--sk-pale)"/>
    <!-- Mounting rivets -->
    <circle cx="290" cy="283" r="3" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2"/>
    <circle cx="878" cy="283" r="3" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2"/>
    <circle cx="1464" cy="283" r="3" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2"/>
    <!-- Right end-cap bracket with two hex bolts -->
    <rect x="1478" y="270" width="26" height="38" rx="4" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="3.5" stroke-linejoin="round"/>
    <polygon points="1491,276 1496,279 1496,285 1491,288 1486,285 1486,279" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="2"/>
    <polygon points="1491,290 1496,293 1496,299 1491,302 1486,299 1486,293" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="2"/>
    <!-- Fine steel-ruler graduations populated by setup -->
    <g id="peak-diagnosis-limit-ruler-ticks-top"></g>
    <!-- Active measurement edge highlighted in Step 1 -->
    <line id="peak-diagnosis-limit-ruler-edge-top" x1="278" y1="302" x2="1478" y2="302" stroke="var(--sk-navy)" stroke-width="4" stroke-linecap="round"/>
  </g>

  <!-- +6 ruler badge -->
  <g id="peak-diagnosis-limit-badge-pos6">
    <rect x="1512" y="266" width="68" height="46" rx="8" fill="var(--sk-card)" stroke="var(--sk-pale-border)" stroke-width="2.5"/>
    <text x="1546" y="303" text-anchor="middle" font-family="inherit" font-size="42.3" font-weight="650" fill="var(--sk-navy)">+6</text>
  </g>

  <!-- Bottom Steel Ruler at -6 m/s^2 (measurement edge y = 434) -->
  <g id="peak-diagnosis-limit-ruler-bot">
    <rect x="278" y="434" width="1200" height="26" rx="3" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="4" stroke-linejoin="round"/>
    <!-- Flat lower bevel face tone -->
    <rect x="280" y="449" width="1196" height="9" fill="var(--sk-pale)"/>
    <!-- Mounting rivets -->
    <circle cx="290" cy="453" r="3" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2"/>
    <circle cx="878" cy="453" r="3" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2"/>
    <circle cx="1464" cy="453" r="3" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2"/>
    <!-- Right end-cap bracket with two hex bolts -->
    <rect x="1478" y="428" width="26" height="38" rx="4" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="3.5" stroke-linejoin="round"/>
    <polygon points="1491,434 1496,437 1496,443 1491,446 1486,443 1486,437" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="2"/>
    <polygon points="1491,448 1496,451 1496,457 1491,460 1486,457 1486,451" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="2"/>
    <!-- Fine steel-ruler graduations populated by setup -->
    <g id="peak-diagnosis-limit-ruler-ticks-bot"></g>
    <!-- Active measurement edge highlighted in Step 2 -->
    <line id="peak-diagnosis-limit-ruler-edge-bot" x1="278" y1="434" x2="1478" y2="434" stroke="var(--sk-navy)" stroke-width="4" stroke-linecap="round"/>
  </g>

  <!-- -6 ruler badge -->
  <g id="peak-diagnosis-limit-badge-neg6">
    <rect x="1512" y="424" width="68" height="46" rx="8" fill="var(--sk-card)" stroke="var(--sk-pale-border)" stroke-width="2.5"/>
    <text x="1546" y="461" text-anchor="middle" font-family="inherit" font-size="42.3" font-weight="650" fill="var(--sk-navy)">&#8722;6</text>
  </g>

  <!-- Dotted vertical drop guide linking caliper hit to tag tray -->
  <line id="peak-diagnosis-limit-drop-guide" x1="378" y1="302" x2="378" y2="562" stroke="var(--sk-accent)" stroke-width="3" stroke-dasharray="7 7" opacity="0"/>

  <!-- Sliding Vernier Caliper Assembly (rest position at x = 378, sample index 50) -->
  <g id="peak-diagnosis-limit-caliper" transform="translate(378 0)">
    <!-- Twin open vertical sight-window guide rails so waveform stays visible -->
    <rect x="-16" y="302" width="5" height="132" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="2.5"/>
    <rect x="11" y="302" width="5" height="132" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="2.5"/>

    <!-- Active vertical cursor line inside window -->
    <line id="peak-diagnosis-limit-cursor-line" x1="0" y1="302" x2="0" y2="434" stroke="var(--sk-accent)" stroke-width="3" stroke-linecap="round"/>

    <!-- Upper sliding carriage and jaw gripping +6 steel ruler -->
    <g id="peak-diagnosis-limit-caliper-top">
      <!-- Knurled locking thumb-screw -->
      <rect x="-4" y="248" width="8" height="16" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="2.5"/>
      <rect x="-14" y="240" width="28" height="10" rx="3" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="2.5"/>
      <line x1="-8" y1="241" x2="-8" y2="249" stroke="var(--sk-navy)" stroke-width="2"/>
      <line x1="-2" y1="241" x2="-2" y2="249" stroke="var(--sk-navy)" stroke-width="2"/>
      <line x1="4" y1="241" x2="4" y2="249" stroke="var(--sk-navy)" stroke-width="2"/>
      <line x1="9" y1="241" x2="9" y2="249" stroke="var(--sk-navy)" stroke-width="2"/>

      <!-- Upper saddle bridge & side clamps -->
      <rect x="-24" y="264" width="48" height="14" rx="3" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="3" stroke-linejoin="round"/>
      <rect x="-22" y="276" width="8" height="26" rx="2" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="2.5"/>
      <rect x="14" y="276" width="8" height="26" rx="2" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="2.5"/>
      <circle cx="-18" cy="271" r="2.2" fill="var(--sk-pale-strong)"/>

      <!-- Top sharp jaw pointer touching exact +6 measurement edge (0, 302) -->
      <polygon id="peak-diagnosis-limit-caliper-top-active" points="-10,287 10,287 0,302" fill="var(--sk-accent)" stroke="var(--sk-navy)" stroke-width="2.5" stroke-linejoin="round"/>

      <!-- Rotatable thumb roller wheel centered around local (0, 0) for clean rotation -->
      <g id="peak-diagnosis-limit-caliper-wheel" transform="translate(21 271)">
        <circle cx="0" cy="0" r="8" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="2.5"/>
        <line x1="-5" y1="0" x2="5" y2="0" stroke="var(--sk-navy)" stroke-width="2"/>
        <line x1="0" y1="-5" x2="0" y2="5" stroke="var(--sk-navy)" stroke-width="2"/>
        <circle cx="0" cy="0" r="2.2" fill="var(--sk-navy)"/>
      </g>
    </g>

    <!-- Lower sliding carriage and jaw gripping -6 steel ruler -->
    <g id="peak-diagnosis-limit-caliper-bot">
      <!-- Lower side clamps and saddle bridge -->
      <rect x="-22" y="434" width="8" height="26" rx="2" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="2.5"/>
      <rect x="14" y="434" width="8" height="26" rx="2" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="2.5"/>
      <rect x="-24" y="458" width="48" height="14" rx="3" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="3" stroke-linejoin="round"/>
      <circle cx="-18" cy="465" r="2.2" fill="var(--sk-pale-strong)"/>
      <circle cx="18" cy="465" r="2.2" fill="var(--sk-pale-strong)"/>
      <!-- Small lower tension screw ending cleanly at y = 478 -->
      <rect x="-10" y="472" width="20" height="6" rx="2" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="2"/>

      <!-- Bottom sharp jaw pointer touching exact -6 measurement edge (0, 434) -->
      <polygon id="peak-diagnosis-limit-caliper-bot-active" points="-10,449 10,449 0,434" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="2.5" stroke-linejoin="round"/>
    </g>

    <!-- Digital readout head mounted to right of upper saddle (staying clear of y = 302) -->
    <g id="peak-diagnosis-limit-caliper-head">
      <rect x="22" y="232" width="12" height="47" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="2.5"/>
      <rect x="30" y="178" width="98" height="60" rx="9" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="3.5" stroke-linejoin="round"/>
      <rect x="36" y="183" width="86" height="50" rx="5" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2.5"/>
      <text id="peak-diagnosis-limit-caliper-value" x="79" y="227" text-anchor="middle" font-family="inherit" font-size="56" font-weight="650" fill="var(--sk-navy)">&#8211;</text>
    </g>

    <!-- Active hit ring (shown when locked onto a repeated rail hit) -->
    <circle id="peak-diagnosis-limit-hit-ring" cx="0" cy="302" r="10" fill="none" stroke="var(--sk-accent)" stroke-width="4" opacity="0"/>
  </g>

  <!-- Animated travelling tag chip dropped from rail hits into tag tray -->
  <g id="peak-diagnosis-limit-drop-tag" transform="translate(378 302)" opacity="0">
    <rect id="peak-diagnosis-limit-drop-tag-rect" x="-27" y="-23" width="54" height="46" rx="7" fill="var(--sk-accent-soft)" stroke="var(--sk-accent)" stroke-width="3.5"/>
    <text id="peak-diagnosis-limit-drop-tag-text" x="0" y="14" text-anchor="middle" font-family="inherit" font-size="42.3" font-weight="650" fill="var(--sk-navy)">6</text>
  </g>

  <!-- Inspector standing right of the rulers, holding a dial gauge against the ±6 tie bar -->
  <g id="peak-diagnosis-limit-inspector">
    <!-- Ground shadow ellipse -->
    <ellipse cx="1708" cy="536" rx="68" ry="6" fill="var(--sk-pale-strong)"/>

    <!-- Shoes -->
    <path d="M1658 534 C1658 524 1672 522 1696 524 L1698 535 Z" fill="var(--sk-navy)" stroke="var(--sk-navy)" stroke-width="3" stroke-linejoin="round"/>
    <path d="M1712 534 C1712 524 1726 522 1750 524 L1752 535 Z" fill="var(--sk-navy)" stroke="var(--sk-navy)" stroke-width="3" stroke-linejoin="round"/>

    <!-- Trousers -->
    <path d="M1672 462 L1750 462 L1746 525 L1716 525 L1710 478 L1700 525 L1674 525 Z" fill="var(--sk-blue-deep)" stroke="var(--sk-navy)" stroke-width="3.5" stroke-linejoin="round"/>

    <!-- Lab / engineering coat torso -->
    <path d="M1698 342 L1726 342 L1758 360 L1762 464 L1662 464 L1666 360 Z" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="3.5" stroke-linejoin="round"/>
    <!-- One flat second tone panel on right side of coat -->
    <path d="M1730 345 L1758 360 L1762 464 L1732 464 Z" fill="var(--sk-pale)"/>
    <!-- Re-stroke clean torso outline -->
    <path d="M1698 342 L1726 342 L1758 360 L1762 464 L1662 464 L1666 360 Z" fill="none" stroke="var(--sk-navy)" stroke-width="3.5" stroke-linejoin="round"/>
    <!-- Collar, inner shirt, lapel, buttons & chest pocket -->
    <path d="M1696 342 L1710 374 L1726 342 Z" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="2.5" stroke-linejoin="round"/>
    <path d="M1696 342 L1686 358 L1705 384 L1710 374 Z" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="2.5" stroke-linejoin="round"/>
    <path d="M1726 342 L1736 358 L1715 384 L1710 374 Z" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="2.5" stroke-linejoin="round"/>
    <line x1="1710" y1="378" x2="1710" y2="464" stroke="var(--sk-navy)" stroke-width="2.5"/>
    <circle cx="1717" cy="396" r="2.6" fill="var(--sk-navy)"/>
    <circle cx="1717" cy="418" r="2.6" fill="var(--sk-navy)"/>
    <circle cx="1717" cy="440" r="2.6" fill="var(--sk-navy)"/>
    <rect x="1675" y="388" width="24" height="22" rx="2" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="2"/>
    <line x1="1682" y1="382" x2="1682" y2="392" stroke="var(--sk-blue-line)" stroke-width="3" stroke-linecap="round"/>

    <!-- Right arm and clipboard -->
    <g id="peak-diagnosis-limit-inspector-clipboard">
      <path d="M1746 364 L1762 360 L1778 416 L1760 434 L1748 424 L1754 410 Z" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="3" stroke-linejoin="round"/>
      <g transform="translate(1772 426) rotate(-8)">
        <rect x="-24" y="-34" width="48" height="64" rx="5" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="3" stroke-linejoin="round"/>
        <rect x="-19" y="-26" width="38" height="49" rx="2" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2"/>
        <rect x="-10" y="-39" width="20" height="10" rx="2" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="2.5"/>
        <line x1="-13" y1="-14" x2="13" y2="-14" stroke="var(--sk-pale-border)" stroke-width="2.5" stroke-linecap="round"/>
        <line x1="-13" y1="-4" x2="13" y2="-4" stroke="var(--sk-pale-border)" stroke-width="2.5" stroke-linecap="round"/>
        <line x1="-13" y1="6" x2="9" y2="6" stroke="var(--sk-pale-border)" stroke-width="2.5" stroke-linecap="round"/>
        <line x1="-13" y1="16" x2="4" y2="16" stroke="var(--sk-pale-border)" stroke-width="2.5" stroke-linecap="round"/>
      </g>
      <circle cx="1752" cy="432" r="7.5" fill="#f2f6fb" stroke="var(--sk-navy)" stroke-width="2.5"/>
    </g>

    <!-- Left arm reaching cleanly between +6 and -6 badges holding dial gauge -->
    <g id="peak-diagnosis-limit-inspector-arm" transform="translate(1670 368)">
      <!-- Sleeve from shoulder to forearm -->
      <path d="M2 -6 L-24 22 L-64 0 L-70 14 L-22 38 L12 10 Z" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="3.2" stroke-linejoin="round"/>
      <!-- Cuff band -->
      <line x1="-60" y1="1" x2="-66" y2="15" stroke="var(--sk-navy)" stroke-width="3"/>
      <!-- Gauge barrel and plunger rod contacting tie-bar anvil block at slide (1504, 368) -->
      <rect x="-126" y="-5" width="22" height="10" rx="2" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="2.5"/>
      <line x1="-126" y1="0" x2="-166" y2="0" stroke="var(--sk-navy)" stroke-width="4" stroke-linecap="round"/>
      <rect x="-168" y="-7" width="5" height="14" rx="1" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="2"/>
      <!-- Top cap on dial indicator -->
      <rect x="-89" y="-24" width="10" height="8" rx="2" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="2.5"/>
      <!-- Dial indicator round housing -->
      <circle cx="-84" cy="0" r="20" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="3.5"/>
      <circle cx="-84" cy="0" r="15" fill="none" stroke="var(--sk-pale-border)" stroke-width="2"/>
      <!-- Subtle dial tick marks -->
      <line x1="-84" y1="-15" x2="-84" y2="-11" stroke="var(--sk-navy)" stroke-width="2"/>
      <line x1="-84" y1="11" x2="-84" y2="15" stroke="var(--sk-navy)" stroke-width="2"/>
      <line x1="-99" y1="0" x2="-95" y2="0" stroke="var(--sk-navy)" stroke-width="2"/>
      <line x1="-73" y1="0" x2="-69" y2="0" stroke="var(--sk-navy)" stroke-width="2"/>
      <line x1="-95" y1="-11" x2="-92" y2="-8" stroke="var(--sk-navy)" stroke-width="2"/>
      <line x1="-73" y1="-11" x2="-76" y2="-8" stroke="var(--sk-navy)" stroke-width="2"/>
      <!-- Rotating dial needle centered at (0,0) inside translate(-84, 0) -->
      <g id="peak-diagnosis-limit-gauge-needle" transform="translate(-84 0)">
        <line x1="0" y1="0" x2="-10" y2="-9" stroke="var(--sk-navy)" stroke-width="2.8" stroke-linecap="round"/>
        <circle cx="0" cy="0" r="3" fill="var(--sk-navy)"/>
      </g>
      <!-- Hand gripping gauge -->
      <circle cx="-66" cy="5" r="8" fill="#f2f6fb" stroke="var(--sk-navy)" stroke-width="2.5"/>
    </g>

    <!-- Head and hair pivoted at neck base (1710, 342) -->
    <g id="peak-diagnosis-limit-inspector-head" transform="translate(1710 342)">
      <!-- Neck -->
      <rect x="-10" y="-16" width="20" height="20" fill="#f2f6fb" stroke="var(--sk-navy)" stroke-width="3"/>
      <!-- Ear -->
      <ellipse cx="24" cy="-36" rx="6" ry="8" fill="#f2f6fb" stroke="var(--sk-navy)" stroke-width="3"/>
      <!-- Face silhouette -->
      <ellipse cx="0" cy="-38" rx="25" ry="29" fill="#f2f6fb" stroke="var(--sk-navy)" stroke-width="3.5"/>
      <!-- Swept hair -->
      <path d="M-25 -46 C-26 -72 24 -76 28 -44 C28 -35 24 -30 21 -34 C20 -46 11 -52 1 -52 C-11 -52 -17 -46 -23 -41 Z" fill="var(--sk-navy)"/>
      <!-- Safety spectacles facing left toward rulers -->
      <ellipse cx="-14" cy="-35" rx="8" ry="7" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2.5"/>
      <ellipse cx="5" cy="-35" rx="8" ry="7" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2.5"/>
      <line x1="-6" y1="-35" x2="-3" y2="-35" stroke="var(--sk-navy)" stroke-width="2.5"/>
      <line x1="13" y1="-36" x2="25" y2="-37" stroke="var(--sk-navy)" stroke-width="2.5"/>
      <!-- Eyes looking toward caliper -->
      <circle cx="-16" cy="-35" r="2.6" fill="var(--sk-navy)"/>
      <circle cx="3" cy="-35" r="2.6" fill="var(--sk-navy)"/>
      <!-- Eyebrows, nose, mouth -->
      <line x1="-20" y1="-45" x2="-10" y2="-44" stroke="var(--sk-navy)" stroke-width="2.5" stroke-linecap="round"/>
      <line x1="-1" y1="-44" x2="9" y2="-45" stroke="var(--sk-navy)" stroke-width="2.5" stroke-linecap="round"/>
      <path d="M-6 -32 L-9 -24 L-4 -23" fill="none" stroke="var(--sk-navy)" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"/>
      <path d="M-11 -16 Q-5 -14 0 -17" fill="none" stroke="var(--sk-navy)" stroke-width="2.2" stroke-linecap="round"/>
    </g>
  </g>

  <!-- Range Plate: Rail metadata + ±6 m/s^2 -->
  <g id="peak-diagnosis-limit-range-plate">
    <rect x="90" y="558" width="528" height="58" rx="8" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="3.5" stroke-linejoin="round"/>
    <!-- Right compartment flat tint -->
    <path d="M414 560 H609 A7 7 0 0 1 616 567 V607 A7 7 0 0 1 609 614 H414 Z" fill="var(--sk-pale)"/>
    <line x1="414" y1="559" x2="414" y2="615" stroke="var(--sk-navy)" stroke-width="2.5"/>
    <!-- Corner nameplate bolts on outer margins -->
    <circle cx="104" cy="587" r="3.2" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="2"/>
    <circle cx="606" cy="587" r="3.2" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="2"/>
    <!-- Allowed label: Rail metadata -->
    <text x="254" y="601" text-anchor="middle" font-family="inherit" font-size="42.3" font-weight="650" fill="var(--sk-navy)">Rail metadata</text>
    <!-- Range value (main number 56 px, unit 40 px) -->
    <text x="514" y="606" text-anchor="middle" font-family="inherit" font-weight="650" fill="var(--sk-navy)"><tspan font-size="56">&#177;6</tspan><tspan font-size="42.3" dx="6">m/s&#178;</tspan></text>
    <!-- Small pointer linking range plate to tag tray -->
    <polygon points="618,580 630,588 618,596" fill="var(--sk-navy)"/>
  </g>

  <!-- Row / Tray under plot where dropped '6' and '−6' tags stand in line -->
  <g id="peak-diagnosis-limit-tag-tray">
    <rect x="634" y="562" width="688" height="52" rx="8" fill="var(--sk-pale)" stroke="var(--sk-blue-line)" stroke-width="3" stroke-linejoin="round"/>
    <rect x="636" y="606" width="684" height="6" rx="2" fill="var(--sk-pale-strong)"/>
    <!-- Slot ticks populated by setup -->
    <g id="peak-diagnosis-limit-tag-slots"></g>
    <!-- Dropped '6' / '−6' tags populated by setup/draw from Signals.clipped -->
    <g id="peak-diagnosis-limit-tags"></g>
  </g>

  <!-- Allowed label plate: Repeated limit values -->
  <g id="peak-diagnosis-limit-tray-label">
    <rect x="1336" y="562" width="476" height="52" rx="8" fill="var(--sk-card)" stroke="var(--sk-pale-border)" stroke-width="2.5" stroke-linejoin="round"/>
    <polygon points="1336,581 1326,588 1336,595" fill="var(--sk-pale-border)"/>
    <text x="1574" y="602" text-anchor="middle" font-family="inherit" font-size="42.3" font-weight="650" fill="var(--sk-navy)">Repeated limit values</text>
  </g>
  </g>
</svg>`;
