const ART = `
<svg id="recipe-signal-svg" viewBox="0 236 1920 628" xmlns="http://www.w3.org/2000/svg">
  <defs>
    <clipPath id="recipe-signal-clip-plot">
      <rect x="242" y="366" width="1524" height="384"/>
    </clipPath>
    <clipPath id="recipe-signal-clip-hold">
      <rect x="998" y="370" width="380" height="72"/>
    </clipPath>
  </defs>

  <!-- Layer 1: Calm background zones, ground shadows, and script-populated grid -->
  <g id="recipe-signal-layer-bg">
    <rect id="recipe-signal-hold-band" x="998" y="378" width="376" height="52" fill="var(--sk-pale-strong)"/>
    <g id="recipe-signal-grid-lines"></g>
    <ellipse cx="998" cy="742" rx="30" ry="4" fill="var(--sk-pale-strong)"/>
    <ellipse cx="1750" cy="742" rx="32" ry="4" fill="var(--sk-pale-strong)"/>
  </g>

  <!-- Layer 2: Nested slope triangles and dimension brackets (Slow behind Fast) -->
  <g id="recipe-signal-layer-slopes">
    <g id="recipe-signal-slope-slow">
      <polygon id="recipe-signal-tri-slow" points="246,638 998,638 998,430" fill="var(--sk-pale)" stroke="var(--sk-blue-line)" stroke-width="3" stroke-dasharray="10 7" stroke-linejoin="round"/>
      <line x1="998" y1="636" x2="998" y2="430" stroke="var(--sk-blue-line)" stroke-width="3.5"/>
      <polygon points="998,430 990,446 1006,446" fill="var(--sk-blue-line)"/>
      <polygon points="998,638 990,622 1006,622" fill="var(--sk-blue-line)"/>
      <text id="recipe-signal-rise-slow-val" x="973" y="526" text-anchor="end" font-family="inherit" font-weight="650" font-size="44" fill="var(--sk-navy)">4 m/s²</text>
      <g id="recipe-signal-run-slow">
        <line x1="246" y1="698" x2="246" y2="718" stroke="var(--sk-blue-line)" stroke-width="2.5"/>
        <line x1="998" y1="698" x2="998" y2="718" stroke="var(--sk-blue-line)" stroke-width="2.5"/>
        <line x1="250" y1="708" x2="758" y2="708" stroke="var(--sk-blue-line)" stroke-width="3"/>
        <line x1="862" y1="708" x2="994" y2="708" stroke="var(--sk-blue-line)" stroke-width="3"/>
        <polygon points="246,708 262,701 262,715" fill="var(--sk-blue-line)"/>
        <polygon points="998,708 982,701 982,715" fill="var(--sk-blue-line)"/>
        <text id="recipe-signal-run-slow-val" x="810" y="722" text-anchor="middle" font-family="inherit" font-weight="650" font-size="42" fill="var(--sk-navy)">4 s</text>
      </g>
      <g id="recipe-signal-slope-slow-result">
        <text id="recipe-signal-slope-slow-val" x="810" y="596" text-anchor="middle" font-family="inherit" font-weight="650" font-size="58" fill="var(--sk-navy)">1 <tspan font-size="40">m/s³</tspan></text>
      </g>
    </g>

    <g id="recipe-signal-slope-fast">
      <polygon id="recipe-signal-tri-fast" points="246,638 622,638 622,430" fill="var(--sk-accent-soft)" stroke="var(--sk-accent)" stroke-width="3.5" stroke-linejoin="round"/>
      <line x1="622" y1="636" x2="622" y2="430" stroke="var(--sk-accent)" stroke-width="3.5"/>
      <polygon points="622,430 614,446 630,446" fill="var(--sk-accent)"/>
      <polygon points="622,638 614,622 630,622" fill="var(--sk-accent)"/>
      <text id="recipe-signal-rise-fast-val" x="510" y="470" text-anchor="end" font-family="inherit" font-weight="650" font-size="44" fill="var(--sk-accent)">4 m/s²</text>
      <g id="recipe-signal-run-fast">
        <line x1="246" y1="664" x2="246" y2="684" stroke="var(--sk-accent)" stroke-width="2.5"/>
        <line x1="622" y1="664" x2="622" y2="684" stroke="var(--sk-accent)" stroke-width="2.5"/>
        <line x1="250" y1="674" x2="378" y2="674" stroke="var(--sk-accent)" stroke-width="3"/>
        <line x1="482" y1="674" x2="618" y2="674" stroke="var(--sk-accent)" stroke-width="3"/>
        <polygon points="246,674 262,667 262,681" fill="var(--sk-accent)"/>
        <polygon points="622,674 606,667 606,681" fill="var(--sk-accent)"/>
        <text id="recipe-signal-run-fast-val" x="430" y="688" text-anchor="middle" font-family="inherit" font-weight="650" font-size="42" fill="var(--sk-accent)">2 s</text>
      </g>
      <g id="recipe-signal-slope-fast-result">
        <text id="recipe-signal-slope-fast-val" x="540" y="627" text-anchor="middle" font-family="inherit" font-weight="650" font-size="58" fill="var(--sk-accent)">2 <tspan font-size="40">m/s³</tspan></text>
      </g>
    </g>
  </g>

  <!-- Layer 3: Steel support columns, approach girder, common floor beam, bumper stops -->
  <g id="recipe-signal-layer-structure">
    <!-- Middle structural lattice stanchion at t = 4 s -->
    <g id="recipe-signal-col-mid">
      <rect x="990" y="440" width="16" height="296" fill="var(--sk-pale)" stroke="var(--sk-pale-border)" stroke-width="2"/>
      <path d="M990 460 L1006 490 L990 520 L1006 550 L990 580 L1006 610 L990 640 L1006 670 L990 700 L1006 730" fill="none" stroke="var(--sk-pale-border)" stroke-width="2" stroke-linejoin="round"/>
      <polygon points="990,440 976,440 990,460" fill="var(--sk-pale-strong)" stroke="var(--sk-blue-line)" stroke-width="2" stroke-linejoin="round"/>
      <polygon points="1006,440 1020,440 1006,460" fill="var(--sk-pale-strong)" stroke="var(--sk-blue-line)" stroke-width="2" stroke-linejoin="round"/>
      <rect x="978" y="734" width="40" height="8" rx="2" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="2.5"/>
      <circle cx="984" cy="738" r="1.8" fill="var(--sk-navy)"/>
      <circle cx="1012" cy="738" r="1.8" fill="var(--sk-navy)"/>
    </g>

    <!-- Right terminus lift tower at t = 8 s -->
    <g id="recipe-signal-col-end">
      <rect x="1742" y="440" width="16" height="296" fill="var(--sk-pale-strong)" stroke="var(--sk-blue-line)" stroke-width="2.5"/>
      <path d="M1742 460 L1758 490 L1742 520 L1758 550 L1742 580 L1758 610 L1742 640 L1758 670 L1742 700 L1758 730" fill="none" stroke="var(--sk-blue-line)" stroke-width="2" stroke-linejoin="round"/>
      <polygon points="1742,440 1726,440 1742,462" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="2.5" stroke-linejoin="round"/>
      <polygon points="1758,440 1776,440 1758,464" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="2.5" stroke-linejoin="round"/>
      <rect x="1730" y="734" width="42" height="8" rx="2" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="2.5"/>
      <circle cx="1736" cy="738" r="1.8" fill="var(--sk-navy)"/>
      <circle cx="1766" cy="738" r="1.8" fill="var(--sk-navy)"/>
    </g>

    <!-- Fast-only approach girder (t = 2 to 4 s) -->
    <g id="recipe-signal-girder-approach">
      <rect x="622" y="422" width="376" height="16" fill="var(--sk-pale)" stroke="var(--sk-blue-line)" stroke-width="2.5"/>
      <line x1="622" y1="425" x2="998" y2="425" stroke="var(--sk-blue-line)" stroke-width="1.5"/>
      <line x1="622" y1="435" x2="998" y2="435" stroke="var(--sk-blue-line)" stroke-width="1.5"/>
    </g>

    <!-- Solid common floor beam (t = 4 to 8 s) -->
    <g id="recipe-signal-floor-beam">
      <rect x="998" y="420" width="760" height="20" rx="2" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="3.5"/>
      <rect x="998" y="420" width="760" height="5" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2"/>
      <rect x="998" y="435" width="760" height="5" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2"/>
      <rect x="994" y="416" width="8" height="28" rx="2" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="2.5"/>
      <rect x="1752" y="416" width="8" height="28" rx="2" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="2.5"/>
      <!-- Terminus bumper block and stop pads -->
      <rect x="1760" y="422" width="46" height="16" rx="2" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="3"/>
      <rect x="1784" y="388" width="14" height="32" rx="3" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="2.5"/>
      <rect x="1776" y="394" width="8" height="20" rx="2" fill="var(--sk-navy)"/>
      <rect x="1784" y="440" width="14" height="32" rx="3" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="2.5"/>
      <rect x="1776" y="446" width="8" height="20" rx="2" fill="var(--sk-navy)"/>
      <path d="M1798 398 L1808 398 L1808 462 L1798 462" fill="none" stroke="var(--sk-navy)" stroke-width="3" stroke-linejoin="round"/>
      <!-- Rivets and stiffeners built in scene.js -->
      <g id="recipe-signal-beam-rivets"></g>
    </g>
  </g>

  <!-- Layer 4: Axes, script-built ticks, labels, and Hold stage bracket -->
  <g id="recipe-signal-layer-axes">
    <line x1="246" y1="742" x2="246" y2="400" stroke="var(--sk-navy)" stroke-width="4" stroke-linecap="round"/>
    <polygon points="246,400 238,416 254,416" fill="var(--sk-navy)"/>
    <line x1="246" y1="742" x2="1796" y2="742" stroke="var(--sk-navy)" stroke-width="4" stroke-linecap="round"/>
    <polygon points="1804,742 1788,734 1788,750" fill="var(--sk-navy)"/>

    <g id="recipe-signal-axis-ticks"></g>

    <text id="recipe-signal-label-accel" x="0" y="0" transform="translate(149 560) rotate(-90)" text-anchor="middle" font-family="inherit" font-weight="650" font-size="40" fill="var(--sk-navy)">Acceleration m/s²</text>
    <text id="recipe-signal-label-time" x="998" y="842" text-anchor="middle" font-family="inherit" font-weight="650" font-size="40" fill="var(--sk-navy)">Time s</text>

    <g id="recipe-signal-hold-header">
      <line x1="998" y1="370" x2="1374" y2="370" stroke="var(--sk-blue-line)" stroke-width="3" stroke-linecap="round"/>
      <circle cx="998" cy="370" r="3.5" fill="var(--sk-blue-line)"/>
      <circle cx="1374" cy="370" r="3.5" fill="var(--sk-blue-line)"/>
      <text id="recipe-signal-label-hold" x="1186" y="342" text-anchor="middle" font-family="inherit" font-weight="650" font-size="40" fill="var(--sk-navy)">Hold stage</text>
    </g>
  </g>

  <!-- Layer 5: Mounted mechanical elevator floor-mean plaques -->
  <g id="recipe-signal-layer-plaques">
    <g id="recipe-signal-plaque-fast">
      <line x1="1574" y1="379" x2="1574" y2="416" stroke="var(--sk-blue-mid)" stroke-width="3"/>
      <rect x="1564" y="413" width="20" height="7" rx="1.5" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="2"/>
      <rect x="1516" y="279" width="116" height="100" rx="10" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="4"/>
      <rect x="1524" y="287" width="100" height="84" rx="6" fill="none" stroke="var(--sk-pale-border)" stroke-width="2"/>
      <circle cx="1531" cy="294" r="2.5" fill="var(--sk-blue-line)"/>
      <circle cx="1617" cy="294" r="2.5" fill="var(--sk-blue-line)"/>
      <circle cx="1531" cy="364" r="2.5" fill="var(--sk-blue-line)"/>
      <circle cx="1617" cy="364" r="2.5" fill="var(--sk-blue-line)"/>
      <line x1="1544" y1="362" x2="1604" y2="362" stroke="var(--sk-blue-mid)" stroke-width="5" stroke-linecap="round"/>
      <text id="recipe-signal-mean-fast" x="1574" y="345" text-anchor="middle" font-family="inherit" font-weight="650" font-size="60" fill="var(--sk-navy)">6</text>
    </g>

    <g id="recipe-signal-plaque-slow">
      <line x1="1714" y1="379" x2="1714" y2="416" stroke="var(--sk-navy)" stroke-width="3"/>
      <rect x="1704" y="413" width="20" height="7" rx="1.5" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="2"/>
      <rect x="1656" y="279" width="116" height="100" rx="10" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="4"/>
      <rect x="1664" y="287" width="100" height="84" rx="6" fill="none" stroke="var(--sk-pale-border)" stroke-width="2"/>
      <circle cx="1671" cy="294" r="2.5" fill="var(--sk-blue-line)"/>
      <circle cx="1757" cy="294" r="2.5" fill="var(--sk-blue-line)"/>
      <circle cx="1671" cy="364" r="2.5" fill="var(--sk-blue-line)"/>
      <circle cx="1757" cy="364" r="2.5" fill="var(--sk-blue-line)"/>
      <line x1="1684" y1="362" x2="1744" y2="362" stroke="var(--sk-navy)" stroke-width="5" stroke-dasharray="13 8" stroke-linecap="round"/>
      <text id="recipe-signal-mean-slow" x="1714" y="345" text-anchor="middle" font-family="inherit" font-weight="650" font-size="60" fill="var(--sk-navy)">6</text>
    </g>
  </g>

  <!-- Layer 6: Traces, time cursor, and animated particle/token groups -->
  <g id="recipe-signal-layer-traces" clip-path="url(#recipe-signal-clip-plot)">
    <path id="recipe-signal-ghost-slow" d="M246 638 L998 430 L1750 430" fill="none" stroke="var(--sk-pale-border)" stroke-width="3.5" stroke-dasharray="12 10" stroke-linecap="round" stroke-linejoin="round"/>
    <path id="recipe-signal-ghost-fast" d="M246 638 L622 430 L1750 430" fill="none" stroke="var(--sk-pale-border)" stroke-width="3.5" stroke-linecap="round" stroke-linejoin="round"/>

    <path id="recipe-signal-trace-slow" d="M246 638 L998 430 L1750 430" fill="none" stroke="var(--sk-navy)" stroke-width="5" stroke-dasharray="14 9" stroke-linecap="round" stroke-linejoin="round"/>
    <path id="recipe-signal-trace-fast-hold" d="M622 430 L1750 430" fill="none" stroke="var(--sk-blue-mid)" stroke-width="5" stroke-linecap="round"/>
    <path id="recipe-signal-trace-fast-ramp" d="M246 638 L622 430" fill="none" stroke="var(--sk-accent)" stroke-width="5.5" stroke-linecap="round"/>

    <line id="recipe-signal-cursor-line" x1="1750" y1="378" x2="1750" y2="742" stroke="var(--sk-pale-border)" stroke-width="2" stroke-dasharray="6 6"/>

    <g id="recipe-signal-hold-dots"></g>
    <g id="recipe-signal-fly-tokens"></g>
  </g>

  <!-- Layer 7: Hold window trace highlights (inside common beam clip) -->
  <g id="recipe-signal-layer-windows" clip-path="url(#recipe-signal-clip-hold)">
    <line id="recipe-signal-window-fast" x1="998" y1="426" x2="1750" y2="426" stroke="var(--sk-blue-mid)" stroke-width="6" opacity="0"/>
    <line id="recipe-signal-window-slow" x1="998" y1="434" x2="1750" y2="430" stroke="var(--sk-navy)" stroke-width="6" opacity="0"/>
  </g>

  <!-- Layer 8: Two detailed lift cabins riding the traces -->
  <g id="recipe-signal-layer-cabins">
    <!-- Slow lift cabin (underslung carriage gripping bottom rail) -->
    <g id="recipe-signal-cabin-slow" transform="translate(1750 430)">
      <path d="M-12 9 L-18 14 M12 9 L18 14 M0 8 L0 14" fill="none" stroke="var(--sk-navy)" stroke-width="2.5" stroke-linecap="round"/>
      <circle cx="-12" cy="9" r="3" fill="var(--sk-navy)"/>
      <circle cx="12" cy="9" r="3" fill="var(--sk-navy)"/>
      <rect x="-23" y="13" width="46" height="5" rx="2" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="2"/>
      <rect x="-21" y="18" width="42" height="27" rx="4" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="3.5"/>
      <rect x="-19" y="39" width="38" height="4.5" rx="1" fill="var(--sk-blue-band)"/>
      <line x1="0" y1="18" x2="0" y2="39" stroke="var(--sk-navy)" stroke-width="2"/>
      <rect x="-16" y="22" width="12" height="12" rx="2" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2"/>
      <rect x="4" y="22" width="12" height="12" rx="2" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2"/>
      <line x1="-2.5" y1="26" x2="-2.5" y2="32" stroke="var(--sk-blue-line)" stroke-width="1.6" stroke-linecap="round"/>
      <line x1="2.5" y1="26" x2="2.5" y2="32" stroke="var(--sk-blue-line)" stroke-width="1.6" stroke-linecap="round"/>
      <circle cx="-15" cy="36.5" r="1.4" fill="var(--sk-navy)"/>
      <circle cx="15" cy="36.5" r="1.4" fill="var(--sk-navy)"/>
      <rect x="-13" y="45" width="26" height="3.5" rx="1.5" fill="var(--sk-navy)"/>
      <circle cx="0" cy="4" r="4.5" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="3"/>
    </g>

    <!-- Fast lift cabin (upright carriage riding top rail, orange beacon) -->
    <g id="recipe-signal-cabin-fast" transform="translate(1750 430)">
      <circle cx="-12" cy="-9" r="3" fill="var(--sk-navy)"/>
      <circle cx="12" cy="-9" r="3" fill="var(--sk-navy)"/>
      <rect x="-23" y="-14" width="46" height="5" rx="2" fill="var(--sk-blue-deep)" stroke="var(--sk-navy)" stroke-width="2"/>
      <rect x="-21" y="-42" width="42" height="28" rx="4" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="3.5"/>
      <rect x="-19" y="-40" width="38" height="5" rx="1.5" fill="var(--sk-blue-mid)"/>
      <line x1="0" y1="-35" x2="0" y2="-14" stroke="var(--sk-navy)" stroke-width="2"/>
      <rect x="-16" y="-33" width="12" height="13" rx="2" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2"/>
      <rect x="4" y="-33" width="12" height="13" rx="2" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2"/>
      <line x1="-2.5" y1="-26" x2="-2.5" y2="-20" stroke="var(--sk-blue-line)" stroke-width="1.6" stroke-linecap="round"/>
      <line x1="2.5" y1="-26" x2="2.5" y2="-20" stroke="var(--sk-blue-line)" stroke-width="1.6" stroke-linecap="round"/>
      <circle cx="-15" cy="-16.5" r="1.4" fill="var(--sk-blue-line)"/>
      <circle cx="15" cy="-16.5" r="1.4" fill="var(--sk-blue-line)"/>
      <rect x="-15" y="-46" width="30" height="4" rx="2" fill="var(--sk-blue-deep)" stroke="var(--sk-navy)" stroke-width="2"/>
      <path d="M-6 -46 A6 5 0 0 1 6 -46 Z" fill="var(--sk-accent)" stroke="var(--sk-navy)" stroke-width="2"/>
      <circle cx="0" cy="-4" r="4.5" fill="var(--sk-card)" stroke="var(--sk-accent)" stroke-width="3"/>
    </g>
  </g>
</svg>
`;
