JavaScript
FILE: scene.svg.js
const ART = `
<svg xmlns="http://www.w3.org/2000/svg" id="turbine-warning-svg" viewBox="0 236 1920 640" width="1920" height="640">
  <defs>
    <pattern id="turbine-warning-concrete-hatch" width="24" height="24" patternUnits="userSpaceOnUse" patternTransform="rotate(45)">
      <line x1="0" y1="0" x2="0" y2="24" stroke="var(--sk-pale-border)" stroke-width="2" />
    </pattern>

    <clipPath id="turbine-warning-clip-cutaway">
      <rect x="1256" y="236" width="664" height="640" />
    </clipPath>

    <clipPath id="turbine-warning-clip-exciter">
      <rect x="-52" y="256" width="104" height="30" rx="4" />
    </clipPath>

    <clipPath id="turbine-warning-clip-rotor">
      <rect x="-82" y="334" width="164" height="90" />
    </clipPath>

    <clipPath id="turbine-warning-clip-shaft">
      <rect x="-22" y="428" width="44" height="202" />
    </clipPath>

    <clipPath id="turbine-warning-clip-flange">
      <rect x="-36" y="486" width="72" height="16" rx="3" />
    </clipPath>

    <clipPath id="turbine-warning-clip-runner">
      <rect x="-62" y="642" width="124" height="48" />
    </clipPath>

    <clipPath id="turbine-warning-clip-water-in">
      <path d="M1260 626 H1390 A40 36 0 1 1 1390 694 H1260 Z" />
      <ellipse cx="1404" cy="660" rx="39" ry="35" />
      <rect x="1420" y="636" width="68" height="46" />
      <rect x="1610" y="638" width="56" height="44" />
      <ellipse cx="1674" cy="660" rx="24" ry="25" />
    </clipPath>

    <clipPath id="turbine-warning-clip-water-out">
      <path d="M1484 710 H1612 L1616 738 Q1620 768 1656 768 H1920 V860 H1594 Q1476 860 1478 742 Z" />
    </clipPath>
  </defs>

  <!-- ==================== LEFT-CENTER: TRUE-SCALE VIBRATION COMPARISON ==================== -->
  <g id="turbine-warning-chart">
    <!-- Subtle faint guide ticks every 160 um (88 px), no extra numbers -->
    <g stroke="var(--sk-pale-border)" stroke-width="2" stroke-linecap="round">
      <line x1="852" y1="640" x2="1224" y2="640" stroke-dasharray="4 8" />
      <line x1="852" y1="552" x2="1224" y2="552" stroke-dasharray="4 8" />
      <line x1="852" y1="464" x2="1224" y2="464" stroke-dasharray="4 8" />
      <line x1="852" y1="376" x2="1224" y2="376" stroke-dasharray="4 8" />
    </g>

    <!-- Y-axis stem & tick marks (0 to 840+ range) -->
    <line x1="852" y1="340" x2="852" y2="816" stroke="var(--sk-navy)" stroke-width="3" stroke-linecap="round" />
    <g stroke="var(--sk-navy)" stroke-width="3" stroke-linecap="round">
      <line x1="842" y1="816" x2="852" y2="816" />
      <line x1="842" y1="728" x2="852" y2="728" />
      <line x1="844" y1="640" x2="852" y2="640" />
      <line x1="844" y1="552" x2="852" y2="552" />
      <line x1="844" y1="464" x2="852" y2="464" />
      <line x1="844" y1="376" x2="852" y2="376" />
    </g>

    <!-- Column 1: 160 um maximum (height = 88 px, 0.55 px/um) -->
    <path d="M890 816 V734 Q890 728 896 728 H992 Q998 728 998 734 V816 Z"
          fill="var(--sk-pale-strong)" stroke="var(--sk-blue-line)" stroke-width="4" stroke-linejoin="round" />

    <!-- Column 2: 840 um at failure (total height = 462 px = 5.25 x 88 px) -->
    <!-- Base portion within limit (0..160 um, 88 px) -->
    <rect x="1090" y="728" width="108" height="88"
          fill="var(--sk-pale-strong)" stroke="var(--sk-blue-line)" stroke-width="4" stroke-linejoin="round" />
    <!-- Overrun portion above limit (160..840 um, 374 px) -->
    <path id="turbine-warning-overrun-bar"
          d="M1090 728 V360 Q1090 354 1096 354 H1192 Q1198 354 1198 360 V728 Z"
          fill="var(--sk-accent-soft)" stroke="var(--sk-accent)" stroke-width="4" stroke-linejoin="round" />
    <!-- Subtle inner unit-limit marks (2x, 3x, 4x, 5x of 160 um) -->
    <g stroke="var(--sk-accent)" stroke-width="2" stroke-opacity="0.32" stroke-linecap="round">
      <line x1="1096" y1="640" x2="1192" y2="640" />
      <line x1="1096" y1="552" x2="1192" y2="552" />
      <line x1="1096" y1="464" x2="1192" y2="464" />
      <line x1="1096" y1="376" x2="1192" y2="376" />
    </g>

    <!-- Fixed 160 um limit line spanning both bars -->
    <line id="turbine-warning-limit-line" x1="852" y1="728" x2="1226" y2="728"
          stroke="var(--sk-blue-line)" stroke-width="3" stroke-dasharray="10 8" stroke-linecap="round" />
    <circle id="turbine-warning-limit-dot" cx="1226" cy="728" r="5" fill="var(--sk-blue-line)" />

    <!-- Subtle excess height bracket on right edge of 840 um bar (emphasized smoothly on step 2/3) -->
    <path id="turbine-warning-excess-bracket"
          d="M1208 358 H1216 V724 H1208"
          fill="none" stroke="var(--sk-accent)" stroke-width="3" stroke-linecap="round" stroke-linejoin="round" opacity="0.55" />

    <!-- Baseline (0) -->
    <line x1="846" y1="816" x2="1228" y2="816" stroke="var(--sk-navy)" stroke-width="4.5" stroke-linecap="round" />

    <!-- Allowed Column Labels -->
    <text x="944" y="658" text-anchor="middle" font-family="inherit" font-weight="650" fill="var(--sk-navy)"><tspan font-size="56">160</tspan><tspan font-size="38"> &#181;m</tspan><tspan x="944" dy="44" font-size="36">maximum</tspan></text>
    <text x="1144" y="294" text-anchor="middle" font-family="inherit" font-weight="650" fill="var(--sk-navy)"><tspan font-size="56">840</tspan><tspan font-size="38"> &#181;m</tspan><tspan x="1144" dy="42" font-size="36">at failure</tspan></text>
  </g>

  <!-- ==================== RIGHT HALF: TALL CUTAWAY OF UNIT 2 POWERHOUSE ==================== -->
  <g id="turbine-warning-powerhouse" clip-path="url(#turbine-warning-clip-cutaway)">

    <!-- Interior wall backgrounds -->
    <!-- Generator hall interior -->
    <rect x="1298" y="242" width="622" height="206" fill="var(--sk-card)" />
    <!-- Turbine pit interior -->
    <rect x="1356" y="472" width="496" height="116" fill="var(--sk-card)" />

    <!-- Architectural background details inside generator hall -->
    <!-- Crane girder rail -->
    <rect x="1298" y="258" width="622" height="14" fill="var(--sk-pale-strong)" stroke="var(--sk-pale-border)" stroke-width="2" />
    <path d="M1298 272 H1322 L1298 302 Z" fill="var(--sk-pale-strong)" stroke="var(--sk-pale-border)" stroke-width="2" stroke-linejoin="round" />
    <!-- Hall windows (right background) -->
    <g fill="var(--sk-pale)" stroke="var(--sk-pale-border)" stroke-width="2">
      <rect x="1796" y="292" width="52" height="122" rx="4" />
      <line x1="1796" y1="332" x2="1848" y2="332" />
      <line x1="1796" y1="372" x2="1848" y2="372" />
      <line x1="1822" y1="292" x2="1822" y2="414" />
      <rect x="1862" y="292" width="52" height="122" rx="4" />
      <line x1="1862" y1="332" x2="1914" y2="332" />
      <line x1="1862" y1="372" x2="1914" y2="372" />
      <line x1="1888" y1="292" x2="1888" y2="414" />
    </g>
    <!-- Safety handrails around generator pit -->
    <g stroke="var(--sk-pale-border)" stroke-width="2.5" stroke-linecap="round" fill="none">
      <path d="M1304 448 V414 H1362 V448 M1304 430 H1362 M1333 414 V448" />
      <path d="M1734 448 V414 H1814 V448 M1734 430 H1814 M1774 414 V448" />
    </g>
    <!-- Three-phase power busbar cables exiting stator right under windows -->
    <g fill="none" stroke-linecap="round" stroke-linejoin="round">
      <path d="M1724 392 H1752 V426 H1920" stroke="var(--sk-blue-deep)" stroke-width="6" />
      <path d="M1724 406 H1742 V435 H1920" stroke="var(--sk-blue-band)" stroke-width="6" />
      <path d="M1724 420 H1734 V444 H1920" stroke="var(--sk-blue-mid)" stroke-width="5" />
    </g>

    <!-- Concrete powerhouse shell & cut walls -->
    <g id="turbine-warning-concrete">
      <!-- Base pale concrete blocks -->
      <path d="M1260 242 H1298 V448 H1372 V472 H1356 V588 H1454 V612 H1260 Z" fill="var(--sk-pale)" />
      <path d="M1724 448 H1920 V588 H1852 V472 H1724 Z" fill="var(--sk-pale)" />
      <path d="M1642 588 H1920 V768 H1656 Q1620 768 1616 738 L1612 710 H1642 Z" fill="var(--sk-pale)" />
      <path d="M1260 704 H1482 L1478 742 Q1476 860 1594 860 H1920 V876 H1260 Z" fill="var(--sk-pale)" />
      <rect x="1260" y="588" width="204" height="32" fill="var(--sk-pale)" />

      <!-- Diagonal hatching overlay on cut concrete -->
      <path d="M1260 242 H1298 V448 H1372 V472 H1356 V588 H1454 V612 H1260 Z" fill="url(#turbine-warning-concrete-hatch)" />
      <path d="M1724 448 H1920 V588 H1852 V472 H1724 Z" fill="url(#turbine-warning-concrete-hatch)" />
      <path d="M1642 588 H1920 V768 H1656 Q1620 768 1616 738 L1612 710 H1642 Z" fill="url(#turbine-warning-concrete-hatch)" />
      <path d="M1260 704 H1482 L1478 742 Q1476 860 1594 860 H1920 V876 H1260 Z" fill="url(#turbine-warning-concrete-hatch)" />
      <rect x="1260" y="588" width="204" height="32" fill="url(#turbine-warning-concrete-hatch)" />

      <!-- Clean architectural outlines -->
      <g fill="none" stroke="var(--sk-blue-line)" stroke-width="4" stroke-linejoin="round" stroke-linecap="round">
        <path d="M1260 620 V242 H1298 V448 H1372 V472 H1356 V588 H1454 V612" />
        <path d="M1920 448 H1724 V472 H1852 V588 H1920" />
        <path d="M1642 588 H1920" />
        <path d="M1260 876 V704 H1482" />
        <line x1="1260" y1="620" x2="1260" y2="588" />
        <line x1="1300" y1="588" x2="1356" y2="588" />
        <line x1="1298" y1="472" x2="1356" y2="472" />
      </g>
    </g>

    <!-- Water chamber & pipes -->
    <!-- Intake penstock & spiral case water -->
    <g id="turbine-warning-water-in">
      <!-- Outer steel liner walls -->
      <path d="M1260 620 H1388 A48 44 0 0 1 1446 632 H1476 V688 H1446 A48 44 0 0 1 1388 700 H1260 Z"
            fill="var(--sk-blue-deep)" stroke="var(--sk-navy)" stroke-width="4" stroke-linejoin="round" />
      <ellipse cx="1404" cy="660" rx="46" ry="42" fill="var(--sk-blue-deep)" stroke="var(--sk-navy)" stroke-width="4" />
      <ellipse cx="1674" cy="660" rx="32" ry="34" fill="var(--sk-blue-deep)" stroke="var(--sk-navy)" stroke-width="4" />
      <rect x="1612" y="632" width="48" height="56" fill="var(--sk-blue-deep)" stroke="var(--sk-navy)" stroke-width="4" />

      <!-- Pressurized water fill -->
      <rect x="1260" y="627" width="144" height="66" fill="var(--sk-blue-mid)" />
      <ellipse cx="1404" cy="660" rx="38" ry="34" fill="var(--sk-blue-mid)" />
      <rect x="1420" y="638" width="66" height="44" fill="var(--sk-blue-mid)" />
      <rect x="1610" y="639" width="56" height="42" fill="var(--sk-blue-mid)" />
      <ellipse cx="1674" cy="660" rx="23" ry="25" fill="var(--sk-blue-mid)" />

      <!-- Intake pipe flange collar near left cut -->
      <rect x="1308" y="612" width="16" height="96" rx="3" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="3" />
      <g fill="var(--sk-navy)">
        <circle cx="1316" cy="620" r="2.5" />
        <circle cx="1316" cy="636" r="2.5" />
        <circle cx="1316" cy="684" r="2.5" />
        <circle cx="1316" cy="700" r="2.5" />
      </g>
      <rect x="1260" y="614" width="14" height="92" rx="2" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="3" />
    </g>

    <!-- Runner chamber dark water backing -->
    <rect x="1480" y="622" width="136" height="92" fill="var(--sk-blue-deep)" stroke="var(--sk-navy)" stroke-width="4" />

    <!-- Draft tube discharge water (vertical cone + 90-deg elbow out right edge) -->
    <path id="turbine-warning-draft-tube"
          d="M1484 710 H1612 L1616 738 Q1620 768 1656 768 H1920 V860 H1594 Q1476 860 1478 742 Z"
          fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="4" stroke-linejoin="round" />
    <!-- Steel throat liner flange right below runner -->
    <path d="M1476 708 H1488 L1484 742 H1472 Z M1608 708 H1620 L1624 738 H1612 Z"
          fill="var(--sk-blue-deep)" stroke="var(--sk-navy)" stroke-width="2.5" stroke-linejoin="round" />

    <!-- Animated water streamlines (populated/updated cleanly in scene.js) -->
    <g id="turbine-warning-flow-in" clip-path="url(#turbine-warning-clip-water-in)" fill="none" stroke="var(--sk-pale)" stroke-width="3.5" stroke-linecap="round" stroke-linejoin="round">
      <path d="M1284 644 H1308 M1301 638 L1308 644 L1301 650" />
      <path d="M1336 674 H1360 M1353 668 L1360 674 L1353 680" />
      <path d="M1398 637 A24 22 0 0 1 1424 654" />
      <path d="M1678 644 A15 15 0 0 1 1682 674" />
    </g>
    <g id="turbine-warning-flow-out" clip-path="url(#turbine-warning-clip-water-out)" fill="none" stroke="var(--sk-pale)" stroke-width="3.5" stroke-linecap="round" stroke-linejoin="round">
      <path d="M1548 730 V758 M1541 750 L1548 758 L1555 750" />
      <path d="M1676 814 H1708 M1699 807 L1708 814 L1699 821" />
      <path d="M1792 794 H1824 M1815 787 L1824 794 L1815 801" />
      <path d="M1856 838 H1888 M1879 831 L1888 838 L1879 845" />
    </g>

    <!-- Stay vanes / Wicket gates flanking runner inlet -->
    <g id="turbine-warning-wicket-gates" fill="var(--sk-blue-deep)" stroke="var(--sk-navy)" stroke-width="2.5" stroke-linejoin="round">
      <rect x="1456" y="630" width="12" height="58" rx="4" />
      <rect x="1474" y="634" width="10" height="50" rx="4" />
      <rect x="1612" y="634" width="10" height="50" rx="4" />
      <rect x="1628" y="630" width="12" height="58" rx="4" />
    </g>

    <!-- Fixed turbine head cover (bolted intact!) -->
    <g id="turbine-warning-head-cover">
      <path d="M1452 588 H1644 V624 H1614 V630 H1482 V624 H1452 Z"
            fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="4" stroke-linejoin="round" />
      <line x1="1454" y1="604" x2="1642" y2="604" stroke="var(--sk-blue-line)" stroke-width="2.5" />
      <!-- Head cover mounting bolts -->
      <g fill="var(--sk-blue-deep)" stroke="var(--sk-navy)" stroke-width="1.5">
        <rect x="1459" y="582" width="10" height="7" rx="1.5" />
        <rect x="1478" y="582" width="10" height="7" rx="1.5" />
        <rect x="1608" y="582" width="10" height="7" rx="1.5" />
        <rect x="1627" y="582" width="10" height="7" rx="1.5" />
        <rect x="1459" y="618" width="10" height="7" rx="1.5" />
        <rect x="1478" y="618" width="10" height="7" rx="1.5" />
        <rect x="1608" y="618" width="10" height="7" rx="1.5" />
        <rect x="1627" y="618" width="10" height="7" rx="1.5" />
      </g>
    </g>

    <!-- Fixed turbine guide bearing housing (around shaft cavity 1516..1580) -->
    <g id="turbine-warning-guide-bearing">
      <!-- Outer walls leaving center cavity for oscillating shaft -->
      <rect x="1482" y="548" width="38" height="40" rx="3" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="3.5" />
      <rect x="1576" y="548" width="38" height="40" rx="3" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="3.5" />
      <!-- Inner oil pads flanking the shaft -->
      <rect x="1512" y="556" width="8" height="24" rx="2" fill="var(--sk-blue-deep)" stroke="var(--sk-navy)" stroke-width="2" />
      <rect x="1576" y="556" width="8" height="24" rx="2" fill="var(--sk-blue-deep)" stroke="var(--sk-navy)" stroke-width="2" />
      <!-- Lubrication pipe stub on left -->
      <path d="M1482 562 H1456 V588 H1448 V556 H1482 Z" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="2.5" stroke-linejoin="round" />
      <!-- Bearing bolts -->
      <circle cx="1496" cy="558" r="2.8" fill="var(--sk-navy)" />
      <circle cx="1496" cy="578" r="2.8" fill="var(--sk-navy)" />
      <circle cx="1600" cy="558" r="2.8" fill="var(--sk-navy)" />
      <circle cx="1600" cy="578" r="2.8" fill="var(--sk-navy)" />
    </g>

    <!-- Fixed nominal vertical axis dashed reference -->
    <line x1="1548" y1="454" x2="1548" y2="546" stroke="var(--sk-pale-border)" stroke-width="2" stroke-dasharray="6 5" />

    <!-- Fixed generator stator inner air-gap backdrop -->
    <rect x="1450" y="320" width="196" height="118" fill="var(--sk-pale)" />

    <!-- ==================== ROTATING & WOBBLING ASSEMBLY ==================== -->
    <!-- Upper rotor + exciter (very gentle wobble: 0.2 x shaft wobble) -->
    <g id="turbine-warning-rotor-group" transform="translate(1548 0)">
      <!-- Pilot exciter drum -->
      <rect x="-54" y="250" width="108" height="40" rx="8" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="4" />
      <rect x="-54" y="250" width="108" height="10" rx="5" fill="var(--sk-blue-deep)" stroke="var(--sk-navy)" stroke-width="3" />
      <g id="turbine-warning-exciter-notches" clip-path="url(#turbine-warning-clip-exciter)">
        <rect x="-32" y="264" width="10" height="18" rx="2" fill="var(--sk-pale-strong)" />
        <rect x="0" y="264" width="10" height="18" rx="2" fill="var(--sk-pale-strong)" />
        <rect x="32" y="264" width="10" height="18" rx="2" fill="var(--sk-pale-strong)" />
      </g>

      <!-- Generator rotor core -->
      <rect x="-84" y="328" width="168" height="102" rx="4" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="4" />
      <!-- Top & bottom rotor rim rings -->
      <rect x="-84" y="328" width="168" height="10" fill="var(--sk-blue-deep)" stroke="var(--sk-navy)" stroke-width="2.5" />
      <rect x="-84" y="420" width="168" height="10" fill="var(--sk-blue-deep)" stroke="var(--sk-navy)" stroke-width="2.5" />
      <!-- Spinning salient poles (clockwise from above -> front moves right-to-left) -->
      <g id="turbine-warning-rotor-poles" clip-path="url(#turbine-warning-clip-rotor)">
        <rect x="-62" y="340" width="16" height="78" rx="2" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="2" />
        <rect x="-12" y="340" width="18" height="78" rx="2" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="2" />
        <rect x="40" y="340" width="16" height="78" rx="2" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="2" />
      </g>
    </g>

    <!-- Vertical main shaft + coupling flange (1.0 x schematic radial wobble) -->
    <g id="turbine-warning-shaft-group" transform="translate(1548 0)">
      <rect x="-22" y="428" width="44" height="202" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="4" />
      <g id="turbine-warning-shaft-marks" clip-path="url(#turbine-warning-clip-shaft)">
        <rect id="turbine-warning-shaft-stripe" x="-3" y="428" width="6" height="202" fill="var(--sk-blue-mid)" />
      </g>
      <!-- Shaft coupling flange -->
      <rect x="-38" y="486" width="76" height="16" rx="4" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="3.5" />
      <line x1="-38" y1="494" x2="38" y2="494" stroke="var(--sk-navy)" stroke-width="2" />
      <g id="turbine-warning-flange-bolts" clip-path="url(#turbine-warning-clip-flange)">
        <circle cx="-22" cy="494" r="3" fill="var(--sk-navy)" />
        <circle cx="0" cy="494" r="3" fill="var(--sk-navy)" />
        <circle cx="22" cy="494" r="3" fill="var(--sk-navy)" />
      </g>
    </g>

    <!-- Francis Runner (0.5 x schematic wobble) -->
    <g id="turbine-warning-runner-group" transform="translate(1548 0)">
      <!-- Crown cone -->
      <path d="M-40 626 H40 L64 642 H-64 Z" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="3.5" stroke-linejoin="round" />
      <!-- Curved blades moving right-to-left across front face -->
      <g id="turbine-warning-runner-blades" clip-path="url(#turbine-warning-clip-runner)">
        <path d="M-48 642 Q-53 666 -42 690 H-35 Q-45 666 -40 642 Z" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="2.5" stroke-linejoin="round" />
        <path d="M-24 642 Q-29 666 -18 690 H-11 Q-21 666 -16 642 Z" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="2.5" stroke-linejoin="round" />
        <path d="M0 642 Q-5 666 6 690 H13 Q3 666 8 642 Z" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="2.5" stroke-linejoin="round" />
        <path d="M24 642 Q19 666 30 690 H37 Q27 666 32 642 Z" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="2.5" stroke-linejoin="round" />
        <path d="M46 642 Q41 666 52 690 H58 Q48 666 54 642 Z" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="2.5" stroke-linejoin="round" />
      </g>
      <!-- Bottom skirt band -->
      <path d="M-64 690 H64 L62 710 H-62 Z" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="3.5" stroke-linejoin="round" />
      <!-- Hub nut at base of crown -->
      <path d="M-14 690 H14 L0 706 Z" fill="var(--sk-blue-deep)" stroke="var(--sk-navy)" stroke-width="2.5" stroke-linejoin="round" />
    </g>

    <!-- Fixed generator stator shell, core, cooling fins, spider bracket (in front of rotor edges) -->
    <g id="turbine-warning-stator">
      <!-- Upper thrust-bearing spider bracket -->
      <path d="M1390 290 H1706 V314 H1390 Z" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="4" stroke-linejoin="round" />
      <rect x="1504" y="284" width="88" height="32" rx="4" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="3.5" />
      <g fill="var(--sk-navy)">
        <circle cx="1408" cy="302" r="3" />
        <circle cx="1444" cy="302" r="3" />
        <circle cx="1652" cy="302" r="3" />
        <circle cx="1688" cy="302" r="3" />
      </g>

      <!-- Left outer stator wall & cooling fins -->
      <rect x="1372" y="314" width="54" height="134" rx="4" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="4" />
      <g fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="2">
        <rect x="1378" y="328" width="22" height="10" rx="2" />
        <rect x="1378" y="346" width="22" height="10" rx="2" />
        <rect x="1378" y="364" width="22" height="10" rx="2" />
        <rect x="1378" y="382" width="22" height="10" rx="2" />
        <rect x="1378" y="400" width="22" height="10" rx="2" />
        <rect x="1378" y="418" width="22" height="10" rx="2" />
      </g>
      <!-- Left laminated stator core -->
      <rect x="1426" y="326" width="28" height="106" fill="var(--sk-blue-deep)" stroke="var(--sk-navy)" stroke-width="3" />
      <g stroke="var(--sk-blue-line)" stroke-width="2">
        <line x1="1428" y1="344" x2="1452" y2="344" />
        <line x1="1428" y1="362" x2="1452" y2="362" />
        <line x1="1428" y1="380" x2="1452" y2="380" />
        <line x1="1428" y1="398" x2="1452" y2="398" />
        <line x1="1428" y1="416" x2="1452" y2="416" />
      </g>

      <!-- Right outer stator wall & cooling fins -->
      <rect x="1670" y="314" width="54" height="134" rx="4" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="4" />
      <g fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="2">
        <rect x="1696" y="328" width="22" height="10" rx="2" />
        <rect x="1696" y="346" width="22" height="10" rx="2" />
        <rect x="1696" y="364" width="22" height="10" rx="2" />
        <rect x="1696" y="382" width="22" height="10" rx="2" />
        <rect x="1696" y="400" width="22" height="10" rx="2" />
        <rect x="1696" y="418" width="22" height="10" rx="2" />
      </g>
      <!-- Right laminated stator core -->
      <rect x="1642" y="326" width="28" height="106" fill="var(--sk-blue-deep)" stroke="var(--sk-navy)" stroke-width="3" />
      <g stroke="var(--sk-blue-line)" stroke-width="2">
        <line x1="1644" y1="344" x2="1668" y2="344" />
        <line x1="1644" y1="362" x2="1668" y2="362" />
        <line x1="1644" y1="380" x2="1668" y2="380" />
        <line x1="1644" y1="398" x2="1668" y2="398" />
        <line x1="1644" y1="416" x2="1668" y2="416" />
      </g>

      <!-- End-winding coil caps top & bottom of stator core -->
      <path d="M1426 326 A14 10 0 0 1 1454 326 M1642 326 A14 10 0 0 1 1670 326 M1426 432 A14 10 0 0 0 1454 432 M1642 432 A14 10 0 0 0 1670 432"
            fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="2.5" />

      <!-- Lower stator mounting bracket arms (with shaft gap) -->
      <rect x="1426" y="438" width="90" height="18" rx="3" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="3" />
      <rect x="1580" y="438" width="90" height="18" rx="3" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="3" />
      <!-- Stator base tie bolts -->
      <g fill="var(--sk-navy)">
        <circle cx="1414" cy="326" r="3" />
        <circle cx="1414" cy="436" r="3" />
        <circle cx="1682" cy="326" r="3" />
        <circle cx="1682" cy="436" r="3" />
      </g>
    </g>

    <!-- Schematic shaft wobble indicators (peak-to-peak extreme markers + arrows) -->
    <g id="turbine-warning-wobble-indicator" fill="none" stroke="var(--sk-accent)" stroke-linecap="round" stroke-linejoin="round">
      <!-- Vertical extreme envelopes matching +/-5.5 px shaft wobble -->
      <line x1="1520" y1="514" x2="1520" y2="544" stroke-width="2.5" stroke-dasharray="4 4" />
      <line x1="1576" y1="514" x2="1576" y2="544" stroke-width="2.5" stroke-dasharray="4 4" />
      <!-- Left and right horizontal arrows showing radial oscillation -->
      <path d="M1514 529 H1490 M1497 522 L1490 529 L1497 536" stroke-width="3.5" />
      <path d="M1582 529 H1606 M1599 522 L1606 529 L1599 536" stroke-width="3.5" />
    </g>

    <!-- White plate & allowed label: Schematic -->
    <g id="turbine-warning-schematic-label">
      <rect x="1608" y="500" width="204" height="58" rx="10" fill="var(--sk-card)" stroke="var(--sk-accent)" stroke-width="2.5" />
      <text x="1710" y="541" text-anchor="middle" font-family="inherit" font-weight="650" font-size="36" fill="var(--sk-navy)">Schematic</text>
    </g>
  </g>
</svg>
`;
