JavaScript
FILE: scene.svg.js
const ART = `<svg id="why-turns-svg" viewBox="0 236 1920 628" width="1920" height="628" xmlns="http://www.w3.org/2000/svg" stroke-linecap="round" stroke-linejoin="round">
  <defs>
    <clipPath id="why-turns-strip-clip">
      <rect x="118" y="658" width="516" height="178" rx="4"/>
    </clipPath>
    <clipPath id="why-turns-screen-clip">
      <rect x="1280" y="446" width="272" height="128" rx="6"/>
    </clipPath>
  </defs>

  <!-- Room backdrop, baseboard, and ground shadows -->
  <g id="why-turns-room">
    <line x1="780" y1="236" x2="780" y2="822" stroke="var(--sk-pale-border)" stroke-width="1.5" opacity="0.45"/>
    <line x1="1580" y1="236" x2="1580" y2="822" stroke="var(--sk-pale-border)" stroke-width="1.5" opacity="0.45"/>
    <rect x="0" y="822" width="1920" height="16" fill="var(--sk-pale)"/>
    <line x1="0" y1="822" x2="1920" y2="822" stroke="var(--sk-pale-border)" stroke-width="2"/>
    <rect x="0" y="838" width="1920" height="26" fill="var(--sk-pale-strong)"/>
    <line x1="0" y1="838" x2="1920" y2="838" stroke="var(--sk-blue-line)" stroke-width="3.5"/>

    <!-- Flat ground shadow ellipses -->
    <ellipse cx="892" cy="843" rx="132" ry="8" fill="var(--sk-pale-border)" opacity="0.55"/>
    <ellipse cx="1170" cy="843" rx="146" ry="7" fill="var(--sk-pale-border)" opacity="0.55"/>
    <ellipse cx="1518" cy="843" rx="235" ry="8" fill="var(--sk-pale-border)" opacity="0.55"/>
    <ellipse cx="1838" cy="843" rx="62" ry="7" fill="var(--sk-pale-border)" opacity="0.55"/>
  </g>

  <!-- Signal conduit linking amplifier to left strip -->
  <g id="why-turns-floor-conduit">
    <path d="M 1392 818 L 1364 818 Q 1352 818 1352 828 L 1352 830 Q 1352 834 1340 834 L 664 834 Q 652 834 652 822 L 652 812 L 644 812" fill="none" stroke="var(--sk-blue-line)" stroke-width="3.5"/>
    <rect x="644" y="805" width="10" height="14" rx="2" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="2.5"/>
    <rect x="1008" y="829" width="14" height="9" rx="2" fill="var(--sk-pale)" stroke="var(--sk-blue-line)" stroke-width="2"/>
    <rect x="742" y="829" width="14" height="9" rx="2" fill="var(--sk-pale)" stroke="var(--sk-blue-line)" stroke-width="2"/>
  </g>

  <!-- Desk frame, tabletop, and under-desk cable tray -->
  <g id="why-turns-desk">
    <!-- Rear horizontal crossbar -->
    <rect x="1286" y="732" width="452" height="13" rx="3" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="3.5"/>
    <!-- Left cantilevered steel leg -->
    <rect x="1266" y="632" width="22" height="200" rx="3" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="4"/>
    <rect x="1276" y="632" width="12" height="200" fill="var(--sk-pale-strong)"/>
    <rect x="1266" y="632" width="22" height="200" rx="3" fill="none" stroke="var(--sk-navy)" stroke-width="4"/>
    <rect x="1260" y="831" width="34" height="7" rx="3" fill="var(--sk-navy)"/>
    <!-- Left mounting gusset -->
    <polygon points="1220,632 1266,632 1266,658 1244,658" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="3"/>
    <circle cx="1256" cy="645" r="2.8" fill="var(--sk-navy)"/>

    <!-- Right steel leg -->
    <rect x="1736" y="632" width="22" height="200" rx="3" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="4"/>
    <rect x="1746" y="632" width="12" height="200" fill="var(--sk-pale-strong)"/>
    <rect x="1736" y="632" width="22" height="200" rx="3" fill="none" stroke="var(--sk-navy)" stroke-width="4"/>
    <rect x="1730" y="831" width="34" height="7" rx="3" fill="var(--sk-navy)"/>
    <!-- Right mounting gusset -->
    <polygon points="1758,632 1796,632 1776,658 1758,658" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="3"/>
    <circle cx="1768" cy="645" r="2.8" fill="var(--sk-navy)"/>

    <!-- Under-desk cable tray -->
    <g id="why-turns-cable-tray">
      <rect x="1378" y="632" width="8" height="20" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="2.5"/>
      <rect x="1604" y="632" width="8" height="20" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="2.5"/>
      <!-- Coiled cables resting in tray -->
      <path d="M 1418 612 C 1418 648 1444 654 1474 654 C 1510 654 1540 644 1580 652" fill="none" stroke="var(--sk-blue-deep)" stroke-width="4"/>
      <path d="M 1468 768 C 1468 712 1456 686 1462 666" fill="none" stroke="var(--sk-blue-line)" stroke-width="3.5"/>
      <path d="M 1798 612 C 1798 656 1720 656 1618 656" fill="none" stroke="var(--sk-navy)" stroke-width="3"/>
      <!-- Tray body -->
      <rect x="1364" y="648" width="262" height="26" rx="6" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="3.5"/>
      <line x1="1368" y1="654" x2="1622" y2="654" stroke="var(--sk-pale-border)" stroke-width="2"/>
      <rect x="1386" y="658" width="24" height="7" rx="3.5" fill="var(--sk-card)" stroke="var(--sk-blue-line)" stroke-width="2"/>
      <rect x="1428" y="658" width="24" height="7" rx="3.5" fill="var(--sk-card)" stroke="var(--sk-blue-line)" stroke-width="2"/>
      <rect x="1470" y="658" width="24" height="7" rx="3.5" fill="var(--sk-card)" stroke="var(--sk-blue-line)" stroke-width="2"/>
      <rect x="1512" y="658" width="24" height="7" rx="3.5" fill="var(--sk-card)" stroke="var(--sk-blue-line)" stroke-width="2"/>
      <rect x="1554" y="658" width="24" height="7" rx="3.5" fill="var(--sk-card)" stroke="var(--sk-blue-line)" stroke-width="2"/>
      <circle cx="1374" cy="661" r="2.2" fill="var(--sk-navy)"/>
      <circle cx="1616" cy="661" r="2.2" fill="var(--sk-navy)"/>
    </g>

    <!-- Tabletop -->
    <rect x="1176" y="612" width="684" height="20" rx="5" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="4.5"/>
    <rect x="1180" y="623" width="676" height="7" fill="var(--sk-pale-strong)"/>
    <rect x="1176" y="612" width="684" height="20" rx="5" fill="none" stroke="var(--sk-navy)" stroke-width="4.5"/>
    <!-- Cable pass-through grommet -->
    <rect x="1406" y="610" width="24" height="5" rx="2" fill="var(--sk-navy)"/>
  </g>

  <!-- Desk monitor turned toward us -->
  <g id="why-turns-monitor">
    <!-- Stand base and column -->
    <path d="M 1402 588 L 1430 588 L 1436 606 L 1396 606 Z" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="3.5"/>
    <rect x="1410" y="592" width="12" height="10" rx="3" fill="var(--sk-card)" stroke="var(--sk-blue-line)" stroke-width="2"/>
    <rect x="1354" y="604" width="124" height="8" rx="4" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="3.5"/>

    <!-- Outer bezel -->
    <rect x="1266" y="432" width="300" height="158" rx="14" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="4.5"/>
    <!-- Inner screen -->
    <rect x="1280" y="446" width="272" height="128" rx="6" fill="var(--sk-card)" stroke="var(--sk-blue-line)" stroke-width="2.5"/>
    <!-- Screen subtle divider -->
    <line x1="1294" y1="504" x2="1538" y2="504" stroke="var(--sk-pale-border)" stroke-width="2"/>
    <!-- Bezel controls and power LED -->
    <line x1="1492" y1="582" x2="1500" y2="582" stroke="var(--sk-blue-line)" stroke-width="2.5"/>
    <line x1="1508" y1="582" x2="1516" y2="582" stroke="var(--sk-blue-line)" stroke-width="2.5"/>
    <line x1="1524" y1="582" x2="1532" y2="582" stroke="var(--sk-blue-line)" stroke-width="2.5"/>
    <circle cx="1546" cy="582" r="3" fill="var(--sk-blue-mid)"/>

    <!-- Five empty round command keys (no letters) -->
    <g id="why-turns-cmd-keys">
      <g id="why-turns-key-0" transform="translate(1316 538)">
        <circle r="19" fill="var(--sk-pale)" stroke="var(--sk-blue-line)" stroke-width="3"/>
        <circle r="12" fill="var(--sk-card)" stroke="var(--sk-pale-border)" stroke-width="2"/>
      </g>
      <g id="why-turns-key-1" transform="translate(1366 538)">
        <circle r="19" fill="var(--sk-pale)" stroke="var(--sk-blue-line)" stroke-width="3"/>
        <circle r="12" fill="var(--sk-card)" stroke="var(--sk-pale-border)" stroke-width="2"/>
      </g>
      <g id="why-turns-key-2" transform="translate(1416 538)">
        <circle r="19" fill="var(--sk-pale)" stroke="var(--sk-blue-line)" stroke-width="3"/>
        <circle r="12" fill="var(--sk-card)" stroke="var(--sk-pale-border)" stroke-width="2"/>
      </g>
      <g id="why-turns-key-3" transform="translate(1466 538)">
        <circle r="19" fill="var(--sk-pale)" stroke="var(--sk-blue-line)" stroke-width="3"/>
        <circle r="12" fill="var(--sk-card)" stroke="var(--sk-pale-border)" stroke-width="2"/>
      </g>
      <g id="why-turns-key-4" transform="translate(1516 538)">
        <circle r="19" fill="var(--sk-pale)" stroke="var(--sk-blue-line)" stroke-width="3"/>
        <circle r="12" fill="var(--sk-card)" stroke="var(--sk-pale-border)" stroke-width="2"/>
      </g>
    </g>

    <!-- '5 commands' label on monitor (visible Steps 2-3) -->
    <g id="why-turns-label-commands" opacity="0" visibility="hidden">
      <text x="1416" y="489" font-family="inherit" font-size="40" font-weight="650" text-anchor="middle" fill="var(--sk-navy)">5 commands</text>
    </g>
  </g>

  <!-- Articulated desk lamp on far right of desk -->
  <g id="why-turns-lamp">
    <!-- Base -->
    <path d="M 1766 612 L 1840 612 L 1834 598 L 1772 598 Z" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="4"/>
    <rect x="1778" y="592" width="10" height="6" rx="2" fill="var(--sk-navy)"/>
    <rect x="1798" y="586" width="14" height="12" rx="3" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="3"/>
    <!-- Lower parallel arm -->
    <line x1="1802" y1="588" x2="1872" y2="516" stroke="var(--sk-navy)" stroke-width="4"/>
    <line x1="1812" y1="592" x2="1880" y2="522" stroke="var(--sk-blue-line)" stroke-width="3"/>
    <!-- Tension spring detail -->
    <path d="M 1824 574 L 1832 568 L 1828 564 L 1836 558 L 1832 554 L 1840 548" fill="none" stroke="var(--sk-blue-line)" stroke-width="2"/>
    <!-- Elbow joint -->
    <circle cx="1876" cy="518" r="9" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="3.5"/>
    <circle cx="1876" cy="518" r="3" fill="var(--sk-navy)"/>
    <!-- Upper arm -->
    <line x1="1874" y1="510" x2="1842" y2="452" stroke="var(--sk-navy)" stroke-width="4"/>
    <circle cx="1842" cy="452" r="6" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="3"/>
    <!-- Lamp shade & bulb -->
    <path d="M 1844 452 C 1828 450 1814 462 1812 480 L 1854 494 C 1860 476 1858 458 1844 452 Z" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="4"/>
    <ellipse cx="1833" cy="487" rx="22" ry="6" transform="rotate(18 1833 487)" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="3"/>
    <path d="M 1826 485 A 8 8 0 0 0 1840 490" fill="var(--sk-pale)" stroke="var(--sk-blue-line)" stroke-width="2.5"/>
  </g>

  <!-- Potted indoor plant on floor right of desk -->
  <g id="why-turns-plant">
    <g id="why-turns-plant-leaves">
      <g id="why-turns-leaf-0" transform="translate(1832 754)">
        <path d="M 0 0 C -18 -26 -38 -42 -48 -68 C -26 -62 -10 -42 0 0 Z" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="3.5"/>
        <path d="M -2 -4 C -14 -24 -28 -40 -42 -60" fill="none" stroke="var(--sk-pale)" stroke-width="2"/>
      </g>
      <g id="why-turns-leaf-1" transform="translate(1836 754)">
        <path d="M 0 0 C -10 -36 -16 -64 -8 -94 C 8 -68 12 -36 0 0 Z" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="3.5"/>
        <path d="M 0 -4 C -4 -32 -8 -58 -6 -84" fill="none" stroke="var(--sk-pale-border)" stroke-width="2"/>
      </g>
      <g id="why-turns-leaf-2" transform="translate(1842 754)">
        <path d="M 0 0 C 12 -34 26 -60 44 -82 C 42 -54 24 -24 0 0 Z" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="3.5"/>
        <path d="M 2 -4 C 14 -28 26 -50 38 -72" fill="none" stroke="var(--sk-pale)" stroke-width="2"/>
      </g>
      <g id="why-turns-leaf-3" transform="translate(1826 756)">
        <path d="M 0 0 C -26 -10 -48 -14 -64 -32 C -40 -36 -18 -22 0 0 Z" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="3.5"/>
        <path d="M -4 -2 C -24 -10 -40 -16 -54 -28" fill="none" stroke="var(--sk-blue-line)" stroke-width="2"/>
      </g>
      <g id="why-turns-leaf-4" transform="translate(1848 756)">
        <path d="M 0 0 C 22 -14 44 -20 62 -36 C 46 -12 24 -2 0 0 Z" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="3.5"/>
        <path d="M 4 -2 C 22 -12 38 -18 52 -30" fill="none" stroke="var(--sk-blue-line)" stroke-width="2"/>
      </g>
    </g>
    <!-- Soil & ceramic pot -->
    <ellipse cx="1838" cy="756" rx="34" ry="7" fill="var(--sk-navy)"/>
    <path d="M 1802 764 L 1874 764 L 1864 832 L 1812 832 Z" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="4"/>
    <path d="M 1844 764 L 1874 764 L 1864 832 L 1842 832 Z" fill="var(--sk-pale-strong)"/>
    <path d="M 1802 764 L 1874 764 L 1864 832 L 1812 832 Z" fill="none" stroke="var(--sk-navy)" stroke-width="4"/>
    <line x1="1807" y1="794" x2="1869" y2="794" stroke="var(--sk-blue-line)" stroke-width="2.5"/>
    <rect x="1796" y="752" width="84" height="14" rx="4" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="4"/>
    <rect x="1804" y="831" width="68" height="7" rx="3" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="3"/>
  </g>

  <!-- Small benchtop EMG amplifier under desk -->
  <g id="why-turns-amplifier">
    <!-- Rubber feet -->
    <rect x="1404" y="830" width="16" height="8" rx="2" fill="var(--sk-navy)"/>
    <rect x="1504" y="830" width="16" height="8" rx="2" fill="var(--sk-navy)"/>
    <!-- Housing -->
    <path d="M 1392 782 L 1404 768 L 1520 768 L 1530 782 L 1530 830 L 1392 830 Z" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="4"/>
    <polygon points="1392,782 1404,768 1520,768 1530,782" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="3.5"/>
    <!-- Front face plate -->
    <rect x="1402" y="790" width="118" height="32" rx="4" fill="var(--sk-card)" stroke="var(--sk-blue-line)" stroke-width="2"/>
    <!-- Input jacks on left -->
    <circle cx="1416" cy="801" r="5" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="2.5"/>
    <circle cx="1416" cy="801" r="2" fill="var(--sk-navy)"/>
    <circle cx="1416" cy="814" r="5" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="2.5"/>
    <circle cx="1416" cy="814" r="2" fill="var(--sk-navy)"/>
    <!-- Gain dial -->
    <circle cx="1450" cy="806" r="10" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="2.5"/>
    <line x1="1450" y1="806" x2="1455" y2="799" stroke="var(--sk-navy)" stroke-width="2.5"/>
    <!-- Status LED -->
    <circle id="why-turns-amp-led" cx="1474" cy="806" r="4.5" fill="var(--sk-accent)" stroke="var(--sk-navy)" stroke-width="2"/>
    <!-- Ventilation louvers -->
    <line x1="1490" y1="798" x2="1512" y2="798" stroke="var(--sk-blue-line)" stroke-width="2.5"/>
    <line x1="1490" y1="804" x2="1512" y2="804" stroke="var(--sk-blue-line)" stroke-width="2.5"/>
    <line x1="1490" y1="810" x2="1512" y2="810" stroke="var(--sk-blue-line)" stroke-width="2.5"/>
    <line x1="1490" y1="816" x2="1512" y2="816" stroke="var(--sk-blue-line)" stroke-width="2.5"/>
  </g>

  <!-- Foot sliding board -->
  <g id="why-turns-footboard">
    <rect x="1032" y="816" width="272" height="22" rx="5" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="4"/>
    <rect x="1036" y="816" width="264" height="7" rx="2" fill="var(--sk-card)"/>
    <rect x="1032" y="816" width="272" height="22" rx="5" fill="none" stroke="var(--sk-navy)" stroke-width="4"/>
    <!-- Guide groove -->
    <line x1="1054" y1="829" x2="1282" y2="829" stroke="var(--sk-blue-line)" stroke-width="3"/>
    <!-- End bumpers -->
    <rect x="1028" y="812" width="12" height="26" rx="3" fill="var(--sk-navy)"/>
    <rect x="1296" y="812" width="12" height="26" rx="3" fill="var(--sk-navy)"/>
    <circle cx="1048" cy="829" r="2.2" fill="var(--sk-navy)"/>
    <circle cx="1288" cy="829" r="2.2" fill="var(--sk-navy)"/>
  </g>

  <!-- Office chair with castors -->
  <g id="why-turns-chair">
    <!-- Rear castor -->
    <g id="why-turns-castor-left" transform="translate(794 824)">
      <circle r="12" fill="var(--sk-navy)"/>
      <circle r="5" fill="var(--sk-pale)"/>
      <path d="M -13 -2 C -13 -14 10 -16 12 -4 L 6 -2 Z" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="3"/>
    </g>
    <!-- Center castor -->
    <g id="why-turns-castor-mid" transform="translate(892 824)">
      <circle r="12" fill="var(--sk-navy)"/>
      <circle r="5" fill="var(--sk-pale)"/>
      <path d="M -12 -2 C -12 -14 12 -14 12 -2 Z" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="3"/>
    </g>
    <!-- Front castor -->
    <g id="why-turns-castor-right" transform="translate(990 824)">
      <circle r="12" fill="var(--sk-navy)"/>
      <circle r="5" fill="var(--sk-pale)"/>
      <path d="M -12 -4 C -10 -16 13 -14 13 -2 L -6 -2 Z" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="3"/>
    </g>

    <!-- 5-star base legs & central hub -->
    <path d="M 880 792 L 794 812 L 798 820 L 892 804 L 986 820 L 990 812 L 904 792 Z" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="3.5"/>
    <rect x="883" y="776" width="18" height="36" rx="4" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="3.5"/>
    <!-- Pneumatic cylinder -->
    <rect x="885" y="712" width="14" height="66" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="3.5"/>
    <!-- Under-seat mechanism & height lever -->
    <rect x="850" y="698" width="82" height="18" rx="4" fill="var(--sk-blue-deep)" stroke="var(--sk-navy)" stroke-width="3.5"/>
    <line x1="932" y1="712" x2="962" y2="718" stroke="var(--sk-navy)" stroke-width="3.5"/>
    <rect x="958" y="713" width="16" height="8" rx="3" fill="var(--sk-navy)"/>
    <!-- Tension knob -->
    <rect x="898" y="716" width="14" height="10" rx="3" fill="var(--sk-navy)"/>

    <!-- Backrest spine & pad -->
    <path d="M 852 706 L 814 706 Q 798 706 796 688 L 790 612" fill="none" stroke="var(--sk-navy)" stroke-width="11"/>
    <path d="M 852 706 L 814 706 Q 798 706 796 688 L 790 612" fill="none" stroke="var(--sk-pale-strong)" stroke-width="4"/>
    <path d="M 780 540 C 774 540 772 548 774 562 L 784 644 C 786 654 794 656 806 654 L 816 652 C 824 650 826 642 824 632 L 812 552 C 810 542 802 538 780 540 Z" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="4"/>
    <path d="M 792 552 L 802 642" fill="none" stroke="var(--sk-pale-border)" stroke-width="2.5"/>
    <circle cx="792" cy="614" r="3" fill="var(--sk-navy)"/>

    <!-- Seat cushion -->
    <path d="M 812 680 C 812 672 820 668 834 668 L 986 668 C 1002 668 1008 674 1008 684 L 1006 694 C 1004 700 996 702 984 702 L 826 702 C 816 702 812 696 812 688 Z" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="4"/>
    <line x1="822" y1="686" x2="998" y2="686" stroke="var(--sk-pale-border)" stroke-width="2.5"/>
  </g>

  <!-- Seated person (side view, facing right) -->
  <g id="why-turns-person">
    <!-- Far stationary leg (background) -->
    <g id="why-turns-far-leg">
      <path d="M 904 646 L 1036 646 C 1054 646 1066 658 1066 676 L 1044 798 L 1008 798 L 1018 686 L 904 686 Z" fill="var(--sk-blue-deep)" stroke="var(--sk-navy)" stroke-width="4"/>
      <!-- Far shoe planted on floor -->
      <path d="M 1006 798 L 1044 798 L 1066 818 C 1074 824 1074 834 1062 836 L 998 836 C 992 836 990 830 994 822 Z" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="4"/>
      <line x1="996" y1="830" x2="1068" y2="830" stroke="var(--sk-pale)" stroke-width="3"/>
    </g>

    <!-- Upper body breathing group -->
    <g id="why-turns-upper-body">
      <!-- Far arm resting -->
      <path d="M 918 552 L 976 600 L 1044 606 C 1054 607 1056 618 1046 620 L 966 620 L 912 574 Z" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="4"/>

      <!-- Torso & shirt -->
      <path d="M 848 534 C 858 518 880 512 908 514 C 928 516 942 530 946 552 L 950 644 C 950 662 938 672 918 674 L 856 674 C 836 674 826 660 828 640 L 836 566 C 838 550 842 542 848 534 Z" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="4.5"/>
      <!-- Shirt seam & collar -->
      <path d="M 874 516 L 906 534 L 920 518" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="3.5"/>
      <path d="M 878 550 L 872 668" fill="none" stroke="var(--sk-blue-band)" stroke-width="2.5"/>
      <rect x="910" y="564" width="22" height="20" rx="3" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="2.5"/>

      <!-- Head & neck -->
      <g id="why-turns-head">
        <!-- Neck -->
        <path d="M 884 494 L 912 496 L 910 524 L 882 522 Z" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="4"/>
        <!-- Face profile -->
        <path d="M 878 468 C 878 446 896 436 916 438 C 930 440 938 450 938 464 L 946 474 C 948 477 945 480 939 480 L 938 492 C 937 500 928 504 916 504 L 896 502 C 884 500 878 488 878 468 Z" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="4"/>
        <!-- Hair -->
        <path d="M 876 476 C 868 468 868 450 878 440 C 890 428 914 428 930 436 C 940 442 942 450 936 454 C 924 452 910 450 898 456 C 890 460 892 472 886 478 Z" fill="var(--sk-navy)" stroke="var(--sk-navy)" stroke-width="3"/>
        <!-- Ear -->
        <path d="M 888 470 C 882 470 882 482 889 482" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="3"/>
        <!-- Eye, brow, calm mouth -->
        <path d="M 922 460 L 933 459" stroke="var(--sk-navy)" stroke-width="2.5"/>
        <circle cx="928" cy="467" r="2.8" fill="var(--sk-navy)"/>
        <path d="M 936 490 Q 928 492 924 490" fill="none" stroke="var(--sk-navy)" stroke-width="2.5"/>
      </g>

      <!-- Near arm resting comfortably on armrest -->
      <g id="why-turns-near-arm">
        <path d="M 874 548 C 884 538 900 542 908 556 L 930 606 L 1004 606 C 1012 606 1016 614 1014 622 C 1012 628 1004 630 994 630 L 916 630 C 906 630 898 624 894 614 L 870 568 C 866 560 868 552 874 548 Z" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="4"/>
        <!-- Sleeve cuff -->
        <rect x="986" y="606" width="14" height="24" rx="3" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="3"/>
        <!-- Hand -->
        <path d="M 1000 609 L 1024 609 C 1034 609 1038 616 1034 622 C 1030 627 1018 628 1000 627 Z" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="3.5"/>
        <line x1="1014" y1="617" x2="1028" y2="617" stroke="var(--sk-pale-border)" stroke-width="2"/>
      </g>
    </g>

    <!-- Chair near-side armrest (over torso/below forearm) -->
    <g id="why-turns-chair-armrest">
      <rect x="896" y="636" width="14" height="44" rx="3" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="3.5"/>
      <rect x="866" y="626" width="90" height="13" rx="6" fill="var(--sk-navy)"/>
    </g>

    <!-- Active lower leg (transformed by 2-link IK in scene.js) -->
    <g id="why-turns-lower-leg" transform="translate(1078 656)">
      <!-- Bare calf below rolled trouser cuff -->
      <path d="M -20 4 C -24 28 -28 54 -22 80 C -18 100 -14 116 -12 134 L 12 134 C 14 106 16 74 18 38 C 19 20 18 8 16 2 Z" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="4"/>
      <!-- Calf gastrocnemius contour -->
      <path d="M -18 28 C -23 48 -20 68 -12 86" fill="none" stroke="var(--sk-pale-border)" stroke-width="2.5"/>
      <!-- Upper surface electrode on calf -->
      <g id="why-turns-elec-top" transform="translate(-14 48)">
        <rect x="-11" y="-9" width="22" height="18" rx="6" fill="var(--sk-accent-soft)" stroke="var(--sk-accent)" stroke-width="3"/>
        <circle r="4.5" fill="var(--sk-accent)" stroke="var(--sk-navy)" stroke-width="2"/>
      </g>
      <!-- Lower surface electrode on calf -->
      <g id="why-turns-elec-bot" transform="translate(-12 78)">
        <rect x="-11" y="-9" width="22" height="18" rx="6" fill="var(--sk-accent-soft)" stroke="var(--sk-accent)" stroke-width="3"/>
        <circle r="4.5" fill="var(--sk-accent)" stroke="var(--sk-navy)" stroke-width="2"/>
      </g>
    </g>

    <!-- Active foot & sneaker (glides flush on footboard at y=816) -->
    <g id="why-turns-foot" transform="translate(1055 794)">
      <!-- Ribbed sock -->
      <path d="M -13 -16 L 13 -16 L 15 4 L -15 4 Z" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="3.5"/>
      <line x1="-11" y1="-10" x2="11" y2="-10" stroke="var(--sk-blue-line)" stroke-width="2"/>
      <!-- Sneaker upper -->
      <path d="M -18 0 L 16 0 L 42 10 C 52 14 54 22 44 22 L -20 22 C -26 22 -26 12 -22 6 Z" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="4"/>
      <!-- Toe cap & sole -->
      <path d="M 32 10 C 46 12 52 17 48 22 L 26 22 Z" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="3"/>
      <rect x="-24" y="16" width="74" height="6" rx="3" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="3"/>
      <!-- Laces -->
      <line x1="12" y1="4" x2="18" y2="8" stroke="var(--sk-card)" stroke-width="2.5"/>
      <line x1="18" y1="7" x2="24" y2="11" stroke="var(--sk-card)" stroke-width="2.5"/>
      <line x1="24" y1="10" x2="30" y2="14" stroke="var(--sk-card)" stroke-width="2.5"/>
    </g>

    <!-- Active near thigh with rolled-up trouser cuff (pivots at hip 906,662) -->
    <g id="why-turns-near-thigh" transform="translate(906 662)">
      <path d="M -26 -24 L 152 -22 C 166 -22 174 -12 174 2 C 174 16 164 26 150 26 L -20 28 C -40 28 -48 16 -46 0 C -44 -16 -38 -24 -26 -24 Z" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="4.5"/>
      <!-- Trouser crease -->
      <line x1="-8" y1="2" x2="136" y2="2" stroke="var(--sk-blue-deep)" stroke-width="2.5"/>
      <!-- Rolled-up trouser cuff -->
      <path d="M 140 -26 L 166 -26 C 174 -26 178 -14 178 2 C 178 18 174 30 166 30 L 140 30 C 134 30 132 18 132 2 C 132 -14 134 -26 140 -26 Z" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="4"/>
      <line x1="154" y1="-22" x2="154" y2="26" stroke="var(--sk-blue-line)" stroke-width="2.5"/>
    </g>
  </g>

  <!-- Dynamic electrode lead cables from calf to EMG amplifier (updated in scene.js) -->
  <g id="why-turns-emg-cables">
    <path id="why-turns-cable-top" d="M 1064 704 C 1150 752 1280 784 1392 801" fill="none" stroke="var(--sk-accent)" stroke-width="3"/>
    <path id="why-turns-cable-bot" d="M 1066 734 C 1152 778 1282 798 1392 814" fill="none" stroke="var(--sk-navy)" stroke-width="3"/>
  </g>

  <!-- Left unscaled signal strip (x 108-644, y 598-844) -->
  <g id="why-turns-strip">
    <!-- Outer instrument frame -->
    <rect x="108" y="598" width="536" height="246" rx="14" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="4.5"/>
    <!-- Top header bar -->
    <path d="M 108 612 Q 108 598 122 598 L 630 598 Q 644 598 644 612 L 644 654 L 108 654 Z" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="4.5"/>
    <!-- Recording indicator dot & unscaled channel bars -->
    <circle id="why-turns-rec-dot" cx="136" cy="626" r="7" fill="var(--sk-accent)" stroke="var(--sk-navy)" stroke-width="2"/>
    <line x1="156" y1="626" x2="210" y2="626" stroke="var(--sk-blue-line)" stroke-width="4"/>
    <line x1="222" y1="626" x2="248" y2="626" stroke="var(--sk-pale-border)" stroke-width="4"/>

    <!-- 'Schematic' plate & label -->
    <rect x="424" y="603" width="210" height="46" rx="10" fill="var(--sk-card)" stroke="var(--sk-pale-border)" stroke-width="2.5"/>
    <text x="529" y="639" font-family="inherit" font-size="40" font-weight="650" text-anchor="middle" fill="var(--sk-navy)">Schematic</text>

    <!-- Clipped signal viewport -->
    <g clip-path="url(#why-turns-strip-clip)">
      <!-- Subtle unscaled grid -->
      <line x1="118" y1="748" x2="634" y2="748" stroke="var(--sk-pale-border)" stroke-width="2" stroke-dasharray="6 6"/>
      <line x1="220" y1="660" x2="220" y2="836" stroke="var(--sk-pale-strong)" stroke-width="2"/>
      <line x1="324" y1="660" x2="324" y2="836" stroke="var(--sk-pale-strong)" stroke-width="2"/>
      <line x1="428" y1="660" x2="428" y2="836" stroke="var(--sk-pale-strong)" stroke-width="2"/>
      <line x1="532" y1="660" x2="532" y2="836" stroke="var(--sk-pale-strong)" stroke-width="2"/>

      <!-- Unscaled EMG waveform (populated in scene.js setup) -->
      <path id="why-turns-wave-bg" d="" fill="none" stroke="var(--sk-pale-border)" stroke-width="3"/>
      <path id="why-turns-wave-fg" d="" fill="none" stroke="var(--sk-blue-mid)" stroke-width="4"/>

      <!-- Small reversal markers where curve changes direction (Step 3 only, populated in setup) -->
      <g id="why-turns-reversals" opacity="0" visibility="hidden"></g>

      <!-- Sweeping cursor -->
      <g id="why-turns-cursor" transform="translate(124 0)">
        <line x1="0" y1="660" x2="0" y2="834" stroke="var(--sk-navy)" stroke-width="2.5" stroke-dasharray="6 5"/>
        <polygon points="-7,660 7,660 0,671" fill="var(--sk-navy)"/>
        <circle id="why-turns-cursor-dot" cx="0" cy="748" r="7" fill="var(--sk-accent)" stroke="var(--sk-card)" stroke-width="2.5"/>
      </g>
    </g>
  </g>

  <!-- Floating study labels with white plates -->
  <g id="why-turns-labels">
    <!-- '3 participants' tag (Steps 1-3) -->
    <g id="why-turns-tag-participants">
      <rect x="968" y="436" width="282" height="54" rx="12" fill="var(--sk-card)" stroke="var(--sk-pale-border)" stroke-width="2.5"/>
      <text x="1109" y="476" font-family="inherit" font-size="40" font-weight="650" text-anchor="middle" fill="var(--sk-navy)">3 participants</text>
    </g>

    <!-- 'Mean 90%' fixed tag (Steps 2-3 only) -->
    <g id="why-turns-tag-mean90" opacity="0" visibility="hidden">
      <rect x="1590" y="436" width="218" height="118" rx="14" fill="var(--sk-card)" stroke="var(--sk-blue-line)" stroke-width="3.5"/>
      <rect x="1590" y="450" width="8" height="90" rx="4" fill="var(--sk-accent)"/>
      <text x="1703" y="482" font-family="inherit" font-size="40" font-weight="650" text-anchor="middle" fill="var(--sk-navy)">Mean</text>
      <text x="1703" y="538" font-family="inherit" font-size="56" font-weight="650" text-anchor="middle" fill="var(--sk-navy)">90%</text>
    </g>
  </g>
</svg>`;

JavaScript
FILE: scene.js
Scene.register('why-turns', {
  setup(api) {
    const svg = api.slide;
    const ns = 'http://www.w3.org/2000/svg';

    const state = {
      step: 1,
      prevStep: 0,
      fromU: 0.5,
      nearThigh: svg.querySelector('#why-turns-near-thigh'),
      lowerLeg: svg.querySelector('#why-turns-lower-leg'),
      foot: svg.querySelector('#why-turns-foot'),
      upperBody: svg.querySelector('#why-turns-upper-body'),
      head: svg.querySelector('#why-turns-head'),
      cableTop: svg.querySelector('#why-turns-cable-top'),
      cableBot: svg.querySelector('#why-turns-cable-bot'),
      ampLed: svg.querySelector('#why-turns-amp-led'),
      recDot: svg.querySelector('#why-turns-rec-dot'),
      waveBg: svg.querySelector('#why-turns-wave-bg'),
      waveFg: svg.querySelector('#why-turns-wave-fg'),
      cursor: svg.querySelector('#why-turns-cursor'),
      cursorDot: svg.querySelector('#why-turns-cursor-dot'),
      reversalsGroup: svg.querySelector('#why-turns-reversals'),
      labelCommands: svg.querySelector('#why-turns-label-commands'),
      tagMean90: svg.querySelector('#why-turns-tag-mean90'),
      cmdKeys: [],
      leaves: [],
      wavePoints: [],
      reversals: [],
      reversalEls: [],
    };

    for (let i = 0; i < 5; i++) {
      const g = svg.querySelector(`#why-turns-key-${i}`);
      const circles = g ? g.querySelectorAll('circle') : [];
      state.cmdKeys.push({
        group: g,
        outer: circles[0] || null,
        inner: circles[1] || null,
      });
    }

    const leafOrigins = [
      [1832, 754, 5.4, 2.2, 0.0],
      [1836, 754, 6.2, 1.8, 1.3],
      [1842, 754, 5.8, 2.4, 2.6],
      [1826, 756, 7.1, 1.7, 0.8],
      [1848, 756, 6.7, 1.9, 2.0],
    ];
    for (let i = 0; i < leafOrigins.length; i++) {
      const el = svg.querySelector(`#why-turns-leaf-${i}`);
      if (el) {
        state.leaves.push({
          el,
          x: leafOrigins[i][0],
          y: leafOrigins[i][1],
          period: leafOrigins[i][2],
          amp: leafOrigins[i][3],
          phase: leafOrigins[i][4],
        });
      }
    }

    // Build an unscaled, illustrative muscle-signal strip with clear local reversals
    const xStart = 124;
    const xEnd = 628;
    const yMid = 748;
    const numSamples = 180;

    function signalY(frac) {
      // Two clear muscle activation bursts with distinct local reversals
      const burst1 = Math.exp(-Math.pow((frac - 0.24) / 0.16, 2));
      const burst2 = Math.exp(-Math.pow((frac - 0.74) / 0.17, 2));
      const env = 0.18 + 0.82 * Math.max(burst1, burst2);
      const carrier =
        Math.sin(frac * Math.PI * 13.5 + 0.3) * 0.68 +
        Math.sin(frac * Math.PI * 22.0 - 0.8) * 0.32;
      return yMid - carrier * env * 68;
    }

    const pts = [];
    for (let i = 0; i <= numSamples; i++) {
      const frac = i / numSamples;
      const x = xStart + frac * (xEnd - xStart);
      const y = signalY(frac);
      pts.push({ x, y, frac });
    }
    state.wavePoints = pts;

    // Build full background trace path
    let dFull = `M ${pts[0].x.toFixed(1)} ${pts[0].y.toFixed(1)}`;
    for (let i = 1; i < pts.length; i++) {
      dFull += ` L ${pts[i].x.toFixed(1)} ${pts[i].y.toFixed(1)}`;
    }
    if (state.waveBg) state.waveBg.setAttribute('d', dFull);
    if (state.waveFg) state.waveFg.setAttribute('d', dFull);

    // Detect local extrema (slope sign changes) and create small reversal markers
    const revs = [];
    for (let i = 2; i < pts.length - 2; i++) {
      const dyPrev = pts[i].y - pts[i - 1].y;
      const dyNext = pts[i + 1].y - pts[i].y;
      const isPeak = dyPrev <= 0 && dyNext > 0;
      const isValley = dyPrev >= 0 && dyNext < 0;
      if (isPeak || isValley) {
        const amp = Math.abs(pts[i].y - yMid);
        if (amp > 14) {
          revs.push({
            x: pts[i].x,
            y: pts[i].y,
            frac: pts[i].frac,
            dir: isPeak ? -1 : 1, // -1 = top peak, +1 = bottom valley
          });
        }
      }
    }
    state.reversals = revs;

    if (state.reversalsGroup) {
      state.reversalsGroup.innerHTML = '';
      for (let i = 0; i < revs.length; i++) {
        const r = revs[i];
        const g = document.createElementNS(ns, 'g');

        const tick = document.createElementNS(ns, 'line');
        tick.setAttribute('x1', r.x.toFixed(1));
        tick.setAttribute('y1', (r.y + r.dir * 6).toFixed(1));
        tick.setAttribute('x2', r.x.toFixed(1));
        tick.setAttribute('y2', (r.y + r.dir * 16).toFixed(1));
        tick.setAttribute('stroke', 'var(--sk-accent)');
        tick.setAttribute('stroke-width', '2.5');

        const dot = document.createElementNS(ns, 'circle');
        dot.setAttribute('cx', r.x.toFixed(1));
        dot.setAttribute('cy', r.y.toFixed(1));
        dot.setAttribute('r', '4.8');
        dot.setAttribute('fill', 'var(--sk-accent)');
        dot.setAttribute('stroke', 'var(--sk-card)');
        dot.setAttribute('stroke-width', '2');

        g.appendChild(tick);
        g.appendChild(dot);
        state.reversalsGroup.appendChild(g);
        state.reversalEls.push({ g, dot, tick, x: r.x, y: r.y });
      }
    }

    this._state = state;
  },

  _legU(step, t, stepStarted) {
    // Even illustrative oscillation (period 4.8s)
    // u = 0 => flexed, u = 1 => extended
    // Step 1 starts flexing (heading toward 0), Step 2 extends (heading toward 1), Step 3 flexes again
    const omega = (Math.PI * 2) / 4.8;
    const basePhase = step === 2 ? Math.PI * 1.15 : Math.PI * 0.2;
    const elapsed = Math.max(0, t - stepStarted);
    return 0.5 + 0.5 * Math.cos(omega * elapsed + basePhase);
  },

  step(n, api) {
    const s = this._state;
    if (!s) return;
    const prev = s.step;
    const tNow = api && typeof api.stepStarted === 'number' ? api.stepStarted : 0;

    if (s.prevStep > 0 && prev !== n) {
      s.fromU = this._legU(prev, tNow, s._lastStepStarted || 0);
    } else {
      s.fromU = this._legU(n, tNow, tNow);
    }

    s.prevStep = prev;
    s.step = n;
    s._lastStepStarted = tNow;
  },

  draw(api, t, dt) {
    const s = this._state;
    if (!s) return;

    const step = s.step || 1;
    const stepStarted = typeof api.stepStarted === 'number' ? api.stepStarted : 0;
    const sinceStep = Math.max(0, t - stepStarted);

    // Smooth step blend for leg phase so transitions never jump
    const blend = Math.min(1, sinceStep / 0.55);
    const smoothBlend = blend * blend * (3 - 2 * blend);
    const targetU = this._legU(step, t, stepStarted);
    const u = s.prevStep > 0 && s.prevStep !== step
      ? s.fromU + (targetU - s.fromU) * smoothBlend
      : targetU;

    // 1. Main motion: 2-link IK for seated leg sliding flush on foot board
    const HIP_X = 906;
    const HIP_Y = 662;
    const L1 = 172;
    const L2 = 138;
    const ANKLE_Y = 794;
    const ankleX = 1055 + u * 112; // slides 112 px smoothly on board

    const dx = ankleX - HIP_X;
    const dy = ANKLE_Y - HIP_Y;
    const dist = Math.hypot(dx, dy);
    const clampedD = Math.min(L1 + L2 - 2, Math.max(Math.abs(L1 - L2) + 2, dist));
    const baseAng = Math.atan2(dy, dx);
    const cosAlpha = (L1 * L1 + clampedD * clampedD - L2 * L2) / (2 * L1 * clampedD);
    const alpha = Math.acos(Math.max(-1, Math.min(1, cosAlpha)));
    const thighRad = baseAng - alpha;
    const thighDeg = (thighRad * 180) / Math.PI;

    const kneeX = HIP_X + L1 * Math.cos(thighRad);
    const kneeY = HIP_Y + L1 * Math.sin(thighRad);

    const legRad = Math.atan2(-(ankleX - kneeX), ANKLE_Y - kneeY);
    const legDeg = (legRad * 180) / Math.PI;

    if (s.nearThigh) {
      s.nearThigh.setAttribute('transform', `translate(${HIP_X} ${HIP_Y}) rotate(${thighDeg.toFixed(2)})`);
    }
    if (s.lowerLeg) {
      s.lowerLeg.setAttribute('transform', `translate(${kneeX.toFixed(2)} ${kneeY.toFixed(2)}) rotate(${legDeg.toFixed(2)})`);
    }
    if (s.foot) {
      const toeTilt = -u * 2.5;
      s.foot.setAttribute('transform', `translate(${ankleX.toFixed(2)} ${ANKLE_Y}) rotate(${toeTilt.toFixed(2)})`);
    }

    // Update dynamic electrode lead cables from moving calf to amplifier jacks
    const cosL = Math.cos(legRad);
    const sinL = Math.sin(legRad);
    const e1x = kneeX + (-14) * cosL - 48 * sinL;
    const e1y = kneeY + (-14) * sinL + 48 * cosL;
    const e2x = kneeX + (-12) * cosL - 78 * sinL;
    const e2y = kneeY + (-12) * sinL + 78 * cosL;

    const sag = 24 - u * 8;
    if (s.cableTop) {
      const c1x = (e1x + 1392) * 0.45;
      const c1y = Math.max(e1y, 760) + sag;
      const c2x = (e1x + 1392) * 0.72;
      const c2y = 796 + sag * 0.35;
      s.cableTop.setAttribute(
        'd',
        `M ${e1x.toFixed(1)} ${e1y.toFixed(1)} C ${c1x.toFixed(1)} ${c1y.toFixed(1)} ${c2x.toFixed(1)} ${c2y.toFixed(1)} 1392 801`
      );
    }
    if (s.cableBot) {
      const c1x = (e2x + 1392) * 0.46;
      const c1y = Math.max(e2y, 774) + sag * 0.9;
      const c2x = (e2x + 1392) * 0.74;
      const c2y = 810 + sag * 0.3;
      s.cableBot.setAttribute(
        'd',
        `M ${e2x.toFixed(1)} ${e2y.toFixed(1)} C ${c1x.toFixed(1)} ${c1y.toFixed(1)} ${c2x.toFixed(1)} ${c2y.toFixed(1)} 1392 814`
      );
    }

    // 2. Consequence motion: sweeping unscaled cursor across signal strip
    const sweepPeriod = 6.8;
    const cursorFrac = (t % sweepPeriod) / sweepPeriod;
    const pts = s.wavePoints;
    const exactIdx = cursorFrac * (pts.length - 1);
    const idx0 = Math.floor(exactIdx);
    const idx1 = Math.min(pts.length - 1, idx0 + 1);
    const f = exactIdx - idx0;
    const curX = pts[idx0].x + (pts[idx1].x - pts[idx0].x) * f;
    const curY = pts[idx0].y + (pts[idx1].y - pts[idx0].y) * f;

    if (s.cursor) {
      s.cursor.setAttribute('transform', `translate(${curX.toFixed(1)} 0)`);
    }
    if (s.cursorDot) {
      s.cursorDot.setAttribute('cy', curY.toFixed(1));
    }

    // Draw fresh foreground trace up to cursor position
    if (s.waveFg && pts.length > 1) {
      let dFg = `M ${pts[0].x.toFixed(1)} ${pts[0].y.toFixed(1)}`;
      for (let i = 1; i <= idx0; i++) {
        dFg += ` L ${pts[i].x.toFixed(1)} ${pts[i].y.toFixed(1)}`;
      }
      dFg += ` L ${curX.toFixed(1)} ${curY.toFixed(1)}`;
      s.waveFg.setAttribute('d', dFg);
    }

    // Amplifier LED & strip recording dot subtle pulse with live signal magnitude
    const sigMag = Math.min(1, Math.abs(curY - 748) / 56);
    if (s.ampLed) {
      s.ampLed.setAttribute('opacity', (0.45 + 0.55 * sigMag).toFixed(2));
    }
    if (s.recDot) {
      const pulse = 0.55 + 0.45 * Math.sin(t * 3.2);
      s.recDot.setAttribute('opacity', pulse.toFixed(2));
    }

    // Step 2+: Show '5 commands', 'Mean 90%', and light one command key in turn
    const showStep2 = step >= 2;
    const fade2 = showStep2 ? Math.min(1, (step === 2 ? sinceStep : 1) / 0.35) : 0;

    if (s.labelCommands) {
      s.labelCommands.setAttribute('visibility', showStep2 ? 'visible' : 'hidden');
      s.labelCommands.setAttribute('opacity', fade2.toFixed(2));
    }
    if (s.tagMean90) {
      s.tagMean90.setAttribute('visibility', showStep2 ? 'visible' : 'hidden');
      s.tagMean90.setAttribute('opacity', fade2.toFixed(2));
    }

    const activeKeyIdx = showStep2 ? Math.floor((t / 1.35) % 5) : -1;
    for (let i = 0; i < s.cmdKeys.length; i++) {
      const key = s.cmdKeys[i];
      const isLit = i === activeKeyIdx;
      if (key.outer) {
        key.outer.setAttribute('fill', isLit ? 'var(--sk-accent-soft)' : 'var(--sk-pale)');
        key.outer.setAttribute('stroke', isLit ? 'var(--sk-accent)' : 'var(--sk-blue-line)');
        key.outer.setAttribute('stroke-width', isLit ? '4' : '3');
      }
      if (key.inner) {
        key.inner.setAttribute('fill', isLit ? 'var(--sk-accent)' : 'var(--sk-card)');
        key.inner.setAttribute('stroke', isLit ? 'var(--sk-accent)' : 'var(--sk-pale-border)');
      }
    }

    // Step 3: Show small marks where the curve changes direction, pulsing as cursor sweeps past
    const showStep3 = step >= 3;
    const fade3 = showStep3 ? Math.min(1, sinceStep / 0.35) : 0;
    if (s.reversalsGroup) {
      s.reversalsGroup.setAttribute('visibility', showStep3 ? 'visible' : 'hidden');
      s.reversalsGroup.setAttribute('opacity', fade3.toFixed(2));
    }
    if (showStep3) {
      for (let i = 0; i < s.reversalEls.length; i++) {
        const rev = s.reversalEls[i];
        const distToCursor = Math.abs(curX - rev.x);
        const near = distToCursor < 18 ? 1 - distToCursor / 18 : 0;
        const rSize = 4.6 + near * 2.8;
        rev.dot.setAttribute('r', rSize.toFixed(2));
      }
    }

    // 3. Quiet ambient movements: breathing torso, gentle head micro-nod, swaying plant leaves
    const breathY = Math.sin((t * Math.PI * 2) / 4.2) * 2.2;
    if (s.upperBody) {
      s.upperBody.setAttribute('transform', `translate(0 ${breathY.toFixed(2)})`);
    }
    if (s.head) {
      const headTilt = Math.sin((t * Math.PI * 2) / 5.7 + 0.6) * 1.4;
      s.head.setAttribute('transform', `rotate(${headTilt.toFixed(2)} 898 514)`);
    }
    for (let i = 0; i < s.leaves.length; i++) {
      const lf = s.leaves[i];
      const sway = Math.sin((t * Math.PI * 2) / lf.period + lf.phase) * lf.amp;
      lf.el.setAttribute('transform', `translate(${lf.x} ${lf.y}) rotate(${sway.toFixed(2)})`);
    }
  },

  dispose() {
    this._state = null;
  },
});

JSON
FILE: layout.json
{
  "p1": { "x": 108, "y": 250, "w": 650 },
  "p2": { "x": 940, "y": 250, "w": 870 },
  "p3": { "x": 108, "y": 398, "w": 650 }
}
