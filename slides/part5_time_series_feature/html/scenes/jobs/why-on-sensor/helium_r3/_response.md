JavaScript
FILE: scene.svg.js
const ART = `
<svg id="why-on-sensor-svg" viewBox="0 236 1920 628" xmlns="http://www.w3.org/2000/svg">
  <defs>
    <clipPath id="why-on-sensor-plot-clip">
      <rect x="136" y="652" width="408" height="162" rx="4"/>
    </clipPath>
    <clipPath id="why-on-sensor-mems-clip">
      <rect x="794" y="564" width="200" height="150" rx="6"/>
    </clipPath>
    <clipPath id="why-on-sensor-pcb-clip">
      <rect x="732" y="514" width="952" height="244" rx="14"/>
    </clipPath>
    <pattern id="why-on-sensor-cut-hatch" width="12" height="12" patternUnits="userSpaceOnUse" patternTransform="rotate(45)">
      <line x1="0" y1="0" x2="0" y2="12" stroke="var(--sk-navy)" stroke-width="2.5"/>
    </pattern>
  </defs>

  <g id="why-on-sensor-backdrop">
    <rect x="0" y="236" width="1920" height="628" fill="#f2f6fb"/>
    <line x1="1208" y1="452" x2="1208" y2="838" stroke="var(--sk-pale-border)" stroke-width="2.5" stroke-dasharray="10 10"/>
    <polygon points="1200,806 1216,806 1208,793" fill="var(--sk-blue-line)"/>
  </g>

  <g id="why-on-sensor-bench">
    <rect x="0" y="838" width="1920" height="26" fill="var(--sk-pale-strong)"/>
    <line x1="0" y1="838" x2="1920" y2="838" stroke="var(--sk-navy)" stroke-width="4" stroke-linecap="round"/>
    <path d="M40 864 L54 846 M140 864 L154 846 M240 864 L254 846 M340 864 L354 846 M440 864 L454 846 M540 864 L554 846 M640 864 L654 846 M740 864 L754 846 M840 864 L854 846 M940 864 L954 846 M1040 864 L1054 846 M1140 864 L1154 846 M1240 864 L1254 846 M1340 864 L1354 846 M1440 864 L1454 846 M1540 864 L1554 846 M1640 864 L1654 846 M1740 864 L1754 846 M1840 864 L1854 846" stroke="var(--sk-pale-border)" stroke-width="2.5" stroke-linecap="round"/>
    <ellipse id="why-on-sensor-card-shadow" cx="338" cy="838" rx="224" ry="5" fill="var(--sk-pale-border)" opacity="0.5"/>
    <ellipse id="why-on-sensor-mount-shadow" cx="1208" cy="838" rx="600" ry="7" fill="var(--sk-pale-border)" opacity="0.55"/>
  </g>

  <g id="why-on-sensor-schematic-label">
    <line x1="231" y1="626" x2="231" y2="636" stroke="var(--sk-blue-line)" stroke-width="3" stroke-linecap="round"/>
    <rect x="108" y="572" width="246" height="54" rx="10" fill="var(--sk-card)" stroke="var(--sk-pale-border)" stroke-width="2.5"/>
    <text x="231" y="613" font-family="inherit" font-weight="650" font-size="40" text-anchor="middle" fill="var(--sk-navy)">Schematic</text>
  </g>

  <g id="why-on-sensor-schematic-card">
    <rect x="108" y="636" width="460" height="200" rx="16" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="4" stroke-linejoin="round"/>
    <rect x="122" y="650" width="432" height="172" rx="10" fill="var(--sk-pale)" opacity="0.35"/>

    <g id="why-on-sensor-trace-grid">
      <line x1="140" y1="686" x2="536" y2="686" stroke="var(--sk-pale-border)" stroke-width="1.8" stroke-dasharray="6 6"/>
      <line x1="140" y1="736" x2="540" y2="736" stroke="var(--sk-pale-border)" stroke-width="2.2"/>
      <line x1="140" y1="786" x2="536" y2="786" stroke="var(--sk-pale-border)" stroke-width="1.8" stroke-dasharray="6 6"/>
      <line x1="206" y1="660" x2="206" y2="812" stroke="var(--sk-pale-border)" stroke-width="1.8" stroke-dasharray="6 6"/>
      <line x1="272" y1="660" x2="272" y2="812" stroke="var(--sk-pale-border)" stroke-width="1.8" stroke-dasharray="6 6"/>
      <line x1="338" y1="660" x2="338" y2="812" stroke="var(--sk-pale-border)" stroke-width="1.8" stroke-dasharray="6 6"/>
      <line x1="404" y1="660" x2="404" y2="812" stroke="var(--sk-pale-border)" stroke-width="1.8" stroke-dasharray="6 6"/>
      <line x1="470" y1="660" x2="470" y2="812" stroke="var(--sk-pale-border)" stroke-width="1.8" stroke-dasharray="6 6"/>
      <path d="M138 662 L138 812 L542 812" fill="none" stroke="var(--sk-navy)" stroke-width="3" stroke-linecap="round" stroke-linejoin="round"/>
      <polyline points="132,670 138,658 144,670" fill="none" stroke="var(--sk-navy)" stroke-width="2.8" stroke-linecap="round" stroke-linejoin="round"/>
      <polyline points="532,806 544,812 532,818" fill="none" stroke="var(--sk-navy)" stroke-width="2.8" stroke-linecap="round" stroke-linejoin="round"/>
    </g>

    <g id="why-on-sensor-window-frame">
      <rect x="272" y="662" width="132" height="148" rx="6" fill="var(--sk-pale-strong)" stroke="var(--sk-blue-line)" stroke-width="3" stroke-dasharray="9 6"/>
      <path d="M272 678 V662 H288 M388 662 H404 V678 M272 794 V810 H288 M388 810 H404 V794" fill="none" stroke="var(--sk-navy)" stroke-width="3.8" stroke-linecap="round" stroke-linejoin="round"/>
    </g>

    <g id="why-on-sensor-window-focus" opacity="0" visibility="hidden">
      <rect x="272" y="662" width="132" height="148" rx="6" fill="var(--sk-accent-soft)" opacity="0.45"/>
      <rect x="272" y="662" width="132" height="148" rx="6" fill="none" stroke="var(--sk-accent)" stroke-width="3.5" stroke-dasharray="10 6"/>
      <path d="M272 680 V662 H292 M384 662 H404 V680 M272 792 V810 H292 M384 810 H404 V792" fill="none" stroke="var(--sk-accent)" stroke-width="4.5" stroke-linecap="round" stroke-linejoin="round"/>
      <path d="M272 652 H404" stroke="var(--sk-accent)" stroke-width="3.5" stroke-linecap="round"/>
      <line x1="272" y1="646" x2="272" y2="658" stroke="var(--sk-accent)" stroke-width="3" stroke-linecap="round"/>
      <line x1="404" y1="646" x2="404" y2="658" stroke="var(--sk-accent)" stroke-width="3" stroke-linecap="round"/>
    </g>

    <g id="why-on-sensor-trace-wave" clip-path="url(#why-on-sensor-plot-clip)">
      <polyline id="why-on-sensor-trace-path" fill="none" stroke="var(--sk-blue-mid)" stroke-width="4.5" stroke-linecap="round" stroke-linejoin="round"
        points="140,736 151,715 162,699.6 173,694 184,699.6 195,715 206,736 217,757 228,772.4 239,778 250,772.4 261,757 272,736 283,715 294,699.6 305,694 316,699.6 327,715 338,736 349,757 360,772.4 371,778 382,772.4 393,757 404,736 415,715 426,699.6 437,694 448,699.6 459,715 470,736 481,757 492,772.4 503,778 514,772.4 525,757 536,736"/>
    </g>

    <g id="why-on-sensor-trace-samples">
      <circle cx="272" cy="736" r="4" fill="var(--sk-card)" stroke="var(--sk-blue-line)" stroke-width="2.5"/>
      <circle cx="283" cy="715" r="4" fill="var(--sk-card)" stroke="var(--sk-blue-line)" stroke-width="2.5"/>
      <circle cx="294" cy="699.6" r="4" fill="var(--sk-card)" stroke="var(--sk-blue-line)" stroke-width="2.5"/>
      <circle cx="305" cy="694" r="4" fill="var(--sk-card)" stroke="var(--sk-blue-line)" stroke-width="2.5"/>
      <circle cx="316" cy="699.6" r="4" fill="var(--sk-card)" stroke="var(--sk-blue-line)" stroke-width="2.5"/>
      <circle cx="327" cy="715" r="4" fill="var(--sk-card)" stroke="var(--sk-blue-line)" stroke-width="2.5"/>
      <circle cx="338" cy="736" r="4" fill="var(--sk-card)" stroke="var(--sk-blue-line)" stroke-width="2.5"/>
      <circle cx="349" cy="757" r="4" fill="var(--sk-card)" stroke="var(--sk-blue-line)" stroke-width="2.5"/>
      <circle cx="360" cy="772.4" r="4" fill="var(--sk-card)" stroke="var(--sk-blue-line)" stroke-width="2.5"/>
      <circle cx="371" cy="778" r="4" fill="var(--sk-card)" stroke="var(--sk-blue-line)" stroke-width="2.5"/>
      <circle cx="382" cy="772.4" r="4" fill="var(--sk-card)" stroke="var(--sk-blue-line)" stroke-width="2.5"/>
      <circle cx="393" cy="757" r="4" fill="var(--sk-card)" stroke="var(--sk-blue-line)" stroke-width="2.5"/>
      <circle cx="404" cy="736" r="4" fill="var(--sk-card)" stroke="var(--sk-blue-line)" stroke-width="2.5"/>
    </g>

    <g id="why-on-sensor-cursor-group" transform="translate(206 0)">
      <line x1="0" y1="654" x2="0" y2="812" stroke="var(--sk-accent)" stroke-width="3.5" stroke-linecap="round"/>
      <polygon points="-8,650 8,650 0,662" fill="var(--sk-accent)"/>
      <polygon points="-7,816 7,816 0,806" fill="var(--sk-accent)"/>
      <circle id="why-on-sensor-cursor-dot" cx="0" cy="736" r="8.5" fill="var(--sk-accent)" stroke="var(--sk-card)" stroke-width="3"/>
    </g>
  </g>

  <g id="why-on-sensor-mount-base">
    <rect x="604" y="810" width="1208" height="28" rx="6" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="4" stroke-linejoin="round"/>
    <rect x="606" y="810" width="1204" height="12" rx="4" fill="var(--sk-pale-strong)"/>
    <line x1="616" y1="826" x2="1800" y2="826" stroke="var(--sk-pale-border)" stroke-width="2.5" stroke-linecap="round"/>

    <g id="why-on-sensor-base-bolts">
      <rect x="622" y="803" width="14" height="7" rx="2" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="2"/>
      <rect x="780" y="803" width="14" height="7" rx="2" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="2"/>
      <rect x="950" y="803" width="14" height="7" rx="2" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="2"/>
      <rect x="1120" y="803" width="14" height="7" rx="2" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="2"/>
      <rect x="1282" y="803" width="14" height="7" rx="2" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="2"/>
      <rect x="1452" y="803" width="14" height="7" rx="2" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="2"/>
      <rect x="1622" y="803" width="14" height="7" rx="2" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="2"/>
      <rect x="1780" y="803" width="14" height="7" rx="2" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="2"/>
      <circle cx="629" cy="831" r="3" fill="var(--sk-blue-line)"/>
      <circle cx="1787" cy="831" r="3" fill="var(--sk-blue-line)"/>
    </g>

    <g id="why-on-sensor-guide-rail">
      <rect x="688" y="790" width="1040" height="18" rx="4" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="3.5" stroke-linejoin="round"/>
      <line x1="696" y1="799" x2="1720" y2="799" stroke="var(--sk-blue-line)" stroke-width="3" stroke-linecap="round"/>
      <rect x="676" y="784" width="16" height="26" rx="3" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="3"/>
      <rect x="1724" y="784" width="16" height="26" rx="3" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="3"/>
      <circle cx="684" cy="797" r="3" fill="var(--sk-pale)"/>
      <circle cx="1732" cy="797" r="3" fill="var(--sk-pale)"/>
    </g>
  </g>

  <g id="why-on-sensor-tower-left">
    <polygon points="646,748 674,808 646,808" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="3.5" stroke-linejoin="round"/>
    <rect x="608" y="594" width="38" height="214" rx="6" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="4" stroke-linejoin="round"/>
    <rect x="604" y="582" width="46" height="14" rx="4" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="3.5"/>
    <line x1="620" y1="604" x2="620" y2="796" stroke="var(--sk-pale-border)" stroke-width="2.5" stroke-linecap="round"/>
    <rect x="646" y="606" width="10" height="20" rx="3" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="2.8"/>
    <rect x="646" y="686" width="10" height="20" rx="3" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="2.8"/>
    <circle cx="631" cy="616" r="4.5" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2.5"/>
    <circle cx="631" cy="696" r="4.5" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2.5"/>
    <circle cx="631" cy="756" r="4.5" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2.5"/>
    <circle cx="631" cy="788" r="4.5" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2.5"/>
    <rect x="604" y="800" width="52" height="10" rx="2" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="3"/>
  </g>

  <g id="why-on-sensor-tower-right">
    <polygon points="1770,748 1742,808 1770,808" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="3.5" stroke-linejoin="round"/>
    <rect x="1770" y="594" width="38" height="214" rx="6" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="4" stroke-linejoin="round"/>
    <rect x="1766" y="582" width="46" height="14" rx="4" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="3.5"/>
    <line x1="1796" y1="604" x2="1796" y2="796" stroke="var(--sk-pale-border)" stroke-width="2.5" stroke-linecap="round"/>
    <rect x="1760" y="606" width="10" height="20" rx="3" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="2.8"/>
    <rect x="1760" y="686" width="10" height="20" rx="3" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="2.8"/>
    <circle cx="1785" cy="616" r="4.5" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2.5"/>
    <circle cx="1785" cy="696" r="4.5" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2.5"/>
    <circle cx="1785" cy="756" r="4.5" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2.5"/>
    <circle cx="1785" cy="788" r="4.5" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2.5"/>
    <rect x="1760" y="800" width="52" height="10" rx="2" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="3"/>
  </g>

  <g id="why-on-sensor-motion-indicators">
    <g id="why-on-sensor-arrow-left">
      <line x1="654" y1="556" x2="710" y2="556" stroke="var(--sk-blue-line)" stroke-width="3.2" stroke-linecap="round"/>
      <polyline points="665,548 652,556 665,564" fill="none" stroke="var(--sk-blue-line)" stroke-width="3.2" stroke-linecap="round" stroke-linejoin="round"/>
      <polyline points="699,548 712,556 699,564" fill="none" stroke="var(--sk-blue-line)" stroke-width="3.2" stroke-linecap="round" stroke-linejoin="round"/>
    </g>
    <g id="why-on-sensor-arrow-right">
      <line x1="1706" y1="556" x2="1762" y2="556" stroke="var(--sk-blue-line)" stroke-width="3.2" stroke-linecap="round"/>
      <polyline points="1717,548 1704,556 1717,564" fill="none" stroke="var(--sk-blue-line)" stroke-width="3.2" stroke-linecap="round" stroke-linejoin="round"/>
      <polyline points="1751,548 1764,556 1751,564" fill="none" stroke="var(--sk-blue-line)" stroke-width="3.2" stroke-linecap="round" stroke-linejoin="round"/>
    </g>
  </g>

  <g id="why-on-sensor-springs-left">
    <line x1="654" y1="616" x2="722" y2="616" stroke="var(--sk-pale-border)" stroke-width="7" stroke-linecap="round"/>
    <line x1="654" y1="696" x2="722" y2="696" stroke="var(--sk-pale-border)" stroke-width="7" stroke-linecap="round"/>
    <path id="why-on-sensor-spring-lt" d="M656 616 H662 L666 602 L674 630 L682 602 L690 630 L698 602 L706 630 L710 616 H716" fill="none" stroke="var(--sk-navy)" stroke-width="4" stroke-linecap="round" stroke-linejoin="round"/>
    <path id="why-on-sensor-spring-lb" d="M656 696 H662 L666 682 L674 710 L682 682 L690 710 L698 682 L706 710 L710 696 H716" fill="none" stroke="var(--sk-navy)" stroke-width="4" stroke-linecap="round" stroke-linejoin="round"/>
  </g>

  <g id="why-on-sensor-springs-right">
    <line x1="1694" y1="616" x2="1762" y2="616" stroke="var(--sk-pale-border)" stroke-width="7" stroke-linecap="round"/>
    <line x1="1694" y1="696" x2="1762" y2="696" stroke="var(--sk-pale-border)" stroke-width="7" stroke-linecap="round"/>
    <path id="why-on-sensor-spring-rt" d="M1700 616 H1706 L1710 602 L1718 630 L1726 602 L1734 630 L1742 602 L1750 630 L1754 616 H1760" fill="none" stroke="var(--sk-navy)" stroke-width="4" stroke-linecap="round" stroke-linejoin="round"/>
    <path id="why-on-sensor-spring-rb" d="M1700 696 H1706 L1710 682 L1718 710 L1726 682 L1734 710 L1742 682 L1750 710 L1754 696 H1760" fill="none" stroke="var(--sk-navy)" stroke-width="4" stroke-linecap="round" stroke-linejoin="round"/>
  </g>

  <g id="why-on-sensor-carriage" transform="translate(0 0)">

    <g id="why-on-sensor-slide-blocks">
      <rect x="854" y="772" width="44" height="14" rx="2" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="3"/>
      <rect x="836" y="782" width="80" height="22" rx="5" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="3.5"/>
      <circle cx="852" cy="793" r="3.5" fill="var(--sk-pale)"/>
      <circle cx="900" cy="793" r="3.5" fill="var(--sk-pale)"/>
      <rect x="1518" y="772" width="44" height="14" rx="2" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="3"/>
      <rect x="1500" y="782" width="80" height="22" rx="5" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="3.5"/>
      <circle cx="1516" cy="793" r="3.5" fill="var(--sk-pale)"/>
      <circle cx="1564" cy="793" r="3.5" fill="var(--sk-pale)"/>
    </g>

    <g id="why-on-sensor-clamps">
      <rect x="716" y="592" width="22" height="130" rx="5" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="3.5"/>
      <rect x="708" y="606" width="10" height="20" rx="3" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="2.8"/>
      <rect x="708" y="686" width="10" height="20" rx="3" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="2.8"/>
      <circle cx="727" cy="604" r="3.5" fill="var(--sk-card)"/>
      <circle cx="727" cy="710" r="3.5" fill="var(--sk-card)"/>

      <rect x="1678" y="592" width="22" height="130" rx="5" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="3.5"/>
      <rect x="1698" y="606" width="10" height="20" rx="3" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="2.8"/>
      <rect x="1698" y="686" width="10" height="20" rx="3" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="2.8"/>
      <circle cx="1689" cy="604" r="3.5" fill="var(--sk-card)"/>
      <circle cx="1689" cy="710" r="3.5" fill="var(--sk-card)"/>
    </g>

    <g id="why-on-sensor-pcb">
      <rect x="732" y="754" width="952" height="18" rx="6" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="4" stroke-linejoin="round"/>
      <rect x="732" y="514" width="952" height="244" rx="14" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="4.5" stroke-linejoin="round"/>
      <rect x="746" y="528" width="924" height="216" rx="8" fill="none" stroke="var(--sk-pale-border)" stroke-width="2.2" stroke-dasharray="14 8"/>

      <g id="why-on-sensor-pcb-screws">
        <circle cx="752" cy="536" r="8" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2.8"/>
        <path d="M747 536 H757 M752 531 V541" stroke="var(--sk-blue-line)" stroke-width="2.2" stroke-linecap="round"/>
        <circle cx="752" cy="738" r="8" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2.8"/>
        <path d="M747 738 H757 M752 733 V743" stroke="var(--sk-blue-line)" stroke-width="2.2" stroke-linecap="round"/>
        <circle cx="1664" cy="536" r="8" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2.8"/>
        <path d="M1659 536 H1669 M1664 531 V541" stroke="var(--sk-blue-line)" stroke-width="2.2" stroke-linecap="round"/>
        <circle cx="1664" cy="738" r="8" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2.8"/>
        <path d="M1659 738 H1669 M1664 733 V743" stroke="var(--sk-blue-line)" stroke-width="2.2" stroke-linecap="round"/>
      </g>

      <g id="why-on-sensor-pcb-passives">
        <rect x="1294" y="534" width="32" height="14" rx="3" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="2"/>
        <rect x="1294" y="534" width="8" height="14" rx="2" fill="var(--sk-blue-mid)"/>
        <rect x="1318" y="534" width="8" height="14" rx="2" fill="var(--sk-blue-mid)"/>

        <rect x="1282" y="562" width="14" height="24" rx="3" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="2"/>
        <rect x="1282" y="562" width="14" height="6" rx="1.5" fill="var(--sk-blue-band)"/>
        <rect x="1282" y="580" width="14" height="6" rx="1.5" fill="var(--sk-blue-band)"/>

        <rect x="1314" y="562" width="14" height="24" rx="3" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="2"/>
        <rect x="1314" y="562" width="14" height="6" rx="1.5" fill="var(--sk-blue-band)"/>
        <rect x="1314" y="580" width="14" height="6" rx="1.5" fill="var(--sk-blue-band)"/>

        <rect x="1318" y="704" width="46" height="28" rx="10" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2.5"/>
        <rect x="1326" y="711" width="30" height="14" rx="5" fill="var(--sk-pale-strong)" stroke="var(--sk-blue-line)" stroke-width="1.8"/>

        <rect x="1248" y="694" width="14" height="22" rx="3" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="2"/>
        <rect x="1248" y="694" width="14" height="6" rx="1.5" fill="var(--sk-blue-mid)"/>
        <rect x="1248" y="710" width="14" height="6" rx="1.5" fill="var(--sk-blue-mid)"/>

        <rect x="780" y="758" width="48" height="14" rx="3" fill="var(--sk-blue-line)"/>
        <rect x="850" y="758" width="48" height="14" rx="3" fill="var(--sk-blue-line)"/>
        <rect x="1420" y="758" width="48" height="14" rx="3" fill="var(--sk-blue-line)"/>
      </g>
    </g>

    <g id="why-on-sensor-copper-tracks">
      <path d="M1240 596 H1272 L1284 584 V574 H1342 L1356 596 H1380" fill="none" stroke="var(--sk-blue-line)" stroke-width="3.8" stroke-linecap="round" stroke-linejoin="round"/>
      <path d="M1240 616 H1380" fill="none" stroke="var(--sk-blue-line)" stroke-width="3.8" stroke-linecap="round"/>
      <path id="why-on-sensor-clock-pulse" d="M1240 616 H1380" fill="none" stroke="var(--sk-card)" stroke-width="3" stroke-dasharray="10 26" stroke-linecap="round" opacity="0.7"/>
      <path d="M1240 636 H1380" fill="none" stroke="var(--sk-blue-line)" stroke-width="5.5" stroke-linecap="round"/>
      <path d="M1240 656 H1380" fill="none" stroke="var(--sk-blue-line)" stroke-width="3.8" stroke-linecap="round"/>
      <path d="M1240 676 H1346 L1358 688 V696 H1380" fill="none" stroke="var(--sk-blue-line)" stroke-width="3.8" stroke-linecap="round" stroke-linejoin="round"/>

      <path d="M1660 596 H1670 M1660 636 H1672 M1660 676 H1670" fill="none" stroke="var(--sk-pale-border)" stroke-width="3" stroke-linecap="round"/>
      <path d="M760 556 H744 M760 636 H744 M760 716 H744" fill="none" stroke="var(--sk-pale-border)" stroke-width="3" stroke-linecap="round"/>
      <path d="M1437 522 V516 M1521 522 V516 M1605 522 V516" fill="none" stroke="var(--sk-pale-border)" stroke-width="2.5" stroke-linecap="round"/>

      <circle cx="1272" cy="596" r="5" fill="var(--sk-card)" stroke="var(--sk-blue-line)" stroke-width="2.5"/>
      <circle cx="1356" cy="596" r="5" fill="var(--sk-card)" stroke="var(--sk-blue-line)" stroke-width="2.5"/>
      <circle cx="1268" cy="676" r="5" fill="var(--sk-card)" stroke="var(--sk-blue-line)" stroke-width="2.5"/>
      <circle cx="1346" cy="676" r="5" fill="var(--sk-card)" stroke="var(--sk-blue-line)" stroke-width="2.5"/>
      <circle cx="1364" cy="718" r="5" fill="var(--sk-card)" stroke="var(--sk-blue-line)" stroke-width="2.5"/>
      <circle cx="1255" cy="716" r="5" fill="var(--sk-card)" stroke="var(--sk-blue-line)" stroke-width="2.5"/>
    </g>

    <g id="why-on-sensor-motion-sensor">
      <g id="why-on-sensor-sensor-pins">
        <rect x="750" y="591" width="16" height="10" rx="2" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2.5"/>
        <rect x="750" y="611" width="16" height="10" rx="2" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2.5"/>
        <rect x="750" y="631" width="16" height="10" rx="2" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2.5"/>
        <rect x="750" y="651" width="16" height="10" rx="2" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2.5"/>
        <rect x="750" y="671" width="16" height="10" rx="2" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2.5"/>

        <rect x="1224" y="591" width="16" height="10" rx="2" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2.5"/>
        <rect x="1224" y="611" width="16" height="10" rx="2" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2.5"/>
        <rect x="1224" y="631" width="16" height="10" rx="2" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2.5"/>
        <rect x="1224" y="651" width="16" height="10" rx="2" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2.5"/>
        <rect x="1224" y="671" width="16" height="10" rx="2" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2.5"/>

        <rect x="794" y="522" width="12" height="14" rx="2" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2.2"/>
        <rect x="836" y="522" width="12" height="14" rx="2" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2.2"/>
        <rect x="878" y="522" width="12" height="14" rx="2" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2.2"/>
        <rect x="920" y="522" width="12" height="14" rx="2" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2.2"/>
        <rect x="962" y="522" width="12" height="14" rx="2" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2.2"/>
        <rect x="1046" y="522" width="12" height="14" rx="2" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2.2"/>
        <rect x="1088" y="522" width="12" height="14" rx="2" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2.2"/>
        <rect x="1130" y="522" width="12" height="14" rx="2" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2.2"/>
        <rect x="1172" y="522" width="12" height="14" rx="2" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2.2"/>

        <rect x="794" y="736" width="12" height="14" rx="2" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2.2"/>
        <rect x="836" y="736" width="12" height="14" rx="2" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2.2"/>
        <rect x="878" y="736" width="12" height="14" rx="2" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2.2"/>
        <rect x="920" y="736" width="12" height="14" rx="2" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2.2"/>
        <rect x="962" y="736" width="12" height="14" rx="2" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2.2"/>
      </g>

      <rect x="764" y="534" width="462" height="204" rx="14" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="4.5" stroke-linejoin="round"/>
      <rect x="774" y="544" width="442" height="184" rx="10" fill="url(#why-on-sensor-cut-hatch)" opacity="0.28"/>
      <rect x="780" y="550" width="430" height="172" rx="8" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="3.2" stroke-linejoin="round"/>
      <polygon points="764,562 764,534 794,534 780,550" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="2.5" stroke-linejoin="round"/>
      <circle cx="778" cy="548" r="4.5" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2"/>

      <g id="why-on-sensor-bond-wires">
        <rect x="1200" y="592" width="8" height="8" rx="1" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="1.8"/>
        <rect x="1200" y="612" width="8" height="8" rx="1" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="1.8"/>
        <rect x="1200" y="632" width="8" height="8" rx="1" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="1.8"/>
        <rect x="1200" y="652" width="8" height="8" rx="1" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="1.8"/>
        <rect x="1200" y="672" width="8" height="8" rx="1" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="1.8"/>
        <path d="M1208 596 Q1216 592 1224 596 M1208 616 Q1216 612 1224 616 M1208 636 Q1216 632 1224 636 M1208 656 Q1216 652 1224 656 M1208 676 Q1216 672 1224 676" fill="none" stroke="var(--sk-blue-mid)" stroke-width="2.2" stroke-linecap="round"/>

        <rect x="782" y="592" width="8" height="8" rx="1" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="1.8"/>
        <rect x="782" y="632" width="8" height="8" rx="1" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="1.8"/>
        <rect x="782" y="672" width="8" height="8" rx="1" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="1.8"/>
        <path d="M782 596 Q773 592 766 596 M782 636 Q773 632 766 636 M782 676 Q773 672 766 676" fill="none" stroke="var(--sk-blue-mid)" stroke-width="2.2" stroke-linecap="round"/>
      </g>

      <g id="why-on-sensor-mems-cavity">
        <rect x="794" y="564" width="200" height="150" rx="8" fill="var(--sk-card)" stroke="var(--sk-blue-line)" stroke-width="3" stroke-linejoin="round"/>
        <g clip-path="url(#why-on-sensor-mems-clip)">
          <line x1="894" y1="564" x2="894" y2="714" stroke="var(--sk-pale)" stroke-width="2"/>
          <g id="why-on-sensor-stator-left">
            <rect x="802" y="578" width="9" height="122" rx="3" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="2.2"/>
            <rect x="811" y="586" width="35" height="6" rx="2.5" fill="var(--sk-blue-band)"/>
            <rect x="811" y="610" width="35" height="6" rx="2.5" fill="var(--sk-blue-band)"/>
            <rect x="811" y="634" width="35" height="6" rx="2.5" fill="var(--sk-blue-band)"/>
            <rect x="811" y="658" width="35" height="6" rx="2.5" fill="var(--sk-blue-band)"/>
            <rect x="811" y="682" width="35" height="6" rx="2.5" fill="var(--sk-blue-band)"/>
          </g>
          <g id="why-on-sensor-stator-right">
            <rect x="977" y="578" width="9" height="122" rx="3" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="2.2"/>
            <rect x="942" y="586" width="35" height="6" rx="2.5" fill="var(--sk-blue-band)"/>
            <rect x="942" y="610" width="35" height="6" rx="2.5" fill="var(--sk-blue-band)"/>
            <rect x="942" y="634" width="35" height="6" rx="2.5" fill="var(--sk-blue-band)"/>
            <rect x="942" y="658" width="35" height="6" rx="2.5" fill="var(--sk-blue-band)"/>
            <rect x="942" y="682" width="35" height="6" rx="2.5" fill="var(--sk-blue-band)"/>
          </g>

          <g id="why-on-sensor-mems-anchors">
            <rect x="826" y="569" width="16" height="10" rx="2" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="2"/>
            <rect x="946" y="569" width="16" height="10" rx="2" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="2"/>
            <rect x="826" y="699" width="16" height="10" rx="2" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="2"/>
            <rect x="946" y="699" width="16" height="10" rx="2" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="2"/>
          </g>

          <g id="why-on-sensor-mems-springs">
            <path id="why-on-sensor-flex-tl" d="M834 579 V586 H864 V594" fill="none" stroke="var(--sk-navy)" stroke-width="2.5" stroke-linecap="round" stroke-linejoin="round"/>
            <path id="why-on-sensor-flex-tr" d="M954 579 V586 H924 V594" fill="none" stroke="var(--sk-navy)" stroke-width="2.5" stroke-linecap="round" stroke-linejoin="round"/>
            <path id="why-on-sensor-flex-bl" d="M834 699 V692 H864 V684" fill="none" stroke="var(--sk-navy)" stroke-width="2.5" stroke-linecap="round" stroke-linejoin="round"/>
            <path id="why-on-sensor-flex-br" d="M954 699 V692 H924 V684" fill="none" stroke="var(--sk-navy)" stroke-width="2.5" stroke-linecap="round" stroke-linejoin="round"/>
          </g>

          <g id="why-on-sensor-proof-mass" transform="translate(0 0)">
            <rect x="824" y="598" width="34" height="6" rx="2.5" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="1.6"/>
            <rect x="824" y="622" width="34" height="6" rx="2.5" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="1.6"/>
            <rect x="824" y="646" width="34" height="6" rx="2.5" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="1.6"/>
            <rect x="824" y="670" width="34" height="6" rx="2.5" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="1.6"/>
            <rect x="930" y="598" width="34" height="6" rx="2.5" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="1.6"/>
            <rect x="930" y="622" width="34" height="6" rx="2.5" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="1.6"/>
            <rect x="930" y="646" width="34" height="6" rx="2.5" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="1.6"/>
            <rect x="930" y="670" width="34" height="6" rx="2.5" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="1.6"/>

            <rect x="857" y="594" width="74" height="90" rx="6" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="3.2" stroke-linejoin="round"/>
            <rect x="865" y="606" width="14" height="14" rx="3" fill="var(--sk-card)" stroke="var(--sk-blue-line)" stroke-width="1.8"/>
            <rect x="887" y="606" width="14" height="14" rx="3" fill="var(--sk-card)" stroke="var(--sk-blue-line)" stroke-width="1.8"/>
            <rect x="909" y="606" width="14" height="14" rx="3" fill="var(--sk-card)" stroke="var(--sk-blue-line)" stroke-width="1.8"/>
            <rect x="865" y="632" width="14" height="14" rx="3" fill="var(--sk-card)" stroke="var(--sk-blue-line)" stroke-width="1.8"/>
            <rect x="887" y="632" width="14" height="14" rx="3" fill="var(--sk-card)" stroke="var(--sk-blue-line)" stroke-width="1.8"/>
            <rect x="909" y="632" width="14" height="14" rx="3" fill="var(--sk-card)" stroke="var(--sk-blue-line)" stroke-width="1.8"/>
            <rect x="865" y="658" width="14" height="14" rx="3" fill="var(--sk-card)" stroke="var(--sk-blue-line)" stroke-width="1.8"/>
            <rect x="887" y="658" width="14" height="14" rx="3" fill="var(--sk-card)" stroke="var(--sk-blue-line)" stroke-width="1.8"/>
            <rect x="909" y="658" width="14" height="14" rx="3" fill="var(--sk-card)" stroke="var(--sk-blue-line)" stroke-width="1.8"/>
          </g>
        </g>
      </g>

      <g id="why-on-sensor-die-link">
        <path d="M994 590 H1097" fill="none" stroke="var(--sk-blue-line)" stroke-width="3" stroke-linecap="round"/>
        <path d="M994 612 H1020" fill="none" stroke="var(--sk-pale-border)" stroke-width="2.5" stroke-linecap="round"/>
        <path d="M994 636 H1020" fill="none" stroke="var(--sk-pale-border)" stroke-width="2.5" stroke-linecap="round"/>
        <rect x="1001" y="582" width="12" height="16" rx="2.5" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="2"/>
        <g id="why-on-sensor-step3-link" opacity="0" visibility="hidden">
          <path d="M994 590 H1097" fill="none" stroke="var(--sk-accent-soft)" stroke-width="9" stroke-linecap="round"/>
          <path id="why-on-sensor-step3-dash" d="M994 590 H1097" fill="none" stroke="var(--sk-accent)" stroke-width="3.5" stroke-dasharray="8 7" stroke-linecap="round"/>
          <polygon points="1086,584 1098,590 1086,596" fill="var(--sk-accent)"/>
        </g>
      </g>

      <g id="why-on-sensor-decision-tree">
        <rect x="1020" y="564" width="176" height="126" rx="8" fill="var(--sk-card)" stroke="var(--sk-blue-line)" stroke-width="2.8" stroke-linejoin="round"/>
        <line x1="1162" y1="636" x2="1200" y2="636" stroke="var(--sk-blue-line)" stroke-width="3" stroke-linecap="round"/>

        <g id="why-on-sensor-tree-edges">
          <line id="why-on-sensor-te-01" x1="1108" y1="590" x2="1064" y2="636" stroke="var(--sk-navy)" stroke-width="2.8" stroke-linecap="round"/>
          <line id="why-on-sensor-te-02" x1="1108" y1="590" x2="1152" y2="636" stroke="var(--sk-navy)" stroke-width="2.8" stroke-linecap="round"/>
          <line id="why-on-sensor-te-10" x1="1064" y1="636" x2="1040" y2="674" stroke="var(--sk-navy)" stroke-width="2.6" stroke-linecap="round"/>
          <line id="why-on-sensor-te-11" x1="1064" y1="636" x2="1088" y2="674" stroke="var(--sk-navy)" stroke-width="2.6" stroke-linecap="round"/>
          <line id="why-on-sensor-te-20" x1="1152" y1="636" x2="1128" y2="674" stroke="var(--sk-navy)" stroke-width="2.6" stroke-linecap="round"/>
          <line id="why-on-sensor-te-21" x1="1152" y1="636" x2="1176" y2="674" stroke="var(--sk-navy)" stroke-width="2.6" stroke-linecap="round"/>
        </g>

        <g id="why-on-sensor-tree-nodes">
          <circle id="why-on-sensor-tn-0" cx="1108" cy="590" r="10.5" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="3"/>
          <circle id="why-on-sensor-tn-1" cx="1064" cy="636" r="9.5" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="2.8"/>
          <circle id="why-on-sensor-tn-2" cx="1152" cy="636" r="9.5" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="2.8"/>
          <rect id="why-on-sensor-tl-0" x="1032" y="666" width="16" height="16" rx="4" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="2.5"/>
          <rect id="why-on-sensor-tl-1" x="1080" y="666" width="16" height="16" rx="4" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="2.5"/>
          <rect id="why-on-sensor-tl-2" x="1120" y="666" width="16" height="16" rx="4" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="2.5"/>
          <rect id="why-on-sensor-tl-3" x="1168" y="666" width="16" height="16" rx="4" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="2.5"/>
        </g>
      </g>
    </g>

    <g id="why-on-sensor-host-processor">
      <g id="why-on-sensor-host-pins">
        <rect x="1412" y="524" width="8" height="14" rx="2" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2"/>
        <rect x="1433" y="524" width="8" height="14" rx="2" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2"/>
        <rect x="1454" y="524" width="8" height="14" rx="2" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2"/>
        <rect x="1475" y="524" width="8" height="14" rx="2" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2"/>
        <rect x="1496" y="524" width="8" height="14" rx="2" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2"/>
        <rect x="1517" y="524" width="8" height="14" rx="2" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2"/>
        <rect x="1538" y="524" width="8" height="14" rx="2" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2"/>
        <rect x="1559" y="524" width="8" height="14" rx="2" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2"/>
        <rect x="1580" y="524" width="8" height="14" rx="2" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2"/>
        <rect x="1601" y="524" width="8" height="14" rx="2" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2"/>
        <rect x="1622" y="524" width="8" height="14" rx="2" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2"/>

        <rect x="1412" y="734" width="8" height="14" rx="2" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2"/>
        <rect x="1433" y="734" width="8" height="14" rx="2" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2"/>
        <rect x="1454" y="734" width="8" height="14" rx="2" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2"/>
        <rect x="1475" y="734" width="8" height="14" rx="2" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2"/>
        <rect x="1496" y="734" width="8" height="14" rx="2" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2"/>
        <rect x="1517" y="734" width="8" height="14" rx="2" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2"/>
        <rect x="1538" y="734" width="8" height="14" rx="2" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2"/>
        <rect x="1559" y="734" width="8" height="14" rx="2" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2"/>
        <rect x="1580" y="734" width="8" height="14" rx="2" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2"/>
        <rect x="1601" y="734" width="8" height="14" rx="2" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2"/>
        <rect x="1622" y="734" width="8" height="14" rx="2" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2"/>

        <rect x="1380" y="552" width="16" height="8" rx="2" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2"/>
        <rect x="1380" y="572" width="16" height="8" rx="2" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2"/>
        <rect x="1380" y="592" width="16" height="8" rx="2" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2"/>
        <rect x="1380" y="612" width="16" height="8" rx="2" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2"/>
        <rect x="1380" y="632" width="16" height="8" rx="2" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2"/>
        <rect x="1380" y="652" width="16" height="8" rx="2" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2"/>
        <rect x="1380" y="672" width="16" height="8" rx="2" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2"/>
        <rect x="1380" y="692" width="16" height="8" rx="2" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2"/>
        <rect x="1380" y="712" width="16" height="8" rx="2" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2"/>

        <rect x="1646" y="552" width="16" height="8" rx="2" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2"/>
        <rect x="1646" y="572" width="16" height="8" rx="2" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2"/>
        <rect x="1646" y="592" width="16" height="8" rx="2" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2"/>
        <rect x="1646" y="612" width="16" height="8" rx="2" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2"/>
        <rect x="1646" y="632" width="16" height="8" rx="2" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2"/>
        <rect x="1646" y="652" width="16" height="8" rx="2" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2"/>
        <rect x="1646" y="672" width="16" height="8" rx="2" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2"/>
        <rect x="1646" y="692" width="16" height="8" rx="2" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2"/>
        <rect x="1646" y="712" width="16" height="8" rx="2" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2"/>
      </g>

      <rect x="1396" y="538" width="250" height="196" rx="12" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="4.5" stroke-linejoin="round"/>
      <rect x="1410" y="552" width="222" height="168" rx="8" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="2.5"/>
      <circle cx="1426" cy="568" r="7" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="2"/>

      <g id="why-on-sensor-host-internals">
        <rect x="1450" y="576" width="142" height="120" rx="6" fill="none" stroke="var(--sk-pale-border)" stroke-width="2.2" opacity="0.65"/>
        <rect x="1464" y="590" width="54" height="44" rx="4" fill="var(--sk-blue-deep)" stroke="var(--sk-pale-border)" stroke-width="1.8"/>
        <rect x="1528" y="590" width="50" height="44" rx="4" fill="var(--sk-blue-deep)" stroke="var(--sk-pale-border)" stroke-width="1.8"/>
        <rect x="1464" y="646" width="114" height="36" rx="4" fill="var(--sk-blue-deep)" stroke="var(--sk-pale-border)" stroke-width="1.8"/>
        <line x1="1474" y1="606" x2="1508" y2="606" stroke="var(--sk-pale-border)" stroke-width="2.5" stroke-linecap="round"/>
        <line x1="1474" y1="618" x2="1502" y2="618" stroke="var(--sk-pale-border)" stroke-width="2.5" stroke-linecap="round"/>
        <line x1="1538" y1="606" x2="1568" y2="606" stroke="var(--sk-pale-border)" stroke-width="2.5" stroke-linecap="round"/>
        <line x1="1538" y1="618" x2="1562" y2="618" stroke="var(--sk-pale-border)" stroke-width="2.5" stroke-linecap="round"/>

        <rect id="why-on-sensor-host-bar-1" x="1476" y="659" width="24" height="10" rx="3" fill="var(--sk-pale)" opacity="0.45"/>
        <rect id="why-on-sensor-host-bar-2" x="1509" y="659" width="24" height="10" rx="3" fill="var(--sk-pale)" opacity="0.45"/>
        <rect id="why-on-sensor-host-bar-3" x="1542" y="659" width="24" height="10" rx="3" fill="var(--sk-pale)" opacity="0.45"/>
        <path d="M1396 636 H1450" stroke="var(--sk-pale-border)" stroke-width="3" stroke-linecap="round" opacity="0.7"/>
      </g>
    </g>

    <g id="why-on-sensor-wake-route" opacity="0" visibility="hidden">
      <path d="M1164 636 H1394" fill="none" stroke="var(--sk-accent-soft)" stroke-width="14" stroke-linecap="round"/>
      <path id="why-on-sensor-route-dash" d="M1164 636 H1390" fill="none" stroke="var(--sk-accent)" stroke-width="4.5" stroke-dasharray="12 10" stroke-linecap="round"/>
      <polyline points="1374,626 1392,636 1374,646" fill="none" stroke="var(--sk-accent)" stroke-width="4.5" stroke-linecap="round" stroke-linejoin="round"/>
      <circle cx="1204" cy="636" r="7" fill="var(--sk-accent-soft)" stroke="var(--sk-accent)" stroke-width="3"/>
      <circle cx="1396" cy="636" r="7" fill="var(--sk-accent-soft)" stroke="var(--sk-accent)" stroke-width="3"/>
      <circle id="why-on-sensor-route-dot-1" cx="1240" cy="636" r="6" fill="var(--sk-accent)" stroke="var(--sk-card)" stroke-width="2"/>
      <circle id="why-on-sensor-route-dot-2" cx="1310" cy="636" r="6" fill="var(--sk-accent)" stroke="var(--sk-card)" stroke-width="2"/>
    </g>

    <g id="why-on-sensor-chip-labels">
      <line x1="995" y1="508" x2="995" y2="526" stroke="var(--sk-blue-line)" stroke-width="3" stroke-linecap="round"/>
      <rect x="832" y="454" width="326" height="54" rx="10" fill="var(--sk-card)" stroke="var(--sk-pale-border)" stroke-width="2.5"/>
      <text x="995" y="495" font-family="inherit" font-weight="650" font-size="40" text-anchor="middle" fill="var(--sk-navy)">Motion sensor</text>

      <line x1="1521" y1="508" x2="1521" y2="524" stroke="var(--sk-blue-line)" stroke-width="3" stroke-linecap="round"/>
      <rect x="1355" y="454" width="332" height="54" rx="10" fill="var(--sk-card)" stroke="var(--sk-pale-border)" stroke-width="2.5"/>
      <text x="1521" y="495" font-family="inherit" font-weight="650" font-size="40" text-anchor="middle" fill="var(--sk-navy)">Host processor</text>

      <line x1="1108" y1="690" x2="1108" y2="700" stroke="var(--sk-blue-line)" stroke-width="3" stroke-linecap="round"/>
      <rect x="1002" y="700" width="286" height="54" rx="10" fill="var(--sk-card)" stroke="var(--sk-pale-border)" stroke-width="2.5"/>
      <text x="1145" y="741" font-family="inherit" font-weight="650" font-size="40" text-anchor="middle" fill="var(--sk-navy)">Decision tree</text>
    </g>

  </g>
</svg>
`;

JavaScript
FILE: scene.js
Scene.register('why-on-sensor', {
  _els: null,
  _step: 1,
  _stepStarted: 0,
  _sampleStates: null,

  _clamp(v, lo, hi) {
    return v < lo ? lo : v > hi ? hi : v;
  },

  _easeOut(p) {
    const u = this._clamp(p, 0, 1);
    return 1 - Math.pow(1 - u, 3);
  },

  _springPath(xStart, xEnd, cy, coils, amp) {
    const lead = 6;
    const bStart = xStart + lead;
    const bEnd = xEnd - lead;
    const span = Math.max(12, bEnd - bStart);
    const total = coils * 2;
    let d = 'M' + xStart.toFixed(1) + ' ' + cy + ' H' + bStart.toFixed(1);
    for (let i = 0; i < total; i++) {
      const xm = bStart + (span * (i + 0.5)) / total;
      const ym = cy + (i % 2 === 0 ? -amp : amp);
      const xe = bStart + (span * (i + 1)) / total;
      d += ' L' + xm.toFixed(1) + ' ' + ym.toFixed(1) + ' L' + xe.toFixed(1) + ' ' + cy;
    }
    return d + ' H' + xEnd.toFixed(1);
  },

  _flexPath(ax, ay, mx, my) {
    const midY = ay + (my - ay) * 0.5;
    const sx = ax.toFixed(1);
    const ex = mx.toFixed(1);
    return (
      'M' + sx + ' ' + ay +
      ' V' + midY.toFixed(1) +
      ' H' + ex +
      ' V' + my
    );
  },

  _setReveal(el, alpha) {
    if (!el) return;
    const clamped = this._clamp(alpha, 0, 1);
    el.setAttribute('opacity', clamped.toFixed(3));
    el.setAttribute('visibility', clamped > 0.005 ? 'visible' : 'hidden');
  },

  _waveY(u) {
    return 736 - 42 * Math.sin(u * 6 * Math.PI);
  },

  setup(api) {
    const s = api.slide;
    const q = (id) => s.querySelector('#why-on-sensor-' + id);

    const sampleNodes = [];
    const sampleGroup = q('trace-samples');
    if (sampleGroup) {
      const circles = sampleGroup.querySelectorAll('circle');
      for (let i = 0; i < circles.length; i++) {
        sampleNodes.push({
          el: circles[i],
          cx: parseFloat(circles[i].getAttribute('cx')),
          u: (parseFloat(circles[i].getAttribute('cx')) - 140) / 396,
        });
      }
    }

    this._els = {
      carriage: q('carriage'),
      mountShadow: q('mount-shadow'),
      springLT: q('spring-lt'),
      springLB: q('spring-lb'),
      springRT: q('spring-rt'),
      springRB: q('spring-rb'),
      arrowLeft: q('arrow-left'),
      arrowRight: q('arrow-right'),
      proofMass: q('proof-mass'),
      flexTL: q('flex-tl'),
      flexTR: q('flex-tr'),
      flexBL: q('flex-bl'),
      flexBR: q('flex-br'),
      cursorGroup: q('cursor-group'),
      cursorDot: q('cursor-dot'),
      windowFocus: q('window-focus'),
      step3Link: q('step3-link'),
      step3Dash: q('step3-dash'),
      clockPulse: q('clock-pulse'),
      wakeRoute: q('wake-route'),
      routeDash: q('route-dash'),
      routeDot1: q('route-dot-1'),
      routeDot2: q('route-dot-2'),
      hostBar1: q('host-bar-1'),
      hostBar2: q('host-bar-2'),
      hostBar3: q('host-bar-3'),
      tn0: q('tn-0'),
      tn1: q('tn-1'),
      tn2: q('tn-2'),
      tl0: q('tl-0'),
      tl1: q('tl-1'),
      tl2: q('tl-2'),
      tl3: q('tl-3'),
      te01: q('te-01'),
      te02: q('te-02'),
      te10: q('te-10'),
      te11: q('te-11'),
      te20: q('te-20'),
      te21: q('te-21'),
      samples: sampleNodes,
    };

    // Add quiet fine PCB stitch vias along bottom/top edges once at setup
    const pcbGroup = q('pcb');
    if (pcbGroup) {
      const ns = 'http://www.w3.org/2000/svg';
      const viaCoords = [
        [776, 540], [820, 540], [1004, 540], [1208, 540],
        [1364, 540], [1640, 540], [1268, 558], [1346, 558],
        [1276, 738], [1372, 738], [1632, 738],
      ];
      for (let i = 0; i < viaCoords.length; i++) {
        const c = document.createElementNS(ns, 'circle');
        c.setAttribute('cx', String(viaCoords[i][0]));
        c.setAttribute('cy', String(viaCoords[i][1]));
        c.setAttribute('r', '3.5');
        c.setAttribute('fill', 'var(--sk-card)');
        c.setAttribute('stroke', 'var(--sk-pale-border)');
        c.setAttribute('stroke-width', '2');
        pcbGroup.appendChild(c);
      }
    }

    this._step = 1;
    this._stepStarted = api.stepStarted || 0;
    this.step(1, api);
  },

  step(n, api) {
    this._step = this._clamp(Math.round(n || 1), 1, 3);
    this._stepStarted = api && typeof api.stepStarted === 'number' ? api.stepStarted : 0;

    if (!this._els) return;
    if (this._step < 2) {
      this._setReveal(this._els.wakeRoute, 0);
      this._setReveal(this._els.windowFocus, 0);
      this._setReveal(this._els.step3Link, 0);
      this._resetTreeAppearance();
    } else if (this._step === 2) {
      this._setReveal(this._els.windowFocus, 0);
      this._setReveal(this._els.step3Link, 0);
      this._resetTreeAppearance();
    }
  },

  _resetTreeAppearance() {
    const e = this._els;
    if (!e) return;
    const decNodes = [e.tn0, e.tn1, e.tn2];
    for (let i = 0; i < decNodes.length; i++) {
      if (!decNodes[i]) continue;
      decNodes[i].setAttribute('fill', 'var(--sk-pale-strong)');
      decNodes[i].setAttribute('stroke', 'var(--sk-navy)');
    }
    const leaves = [e.tl0, e.tl1, e.tl2, e.tl3];
    for (let i = 0; i < leaves.length; i++) {
      if (!leaves[i]) continue;
      leaves[i].setAttribute('fill', 'var(--sk-blue-mid)');
      leaves[i].setAttribute('stroke', 'var(--sk-navy)');
    }
    const edges = [e.te01, e.te02, e.te10, e.te11, e.te20, e.te21];
    for (let i = 0; i < edges.length; i++) {
      if (!edges[i]) continue;
      edges[i].setAttribute('stroke', 'var(--sk-navy)');
    }
  },

  _applyTreePulse(e, phase, strength) {
    // Calm top-to-bottom symmetric evaluation ripple (root -> children -> leaves)
    const rootOn = strength > 0.05 && phase < 0.42;
    const midOn = strength > 0.05 && phase >= 0.28 && phase < 0.72;
    const leafOn = strength > 0.05 && phase >= 0.56 && phase < 0.94;

    if (e.tn0) {
      e.tn0.setAttribute('fill', rootOn ? 'var(--sk-accent-soft)' : 'var(--sk-pale-strong)');
      e.tn0.setAttribute('stroke', rootOn ? 'var(--sk-accent)' : 'var(--sk-navy)');
    }
    const midFill = midOn ? 'var(--sk-accent-soft)' : 'var(--sk-pale-strong)';
    const midStroke = midOn ? 'var(--sk-accent)' : 'var(--sk-navy)';
    if (e.tn1) {
      e.tn1.setAttribute('fill', midFill);
      e.tn1.setAttribute('stroke', midStroke);
    }
    if (e.tn2) {
      e.tn2.setAttribute('fill', midFill);
      e.tn2.setAttribute('stroke', midStroke);
    }
    const eTopStroke = midOn ? 'var(--sk-accent)' : 'var(--sk-navy)';
    if (e.te01) e.te01.setAttribute('stroke', eTopStroke);
    if (e.te02) e.te02.setAttribute('stroke', eTopStroke);

    const leafFill = leafOn ? 'var(--sk-accent-soft)' : 'var(--sk-blue-mid)';
    const leafStroke = leafOn ? 'var(--sk-accent)' : 'var(--sk-navy)';
    if (e.tl0) {
      e.tl0.setAttribute('fill', leafFill);
      e.tl0.setAttribute('stroke', leafStroke);
    }
    if (e.tl1) {
      e.tl1.setAttribute('fill', leafFill);
      e.tl1.setAttribute('stroke', leafStroke);
    }
    if (e.tl2) {
      e.tl2.setAttribute('fill', leafFill);
      e.tl2.setAttribute('stroke', leafStroke);
    }
    if (e.tl3) {
      e.tl3.setAttribute('fill', leafFill);
      e.tl3.setAttribute('stroke', leafStroke);
    }
    const eBotStroke = leafOn ? 'var(--sk-accent)' : 'var(--sk-navy)';
    if (e.te10) e.te10.setAttribute('stroke', eBotStroke);
    if (e.te11) e.te11.setAttribute('stroke', eBotStroke);
    if (e.te20) e.te20.setAttribute('stroke', eBotStroke);
    if (e.te21) e.te21.setAttribute('stroke', eBotStroke);
  },

  draw(api, t, dt) {
    const e = this._els;
    if (!e) return;

    const time = Math.max(0, t || 0);
    const omega = Math.PI; // 2.0 s oscillation period
    const stepStarted = typeof api.stepStarted === 'number' ? api.stepStarted : this._stepStarted;
    const elapsed = Math.max(0, time - stepStarted);
    const instantInit = time === 0 && elapsed === 0;
    const revealEase = instantInit ? 1 : this._easeOut(elapsed / 0.5);

    // 1. Main shaker mount horizontal oscillation about center x = 1208
    const dx = 16 * Math.sin(omega * time);
    if (e.carriage) {
      e.carriage.setAttribute('transform', 'translate(' + dx.toFixed(2) + ' 0)');
    }
    if (e.mountShadow) {
      e.mountShadow.setAttribute('cx', (1208 + dx * 0.25).toFixed(2));
    }

    // Left and right helical coil springs dynamically compress and extend
    const leftEnd = 716 + dx;
    const rightStart = 1700 + dx;
    if (e.springLT) e.springLT.setAttribute('d', this._springPath(656, leftEnd, 616, 6, 13));
    if (e.springLB) e.springLB.setAttribute('d', this._springPath(656, leftEnd, 696, 6, 13));
    if (e.springRT) e.springRT.setAttribute('d', this._springPath(rightStart, 1760, 616, 6, 13));
    if (e.springRB) e.springRB.setAttribute('d', this._springPath(rightStart, 1760, 696, 6, 13));

    // Gentle sway on equilibrium double arrows above spring bays
    const arrowShift = 3.5 * Math.sin(omega * time);
    if (e.arrowLeft) {
      e.arrowLeft.setAttribute('transform', 'translate(' + arrowShift.toFixed(2) + ' 0)');
    }
    if (e.arrowRight) {
      e.arrowRight.setAttribute('transform', 'translate(' + arrowShift.toFixed(2) + ' 0)');
    }

    // 2. MEMS proof mass inertial lag relative to moving sensor package
    // Driven base motion: x_b = 16 sin(wt); mass lags by phase phi = 0.58 rad
    const massAbs = 13.2 * Math.sin(omega * time - 0.58);
    const rel = this._clamp(massAbs - dx, -8.5, 8.5);
    if (e.proofMass) {
      e.proofMass.setAttribute('transform', 'translate(' + rel.toFixed(2) + ' 0)');
    }
    // Folded serpentine suspension flexures stay anchored at both ends
    if (e.flexTL) e.flexTL.setAttribute('d', this._flexPath(834, 579, 864 + rel, 594));
    if (e.flexTR) e.flexTR.setAttribute('d', this._flexPath(954, 579, 924 + rel, 594));
    if (e.flexBL) e.flexBL.setAttribute('d', this._flexPath(834, 699, 864 + rel, 684));
    if (e.flexBR) e.flexBR.setAttribute('d', this._flexPath(954, 699, 924 + rel, 684));

    // 3. Schematic trace cursor advances steadily right across 3 cycles in 6.0 s
    const sweepPeriod = 6.0;
    const u = (time % sweepPeriod) / sweepPeriod;
    const cx = 140 + 396 * u;
    const cy = this._waveY(u);
    let cursorAlpha = 1;
    if (u < 0.04) cursorAlpha = u / 0.04;
    else if (u > 0.96) cursorAlpha = (1 - u) / 0.04;
    if (e.cursorGroup) {
      e.cursorGroup.setAttribute('transform', 'translate(' + cx.toFixed(2) + ' 0)');
      e.cursorGroup.setAttribute('opacity', cursorAlpha.toFixed(3));
    }
    if (e.cursorDot) {
      e.cursorDot.setAttribute('cy', cy.toFixed(2));
    }

    // Highlight fixed window sample dots smoothly as the cursor passes each sample
    for (let i = 0; i < e.samples.length; i++) {
      const s = e.samples[i];
      const delta = u - s.u;
      if (delta >= -0.008 && delta <= 0.14) {
        const hit = delta < 0 ? 1 : 1 - delta / 0.14;
        const r = 4 + 2.4 * hit;
        s.el.setAttribute('r', r.toFixed(2));
        s.el.setAttribute('fill', hit > 0.55 ? 'var(--sk-accent)' : 'var(--sk-blue-mid)');
        s.el.setAttribute('stroke', hit > 0.55 ? 'var(--sk-accent)' : 'var(--sk-navy)');
      } else {
        s.el.setAttribute('r', '4');
        s.el.setAttribute('fill', 'var(--sk-card)');
        s.el.setAttribute('stroke', 'var(--sk-blue-line)');
      }
    }

    // 4. Quiet ambient PCB clock bus pulse and Host processor breathing bars
    if (e.clockPulse) {
      const clkOff = -((time * 36) % 36);
      e.clockPulse.setAttribute('stroke-dashoffset', clkOff.toFixed(1));
    }
    if (e.hostBar1) {
      e.hostBar1.setAttribute('opacity', (0.35 + 0.35 * (0.5 + 0.5 * Math.sin(time * 2.1))).toFixed(3));
    }
    if (e.hostBar2) {
      e.hostBar2.setAttribute('opacity', (0.35 + 0.35 * (0.5 + 0.5 * Math.sin(time * 2.7 + 1.4))).toFixed(3));
    }
    if (e.hostBar3) {
      e.hostBar3.setAttribute('opacity', (0.35 + 0.35 * (0.5 + 0.5 * Math.sin(time * 1.8 + 2.9))).toFixed(3));
    }

    // 5. Step 2+: calm available dashed route between Decision tree and Host processor
    const routeAlpha = this._step >= 2 ? (this._step === 2 ? revealEase : 1) : 0;
    this._setReveal(e.wakeRoute, routeAlpha);
    if (routeAlpha > 0.01) {
      const dashOff = -((time * 26) % 22);
      if (e.routeDash) {
        e.routeDash.setAttribute('stroke-dashoffset', dashOff.toFixed(1));
      }
      const p1 = (time * 0.42) % 1;
      const p2 = (time * 0.42 + 0.5) % 1;
      if (e.routeDot1) {
        const x1 = 1170 + 216 * p1;
        const a1 = Math.sin(p1 * Math.PI);
        e.routeDot1.setAttribute('cx', x1.toFixed(1));
        e.routeDot1.setAttribute('opacity', (a1 * routeAlpha).toFixed(3));
      }
      if (e.routeDot2) {
        const x2 = 1170 + 216 * p2;
        const a2 = Math.sin(p2 * Math.PI);
        e.routeDot2.setAttribute('cx', x2.toFixed(1));
        e.routeDot2.setAttribute('opacity', (a2 * routeAlpha).toFixed(3));
      }
    }

    // 6. Step 3: window emphasis + die-internal MEMS-to-tree route + calm tree ripple
    const step3Alpha = this._step >= 3 ? revealEase : 0;
    this._setReveal(e.windowFocus, step3Alpha);
    this._setReveal(e.step3Link, step3Alpha);
    if (step3Alpha > 0.01) {
      if (e.step3Dash) {
        const s3Off = -((time * 24) % 15);
        e.step3Dash.setAttribute('stroke-dashoffset', s3Off.toFixed(1));
      }
      const treePhase = (time % 2.0) / 2.0;
      this._applyTreePulse(e, treePhase, step3Alpha);
    } else if (this._step < 3) {
      this._resetTreeAppearance();
    }
  },

  dispose() {
    this._els = null;
    this._sampleStates = null;
  },
});

JSON
FILE: layout.json
{
  "p1": { "x": 108, "y": 262, "w": 484 },
  "p2": { "x": 640, "y": 258, "w": 1172 },
  "p3": { "x": 640, "y": 326, "w": 1172 }
}
