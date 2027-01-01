const ART = `
<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 236 1920 628" width="1920" height="628" id="autocorrelation-signal-svg">
  <!--
    Coordinate contract for scene.js:
    Slide safe area: x 108..1812, y 236..850 (p1: 242..296, p2: x1152..1812 y306..414, remember: x1030..1812 y580..846)
    Data: x = [1, -1, 1, -1, 1, -1] (sample index displayed 1..6)
    Zip track: x0 = 408, dx = 132 (slots 0..9 -> x = 408..1596)
      yTop0 = 404, H = 30 (+1 -> y 374, -1 -> y 434)
      yBot0 rest (lag 0) = 486 (+1 -> y 456, -1 -> y 516)
      even lags (closed zip): dyBot = -14 (yBot0 = 472, +1 -> 442, -1 -> 502)
      odd lags (sprung apart): dyBot = +20 (yBot0 = 506, +1 -> 476, -1 -> 536)
      bottom carriage transform: translate(lag * 132, dyBot)
      overlap box (y 364..544): x = 374 + lag * 132, width = 728 - lag * 132
      zip slider rest (lag 0): translate(366, 442); for lag >= 1: x = 408 + (lag - 0.5) * 132
    Pair products chart:
      yAxisX = 246, xAxisY (zero) = 708, yPlus1 = 632, yMinus1 = 784 (Hbar = 76)
      lag centers: lag 1 = 376 (5 tiles), lag 2 = 562 (4 tiles), lag 3 = 732 (3 tiles), lag 4 = 886 (2 tiles)
      tileW = 22, tileGap = 7
  -->
  <defs>
    <g id="autocorrelation-signal-bolt">
      <circle r="5.5" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2.2"/>
      <line x1="-3.2" y1="-1.8" x2="3.2" y2="1.8" stroke="var(--sk-navy)" stroke-width="2" stroke-linecap="round"/>
    </g>
    <pattern id="autocorrelation-signal-hatch" width="10" height="10" patternUnits="userSpaceOnUse" patternTransform="rotate(45)">
      <rect width="10" height="10" fill="var(--sk-blue-deep)"/>
      <line x1="0" y1="0" x2="0" y2="10" stroke="var(--sk-blue-line)" stroke-width="3"/>
    </pattern>
    <clipPath id="autocorrelation-signal-clip-guide">
      <rect x="336" y="346" width="1332" height="208"/>
    </clipPath>
    <clipPath id="autocorrelation-signal-clip-trails">
      <path d="M0 0H1920V864H0V622H390V550H0Z"/>
    </clipPath>
    <clipPath id="autocorrelation-signal-clip-chart">
      <rect x="248" y="616" width="722" height="184"/>
    </clipPath>
  </defs>

  <g transform="translate(0 30)">
  <g id="autocorrelation-signal-layer-bg">
    <ellipse cx="321" cy="526" rx="22" ry="6" fill="var(--sk-pale-strong)"/>
    <ellipse cx="354" cy="436" rx="20" ry="5" fill="var(--sk-pale-strong)"/>
    <ellipse cx="1695" cy="526" rx="34" ry="6" fill="var(--sk-pale-strong)"/>

    <g id="autocorrelation-signal-overlap-zone">
      <rect id="autocorrelation-signal-overlap-bg" x="374" y="364" width="728" height="180" rx="18" fill="var(--sk-pale)" stroke="var(--sk-blue-line)" stroke-width="3" stroke-dasharray="10 8"/>
    </g>

    <g id="autocorrelation-signal-guide-bed">
      <rect x="336" y="470" width="1332" height="8" rx="4" fill="var(--sk-card)" stroke="var(--sk-pale-border)" stroke-width="2.5"/>
      <rect x="336" y="494" width="1332" height="8" rx="4" fill="var(--sk-card)" stroke="var(--sk-pale-border)" stroke-width="2.5"/>
      <g id="autocorrelation-signal-detents"></g>

      <g id="autocorrelation-signal-left-stop">
        <rect x="304" y="452" width="32" height="68" rx="7" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="4" stroke-linejoin="round"/>
        <rect x="309" y="460" width="16" height="52" rx="3" fill="var(--sk-card)" stroke="var(--sk-pale-border)" stroke-width="2"/>
        <rect x="328" y="460" width="8" height="52" rx="2" fill="var(--sk-blue-deep)" stroke="var(--sk-navy)" stroke-width="2.5"/>
        <use href="#autocorrelation-signal-bolt" x="317" y="468"/>
        <use href="#autocorrelation-signal-bolt" x="317" y="504"/>
      </g>

      <g id="autocorrelation-signal-right-stop">
        <path d="M1678 468 L1684 468 L1684 504 L1678 504" fill="none" stroke="var(--sk-navy)" stroke-width="3" stroke-linecap="round" stroke-linejoin="round"/>
        <path d="M1674 473 L1682 478 L1674 483 L1682 488 L1674 493 L1682 498" fill="none" stroke="var(--sk-navy)" stroke-width="3" stroke-linecap="round" stroke-linejoin="round"/>
        <rect x="1684" y="452" width="38" height="68" rx="8" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="4" stroke-linejoin="round"/>
        <rect x="1690" y="458" width="26" height="56" rx="4" fill="var(--sk-pale)" stroke="var(--sk-pale-border)" stroke-width="2"/>
        <line x1="1694" y1="486" x2="1712" y2="486" stroke="var(--sk-pale-border)" stroke-width="2.5" stroke-linecap="round"/>
        <use href="#autocorrelation-signal-bolt" x="1703" y="468"/>
        <use href="#autocorrelation-signal-bolt" x="1703" y="504"/>
        <rect x="1664" y="460" width="12" height="52" rx="4" fill="url(#autocorrelation-signal-hatch)" stroke="var(--sk-navy)" stroke-width="3.5"/>
      </g>

      <g id="autocorrelation-signal-zip-ticks">
        <line x1="1724" y1="456" x2="1736" y2="456" stroke="var(--sk-navy)" stroke-width="3.5" stroke-linecap="round"/>
        <line x1="1724" y1="486" x2="1733" y2="486" stroke="var(--sk-pale-border)" stroke-width="3" stroke-linecap="round"/>
        <line x1="1724" y1="516" x2="1736" y2="516" stroke="var(--sk-navy)" stroke-width="3.5" stroke-linecap="round"/>
        <text x="1744" y="468" font-family="inherit" font-size="40" font-weight="650" fill="var(--sk-navy)">+1</text>
        <text x="1744" y="532" font-family="inherit" font-size="40" font-weight="650" fill="var(--sk-navy)">&#8722;1</text>
      </g>
    </g>
  </g>

  </g>
  <g id="autocorrelation-signal-trail-guides" clip-path="url(#autocorrelation-signal-clip-trails)"></g>
  <g transform="translate(0 30)">
  <g id="autocorrelation-signal-pair-bridges"></g>

  <g id="autocorrelation-signal-top-assembly">
    <g id="autocorrelation-signal-top-rail">
      <rect x="366" y="386" width="734" height="18" rx="4" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="3.5" stroke-linejoin="round"/>
      <line x1="378" y1="392" x2="1090" y2="392" stroke="var(--sk-pale-border)" stroke-width="2" stroke-dasharray="10 10" stroke-linecap="round"/>
      <rect x="366" y="398" width="734" height="12" rx="4" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="3.5" stroke-linejoin="round"/>
      <line x1="368" y1="404" x2="1098" y2="404" stroke="var(--sk-blue-line)" stroke-width="2.2"/>
    </g>

    <g id="autocorrelation-signal-top-anchor">
      <rect x="340" y="376" width="28" height="56" rx="7" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="4" stroke-linejoin="round"/>
      <rect x="345" y="383" width="18" height="42" rx="3" fill="var(--sk-card)" stroke="var(--sk-pale-border)" stroke-width="2"/>
      <use href="#autocorrelation-signal-bolt" x="354" y="391"/>
      <use href="#autocorrelation-signal-bolt" x="354" y="417"/>
    </g>

    <g id="autocorrelation-signal-top-stop">
      <path d="M1098 380 L1113 380 A7 7 0 0 1 1120 387 L1120 421 A7 7 0 0 1 1113 428 L1098 428 Z" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="3.5" stroke-linejoin="round"/>
      <rect x="1102" y="388" width="6" height="32" rx="2" fill="var(--sk-blue-mid)"/>
      <use href="#autocorrelation-signal-bolt" x="1111" y="404"/>
    </g>

    <g id="autocorrelation-signal-top-stems"></g>
    <g id="autocorrelation-signal-top-ticks"></g>
  </g>

  <g id="autocorrelation-signal-bottom-carriage" transform="translate(0 0)">
    <g id="autocorrelation-signal-bottom-rail">
      <rect x="384" y="486" width="716" height="18" rx="4" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="3.5" stroke-linejoin="round"/>
      <line x1="396" y1="498" x2="1090" y2="498" stroke="var(--sk-pale-border)" stroke-width="2" stroke-dasharray="10 10" stroke-linecap="round"/>
      <rect x="384" y="476" width="716" height="12" rx="4" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="3.5" stroke-linejoin="round"/>
      <line x1="386" y1="482" x2="1098" y2="482" stroke="var(--sk-blue-line)" stroke-width="2.2"/>
      <rect x="378" y="466" width="12" height="40" rx="4" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="3"/>
      <rect x="1090" y="466" width="12" height="40" rx="4" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="3"/>
    </g>

    <g id="autocorrelation-signal-pin-box">
      <rect x="362" y="468" width="24" height="36" rx="6" fill="var(--sk-blue-deep)" stroke="var(--sk-navy)" stroke-width="3.5" stroke-linejoin="round"/>
      <rect x="368" y="474" width="12" height="24" rx="2" fill="var(--sk-blue-band)"/>
      <circle cx="374" cy="480" r="2.6" fill="var(--sk-card)"/>
      <circle cx="374" cy="492" r="2.6" fill="var(--sk-card)"/>
    </g>

    <g id="autocorrelation-signal-pull-grip">
      <rect x="1100" y="466" width="32" height="40" rx="8" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="3.5" stroke-linejoin="round"/>
      <line x1="1110" y1="474" x2="1110" y2="498" stroke="var(--sk-card)" stroke-width="2.8" stroke-linecap="round"/>
      <line x1="1118" y1="474" x2="1118" y2="498" stroke="var(--sk-card)" stroke-width="2.8" stroke-linecap="round"/>
      <line x1="1126" y1="478" x2="1126" y2="494" stroke="var(--sk-card)" stroke-width="2.8" stroke-linecap="round"/>
    </g>

    <g id="autocorrelation-signal-bottom-stems"></g>
    <text id="autocorrelation-signal-lag-value" x="1116" y="452" text-anchor="middle"
          font-size="40" font-weight="650" fill="var(--sk-accent)">–</text>
  </g>

  <g id="autocorrelation-signal-zip-slider" transform="translate(366 442)"
     role="slider" aria-label="Lag" aria-valuemin="0" aria-valuemax="4" aria-valuenow="1"
     aria-disabled="true" tabindex="-1">
    <path d="M-16 -24 L16 -24 L13 24 L-13 24 Z" fill="var(--sk-accent-soft)" stroke="var(--sk-accent)" stroke-width="4" stroke-linejoin="round"/>
    <path d="M0 -18 L6 -6 L0 2 L-6 -6 Z" fill="var(--sk-card)" stroke="var(--sk-accent)" stroke-width="2.5" stroke-linejoin="round"/>
    <rect x="-7" y="-2" width="14" height="20" rx="5" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2.8"/>
    <circle cx="0" cy="4" r="2.5" fill="var(--sk-accent)"/>
    <line x1="-4" y1="12" x2="4" y2="12" stroke="var(--sk-navy)" stroke-width="2.2" stroke-linecap="round"/>
  </g>

  <g id="autocorrelation-signal-labels">
    <text x="109" y="346" font-family="inherit" font-size="40" font-weight="650" fill="var(--sk-navy)">Sample index</text>
    <text x="109" y="468" font-family="inherit" font-size="40" font-weight="650" fill="var(--sk-navy)">Overlap</text>
    <text id="autocorrelation-signal-overlap-value" x="184" y="519" text-anchor="middle" font-family="inherit" font-size="56" font-weight="650" fill="var(--sk-navy)">&#8211;</text>
  </g>
  </g>

  <text x="109" y="598" font-family="inherit" font-size="40" font-weight="650" fill="var(--sk-navy)">Pair products</text>

  <g id="autocorrelation-signal-chart">
    <line x1="246" y1="632" x2="964" y2="632" stroke="var(--sk-pale-border)" stroke-width="2.5" stroke-dasharray="10 8"/>
    <line x1="246" y1="784" x2="964" y2="784" stroke="var(--sk-pale-border)" stroke-width="2.5" stroke-dasharray="10 8"/>
    <line x1="246" y1="708" x2="964" y2="708" stroke="var(--sk-navy)" stroke-width="4" stroke-linecap="round"/>
    <line x1="246" y1="620" x2="246" y2="796" stroke="var(--sk-navy)" stroke-width="4" stroke-linecap="round"/>
    <line x1="234" y1="632" x2="246" y2="632" stroke="var(--sk-navy)" stroke-width="3.5" stroke-linecap="round"/>
    <line x1="234" y1="708" x2="246" y2="708" stroke="var(--sk-navy)" stroke-width="3.5" stroke-linecap="round"/>
    <line x1="234" y1="784" x2="246" y2="784" stroke="var(--sk-navy)" stroke-width="3.5" stroke-linecap="round"/>

    <g id="autocorrelation-signal-chart-yticks"></g>
    <g id="autocorrelation-signal-chart-xticks"></g>
    <g id="autocorrelation-signal-chart-cols" clip-path="url(#autocorrelation-signal-clip-chart)"></g>
    <g id="autocorrelation-signal-chart-results"></g>
  </g>

  <g id="autocorrelation-signal-flying-tiles"></g>
</svg>
`;
