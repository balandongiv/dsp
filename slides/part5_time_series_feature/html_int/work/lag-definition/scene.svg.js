const ART = `
<svg id="lag-definition-svg" viewBox="0 236 1920 628" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="Fixed blue stencil strip above a sliding orange stencil carriage shifting 2 samples right along a millisecond ruler">
  <defs>
    <clipPath id="lag-definition-ruler-clip">
      <rect x="180" y="609" width="1520" height="14" rx="5"/>
    </clipPath>
    <clipPath id="lag-definition-orig-window-clip">
      <rect x="196" y="334" width="1088" height="66" rx="6"/>
    </clipPath>
    <clipPath id="lag-definition-copy-window-clip">
      <rect x="196" y="426" width="1088" height="66" rx="6"/>
    </clipPath>
  </defs>

  <g transform="translate(0 30)">
  <g id="lag-definition-wall-rail">
    <rect x="0" y="355" width="1920" height="24" fill="var(--sk-pale-strong)"/>
    <rect x="0" y="373" width="1920" height="6" fill="var(--sk-pale-border)"/>
    <line x1="0" y1="355" x2="1920" y2="355" stroke="var(--sk-blue-line)" stroke-width="3"/>
    <line x1="0" y1="379" x2="1920" y2="379" stroke="var(--sk-blue-line)" stroke-width="3"/>
    <g id="lag-definition-wall-bolts"></g>
  </g>

  <g id="lag-definition-caliper-band" opacity="0">
    <rect id="lag-definition-caliper-rect" x="240" y="527" width="0" height="82" fill="var(--sk-accent-soft)"/>
    <line id="lag-definition-caliper-left" x1="240" y1="527" x2="240" y2="609" stroke="var(--sk-accent)" stroke-width="2.5"/>
    <line id="lag-definition-caliper-right" x1="240" y1="527" x2="240" y2="609" stroke="var(--sk-accent)" stroke-width="2.5"/>
  </g>

  <line id="lag-definition-orig-plumb" x1="240" y1="406" x2="240" y2="609" stroke="var(--sk-navy)" stroke-width="3.5" stroke-dasharray="10 8" stroke-linecap="butt"/>

  <g id="lag-definition-orig-strip">
    <rect x="172" y="341" width="18" height="52" rx="5" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="3.5"/>
    <circle cx="180" cy="353" r="3" fill="var(--sk-card)"/>
    <circle cx="180" cy="381" r="3" fill="var(--sk-card)"/>

    <rect x="1290" y="341" width="18" height="52" rx="5" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="3.5"/>
    <circle cx="1300" cy="353" r="3" fill="var(--sk-card)"/>
    <circle cx="1300" cy="381" r="3" fill="var(--sk-card)"/>

    <rect x="184" y="328" width="1112" height="78" rx="10" fill="var(--sk-pale)"/>
    <rect x="184" y="394" width="1112" height="12" rx="4" fill="var(--sk-pale-strong)"/>
    <rect x="184" y="328" width="1112" height="78" rx="10" fill="none" stroke="var(--sk-navy)" stroke-width="4"/>

    <rect x="196" y="334" width="1088" height="66" rx="6" fill="var(--sk-card)" stroke="var(--sk-pale-border)" stroke-width="2.5"/>
    <g id="lag-definition-orig-slots" clip-path="url(#lag-definition-orig-window-clip)"></g>
    <line x1="196" y1="367" x2="1284" y2="367" stroke="var(--sk-blue-line)" stroke-width="2.5"/>
    <g id="lag-definition-orig-notches"></g>
    <g id="lag-definition-orig-stems"></g>
    <g id="lag-definition-orig-dots"></g>

    <circle id="lag-definition-orig-boss-ring" cx="240" cy="406" r="8" fill="none" stroke="var(--sk-navy)" stroke-width="2.5" opacity="0"/>
    <rect x="231" y="400" width="18" height="10" rx="4" fill="var(--sk-navy)"/>
    <circle cx="240" cy="405" r="2.8" fill="var(--sk-card)"/>

    <line x1="1308" y1="367" x2="1378" y2="367" stroke="var(--sk-navy)" stroke-width="3"/>
    <circle cx="1312" cy="367" r="4" fill="var(--sk-navy)"/>
    <rect x="1378" y="339" width="276" height="56" rx="10" fill="var(--sk-card)" stroke="var(--sk-blue-line)" stroke-width="3"/>
    <circle cx="1393" cy="367" r="3.5" fill="var(--sk-pale-border)" stroke="var(--sk-navy)" stroke-width="1.8"/>
    <circle cx="1639" cy="367" r="3.5" fill="var(--sk-pale-border)" stroke="var(--sk-navy)" stroke-width="1.8"/>
    <text x="1516" y="380" font-family="inherit" font-size="40" font-weight="650" fill="var(--sk-navy)" text-anchor="middle">Fixed copy</text>
  </g>

  <g id="lag-definition-lower-rail">
    <rect x="0" y="519" width="1920" height="8" fill="var(--sk-pale-strong)"/>
    <line x1="0" y1="519" x2="1920" y2="519" stroke="var(--sk-navy)" stroke-width="3"/>
    <line x1="0" y1="527" x2="1920" y2="527" stroke="var(--sk-navy)" stroke-width="3"/>

    <g id="lag-definition-bumper-left">
      <polygon points="140,519 162,519 162,458 152,458 140,504" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="3" stroke-linejoin="round"/>
      <rect x="162" y="458" width="6" height="28" rx="2" fill="var(--sk-navy)"/>
      <circle cx="151" cy="511" r="2.6" fill="var(--sk-navy)"/>
    </g>

    <g id="lag-definition-bumper-right">
      <polygon points="1760,519 1738,519 1738,458 1748,458 1760,504" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="3" stroke-linejoin="round"/>
      <rect x="1732" y="458" width="6" height="28" rx="2" fill="var(--sk-navy)"/>
      <circle cx="1749" cy="511" r="2.6" fill="var(--sk-navy)"/>
    </g>
  </g>

  <g id="lag-definition-carriage">
    <rect x="266" y="502" width="116" height="10" rx="3" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="2.5"/>
    <rect x="1098" y="502" width="116" height="10" rx="3" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="2.5"/>

    <g transform="translate(286 510)">
      <g id="lag-definition-wheel-0">
        <circle cx="0" cy="0" r="9" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="3"/>
        <line x1="-6" y1="0" x2="6" y2="0" stroke="var(--sk-navy)" stroke-width="2.2"/>
        <line x1="0" y1="-6" x2="0" y2="6" stroke="var(--sk-navy)" stroke-width="2.2"/>
        <circle cx="0" cy="0" r="2.8" fill="var(--sk-accent)"/>
      </g>
    </g>
    <g transform="translate(362 510)">
      <g id="lag-definition-wheel-1">
        <circle cx="0" cy="0" r="9" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="3"/>
        <line x1="-6" y1="0" x2="6" y2="0" stroke="var(--sk-navy)" stroke-width="2.2"/>
        <line x1="0" y1="-6" x2="0" y2="6" stroke="var(--sk-navy)" stroke-width="2.2"/>
        <circle cx="0" cy="0" r="2.8" fill="var(--sk-accent)"/>
      </g>
    </g>
    <g transform="translate(1118 510)">
      <g id="lag-definition-wheel-2">
        <circle cx="0" cy="0" r="9" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="3"/>
        <line x1="-6" y1="0" x2="6" y2="0" stroke="var(--sk-navy)" stroke-width="2.2"/>
        <line x1="0" y1="-6" x2="0" y2="6" stroke="var(--sk-navy)" stroke-width="2.2"/>
        <circle cx="0" cy="0" r="2.8" fill="var(--sk-accent)"/>
      </g>
    </g>
    <g transform="translate(1194 510)">
      <g id="lag-definition-wheel-3">
        <circle cx="0" cy="0" r="9" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="3"/>
        <line x1="-6" y1="0" x2="6" y2="0" stroke="var(--sk-navy)" stroke-width="2.2"/>
        <line x1="0" y1="-6" x2="0" y2="6" stroke="var(--sk-navy)" stroke-width="2.2"/>
        <circle cx="0" cy="0" r="2.8" fill="var(--sk-accent)"/>
      </g>
    </g>

    <rect x="172" y="433" width="18" height="52" rx="5" fill="var(--sk-accent)" stroke="var(--sk-navy)" stroke-width="3.5"/>
    <circle cx="180" cy="445" r="3" fill="var(--sk-card)"/>
    <circle cx="180" cy="473" r="3" fill="var(--sk-card)"/>

    <rect x="1290" y="433" width="18" height="52" rx="5" fill="var(--sk-accent)" stroke="var(--sk-navy)" stroke-width="3.5"/>
    <circle cx="1300" cy="445" r="3" fill="var(--sk-card)"/>
    <circle cx="1300" cy="473" r="3" fill="var(--sk-card)"/>

    <rect x="1306" y="454" width="14" height="10" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="2.5"/>
    <circle cx="1320" cy="459" r="8" fill="var(--sk-accent)" stroke="var(--sk-navy)" stroke-width="3"/>

    <rect x="184" y="420" width="1112" height="78" rx="10" fill="var(--sk-accent-soft)"/>
    <rect x="184" y="486" width="1112" height="12" rx="4" fill="var(--sk-accent-soft)"/>
    <rect x="184" y="420" width="1112" height="78" rx="10" fill="none" stroke="var(--sk-accent)" stroke-width="4"/>

    <rect x="196" y="426" width="1088" height="66" rx="6" fill="var(--sk-card)" stroke="var(--sk-accent)" stroke-width="2"/>
    <g id="lag-definition-copy-slots" clip-path="url(#lag-definition-copy-window-clip)"></g>
    <line x1="196" y1="459" x2="1284" y2="459" stroke="var(--sk-accent)" stroke-width="2.5"/>
    <g id="lag-definition-copy-notches"></g>
    <g id="lag-definition-copy-stems"></g>
    <g id="lag-definition-copy-dots"></g>

    <rect x="180" y="497" width="1120" height="8" rx="3" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="2.5"/>
    <g id="lag-definition-carriage-rivets"></g>

    <circle id="lag-definition-copy-boss-ring" cx="240" cy="505" r="8" fill="none" stroke="var(--sk-accent)" stroke-width="2.5" opacity="0"/>
    <rect x="231" y="495" width="18" height="14" rx="4" fill="var(--sk-accent)" stroke="var(--sk-navy)" stroke-width="2"/>
    <circle cx="240" cy="502" r="2.6" fill="var(--sk-card)"/>
  </g>

  <line id="lag-definition-copy-plumb" x1="240" y1="509" x2="240" y2="609" stroke="var(--sk-accent)" stroke-width="3.5" stroke-dasharray="10 8" stroke-linecap="butt"/>

  <g id="lag-definition-ruler">
    <rect x="180" y="609" width="1520" height="14" rx="5" fill="var(--sk-card)"/>
    <g clip-path="url(#lag-definition-ruler-clip)">
      <rect id="lag-definition-ruler-fill" x="240" y="609" width="0" height="14" fill="var(--sk-accent-soft)"/>
      <rect id="lag-definition-ruler-fill-top" x="240" y="609" width="0" height="4" fill="var(--sk-accent)"/>
    </g>
    <rect x="180" y="609" width="1520" height="14" rx="5" fill="none" stroke="var(--sk-navy)" stroke-width="3"/>
    <g id="lag-definition-ruler-ticks"></g>
    <g id="lag-definition-ruler-labels"></g>
    <text x="1716" y="672" font-family="inherit" font-size="40" font-weight="650" fill="var(--sk-navy)" text-anchor="start">ms</text>

    <polygon points="240,609 230,596 250,596" fill="var(--sk-navy)"/>
    <g id="lag-definition-ruler-pointer" transform="translate(240 0)">
      <polygon points="0,609 -10,596 10,596" fill="var(--sk-accent)"/>
    </g>
  </g>

  <rect id="lag-definition-drop-pill-1" x="0" y="0" width="14" height="22" rx="7" fill="var(--sk-accent)" stroke="var(--sk-card)" stroke-width="2" opacity="0"/>
  <rect id="lag-definition-drop-pill-2" x="0" y="0" width="14" height="22" rx="7" fill="var(--sk-accent)" stroke="var(--sk-card)" stroke-width="2" opacity="0"/>
  <circle id="lag-definition-ruler-bead" cx="240" cy="616" r="5" fill="var(--sk-card)" stroke="var(--sk-accent)" stroke-width="3" opacity="0"/>

  <g id="lag-definition-arrow-group">
    <line id="lag-definition-arrow-shaft" x1="258" y1="570" x2="258" y2="570" stroke="var(--sk-accent)" stroke-width="4.5" opacity="0"/>
    <g id="lag-definition-arrow-head-l" transform="translate(240 570)" opacity="0">
      <polygon points="0,0 22,-11 22,11" fill="var(--sk-accent)"/>
    </g>
    <g id="lag-definition-arrow-head-r" transform="translate(240 570)" opacity="0">
      <polygon points="0,0 -22,-11 -22,11" fill="var(--sk-accent)"/>
    </g>

    <g id="lag-definition-lag1-group" transform="translate(340 570)" opacity="0">
      <rect x="-26" y="-23" width="52" height="46" rx="8" fill="var(--sk-card)"/>
      <text x="0" y="14" font-family="inherit" font-size="40" font-weight="650" fill="var(--sk-navy)" text-anchor="middle">1</text>
    </g>

    <g id="lag-definition-lag2-group" transform="translate(440 570)" opacity="0">
      <rect x="-152" y="-25" width="304" height="50" rx="8" fill="var(--sk-card)"/>
      <text x="0" y="14" font-family="inherit" font-size="40" font-weight="650" fill="var(--sk-navy)" text-anchor="middle">Lag 2 samples</text>
    </g>
  </g>

  <g id="lag-definition-ms-group" transform="translate(240 0)">
    <rect x="20" y="544" width="154" height="52" rx="8" fill="var(--sk-card)"/>
    <text id="lag-definition-ms-text" x="32" y="589" font-family="inherit" font-size="56" font-weight="650" fill="var(--sk-navy)" text-anchor="start">0 ms</text>
  </g>
  </g>
</svg>
`;
