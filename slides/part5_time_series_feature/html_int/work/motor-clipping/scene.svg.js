const ART = `
<svg viewBox="0 236 1920 628" xmlns="http://www.w3.org/2000/svg" stroke-linecap="round" stroke-linejoin="round">
  <defs>
    <clipPath id="motor-clipping-clip-before">
      <rect x="202" y="304" width="584" height="212" rx="3"/>
    </clipPath>
    <clipPath id="motor-clipping-clip-after">
      <rect x="1214" y="304" width="584" height="212" rx="3"/>
    </clipPath>
    <clipPath id="motor-clipping-clip-lens">
      <circle cx="1550" cy="308" r="58"/>
    </clipPath>
    <pattern id="motor-clipping-hatch" width="12" height="12" patternUnits="userSpaceOnUse" patternTransform="rotate(45)">
      <line x1="0" y1="0" x2="0" y2="12" stroke="var(--sk-pale-border)" stroke-width="2.5"/>
    </pattern>
  </defs>
  <g transform="translate(0 33)">

  <g id="motor-clipping-backdrop">
    <line x1="0" y1="410" x2="100" y2="410" stroke="var(--sk-pale-border)" stroke-width="2.5" stroke-dasharray="10 10"/>
    <line x1="1814" y1="410" x2="1920" y2="410" stroke="var(--sk-pale-border)" stroke-width="2.5" stroke-dasharray="10 10"/>
    <ellipse cx="960" cy="630" rx="150" ry="7" fill="var(--sk-pale-strong)"/>
  </g>

  <g id="motor-clipping-cables">
    <g id="motor-clipping-cable-before">
      <path d="M 942 308 L 866 308 Q 840 308 840 334 Q 840 357 817 357 L 806 357" fill="none" stroke="var(--sk-navy)" stroke-width="11"/>
      <path d="M 942 308 L 866 308 Q 840 308 840 334 Q 840 357 817 357 L 806 357" fill="none" stroke="var(--sk-blue-line)" stroke-width="5"/>
    </g>
    <g id="motor-clipping-cable-after">
      <path d="M 978 308 L 1014 308 Q 1036 308 1036 330 L 1036 340 Q 1036 357 1046 357" fill="none" stroke="var(--sk-navy)" stroke-width="11"/>
      <path d="M 978 308 L 1014 308 Q 1036 308 1036 330 L 1036 340 Q 1036 357 1046 357" fill="none" stroke="var(--sk-blue-line)" stroke-width="5"/>
      <path d="M 1106 357 L 1196 357" fill="none" stroke="var(--sk-navy)" stroke-width="11"/>
      <path d="M 1106 357 L 1196 357" fill="none" stroke="var(--sk-blue-line)" stroke-width="5"/>
    </g>
    <g id="motor-clipping-limiter">
      <rect x="1046" y="331" width="60" height="52" rx="10" fill="var(--sk-accent-soft)" stroke="var(--sk-accent)" stroke-width="4"/>
      <line x1="1055" y1="346" x2="1097" y2="346" stroke="var(--sk-accent)" stroke-width="2.5" stroke-dasharray="5 4"/>
      <line x1="1055" y1="368" x2="1097" y2="368" stroke="var(--sk-accent)" stroke-width="2.5" stroke-dasharray="5 4"/>
      <polyline points="1056,357 1063,346 1072,346 1079,368 1089,368 1096,357" fill="none" stroke="var(--sk-navy)" stroke-width="2.8"/>
    </g>
    <circle id="motor-clipping-pulse-before" cx="942" cy="308" r="9" fill="var(--sk-accent)" stroke="var(--sk-navy)" stroke-width="2.5" opacity="0"/>
    <circle id="motor-clipping-pulse-after" cx="978" cy="308" r="9" fill="var(--sk-accent)" stroke="var(--sk-navy)" stroke-width="2.5" opacity="0"/>
  </g>

  <g id="motor-clipping-sensor">
    <rect x="934" y="379" width="52" height="14" rx="3" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="3.5"/>
    <line x1="946" y1="379" x2="946" y2="393" stroke="var(--sk-navy)" stroke-width="2.5"/>
    <line x1="974" y1="379" x2="974" y2="393" stroke="var(--sk-navy)" stroke-width="2.5"/>
    <rect x="942" y="343" width="36" height="36" rx="4" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="4"/>
    <rect x="960" y="345" width="16" height="32" rx="2" fill="var(--sk-pale-strong)"/>
    <line x1="942" y1="355" x2="978" y2="355" stroke="var(--sk-blue-line)" stroke-width="2.2"/>
    <line x1="942" y1="367" x2="978" y2="367" stroke="var(--sk-blue-line)" stroke-width="2.2"/>
    <rect x="950" y="324" width="20" height="19" rx="3" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="3.5"/>
    <rect x="942" y="294" width="36" height="30" rx="6" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="4"/>
    <circle cx="960" cy="309" r="5" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2.2"/>
    <rect x="934" y="302" width="8" height="12" rx="2" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="2.5"/>
    <rect x="978" y="302" width="8" height="12" rx="2" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="2.5"/>
  </g>

  <g id="motor-clipping-recorder-before">
    <rect x="794" y="347" width="14" height="20" rx="3" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="3"/>
    <line x1="801" y1="347" x2="801" y2="367" stroke="var(--sk-blue-line)" stroke-width="2"/>
    <rect x="194" y="296" width="600" height="226" rx="14" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="4.5"/>
    <rect x="202" y="304" width="584" height="212" rx="3" fill="var(--sk-card)" stroke="var(--sk-blue-line)" stroke-width="3"/>

    <circle cx="206" cy="518" r="2.5" fill="var(--sk-navy)"/>
    <circle cx="782" cy="518" r="2.5" fill="var(--sk-navy)"/>
    <circle cx="206" cy="299" r="2.5" fill="var(--sk-navy)"/>
    <circle cx="782" cy="299" r="2.5" fill="var(--sk-navy)"/>

    <g id="motor-clipping-grid-before" clip-path="url(#motor-clipping-clip-before)"></g>

    <line x1="202" y1="394" x2="786" y2="394" stroke="var(--sk-pale-border)" stroke-width="2" stroke-dasharray="10 8"/>
    <line x1="202" y1="426" x2="786" y2="426" stroke="var(--sk-pale-border)" stroke-width="2" stroke-dasharray="10 8"/>
    <line x1="202" y1="410" x2="786" y2="410" stroke="var(--sk-blue-line)" stroke-width="2.5"/>

    <g id="motor-clipping-trace-before-wrap" clip-path="url(#motor-clipping-clip-before)">
      <path id="motor-clipping-trace-before" d="" fill="none" stroke="var(--sk-blue-mid)" stroke-width="2.8"/>
      <path id="motor-clipping-trace-before-hi" d="" fill="none" stroke="var(--sk-accent)" stroke-width="3.5"/>
    </g>

    <g id="motor-clipping-pen-before" transform="translate(786 410)">
      <line x1="0" y1="-106" x2="0" y2="106" stroke="var(--sk-pale-border)" stroke-width="2"/>
      <polygon points="-2,0 10,-7 10,7" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="2"/>
      <circle cx="0" cy="0" r="6" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2.8"/>
    </g>

    <line x1="193" y1="304" x2="202" y2="304" stroke="var(--sk-navy)" stroke-width="3.5"/>
    <line x1="193" y1="410" x2="202" y2="410" stroke="var(--sk-navy)" stroke-width="3.5"/>
    <line x1="193" y1="516" x2="202" y2="516" stroke="var(--sk-navy)" stroke-width="3.5"/>

    <g id="motor-clipping-xticks-before"></g>

    <text x="108" y="266" text-anchor="start" font-family="inherit" font-weight="650" font-size="40" fill="var(--sk-navy)">Acceleration m/s²</text>
    <text x="786" y="266" text-anchor="end" font-family="inherit" font-weight="650" font-size="40" fill="var(--sk-navy)">Before</text>
    <text x="188" y="318" text-anchor="end" font-family="inherit" font-weight="650" font-size="40" fill="var(--sk-navy)">40</text>
    <text x="188" y="424" text-anchor="end" font-family="inherit" font-weight="650" font-size="40" fill="var(--sk-navy)">0</text>
    <text x="188" y="530" text-anchor="end" font-family="inherit" font-weight="650" font-size="40" fill="var(--sk-navy)">−40</text>
    <text x="494" y="564" text-anchor="middle" font-family="inherit" font-weight="650" font-size="40" fill="var(--sk-navy)">Time in s</text>
  </g>

  <g id="motor-clipping-recorder-after">
    <rect x="1192" y="347" width="14" height="20" rx="3" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="3"/>
    <line x1="1199" y1="347" x2="1199" y2="367" stroke="var(--sk-blue-line)" stroke-width="2"/>
    <rect x="1206" y="296" width="600" height="226" rx="14" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="4.5"/>
    <rect x="1214" y="304" width="584" height="212" rx="3" fill="var(--sk-card)" stroke="var(--sk-blue-line)" stroke-width="3"/>

    <circle cx="1218" cy="518" r="2.5" fill="var(--sk-navy)"/>
    <circle cx="1794" cy="518" r="2.5" fill="var(--sk-navy)"/>
    <circle cx="1218" cy="299" r="2.5" fill="var(--sk-navy)"/>
    <circle cx="1794" cy="299" r="2.5" fill="var(--sk-navy)"/>

    <g id="motor-clipping-grid-after" clip-path="url(#motor-clipping-clip-after)"></g>

    <line id="motor-clipping-rail-pos" x1="1214" y1="394" x2="1798" y2="394" stroke="var(--sk-accent)" stroke-width="2.6" stroke-dasharray="10 7"/>
    <line id="motor-clipping-rail-neg" x1="1214" y1="426" x2="1798" y2="426" stroke="var(--sk-accent)" stroke-width="2.6" stroke-dasharray="10 7"/>
    <line x1="1214" y1="410" x2="1798" y2="410" stroke="var(--sk-blue-line)" stroke-width="2.5"/>

    <g id="motor-clipping-trace-after-wrap" clip-path="url(#motor-clipping-clip-after)">
      <path id="motor-clipping-trace-after" d="" fill="none" stroke="var(--sk-blue-mid)" stroke-width="2.8"/>
      <path id="motor-clipping-trace-after-caps" d="" fill="none" stroke="var(--sk-accent)" stroke-width="4"/>
    </g>

    <g id="motor-clipping-focus-ring" transform="translate(1550 396)">
      <circle cx="0" cy="0" r="17" fill="none" stroke="var(--sk-accent)" stroke-width="3" stroke-dasharray="6 4"/>
    </g>

    <g id="motor-clipping-pen-after" transform="translate(1798 410)">
      <line x1="0" y1="-106" x2="0" y2="106" stroke="var(--sk-pale-border)" stroke-width="2"/>
      <polygon points="-2,0 10,-7 10,7" fill="var(--sk-accent)" stroke="var(--sk-navy)" stroke-width="2"/>
      <circle cx="0" cy="0" r="6" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2.8"/>
    </g>

    <line x1="1196" y1="304" x2="1214" y2="304" stroke="var(--sk-navy)" stroke-width="3.5"/>
    <line x1="1196" y1="410" x2="1214" y2="410" stroke="var(--sk-navy)" stroke-width="3.5"/>
    <line x1="1196" y1="516" x2="1214" y2="516" stroke="var(--sk-navy)" stroke-width="3.5"/>

    <g id="motor-clipping-xticks-after"></g>

    <text x="1214" y="266" text-anchor="start" font-family="inherit" font-weight="650" font-size="40" fill="var(--sk-navy)">After</text>
    <text x="1186" y="318" text-anchor="end" font-family="inherit" font-weight="650" font-size="40" fill="var(--sk-navy)">40</text>
    <text x="1186" y="424" text-anchor="end" font-family="inherit" font-weight="650" font-size="40" fill="var(--sk-navy)">0</text>
    <text x="1186" y="530" text-anchor="end" font-family="inherit" font-weight="650" font-size="40" fill="var(--sk-navy)">−40</text>
    <text x="1506" y="564" text-anchor="middle" font-family="inherit" font-weight="650" font-size="40" fill="var(--sk-navy)">Time in s</text>
  </g>

  <g id="motor-clipping-magnifier">
    <g id="motor-clipping-mag-leaders">
      <line x1="1533" y1="394" x2="1514" y2="447" stroke="var(--sk-accent)" stroke-width="2.6" stroke-dasharray="6 5"/>
      <line x1="1567" y1="394" x2="1586" y2="447" stroke="var(--sk-accent)" stroke-width="2.6" stroke-dasharray="6 5"/>
    </g>

    <g transform="translate(1550 471) scale(0.67) translate(-1550 -308)">
    <g id="motor-clipping-mag-handle">
      <rect x="1608" y="312" width="24" height="18" rx="3" transform="rotate(14 1608 321)" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="3.5"/>
      <rect x="1626" y="315" width="84" height="22" rx="11" transform="rotate(14 1626 326)" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="4.2"/>
      <line x1="1639" y1="325" x2="1696" y2="339" stroke="var(--sk-blue-line)" stroke-width="2.5"/>
    </g>

    <circle cx="1550" cy="308" r="64" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="4.8"/>
    <circle cx="1550" cy="308" r="58" fill="var(--sk-card)" stroke="var(--sk-blue-line)" stroke-width="2.8"/>

    <g id="motor-clipping-mag-contents" clip-path="url(#motor-clipping-clip-lens)">
      <line x1="1492" y1="333" x2="1608" y2="333" stroke="var(--sk-pale-border)" stroke-width="2"/>
      <line x1="1492" y1="270" x2="1608" y2="270" stroke="var(--sk-accent)" stroke-width="3" stroke-dasharray="8 6"/>
      <path id="motor-clipping-mag-trace" d="" fill="none" stroke="var(--sk-blue-mid)" stroke-width="3.5"/>
      <g id="motor-clipping-mag-dots"></g>
    </g>

    <line x1="1468" y1="288" x2="1498" y2="270" stroke="var(--sk-accent)" stroke-width="3.5"/>
    </g>
    <rect x="1452" y="434" width="45" height="45" rx="6" fill="var(--sk-card)" stroke="var(--sk-pale-border)" stroke-width="1.6"/>
    <text x="1474.5" y="471" text-anchor="middle" font-family="inherit" font-weight="650" font-size="40" fill="var(--sk-navy)">6</text>
  </g>

  <g id="motor-clipping-bearing" transform="translate(960 388) scale(0.85) translate(-960 -388)">
    <g id="motor-clipping-housing">
      <path d="M 826.1 502.4 L 814 502.4 Q 804 502.4 804 512.4 L 804 548 L 818 556 L 818 646 L 804 646 L 804 674 L 916 674 L 916 654 L 913.5 653.8 A 136 136 0 0 1 826.1 502.4 Z" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="4.5"/>
      <path d="M 826.1 502.4 L 814 502.4 Q 804 502.4 804 512.4 L 804 548 L 818 556 L 818 646 L 804 646 L 804 674 L 916 674 L 916 654 L 913.5 653.8 A 136 136 0 0 1 826.1 502.4 Z" fill="url(#motor-clipping-hatch)" opacity="0.5"/>
      <rect x="804" y="656" width="112" height="18" rx="2" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="3.5"/>
      <line x1="818" y1="576" x2="836" y2="576" stroke="var(--sk-blue-line)" stroke-width="2.5"/>
      <line x1="818" y1="598" x2="848" y2="598" stroke="var(--sk-blue-line)" stroke-width="2.5"/>
      <line x1="818" y1="620" x2="862" y2="620" stroke="var(--sk-blue-line)" stroke-width="2.5"/>
      <rect x="822" y="636" width="24" height="10" rx="2" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2.8"/>
      <line x1="830" y1="636" x2="830" y2="646" stroke="var(--sk-navy)" stroke-width="2"/>
      <line x1="838" y1="636" x2="838" y2="646" stroke="var(--sk-navy)" stroke-width="2"/>

      <path d="M 1093.9 502.4 L 1106 502.4 Q 1116 502.4 1116 512.4 L 1116 548 L 1102 556 L 1102 646 L 1116 646 L 1116 674 L 1004 674 L 1004 654 L 1006.5 653.8 A 136 136 0 0 0 1093.9 502.4 Z" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="4.5"/>
      <path d="M 1093.9 502.4 L 1106 502.4 Q 1116 502.4 1116 512.4 L 1116 548 L 1102 556 L 1102 646 L 1116 646 L 1116 674 L 1004 674 L 1004 654 L 1006.5 653.8 A 136 136 0 0 0 1093.9 502.4 Z" fill="url(#motor-clipping-hatch)" opacity="0.5"/>
      <rect x="1004" y="656" width="112" height="18" rx="2" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="3.5"/>
      <line x1="1102" y1="576" x2="1084" y2="576" stroke="var(--sk-blue-line)" stroke-width="2.5"/>
      <line x1="1102" y1="598" x2="1072" y2="598" stroke="var(--sk-blue-line)" stroke-width="2.5"/>
      <line x1="1102" y1="620" x2="1058" y2="620" stroke="var(--sk-blue-line)" stroke-width="2.5"/>
      <rect x="1074" y="636" width="24" height="10" rx="2" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2.8"/>
      <line x1="1082" y1="636" x2="1082" y2="646" stroke="var(--sk-navy)" stroke-width="2"/>
      <line x1="1090" y1="636" x2="1090" y2="646" stroke="var(--sk-navy)" stroke-width="2"/>
    </g>

    <g id="motor-clipping-outer-race">
      <circle cx="960" cy="526" r="113" fill="var(--sk-card)"/>
      <path d="M 960 390 A 136 136 0 1 1 959.99 390 Z M 944.4 636.9 A 112 112 0 1 1 975.6 636.9 L 967 651 L 953 651 Z" fill="var(--sk-pale-strong)" fill-rule="evenodd" stroke="var(--sk-navy)" stroke-width="4.5"/>
      <path d="M 932 647 A 124 124 0 1 1 988 647" fill="none" stroke="var(--sk-blue-line)" stroke-width="2"/>
    </g>

    <g id="motor-clipping-notch">
      <path d="M 944.4 636.9 L 953 651 L 967 651 L 975.6 636.9 A 112 112 0 0 1 944.4 636.9 Z" fill="var(--sk-accent-soft)"/>
      <polyline points="944.4,636.9 953,651 967,651 975.6,636.9" fill="none" stroke="var(--sk-accent)" stroke-width="4.5"/>
    </g>

    <g id="motor-clipping-impact-pulse" transform="translate(960 638)" opacity="0">
      <path d="M -22 -4 A 22 22 0 0 1 22 -4" fill="none" stroke="var(--sk-accent)" stroke-width="4"/>
      <path d="M -36 -8 A 36 36 0 0 1 36 -8" fill="none" stroke="var(--sk-accent)" stroke-width="2.5"/>
    </g>

    <g id="motor-clipping-cage-assembly" transform="rotate(0 960 526)">
      <g id="motor-clipping-cage">
        <circle cx="960" cy="526" r="90" fill="none" stroke="var(--sk-blue-mid)" stroke-width="12"/>
        <circle cx="960" cy="526" r="96" fill="none" stroke="var(--sk-navy)" stroke-width="2.5"/>
        <circle cx="960" cy="526" r="84" fill="none" stroke="var(--sk-navy)" stroke-width="2.5"/>
      </g>

      <g id="motor-clipping-balls">
        <g id="motor-clipping-ball-0" transform="translate(1043.2 560.4)">
          <circle cx="0" cy="0" r="21" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="4"/>
          <path d="M -14 14 A 20 20 0 0 0 14 -14 A 22 22 0 0 1 -14 14 Z" fill="var(--sk-pale-strong)"/>
        </g>
        <g id="motor-clipping-ball-1" transform="translate(994.4 609.2)">
          <circle cx="0" cy="0" r="21" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="4"/>
          <path d="M -14 14 A 20 20 0 0 0 14 -14 A 22 22 0 0 1 -14 14 Z" fill="var(--sk-pale-strong)"/>
        </g>
        <g id="motor-clipping-ball-2" transform="translate(925.6 609.2)">
          <circle cx="0" cy="0" r="21" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="4"/>
          <path d="M -14 14 A 20 20 0 0 0 14 -14 A 22 22 0 0 1 -14 14 Z" fill="var(--sk-pale-strong)"/>
        </g>
        <g id="motor-clipping-ball-3" transform="translate(876.8 560.4)">
          <circle cx="0" cy="0" r="21" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="4"/>
          <path d="M -14 14 A 20 20 0 0 0 14 -14 A 22 22 0 0 1 -14 14 Z" fill="var(--sk-pale-strong)"/>
        </g>
        <g id="motor-clipping-ball-4" transform="translate(876.8 491.6)">
          <circle cx="0" cy="0" r="21" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="4"/>
          <path d="M -14 14 A 20 20 0 0 0 14 -14 A 22 22 0 0 1 -14 14 Z" fill="var(--sk-pale-strong)"/>
        </g>
        <g id="motor-clipping-ball-5" transform="translate(925.6 442.8)">
          <circle cx="0" cy="0" r="21" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="4"/>
          <path d="M -14 14 A 20 20 0 0 0 14 -14 A 22 22 0 0 1 -14 14 Z" fill="var(--sk-pale-strong)"/>
        </g>
        <g id="motor-clipping-ball-6" transform="translate(994.4 442.8)">
          <circle cx="0" cy="0" r="21" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="4"/>
          <path d="M -14 14 A 20 20 0 0 0 14 -14 A 22 22 0 0 1 -14 14 Z" fill="var(--sk-pale-strong)"/>
        </g>
        <g id="motor-clipping-ball-7" transform="translate(1043.2 491.6)">
          <circle cx="0" cy="0" r="21" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="4"/>
          <path d="M -14 14 A 20 20 0 0 0 14 -14 A 22 22 0 0 1 -14 14 Z" fill="var(--sk-pale-strong)"/>
        </g>
      </g>

      <g id="motor-clipping-cage-rivets">
        <g transform="translate(1050 526) rotate(0)">
          <rect x="-9" y="-5" width="18" height="10" rx="3" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="2.2"/>
          <circle cx="0" cy="0" r="4" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2"/>
        </g>
        <g transform="translate(1023.6 589.6) rotate(45)">
          <rect x="-9" y="-5" width="18" height="10" rx="3" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="2.2"/>
          <circle cx="0" cy="0" r="4" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2"/>
        </g>
        <g transform="translate(960 616) rotate(90)">
          <rect x="-9" y="-5" width="18" height="10" rx="3" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="2.2"/>
          <circle cx="0" cy="0" r="4" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2"/>
        </g>
        <g transform="translate(896.4 589.6) rotate(135)">
          <rect x="-9" y="-5" width="18" height="10" rx="3" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="2.2"/>
          <circle cx="0" cy="0" r="4" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2"/>
        </g>
        <g transform="translate(870 526) rotate(180)">
          <rect x="-9" y="-5" width="18" height="10" rx="3" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="2.2"/>
          <circle cx="0" cy="0" r="4" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2"/>
        </g>
        <g transform="translate(896.4 462.4) rotate(225)">
          <rect x="-9" y="-5" width="18" height="10" rx="3" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="2.2"/>
          <circle cx="0" cy="0" r="4" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2"/>
        </g>
        <g transform="translate(960 436) rotate(270)">
          <rect x="-9" y="-5" width="18" height="10" rx="3" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="2.2"/>
          <circle cx="0" cy="0" r="4" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2"/>
        </g>
        <g transform="translate(1023.6 462.4) rotate(315)">
          <rect x="-9" y="-5" width="18" height="10" rx="3" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="2.2"/>
          <circle cx="0" cy="0" r="4" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2"/>
        </g>
      </g>
    </g>

    <g id="motor-clipping-rotor" transform="rotate(0 960 526)">
      <g id="motor-clipping-inner-race">
        <path d="M 960 458 A 68 68 0 1 1 959.99 458 Z M 952 482.7 A 44 44 0 1 0 968 482.7 L 968 472 L 952 472 Z" fill="var(--sk-pale-strong)" fill-rule="evenodd" stroke="var(--sk-navy)" stroke-width="4.5"/>
        <path d="M 974 470.8 A 57 57 0 1 1 946 470.8" fill="none" stroke="var(--sk-blue-line)" stroke-width="2"/>
      </g>

      <g id="motor-clipping-shaft">
        <circle cx="960" cy="526" r="44" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="4.5"/>
        <path d="M 960 482 A 44 44 0 0 1 960 570 Z" fill="var(--sk-pale-strong)"/>
        <circle cx="960" cy="526" r="44" fill="none" stroke="var(--sk-navy)" stroke-width="4.5"/>
        <line x1="960" y1="491" x2="960" y2="516" stroke="var(--sk-blue-line)" stroke-width="2.6"/>
        <path d="M 944 499 A 30 30 0 0 1 989 522" fill="none" stroke="var(--sk-blue-line)" stroke-width="2.8"/>
        <polygon points="990,526 983,517 994,515" fill="var(--sk-blue-line)"/>
        <circle cx="960" cy="526" r="7" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="3"/>
      </g>

      <rect id="motor-clipping-key" x="952" y="472" width="16" height="19" rx="1" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="3"/>
    </g>
  </g>
  </g>
</svg>
`;
