JavaScript
FILE: scene.svg.js
const ART = `
<svg id="why-kurtosis-svg" xmlns="http://www.w3.org/2000/svg" viewBox="0 236 1920 640" width="1920" height="640">
  <defs>
    <clipPath id="why-kurtosis-earth-clip">
      <circle cx="1040" cy="5638" r="4900"/>
    </clipPath>
    <clipPath id="why-kurtosis-dish-clip">
      <ellipse cx="0" cy="0" rx="108" ry="37"/>
    </clipPath>
    <clipPath id="why-kurtosis-hub-clip">
      <rect x="-14" y="-9" width="28" height="14" rx="4"/>
    </clipPath>
  </defs>

  <g id="why-kurtosis-sky">
    <path id="why-kurtosis-orbit-track" d="M 1110 317.5 A 5321 5321 0 0 1 1920 390.3" fill="none" stroke="var(--sk-pale-border)" stroke-width="2.5" stroke-dasharray="14 14" stroke-linecap="round"/>

    <g fill="var(--sk-pale-border)">
      <path d="M 1152 258 L 1154.5 264.5 L 1161 267 L 1154.5 269.5 L 1152 276 L 1149.5 269.5 L 1143 267 L 1149.5 264.5 Z"/>
      <path d="M 1838 396 L 1840.2 401.8 L 1846 404 L 1840.2 406.2 L 1838 412 L 1835.8 406.2 L 1830 404 L 1835.8 401.8 Z"/>
      <circle cx="1726" cy="259" r="3"/>
      <circle cx="1872" cy="512" r="2.8"/>
      <circle cx="1136" cy="436" r="2.6"/>
      <circle cx="1846" cy="648" r="2.8"/>
      <circle cx="1116" cy="656" r="2.5"/>
    </g>
  </g>

  <g id="why-kurtosis-clouds">
    <g id="why-kurtosis-cloud-0" transform="translate(1664 716)">
      <path d="M -28 8 H 28 A 9 9 0 0 0 26 -10 A 13 13 0 0 0 4 -14 A 11 11 0 0 0 -16 -6 A 8 8 0 0 0 -28 8 Z" fill="var(--sk-card)" stroke="var(--sk-pale-border)" stroke-width="2.5" stroke-linejoin="round"/>
    </g>
    <g id="why-kurtosis-cloud-1" transform="translate(1802 742)">
      <path d="M -22 7 H 22 A 7 7 0 0 0 20 -7 A 10 10 0 0 0 2 -11 A 9 9 0 0 0 -12 -5 A 6.5 6.5 0 0 0 -22 7 Z" fill="var(--sk-card)" stroke="var(--sk-pale-border)" stroke-width="2.5" stroke-linejoin="round"/>
    </g>
  </g>

  <g id="why-kurtosis-earth-layer">
    <path d="M -20 838 A 4916 4916 0 0 1 1940 805 L 1940 890 L -20 890 Z" fill="var(--sk-pale-strong)" stroke="var(--sk-pale-border)" stroke-width="2.5"/>
    <path d="M -20 854 A 4900 4900 0 0 1 1940 821 L 1940 890 L -20 890 Z" fill="var(--sk-blue-mid)"/>

    <g clip-path="url(#why-kurtosis-earth-clip)">
      <path d="M -20 838 L 190 802 Q 290 788 380 788 L 448 804 Q 540 824 630 818 Q 716 812 790 834 L 836 888 L -20 888 Z" fill="var(--sk-pale)" stroke="var(--sk-blue-line)" stroke-width="3" stroke-linejoin="round"/>
      <path d="M -20 854 L 185 824 Q 292 808 380 812 Q 465 828 532 848 L 548 888 L -20 888 Z" fill="var(--sk-pale-strong)"/>

      <path d="M 1068 888 L 1094 812 Q 1126 756 1168 728 L 1468 730 Q 1520 762 1554 812 L 1576 888 Z" fill="var(--sk-pale)" stroke="var(--sk-blue-line)" stroke-width="3" stroke-linejoin="round"/>
      <path d="M 1118 888 Q 1146 818 1196 792 Q 1296 774 1408 796 Q 1474 818 1506 888 Z" fill="var(--sk-pale-strong)"/>

      <g fill="none" stroke="var(--sk-pale-border)" stroke-width="2.2" stroke-linecap="round">
        <path d="M 1272 768 Q 1344 762 1416 770"/>
        <path d="M 1258 784 Q 1344 776 1432 786"/>
        <path d="M 1280 800 Q 1346 794 1412 802"/>
        <path d="M 1244 824 Q 1318 818 1396 826"/>
        <path d="M 1262 842 Q 1326 838 1384 844"/>
      </g>

      <g id="why-kurtosis-ripples"></g>
    </g>

    <path d="M -20 854 A 4900 4900 0 0 1 1940 821" fill="none" stroke="var(--sk-navy)" stroke-width="5" stroke-linecap="round"/>

    <g id="why-kurtosis-trees" stroke-linecap="round" stroke-linejoin="round">
      <g transform="translate(1248 742) rotate(2.4)">
        <line x1="0" y1="0" x2="0" y2="-16" stroke="var(--sk-navy)" stroke-width="2.8"/>
        <ellipse cx="0" cy="-22" rx="9" ry="11" fill="var(--sk-blue-line)" stroke="var(--sk-navy)" stroke-width="2.4"/>
      </g>
      <g transform="translate(1268 743) rotate(2.7)">
        <line x1="0" y1="0" x2="0" y2="-12" stroke="var(--sk-navy)" stroke-width="2.6"/>
        <ellipse cx="0" cy="-16" rx="7" ry="8.5" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="2.2"/>
      </g>
      <g transform="translate(1456 756) rotate(4.8)">
        <line x1="0" y1="0" x2="0" y2="-14" stroke="var(--sk-navy)" stroke-width="2.6"/>
        <polygon points="0,-32 -10,-12 10,-12" fill="var(--sk-blue-line)" stroke="var(--sk-navy)" stroke-width="2.4"/>
      </g>
      <g transform="translate(1476 758) rotate(5.0)">
        <line x1="0" y1="0" x2="0" y2="-11" stroke="var(--sk-navy)" stroke-width="2.4"/>
        <polygon points="0,-25 -8,-9 8,-9" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="2.2"/>
      </g>
      <g transform="translate(1498 761) rotate(5.3)">
        <line x1="0" y1="0" x2="0" y2="-12" stroke="var(--sk-navy)" stroke-width="2.4"/>
        <ellipse cx="0" cy="-16" rx="8" ry="9" fill="var(--sk-blue-line)" stroke="var(--sk-navy)" stroke-width="2.2"/>
      </g>
    </g>
  </g>

  <g id="why-kurtosis-tx" transform="translate(1192 740) rotate(1.8)" stroke-linecap="round" stroke-linejoin="round">
    <ellipse cx="0" cy="2" rx="36" ry="7" fill="var(--sk-pale-border)" opacity="0.55"/>
    <rect x="-26" y="-8" width="52" height="9" rx="3" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="3"/>

    <rect x="-23" y="-26" width="16" height="18" rx="2" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="2.5"/>
    <line x1="-19" y1="-20" x2="-11" y2="-20" stroke="var(--sk-blue-line)" stroke-width="2"/>
    <line x1="-19" y1="-14" x2="-11" y2="-14" stroke="var(--sk-blue-line)" stroke-width="2"/>

    <line x1="-9" y1="-8" x2="-4" y2="-62" stroke="var(--sk-navy)" stroke-width="3"/>
    <line x1="9" y1="-8" x2="4" y2="-62" stroke="var(--sk-navy)" stroke-width="3"/>
    <line x1="-8" y1="-24" x2="8" y2="-24" stroke="var(--sk-navy)" stroke-width="2.2"/>
    <line x1="-6" y1="-42" x2="6" y2="-42" stroke="var(--sk-navy)" stroke-width="2.2"/>
    <line x1="-9" y1="-8" x2="8" y2="-24" stroke="var(--sk-navy)" stroke-width="2"/>
    <line x1="9" y1="-8" x2="-8" y2="-24" stroke="var(--sk-navy)" stroke-width="2"/>
    <line x1="-8" y1="-24" x2="6" y2="-42" stroke="var(--sk-navy)" stroke-width="2"/>
    <line x1="8" y1="-24" x2="-6" y2="-42" stroke="var(--sk-navy)" stroke-width="2"/>
    <line x1="-6" y1="-42" x2="4" y2="-62" stroke="var(--sk-navy)" stroke-width="2"/>
    <line x1="6" y1="-42" x2="-4" y2="-62" stroke="var(--sk-navy)" stroke-width="2"/>

    <g transform="translate(0 -66) rotate(30.1)">
      <circle id="why-kurtosis-tx-pulse-0" cx="0" cy="-14" r="10" fill="none" stroke="var(--sk-accent)" stroke-width="3" opacity="0.6"/>
      <circle id="why-kurtosis-tx-pulse-1" cx="0" cy="-14" r="16" fill="none" stroke="var(--sk-accent)" stroke-width="2.5" opacity="0.35"/>
      <rect x="-5" y="-2" width="10" height="8" rx="2" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="2.4"/>
      <path d="M -20 -6 Q 0 12 20 -6" fill="var(--sk-accent-soft)" stroke="var(--sk-accent)" stroke-width="4.2"/>
      <path d="M -20 -6 Q 0 4 20 -6" fill="none" stroke="var(--sk-navy)" stroke-width="2"/>
      <line x1="0" y1="3" x2="0" y2="-14" stroke="var(--sk-navy)" stroke-width="2.5"/>
      <line x1="-13" y1="-1" x2="0" y2="-14" stroke="var(--sk-navy)" stroke-width="1.8"/>
      <line x1="13" y1="-1" x2="0" y2="-14" stroke="var(--sk-navy)" stroke-width="1.8"/>
      <circle cx="0" cy="-14" r="5.5" fill="var(--sk-accent)" stroke="var(--sk-navy)" stroke-width="2.2"/>
    </g>
  </g>

  <g id="why-kurtosis-waves"></g>

  <line id="why-kurtosis-leader-line" x1="1536" y1="386" x2="1570" y2="448" stroke="var(--sk-pale-border)" stroke-width="2.8" stroke-dasharray="6 7" stroke-linecap="round"/>
  <circle cx="1570" cy="448" r="4.5" fill="var(--sk-card)" stroke="var(--sk-blue-line)" stroke-width="2.5"/>

  <g id="why-kurtosis-sat-assembly">
    <g stroke-linecap="round" stroke-linejoin="round">
      <line x1="1437.6" y1="371.4" x2="1297.6" y2="421.4" stroke="var(--sk-navy)" stroke-width="4"/>
      <line x1="1442.4" y1="384.6" x2="1302.4" y2="434.6" stroke="var(--sk-navy)" stroke-width="4"/>
      <line x1="1437.6" y1="371.4" x2="1405.5" y2="395.5" stroke="var(--sk-blue-line)" stroke-width="2.5"/>
      <line x1="1401.5" y1="384.2" x2="1370.5" y2="408.2" stroke="var(--sk-blue-line)" stroke-width="2.5"/>
      <line x1="1366.5" y1="396.8" x2="1335.5" y2="420.8" stroke="var(--sk-blue-line)" stroke-width="2.5"/>
      <line x1="1331.5" y1="409.4" x2="1302.4" y2="434.6" stroke="var(--sk-blue-line)" stroke-width="2.5"/>
      <path d="M 1422 390 Q 1392 418 1362 426" fill="none" stroke="var(--sk-navy)" stroke-width="2.2"/>
      <circle cx="1440" cy="378" r="6" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="3"/>

      <line x1="1363" y1="406" x2="1352" y2="438" stroke="var(--sk-navy)" stroke-width="4"/>
      <g transform="translate(1352 440) rotate(44)">
        <rect x="-7" y="-6" width="14" height="10" rx="2" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="2.8"/>
        <polygon points="-7,4 7,4 14,20 -14,20" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="3"/>
        <ellipse cx="0" cy="20" rx="14" ry="4" fill="var(--sk-blue-deep)" stroke="var(--sk-navy)" stroke-width="2.6"/>
      </g>

      <g transform="translate(1300 448) rotate(3)">
        <rect x="-5" y="16" width="10" height="32" rx="3" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="3.2"/>
        <path d="M -34 30 C -40 42 40 42 34 30" fill="none" stroke="var(--sk-blue-line)" stroke-width="2.8"/>
        <polygon points="36,27 25,30 33,36" fill="var(--sk-blue-line)"/>

        <rect x="-20" y="-20" width="40" height="36" rx="6" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="4"/>
        <rect x="-24" y="-22" width="48" height="7" rx="3" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="3"/>
        <rect x="-24" y="12" width="48" height="7" rx="3" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="3"/>
        <circle cx="-15" cy="-18.5" r="1.8" fill="var(--sk-navy)"/>
        <circle cx="0" cy="-18.5" r="1.8" fill="var(--sk-navy)"/>
        <circle cx="15" cy="-18.5" r="1.8" fill="var(--sk-navy)"/>

        <rect x="-14" y="-9" width="28" height="14" rx="4" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="2.4"/>
        <g clip-path="url(#why-kurtosis-hub-clip)">
          <rect id="why-kurtosis-hub-mark" x="-4" y="-9" width="8" height="14" rx="2" fill="var(--sk-blue-mid)"/>
        </g>
      </g>
    </g>

    <g id="why-kurtosis-dish" transform="translate(1300 496) rotate(3)" stroke-linecap="round" stroke-linejoin="round">
      <ellipse cx="0" cy="7" rx="112" ry="40" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="4"/>
      <ellipse cx="0" cy="0" rx="112" ry="40" fill="var(--sk-pale)"/>

      <g clip-path="url(#why-kurtosis-dish-clip)">
        <ellipse cx="0" cy="0" rx="74" ry="25" fill="none" stroke="var(--sk-pale-border)" stroke-width="2"/>
        <ellipse cx="0" cy="0" rx="38" ry="13" fill="none" stroke="var(--sk-pale-border)" stroke-width="2"/>
        <g id="why-kurtosis-dish-ribs"></g>
      </g>

      <ellipse cx="0" cy="0" rx="112" ry="40" fill="none" stroke="var(--sk-navy)" stroke-width="4.5"/>
      <g id="why-kurtosis-dish-lugs"></g>

      <ellipse id="why-kurtosis-dish-hit" cx="-12" cy="24" rx="28" ry="11" fill="var(--sk-accent-soft)" stroke="var(--sk-accent)" stroke-width="3" opacity="0"/>

      <ellipse cx="0" cy="0" rx="15" ry="6.5" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="3"/>
      <circle cx="0" cy="0" r="2.6" fill="var(--sk-card)"/>
    </g>

    <g transform="translate(1488 338) rotate(5)" stroke-linecap="round" stroke-linejoin="round">
      <line x1="28" y1="-36" x2="28" y2="-62" stroke="var(--sk-navy)" stroke-width="3.2"/>
      <circle cx="28" cy="-64" r="4.5" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="2.5"/>

      <polygon points="-36,-36 -18,-36 -22,-56 -40,-56" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="3.2"/>
      <ellipse cx="-31" cy="-56" rx="9" ry="3.2" fill="var(--sk-blue-deep)" stroke="var(--sk-navy)" stroke-width="2.2"/>

      <line x1="-54" y1="-12" x2="-92" y2="-8" stroke="var(--sk-navy)" stroke-width="3.6"/>
      <line x1="-54" y1="16" x2="-92" y2="12" stroke="var(--sk-navy)" stroke-width="3.6"/>
      <line x1="-54" y1="-12" x2="-92" y2="12" stroke="var(--sk-blue-line)" stroke-width="2.2"/>
      <line x1="54" y1="-12" x2="92" y2="-8" stroke="var(--sk-navy)" stroke-width="3.6"/>
      <line x1="54" y1="16" x2="92" y2="12" stroke="var(--sk-navy)" stroke-width="3.6"/>
      <line x1="54" y1="-12" x2="92" y2="12" stroke="var(--sk-blue-line)" stroke-width="2.2"/>

      <g id="why-kurtosis-solar-wings">
        <rect x="-298" y="-32" width="64" height="64" rx="4" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="4"/>
        <rect x="-227" y="-32" width="64" height="64" rx="4" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="4"/>
        <rect x="-156" y="-32" width="64" height="64" rx="4" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="4"/>

        <rect x="92" y="-32" width="64" height="64" rx="4" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="4"/>
        <rect x="163" y="-32" width="64" height="64" rx="4" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="4"/>
        <rect x="234" y="-32" width="64" height="64" rx="4" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="4"/>

        <rect x="-296" y="-30" width="60" height="9" rx="2" fill="var(--sk-blue-mid)"/>
        <rect x="-225" y="-30" width="60" height="9" rx="2" fill="var(--sk-blue-mid)"/>
        <rect x="-154" y="-30" width="60" height="9" rx="2" fill="var(--sk-blue-mid)"/>
        <rect x="94" y="-30" width="60" height="9" rx="2" fill="var(--sk-blue-mid)"/>
        <rect x="165" y="-30" width="60" height="9" rx="2" fill="var(--sk-blue-mid)"/>
        <rect x="236" y="-30" width="60" height="9" rx="2" fill="var(--sk-blue-mid)"/>

        <g id="why-kurtosis-solar-grids"></g>

        <line x1="-234" y1="-16" x2="-227" y2="-16" stroke="var(--sk-navy)" stroke-width="3.5"/>
        <line x1="-234" y1="16" x2="-227" y2="16" stroke="var(--sk-navy)" stroke-width="3.5"/>
        <line x1="-163" y1="-16" x2="-156" y2="-16" stroke="var(--sk-navy)" stroke-width="3.5"/>
        <line x1="-163" y1="16" x2="-156" y2="16" stroke="var(--sk-navy)" stroke-width="3.5"/>
        <line x1="156" y1="-16" x2="163" y2="-16" stroke="var(--sk-navy)" stroke-width="3.5"/>
        <line x1="156" y1="16" x2="163" y2="16" stroke="var(--sk-navy)" stroke-width="3.5"/>
        <line x1="227" y1="-16" x2="234" y2="-16" stroke="var(--sk-navy)" stroke-width="3.5"/>
        <line x1="227" y1="16" x2="234" y2="16" stroke="var(--sk-navy)" stroke-width="3.5"/>
      </g>

      <polygon points="-44,-36 44,-36 56,-24 56,32 44,44 -44,44 -56,32 -56,-24" fill="var(--sk-pale)"/>
      <polygon points="20,-36 44,-36 56,-24 56,32 44,44 20,44" fill="var(--sk-pale-strong)"/>
      <line x1="20" y1="-36" x2="20" y2="44" stroke="var(--sk-pale-border)" stroke-width="2.5"/>
      <polygon points="-44,-36 44,-36 56,-24 56,32 44,44 -44,44 -56,32 -56,-24" fill="none" stroke="var(--sk-navy)" stroke-width="4.5"/>

      <rect x="-40" y="-20" width="46" height="32" rx="4" fill="var(--sk-card)" stroke="var(--sk-blue-line)" stroke-width="2.4"/>
      <line x1="-32" y1="-12" x2="-2" y2="-12" stroke="var(--sk-pale-border)" stroke-width="2.5"/>
      <line x1="-32" y1="-4" x2="-2" y2="-4" stroke="var(--sk-pale-border)" stroke-width="2.5"/>
      <line x1="-32" y1="4" x2="-2" y2="4" stroke="var(--sk-pale-border)" stroke-width="2.5"/>

      <line x1="29" y1="-16" x2="46" y2="-16" stroke="var(--sk-blue-line)" stroke-width="2.6"/>
      <line x1="29" y1="-6" x2="46" y2="-6" stroke="var(--sk-blue-line)" stroke-width="2.6"/>
      <line x1="29" y1="4" x2="46" y2="4" stroke="var(--sk-blue-line)" stroke-width="2.6"/>
      <line x1="29" y1="14" x2="46" y2="14" stroke="var(--sk-blue-line)" stroke-width="2.6"/>

      <circle cx="-39" cy="28" r="2.8" fill="var(--sk-navy)"/>
      <circle cx="-26" cy="28" r="2.8" fill="var(--sk-blue-mid)"/>
      <circle cx="-13" cy="28" r="2.8" fill="var(--sk-blue-line)"/>
      <circle cx="43" cy="28" r="2.5" fill="var(--sk-navy)"/>
      <circle cx="-41" cy="-26" r="2.4" fill="var(--sk-navy)"/>
      <circle cx="41" cy="-26" r="2.4" fill="var(--sk-navy)"/>
      <circle cx="-41" cy="36" r="2.4" fill="var(--sk-navy)"/>
      <circle cx="41" cy="36" r="2.4" fill="var(--sk-navy)"/>
      <rect x="-24" y="42" width="48" height="6" rx="2" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="2.5"/>
    </g>
  </g>

  <g id="why-kurtosis-plate" stroke-linecap="round" stroke-linejoin="round">
    <rect x="1448" y="454" width="364" height="188" rx="18" fill="var(--sk-pale-border)" opacity="0.35"/>
    <rect x="1448" y="448" width="364" height="188" rx="18" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="4"/>

    <circle cx="1466" cy="466" r="3.8" fill="var(--sk-pale-border)"/>
    <circle cx="1794" cy="466" r="3.8" fill="var(--sk-pale-border)"/>
    <circle cx="1466" cy="618" r="3.8" fill="var(--sk-pale-border)"/>
    <circle cx="1794" cy="618" r="3.8" fill="var(--sk-pale-border)"/>

    <text x="1630" y="498" text-anchor="middle" font-family="inherit" font-weight="650" font-size="36" fill="var(--sk-navy)">Gaussian 3</text>

    <line x1="1484" y1="542" x2="1776" y2="542" stroke="var(--sk-pale-border)" stroke-width="5"/>
    <line x1="1484" y1="533" x2="1484" y2="551" stroke="var(--sk-pale-border)" stroke-width="4"/>
    <line x1="1776" y1="533" x2="1776" y2="551" stroke="var(--sk-pale-border)" stroke-width="4"/>

    <g id="why-kurtosis-departures">
      <rect x="1480" y="527" width="132" height="30" rx="15" fill="var(--sk-accent-soft)"/>
      <rect x="1648" y="527" width="132" height="30" rx="15" fill="var(--sk-accent-soft)"/>

      <g id="why-kurtosis-arrow-left">
        <line x1="1608" y1="542" x2="1504" y2="542" stroke="var(--sk-accent)" stroke-width="6"/>
        <polygon points="1486,542 1510,528 1510,556" fill="var(--sk-accent)"/>
      </g>
      <g id="why-kurtosis-arrow-right">
        <line x1="1652" y1="542" x2="1756" y2="542" stroke="var(--sk-accent)" stroke-width="6"/>
        <polygon points="1774,542 1750,528 1750,556" fill="var(--sk-accent)"/>
      </g>

      <path id="why-kurtosis-chev-left" d="M 1574 532 L 1562 542 L 1574 552" fill="none" stroke="var(--sk-card)" stroke-width="3.6" opacity="0"/>
      <path id="why-kurtosis-chev-right" d="M 1686 532 L 1698 542 L 1686 552" fill="none" stroke="var(--sk-card)" stroke-width="3.6" opacity="0"/>

      <text x="1540" y="606" text-anchor="middle" font-family="inherit" font-weight="650" font-size="36" fill="var(--sk-navy)">Below 3</text>
      <text x="1720" y="606" text-anchor="middle" font-family="inherit" font-weight="650" font-size="36" fill="var(--sk-navy)">Above 3</text>
    </g>

    <line x1="1630" y1="514" x2="1630" y2="568" stroke="var(--sk-navy)" stroke-width="3"/>
    <polygon points="1630,524 1644,542 1630,560 1616,542" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="3.5"/>
  </g>

  <g id="why-kurtosis-schematic">
    <rect x="1596" y="802" width="216" height="54" rx="12" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="3"/>
    <text x="1704" y="841" text-anchor="middle" font-family="inherit" font-weight="650" font-size="36" fill="var(--sk-navy)">Schematic</text>
  </g>
</svg>
`;
