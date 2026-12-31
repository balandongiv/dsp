JavaScript
FILE: scene.svg.js
const ART = `
<svg xmlns="http://www.w3.org/2000/svg" id="small-and-big-parcels-svg" viewBox="0 236 1920 628" role="img" aria-label="Water bench comparing a sum vessel and a product glass block fed by two matching sets of three glass parcels">
  <defs>
    <clipPath id="small-and-big-parcels-clip-s1-1"><rect x="781" y="344" width="106" height="98" rx="3"/></clipPath>
    <clipPath id="small-and-big-parcels-clip-s1-2"><rect x="939" y="344" width="106" height="98" rx="3"/></clipPath>
    <clipPath id="small-and-big-parcels-clip-s1-3"><rect x="1097" y="344" width="106" height="98" rx="3"/></clipPath>
    <clipPath id="small-and-big-parcels-clip-s2-1"><rect x="1349" y="344" width="106" height="98" rx="3"/></clipPath>
    <clipPath id="small-and-big-parcels-clip-s2-2"><rect x="1507" y="344" width="106" height="98" rx="3"/></clipPath>
    <clipPath id="small-and-big-parcels-clip-s2-3"><rect x="1665" y="344" width="106" height="98" rx="3"/></clipPath>
    <clipPath id="small-and-big-parcels-clip-sum"><rect x="900" y="586" width="184" height="214" rx="2"/></clipPath>
  </defs>

  <g id="small-and-big-parcels-bg-floor">
    <rect x="0" y="848" width="1920" height="16" fill="var(--sk-pale)"/>
    <line x1="0" y1="848" x2="1920" y2="848" stroke="var(--sk-pale-border)" stroke-width="3" stroke-linecap="round"/>
    <ellipse cx="751" cy="849" rx="30" ry="5" fill="var(--sk-pale-border)" opacity="0.5"/>
    <ellipse cx="1282" cy="849" rx="30" ry="5" fill="var(--sk-pale-border)" opacity="0.5"/>
    <ellipse cx="1803" cy="849" rx="30" ry="5" fill="var(--sk-pale-border)" opacity="0.5"/>
    <ellipse cx="1280" cy="851" rx="510" ry="4" fill="var(--sk-pale-border)" opacity="0.22"/>
  </g>

  <g id="small-and-big-parcels-wall-panel">
    <rect x="734" y="304" width="1090" height="522" rx="14" fill="var(--sk-pale)" stroke="var(--sk-pale-border)" stroke-width="2.5"/>
    <line x1="734" y1="472" x2="1824" y2="472" stroke="var(--sk-pale-border)" stroke-width="1.8"/>
    <line x1="734" y1="654" x2="1824" y2="654" stroke="var(--sk-pale-border)" stroke-width="1.8"/>
    <line x1="1282" y1="304" x2="1282" y2="826" stroke="var(--sk-pale-border)" stroke-width="1.8"/>
    <line x1="1008" y1="304" x2="1008" y2="456" stroke="var(--sk-pale-border)" stroke-width="1.4" opacity="0.6"/>
    <line x1="1556" y1="304" x2="1556" y2="456" stroke="var(--sk-pale-border)" stroke-width="1.4" opacity="0.6"/>
    <rect x="756" y="534" width="1040" height="10" rx="2" fill="var(--sk-pale-strong)" stroke="var(--sk-pale-border)" stroke-width="2"/>
    <circle cx="772" cy="539" r="2.5" fill="var(--sk-navy)"/>
    <circle cx="1264" cy="539" r="2.5" fill="var(--sk-navy)"/>
    <circle cx="1300" cy="539" r="2.5" fill="var(--sk-navy)"/>
    <circle cx="1780" cy="539" r="2.5" fill="var(--sk-navy)"/>
  </g>

  <g id="small-and-big-parcels-bench-legs">
    <rect x="742" y="478" width="18" height="360" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="3.5" stroke-linejoin="round"/>
    <rect x="753" y="480" width="5" height="356" fill="var(--sk-pale-border)"/>
    <polygon points="760,478 784,478 760,502" fill="var(--sk-pale-border)" stroke="var(--sk-navy)" stroke-width="2.5" stroke-linejoin="round"/>
    <rect x="735" y="838" width="32" height="10" rx="3" fill="var(--sk-navy)"/>

    <rect x="1273" y="478" width="18" height="360" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="3.5" stroke-linejoin="round"/>
    <rect x="1284" y="480" width="5" height="356" fill="var(--sk-pale-border)"/>
    <polygon points="1273,478 1249,478 1273,502" fill="var(--sk-pale-border)" stroke="var(--sk-navy)" stroke-width="2.5" stroke-linejoin="round"/>
    <polygon points="1291,478 1315,478 1291,502" fill="var(--sk-pale-border)" stroke="var(--sk-navy)" stroke-width="2.5" stroke-linejoin="round"/>
    <rect x="1266" y="838" width="32" height="10" rx="3" fill="var(--sk-navy)"/>

    <rect x="1794" y="478" width="18" height="360" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="3.5" stroke-linejoin="round"/>
    <rect x="1805" y="480" width="5" height="356" fill="var(--sk-pale-border)"/>
    <polygon points="1794,478 1770,478 1794,502" fill="var(--sk-pale-border)" stroke="var(--sk-navy)" stroke-width="2.5" stroke-linejoin="round"/>
    <rect x="1787" y="838" width="32" height="10" rx="3" fill="var(--sk-navy)"/>
  </g>

  <g id="small-and-big-parcels-bench-plinth">
    <rect x="734" y="826" width="1088" height="14" rx="4" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="3.5" stroke-linejoin="round"/>
    <line x1="738" y1="833" x2="1818" y2="833" stroke="var(--sk-pale-border)" stroke-width="2.5"/>
    <circle cx="751" cy="833" r="2.5" fill="var(--sk-navy)"/>
    <circle cx="860" cy="833" r="2.2" fill="var(--sk-navy)"/>
    <circle cx="1124" cy="833" r="2.2" fill="var(--sk-navy)"/>
    <circle cx="1282" cy="833" r="2.5" fill="var(--sk-navy)"/>
    <circle cx="1394" cy="833" r="2.2" fill="var(--sk-navy)"/>
    <circle cx="1712" cy="833" r="2.2" fill="var(--sk-navy)"/>
    <circle cx="1803" cy="833" r="2.5" fill="var(--sk-navy)"/>
  </g>

  <g id="small-and-big-parcels-bench-shelf">
    <rect x="734" y="456" width="1088" height="22" rx="5" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="4" stroke-linejoin="round"/>
    <rect x="736" y="470" width="1084" height="6" rx="2" fill="var(--sk-pale-border)"/>
    <line x1="742" y1="464" x2="1814" y2="464" stroke="var(--sk-pale-border)" stroke-width="2"/>
    <circle cx="754" cy="464" r="2.4" fill="var(--sk-navy)"/>
    <circle cx="913" cy="464" r="2.4" fill="var(--sk-navy)"/>
    <circle cx="1071" cy="464" r="2.4" fill="var(--sk-navy)"/>
    <circle cx="1282" cy="464" r="2.4" fill="var(--sk-navy)"/>
    <circle cx="1481" cy="464" r="2.4" fill="var(--sk-navy)"/>
    <circle cx="1639" cy="464" r="2.4" fill="var(--sk-navy)"/>
    <circle cx="1798" cy="464" r="2.4" fill="var(--sk-navy)"/>
  </g>

  <g id="small-and-big-parcels-label-filled">
    <path d="M913 292 L913 300 M834 300 L992 300 M834 300 L834 308 M992 300 L992 308" fill="none" stroke="var(--sk-blue-line)" stroke-width="3" stroke-linecap="round" stroke-linejoin="round"/>
    <rect x="763" y="240" width="300" height="52" rx="10" fill="var(--sk-card)" stroke="var(--sk-blue-line)" stroke-width="3"/>
    <text x="913" y="280" text-anchor="middle" font-family="inherit" font-size="40" font-weight="650" fill="var(--sk-navy)">Filled parcels</text>
  </g>

  <g id="small-and-big-parcels-label-empty">
    <path d="M1718 292 L1718 308" fill="none" stroke="var(--sk-accent)" stroke-width="3.5" stroke-linecap="round"/>
    <polygon points="1711,302 1725,302 1718,311" fill="var(--sk-accent)"/>
    <rect x="1388" y="240" width="420" height="52" rx="10" fill="var(--sk-card)" stroke="var(--sk-accent)" stroke-width="3"/>
    <text x="1598" y="280" text-anchor="middle" font-family="inherit" font-size="40" font-weight="650" fill="var(--sk-navy)">Nearly empty parcel</text>
  </g>

  <g id="small-and-big-parcels-pipes-sum">
    <path d="M834 516 L834 534 Q834 542 842 542 L922 542 Q930 542 930 550 L930 572" fill="none" stroke="var(--sk-navy)" stroke-width="16" stroke-linecap="round" stroke-linejoin="round"/>
    <path d="M834 516 L834 534 Q834 542 842 542 L922 542 Q930 542 930 550 L930 572" fill="none" stroke="var(--sk-pale-strong)" stroke-width="10" stroke-linecap="round" stroke-linejoin="round"/>
    <rect x="920" y="566" width="20" height="10" rx="2" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="2.5"/>

    <path d="M992 516 L992 572" fill="none" stroke="var(--sk-navy)" stroke-width="16" stroke-linecap="round"/>
    <path d="M992 516 L992 572" fill="none" stroke="var(--sk-pale-strong)" stroke-width="10" stroke-linecap="round"/>
    <rect x="982" y="566" width="20" height="10" rx="2" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="2.5"/>

    <path d="M1150 516 L1150 534 Q1150 542 1142 542 L1062 542 Q1054 542 1054 550 L1054 572" fill="none" stroke="var(--sk-navy)" stroke-width="16" stroke-linecap="round" stroke-linejoin="round"/>
    <path d="M1150 516 L1150 534 Q1150 542 1142 542 L1062 542 Q1054 542 1054 550 L1054 572" fill="none" stroke="var(--sk-card)" stroke-width="10" stroke-linecap="round" stroke-linejoin="round"/>
    <rect x="1044" y="566" width="20" height="10" rx="2" fill="var(--sk-accent-soft)" stroke="var(--sk-accent)" stroke-width="2.5"/>
    <rect x="1140" y="524" width="20" height="7" rx="2" fill="var(--sk-accent-soft)" stroke="var(--sk-accent)" stroke-width="2"/>
  </g>

  <g id="small-and-big-parcels-flow-sum">
    <path id="small-and-big-parcels-pipe-flow-s1" d="M1150 518 L1150 534 Q1150 542 1142 542 L1062 542 Q1054 542 1054 550 L1054 568" fill="none" stroke="var(--sk-blue-mid)" stroke-width="5.5" stroke-dasharray="10 10" stroke-linecap="round" stroke-linejoin="round"/>
    <line id="small-and-big-parcels-flow-sum-stream" x1="1054" y1="576" x2="1054" y2="616" stroke="var(--sk-blue-mid)" stroke-width="5.5" stroke-linecap="round" opacity="0"/>
    <circle id="small-and-big-parcels-drip-sum-1" cx="1054" cy="590" r="4.5" fill="var(--sk-blue-mid)" opacity="0"/>
    <circle id="small-and-big-parcels-drip-sum-2" cx="1054" cy="605" r="3.8" fill="var(--sk-blue-line)" opacity="0"/>
  </g>

  <g id="small-and-big-parcels-sum-vessel">
    <rect x="892" y="586" width="200" height="218" rx="4" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="4" stroke-linejoin="round"/>
    <g clip-path="url(#small-and-big-parcels-clip-sum)">
      <rect id="small-and-big-parcels-sum-p1" x="900" y="738.8" width="184" height="61.2" fill="var(--sk-blue-band)"/>
      <rect id="small-and-big-parcels-sum-p2" x="900" y="677.6" width="184" height="61.2" fill="var(--sk-blue-mid)"/>
      <rect id="small-and-big-parcels-sum-p3" x="900" y="616.4" width="184" height="61.2" fill="var(--sk-blue-line)"/>
      <line x1="900" y1="738.8" x2="1084" y2="738.8" stroke="var(--sk-card)" stroke-width="2" opacity="0.45"/>
      <line x1="900" y1="677.6" x2="1084" y2="677.6" stroke="var(--sk-card)" stroke-width="2" opacity="0.5"/>
      <path id="small-and-big-parcels-sum-wave" d="M900 616.4 Q946 613.4 992 616.4 T1084 616.4" fill="none" stroke="var(--sk-accent)" stroke-width="4" stroke-linecap="round"/>
      <ellipse id="small-and-big-parcels-sum-ripple" cx="1054" cy="616.4" rx="10" ry="2.6" fill="none" stroke="var(--sk-card)" stroke-width="2" opacity="0"/>
      <circle id="small-and-big-parcels-sum-bub-1" cx="934" cy="770" r="3.5" fill="var(--sk-pale-strong)" opacity="0.55"/>
      <circle id="small-and-big-parcels-sum-bub-2" cx="1028" cy="712" r="3" fill="var(--sk-pale-strong)" opacity="0.5"/>
    </g>
    <rect x="910" y="596" width="8" height="196" rx="4" fill="var(--sk-card)" opacity="0.55"/>
    <line id="small-and-big-parcels-sum-start-line" x1="896" y1="616.4" x2="1088" y2="616.4" stroke="var(--sk-accent)" stroke-width="2.2" stroke-dasharray="6 6" opacity="0.8"/>
    <line x1="900" y1="612" x2="914" y2="612" stroke="var(--sk-navy)" stroke-width="2.5" stroke-linecap="round"/>
    <line x1="900" y1="644" x2="910" y2="644" stroke="var(--sk-navy)" stroke-width="2" stroke-linecap="round"/>
    <line x1="900" y1="676" x2="916" y2="676" stroke="var(--sk-navy)" stroke-width="2.5" stroke-linecap="round"/>
    <line x1="900" y1="708" x2="910" y2="708" stroke="var(--sk-navy)" stroke-width="2" stroke-linecap="round"/>
    <line x1="900" y1="740" x2="916" y2="740" stroke="var(--sk-navy)" stroke-width="2.5" stroke-linecap="round"/>
    <line x1="900" y1="772" x2="910" y2="772" stroke="var(--sk-navy)" stroke-width="2" stroke-linecap="round"/>
    <rect x="880" y="574" width="224" height="13" rx="6" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="3.5"/>
    <rect x="892" y="586" width="200" height="218" rx="4" fill="none" stroke="var(--sk-navy)" stroke-width="4" stroke-linejoin="round"/>
    <line id="small-and-big-parcels-sum-delta-bar" x1="1108" y1="616.4" x2="1108" y2="616.4" stroke="var(--sk-accent)" stroke-width="6" stroke-linecap="round"/>
    <line x1="1100" y1="616.4" x2="1116" y2="616.4" stroke="var(--sk-accent)" stroke-width="2.5" stroke-linecap="round"/>
    <circle id="small-and-big-parcels-sum-delta-dot" cx="1108" cy="616.4" r="4" fill="var(--sk-accent)" opacity="0"/>
  </g>

  <g id="small-and-big-parcels-sum-pedestal">
    <rect x="876" y="804" width="232" height="22" rx="4" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="3.5" stroke-linejoin="round"/>
    <circle cx="892" cy="815" r="2.8" fill="var(--sk-navy)"/>
    <circle cx="916" cy="815" r="2.8" fill="var(--sk-navy)"/>
    <circle cx="1068" cy="815" r="2.8" fill="var(--sk-navy)"/>
    <circle cx="1092" cy="815" r="2.8" fill="var(--sk-navy)"/>
    <circle cx="992" cy="813" r="15" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="3"/>
    <rect x="989.5" y="804" width="5" height="18" rx="2" fill="var(--sk-navy)"/>
    <rect x="983" y="810.5" width="18" height="5" rx="2" fill="var(--sk-navy)"/>
  </g>

  <g id="small-and-big-parcels-pipes-product">
    <path d="M1402 516 L1402 536 Q1402 544 1394 544 L1370 544 Q1362 544 1362 552 L1362 780 Q1362 788 1370 788 L1418 788" fill="none" stroke="var(--sk-navy)" stroke-width="15" stroke-linecap="round" stroke-linejoin="round"/>
    <path d="M1402 516 L1402 536 Q1402 544 1394 544 L1370 544 Q1362 544 1362 552 L1362 780 Q1362 788 1370 788 L1418 788" fill="none" stroke="var(--sk-pale-strong)" stroke-width="9" stroke-linecap="round" stroke-linejoin="round"/>
    <rect x="1411" y="777" width="11" height="22" rx="2" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="2.5"/>

    <path d="M1560 516 L1560 542 Q1560 550 1552 550 L1518 550 Q1510 550 1510 558 L1510 590" fill="none" stroke="var(--sk-navy)" stroke-width="15" stroke-linecap="round" stroke-linejoin="round"/>
    <path d="M1560 516 L1560 542 Q1560 550 1552 550 L1518 550 Q1510 550 1510 558 L1510 590" fill="none" stroke="var(--sk-pale-strong)" stroke-width="9" stroke-linecap="round" stroke-linejoin="round"/>
    <rect x="1499" y="582" width="22" height="11" rx="2" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="2.5"/>

    <path d="M1718 516 L1718 536 Q1718 544 1726 544 L1740 544 Q1748 544 1748 552 L1748 806" fill="none" stroke="var(--sk-navy)" stroke-width="16" stroke-linecap="round" stroke-linejoin="round"/>
    <path d="M1718 516 L1718 536 Q1718 544 1726 544 L1740 544 Q1748 544 1748 552 L1748 806" fill="none" stroke="var(--sk-card)" stroke-width="10" stroke-linecap="round" stroke-linejoin="round"/>
    <rect x="1708" y="524" width="20" height="7" rx="2" fill="var(--sk-accent-soft)" stroke="var(--sk-accent)" stroke-width="2"/>
    <rect x="1733" y="806" width="30" height="20" rx="3" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="3"/>
    <circle cx="1740" cy="816" r="2.2" fill="var(--sk-navy)"/>
    <circle cx="1756" cy="816" r="2.2" fill="var(--sk-navy)"/>
  </g>

  <g id="small-and-big-parcels-flow-product">
    <path id="small-and-big-parcels-pipe-flow-s2" d="M1718 518 L1718 536 Q1718 544 1726 544 L1740 544 Q1748 544 1748 552 L1748 798" fill="none" stroke="var(--sk-blue-mid)" stroke-width="5.5" stroke-dasharray="10 10" stroke-linecap="round" stroke-linejoin="round"/>
    <circle id="small-and-big-parcels-drip-prod-1" cx="1748" cy="586" r="4" fill="var(--sk-blue-mid)" opacity="0"/>
    <circle id="small-and-big-parcels-drip-prod-2" cx="1748" cy="642" r="3.6" fill="var(--sk-blue-line)" opacity="0"/>
  </g>

  <g id="small-and-big-parcels-product-cradle">
    <rect x="1432" y="808" width="20" height="18" fill="var(--sk-pale-border)" stroke="var(--sk-navy)" stroke-width="3"/>
    <rect x="1576" y="808" width="20" height="18" fill="var(--sk-pale-border)" stroke="var(--sk-navy)" stroke-width="3"/>
    <rect x="1672" y="762" width="18" height="64" fill="var(--sk-pale-border)" stroke="var(--sk-navy)" stroke-width="3"/>
    <polygon points="1414,796 1614,796 1704,743 1504,743" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="3.2" stroke-linejoin="round"/>
    <polygon points="1614,796 1704,743 1704,757 1614,812" fill="var(--sk-pale-border)" stroke="var(--sk-navy)" stroke-width="3.2" stroke-linejoin="round"/>
    <rect x="1414" y="796" width="200" height="16" rx="2" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="3.2" stroke-linejoin="round"/>
    <circle cx="1428" cy="804" r="2.2" fill="var(--sk-navy)"/>
    <circle cx="1600" cy="804" r="2.2" fill="var(--sk-navy)"/>
    <circle cx="1515" cy="813" r="14" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="3"/>
    <g transform="translate(1515 813) rotate(45)">
      <rect x="-2.4" y="-8.5" width="4.8" height="17" rx="2" fill="var(--sk-navy)"/>
      <rect x="-8.5" y="-2.4" width="17" height="4.8" rx="2" fill="var(--sk-navy)"/>
    </g>
  </g>

  <g id="small-and-big-parcels-product-cage-back">
    <polygon points="1422,796 1608,796 1696,744 1510,744" fill="var(--sk-card)" opacity="0.6"/>
    <line x1="1510" y1="744" x2="1510" y2="592" stroke="var(--sk-pale-border)" stroke-width="2.5" stroke-dasharray="6 5"/>
    <line x1="1510" y1="744" x2="1422" y2="796" stroke="var(--sk-pale-border)" stroke-width="2.5" stroke-dasharray="6 5"/>
    <line x1="1510" y1="744" x2="1696" y2="744" stroke="var(--sk-pale-border)" stroke-width="2.5" stroke-dasharray="6 5"/>
    <line x1="1422" y1="802" x2="1589.4" y2="802" stroke="var(--sk-blue-line)" stroke-width="4" stroke-linecap="round"/>
    <line x1="1603" y1="794" x2="1682.2" y2="747.2" stroke="var(--sk-blue-line)" stroke-width="4" stroke-linecap="round"/>
  </g>

  <g id="small-and-big-parcels-product-liquid">
    <polygon id="small-and-big-parcels-prod-front" points="1422,796 1589.4,796 1589.4,659.2 1422,659.2" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="2.8" stroke-linejoin="round"/>
    <polygon id="small-and-big-parcels-prod-side" points="1589.4,796 1668.6,749.2 1668.6,612.4 1589.4,659.2" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="2.8" stroke-linejoin="round"/>
    <polygon id="small-and-big-parcels-prod-top-base" points="1422,659.2 1589.4,659.2 1668.6,612.4 1501.2,612.4" fill="var(--sk-card)"/>
    <polygon id="small-and-big-parcels-prod-top-tint" points="1422,659.2 1589.4,659.2 1668.6,612.4 1501.2,612.4" fill="var(--sk-blue-mid)" opacity="0.58" stroke="var(--sk-navy)" stroke-width="2.8" stroke-linejoin="round"/>
    <path id="small-and-big-parcels-prod-rip1" d="M1452 642.8 Q1494 640.3 1536 642.8 T1615 642.8" fill="none" stroke="var(--sk-card)" stroke-width="2.2" stroke-linecap="round" opacity="0.65"/>
    <path id="small-and-big-parcels-prod-rip2" d="M1482 626.4 Q1522 624.2 1564 626.4 T1642 626.4" fill="none" stroke="var(--sk-card)" stroke-width="2" stroke-linecap="round" opacity="0.55"/>
    <polyline id="small-and-big-parcels-prod-top-edge" points="1422,659.2 1589.4,659.2 1668.6,612.4" fill="none" stroke="var(--sk-accent)" stroke-width="4" stroke-linecap="round" stroke-linejoin="round"/>
  </g>

  <g id="small-and-big-parcels-product-cage-front">
    <polygon points="1422,659.2 1589.4,659.2 1668.6,612.4 1501.2,612.4" fill="none" stroke="var(--sk-accent)" stroke-width="2" stroke-dasharray="6 6" opacity="0.72"/>
    <polyline points="1422,796 1422,644 1608,644 1608,796" fill="none" stroke="var(--sk-blue-line)" stroke-width="3" stroke-linejoin="round"/>
    <polyline points="1422,644 1510,592 1696,592 1696,744 1608,796" fill="none" stroke="var(--sk-blue-line)" stroke-width="3" stroke-linejoin="round"/>
    <line x1="1608" y1="644" x2="1696" y2="592" stroke="var(--sk-blue-line)" stroke-width="3" stroke-linecap="round"/>
    <line x1="1422" y1="796" x2="1608" y2="796" stroke="var(--sk-blue-line)" stroke-width="3" stroke-linecap="round"/>
    <line x1="1431" y1="658" x2="1431" y2="782" stroke="var(--sk-card)" stroke-width="4" stroke-linecap="round" opacity="0.5"/>
  </g>

  <g id="small-and-big-parcels-height-rail">
    <line x1="1716" y1="749.2" x2="1716" y2="612.4" stroke="var(--sk-pale-border)" stroke-width="3" stroke-dasharray="4 4"/>
    <line id="small-and-big-parcels-prod-height-bar" x1="1716" y1="749.2" x2="1716" y2="612.4" stroke="var(--sk-accent)" stroke-width="6" stroke-linecap="round"/>
    <line x1="1708" y1="612.4" x2="1724" y2="612.4" stroke="var(--sk-accent)" stroke-width="2.5" stroke-linecap="round"/>
    <line x1="1708" y1="749.2" x2="1724" y2="749.2" stroke="var(--sk-accent)" stroke-width="2.5" stroke-linecap="round"/>
    <g id="small-and-big-parcels-prod-caliper" transform="translate(0 612.4)">
      <line x1="1672" y1="0" x2="1742" y2="0" stroke="var(--sk-accent)" stroke-width="3.5" stroke-linecap="round"/>
      <polygon points="1668,0 1680,-6 1680,6" fill="var(--sk-accent)"/>
      <rect x="1736" y="-8" width="24" height="16" rx="4" fill="var(--sk-accent)" stroke="var(--sk-navy)" stroke-width="2.5"/>
    </g>
  </g>

  <g id="small-and-big-parcels-tap-s1-1">
    <rect x="818" y="478" width="32" height="7" rx="2" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="2.5"/>
    <rect x="824" y="485" width="20" height="22" rx="3" fill="var(--sk-pale-border)" stroke="var(--sk-navy)" stroke-width="2.8"/>
    <rect x="827" y="507" width="14" height="11" rx="2" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="2.5"/>
    <g id="small-and-big-parcels-wheel-s1-1" transform="translate(834 496)">
      <rect x="-17" y="-3.2" width="34" height="6.4" rx="3" fill="var(--sk-blue-line)" stroke="var(--sk-navy)" stroke-width="2"/>
      <circle r="5" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2"/>
    </g>
  </g>
  <g id="small-and-big-parcels-tap-s1-2">
    <rect x="976" y="478" width="32" height="7" rx="2" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="2.5"/>
    <rect x="982" y="485" width="20" height="22" rx="3" fill="var(--sk-pale-border)" stroke="var(--sk-navy)" stroke-width="2.8"/>
    <rect x="985" y="507" width="14" height="11" rx="2" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="2.5"/>
    <g id="small-and-big-parcels-wheel-s1-2" transform="translate(992 496)">
      <rect x="-17" y="-3.2" width="34" height="6.4" rx="3" fill="var(--sk-blue-line)" stroke="var(--sk-navy)" stroke-width="2"/>
      <circle r="5" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2"/>
    </g>
  </g>
  <g id="small-and-big-parcels-tap-s1-3">
    <rect x="1134" y="478" width="32" height="7" rx="2" fill="var(--sk-accent-soft)" stroke="var(--sk-accent)" stroke-width="2.5"/>
    <rect x="1140" y="485" width="20" height="22" rx="3" fill="var(--sk-pale-border)" stroke="var(--sk-navy)" stroke-width="2.8"/>
    <rect x="1143" y="507" width="14" height="11" rx="2" fill="var(--sk-accent-soft)" stroke="var(--sk-navy)" stroke-width="2.5"/>
    <g id="small-and-big-parcels-wheel-s1-3" transform="translate(1150 496)">
      <rect x="-18" y="-3.5" width="36" height="7" rx="3.5" fill="var(--sk-accent)" stroke="var(--sk-navy)" stroke-width="2.2"/>
      <circle r="5.5" fill="var(--sk-accent-soft)" stroke="var(--sk-navy)" stroke-width="2"/>
    </g>
  </g>

  <g id="small-and-big-parcels-tap-s2-1">
    <rect x="1386" y="478" width="32" height="7" rx="2" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="2.5"/>
    <rect x="1392" y="485" width="20" height="22" rx="3" fill="var(--sk-pale-border)" stroke="var(--sk-navy)" stroke-width="2.8"/>
    <rect x="1395" y="507" width="14" height="11" rx="2" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="2.5"/>
    <g id="small-and-big-parcels-wheel-s2-1" transform="translate(1402 496)">
      <rect x="-17" y="-3.2" width="34" height="6.4" rx="3" fill="var(--sk-blue-line)" stroke="var(--sk-navy)" stroke-width="2"/>
      <circle r="5" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2"/>
    </g>
  </g>
  <g id="small-and-big-parcels-tap-s2-2">
    <rect x="1544" y="478" width="32" height="7" rx="2" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="2.5"/>
    <rect x="1550" y="485" width="20" height="22" rx="3" fill="var(--sk-pale-border)" stroke="var(--sk-navy)" stroke-width="2.8"/>
    <rect x="1553" y="507" width="14" height="11" rx="2" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="2.5"/>
    <g id="small-and-big-parcels-wheel-s2-2" transform="translate(1560 496)">
      <rect x="-17" y="-3.2" width="34" height="6.4" rx="3" fill="var(--sk-blue-line)" stroke="var(--sk-navy)" stroke-width="2"/>
      <circle r="5" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2"/>
    </g>
  </g>
  <g id="small-and-big-parcels-tap-s2-3">
    <rect x="1702" y="478" width="32" height="7" rx="2" fill="var(--sk-accent-soft)" stroke="var(--sk-accent)" stroke-width="2.5"/>
    <rect x="1708" y="485" width="20" height="22" rx="3" fill="var(--sk-pale-border)" stroke="var(--sk-navy)" stroke-width="2.8"/>
    <rect x="1711" y="507" width="14" height="11" rx="2" fill="var(--sk-accent-soft)" stroke="var(--sk-navy)" stroke-width="2.5"/>
    <g id="small-and-big-parcels-wheel-s2-3" transform="translate(1718 496)">
      <rect x="-18" y="-3.5" width="36" height="7" rx="3.5" fill="var(--sk-accent)" stroke="var(--sk-navy)" stroke-width="2.2"/>
      <circle r="5.5" fill="var(--sk-accent-soft)" stroke="var(--sk-navy)" stroke-width="2"/>
    </g>
  </g>

  <g id="small-and-big-parcels-parcel-s1-1">
    <rect x="812" y="446" width="44" height="10" rx="2" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="2.8"/>
    <rect x="776" y="340" width="116" height="106" rx="6" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="4" stroke-linejoin="round"/>
    <g clip-path="url(#small-and-big-parcels-clip-s1-1)">
      <rect id="small-and-big-parcels-liq-s1-1" x="780" y="357.4" width="108" height="86" fill="var(--sk-blue-mid)"/>
      <path id="small-and-big-parcels-wave-s1-1" d="M780 357.4 Q807 354.6 834 357.4 T888 357.4" fill="none" stroke="var(--sk-blue-band)" stroke-width="3.5" stroke-linecap="round"/>
      <circle id="small-and-big-parcels-bub-s1-1" cx="810" cy="408" r="3" fill="var(--sk-pale-strong)" opacity="0.6"/>
    </g>
    <rect x="830" y="340" width="8" height="106" fill="var(--sk-blue-band)" opacity="0.88"/>
    <rect x="776" y="388" width="116" height="7" fill="var(--sk-blue-band)" opacity="0.88"/>
    <rect x="786" y="350" width="5" height="86" rx="2.5" fill="var(--sk-card)" opacity="0.55"/>
    <line x1="780" y1="362" x2="790" y2="362" stroke="var(--sk-navy)" stroke-width="2"/>
    <line x1="780" y1="382" x2="788" y2="382" stroke="var(--sk-navy)" stroke-width="1.8"/>
    <line x1="780" y1="402" x2="790" y2="402" stroke="var(--sk-navy)" stroke-width="2"/>
    <line x1="780" y1="422" x2="788" y2="422" stroke="var(--sk-navy)" stroke-width="1.8"/>
    <rect x="776" y="340" width="116" height="106" rx="6" fill="none" stroke="var(--sk-navy)" stroke-width="4" stroke-linejoin="round"/>
    <rect x="772" y="333" width="124" height="9" rx="4" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="3"/>
    <g transform="translate(834 333)">
      <path d="M-2 -4 C-16 -22 -30 -16 -28 -5 C-26 2 -12 2 -2 -1 Z" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="2.5" stroke-linejoin="round"/>
      <path d="M2 -4 C16 -22 30 -16 28 -5 C26 2 12 2 2 -1 Z" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="2.5" stroke-linejoin="round"/>
      <path d="M-4 1 L-14 14 L-7 12 L-1 3 Z" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="2" stroke-linejoin="round"/>
      <path d="M4 1 L14 14 L7 12 L1 3 Z" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="2" stroke-linejoin="round"/>
      <rect x="-6" y="-6" width="12" height="9" rx="3" fill="var(--sk-blue-deep)" stroke="var(--sk-navy)" stroke-width="2.4"/>
    </g>
  </g>

  <g id="small-and-big-parcels-parcel-s1-2">
    <rect x="970" y="446" width="44" height="10" rx="2" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="2.8"/>
    <rect x="934" y="340" width="116" height="106" rx="6" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="4" stroke-linejoin="round"/>
    <g clip-path="url(#small-and-big-parcels-clip-s1-2)">
      <rect id="small-and-big-parcels-liq-s1-2" x="938" y="357.4" width="108" height="86" fill="var(--sk-blue-mid)"/>
      <path id="small-and-big-parcels-wave-s1-2" d="M938 357.4 Q965 354.6 992 357.4 T1046 357.4" fill="none" stroke="var(--sk-blue-band)" stroke-width="3.5" stroke-linecap="round"/>
      <circle id="small-and-big-parcels-bub-s1-2" cx="1018" cy="416" r="3" fill="var(--sk-pale-strong)" opacity="0.6"/>
    </g>
    <rect x="988" y="340" width="8" height="106" fill="var(--sk-blue-band)" opacity="0.88"/>
    <rect x="934" y="388" width="116" height="7" fill="var(--sk-blue-band)" opacity="0.88"/>
    <rect x="944" y="350" width="5" height="86" rx="2.5" fill="var(--sk-card)" opacity="0.55"/>
    <line x1="938" y1="362" x2="948" y2="362" stroke="var(--sk-navy)" stroke-width="2"/>
    <line x1="938" y1="382" x2="946" y2="382" stroke="var(--sk-navy)" stroke-width="1.8"/>
    <line x1="938" y1="402" x2="948" y2="402" stroke="var(--sk-navy)" stroke-width="2"/>
    <line x1="938" y1="422" x2="946" y2="422" stroke="var(--sk-navy)" stroke-width="1.8"/>
    <rect x="934" y="340" width="116" height="106" rx="6" fill="none" stroke="var(--sk-navy)" stroke-width="4" stroke-linejoin="round"/>
    <rect x="930" y="333" width="124" height="9" rx="4" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="3"/>
    <g transform="translate(992 333)">
      <path d="M-2 -4 C-16 -22 -30 -16 -28 -5 C-26 2 -12 2 -2 -1 Z" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="2.5" stroke-linejoin="round"/>
      <path d="M2 -4 C16 -22 30 -16 28 -5 C26 2 12 2 2 -1 Z" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="2.5" stroke-linejoin="round"/>
      <path d="M-4 1 L-14 14 L-7 12 L-1 3 Z" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="2" stroke-linejoin="round"/>
      <path d="M4 1 L14 14 L7 12 L1 3 Z" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="2" stroke-linejoin="round"/>
      <rect x="-6" y="-6" width="12" height="9" rx="3" fill="var(--sk-blue-deep)" stroke="var(--sk-navy)" stroke-width="2.4"/>
    </g>
  </g>

  <g id="small-and-big-parcels-parcel-s1-3">
    <rect x="1128" y="446" width="44" height="10" rx="2" fill="var(--sk-accent-soft)" stroke="var(--sk-accent)" stroke-width="2.8"/>
    <rect x="1092" y="340" width="116" height="106" rx="6" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="4" stroke-linejoin="round"/>
    <g clip-path="url(#small-and-big-parcels-clip-s1-3)">
      <rect id="small-and-big-parcels-liq-s1-3" x="1096" y="357.4" width="108" height="86" fill="var(--sk-blue-mid)"/>
      <path id="small-and-big-parcels-wave-s1-3" d="M1096 357.4 Q1123 354.4 1150 357.4 T1204 357.4" fill="none" stroke="var(--sk-accent)" stroke-width="3.8" stroke-linecap="round"/>
      <circle id="small-and-big-parcels-bub-s1-3" cx="1174" cy="422" r="2.8" fill="var(--sk-pale-strong)" opacity="0.6"/>
    </g>
    <rect x="1146" y="340" width="8" height="106" fill="var(--sk-accent)" opacity="0.92"/>
    <rect x="1092" y="388" width="116" height="7" fill="var(--sk-accent)" opacity="0.92"/>
    <rect x="1102" y="350" width="5" height="86" rx="2.5" fill="var(--sk-card)" opacity="0.55"/>
    <line x1="1096" y1="362" x2="1106" y2="362" stroke="var(--sk-navy)" stroke-width="2"/>
    <line x1="1096" y1="382" x2="1104" y2="382" stroke="var(--sk-navy)" stroke-width="1.8"/>
    <line x1="1096" y1="402" x2="1106" y2="402" stroke="var(--sk-navy)" stroke-width="2"/>
    <line x1="1096" y1="422" x2="1104" y2="422" stroke="var(--sk-navy)" stroke-width="1.8"/>
    <rect x="1092" y="340" width="116" height="106" rx="6" fill="none" stroke="var(--sk-accent)" stroke-width="4" stroke-linejoin="round"/>
    <rect x="1088" y="333" width="124" height="9" rx="4" fill="var(--sk-accent-soft)" stroke="var(--sk-navy)" stroke-width="3"/>
    <g transform="translate(1150 333)">
      <path d="M-2 -4 C-16 -22 -30 -16 -28 -5 C-26 2 -12 2 -2 -1 Z" fill="var(--sk-accent)" stroke="var(--sk-navy)" stroke-width="2.5" stroke-linejoin="round"/>
      <path d="M2 -4 C16 -22 30 -16 28 -5 C26 2 12 2 2 -1 Z" fill="var(--sk-accent)" stroke="var(--sk-navy)" stroke-width="2.5" stroke-linejoin="round"/>
      <g id="small-and-big-parcels-tails-s1-3">
        <path d="M-4 1 L-15 15 L-7 13 L-1 3 Z" fill="var(--sk-accent)" stroke="var(--sk-navy)" stroke-width="2" stroke-linejoin="round"/>
        <path d="M4 1 L15 15 L7 13 L1 3 Z" fill="var(--sk-accent)" stroke="var(--sk-navy)" stroke-width="2" stroke-linejoin="round"/>
      </g>
      <rect x="-6" y="-6" width="12" height="9" rx="3" fill="var(--sk-accent-soft)" stroke="var(--sk-navy)" stroke-width="2.4"/>
    </g>
  </g>

  <g id="small-and-big-parcels-parcel-s2-1">
    <rect x="1380" y="446" width="44" height="10" rx="2" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="2.8"/>
    <rect x="1344" y="340" width="116" height="106" rx="6" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="4" stroke-linejoin="round"/>
    <g clip-path="url(#small-and-big-parcels-clip-s2-1)">
      <rect id="small-and-big-parcels-liq-s2-1" x="1348" y="357.4" width="108" height="86" fill="var(--sk-blue-mid)"/>
      <path id="small-and-big-parcels-wave-s2-1" d="M1348 357.4 Q1375 354.6 1402 357.4 T1456 357.4" fill="none" stroke="var(--sk-blue-band)" stroke-width="3.5" stroke-linecap="round"/>
      <circle id="small-and-big-parcels-bub-s2-1" cx="1378" cy="402" r="3" fill="var(--sk-pale-strong)" opacity="0.6"/>
    </g>
    <rect x="1398" y="340" width="8" height="106" fill="var(--sk-blue-band)" opacity="0.88"/>
    <rect x="1344" y="388" width="116" height="7" fill="var(--sk-blue-band)" opacity="0.88"/>
    <rect x="1354" y="350" width="5" height="86" rx="2.5" fill="var(--sk-card)" opacity="0.55"/>
    <line x1="1348" y1="362" x2="1358" y2="362" stroke="var(--sk-navy)" stroke-width="2"/>
    <line x1="1348" y1="382" x2="1356" y2="382" stroke="var(--sk-navy)" stroke-width="1.8"/>
    <line x1="1348" y1="402" x2="1358" y2="402" stroke="var(--sk-navy)" stroke-width="2"/>
    <line x1="1348" y1="422" x2="1356" y2="422" stroke="var(--sk-navy)" stroke-width="1.8"/>
    <rect x="1344" y="340" width="116" height="106" rx="6" fill="none" stroke="var(--sk-navy)" stroke-width="4" stroke-linejoin="round"/>
    <rect x="1340" y="333" width="124" height="9" rx="4" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="3"/>
    <g transform="translate(1402 333)">
      <path d="M-2 -4 C-16 -22 -30 -16 -28 -5 C-26 2 -12 2 -2 -1 Z" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="2.5" stroke-linejoin="round"/>
      <path d="M2 -4 C16 -22 30 -16 28 -5 C26 2 12 2 2 -1 Z" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="2.5" stroke-linejoin="round"/>
      <path d="M-4 1 L-14 14 L-7 12 L-1 3 Z" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="2" stroke-linejoin="round"/>
      <path d="M4 1 L14 14 L7 12 L1 3 Z" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="2" stroke-linejoin="round"/>
      <rect x="-6" y="-6" width="12" height="9" rx="3" fill="var(--sk-blue-deep)" stroke="var(--sk-navy)" stroke-width="2.4"/>
    </g>
  </g>

  <g id="small-and-big-parcels-parcel-s2-2">
    <rect x="1538" y="446" width="44" height="10" rx="2" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="2.8"/>
    <rect x="1502" y="340" width="116" height="106" rx="6" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="4" stroke-linejoin="round"/>
    <g clip-path="url(#small-and-big-parcels-clip-s2-2)">
      <rect id="small-and-big-parcels-liq-s2-2" x="1506" y="357.4" width="108" height="86" fill="var(--sk-blue-mid)"/>
      <path id="small-and-big-parcels-wave-s2-2" d="M1506 357.4 Q1533 354.6 1560 357.4 T1614 357.4" fill="none" stroke="var(--sk-blue-band)" stroke-width="3.5" stroke-linecap="round"/>
      <circle id="small-and-big-parcels-bub-s2-2" cx="1586" cy="412" r="3" fill="var(--sk-pale-strong)" opacity="0.6"/>
    </g>
    <rect x="1556" y="340" width="8" height="106" fill="var(--sk-blue-band)" opacity="0.88"/>
    <rect x="1502" y="388" width="116" height="7" fill="var(--sk-blue-band)" opacity="0.88"/>
    <rect x="1512" y="350" width="5" height="86" rx="2.5" fill="var(--sk-card)" opacity="0.55"/>
    <line x1="1506" y1="362" x2="1516" y2="362" stroke="var(--sk-navy)" stroke-width="2"/>
    <line x1="1506" y1="382" x2="1514" y2="382" stroke="var(--sk-navy)" stroke-width="1.8"/>
    <line x1="1506" y1="402" x2="1516" y2="402" stroke="var(--sk-navy)" stroke-width="2"/>
    <line x1="1506" y1="422" x2="1514" y2="422" stroke="var(--sk-navy)" stroke-width="1.8"/>
    <rect x="1502" y="340" width="116" height="106" rx="6" fill="none" stroke="var(--sk-navy)" stroke-width="4" stroke-linejoin="round"/>
    <rect x="1498" y="333" width="124" height="9" rx="4" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="3"/>
    <g transform="translate(1560 333)">
      <path d="M-2 -4 C-16 -22 -30 -16 -28 -5 C-26 2 -12 2 -2 -1 Z" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="2.5" stroke-linejoin="round"/>
      <path d="M2 -4 C16 -22 30 -16 28 -5 C26 2 12 2 2 -1 Z" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="2.5" stroke-linejoin="round"/>
      <path d="M-4 1 L-14 14 L-7 12 L-1 3 Z" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="2" stroke-linejoin="round"/>
      <path d="M4 1 L14 14 L7 12 L1 3 Z" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="2" stroke-linejoin="round"/>
      <rect x="-6" y="-6" width="12" height="9" rx="3" fill="var(--sk-blue-deep)" stroke="var(--sk-navy)" stroke-width="2.4"/>
    </g>
  </g>

  <g id="small-and-big-parcels-parcel-s2-3">
    <rect x="1696" y="446" width="44" height="10" rx="2" fill="var(--sk-accent-soft)" stroke="var(--sk-accent)" stroke-width="2.8"/>
    <rect x="1660" y="340" width="116" height="106" rx="6" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="4" stroke-linejoin="round"/>
    <g clip-path="url(#small-and-big-parcels-clip-s2-3)">
      <rect id="small-and-big-parcels-liq-s2-3" x="1664" y="357.4" width="108" height="86" fill="var(--sk-blue-mid)"/>
      <path id="small-and-big-parcels-wave-s2-3" d="M1664 357.4 Q1691 354.4 1718 357.4 T1772 357.4" fill="none" stroke="var(--sk-accent)" stroke-width="3.8" stroke-linecap="round"/>
      <circle id="small-and-big-parcels-bub-s2-3" cx="1742" cy="422" r="2.8" fill="var(--sk-pale-strong)" opacity="0.6"/>
    </g>
    <rect x="1714" y="340" width="8" height="106" fill="var(--sk-accent)" opacity="0.92"/>
    <rect x="1660" y="388" width="116" height="7" fill="var(--sk-accent)" opacity="0.92"/>
    <rect x="1670" y="350" width="5" height="86" rx="2.5" fill="var(--sk-card)" opacity="0.55"/>
    <line x1="1664" y1="362" x2="1674" y2="362" stroke="var(--sk-navy)" stroke-width="2"/>
    <line x1="1664" y1="382" x2="1672" y2="382" stroke="var(--sk-navy)" stroke-width="1.8"/>
    <line x1="1664" y1="402" x2="1674" y2="402" stroke="var(--sk-navy)" stroke-width="2"/>
    <line x1="1664" y1="422" x2="1672" y2="422" stroke="var(--sk-navy)" stroke-width="1.8"/>
    <rect x="1660" y="340" width="116" height="106" rx="6" fill="none" stroke="var(--sk-accent)" stroke-width="4" stroke-linejoin="round"/>
    <rect x="1656" y="333" width="124" height="9" rx="4" fill="var(--sk-accent-soft)" stroke="var(--sk-navy)" stroke-width="3"/>
    <g transform="translate(1718 333)">
      <path d="M-2 -4 C-16 -22 -30 -16 -28 -5 C-26 2 -12 2 -2 -1 Z" fill="var(--sk-accent)" stroke="var(--sk-navy)" stroke-width="2.5" stroke-linejoin="round"/>
      <path d="M2 -4 C16 -22 30 -16 28 -5 C26 2 12 2 2 -1 Z" fill="var(--sk-accent)" stroke="var(--sk-navy)" stroke-width="2.5" stroke-linejoin="round"/>
      <g id="small-and-big-parcels-tails-s2-3">
        <path d="M-4 1 L-15 15 L-7 13 L-1 3 Z" fill="var(--sk-accent)" stroke="var(--sk-navy)" stroke-width="2" stroke-linejoin="round"/>
        <path d="M4 1 L15 15 L7 13 L1 3 Z" fill="var(--sk-accent)" stroke="var(--sk-navy)" stroke-width="2" stroke-linejoin="round"/>
      </g>
      <rect x="-6" y="-6" width="12" height="9" rx="3" fill="var(--sk-accent-soft)" stroke="var(--sk-navy)" stroke-width="2.4"/>
    </g>
  </g>
</svg>
`;

JavaScript
FILE: scene.js
Scene.register('small-and-big-parcels', {
  setup(api) {
    const root = api.slide;
    const q = (id) => root.querySelector('#small-and-big-parcels-' + id);

    this.els = {
      boxes: [
        { liq: q('liq-s1-1'), wave: q('wave-s1-1'), bub: q('bub-s1-1'), x0: 780, cx: 834, bx: 810, freq: 1.45, phase: 0.2, bubPeriod: 6.1, isThird: false },
        { liq: q('liq-s1-2'), wave: q('wave-s1-2'), bub: q('bub-s1-2'), x0: 938, cx: 992, bx: 1018, freq: 1.25, phase: 1.9, bubPeriod: 7.3, isThird: false },
        { liq: q('liq-s1-3'), wave: q('wave-s1-3'), bub: q('bub-s1-3'), x0: 1096, cx: 1150, bx: 1174, freq: 1.8, phase: 0.7, bubPeriod: 5.0, isThird: true },
        { liq: q('liq-s2-1'), wave: q('wave-s2-1'), bub: q('bub-s2-1'), x0: 1348, cx: 1402, bx: 1378, freq: 1.35, phase: 2.8, bubPeriod: 6.6, isThird: false },
        { liq: q('liq-s2-2'), wave: q('wave-s2-2'), bub: q('bub-s2-2'), x0: 1506, cx: 1560, bx: 1586, freq: 1.55, phase: 4.1, bubPeriod: 5.9, isThird: false },
        { liq: q('liq-s2-3'), wave: q('wave-s2-3'), bub: q('bub-s2-3'), x0: 1664, cx: 1718, bx: 1742, freq: 1.9, phase: 3.3, bubPeriod: 4.7, isThird: true },
      ],
      tailsS1: q('tails-s1-3'),
      tailsS2: q('tails-s2-3'),
      wheelS1: q('wheel-s1-3'),
      wheelS2: q('wheel-s2-3'),
      wheelIdle1: q('wheel-s1-1'),
      wheelIdle2: q('wheel-s1-2'),
      wheelIdle3: q('wheel-s2-1'),
      wheelIdle4: q('wheel-s2-2'),
      pipeFlowS1: q('pipe-flow-s1'),
      pipeFlowS2: q('pipe-flow-s2'),
      flowSumStream: q('flow-sum-stream'),
      dripSum1: q('drip-sum-1'),
      dripSum2: q('drip-sum-2'),
      dripProd1: q('drip-prod-1'),
      dripProd2: q('drip-prod-2'),
      sumP3: q('sum-p3'),
      sumWave: q('sum-wave'),
      sumRipple: q('sum-ripple'),
      sumBub1: q('sum-bub-1'),
      sumBub2: q('sum-bub-2'),
      sumDeltaBar: q('sum-delta-bar'),
      sumDeltaDot: q('sum-delta-dot'),
      prodFront: q('prod-front'),
      prodSide: q('prod-side'),
      prodTopBase: q('prod-top-base'),
      prodTopTint: q('prod-top-tint'),
      prodRip1: q('prod-rip1'),
      prodRip2: q('prod-rip2'),
      prodTopEdge: q('prod-top-edge'),
      prodCaliper: q('prod-caliper'),
      prodHeightBar: q('prod-height-bar'),
    };

    this.F_FULL = 0.90;
    this.F_MIN = 0.06;
    this.BOX_BOTTOM = 442;
    this.BOX_MAX_H = 94;
    this.SUM_P3_BASE = 677.6;
    this.SUM_MAX_UNIT = 68;
    this.SUM_START_Y = 616.4;

    this.P_OX = 1422;
    this.P_OY = 796;
    this.P_W = 186 * this.F_FULL;
    this.P_DX = 88 * this.F_FULL;
    this.P_DY = 52 * this.F_FULL;
    this.P_MAX_H = 152;

    this.currentStep = 0;
    this.startF3 = this.F_FULL;
    this.lastF3 = this.F_FULL;
    this.stepOrigin = 0;
    this.lastT = 0;
    this.dashPhase = 0;
  },

  step(n, api) {
    const tNow = (api && typeof api.stepStarted === 'number') ? api.stepStarted : this.lastT;
    if (n === 2 && (this.currentStep === 0 || this.lastF3 > 0.55)) {
      this.startF3 = this.F_MIN;
    } else {
      this.startF3 = this.lastF3;
    }
    this.currentStep = n;
    this.stepOrigin = tNow;
  },

  easeCos(p) {
    const c = Math.max(0, Math.min(1, p));
    return 0.5 - 0.5 * Math.cos(Math.PI * c);
  },

  easeCosDeriv(p) {
    const c = Math.max(0, Math.min(1, p));
    return 0.5 * Math.PI * Math.sin(Math.PI * c);
  },

  computeState(t) {
    const u = Math.max(0, t - this.stepOrigin);
    let f3 = this.F_FULL;
    let vel = 0;
    let mode = 'idle';

    if (this.currentStep === 1) {
      const dur = 5.0;
      if (u <= dur) {
        const p = u / dur;
        const e = this.easeCos(p);
        f3 = this.startF3 + (this.F_MIN - this.startF3) * e;
        vel = ((this.F_MIN - this.startF3) / dur) * this.easeCosDeriv(p);
        mode = 'drain';
      } else {
        f3 = this.F_MIN;
        vel = 0;
        mode = 'low';
      }
    } else if (this.currentStep === 2) {
      const riseDur = 4.6;
      const topHold = 1.9;
      if (u <= riseDur) {
        const p = u / riseDur;
        const e = this.easeCos(p);
        f3 = this.startF3 + (this.F_FULL - this.startF3) * e;
        vel = ((this.F_FULL - this.startF3) / riseDur) * this.easeCosDeriv(p);
        mode = 'fill';
      } else if (u <= riseDur + topHold) {
        f3 = this.F_FULL;
        vel = 0;
        mode = 'high';
      } else {
        const cyc = (u - riseDur - topHold) % 14.0;
        if (cyc < 4.8) {
          const p = cyc / 4.8;
          f3 = this.F_FULL + (this.F_MIN - this.F_FULL) * this.easeCos(p);
          vel = ((this.F_MIN - this.F_FULL) / 4.8) * this.easeCosDeriv(p);
          mode = 'drain';
        } else if (cyc < 7.0) {
          f3 = this.F_MIN;
          vel = 0;
          mode = 'low';
        } else if (cyc < 11.8) {
          const p = (cyc - 7.0) / 4.8;
          f3 = this.F_MIN + (this.F_FULL - this.F_MIN) * this.easeCos(p);
          vel = ((this.F_FULL - this.F_MIN) / 4.8) * this.easeCosDeriv(p);
          mode = 'fill';
        } else {
          f3 = this.F_FULL;
          vel = 0;
          mode = 'high';
        }
      }
    }

    return { f3, vel, mode };
  },

  draw(api, t, dt) {
    if (!this.els) return;
    const safeDt = Math.max(0, Math.min(0.1, dt || 0.016));
    this.lastT = t;
    const state = this.computeState(t);
    const f3 = state.f3;
    const vel = state.vel;
    const mode = state.mode;
    this.lastF3 = f3;

    const flowIntensity = Math.min(1, Math.abs(vel) * 3.8);
    this.dashPhase -= vel * safeDt * 185;
    if (this.dashPhase > 2000 || this.dashPhase < -2000) this.dashPhase = 0;

    // 1. Six glass parcels (fills, independent surface waves, gentle bubbles)
    for (let i = 0; i < this.els.boxes.length; i++) {
      const b = this.els.boxes[i];
      const f = b.isThird ? f3 : this.F_FULL;
      const h = Math.max(3.5, f * this.BOX_MAX_H);
      const yTop = this.BOX_BOTTOM - h;

      b.liq.setAttribute('y', yTop.toFixed(2));
      b.liq.setAttribute('height', (h + 2).toFixed(2));

      const amp = b.isThird ? (1.2 + flowIntensity * 3.1) : 1.5;
      const s = Math.sin(t * b.freq + b.phase);
      const yMid = (yTop + s * amp).toFixed(2);
      const yOpp = (yTop - s * amp).toFixed(2);
      b.wave.setAttribute('d',
        'M' + b.x0 + ' ' + yTop.toFixed(2) +
        ' Q' + (b.x0 + 27) + ' ' + yMid + ' ' + b.cx + ' ' + yTop.toFixed(2) +
        ' T' + (b.x0 + 108) + ' ' + yOpp
      );

      if (h > 18) {
        const bp = ((t + b.phase * 1.7) % b.bubPeriod) / b.bubPeriod;
        const by = this.BOX_BOTTOM - 6 - bp * (h - 14);
        const bx = b.bx + Math.sin(bp * Math.PI * 3 + b.phase) * 3.5;
        b.bub.setAttribute('cy', by.toFixed(1));
        b.bub.setAttribute('cx', bx.toFixed(1));
        b.bub.setAttribute('opacity', (Math.sin(bp * Math.PI) * 0.65).toFixed(2));
      } else {
        b.bub.setAttribute('opacity', '0');
      }
    }

    // 2. Quiet swaying tails on both third parcels' orange bows + valve rotations
    const sway = Math.sin(t * 2.1) * (1.8 + flowIntensity * 2.5);
    this.els.tailsS1.setAttribute('transform', 'rotate(' + sway.toFixed(2) + ' 0 2)');
    this.els.tailsS2.setAttribute('transform', 'rotate(' + (-sway * 0.85).toFixed(2) + ' 0 2)');

    let wheelAngle = 0;
    if (mode === 'drain') {
      wheelAngle = -26 - flowIntensity * 58 + Math.sin(t * 4.5) * 1.5;
    } else if (mode === 'fill') {
      wheelAngle = 26 + flowIntensity * 58 + Math.sin(t * 4.5) * 1.5;
    } else if (mode === 'low') {
      wheelAngle = -14 + Math.sin(t * 1.6) * 2.5;
    } else {
      wheelAngle = Math.sin(t * 1.1) * 1.8;
    }
    this.els.wheelS1.setAttribute('transform', 'translate(1150 496) rotate(' + wheelAngle.toFixed(2) + ')');
    this.els.wheelS2.setAttribute('transform', 'translate(1718 496) rotate(' + (-wheelAngle).toFixed(2) + ')');

    const idleOsc = Math.sin(t * 0.9) * 1.2;
    this.els.wheelIdle1.setAttribute('transform', 'translate(834 496) rotate(' + idleOsc.toFixed(2) + ')');
    this.els.wheelIdle2.setAttribute('transform', 'translate(992 496) rotate(' + (-idleOsc * 0.9).toFixed(2) + ')');
    this.els.wheelIdle3.setAttribute('transform', 'translate(1402 496) rotate(' + (-idleOsc * 0.7).toFixed(2) + ')');
    this.els.wheelIdle4.setAttribute('transform', 'translate(1560 496) rotate(' + (idleOsc * 0.8).toFixed(2) + ')');

    // 3. Pipe flows and falling drips
    const pipeOp = (mode === 'drain' || mode === 'fill') ? (0.35 + flowIntensity * 0.65) : (mode === 'low' ? 0.25 : 0.14);
    this.els.pipeFlowS1.setAttribute('stroke-dashoffset', this.dashPhase.toFixed(1));
    this.els.pipeFlowS1.setAttribute('opacity', pipeOp.toFixed(2));
    this.els.pipeFlowS2.setAttribute('stroke-dashoffset', this.dashPhase.toFixed(1));
    this.els.pipeFlowS2.setAttribute('opacity', pipeOp.toFixed(2));

    // 4. Sum vessel liquid height (tracks true sum: f1 + f2 + f3)
    const sumH3 = Math.max(3.5, f3 * this.SUM_MAX_UNIT);
    const sumTopY = this.SUM_P3_BASE - sumH3;
    this.els.sumP3.setAttribute('y', sumTopY.toFixed(2));
    this.els.sumP3.setAttribute('height', (sumH3 + 1).toFixed(2));

    const sumAmp = mode === 'drain' || mode === 'fill' ? (1.4 + flowIntensity * 2.8) : 1.1;
    const sw = Math.sin(t * 2.2 + 0.5) * sumAmp;
    this.els.sumWave.setAttribute('d',
      'M900 ' + sumTopY.toFixed(2) +
      ' Q946 ' + (sumTopY - sw).toFixed(2) + ' 992 ' + sumTopY.toFixed(2) +
      ' T1084 ' + (sumTopY + sw).toFixed(2)
    );

    const dropLen = Math.max(0, sumTopY - this.SUM_START_Y);
    this.els.sumDeltaBar.setAttribute('y2', sumTopY.toFixed(2));
    this.els.sumDeltaDot.setAttribute('cy', sumTopY.toFixed(2));
    this.els.sumDeltaDot.setAttribute('opacity', dropLen > 2 ? '1' : '0');

    // Sum stream + drip animation
    if (mode === 'drain' && flowIntensity > 0.12) {
      this.els.flowSumStream.setAttribute('y2', sumTopY.toFixed(2));
      this.els.flowSumStream.setAttribute('stroke-width', (2.8 + flowIntensity * 3.4).toFixed(2));
      this.els.flowSumStream.setAttribute('opacity', (0.45 + flowIntensity * 0.5).toFixed(2));
      const rp = (t * 1.9) % 1;
      this.els.sumRipple.setAttribute('cy', sumTopY.toFixed(2));
      this.els.sumRipple.setAttribute('rx', (6 + rp * 20).toFixed(1));
      this.els.sumRipple.setAttribute('ry', (1.8 + rp * 2.6).toFixed(1));
      this.els.sumRipple.setAttribute('opacity', ((1 - rp) * 0.72).toFixed(2));
      this.els.dripSum1.setAttribute('opacity', '0');
      this.els.dripSum2.setAttribute('opacity', '0');
    } else if (mode === 'low' || (mode === 'drain' && flowIntensity <= 0.12)) {
      this.els.flowSumStream.setAttribute('opacity', '0');
      const d1 = (t * 0.65) % 1;
      const d2 = (t * 0.65 + 0.5) % 1;
      const span = Math.max(20, sumTopY - 576);
      this.els.dripSum1.setAttribute('cy', (576 + d1 * d1 * span).toFixed(1));
      this.els.dripSum1.setAttribute('opacity', (d1 < 0.96 ? 0.92 : 0).toFixed(2));
      this.els.dripSum2.setAttribute('cy', (576 + d2 * d2 * span).toFixed(1));
      this.els.dripSum2.setAttribute('opacity', (d2 < 0.96 ? 0.85 : 0).toFixed(2));
      const rp = (t * 0.65) % 1;
      this.els.sumRipple.setAttribute('cy', sumTopY.toFixed(2));
      this.els.sumRipple.setAttribute('rx', (5 + rp * 16).toFixed(1));
      this.els.sumRipple.setAttribute('ry', (1.5 + rp * 2).toFixed(1));
      this.els.sumRipple.setAttribute('opacity', ((1 - rp) * 0.55).toFixed(2));
    } else {
      this.els.flowSumStream.setAttribute('opacity', mode === 'fill' ? '0.28' : '0');
      this.els.flowSumStream.setAttribute('y2', sumTopY.toFixed(2));
      this.els.flowSumStream.setAttribute('stroke-width', '3');
      this.els.dripSum1.setAttribute('opacity', '0');
      this.els.dripSum2.setAttribute('opacity', '0');
      this.els.sumRipple.setAttribute('opacity', mode === 'fill' ? '0.32' : '0');
      this.els.sumRipple.setAttribute('cy', sumTopY.toFixed(2));
      this.els.sumRipple.setAttribute('rx', (8 + Math.sin(t * 2.5) * 4).toFixed(1));
      this.els.sumRipple.setAttribute('ry', '2.2');
    }

    // Quiet rising bubbles inside sum vessel
    const sb1 = (t / 7.8) % 1;
    const sb2 = ((t + 3.4) / 6.2) % 1;
    this.els.sumBub1.setAttribute('cy', (792 - sb1 * 100).toFixed(1));
    this.els.sumBub1.setAttribute('cx', (934 + Math.sin(sb1 * 8) * 5).toFixed(1));
    this.els.sumBub2.setAttribute('cy', (788 - sb2 * (788 - sumTopY - 12)).toFixed(1));
    this.els.sumBub2.setAttribute('cx', (1026 + Math.cos(sb2 * 7) * 5).toFixed(1));

    // Product pipe drips when resting at low
    if (mode === 'low') {
      const p1 = (t * 0.72 + 0.15) % 1;
      const p2 = (t * 0.72 + 0.65) % 1;
      this.els.dripProd1.setAttribute('cy', (558 + p1 * 230).toFixed(1));
      this.els.dripProd1.setAttribute('opacity', '0.88');
      this.els.dripProd2.setAttribute('cy', (558 + p2 * 230).toFixed(1));
      this.els.dripProd2.setAttribute('opacity', '0.78');
    } else {
      this.els.dripProd1.setAttribute('opacity', '0');
      this.els.dripProd2.setAttribute('opacity', '0');
    }

    // 5. Product glass block geometry (width = f1, depth = f2, height = f3)
    const ph = Math.max(4, f3 * this.P_MAX_H);
    const ox = this.P_OX;
    const oy = this.P_OY;
    const rx = ox + this.P_W;
    const bx = ox + this.P_DX;
    const brx = rx + this.P_DX;
    const by = oy - this.P_DY;
    const tyF = oy - ph;
    const tyB = by - ph;

    const frontPts = ox + ',' + oy + ' ' + rx.toFixed(1) + ',' + oy + ' ' + rx.toFixed(1) + ',' + tyF.toFixed(2) + ' ' + ox + ',' + tyF.toFixed(2);
    const sidePts = rx.toFixed(1) + ',' + oy + ' ' + brx.toFixed(1) + ',' + by.toFixed(1) + ' ' + brx.toFixed(1) + ',' + tyB.toFixed(2) + ' ' + rx.toFixed(1) + ',' + tyF.toFixed(2);
    const topPts = ox + ',' + tyF.toFixed(2) + ' ' + rx.toFixed(1) + ',' + tyF.toFixed(2) + ' ' + brx.toFixed(1) + ',' + tyB.toFixed(2) + ' ' + bx.toFixed(1) + ',' + tyB.toFixed(2);

    this.els.prodFront.setAttribute('points', frontPts);
    this.els.prodSide.setAttribute('points', sidePts);
    this.els.prodTopBase.setAttribute('points', topPts);
    this.els.prodTopTint.setAttribute('points', topPts);
    this.els.prodTopEdge.setAttribute('points',
      ox + ',' + tyF.toFixed(2) + ' ' + rx.toFixed(1) + ',' + tyF.toFixed(2) + ' ' + brx.toFixed(1) + ',' + tyB.toFixed(2)
    );

    const rShift = Math.sin(t * 1.7) * 2.2;
    const r1y = (tyF - this.P_DY * 0.35).toFixed(2);
    const r1xL = (ox + this.P_DX * 0.35 + 4).toFixed(1);
    const r1xR = (rx + this.P_DX * 0.35 - 4).toFixed(1);
    this.els.prodRip1.setAttribute('d',
      'M' + r1xL + ' ' + r1y +
      ' Q' + ((+r1xL + +r1xR) * 0.5).toFixed(1) + ' ' + (+r1y - 2.4 + rShift * 0.5).toFixed(2) + ' ' + r1xR + ' ' + r1y
    );

    const r2y = (tyF - this.P_DY * 0.70).toFixed(2);
    const r2xL = (ox + this.P_DX * 0.70 + 4).toFixed(1);
    const r2xR = (rx + this.P_DX * 0.70 - 4).toFixed(1);
    this.els.prodRip2.setAttribute('d',
      'M' + r2xL + ' ' + r2y +
      ' Q' + ((+r2xL + +r2xR) * 0.5).toFixed(1) + ' ' + (+r2y - 2.0 - rShift * 0.4).toFixed(2) + ' ' + r2xR + ' ' + r2y
    );

    this.els.prodCaliper.setAttribute('transform', 'translate(0 ' + tyB.toFixed(2) + ')');
    this.els.prodHeightBar.setAttribute('y2', tyB.toFixed(2));
  },

  dispose() {
    this.els = null;
  },
});

JSON
FILE: layout.json
{
  "p1": { "x": 108, "y": 262, "w": 582 },
  "remember": { "x": 108, "y": 520, "w": 582, "plate": true }
}
