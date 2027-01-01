const ART = `
<svg id="ratios-signal-svg" xmlns="http://www.w3.org/2000/svg" viewBox="0 236 1920 628">
  <defs>
    <clipPath id="ratios-signal-clip-a">
      <rect x="482" y="360" width="260" height="72" rx="3" />
    </clipPath>
    <clipPath id="ratios-signal-clip-b">
      <rect x="482" y="449" width="260" height="72" rx="3" />
    </clipPath>
    <clipPath id="ratios-signal-clip-c">
      <rect x="482" y="538" width="260" height="72" rx="3" />
    </clipPath>
    <pattern id="ratios-signal-finish-pat" width="12" height="12" patternUnits="userSpaceOnUse">
      <rect x="0" y="0" width="6" height="6" fill="var(--sk-navy)" />
      <rect x="6" y="0" width="6" height="6" fill="var(--sk-card)" />
      <rect x="0" y="6" width="6" height="6" fill="var(--sk-card)" />
      <rect x="6" y="6" width="6" height="6" fill="var(--sk-navy)" />
    </pattern>
  </defs>
  <g transform="translate(0 34)">

  <g id="ratios-signal-track-beds">
    <rect x="0" y="354" width="1920" height="84" fill="var(--sk-pale)" />
    <rect x="0" y="443" width="1920" height="84" fill="var(--sk-card)" />
    <rect x="0" y="532" width="1920" height="84" fill="var(--sk-pale)" />
    <rect x="0" y="438" width="1920" height="5" fill="var(--sk-card)" />
    <rect x="0" y="527" width="1920" height="5" fill="var(--sk-card)" />
    <line x1="0" y1="396" x2="78" y2="396" stroke="var(--sk-pale-border)" stroke-width="2.5" stroke-dasharray="10 8" stroke-linecap="round" />
    <line x1="0" y1="485" x2="78" y2="485" stroke="var(--sk-pale-border)" stroke-width="2.5" stroke-dasharray="10 8" stroke-linecap="round" />
    <line x1="0" y1="574" x2="78" y2="574" stroke="var(--sk-pale-border)" stroke-width="2.5" stroke-dasharray="10 8" stroke-linecap="round" />
  </g>

  <g id="ratios-signal-rails">
    <rect x="780" y="414" width="1140" height="6" fill="var(--sk-pale-strong)" stroke="var(--sk-pale-border)" stroke-width="1.5" />
    <rect x="780" y="503" width="1140" height="6" fill="var(--sk-pale-strong)" stroke="var(--sk-pale-border)" stroke-width="1.5" />
    <rect x="780" y="592" width="1140" height="6" fill="var(--sk-pale-strong)" stroke="var(--sk-pale-border)" stroke-width="1.5" />
    <g id="ratios-signal-minor-ticks" stroke="var(--sk-pale-border)" stroke-width="2" stroke-linecap="round">
      <path d="M852 420 V426 M904 420 V426 M956 420 V426 M1060 420 V426 M1112 420 V426 M1164 420 V426 M1268 420 V426 M1320 420 V426 M1372 420 V426 M1476 420 V426 M1528 420 V426 M1580 420 V426" />
      <path d="M852 509 V515 M904 509 V515 M956 509 V515 M1060 509 V515 M1112 509 V515 M1164 509 V515 M1268 509 V515 M1320 509 V515 M1372 509 V515 M1476 509 V515 M1528 509 V515 M1580 509 V515" />
      <path d="M852 598 V604 M904 598 V604 M956 598 V604 M1060 598 V604 M1112 598 V604 M1164 598 V604 M1268 598 V604 M1320 598 V604 M1372 598 V604 M1476 598 V604 M1528 598 V604 M1580 598 V604" />
    </g>
  </g>

  <g id="ratios-signal-grid">
    <rect x="1632" y="354" width="12" height="84" fill="url(#ratios-signal-finish-pat)" />
    <rect x="1632" y="443" width="12" height="84" fill="url(#ratios-signal-finish-pat)" />
    <rect x="1632" y="532" width="12" height="84" fill="url(#ratios-signal-finish-pat)" />
    <line x1="1632" y1="354" x2="1632" y2="616" stroke="var(--sk-navy)" stroke-width="2.5" />
    <line x1="1644" y1="354" x2="1644" y2="616" stroke="var(--sk-navy)" stroke-width="2.5" />
    <line x1="1008" y1="354" x2="1008" y2="616" stroke="var(--sk-pale-border)" stroke-width="2.5" stroke-dasharray="8 8" />
    <line x1="1216" y1="354" x2="1216" y2="616" stroke="var(--sk-pale-border)" stroke-width="2.5" stroke-dasharray="8 8" />
    <line x1="1424" y1="354" x2="1424" y2="616" stroke="var(--sk-pale-border)" stroke-width="2.5" stroke-dasharray="8 8" />
    <line x1="800" y1="354" x2="800" y2="616" stroke="var(--sk-navy)" stroke-width="4" />
  </g>

  <g id="ratios-signal-curbs">
    <line x1="0" y1="354" x2="1920" y2="354" stroke="var(--sk-navy)" stroke-width="4.5" stroke-linecap="round" />
    <line x1="0" y1="438" x2="1920" y2="438" stroke="var(--sk-blue-line)" stroke-width="2.5" />
    <line x1="0" y1="443" x2="1920" y2="443" stroke="var(--sk-blue-line)" stroke-width="2.5" />
    <line x1="0" y1="527" x2="1920" y2="527" stroke="var(--sk-blue-line)" stroke-width="2.5" />
    <line x1="0" y1="532" x2="1920" y2="532" stroke="var(--sk-blue-line)" stroke-width="2.5" />
    <line x1="0" y1="616" x2="1920" y2="616" stroke="var(--sk-navy)" stroke-width="4.5" stroke-linecap="round" />
  </g>

  <g id="ratios-signal-trails" stroke-linecap="round">
    <line id="ratios-signal-trail-a" x1="800" y1="417" x2="800" y2="417" stroke="var(--sk-blue-mid)" stroke-width="6" />
    <line id="ratios-signal-trail-b" x1="800" y1="506" x2="800" y2="506" stroke="var(--sk-accent)" stroke-width="6" />
    <line id="ratios-signal-trail-c" x1="800" y1="595" x2="800" y2="595" stroke="var(--sk-blue-band)" stroke-width="6" />
  </g>

  <g id="ratios-signal-windows">
    <g id="ratios-signal-win-a">
      <rect x="470" y="358" width="12" height="76" rx="3" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="2.5" />
      <circle cx="476" cy="368" r="2.2" fill="var(--sk-navy)" />
      <circle cx="476" cy="424" r="2.2" fill="var(--sk-navy)" />
      <rect x="480" y="358" width="264" height="76" rx="4" fill="var(--sk-card)" stroke="var(--sk-blue-line)" stroke-width="3" />
      <path d="M507 360 V432 M537 360 V432 M567 360 V432 M597 360 V432 M627 360 V432 M657 360 V432 M687 360 V432 M717 360 V432" stroke="var(--sk-pale-strong)" stroke-width="1.8" />
      <line x1="482" y1="366" x2="742" y2="366" stroke="var(--sk-pale-border)" stroke-width="2" stroke-dasharray="5 5" />
      <line x1="482" y1="426" x2="742" y2="426" stroke="var(--sk-pale-border)" stroke-width="2" stroke-dasharray="5 5" />
      <line x1="482" y1="396" x2="742" y2="396" stroke="var(--sk-navy)" stroke-width="2.5" />
      <path d="M480 366 H488 M480 396 H488 M480 426 H488" stroke="var(--sk-navy)" stroke-width="2" />
      <g clip-path="url(#ratios-signal-clip-a)">
        <g id="ratios-signal-guides-a"></g>
        <g id="ratios-signal-stems-a"></g>
      </g>
    </g>

    <g id="ratios-signal-win-b">
      <rect x="470" y="447" width="12" height="76" rx="3" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="2.5" />
      <circle cx="476" cy="457" r="2.2" fill="var(--sk-navy)" />
      <circle cx="476" cy="513" r="2.2" fill="var(--sk-navy)" />
      <rect x="480" y="447" width="264" height="76" rx="4" fill="var(--sk-card)" stroke="var(--sk-blue-line)" stroke-width="3" />
      <path d="M507 449 V521 M537 449 V521 M567 449 V521 M597 449 V521 M627 449 V521 M657 449 V521 M687 449 V521 M717 449 V521" stroke="var(--sk-pale-strong)" stroke-width="1.8" />
      <line x1="482" y1="455" x2="742" y2="455" stroke="var(--sk-pale-border)" stroke-width="2" stroke-dasharray="5 5" />
      <line x1="482" y1="515" x2="742" y2="515" stroke="var(--sk-pale-border)" stroke-width="2" stroke-dasharray="5 5" />
      <line x1="482" y1="485" x2="742" y2="485" stroke="var(--sk-navy)" stroke-width="2.5" />
      <path d="M480 455 H488 M480 485 H488 M480 515 H488" stroke="var(--sk-navy)" stroke-width="2" />
      <g clip-path="url(#ratios-signal-clip-b)">
        <g id="ratios-signal-guides-b"></g>
        <g id="ratios-signal-stems-b"></g>
      </g>
    </g>

    <g id="ratios-signal-win-c">
      <rect x="470" y="536" width="12" height="76" rx="3" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="2.5" />
      <circle cx="476" cy="546" r="2.2" fill="var(--sk-navy)" />
      <circle cx="476" cy="602" r="2.2" fill="var(--sk-navy)" />
      <rect x="480" y="536" width="264" height="76" rx="4" fill="var(--sk-card)" stroke="var(--sk-blue-line)" stroke-width="3" />
      <path d="M507 538 V610 M537 538 V610 M567 538 V610 M597 538 V610 M627 538 V610 M657 538 V610 M687 538 V610 M717 538 V610" stroke="var(--sk-pale-strong)" stroke-width="1.8" />
      <line x1="482" y1="544" x2="742" y2="544" stroke="var(--sk-pale-border)" stroke-width="2" stroke-dasharray="5 5" />
      <line x1="482" y1="604" x2="742" y2="604" stroke="var(--sk-pale-border)" stroke-width="2" stroke-dasharray="5 5" />
      <line x1="482" y1="574" x2="742" y2="574" stroke="var(--sk-navy)" stroke-width="2.5" />
      <path d="M480 544 H488 M480 574 H488 M480 604 H488" stroke="var(--sk-navy)" stroke-width="2" />
      <g clip-path="url(#ratios-signal-clip-c)">
        <g id="ratios-signal-guides-c"></g>
        <g id="ratios-signal-stems-c"></g>
      </g>
    </g>
  </g>

  <g id="ratios-signal-gate-bulkhead">
    <rect x="744" y="354" width="36" height="262" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="4" stroke-linejoin="round" />
    <line x1="756" y1="356" x2="756" y2="614" stroke="var(--sk-blue-line)" stroke-width="2.5" />
    <rect id="ratios-signal-gate-a" x="762" y="378" width="11" height="36" rx="3" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2.2" />
    <rect id="ratios-signal-gate-b" x="762" y="467" width="11" height="36" rx="3" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2.2" />
    <rect id="ratios-signal-gate-c" x="762" y="556" width="11" height="36" rx="3" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2.2" />
    <circle cx="767" cy="364" r="2.6" fill="var(--sk-navy)" />
    <circle cx="767" cy="440" r="2.6" fill="var(--sk-navy)" />
    <circle cx="767" cy="529" r="2.6" fill="var(--sk-navy)" />
    <circle cx="767" cy="606" r="2.6" fill="var(--sk-navy)" />
    <line x1="744" y1="440" x2="780" y2="440" stroke="var(--sk-navy)" stroke-width="2.5" />
    <line x1="744" y1="529" x2="780" y2="529" stroke="var(--sk-navy)" stroke-width="2.5" />
  </g>

  <g id="ratios-signal-shaft-assembly" transform="translate(342, 396)">
    <ellipse cx="0" cy="36" rx="34" ry="3.5" fill="var(--sk-pale-strong)" />
    <g id="ratios-signal-bearing-housing">
      <rect x="-35" y="28" width="70" height="8" rx="3" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="3" stroke-linejoin="round" />
      <circle cx="-28" cy="32" r="2" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="1.5" />
      <circle cx="28" cy="32" r="2" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="1.5" />
      <circle cx="0" cy="0" r="33" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="4" />
      <circle cx="-22" cy="-21" r="2.2" fill="var(--sk-navy)" />
      <circle cx="22" cy="-21" r="2.2" fill="var(--sk-navy)" />
      <circle cx="-22" cy="21" r="2.2" fill="var(--sk-navy)" />
      <circle cx="22" cy="21" r="2.2" fill="var(--sk-navy)" />
      <circle cx="0" cy="0" r="27" fill="var(--sk-card)" stroke="var(--sk-blue-line)" stroke-width="2.5" />
      <polygon points="-38.5,-3.5 -38.5,3.5 -33.5,0" fill="var(--sk-navy)" stroke="var(--sk-navy)" stroke-width="1.5" stroke-linejoin="round" />
      <path d="M12 -36 A38 38 0 0 1 36 -12" fill="none" stroke="var(--sk-navy)" stroke-width="2.5" stroke-linecap="round" />
      <polygon points="38.5,-6 32,-13.5 40.5,-11.5" fill="var(--sk-navy)" />
    </g>
    <g id="ratios-signal-bearing-cage">
      <circle cx="0" cy="0" r="22.5" fill="none" stroke="var(--sk-pale-border)" stroke-width="1.8" />
      <circle cx="22.5" cy="0" r="3.8" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="2" />
      <circle cx="11.25" cy="19.5" r="3.8" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="2" />
      <circle cx="-11.25" cy="19.5" r="3.8" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="2" />
      <circle cx="-22.5" cy="0" r="3.8" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="2" />
      <circle cx="-11.25" cy="-19.5" r="3.8" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="2" />
      <circle cx="11.25" cy="-19.5" r="3.8" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="2" />
    </g>
    <g id="ratios-signal-shaft-spin">
      <circle cx="0" cy="0" r="18" fill="var(--sk-pale)" stroke="var(--sk-blue-line)" stroke-width="2.5" />
      <circle cx="0" cy="0" r="14.5" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="3" />
      <rect x="-15.5" y="-3" width="6.5" height="6" rx="1" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2" />
      <line x1="-9" y1="0" x2="-5" y2="0" stroke="var(--sk-card)" stroke-width="2.5" stroke-linecap="round" />
      <circle cx="0" cy="0" r="5" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="2" />
      <circle cx="0" cy="0" r="1.6" fill="var(--sk-navy)" />
    </g>
  </g>

  <g id="ratios-signal-labels" font-family="inherit" font-size="40" font-weight="650" fill="var(--sk-navy)">
    <text x="108" y="410">Smooth A</text>
    <text x="108" y="499">Two impacts B</text>
    <text x="108" y="588">One-sided C</text>
    <text x="452" y="385" text-anchor="end">4</text>
    <text x="452" y="435" text-anchor="end">−4</text>
    <text x="452" y="474" text-anchor="end">4</text>
    <text x="452" y="524" text-anchor="end">−4</text>
    <text x="452" y="563" text-anchor="end">4</text>
    <text x="452" y="613" text-anchor="end">−4</text>
    <text x="584" y="664" text-anchor="middle">Acceleration m/s²</text>
  </g>

  <g id="ratios-signal-scale-ticks" font-family="inherit" font-size="40" font-weight="650" fill="var(--sk-navy)" text-anchor="middle">
    <path d="M800 616 V626 M1008 616 V626 M1216 616 V626 M1424 616 V626 M1632 616 V626" stroke="var(--sk-navy)" stroke-width="3.5" stroke-linecap="round" />
    <text x="800" y="664">0</text>
    <text x="1008" y="664">4</text>
    <text x="1216" y="664">8</text>
    <text x="1424" y="664">12</text>
    <text x="1632" y="664">16</text>
  </g>

  <g id="ratios-signal-marks-a"></g>
  <g id="ratios-signal-marks-b"></g>
  <g id="ratios-signal-marks-c"></g>

  <g id="ratios-signal-transfer"></g>

  <g id="ratios-signal-runners">
    <g id="ratios-signal-runner-a" transform="translate(800, 396)">
      <g id="ratios-signal-body-a">
        <path d="M-19 11 L-19 -2 C-19 -19 -9 -24 0 -24 C9 -24 19 -19 19 -2 L19 11 Z" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="4" stroke-linejoin="round" />
        <path d="M-11 -3 C-11 -13 -5 -17 0 -17 C5 -17 11 -13 11 -3 Z" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="2" stroke-linejoin="round" />
        <rect x="-19" y="5" width="38" height="6" rx="1.5" fill="var(--sk-blue-deep)" stroke="var(--sk-navy)" stroke-width="2" />
        <line x1="0" y1="-28" x2="0" y2="-22" stroke="var(--sk-navy)" stroke-width="2.5" stroke-linecap="round" />
        <circle cx="-10" cy="13" r="5" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2.5" />
        <circle cx="-10" cy="13" r="1.8" fill="var(--sk-navy)" />
        <circle cx="10" cy="13" r="5" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2.5" />
        <circle cx="10" cy="13" r="1.8" fill="var(--sk-navy)" />
        <polygon points="0,18 -4.5,27 4.5,27" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="2" stroke-linejoin="round" />
      </g>
      <line x1="20" y1="0" x2="30" y2="0" stroke="var(--sk-navy)" stroke-width="3" stroke-linecap="round" />
      <rect x="30" y="-30" width="140" height="60" rx="10" fill="var(--sk-card)" stroke="var(--sk-blue-line)" stroke-width="3" />
      <text id="ratios-signal-val-a" x="100" y="19" text-anchor="middle" font-family="inherit" font-size="56" font-weight="650" fill="var(--sk-navy)">–</text>
    </g>

    <g id="ratios-signal-runner-b" transform="translate(800, 485)">
      <g id="ratios-signal-body-b">
        <path d="M-20 11 L-20 -18 L-11 -9 L-7 -23 L3 -10 L20 2 L15 11 Z" fill="var(--sk-accent-soft)" stroke="var(--sk-navy)" stroke-width="4" stroke-linejoin="round" />
        <path d="M3 -10 L20 2 L15 11 L4 11 Z" fill="var(--sk-accent)" stroke="var(--sk-navy)" stroke-width="2" stroke-linejoin="round" />
        <path d="M-20 -12 L-13 -6 L-13 11 L-20 11 Z" fill="var(--sk-accent)" stroke="var(--sk-navy)" stroke-width="2" stroke-linejoin="round" />
        <circle cx="-5" cy="3" r="1.8" fill="var(--sk-navy)" />
        <circle cx="0" cy="3" r="1.8" fill="var(--sk-navy)" />
        <line x1="0" y1="-28" x2="0" y2="-14" stroke="var(--sk-accent)" stroke-width="3" stroke-linecap="round" />
        <circle cx="-10" cy="13" r="5" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2.5" />
        <circle cx="-10" cy="13" r="1.8" fill="var(--sk-accent)" />
        <circle cx="10" cy="13" r="5" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2.5" />
        <circle cx="10" cy="13" r="1.8" fill="var(--sk-accent)" />
        <polygon points="0,18 -4.5,27 4.5,27" fill="var(--sk-accent)" stroke="var(--sk-navy)" stroke-width="2" stroke-linejoin="round" />
      </g>
      <line x1="20" y1="0" x2="30" y2="0" stroke="var(--sk-accent)" stroke-width="3" stroke-linecap="round" />
      <rect x="30" y="-30" width="140" height="60" rx="10" fill="var(--sk-card)" stroke="var(--sk-accent)" stroke-width="3" />
      <text id="ratios-signal-val-b" x="100" y="19" text-anchor="middle" font-family="inherit" font-size="56" font-weight="650" fill="var(--sk-navy)">–</text>
    </g>

    <g id="ratios-signal-runner-c" transform="translate(800, 574)">
      <g id="ratios-signal-body-c">
        <path d="M-19 11 L-19 -21 L-9 -9 L19 3 L19 11 Z" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="4" stroke-linejoin="round" />
        <path d="M-8 -3 L16 4 L16 9 L-8 9 Z" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="2" stroke-linejoin="round" />
        <circle cx="-14" cy="-6" r="1.8" fill="var(--sk-pale)" />
        <circle cx="-14" cy="3" r="1.8" fill="var(--sk-pale)" />
        <line x1="0" y1="-26" x2="0" y2="-6" stroke="var(--sk-navy)" stroke-width="2.5" stroke-linecap="round" />
        <circle cx="-10" cy="13" r="5" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2.5" />
        <circle cx="-10" cy="13" r="1.8" fill="var(--sk-navy)" />
        <circle cx="10" cy="13" r="5" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2.5" />
        <circle cx="10" cy="13" r="1.8" fill="var(--sk-navy)" />
        <polygon points="0,18 -4.5,27 4.5,27" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="2" stroke-linejoin="round" />
      </g>
      <line x1="20" y1="0" x2="30" y2="0" stroke="var(--sk-navy)" stroke-width="3" stroke-linecap="round" />
      <rect x="30" y="-30" width="140" height="60" rx="10" fill="var(--sk-card)" stroke="var(--sk-blue-line)" stroke-width="3" />
      <text id="ratios-signal-val-c" x="100" y="19" text-anchor="middle" font-family="inherit" font-size="56" font-weight="650" fill="var(--sk-navy)">–</text>
    </g>
  </g>
  </g>
</svg>
`;
