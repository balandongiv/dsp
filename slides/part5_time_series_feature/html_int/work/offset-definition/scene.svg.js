const ART = `
<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 236 1920 628" width="1920" height="628">
  <defs>
    <clipPath id="offset-definition-tank-clip">
      <rect x="246" y="390" width="788" height="342"/>
    </clipPath>
    <clipPath id="offset-definition-water-clip">
      <rect x="246" y="390" width="788" height="248"/>
    </clipPath>
    <clipPath id="offset-definition-tray-clip">
      <rect x="1092" y="714" width="56" height="20"/>
    </clipPath>
  </defs>

  <ellipse cx="640" cy="744" rx="434" ry="7" fill="var(--sk-pale-strong)"/>

  <rect x="244" y="390" width="792" height="342" fill="var(--sk-card)"/>

  <g id="offset-definition-grid-lines"></g>

  <g id="offset-definition-water-group" clip-path="url(#offset-definition-water-clip)">
    <path id="offset-definition-water-fill" d="" fill="var(--sk-pale-strong)"/>
    <path id="offset-definition-water-ribbon" d="" fill="var(--sk-pale)"/>
    <g id="offset-definition-water-flow"></g>
    <g id="offset-definition-refill-bubbles"></g>
  </g>

  <g clip-path="url(#offset-definition-tank-clip)">
    <path id="offset-definition-water-surface" d="" fill="none" stroke="var(--sk-blue-line)" stroke-width="4" stroke-linecap="round" stroke-linejoin="round"/>
  </g>

  <line x1="244" y1="638" x2="1036" y2="638" stroke="var(--sk-navy)" stroke-width="3.5"/>

  <line id="offset-definition-mean-line" x1="244" y1="482" x2="1036" y2="482" stroke="var(--sk-blue-band)" stroke-width="3" stroke-dasharray="12 8" opacity="0"/>

  <g clip-path="url(#offset-definition-tank-clip)">
    <g id="offset-definition-ghost-group" opacity="0"></g>
    <g id="offset-definition-hanger-group" opacity="0"></g>
    <g id="offset-definition-active-group"></g>
    <g id="offset-definition-incoming-group" opacity="0"></g>
    <g id="offset-definition-tick-pulse-group"></g>
  </g>

  <g id="offset-definition-first-annot-group" opacity="0">
    <line id="offset-definition-annot-tick-top" x1="312" y1="443" x2="324" y2="443" stroke="var(--sk-accent)" stroke-width="3.5" stroke-linecap="round"/>
    <line id="offset-definition-annot-bracket" x1="318" y1="443" x2="318" y2="443" stroke="var(--sk-accent)" stroke-width="4" stroke-linecap="round"/>
    <polygon id="offset-definition-annot-head" points="318,443 310,429 326,429" fill="var(--sk-accent)" opacity="0"/>
    <g id="offset-definition-annot-top" opacity="0">
      <rect x="328" y="418" width="44" height="44" rx="8" fill="var(--sk-card)" stroke="var(--sk-accent)" stroke-width="2.5"/>
      <text id="offset-definition-annot-top-text" x="350" y="453" font-family="inherit" font-size="40" font-weight="650" fill="var(--sk-navy)" text-anchor="middle">–</text>
    </g>
    <g id="offset-definition-annot-diff" opacity="0">
      <rect x="324" y="498" width="58" height="46" rx="8" fill="var(--sk-accent-soft)" stroke="var(--sk-accent)" stroke-width="2.5"/>
      <text id="offset-definition-annot-diff-text" x="353" y="534" font-family="inherit" font-size="40" font-weight="650" fill="var(--sk-navy)" text-anchor="middle">–</text>
    </g>
    <g id="offset-definition-annot-bot" opacity="0">
      <rect x="328" y="576" width="44" height="44" rx="8" fill="var(--sk-card)" stroke="var(--sk-accent)" stroke-width="2.5"/>
      <text id="offset-definition-annot-bot-text" x="350" y="611" font-family="inherit" font-size="40" font-weight="650" fill="var(--sk-navy)" text-anchor="middle">–</text>
    </g>
  </g>

  <polygon points="214,732 230,732 230,708" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="2.5" stroke-linejoin="round"/>
  <polygon points="1066,732 1050,732 1050,708" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="2.5" stroke-linejoin="round"/>

  <rect x="230" y="390" width="14" height="342" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="4" stroke-linejoin="round"/>
  <rect x="1036" y="390" width="14" height="342" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="4" stroke-linejoin="round"/>

  <rect x="222" y="382" width="836" height="10" rx="4" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="4" stroke-linejoin="round"/>
  <rect x="222" y="732" width="836" height="8" rx="3" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="4" stroke-linejoin="round"/>

  <g fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2">
    <circle cx="237" cy="434" r="3"/>
    <circle cx="237" cy="560" r="3"/>
    <circle cx="237" cy="686" r="3"/>
    <circle cx="1043" cy="434" r="3"/>
    <circle cx="1043" cy="560" r="3"/>
    <circle cx="1043" cy="686" r="3"/>
  </g>

  <polygon points="228,628 246,638 228,648" fill="var(--sk-navy)"/>

  <g id="offset-definition-axis-ticks-y"></g>
  <g id="offset-definition-axis-ticks-x"></g>

  <text x="142" y="560" font-family="inherit" font-size="40" font-weight="650" fill="var(--sk-navy)" text-anchor="middle" transform="rotate(-90 142 560)">Acceleration m/s²</text>
  <text x="640" y="838" font-family="inherit" font-size="40" font-weight="650" fill="var(--sk-navy)" text-anchor="middle">Sample index</text>

  <g id="offset-definition-mean-badge" opacity="0">
    <line id="offset-definition-mean-pointer" x1="1036" y1="482" x2="1058" y2="482" stroke="var(--sk-blue-band)" stroke-width="3" stroke-dasharray="6 5"/>
    <rect x="1058" y="459" width="218" height="46" rx="8" fill="var(--sk-card)" stroke="var(--sk-blue-band)" stroke-width="2.5"/>
    <text id="offset-definition-mean-label" x="1167" y="495" font-family="inherit" font-size="40" font-weight="650" fill="var(--sk-navy)" text-anchor="middle">Mean +4</text>
  </g>

  <g id="offset-definition-drain-assembly">
    <rect x="1050" y="618" width="12" height="40" rx="2" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="3"/>
    <circle cx="1056" cy="625" r="2.2" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="1.5"/>
    <circle cx="1056" cy="651" r="2.2" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="1.5"/>

    <rect x="1062" y="628" width="24" height="20" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="3.5" stroke-linejoin="round"/>
    <path d="M 1094 628 L 1110 628 Q 1130 628 1130 648 L 1130 668 L 1110 668 L 1110 652 Q 1110 648 1106 648 L 1094 648 Z" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="3.5" stroke-linejoin="round"/>
    <rect x="1105" y="666" width="30" height="8" rx="3" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="3"/>

    <path id="offset-definition-drain-stream" d="" fill="var(--sk-pale-strong)" stroke="var(--sk-blue-line)" stroke-width="2.5" stroke-linejoin="round" opacity="0"/>

    <rect x="1068" y="622" width="28" height="32" rx="6" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="3.5"/>
    <rect x="1074" y="612" width="16" height="10" rx="2" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="2.5"/>
    <line x1="1082" y1="600" x2="1082" y2="612" stroke="var(--sk-navy)" stroke-width="4" stroke-linecap="round"/>

    <g id="offset-definition-valve-lever" transform="translate(1082 600) rotate(-90)">
      <line x1="0" y1="0" x2="40" y2="0" stroke="var(--sk-navy)" stroke-width="5" stroke-linecap="round"/>
      <rect x="18" y="-6" width="26" height="12" rx="5" fill="var(--sk-blue-deep)" stroke="var(--sk-navy)" stroke-width="2.5"/>
      <circle cx="0" cy="0" r="6" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2.5"/>
    </g>

    <rect x="1088" y="712" width="64" height="22" rx="3" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="3.5" stroke-linejoin="round"/>
    <g clip-path="url(#offset-definition-tray-clip)">
      <rect id="offset-definition-tray-water" x="1090" y="734" width="60" height="0" fill="var(--sk-pale-strong)"/>
      <path id="offset-definition-tray-wave" d="" fill="none" stroke="var(--sk-blue-line)" stroke-width="3" stroke-linecap="round" opacity="0"/>
    </g>
    <rect x="1086" y="734" width="68" height="6" rx="2" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="3"/>
  </g>

  <g id="offset-definition-readouts">
    <circle id="offset-definition-readout-dot-top" cx="1390" cy="414" r="9" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="3"/>
    <line id="offset-definition-readout-arrow" x1="1390" y1="428" x2="1390" y2="458" stroke="var(--sk-accent)" stroke-width="3.5" stroke-linecap="round" opacity="0"/>
    <polygon id="offset-definition-readout-arrow-head" points="1390,464 1383,453 1397,453" fill="var(--sk-accent)" opacity="0"/>
    <circle id="offset-definition-readout-dot-bot" cx="1390" cy="476" r="9" fill="var(--sk-card)" stroke="var(--sk-pale-border)" stroke-width="3"/>

    <text id="offset-definition-readout-before" x="1418" y="434" font-family="inherit" font-size="56" font-weight="650" fill="var(--sk-navy)" text-anchor="start">–</text>
    <text id="offset-definition-readout-after" x="1418" y="496" font-family="inherit" font-size="56" font-weight="650" fill="var(--sk-navy)" text-anchor="start">–</text>

    <g id="offset-definition-readout-diff-group" opacity="0">
      <path d="M 1598 414 L 1612 414 L 1612 476 L 1598 476" fill="none" stroke="var(--sk-accent)" stroke-width="3.5" stroke-linecap="round" stroke-linejoin="round"/>
      <text id="offset-definition-readout-diff-text" x="1626" y="459" font-family="inherit" font-size="40" font-weight="650" fill="var(--sk-navy)" text-anchor="start">–</text>
    </g>
  </g>
</svg>
`;
