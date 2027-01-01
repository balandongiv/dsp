const ART = `
<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 236 1920 628">
  <defs>
    <clipPath id="drift-remains-upper-clip">
      <rect x="862" y="298" width="936" height="150" rx="8"/>
    </clipPath>
    <clipPath id="drift-remains-lower-clip">
      <rect x="862" y="604" width="936" height="150" rx="8"/>
    </clipPath>
  </defs>

  <!-- Subtle hillside backdrop reaching the right slide edge; left side stays calm for sentences -->
  <g id="drift-remains-hillside"><!-- Soft flat ground shadow under lower strip assembly -->
    <ellipse cx="1330" cy="774" rx="460" ry="12" fill="var(--sk-pale-border)" opacity="0.45"/>
  </g>

  <!-- Allowed top labels -->
  <text id="drift-remains-label-upper" x="1030" y="266" font-family="inherit" font-size="40" font-weight="650" fill="var(--sk-navy)">Original baseline</text>
  <text id="drift-remains-label-illus" x="1800" y="266" text-anchor="end" font-family="inherit" font-size="40" font-weight="650" fill="var(--sk-navy)">Illustration</text>

  <!-- UPPER STRIP: Original baseline -->
  <g id="drift-remains-upper-strip">
    <!-- Left and right mechanical strip-feed guide brackets -->
    <g fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="3.5" stroke-linejoin="round">
      <rect x="846" y="314" width="16" height="118" rx="6"/>
      <rect x="1798" y="314" width="14" height="118" rx="6"/>
    </g>
    <g fill="var(--sk-navy)">
      <circle cx="854" cy="330" r="3"/>
      <circle cx="854" cy="416" r="3"/>
      <circle cx="1805" cy="330" r="3"/>
      <circle cx="1805" cy="416" r="3"/>
    </g>

    <!-- Strip body -->
    <rect x="860" y="296" width="940" height="154" rx="10" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="4"/>

    <!-- Clipped running road + signal -->
    <g clip-path="url(#drift-remains-upper-clip)">
      <!-- Sloping hillside roadbed ribbon -->
      <polygon points="856,428 1804,340 1804,304 856,392" fill="var(--sk-pale)"/>
      <line x1="856" y1="392" x2="1804" y2="304" stroke="var(--sk-pale-border)" stroke-width="2"/>
      <line x1="856" y1="428" x2="1804" y2="340" stroke="var(--sk-pale-border)" stroke-width="2"/>

      <!-- Subtle reference zero line low in the upper strip (showing positive offset) -->
      <line id="drift-remains-upper-zero" x1="860" y1="432" x2="1800" y2="432" stroke="var(--sk-pale-border)" stroke-width="2.5" stroke-dasharray="10 8"/>

      <!-- Orange sloping baseline -->
      <line id="drift-remains-upper-slope" x1="856" y1="410" x2="1804" y2="322" stroke="var(--sk-accent)" stroke-width="5" stroke-linecap="round"/>

      <!-- Scrolling group populated in setup() from Signals -->
      <g id="drift-remains-upper-scroll">
        <g id="drift-remains-upper-ticks"></g>
        <g id="drift-remains-upper-trace"></g>
      </g>
    </g>
  </g>

  <!-- HYDRAULIC PRESS MECHANISM (fixed gantry + two cylinders + moving piston rods) -->
  <g id="drift-remains-piston-rods">
    <!-- Left piston rod (rest: extended from cylinder seal y=524 to press plate y=588) -->
    <g id="drift-remains-rod-left">
      <rect x="1081" y="486" width="18" height="106" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="3.5"/>
      <line x1="1087" y1="488" x2="1087" y2="590" stroke="var(--sk-card)" stroke-width="2.5"/>
    </g>
    <!-- Right piston rod -->
    <g id="drift-remains-rod-right">
      <rect x="1561" y="486" width="18" height="106" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="3.5"/>
      <line x1="1567" y1="488" x2="1567" y2="590" stroke="var(--sk-card)" stroke-width="2.5"/>
    </g>
  </g>

  <g id="drift-remains-gantry">
    <!-- Fixed overhead support beam attached under upper strip -->
    <rect x="920" y="456" width="820" height="18" rx="5" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="3.5"/>
    <!-- Mounting bolts on beam -->
    <g fill="var(--sk-navy)">
      <circle cx="942" cy="465" r="3.5"/>
      <circle cx="1020" cy="465" r="3.5"/>
      <circle cx="1330" cy="465" r="3.5"/>
      <circle cx="1640" cy="465" r="3.5"/>
      <circle cx="1718" cy="465" r="3.5"/>
    </g>

    <!-- Left hydraulic cylinder barrel -->
    <g id="drift-remains-cyl-left">
      <rect x="1064" y="474" width="52" height="44" rx="4" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="3.5"/>
      <rect x="1064" y="474" width="16" height="44" rx="2" fill="var(--sk-blue-band)"/>
      <rect x="1064" y="474" width="52" height="44" rx="4" fill="none" stroke="var(--sk-navy)" stroke-width="3.5"/>
      <!-- Bottom gland / seal cap -->
      <rect x="1058" y="514" width="64" height="12" rx="3" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="3"/>
      <!-- Hydraulic side port -->
      <rect x="1052" y="486" width="12" height="12" rx="2" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="2.5"/>
      <line x1="1066" y1="490" x2="1114" y2="490" stroke="var(--sk-navy)" stroke-width="2"/>
    </g>

    <!-- Right hydraulic cylinder barrel -->
    <g id="drift-remains-cyl-right">
      <rect x="1544" y="474" width="52" height="44" rx="4" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="3.5"/>
      <rect x="1544" y="474" width="16" height="44" rx="2" fill="var(--sk-blue-band)"/>
      <rect x="1544" y="474" width="52" height="44" rx="4" fill="none" stroke="var(--sk-navy)" stroke-width="3.5"/>
      <!-- Bottom gland / seal cap -->
      <rect x="1538" y="514" width="64" height="12" rx="3" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="3"/>
      <!-- Hydraulic side port -->
      <rect x="1596" y="486" width="12" height="12" rx="2" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="2.5"/>
      <line x1="1546" y1="490" x2="1594" y2="490" stroke="var(--sk-navy)" stroke-width="2"/>
    </g>
  </g>

  <!-- LOWER STRIP ASSEMBLY (pushed down as one rigid piece onto the zero line) -->
  <g id="drift-remains-lower-assembly">
    <!-- Rigid horizontal press plate with clevis mounts -->
    <g id="drift-remains-press-plate">
      <rect x="856" y="588" width="948" height="14" rx="4" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="3.5"/>
      <!-- Left clevis joint -->
      <rect x="1070" y="576" width="40" height="14" rx="3" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="3"/>
      <circle cx="1090" cy="583" r="3.5" fill="var(--sk-navy)"/>
      <!-- Right clevis joint -->
      <rect x="1550" y="576" width="40" height="14" rx="3" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="3"/>
      <circle cx="1570" cy="583" r="3.5" fill="var(--sk-navy)"/>
      <!-- Plate rivets -->
      <g fill="var(--sk-pale)">
        <circle cx="884" cy="595" r="2.8"/>
        <circle cx="1330" cy="595" r="2.8"/>
        <circle cx="1776" cy="595" r="2.8"/>
      </g>
    </g>

    <!-- Left and right mechanical strip-feed guide brackets -->
    <g fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="3.5" stroke-linejoin="round">
      <rect x="846" y="620" width="16" height="118" rx="6"/>
      <rect x="1798" y="620" width="14" height="118" rx="6"/>
    </g>
    <g fill="var(--sk-navy)">
      <circle cx="854" cy="636" r="3"/>
      <circle cx="854" cy="722" r="3"/>
      <circle cx="1805" cy="636" r="3"/>
      <circle cx="1805" cy="722" r="3"/>
    </g>

    <!-- Lower strip body -->
    <rect x="860" y="602" width="940" height="154" rx="10" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="4"/>

    <!-- Clipped running road + signal (exact same slope, centred at y=679) -->
    <g clip-path="url(#drift-remains-lower-clip)">
      <!-- Sloping hillside roadbed ribbon -->
      <polygon points="856,741 1804,653 1804,617 856,705" fill="var(--sk-pale)"/>
      <line x1="856" y1="705" x2="1804" y2="617" stroke="var(--sk-pale-border)" stroke-width="2"/>
      <line x1="856" y1="741" x2="1804" y2="653" stroke="var(--sk-pale-border)" stroke-width="2"/>

      <!-- Orange sloping baseline (identical slope, midpoint at 1330, 679) -->
      <line id="drift-remains-lower-slope" x1="856" y1="723" x2="1804" y2="635" stroke="var(--sk-accent)" stroke-width="5" stroke-linecap="round"/>

      <!-- Scrolling group populated in setup() from Signals -->
      <g id="drift-remains-lower-scroll">
        <g id="drift-remains-lower-ticks"></g>
        <g id="drift-remains-lower-trace"></g>
      </g>
    </g>

    <!-- SPIRIT LEVEL resting directly on the tilted lower slope line (at x=1560, y=657.5, angle=-5.35 deg) -->
    <g id="drift-remains-level" transform="translate(1350 581) rotate(-5.35)">
      <!-- Level main housing -->
      <rect x="-96" y="-32" width="192" height="30" rx="5" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="3.5"/>
      <!-- Bottom machined flat rail -->
      <rect x="-96" y="-7" width="192" height="5" fill="var(--sk-pale-border)"/>
      <!-- Protective rubber end caps -->
      <rect x="-96" y="-32" width="18" height="30" rx="4" fill="var(--sk-blue-deep)" stroke="var(--sk-navy)" stroke-width="3.5"/>
      <rect x="78" y="-32" width="18" height="30" rx="4" fill="var(--sk-blue-deep)" stroke="var(--sk-navy)" stroke-width="3.5"/>
      <!-- Rivets on housing -->
      <circle cx="-64" cy="-17" r="3" fill="var(--sk-navy)"/>
      <circle cx="64" cy="-17" r="3" fill="var(--sk-navy)"/>
      <!-- Recessed glass vial -->
      <rect x="-38" y="-27" width="76" height="18" rx="9" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2.5"/>
      <!-- Liquid tint inside vial -->
      <rect x="-35" y="-24" width="70" height="12" rx="6" fill="var(--sk-pale)"/>
      <!-- Air bubble pushed to the high (right) side of the vial -->
      <g id="drift-remains-bubble">
        <rect x="13" y="-23" width="19" height="10" rx="5" fill="var(--sk-accent-soft)" stroke="var(--sk-accent)" stroke-width="2.5"/>
      </g>
      <!-- Center reference hairlines on the vial -->
      <line x1="-8" y1="-27" x2="-8" y2="-9" stroke="var(--sk-navy)" stroke-width="2"/>
      <line x1="8" y1="-27" x2="8" y2="-9" stroke="var(--sk-navy)" stroke-width="2"/>
    </g>
  </g>

  <!-- FIXED ZERO LINE for "After centring" (lower strip midpoint settles onto y=679) -->
  <g id="drift-remains-zero-line">
    <line x1="836" y1="679" x2="1812" y2="679" stroke="var(--sk-navy)" stroke-width="3" stroke-dasharray="14 10"/>
    <!-- Left and right zero-line anchor ticks -->
    <line x1="836" y1="669" x2="836" y2="689" stroke="var(--sk-navy)" stroke-width="4" stroke-linecap="round"/>
    <line x1="1812" y1="669" x2="1812" y2="689" stroke="var(--sk-navy)" stroke-width="4" stroke-linecap="round"/>
  </g>

  <!-- Allowed bottom label -->
  <text id="drift-remains-label-lower" x="860" y="824" font-family="inherit" font-size="40" font-weight="650" fill="var(--sk-navy)">After centring</text>

  <!-- REFERENCE CURSOR (traverses both strips in time alignment in Step 2) -->
  <g id="drift-remains-cursor" transform="translate(1330 0)" opacity="0">
    <!-- White halo line so cursor reads cleanly across blue and orange -->
    <line x1="0" y1="294" x2="0" y2="760" stroke="var(--sk-card)" stroke-width="7"/>
    <!-- Main vertical alignment hairline -->
    <line x1="0" y1="294" x2="0" y2="760" stroke="var(--sk-navy)" stroke-width="3" stroke-dasharray="10 6"/>
    <!-- Top and bottom caliper heads -->
    <polygon points="-11,284 11,284 0,298" fill="var(--sk-navy)"/>
    <polygon points="-11,770 11,770 0,756" fill="var(--sk-navy)"/>
    <!-- Tracking ring on upper slope -->
    <circle id="drift-remains-cursor-dot-upper" cx="0" cy="366" r="10" fill="var(--sk-card)" stroke="var(--sk-accent)" stroke-width="4"/>
    <!-- Tracking ring on lower slope -->
    <circle id="drift-remains-cursor-dot-lower" cx="0" cy="679" r="10" fill="var(--sk-card)" stroke="var(--sk-accent)" stroke-width="4"/>
  </g>
</svg>
`;


