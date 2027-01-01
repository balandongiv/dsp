const ART = `
<svg id="step-summary-definition-svg" viewBox="0 236 1920 628" width="1920" height="628" xmlns="http://www.w3.org/2000/svg">
  <defs>
    <clipPath id="step-summary-definition-plot-clip">
      <rect x="210" y="344.2" width="1470" height="355"/>
    </clipPath>
  </defs>

  <!-- Ground strip along zero line -->
  <rect x="190" y="680" width="1495" height="8" rx="4" fill="var(--sk-pale-strong)"/>

  <!-- Script-built grid lines -->
  <g id="step-summary-definition-grid-lines"></g>

  <!-- Plain support pylons for non-ramp phases (t = 4 s and t = 6 s) -->
  <g id="step-summary-definition-pylon-hold-end">
    <ellipse cx="1180" cy="682.3" rx="26" ry="5" fill="var(--sk-pale-strong)"/>
    <rect x="1160" y="668.5" width="40" height="10" rx="2" fill="var(--sk-pale)" stroke="var(--sk-pale-border)" stroke-width="2.5"/>
    <polygon points="1168,668.5 1175,415.5 1185,415.5 1192,668.5" fill="var(--sk-pale)" stroke="var(--sk-pale-border)" stroke-width="2.5" stroke-linejoin="round"/>
    <path d="M1170 622.5 L1190 585.7 M1190 622.5 L1170 585.7 M1172 553.5 L1188 519 M1188 553.5 L1172 519 M1174 484.5 L1186 452.3 M1186 484.5 L1174 452.3" fill="none" stroke="var(--sk-pale-border)" stroke-width="2"/>
    <rect x="1167" y="410.9" width="26" height="7" rx="2" fill="var(--sk-pale-strong)" stroke="var(--sk-pale-border)" stroke-width="2"/>
    <circle cx="1180" cy="404" r="8" fill="var(--sk-card)" stroke="var(--sk-blue-line)" stroke-width="2.5"/>
    <circle cx="1180" cy="404" r="2.5" fill="var(--sk-blue-line)"/>
  </g>

  <g id="step-summary-definition-pylon-end">
    <ellipse cx="1660" cy="682.3" rx="22" ry="5" fill="var(--sk-pale-strong)"/>
    <rect x="1644" y="668.5" width="32" height="10" rx="2" fill="var(--sk-pale)" stroke="var(--sk-pale-border)" stroke-width="2.5"/>
    <polygon points="1651,668.5 1656,599.5 1664,599.5 1669,668.5" fill="var(--sk-pale)" stroke="var(--sk-pale-border)" stroke-width="2.5" stroke-linejoin="round"/>
    <path d="M1653 652.4 L1667 624.8 M1667 652.4 L1653 624.8" fill="none" stroke="var(--sk-pale-border)" stroke-width="2"/>
    <circle cx="1660" cy="588" r="8" fill="var(--sk-card)" stroke="var(--sk-blue-line)" stroke-width="2.5"/>
    <circle cx="1660" cy="588" r="2.5" fill="var(--sk-blue-line)"/>
  </g>

  <!-- Step start post (t = 0 s, x = 220) -->
  <g id="step-summary-definition-post-start">
    <ellipse cx="220" cy="682.3" rx="28" ry="5" fill="var(--sk-pale-strong)"/>
    <rect x="198" y="666.2" width="44" height="12" rx="3" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="3"/>
    <circle cx="206" cy="673.1" r="2.2" fill="var(--sk-navy)"/>
    <circle cx="234" cy="673.1" r="2.2" fill="var(--sk-navy)"/>
    <polygon points="208,666.2 214,599.5 226,599.5 232,666.2" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="3" stroke-linejoin="round"/>
    <path d="M210 650.1 L230 622.5 M230 650.1 L210 622.5" fill="none" stroke="var(--sk-blue-line)" stroke-width="2.5"/>
    <rect x="208" y="594.9" width="24" height="7" rx="2" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="2.5"/>
    <circle cx="220" cy="588" r="10" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="3"/>
    <circle cx="220" cy="588" r="3.5" fill="var(--sk-navy)"/>
  </g>

  <!-- Step end post (t = 2 s, x = 700) -->
  <g id="step-summary-definition-post-end">
    <ellipse cx="700" cy="682.3" rx="34" ry="6" fill="var(--sk-pale-strong)"/>
    <rect x="674" y="666.2" width="52" height="12" rx="3" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="3"/>
    <circle cx="683" cy="673.1" r="2.2" fill="var(--sk-navy)"/>
    <circle cx="717" cy="673.1" r="2.2" fill="var(--sk-navy)"/>
    <polygon points="684,666.2 693,420.1 707,420.1 716,666.2" fill="var(--sk-pale)" stroke="var(--sk-blue-line)" stroke-width="3" stroke-linejoin="round"/>
    <path d="M686 636.3 L714 601.8 M714 636.3 L686 601.8 M688 578.8 L712 544.3 M712 578.8 L688 544.3 M690 521.3 L710 486.8 M710 521.3 L690 486.8 M692 466.1 L708 433.9 M708 466.1 L692 433.9" fill="none" stroke="var(--sk-blue-line)" stroke-width="2.2"/>
    <rect x="682" y="417.8" width="36" height="8" rx="2" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="2.5"/>
    <circle cx="694" cy="406.3" r="7" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2.5"/>
    <circle cx="706" cy="406.3" r="7" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2.5"/>
    <circle cx="694" cy="406.3" r="2.2" fill="var(--sk-navy)"/>
    <circle cx="706" cy="406.3" r="2.2" fill="var(--sk-navy)"/>
  </g>

  <!-- Slope triangle under the ramp (0..2 s, 2..6 m/s²) -->
  <g id="step-summary-definition-slope-triangle">
    <polygon id="step-summary-definition-tri-fill" points="220,588 700,588 700,404" fill="var(--sk-accent-soft)"/>
    <path id="step-summary-definition-tri-right-angle" d="M680 588 L680 565 L700 565" fill="none" stroke="var(--sk-navy)" stroke-width="2.5"/>
    <!-- Horizontal leg: elapsed time 2 s -->
    <g id="step-summary-definition-leg-h-group">
      <line id="step-summary-definition-leg-h" x1="220" y1="588" x2="700" y2="588" stroke="var(--sk-blue-mid)" stroke-width="5" stroke-linecap="round"/>
      <line id="step-summary-definition-leg-h-tick-l" x1="220" y1="576.5" x2="220" y2="599.5" stroke="var(--sk-blue-mid)" stroke-width="4" stroke-linecap="round"/>
      <line id="step-summary-definition-leg-h-tick-r" x1="700" y1="576.5" x2="700" y2="599.5" stroke="var(--sk-blue-mid)" stroke-width="4" stroke-linecap="round"/>
      <text id="step-summary-definition-leg-h-label" x="460" y="647.8" text-anchor="middle" font-family="inherit" font-size="40" font-weight="650" fill="var(--sk-blue-mid)">2 s</text>
    </g>
    <!-- Vertical leg: change 4 m/s² -->
    <g id="step-summary-definition-leg-v-group">
      <line id="step-summary-definition-leg-v" x1="700" y1="588" x2="700" y2="404" stroke="var(--sk-accent)" stroke-width="5.5" stroke-linecap="round"/>
      <line id="step-summary-definition-leg-v-tick-b" x1="690" y1="588" x2="710" y2="588" stroke="var(--sk-accent)" stroke-width="4" stroke-linecap="round"/>
      <line id="step-summary-definition-leg-v-tick-t" x1="690" y1="404" x2="710" y2="404" stroke="var(--sk-accent)" stroke-width="4" stroke-linecap="round"/>
      <text id="step-summary-definition-leg-v-label" x="676" y="562.7" text-anchor="end" font-family="inherit" font-size="40" font-weight="650" fill="var(--sk-accent)">4 m/s²</text>
    </g>
  </g>

  <!-- Ramp window bracket tracking the phase along x-axis -->
  <g id="step-summary-definition-ramp-bracket">
    <path id="step-summary-definition-ramp-bracket-path" d="M220 668.5 L220 680 L700 680 L700 668.5" fill="none" stroke="var(--sk-accent)" stroke-width="5" stroke-linecap="round" stroke-linejoin="round"/>
  </g>

  <!-- Axes -->
  <g id="step-summary-definition-axes">
    <!-- Y-axis -->
    <line x1="220" y1="680" x2="220" y2="348.8" stroke="var(--sk-navy)" stroke-width="4" stroke-linecap="round"/>
    <path d="M212 362.6 L220 346.5 L228 362.6" fill="none" stroke="var(--sk-navy)" stroke-width="4" stroke-linecap="round" stroke-linejoin="round"/>
    <!-- X-axis (zero line) -->
    <line x1="220" y1="680" x2="1672" y2="680" stroke="var(--sk-navy)" stroke-width="4" stroke-linecap="round"/>
    <path d="M1660 670.8 L1674 680 L1660 689.2" fill="none" stroke="var(--sk-navy)" stroke-width="4" stroke-linecap="round" stroke-linejoin="round"/>
    <!-- Script-built ticks and numbers -->
    <g id="step-summary-definition-y-ticks"></g>
    <g id="step-summary-definition-x-ticks"></g>
    <!-- Axis labels -->
    <text x="112" y="323" text-anchor="start" font-family="inherit" font-size="40" font-weight="650" fill="var(--sk-navy)">Acceleration m/s²</text>
    <text x="1420" y="721" text-anchor="middle" font-family="inherit" font-size="40" font-weight="650" fill="var(--sk-navy)">Time s</text>
  </g>

  <!-- Step start and Step end labels on white plates -->
  <g id="step-summary-definition-label-start">
    <path d="M220 588 L238 416 V412 H244" fill="none" stroke="var(--sk-accent)" stroke-width="3"/>
    <rect x="238" y="355" width="208" height="56" rx="10" fill="var(--sk-card)" stroke="var(--sk-pale-border)" stroke-width="2.5"/>
    <text x="342" y="395" text-anchor="middle" font-family="inherit" font-size="40" font-weight="650" fill="var(--sk-navy)">Step start</text>
  </g>
  <g id="step-summary-definition-label-end">
    <path d="M700 404 L686 370 H674" fill="none" stroke="var(--sk-accent)" stroke-width="3"/>
    <rect x="474" y="343" width="200" height="54" rx="10" fill="var(--sk-card)" stroke="var(--sk-pale-border)" stroke-width="2.5"/>
    <text x="574" y="382" text-anchor="middle" font-family="inherit" font-size="40" font-weight="650" fill="var(--sk-navy)">Step end</text>
  </g>

  <!-- Division staging area under the hold (clear of cable car and falling phase) -->
  <g id="step-summary-definition-division">
    <rect id="step-summary-definition-div-plate" x="768" y="500.6" width="448" height="82" rx="14" fill="var(--sk-card)" stroke="var(--sk-pale-border)" stroke-width="2.5"/>
    <text id="step-summary-definition-div-num" x="808" y="562.7" text-anchor="middle" font-family="inherit" font-size="56" font-weight="650" fill="var(--sk-accent)">4</text>
    <text id="step-summary-definition-div-op" x="862" y="562.7" text-anchor="middle" font-family="inherit" font-size="56" font-weight="650" fill="var(--sk-navy)">÷</text>
    <text id="step-summary-definition-div-den" x="916" y="562.7" text-anchor="middle" font-family="inherit" font-size="56" font-weight="650" fill="var(--sk-blue-mid)">2</text>
    <text id="step-summary-definition-div-eq" x="970" y="562.7" text-anchor="middle" font-family="inherit" font-size="56" font-weight="650" fill="var(--sk-navy)">=</text>
    <text id="step-summary-definition-div-res" x="1008" y="562.7" text-anchor="start" font-family="inherit" font-size="56" font-weight="650" fill="var(--sk-accent)">–</text>
  </g>

  <!-- Travelling leg copies that carry change and elapsed time into the division -->
  <g id="step-summary-definition-fly-v">
    <line x1="0" y1="-80" x2="0" y2="80" stroke="var(--sk-accent)" stroke-width="6" stroke-linecap="round"/>
    <line x1="-8" y1="-80" x2="8" y2="-80" stroke="var(--sk-accent)" stroke-width="4" stroke-linecap="round"/>
    <line x1="-8" y1="56.7" x2="8" y2="56.7" stroke="var(--sk-accent)" stroke-width="4" stroke-linecap="round"/>
  </g>

  <g id="step-summary-definition-fly-h">
    <line x1="-240" y1="0" x2="240" y2="0" stroke="var(--sk-blue-mid)" stroke-width="6" stroke-linecap="round"/>
    <line x1="-240" y1="-8" x2="-240" y2="8" stroke="var(--sk-blue-mid)" stroke-width="4" stroke-linecap="round"/>
    <line x1="240" y1="-8" x2="240" y2="8" stroke="var(--sk-blue-mid)" stroke-width="4" stroke-linecap="round"/>
  </g>

  <!-- Full guide cable (dashed) -->
  <path id="step-summary-definition-cable-ghost" d="M220 588 L700 404 L1180 404 L1660 588" fill="none" stroke="var(--sk-pale-border)" stroke-width="3.5" stroke-dasharray="10 8" stroke-linecap="round" stroke-linejoin="round"/>

  <!-- Live drawn trace (updated by script) -->
  <path id="step-summary-definition-trace-plain" d="M220 588" fill="none" stroke="var(--sk-navy)" stroke-width="5" stroke-linecap="round" stroke-linejoin="round"/>

  <!-- Highlighted ramp segment -->
  <path id="step-summary-definition-trace-ramp" d="M220 588 L700 404" fill="none" stroke="var(--sk-accent)" stroke-width="6" stroke-linecap="round"/>

  <!-- Script-built phase boundary dots -->
  <g id="step-summary-definition-phase-markers"></g>

  <!-- Worked slope guide returning along the ramp -->
  <g id="step-summary-definition-slope-guide">
    <line id="step-summary-definition-guide-line" x1="232" y1="583.4" x2="688" y2="408.6" stroke="var(--sk-accent)" stroke-width="6.5" stroke-linecap="round"/>
    <path d="M668 402.85 L691 407.45 L675 427" fill="none" stroke="var(--sk-accent)" stroke-width="5" stroke-linecap="round" stroke-linejoin="round"/>
  </g>

  <!-- Returning slope badge (travels from division result to lie parallel along the ramp) -->
  <g id="step-summary-definition-guide-badge" transform="translate(385 473) rotate(-21)">
    <rect x="-86" y="-28" width="172" height="54" rx="12" fill="var(--sk-card)" stroke="var(--sk-accent)" stroke-width="3.5"/>
    <text id="step-summary-definition-guide-text" x="0" y="14" text-anchor="middle" font-family="inherit" font-size="44" font-weight="650" fill="var(--sk-accent)">2 m/s³</text>
  </g>

  <!-- Cable car travelling along the trace (origin 0,0 = cable attachment point) -->
  <g id="step-summary-definition-cable-car" transform="translate(220 542)">
    <!-- Swinging hanger and cabin -->
    <g id="step-summary-definition-car-cabin">
      <!-- Steel hanger arm -->
      <path d="M0 0 L0 15" fill="none" stroke="var(--sk-navy)" stroke-width="4" stroke-linecap="round"/>
      <rect x="-12" y="12" width="24" height="6" rx="2" fill="var(--sk-blue-deep)" stroke="var(--sk-navy)" stroke-width="2.5"/>
      <!-- Cabin body -->
      <rect x="-40" y="18" width="80" height="36" rx="10" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="3.5"/>
      <!-- Lower colored body panel -->
      <path d="M-40 38 L40 38 L40 44 C40 49.5 35.5 54 30 54 L-30 54 C-35.5 54 -40 49.5 -40 44 Z" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="3" stroke-linejoin="round"/>
      <!-- Accent trim stripe -->
      <line x1="-38" y1="39" x2="38" y2="39" stroke="var(--sk-accent)" stroke-width="3"/>
      <!-- Three panoramic windows -->
      <rect x="-33" y="22" width="18" height="14" rx="3" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="2"/>
      <rect x="-9" y="22" width="18" height="14" rx="3" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="2"/>
      <rect x="15" y="22" width="18" height="14" rx="3" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="2"/>
      <!-- Passenger 1 (left window) -->
      <path d="M-29 36 C-29 32 -19 32 -19 36 Z" fill="var(--sk-blue-band)"/>
      <circle cx="-24" cy="29" r="3.8" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="1.6"/>
      <path d="M-27.8 28.5 A3.8 3.8 0 0 1 -20.2 28.5 C-22 26.5 -26 26.5 -27.8 28.5 Z" fill="var(--sk-navy)"/>
      <!-- Passenger 2 (right window) -->
      <path d="M19 36 C19 32 29 32 29 36 Z" fill="var(--sk-blue-deep)"/>
      <circle cx="24" cy="29" r="3.8" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="1.6"/>
      <path d="M20.2 28.5 A3.8 3.8 0 0 1 27.8 28.5 C26 26.5 22 26.5 20.2 28.5 Z" fill="var(--sk-navy)"/>
      <!-- Center door seam and bumper pads -->
      <line x1="0" y1="39" x2="0" y2="54" stroke="var(--sk-navy)" stroke-width="2"/>
      <rect x="-32" y="53" width="12" height="3.5" rx="1.5" fill="var(--sk-navy)"/>
      <rect x="20" y="53" width="12" height="3.5" rx="1.5" fill="var(--sk-navy)"/>
    </g>
    <!-- Upper twin-wheel bogie (rotates to match cable slope) -->
    <g id="step-summary-definition-car-bogie" transform="rotate(-18.43)">
      <rect x="-18" y="-11" width="36" height="7" rx="3" fill="var(--sk-blue-deep)" stroke="var(--sk-navy)" stroke-width="2.5"/>
      <circle cx="-11" cy="-3" r="5.5" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2.5"/>
      <circle cx="-11" cy="-3" r="1.8" fill="var(--sk-navy)"/>
      <circle cx="11" cy="-3" r="5.5" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2.5"/>
      <circle cx="11" cy="-3" r="1.8" fill="var(--sk-navy)"/>
    </g>
  </g>

  <!-- Bright drawing point on the cable -->
  <g id="step-summary-definition-trace-point" transform="translate(220 542)">
    <circle cx="0" cy="0" r="9.5" fill="var(--sk-accent)" stroke="var(--sk-card)" stroke-width="3"/>
    <circle cx="0" cy="0" r="11" fill="none" stroke="var(--sk-navy)" stroke-width="2"/>
  </g>
</svg>
`;
