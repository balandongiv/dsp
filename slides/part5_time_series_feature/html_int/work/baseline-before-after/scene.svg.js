const ART = `<svg viewBox="0 236 1920 628" width="1920" height="628" xmlns="http://www.w3.org/2000/svg">
  <defs>
    <clipPath id="baseline-before-after-chain-clip">
      <rect id="baseline-before-after-chain-clip-rect" x="407" y="310" width="29" height="138"/>
    </clipPath>
    <clipPath id="baseline-before-after-plot-clip">
      <rect x="190" y="344" width="470" height="484"/>
    </clipPath>
  </defs>

  <!-- Ground shadow and basin backdrop -->
  <ellipse cx="422" cy="838" rx="242" ry="11" fill="var(--sk-pale-strong)"/>
  <rect x="190" y="364" width="466" height="336" fill="var(--sk-card)"/>
  <rect x="190" y="700" width="466" height="124" fill="var(--sk-pale)"/>

  <!-- Horizontal grid lines at 6, 4, 2, -2 (zero line drawn bold below) -->
  <g id="baseline-before-after-grid" stroke="var(--sk-pale-border)" stroke-width="2" stroke-dasharray="6 6">
    <line x1="190" y1="364" x2="656" y2="364"/>
    <line x1="190" y1="476" x2="656" y2="476"/>
    <line x1="190" y1="588" x2="656" y2="588"/>
    <line x1="190" y1="812" x2="656" y2="812"/>
  </g>

  <!-- Subtle waterline ripples at y=700 -->
  <g id="baseline-before-after-water-ripples" fill="none" stroke="var(--sk-pale-border)" stroke-width="2.5" stroke-linecap="round">
    <path d="M214 716 Q234 712 254 716 T294 716"/>
    <path d="M448 724 Q468 720 488 724 T528 724"/>
    <path d="M288 746 Q306 742 324 746 T360 746"/>
    <path d="M492 762 Q510 758 528 762"/>
  </g>

  <!-- Zero line and Y-axis -->
  <line id="baseline-before-after-zero-line" x1="190" y1="700" x2="656" y2="700" stroke="var(--sk-navy)" stroke-width="4" stroke-linecap="round"/>
  <line id="baseline-before-after-yaxis" x1="190" y1="352" x2="190" y2="824" stroke="var(--sk-navy)" stroke-width="4" stroke-linecap="round"/>

  <!-- Y-axis ticks & numbers (populated in setup) -->
  <g id="baseline-before-after-ticks"></g>

  <!-- Y-axis label -->
  <text x="109" y="301" font-family="inherit" font-size="40" font-weight="650" fill="var(--sk-navy)">Acceleration</text>
  <text x="109" y="343" font-family="inherit" font-size="40" font-weight="650" fill="var(--sk-navy)">m/s²</text>

  <!-- Overhead gantry beam and hoist winch (centered at x=382.5) -->
  <g id="baseline-before-after-gantry" transform="translate(39 38)">
    <!-- Top steel I-beam -->
    <rect x="348" y="236" width="308" height="14" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="3.5" stroke-linejoin="round"/>
    <line x1="348" y1="243" x2="656" y2="243" stroke="var(--sk-blue-line)" stroke-width="2"/>
    <!-- Beam rivets -->
    <circle cx="364" cy="243" r="2.2" fill="var(--sk-navy)"/>
    <circle cx="430" cy="243" r="2.2" fill="var(--sk-navy)"/>
    <circle cx="496" cy="243" r="2.2" fill="var(--sk-navy)"/>
    <circle cx="562" cy="243" r="2.2" fill="var(--sk-navy)"/>
    <circle cx="628" cy="243" r="2.2" fill="var(--sk-navy)"/>
    <!-- End stop plate -->
    <rect x="648" y="236" width="10" height="22" rx="2" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="3"/>

    <!-- Winch housing -->
    <rect x="356" y="242" width="53" height="34" rx="6" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="3.5" stroke-linejoin="round"/>
    <rect x="362" y="242" width="41" height="9" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="2.5"/>
    <circle cx="364" cy="268" r="2.5" fill="var(--sk-navy)"/>
    <circle cx="401" cy="268" r="2.5" fill="var(--sk-navy)"/>

    <!-- Rotating winch drum (rotated around 382.5, 262) -->
    <g id="baseline-before-after-winch-drum" transform="translate(382.5 262)">
      <circle r="13" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="3"/>
      <line x1="-11" y1="0" x2="11" y2="0" stroke="var(--sk-blue-line)" stroke-width="2.5"/>
      <line x1="0" y1="-11" x2="0" y2="11" stroke="var(--sk-blue-line)" stroke-width="2.5"/>
      <circle r="4" fill="var(--sk-navy)"/>
    </g>
  </g>

  <!-- Crane chain (clipped strip of links built in setup) -->
  <g clip-path="url(#baseline-before-after-chain-clip)">
    <g id="baseline-before-after-chain-links"></g>
  </g>

  <!-- Ghost 'Before' reference at v=4 (y=476), revealed in step 2 & 3 -->
  <g id="baseline-before-after-ghost-before" opacity="0">
    <!-- Ghost raft outline -->
    <rect x="224" y="468" width="316" height="16" rx="5" fill="var(--sk-pale)" stroke="var(--sk-pale-border)" stroke-width="2.5" stroke-dasharray="6 5"/>
    <line x1="224" y1="476" x2="540" y2="476" stroke="var(--sk-pale-border)" stroke-width="2" stroke-dasharray="5 5"/>
    <!-- Ghost stems (built in setup) -->
    <g id="baseline-before-after-stems-ghost"></g>
    <!-- Ghost ±1.58 spread arrows at v=4 -->
    <g id="baseline-before-after-spread-ghost">
      <line x1="224" y1="387.46" x2="568" y2="387.46" stroke="var(--sk-pale-border)" stroke-width="2" stroke-dasharray="6 5"/>
      <line x1="224" y1="564.54" x2="568" y2="564.54" stroke="var(--sk-pale-border)" stroke-width="2" stroke-dasharray="6 5"/>
      <line x1="568" y1="392" x2="568" y2="560" stroke="var(--sk-blue-line)" stroke-width="3.5" stroke-linecap="round"/>
      <polygon points="568,387.46 560,401 576,401" fill="var(--sk-blue-line)"/>
      <polygon points="568,564.54 560,551 576,551" fill="var(--sk-blue-line)"/>
      <line x1="559" y1="476" x2="577" y2="476" stroke="var(--sk-blue-line)" stroke-width="3" stroke-linecap="round"/>
    </g>
  </g>

  <!-- Live movable raft assembly (rest position: v=4, y=476; script translates Y to lower to v=0, dy=+224) -->
  <g id="baseline-before-after-raft-assembly" transform="translate(0 0)">
    <!-- Crane hook & shackle attached to raft eye -->
    <g id="baseline-before-after-hook" transform="translate(39 0)">
      <path d="M382.5 450 C376 450 375 458 382.5 462 C389 464 388 470 382.5 470" fill="none" stroke="var(--sk-navy)" stroke-width="3.5" stroke-linecap="round"/>
      <rect x="376.5" y="444" width="12" height="9" rx="2" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="2.5"/>
    </g>

    <!-- Raft hull: detailed pontoon platform straddling y=476 -->
    <g id="baseline-before-after-raft-body">
      <!-- Lower pontoon trim -->
      <path d="M232 480 L532 480 L524 491 L240 491 Z" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="3.5" stroke-linejoin="round"/>
      <!-- Main deck beam -->
      <rect x="224" y="468" width="316" height="14" rx="5" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="4" stroke-linejoin="round"/>
      <!-- Centerline datum along raft (exact y=476) -->
      <line x1="226" y1="476" x2="538" y2="476" stroke="var(--sk-blue-line)" stroke-width="2"/>
      <!-- End bumper caps & bolts -->
      <rect x="224" y="468" width="14" height="14" rx="3" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="3"/>
      <rect x="526" y="468" width="14" height="14" rx="3" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="3"/>
      <circle cx="231" cy="475" r="2" fill="var(--sk-card)"/>
      <circle cx="533" cy="475" r="2" fill="var(--sk-card)"/>
      <!-- Central lifting eye-bolt -->
      <circle cx="421.5" cy="466" r="5" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="3"/>
      <!-- 8 stem deck sockets (x = 246 + i*39) -->
      <g fill="var(--sk-navy)">
        <rect x="242" y="465" width="8" height="4" rx="1"/>
        <rect x="281" y="465" width="8" height="4" rx="1"/>
        <rect x="320" y="465" width="8" height="4" rx="1"/>
        <rect x="359" y="465" width="8" height="4" rx="1"/>
        <rect x="398" y="465" width="8" height="4" rx="1"/>
        <rect x="437" y="465" width="8" height="4" rx="1"/>
        <rect x="476" y="465" width="8" height="4" rx="1"/>
        <rect x="515" y="465" width="8" height="4" rx="1"/>
      </g>
    </g>

    <!-- Live 8 stems & dots (built in setup relative to y=476) -->
    <g id="baseline-before-after-stems-live"></g>

    <!-- Live ±1.58 spread arrows & SD guide lines (travel with raft, constant length 88.54 px each side) -->
    <g id="baseline-before-after-spread-live">
      <line id="baseline-before-after-sd-top-guide" x1="224" y1="387.46" x2="568" y2="387.46" stroke="var(--sk-blue-line)" stroke-width="2.5" stroke-dasharray="7 5"/>
      <line id="baseline-before-after-sd-bot-guide" x1="224" y1="564.54" x2="568" y2="564.54" stroke="var(--sk-blue-line)" stroke-width="2.5" stroke-dasharray="7 5"/>
      <!-- Upper +1.58 arrow -->
      <line id="baseline-before-after-sd-up-shaft" x1="568" y1="476" x2="568" y2="395" stroke="var(--sk-navy)" stroke-width="4" stroke-linecap="round"/>
      <polygon id="baseline-before-after-sd-up-head" points="568,387.46 559,402 577,402" fill="var(--sk-navy)"/>
      <!-- Lower -1.58 arrow -->
      <line id="baseline-before-after-sd-dn-shaft" x1="568" y1="476" x2="568" y2="557" stroke="var(--sk-navy)" stroke-width="4" stroke-linecap="round"/>
      <polygon id="baseline-before-after-sd-dn-head" points="568,564.54 559,550 577,550" fill="var(--sk-navy)"/>
      <!-- Center tick on raft line -->
      <line id="baseline-before-after-sd-mid-tick" x1="557" y1="476" x2="579" y2="476" stroke="var(--sk-navy)" stroke-width="3.5" stroke-linecap="round"/>
    </g>
  </g>

  <!-- RMS bar measured from zero line (y=700): shrinks from 4.30 (240.87 px) to 1.58 (88.54 px) -->
  <g id="baseline-before-after-rms-group">
    <!-- Ghost outline of original Before RMS (4.30) -->
    <rect id="baseline-before-after-rms-ghost" x="602" y="459.13" width="42" height="240.87" rx="4" fill="var(--sk-pale)" stroke="var(--sk-pale-border)" stroke-width="2.5" stroke-dasharray="6 5" opacity="0"/>
    <!-- Live RMS bar -->
    <rect id="baseline-before-after-rms-bar" x="602" y="459.13" width="42" height="240.87" rx="4" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="4" stroke-linejoin="round"/>
    <!-- Secondary flat face on RMS bar for textbook depth -->
    <rect id="baseline-before-after-rms-face" x="630" y="461.13" width="12" height="236.87" fill="var(--sk-blue-band)"/>
    <!-- Top cap marker -->
    <line id="baseline-before-after-rms-cap" x1="596" y1="459.13" x2="650" y2="459.13" stroke="var(--sk-navy)" stroke-width="4" stroke-linecap="round"/>
    <!-- Orange equality guide at +1.58 (y=611.46) when Centred RMS matches +SD -->
    <line id="baseline-before-after-align-guide" x1="564" y1="611.46" x2="652" y2="611.46" stroke="var(--sk-accent)" stroke-width="4" stroke-dasharray="8 6" stroke-linecap="round" opacity="0"/>
  </g>

  <!-- Readouts column (x=674..1048): 'Before' aligned at y=476, 'Centred' aligned at y=700 -->
  <g id="baseline-before-after-readouts" font-family="inherit" font-weight="650" fill="var(--sk-navy)">
    <!-- Column headers -->
    <text x="722" y="386" font-size="40" text-anchor="middle" fill="var(--sk-blue-band)">mean</text>
    <text x="875" y="386" font-size="40" text-anchor="middle" fill="var(--sk-blue-band)">RMS</text>
    <text x="1040" y="386" font-size="40" text-anchor="middle" fill="var(--sk-blue-band)">SD</text>
    <line x1="674" y1="402" x2="1107" y2="402" stroke="var(--sk-pale-border)" stroke-width="2.5"/>

    <!-- Before row (at height of Before raft, y=476) -->
    <g id="baseline-before-after-readout-before">
      <line x1="656" y1="476" x2="672" y2="476" stroke="var(--sk-blue-line)" stroke-width="3" stroke-linecap="round"/>
      <text x="674" y="452" font-size="40" fill="var(--sk-navy)">Before</text>
      <text id="baseline-before-after-val-before-mean" x="722" y="514" font-size="56" text-anchor="middle">–</text>
      <text id="baseline-before-after-val-before-rms" x="875" y="514" font-size="56" text-anchor="middle">–</text>
      <text id="baseline-before-after-val-before-sd" x="1040" y="514" font-size="56" text-anchor="middle">–</text>
    </g>

    <!-- Centred row (at height of Centred raft, y=700) -->
    <g id="baseline-before-after-readout-centred">
      <line x1="656" y1="700" x2="672" y2="700" stroke="var(--sk-navy)" stroke-width="3.5" stroke-linecap="round"/>
      <text x="674" y="676" font-size="40" fill="var(--sk-navy)">Centred</text>
      <text id="baseline-before-after-val-centred-mean" x="722" y="738" font-size="56" text-anchor="middle">–</text>
      <text id="baseline-before-after-val-centred-rms" x="875" y="738" font-size="56" text-anchor="middle">–</text>
      <text id="baseline-before-after-val-centred-sd" x="1040" y="738" font-size="56" text-anchor="middle">–</text>
    </g>

    <!-- Highlight pill behind equal RMS and SD in Centred row (revealed in step 2/3) -->
    <rect id="baseline-before-after-equal-pill" x="809" y="684" width="298" height="68" rx="12" fill="var(--sk-accent-soft)" stroke="var(--sk-accent)" stroke-width="3.5" opacity="0"/>
  </g>
</svg>`;
