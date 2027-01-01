const ART = `
<svg viewBox="0 236 1920 628" width="1920" height="628" xmlns="http://www.w3.org/2000/svg">
  <defs>
    <clipPath id="motor-numbers-first-clip-1">
      <rect x="408" y="422" width="1390" height="72" rx="4"/>
    </clipPath>
    <clipPath id="motor-numbers-first-clip-2">
      <rect x="408" y="512" width="1390" height="72" rx="4"/>
    </clipPath>
    <clipPath id="motor-numbers-first-clip-3">
      <rect x="408" y="602" width="1390" height="72" rx="4"/>
    </clipPath>

    <!-- Reusable mechanical split-flap housing, centered at (0, 0) -->
    <g id="motor-numbers-first-flap-shell">
      <!-- Top & bottom rail mounting clips -->
      <rect x="-86" y="-40" width="18" height="8" rx="2" fill="var(--sk-blue-deep)" stroke="var(--sk-navy)" stroke-width="2.5"/>
      <rect x="68" y="-40" width="18" height="8" rx="2" fill="var(--sk-blue-deep)" stroke="var(--sk-navy)" stroke-width="2.5"/>
      <rect x="-86" y="32" width="18" height="8" rx="2" fill="var(--sk-blue-deep)" stroke="var(--sk-navy)" stroke-width="2.5"/>
      <rect x="68" y="32" width="18" height="8" rx="2" fill="var(--sk-blue-deep)" stroke="var(--sk-navy)" stroke-width="2.5"/>
      <!-- Outer chassis -->
      <rect x="-105" y="-36" width="210" height="72" rx="9" fill="var(--sk-navy)" stroke="var(--sk-navy)" stroke-width="4" stroke-linejoin="round"/>
      <!-- Upper flap plate -->
      <rect x="-97" y="-29" width="194" height="27.5" rx="4" fill="var(--sk-card)"/>
      <!-- Lower flap plate (second flat tone) -->
      <rect x="-97" y="1.5" width="194" height="27.5" rx="4" fill="var(--sk-pale)"/>
      <!-- Center mechanical split seam -->
      <line x1="-100" y1="0" x2="100" y2="0" stroke="var(--sk-pale-border)" stroke-width="3"/>
      <!-- Left and right hinge barrels -->
      <rect x="-101" y="-5" width="10" height="10" rx="2" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="2"/>
      <rect x="91" y="-5" width="10" height="10" rx="2" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="2"/>
    </g>

    <!-- Reusable rotating recorder feed roller, centered at (0, 0) -->
    <g id="motor-numbers-first-roller-wheel">
      <circle cx="0" cy="0" r="14" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="3"/>
      <line x1="-11" y1="0" x2="11" y2="0" stroke="var(--sk-blue-line)" stroke-width="2.5" stroke-linecap="round"/>
      <line x1="0" y1="-11" x2="0" y2="11" stroke="var(--sk-blue-line)" stroke-width="2.5" stroke-linecap="round"/>
      <circle cx="0" cy="0" r="4.5" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2.5"/>
    </g>

    <!-- Reusable destination name plate frame, centered vertically at y=0, x=108..340 -->
    <g id="motor-numbers-first-name-plate">
      <rect x="108" y="-36" width="232" height="72" rx="9" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="4" stroke-linejoin="round"/>
      <rect x="116" y="-28" width="8" height="56" rx="3" fill="var(--sk-pale-strong)"/>
      <circle cx="328" cy="-24" r="3" fill="var(--sk-pale-border)" stroke="var(--sk-navy)" stroke-width="1.5"/>
      <circle cx="328" cy="24" r="3" fill="var(--sk-pale-border)" stroke="var(--sk-navy)" stroke-width="1.5"/>
    </g>
  </defs>
  <text x="406" y="436" text-anchor="start" font-family="inherit" font-size="40" font-weight="650" fill="var(--sk-navy)">Simulated records</text>
  <text x="935" y="436" text-anchor="middle" font-family="inherit" font-size="40" font-weight="650" fill="var(--sk-navy)">RMS in m/s²</text>
  <text x="1285" y="436" text-anchor="middle" font-family="inherit" font-size="40" font-weight="650" fill="var(--sk-navy)">K</text>
  <text x="1635" y="436" text-anchor="middle" font-family="inherit" font-size="40" font-weight="650" fill="var(--sk-navy)">Crest factor</text>
  <g transform="translate(0 33)">

  <!-- Subtle ground shadows under the left and right gantry pillars -->
  <ellipse cx="70" cy="686" rx="44" ry="7" fill="var(--sk-pale-strong)"/>
  <ellipse cx="1850" cy="686" rx="44" ry="7" fill="var(--sk-pale-strong)"/>

  <!-- Calm-zone axis / section labels (allowed labels only, >= 40 px) -->
  
  

  <!-- Left station gantry pillar -->
  <g id="motor-numbers-first-pillar-left">
    <rect x="52" y="404" width="36" height="278" rx="6" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="4" stroke-linejoin="round"/>
    <rect x="64" y="410" width="12" height="266" fill="var(--sk-pale)" stroke="var(--sk-blue-line)" stroke-width="2"/>
    <!-- Top cap and base footplate -->
    <rect x="44" y="398" width="52" height="12" rx="4" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="3.5"/>
    <rect x="40" y="676" width="60" height="10" rx="4" fill="var(--sk-blue-deep)" stroke="var(--sk-navy)" stroke-width="3.5"/>
    <!-- Mounting brackets to the three rows -->
    <rect x="88" y="446" width="20" height="24" rx="3" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="3"/>
    <rect x="88" y="536" width="20" height="24" rx="3" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="3"/>
    <rect x="88" y="626" width="20" height="24" rx="3" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="3"/>
    <!-- Rivets -->
    <circle cx="70" cy="426" r="3.5" fill="var(--sk-navy)"/>
    <circle cx="70" cy="458" r="3.5" fill="var(--sk-navy)"/>
    <circle cx="70" cy="548" r="3.5" fill="var(--sk-navy)"/>
    <circle cx="70" cy="638" r="3.5" fill="var(--sk-navy)"/>
    <circle cx="70" cy="664" r="3.5" fill="var(--sk-navy)"/>
    <!-- Signal conduit cable along outer left side -->
    <path d="M52 458 C34 458 34 548 52 548 C34 548 34 638 52 638" fill="none" stroke="var(--sk-blue-line)" stroke-width="3.5" stroke-linecap="round"/>
  </g>

  <!-- Right station gantry pillar -->
  <g id="motor-numbers-first-pillar-right">
    <rect x="1832" y="404" width="36" height="278" rx="6" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="4" stroke-linejoin="round"/>
    <rect x="1844" y="410" width="12" height="266" fill="var(--sk-pale)" stroke="var(--sk-blue-line)" stroke-width="2"/>
    <!-- Top cap and base footplate -->
    <rect x="1824" y="398" width="52" height="12" rx="4" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="3.5"/>
    <rect x="1820" y="676" width="60" height="10" rx="4" fill="var(--sk-blue-deep)" stroke="var(--sk-navy)" stroke-width="3.5"/>
    <!-- Roller housings connecting pillar to the three waveform tracks -->
    <rect x="1800" y="440" width="32" height="36" rx="4" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="3"/>
    <rect x="1800" y="530" width="32" height="36" rx="4" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="3"/>
    <rect x="1800" y="620" width="32" height="36" rx="4" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="3"/>
    <!-- Rivets -->
    <circle cx="1850" cy="426" r="3.5" fill="var(--sk-navy)"/>
    <circle cx="1850" cy="458" r="3.5" fill="var(--sk-navy)"/>
    <circle cx="1850" cy="548" r="3.5" fill="var(--sk-navy)"/>
    <circle cx="1850" cy="638" r="3.5" fill="var(--sk-navy)"/>
    <circle cx="1850" cy="664" r="3.5" fill="var(--sk-navy)"/>
  </g>

  <!-- Vertical column alignment struts tying the 3 split-flap columns together -->
  <g id="motor-numbers-first-column-struts" stroke="var(--sk-navy)" stroke-width="4">
    <line x1="858" y1="494" x2="858" y2="512"/>
    <line x1="1012" y1="494" x2="1012" y2="512"/>
    <line x1="858" y1="584" x2="858" y2="602"/>
    <line x1="1012" y1="584" x2="1012" y2="602"/>

    <line x1="1208" y1="494" x2="1208" y2="512"/>
    <line x1="1362" y1="494" x2="1362" y2="512"/>
    <line x1="1208" y1="584" x2="1208" y2="602"/>
    <line x1="1362" y1="584" x2="1362" y2="602"/>

    <line x1="1558" y1="494" x2="1558" y2="512"/>
    <line x1="1712" y1="494" x2="1712" y2="512"/>
    <line x1="1558" y1="584" x2="1558" y2="602"/>
    <line x1="1712" y1="584" x2="1712" y2="602"/>
  </g>

  <!-- ==================== ROW 1: HEALTHY (cy = 458) ==================== -->
  <g id="motor-numbers-first-row-1">
    <!-- Background recessed waveform window (trains in the mist) -->
    <rect x="406" y="420" width="1394" height="76" rx="6" fill="var(--sk-pale)" stroke="var(--sk-blue-line)" stroke-width="3.5"/>
    <!-- Flat pale mist bands -->
    <rect x="408" y="422" width="1390" height="16" fill="var(--sk-card)" opacity="0.55"/>
    <rect x="408" y="478" width="1390" height="16" fill="var(--sk-pale-strong)" opacity="0.55"/>
    <!-- Script-built vertical grid lines -->
    <g id="motor-numbers-first-r1-grid"></g>
    <!-- Zero line -->
    <line x1="406" y1="458" x2="1800" y2="458" stroke="var(--sk-pale-border)" stroke-width="2.5"/>
    <!-- Y-axis zero tick mark and 40 px label (>20 px air from waveform) -->
    <line x1="396" y1="458" x2="406" y2="458" stroke="var(--sk-navy)" stroke-width="3.5" stroke-linecap="round"/>
    <text x="384" y="472" text-anchor="end" font-family="inherit" font-size="40" font-weight="650" fill="var(--sk-navy)">0</text>
    <!-- Pale running waveform (Signals.healthy) -->
    <g clip-path="url(#motor-numbers-first-clip-1)">
      <path id="motor-numbers-first-trace-1" d="" fill="none" stroke="var(--sk-blue-deep)" stroke-width="2.5" stroke-linejoin="round" opacity="0.78"/>
    </g>
    <!-- Full-frame sampling bracket & feed rail -->
    <path id="motor-numbers-first-r1-bracket" d="M416 488 V496 H1790 V488" fill="none" stroke="var(--sk-blue-line)" stroke-width="3" stroke-linecap="round" stroke-linejoin="round"/>
    <!-- Travelling feed pulses into the three readout positions -->
    <circle id="motor-numbers-first-r1-pulse-1" cx="416" cy="496" r="5" fill="var(--sk-blue-mid)" opacity="0"/>
    <circle id="motor-numbers-first-r1-pulse-2" cx="416" cy="496" r="5" fill="var(--sk-blue-mid)" opacity="0"/>
    <circle id="motor-numbers-first-r1-pulse-3" cx="416" cy="496" r="5" fill="var(--sk-blue-mid)" opacity="0"/>

    <!-- Left destination name plate -->
    <g transform="translate(0 458)">
      <use href="#motor-numbers-first-name-plate"/>
      <circle id="motor-numbers-first-r1-lamp" cx="120" cy="0" r="5.5" fill="var(--sk-pale-border)" stroke="var(--sk-navy)" stroke-width="2"/>
      <text x="136" y="14" font-family="inherit" font-size="40" font-weight="650" fill="var(--sk-navy)">Healthy</text>
    </g>

    <!-- Rotating recorder feed roller -->
    <g transform="translate(1816 458)">
      <g id="motor-numbers-first-r1-roller">
        <use href="#motor-numbers-first-roller-wheel"/>
      </g>
    </g>

    <!-- Foreground Split-Flap Readout 1: RMS -->
    <g id="motor-numbers-first-r1-c1" transform="translate(935 458)">
      <use href="#motor-numbers-first-flap-shell"/>
      <text id="motor-numbers-first-r1-c1-val" x="0" y="20" text-anchor="middle" font-family="inherit" font-size="56" font-weight="650" fill="var(--sk-navy)">–</text>
      <rect id="motor-numbers-first-r1-c1-leaf" x="-97" y="-29" width="194" height="28" rx="4" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="2" opacity="0"/>
      <rect id="motor-numbers-first-r1-c1-hi" x="-109" y="-40" width="218" height="80" rx="11" fill="none" stroke="var(--sk-accent)" stroke-width="5" opacity="0"/>
    </g>

    <!-- Foreground Split-Flap Readout 2: K -->
    <g id="motor-numbers-first-r1-c2" transform="translate(1285 458)">
      <use href="#motor-numbers-first-flap-shell"/>
      <text id="motor-numbers-first-r1-c2-val" x="0" y="20" text-anchor="middle" font-family="inherit" font-size="56" font-weight="650" fill="var(--sk-navy)">–</text>
      <rect id="motor-numbers-first-r1-c2-leaf" x="-97" y="-29" width="194" height="28" rx="4" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="2" opacity="0"/>
      <rect id="motor-numbers-first-r1-c2-hi" x="-109" y="-40" width="218" height="80" rx="11" fill="none" stroke="var(--sk-accent)" stroke-width="5" opacity="0"/>
    </g>

    <!-- Foreground Split-Flap Readout 3: Crest factor -->
    <g id="motor-numbers-first-r1-c3" transform="translate(1635 458)">
      <use href="#motor-numbers-first-flap-shell"/>
      <text id="motor-numbers-first-r1-c3-val" x="0" y="20" text-anchor="middle" font-family="inherit" font-size="56" font-weight="650" fill="var(--sk-navy)">–</text>
      <rect id="motor-numbers-first-r1-c3-leaf" x="-97" y="-29" width="194" height="28" rx="4" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="2" opacity="0"/>
      <rect id="motor-numbers-first-r1-c3-hi" x="-109" y="-40" width="218" height="80" rx="11" fill="none" stroke="var(--sk-accent)" stroke-width="5" opacity="0"/>
    </g>
  </g>

  <!-- ==================== ROW 2: EARLY FAULT (cy = 548) ==================== -->
  <g id="motor-numbers-first-row-2">
    <rect x="406" y="510" width="1394" height="76" rx="6" fill="var(--sk-pale)" stroke="var(--sk-blue-line)" stroke-width="3.5"/>
    <rect x="408" y="512" width="1390" height="16" fill="var(--sk-card)" opacity="0.55"/>
    <rect x="408" y="568" width="1390" height="16" fill="var(--sk-pale-strong)" opacity="0.55"/>
    <g id="motor-numbers-first-r2-grid"></g>
    <line x1="406" y1="548" x2="1800" y2="548" stroke="var(--sk-pale-border)" stroke-width="2.5"/>
    <line x1="396" y1="548" x2="406" y2="548" stroke="var(--sk-navy)" stroke-width="3.5" stroke-linecap="round"/>
    <text x="384" y="562" text-anchor="end" font-family="inherit" font-size="40" font-weight="650" fill="var(--sk-navy)">0</text>
    <!-- Pale running waveform (Signals.early) -->
    <g clip-path="url(#motor-numbers-first-clip-2)">
      <path id="motor-numbers-first-trace-2" d="" fill="none" stroke="var(--sk-blue-deep)" stroke-width="2.5" stroke-linejoin="round" opacity="0.78"/>
    </g>
    <path id="motor-numbers-first-r2-bracket" d="M416 578 V586 H1790 V578" fill="none" stroke="var(--sk-blue-line)" stroke-width="3" stroke-linecap="round" stroke-linejoin="round"/>
    <circle id="motor-numbers-first-r2-pulse-1" cx="416" cy="586" r="5" fill="var(--sk-blue-mid)" opacity="0"/>
    <circle id="motor-numbers-first-r2-pulse-2" cx="416" cy="586" r="5" fill="var(--sk-blue-mid)" opacity="0"/>
    <circle id="motor-numbers-first-r2-pulse-3" cx="416" cy="586" r="5" fill="var(--sk-blue-mid)" opacity="0"/>

    <g transform="translate(0 548)">
      <use href="#motor-numbers-first-name-plate"/>
      <circle id="motor-numbers-first-r2-lamp" cx="120" cy="0" r="5.5" fill="var(--sk-pale-border)" stroke="var(--sk-navy)" stroke-width="2"/>
      <text x="134" y="14" font-family="inherit" font-size="40" font-weight="650" fill="var(--sk-navy)">Early fault</text>
    </g>

    <g transform="translate(1816 548)">
      <g id="motor-numbers-first-r2-roller">
        <use href="#motor-numbers-first-roller-wheel"/>
      </g>
    </g>

    <!-- Foreground Split-Flap Readout 1: RMS -->
    <g id="motor-numbers-first-r2-c1" transform="translate(935 548)">
      <use href="#motor-numbers-first-flap-shell"/>
      <text id="motor-numbers-first-r2-c1-val" x="0" y="20" text-anchor="middle" font-family="inherit" font-size="56" font-weight="650" fill="var(--sk-navy)">–</text>
      <rect id="motor-numbers-first-r2-c1-leaf" x="-97" y="-29" width="194" height="28" rx="4" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="2" opacity="0"/>
      <rect id="motor-numbers-first-r2-c1-hi" x="-109" y="-40" width="218" height="80" rx="11" fill="none" stroke="var(--sk-accent)" stroke-width="5" opacity="0"/>
    </g>

    <!-- Foreground Split-Flap Readout 2: K -->
    <g id="motor-numbers-first-r2-c2" transform="translate(1285 548)">
      <use href="#motor-numbers-first-flap-shell"/>
      <text id="motor-numbers-first-r2-c2-val" x="0" y="20" text-anchor="middle" font-family="inherit" font-size="56" font-weight="650" fill="var(--sk-navy)">–</text>
      <rect id="motor-numbers-first-r2-c2-leaf" x="-97" y="-29" width="194" height="28" rx="4" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="2" opacity="0"/>
      <rect id="motor-numbers-first-r2-c2-hi" x="-109" y="-40" width="218" height="80" rx="11" fill="none" stroke="var(--sk-accent)" stroke-width="5" opacity="0"/>
    </g>

    <!-- Foreground Split-Flap Readout 3: Crest factor -->
    <g id="motor-numbers-first-r2-c3" transform="translate(1635 548)">
      <use href="#motor-numbers-first-flap-shell"/>
      <text id="motor-numbers-first-r2-c3-val" x="0" y="20" text-anchor="middle" font-family="inherit" font-size="56" font-weight="650" fill="var(--sk-navy)">–</text>
      <rect id="motor-numbers-first-r2-c3-leaf" x="-97" y="-29" width="194" height="28" rx="4" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="2" opacity="0"/>
      <rect id="motor-numbers-first-r2-c3-hi" x="-109" y="-40" width="218" height="80" rx="11" fill="none" stroke="var(--sk-accent)" stroke-width="5" opacity="0"/>
    </g>
  </g>

  <!-- ==================== ROW 3: CLIPPED (cy = 638) ==================== -->
  <g id="motor-numbers-first-row-3">
    <rect x="406" y="600" width="1394" height="76" rx="6" fill="var(--sk-pale)" stroke="var(--sk-blue-line)" stroke-width="3.5"/>
    <rect x="408" y="602" width="1390" height="16" fill="var(--sk-card)" opacity="0.55"/>
    <rect x="408" y="658" width="1390" height="16" fill="var(--sk-pale-strong)" opacity="0.55"/>
    <g id="motor-numbers-first-r3-grid"></g>
    <line x1="406" y1="638" x2="1800" y2="638" stroke="var(--sk-pale-border)" stroke-width="2.5"/>
    <line x1="396" y1="638" x2="406" y2="638" stroke="var(--sk-navy)" stroke-width="3.5" stroke-linecap="round"/>
    <text x="384" y="652" text-anchor="end" font-family="inherit" font-size="40" font-weight="650" fill="var(--sk-navy)">0</text>
    <!-- Pale running waveform (Signals.clipped) -->
    <g clip-path="url(#motor-numbers-first-clip-3)">
      <path id="motor-numbers-first-trace-3" d="" fill="none" stroke="var(--sk-blue-deep)" stroke-width="2.5" stroke-linejoin="round" opacity="0.78"/>
    </g>
    <path id="motor-numbers-first-r3-bracket" d="M416 668 V676 H1790 V668" fill="none" stroke="var(--sk-blue-line)" stroke-width="3" stroke-linecap="round" stroke-linejoin="round"/>
    <circle id="motor-numbers-first-r3-pulse-1" cx="416" cy="676" r="5" fill="var(--sk-accent)" opacity="0"/>
    <circle id="motor-numbers-first-r3-pulse-2" cx="416" cy="676" r="5" fill="var(--sk-accent)" opacity="0"/>
    <circle id="motor-numbers-first-r3-pulse-3" cx="416" cy="676" r="5" fill="var(--sk-accent)" opacity="0"/>

    <g transform="translate(0 638)">
      <use href="#motor-numbers-first-name-plate"/>
      <circle id="motor-numbers-first-r3-lamp" cx="120" cy="0" r="5.5" fill="var(--sk-pale-border)" stroke="var(--sk-navy)" stroke-width="2"/>
      <text x="136" y="14" font-family="inherit" font-size="40" font-weight="650" fill="var(--sk-navy)">Clipped</text>
    </g>

    <g transform="translate(1816 638)">
      <g id="motor-numbers-first-r3-roller">
        <use href="#motor-numbers-first-roller-wheel"/>
      </g>
    </g>

    <!-- Foreground Split-Flap Readout 1: RMS -->
    <g id="motor-numbers-first-r3-c1" transform="translate(935 638)">
      <use href="#motor-numbers-first-flap-shell"/>
      <text id="motor-numbers-first-r3-c1-val" x="0" y="20" text-anchor="middle" font-family="inherit" font-size="56" font-weight="650" fill="var(--sk-navy)">–</text>
      <rect id="motor-numbers-first-r3-c1-leaf" x="-97" y="-29" width="194" height="28" rx="4" fill="var(--sk-accent-soft)" stroke="var(--sk-navy)" stroke-width="2" opacity="0"/>
      <rect id="motor-numbers-first-r3-c1-hi" x="-109" y="-40" width="218" height="80" rx="11" fill="none" stroke="var(--sk-accent)" stroke-width="5" opacity="0"/>
    </g>

    <!-- Foreground Split-Flap Readout 2: K -->
    <g id="motor-numbers-first-r3-c2" transform="translate(1285 638)">
      <use href="#motor-numbers-first-flap-shell"/>
      <text id="motor-numbers-first-r3-c2-val" x="0" y="20" text-anchor="middle" font-family="inherit" font-size="56" font-weight="650" fill="var(--sk-navy)">–</text>
      <rect id="motor-numbers-first-r3-c2-leaf" x="-97" y="-29" width="194" height="28" rx="4" fill="var(--sk-accent-soft)" stroke="var(--sk-navy)" stroke-width="2" opacity="0"/>
      <rect id="motor-numbers-first-r3-c2-hi" x="-109" y="-40" width="218" height="80" rx="11" fill="none" stroke="var(--sk-accent)" stroke-width="5" opacity="0"/>
    </g>

    <!-- Foreground Split-Flap Readout 3: Crest factor -->
    <g id="motor-numbers-first-r3-c3" transform="translate(1635 638)">
      <use href="#motor-numbers-first-flap-shell"/>
      <text id="motor-numbers-first-r3-c3-val" x="0" y="20" text-anchor="middle" font-family="inherit" font-size="56" font-weight="650" fill="var(--sk-navy)">–</text>
      <rect id="motor-numbers-first-r3-c3-leaf" x="-97" y="-29" width="194" height="28" rx="4" fill="var(--sk-accent-soft)" stroke="var(--sk-navy)" stroke-width="2" opacity="0"/>
      <rect id="motor-numbers-first-r3-c3-hi" x="-109" y="-40" width="218" height="80" rx="11" fill="none" stroke="var(--sk-accent)" stroke-width="5" opacity="0"/>
    </g>
  </g>

  <!-- Named empty group for any script-built dynamic markers -->
  <g id="motor-numbers-first-dynamic"></g>
  </g>
</svg>
`;
