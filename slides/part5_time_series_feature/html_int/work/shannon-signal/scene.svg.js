const ART = `<svg id="shannon-signal-svg" viewBox="0 236 1920 628" width="1920" height="628" xmlns="http://www.w3.org/2000/svg">
  <defs>
    <clipPath id="shannon-signal-cabinet-clip">
      <rect x="582" y="308" width="348" height="428" rx="6"/>
    </clipPath>
  </defs>

  <g transform="matrix(1 0 0 0.95 42 43)">
  <!-- Ground shadow and amplitude bin bands -->
  <g id="shannon-signal-bg">
    <ellipse cx="756" cy="754" rx="194" ry="10" fill="var(--sk-pale-strong)"/>
    <!-- Subtle horizontal bin bands extending from plot into cabinet -->
    <rect x="200" y="306" width="380" height="72" fill="var(--sk-pale)"/>
    <rect x="200" y="378" width="380" height="90" fill="var(--sk-card)"/>
    <rect x="200" y="468" width="380" height="144" fill="var(--sk-pale)"/>
    <rect x="200" y="612" width="380" height="126" fill="var(--sk-card)"/>
    <!-- Accent highlight for zero bin when tokens drop in Step 2 -->
    <rect id="shannon-signal-zero-band-hl" x="200" y="468" width="380" height="144" fill="var(--sk-accent-soft)" opacity="0"/>
  </g>

  <!-- Axes, zero line, bin-edge rails, and labels -->
  <g id="shannon-signal-axes">
    <!-- Top labels -->
    <text x="70" y="278" font-family="inherit" font-size="43" font-weight="650" fill="var(--sk-navy)">Amplitude bin (m/s²)</text>
    <text x="756" y="278" text-anchor="middle" font-family="inherit" font-size="43" font-weight="650" fill="var(--sk-navy)">Sample count</text>

    <!-- Plot top and bottom border guides -->
    <line x1="200" y1="306" x2="580" y2="306" stroke="var(--sk-pale-border)" stroke-width="2.5" stroke-linecap="round"/>
    <line x1="200" y1="738" x2="580" y2="738" stroke="var(--sk-pale-border)" stroke-width="2.5" stroke-linecap="round"/>

    <!-- Zero reference line (v = 0, y = 540) -->
    <line id="shannon-signal-zero-line" x1="200" y1="540" x2="580" y2="540" stroke="var(--sk-navy)" stroke-width="3" stroke-dasharray="10 8" stroke-linecap="round"/>

    <!-- Three horizontal bin-edge rails continuing into the cabinet shelves -->
    <line id="shannon-signal-rail-top" x1="200" y1="378" x2="580" y2="378" stroke="var(--sk-blue-line)" stroke-width="3.5" stroke-linecap="round"/>
    <line id="shannon-signal-rail-mid" x1="200" y1="468" x2="580" y2="468" stroke="var(--sk-blue-line)" stroke-width="3.5" stroke-linecap="round"/>
    <line id="shannon-signal-rail-bot" x1="200" y1="612" x2="580" y2="612" stroke="var(--sk-blue-line)" stroke-width="3.5" stroke-linecap="round"/>

    <!-- Y-axis spine -->
    <line x1="200" y1="306" x2="200" y2="738" stroke="var(--sk-navy)" stroke-width="4.5" stroke-linecap="round"/>

    <!-- Y-axis ticks (v = 5, 4.5, 2, 0, -2, -5) -->
    <line x1="190" y1="360" x2="200" y2="360" stroke="var(--sk-pale-border)" stroke-width="3" stroke-linecap="round"/>
    <line x1="188" y1="378" x2="200" y2="378" stroke="var(--sk-blue-line)" stroke-width="4" stroke-linecap="round"/>
    <line x1="188" y1="468" x2="200" y2="468" stroke="var(--sk-blue-line)" stroke-width="4" stroke-linecap="round"/>
    <line x1="188" y1="540" x2="200" y2="540" stroke="var(--sk-navy)" stroke-width="4" stroke-linecap="round"/>
    <line x1="188" y1="612" x2="200" y2="612" stroke="var(--sk-blue-line)" stroke-width="4" stroke-linecap="round"/>
    <line x1="188" y1="720" x2="200" y2="720" stroke="var(--sk-navy)" stroke-width="4" stroke-linecap="round"/>

    <!-- Y-axis tick numbers (40 px, >= 20 px air from axis) -->
    <text x="178" y="392" text-anchor="end" font-family="inherit" font-size="43" font-weight="650" fill="var(--sk-navy)">4.5</text>
    <text x="178" y="482" text-anchor="end" font-family="inherit" font-size="43" font-weight="650" fill="var(--sk-navy)">2</text>
    <text x="178" y="554" text-anchor="end" font-family="inherit" font-size="43" font-weight="650" fill="var(--sk-navy)">0</text>
    <text x="178" y="626" text-anchor="end" font-family="inherit" font-size="43" font-weight="650" fill="var(--sk-navy)">−2</text>
    <text x="178" y="734" text-anchor="end" font-family="inherit" font-size="43" font-weight="650" fill="var(--sk-navy)">−5</text>
  </g>

  <!-- Beat scanner playhead -->
  <g id="shannon-signal-scanner" opacity="0" transform="translate(232 0)">
    <line x1="0" y1="308" x2="0" y2="736" stroke="var(--sk-accent)" stroke-width="3" stroke-dasharray="6 6" stroke-linecap="round"/>
    <polygon points="-9,296 9,296 0,308" fill="var(--sk-accent)" stroke="var(--sk-navy)" stroke-width="2" stroke-linejoin="round"/>
  </g>

  <!-- Script-built ghost markers and vertical shift arrows for Step 2 -->
  <g id="shannon-signal-ghosts"></g>

  <!-- Script-built 8 stems and sample heads -->
  <g id="shannon-signal-stems"></g>

  <!-- Four-drawer sorting cabinet -->
  <g id="shannon-signal-cabinet">
    <!-- Cabinet feet -->
    <rect x="602" y="736" width="38" height="16" rx="4" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="3.5" stroke-linejoin="round"/>
    <rect x="872" y="736" width="38" height="16" rx="4" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="3.5" stroke-linejoin="round"/>

    <!-- Cabinet outer body -->
    <rect x="580" y="306" width="352" height="432" rx="10" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="4.5" stroke-linejoin="round"/>

    <!-- Right-side cabinet trim panel (flat second tone) -->
    <rect x="908" y="308" width="22" height="428" rx="4" fill="var(--sk-pale-border)"/>

    <!-- Top cornice cap with bolts -->
    <rect x="572" y="298" width="368" height="12" rx="5" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="3.5" stroke-linejoin="round"/>
    <circle cx="592" cy="304" r="2.5" fill="var(--sk-card)"/>
    <circle cx="920" cy="304" r="2.5" fill="var(--sk-card)"/>

    <!-- Drawer 3 (top: v >= 4.5, y 313..373) -->
    <g id="shannon-signal-drawer-3">
      <rect x="586" y="313" width="318" height="60" rx="5" fill="var(--sk-card)" stroke="var(--sk-pale-border)" stroke-width="2.5"/>
      <rect id="shannon-signal-drawer-hl-3" x="586" y="313" width="318" height="60" rx="5" fill="var(--sk-accent-soft)" opacity="0"/>
      <line x1="919" y1="331" x2="919" y2="355" stroke="var(--sk-navy)" stroke-width="4" stroke-linecap="round"/>
    </g>

    <!-- Drawer 2 (2 <= v < 4.5, y 383..463) -->
    <g id="shannon-signal-drawer-2">
      <rect x="586" y="383" width="318" height="80" rx="5" fill="var(--sk-card)" stroke="var(--sk-pale-border)" stroke-width="2.5"/>
      <rect id="shannon-signal-drawer-hl-2" x="586" y="383" width="318" height="80" rx="5" fill="var(--sk-accent-soft)" opacity="0"/>
      <line x1="919" y1="409" x2="919" y2="437" stroke="var(--sk-navy)" stroke-width="4" stroke-linecap="round"/>
    </g>

    <!-- Drawer 1 (zero bin: -2 <= v < 2, y 473..607) -->
    <g id="shannon-signal-drawer-1">
      <rect x="586" y="473" width="318" height="134" rx="5" fill="var(--sk-card)" stroke="var(--sk-pale-border)" stroke-width="2.5"/>
      <rect id="shannon-signal-drawer-hl-1" x="586" y="473" width="318" height="134" rx="5" fill="var(--sk-accent-soft)" opacity="0"/>
      <line x1="590" y1="540" x2="900" y2="540" stroke="var(--sk-pale-border)" stroke-width="2" stroke-dasharray="8 8"/>
      <line x1="919" y1="522" x2="919" y2="558" stroke="var(--sk-navy)" stroke-width="4" stroke-linecap="round"/>
    </g>

    <!-- Drawer 0 (bottom: v < -2, y 617..731) -->
    <g id="shannon-signal-drawer-0">
      <rect x="586" y="617" width="318" height="114" rx="5" fill="var(--sk-card)" stroke="var(--sk-pale-border)" stroke-width="2.5"/>
      <rect id="shannon-signal-drawer-hl-0" x="586" y="617" width="318" height="114" rx="5" fill="var(--sk-accent-soft)" opacity="0"/>
      <line x1="919" y1="658" x2="919" y2="690" stroke="var(--sk-navy)" stroke-width="4" stroke-linecap="round"/>
    </g>

    <!-- Three solid shelves aligned exactly to y = 378, 468, 612 -->
    <rect x="576" y="373" width="356" height="10" rx="3" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="3" stroke-linejoin="round"/>
    <rect x="576" y="463" width="356" height="10" rx="3" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="3" stroke-linejoin="round"/>
    <rect x="576" y="607" width="356" height="10" rx="3" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="3" stroke-linejoin="round"/>

    <!-- Left-edge intake mouth guides -->
    <line x1="580" y1="313" x2="580" y2="373" stroke="var(--sk-card)" stroke-width="5"/>
    <line x1="580" y1="383" x2="580" y2="463" stroke="var(--sk-card)" stroke-width="5"/>
    <line x1="580" y1="473" x2="580" y2="607" stroke="var(--sk-card)" stroke-width="5"/>
    <line x1="580" y1="617" x2="580" y2="731" stroke="var(--sk-card)" stroke-width="5"/>

    <!-- Script-built drawer tiles -->
    <g id="shannon-signal-tiles" clip-path="url(#shannon-signal-cabinet-clip)"></g>

    <!-- Outer cabinet right/top/bottom crisp re-stroke -->
    <path d="M580 310 H922 A10 10 0 0 1 932 320 V728 A10 10 0 0 1 922 738 H580" fill="none" stroke="var(--sk-navy)" stroke-width="4.5" stroke-linecap="round" stroke-linejoin="round"/>
  </g>

  <!-- Script-built sliding sample tokens traveling horizontally into drawers -->
  <g id="shannon-signal-flyers"></g>

  <!-- Drawer counts and trailing bracket feeding the entropy readout -->
  <g id="shannon-signal-readout-side">
    <text id="shannon-signal-count-3" x="962" y="362" font-family="inherit" font-size="56" font-weight="650" fill="var(--sk-navy)">–</text>
    <text id="shannon-signal-count-2" x="962" y="442" font-family="inherit" font-size="56" font-weight="650" fill="var(--sk-navy)">–</text>
    <text id="shannon-signal-count-1" x="962" y="559" font-family="inherit" font-size="56" font-weight="650" fill="var(--sk-navy)">–</text>
    <text id="shannon-signal-count-0" x="962" y="692" font-family="inherit" font-size="56" font-weight="650" fill="var(--sk-navy)">–</text>

    <!-- Trailing bracket collecting all four drawer counts -->
    <g id="shannon-signal-bracket">
      <path d="M1006 343 H1024 V796 A10 10 0 0 1 1014 806 H992" fill="none" stroke="var(--sk-blue-line)" stroke-width="4" stroke-linecap="round" stroke-linejoin="round"/>
      <line x1="1006" y1="423" x2="1024" y2="423" stroke="var(--sk-blue-line)" stroke-width="3.5" stroke-linecap="round"/>
      <line x1="1006" y1="540" x2="1024" y2="540" stroke="var(--sk-blue-line)" stroke-width="3.5" stroke-linecap="round"/>
      <line x1="1006" y1="674" x2="1024" y2="674" stroke="var(--sk-blue-line)" stroke-width="3.5" stroke-linecap="round"/>
      <polygon points="1000,799 988,806 1000,813" fill="var(--sk-blue-line)"/>
    </g>

    <!-- Moving pulse dot on bracket when entropy updates -->
    <circle id="shannon-signal-bracket-pulse" cx="1024" cy="343" r="7" fill="var(--sk-accent)" stroke="var(--sk-navy)" stroke-width="2.5" opacity="0"/>
  </g>

  <!-- Entropy readout instrument plate below the cabinet -->
  <g id="shannon-signal-entropy-box">
    <rect x="580" y="766" width="408" height="78" rx="12" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="4" stroke-linejoin="round"/>
    <circle cx="592" cy="778" r="3" fill="var(--sk-pale-border)"/>
    <circle cx="976" cy="778" r="3" fill="var(--sk-pale-border)"/>
    <circle cx="592" cy="832" r="3" fill="var(--sk-pale-border)"/>
    <circle cx="976" cy="832" r="3" fill="var(--sk-pale-border)"/>

    <!-- Mini live bar gauge inside readout plate (0 to 2 bit) -->
    <rect x="602" y="830" width="364" height="7" rx="3.5" fill="var(--sk-pale-strong)"/>
    <rect id="shannon-signal-entropy-bar" x="602" y="830" width="0" height="7" rx="3.5" fill="var(--sk-blue-mid)"/>

    <text x="596" y="814" font-family="inherit" font-size="43" font-weight="650" fill="var(--sk-navy)">Entropy bit</text>
    <text id="shannon-signal-entropy-val" x="968" y="818" text-anchor="end" font-family="inherit" font-size="55" font-weight="650" fill="var(--sk-navy)">–</text>
  </g>
  </g>
</svg>`;
