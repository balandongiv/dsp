const ART = `<svg id="shannon-definition-svg" viewBox="0 236 1920 628" width="1920" height="628" xmlns="http://www.w3.org/2000/svg">
  <defs>
    <!-- Clip path for interior of a 190x300 glass cup (used if needed for level fills) -->
    <clipPath id="shannon-definition-cup-clip-0">
      <rect x="256" y="492" width="178" height="280" rx="6"/>
    </clipPath>
    <clipPath id="shannon-definition-cup-clip-1">
      <rect x="486" y="492" width="178" height="280" rx="6"/>
    </clipPath>
    <clipPath id="shannon-definition-cup-clip-2">
      <rect x="716" y="492" width="178" height="280" rx="6"/>
    </clipPath>
    <clipPath id="shannon-definition-cup-clip-3">
      <rect x="946" y="492" width="178" height="280" rx="6"/>
    </clipPath>

    <!-- Reusable detailed glass cup (190 px wide, 300 px tall: y 0..300, inner floor at y 286) -->
    <g id="shannon-definition-glass-cup">
      <!-- Glass body fill -->
      <path d="M4 10 L4 282 Q4 298 20 298 L170 298 Q186 298 186 282 L186 10 Z" fill="var(--sk-card)"/>
      <!-- Flat second tone: left inner glass highlight band -->
      <path d="M12 14 L12 278 Q12 284 18 284 L32 284 L32 14 Z" fill="var(--sk-pale)"/>
      <!-- Thick glass base -->
      <path d="M4 286 L186 286 L186 282 Q186 298 170 298 L20 298 Q4 298 4 282 Z" fill="var(--sk-pale-strong)"/>
      <rect x="6" y="284" width="178" height="12" rx="4" fill="var(--sk-pale-strong)"/>
      <!-- Etched graduation marks on right wall (units 1..8, 32 px each from inner floor y=286) -->
      <g stroke="var(--sk-pale-border)" stroke-width="2.5" stroke-linecap="round">
        <line x1="168" y1="254" x2="182" y2="254"/>
        <line x1="160" y1="222" x2="182" y2="222"/>
        <line x1="168" y1="190" x2="182" y2="190"/>
        <line x1="160" y1="158" x2="182" y2="158"/>
        <line x1="168" y1="126" x2="182" y2="126"/>
        <line x1="160" y1="94" x2="182" y2="94"/>
        <line x1="168" y1="62" x2="182" y2="62"/>
        <line x1="160" y1="30" x2="182" y2="30"/>
      </g>
      <!-- Inner floor line -->
      <line x1="6" y1="286" x2="184" y2="286" stroke="var(--sk-blue-line)" stroke-width="2.5"/>
      <!-- Main glass outline -->
      <path d="M4 10 L4 282 Q4 298 20 298 L170 298 Q186 298 186 282 L186 10" fill="none" stroke="var(--sk-navy)" stroke-width="4.5" stroke-linejoin="round"/>
      <!-- Rolled top glass rim -->
      <rect x="-2" y="0" width="194" height="12" rx="6" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="4"/>
      <!-- Shelf seating clamps (left and right bolted brackets) -->
      <path d="M-4 286 L10 286 L10 300 L-4 300 Z" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="3" stroke-linejoin="round"/>
      <path d="M180 286 L194 286 L194 300 L180 300 Z" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="3" stroke-linejoin="round"/>
      <circle cx="3" cy="293" r="2.5" fill="var(--sk-card)"/>
      <circle cx="187" cy="293" r="2.5" fill="var(--sk-card)"/>
    </g>

    <!-- Reusable miniature glass cup for result comparison (34 px wide, 58 px tall) -->
    <g id="shannon-definition-mini-cup">
      <rect x="0" y="3" width="34" height="55" rx="4" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="3"/>
      <rect x="-2" y="0" width="38" height="5" rx="2.5" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="2.5"/>
    </g>
  </defs>
  <g transform="translate(10.8 84.6) scale(.9)">

  <!-- ==================== STATIC SCALE & ZERO LINE ==================== -->
  <g id="shannon-definition-scale-layer">
    <!-- Horizontal gridlines built by setup (levels 2, 4, 6, 8) -->
    <g id="shannon-definition-grid"></g>

    <!-- Zero line spanning scale and all four cups (y = 772) -->
    <line id="shannon-definition-zero-line" x1="216" y1="772" x2="1142" y2="772" stroke="var(--sk-blue-line)" stroke-width="3" stroke-linecap="round"/>

    <!-- Vertical scale axis (y = 516..772, exact 8 units x 32 px = 256 px) -->
    <line x1="216" y1="504" x2="216" y2="772" stroke="var(--sk-navy)" stroke-width="4" stroke-linecap="round"/>

    <!-- Ticks and tick numbers (0, 2, 4, 6, 8) built by setup -->
    <g id="shannon-definition-ticks"></g>

    <!-- Y-axis label -->
    <text x="146" y="644" transform="rotate(-90 146 644)" text-anchor="middle" font-family="inherit" font-size="45" font-weight="650" fill="var(--sk-navy)">Sample count</text>
  </g>

  <!-- ==================== OVERHEAD FEEDER RAIL & HOPPER ==================== -->
  <g id="shannon-definition-rail-layer" transform="translate(0 -38)">
    <!-- Support brackets at left and right ends -->
    <path d="M1116 428 L1138 428 L1138 446 L1124 446 Z" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="3" stroke-linejoin="round"/>
    <circle cx="1130" cy="437" r="2.5" fill="var(--sk-card)"/>

    <!-- Main overhead rail bar (y = 420..428, tokens sit on y = 420) -->
    <rect x="176" y="420" width="966" height="9" rx="4" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="3.5"/>
    <!-- Guide rail rivets -->
    <g fill="var(--sk-navy)">
      <circle cx="240" cy="424.5" r="2"/>
      <circle cx="460" cy="424.5" r="2"/>
      <circle cx="690" cy="424.5" r="2"/>
      <circle cx="920" cy="424.5" r="2"/>
      <circle cx="1110" cy="424.5" r="2"/>
    </g>

    <!-- Four hinged trapdoor diverter gates above each cup center -->
    <g id="shannon-definition-rail-gates">
      <g id="shannon-definition-gate-0" transform="translate(325 424)">
        <rect x="0" y="-4" width="40" height="8" rx="3" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="3"/>
        <circle cx="4" cy="0" r="3" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2"/>
      </g>
      <g id="shannon-definition-gate-1" transform="translate(555 424)">
        <rect x="0" y="-4" width="40" height="8" rx="3" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="3"/>
        <circle cx="4" cy="0" r="3" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2"/>
      </g>
      <g id="shannon-definition-gate-2" transform="translate(785 424)">
        <rect x="0" y="-4" width="40" height="8" rx="3" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="3"/>
        <circle cx="4" cy="0" r="3" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2"/>
      </g>
      <g id="shannon-definition-gate-3" transform="translate(1015 424)">
        <rect x="0" y="-4" width="40" height="8" rx="3" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="3"/>
        <circle cx="4" cy="0" r="3" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2"/>
      </g>
    </g>

    <!-- Left token dispenser / feeder nozzle -->
    <g id="shannon-definition-feeder">
      <path d="M124 388 L178 388 L194 402 L194 432 L124 432 Z" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="4" stroke-linejoin="round"/>
      <rect x="132" y="396" width="38" height="28" rx="5" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="2.5"/>
      <!-- Rotating feed wheel inside dispenser -->
      <g id="shannon-definition-hopper-wheel" transform="translate(151 410)">
        <circle cx="0" cy="0" r="10" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2.5"/>
        <line x1="-8" y1="0" x2="8" y2="0" stroke="var(--sk-navy)" stroke-width="2.5"/>
        <line x1="0" y1="-8" x2="0" y2="8" stroke="var(--sk-navy)" stroke-width="2.5"/>
        <circle cx="0" cy="0" r="3" fill="var(--sk-accent)"/>
      </g>
      <!-- Dispenser exit collar -->
      <rect x="190" y="396" width="10" height="36" rx="3" fill="var(--sk-blue-deep)" stroke="var(--sk-navy)" stroke-width="3"/>
    </g>
  </g>

  <!-- ==================== PROBABILITY LANE ==================== -->
  <g id="shannon-definition-prob-lane">
    <!-- Vertical riser stems from each cup rim (y=486) to lane centerline (y=440) -->
    <g stroke="var(--sk-pale-border)" stroke-width="3" stroke-linecap="round">
      <line x1="345" y1="484" x2="345" y2="440"/>
      <line x1="575" y1="484" x2="575" y2="440"/>
      <line x1="805" y1="484" x2="805" y2="440"/>
      <line x1="1035" y1="484" x2="1035" y2="440"/>
    </g>

    <!-- Main horizontal probability conduit (y=440) -->
    <line x1="345" y1="440" x2="1176" y2="440" stroke="var(--sk-pale-border)" stroke-width="4" stroke-linecap="round"/>

    <!-- Junction nodes above each cup -->
    <g fill="var(--sk-card)" stroke="var(--sk-blue-line)" stroke-width="3">
      <circle cx="345" cy="440" r="6"/>
      <circle cx="575" cy="440" r="6"/>
      <circle cx="805" cy="440" r="6"/>
      <circle cx="1035" cy="440" r="6"/>
    </g>

    <!-- Branching routing tracks into Result 1 (equal) and Result 2 (one bin) -->
    <path id="shannon-definition-branch-equal" d="M1176 440 C1192 440 1192 432 1206 432" fill="none" stroke="var(--sk-pale-border)" stroke-width="4" stroke-linecap="round"/>
    <path id="shannon-definition-branch-one" d="M1176 440 C1192 440 1192 524 1206 524" fill="none" stroke="var(--sk-pale-border)" stroke-width="4" stroke-linecap="round"/>
    <circle id="shannon-definition-branch-node" cx="1176" cy="440" r="6" fill="var(--sk-card)" stroke="var(--sk-blue-line)" stroke-width="3"/>

    <!-- Animated probability fraction badges built in setup -->
    <g id="shannon-definition-prob-tokens"></g>
  </g>

  <!-- ==================== BALANCE FULCRUM (STATIC BASE) ==================== -->
  <g id="shannon-definition-fulcrum-base">
    <!-- Ground shadow -->
    <ellipse cx="690" cy="846" rx="52" ry="6" fill="var(--sk-pale-strong)"/>
    <!-- Fulcrum pedestal (two-tone flat 2D) -->
    <polygon points="690,798 662,840 718,840" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="4" stroke-linejoin="round"/>
    <polygon points="690,798 690,840 718,840" fill="var(--sk-blue-deep)" stroke="var(--sk-navy)" stroke-width="3" stroke-linejoin="round"/>
    <!-- Base plate with bolts -->
    <rect x="650" y="838" width="80" height="8" rx="3" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="3.5"/>
    <circle cx="660" cy="842" r="2" fill="var(--sk-navy)"/>
    <circle cx="720" cy="842" r="2" fill="var(--sk-navy)"/>
  </g>

  <!-- ==================== BALANCE SHELF & FOUR CUPS (PIVOTS AT 690, 798) ==================== -->
  <g id="shannon-definition-shelf-group" transform="rotate(0 690 798)">
    <!-- Shelf beam (y = 786..798) -->
    <rect x="226" y="786" width="924" height="12" rx="5" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="4"/>
    <!-- Under-beam stiffening ribs -->
    <line x1="250" y1="792" x2="1126" y2="792" stroke="var(--sk-pale-border)" stroke-width="2"/>
    <!-- Center balance saddle & pointer -->
    <rect x="674" y="784" width="32" height="16" rx="4" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="3.5"/>
    <circle cx="690" cy="798" r="7" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="3.5"/>
    <circle cx="690" cy="798" r="2.5" fill="var(--sk-navy)"/>

    <!-- Four big glass cups (each 190 x 300 px, y = 486..786) -->
    <use id="shannon-definition-cup-0" href="#shannon-definition-glass-cup" x="250" y="486"/>
    <use id="shannon-definition-cup-1" href="#shannon-definition-glass-cup" x="480" y="486"/>
    <use id="shannon-definition-cup-2" href="#shannon-definition-glass-cup" x="710" y="486"/>
    <use id="shannon-definition-cup-3" href="#shannon-definition-glass-cup" x="940" y="486"/>

    <!-- Stacked tokens inside the cups (built in setup, move/tilt with shelf) -->
    <g id="shannon-definition-cup-tokens"></g>
  </g>

  <!-- Rolling & dropping tokens (built in setup, above cups so they drop cleanly in) -->
  <g id="shannon-definition-rolling-tokens"></g>

  <!-- ==================== BIN LABELS BELOW SHELF ==================== -->
  <g id="shannon-definition-bin-labels" font-family="inherit" font-size="45" font-weight="650" fill="var(--sk-navy)">
    <text x="210" y="846" text-anchor="end">Bin</text>
    <text x="345" y="846" text-anchor="middle">1</text>
    <text x="575" y="846" text-anchor="middle">2</text>
    <text x="805" y="846" text-anchor="middle">3</text>
    <text x="1035" y="846" text-anchor="middle">4</text>
  </g>

  <!-- ==================== RIGHT RESULTS PANEL (TWO MINIATURES + RESULTS) ==================== -->
  <g id="shannon-definition-results-layer">
    <!-- Row 1: Four equally filled bins -> 2 Bits -->
    <g id="shannon-definition-result-equal">
      <!-- Miniature 4 cups on tiny shelf -->
      <g id="shannon-definition-mini-equal" transform="translate(1214 402)">
        <use href="#shannon-definition-mini-cup" x="0" y="0"/>
        <use href="#shannon-definition-mini-cup" x="42" y="0"/>
        <use href="#shannon-definition-mini-cup" x="84" y="0"/>
        <use href="#shannon-definition-mini-cup" x="126" y="0"/>
        <!-- Miniature fill bars (built/toggled in setup) -->
        <g id="shannon-definition-mini-equal-bars">
          <rect x="3" y="43" width="28" height="12" rx="2" fill="var(--sk-blue-mid)"/>
          <rect x="45" y="43" width="28" height="12" rx="2" fill="var(--sk-blue-mid)"/>
          <rect x="87" y="43" width="28" height="12" rx="2" fill="var(--sk-blue-mid)"/>
          <rect x="129" y="43" width="28" height="12" rx="2" fill="var(--sk-blue-mid)"/>
        </g>
        <!-- Tiny balance shelf -->
        <line x1="-6" y1="60" x2="166" y2="60" stroke="var(--sk-navy)" stroke-width="4" stroke-linecap="round"/>
      </g>

      <!-- Large calculated entropy value ("–" until computed) -->
      <text id="shannon-definition-res-equal" x="1434" y="454" text-anchor="start" font-family="inherit" font-size="68" font-weight="650" fill="var(--sk-navy)">–</text>
      <text x="1526" y="454" text-anchor="start" font-family="inherit" font-size="45" font-weight="650" fill="var(--sk-navy)">Bits</text>
    </g>

    <!-- Subtle horizontal divider between the two outcomes -->
    <line x1="1210" y1="478" x2="1760" y2="478" stroke="var(--sk-pale-border)" stroke-width="2.5" stroke-linecap="round"/>

    <!-- Row 2: One filled bin -> 0 Bits -->
    <g id="shannon-definition-result-one">
      <!-- Miniature 4 cups on tiny shelf -->
      <g id="shannon-definition-mini-one" transform="translate(1214 494)">
        <use href="#shannon-definition-mini-cup" x="0" y="0"/>
        <use href="#shannon-definition-mini-cup" x="42" y="0"/>
        <use href="#shannon-definition-mini-cup" x="84" y="0"/>
        <use href="#shannon-definition-mini-cup" x="126" y="0"/>
        <!-- Miniature fill bar (all 8 in cup 1) -->
        <g id="shannon-definition-mini-one-bars">
          <rect x="3" y="7" width="28" height="48" rx="2" fill="var(--sk-blue-mid)"/>
        </g>
        <!-- Tiny balance shelf -->
        <line x1="-6" y1="60" x2="166" y2="60" stroke="var(--sk-navy)" stroke-width="4" stroke-linecap="round"/>
      </g>

      <!-- Large calculated entropy value ("–" until computed) -->
      <text id="shannon-definition-res-one" x="1434" y="546" text-anchor="start" font-family="inherit" font-size="68" font-weight="650" fill="var(--sk-navy)">–</text>
      <text x="1526" y="546" text-anchor="start" font-family="inherit" font-size="45" font-weight="650" fill="var(--sk-navy)">Bits</text>
    </g>
  </g>
  </g>
</svg>`;
