const ART = `
<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 236 1920 628" width="1920" height="628">
  <defs>
    <clipPath id="noise-hides-event-lane1-clip">
      <rect x="268" y="294" width="704" height="114" rx="10" />
    </clipPath>
    <clipPath id="noise-hides-event-lane2-clip">
      <rect x="268" y="438" width="704" height="114" rx="10" />
    </clipPath>
    <clipPath id="noise-hides-event-lane3-clip">
      <rect x="268" y="621" width="704" height="114" rx="10" />
    </clipPath>
  </defs>

  <!-- Ambient drifting fog layers (reach past slide edges for jump-free drift) -->
  <g id="noise-hides-event-fog-back">
    <path d="M-120 472 C40 434 190 448 340 474 C510 504 680 444 850 462 C1000 478 1120 538 1280 546 C1460 556 1640 506 1820 518 C1910 524 1980 510 2040 502 L2040 864 L-120 864 Z" fill="var(--sk-pale)" />
    <path d="M-120 472 C40 434 190 448 340 474 C510 504 680 444 850 462 C1000 478 1120 538 1280 546 C1460 556 1640 506 1820 518 C1910 524 1980 510 2040 502" fill="none" stroke="var(--sk-pale-border)" stroke-width="2" stroke-linecap="round" opacity="0.5" />
  </g>

  <g id="noise-hides-event-fog-mid" opacity="0.65">
    <path d="M-120 556 C30 522 180 544 330 526 C490 508 650 548 820 528 C960 512 1030 562 1140 584 C1210 598 1160 660 990 666 C820 672 520 664 -120 672 Z" fill="var(--sk-pale-strong)" />
    <path d="M220 356 C290 342 365 344 430 358 C480 368 515 362 560 356 C615 348 670 354 715 366 C755 376 740 398 690 400 L220 400 Z" fill="var(--sk-pale-strong)" opacity="0.45" />
  </g>

  <g id="noise-hides-event-fog-front" opacity="0.72">
    <path d="M-120 790 C60 762 210 784 370 770 C540 756 690 786 860 776 C960 770 1015 802 1050 822 C1100 848 1280 834 1480 836 C1680 838 1860 828 2040 818 L2040 864 L-120 864 Z" fill="var(--sk-pale)" />
  </g>

  <g transform="translate(12 41) scale(.94)">
  <!-- Subtle base track and single flat ground shadow -->
  <ellipse id="noise-hides-event-ground-shadow" cx="620" cy="856" rx="372" ry="6" fill="var(--sk-pale-strong)" />
  <line id="noise-hides-event-floor-line" x1="0" y1="852" x2="996" y2="852" stroke="var(--sk-pale-border)" stroke-width="3" stroke-linecap="round" />

  <!-- Left instrument stanchion anchored flush to slide edge (x=0..76) -->
  <g id="noise-hides-event-stanchion">
    <!-- Base pedestal foot -->
    <rect x="-4" y="772" width="84" height="80" rx="8" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="4" stroke-linejoin="round" />
    <rect x="-4" y="772" width="28" height="80" fill="var(--sk-blue-deep)" />
    <line x1="-4" y1="772" x2="80" y2="772" stroke="var(--sk-navy)" stroke-width="4" />
    <circle cx="48" cy="804" r="14" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="3" />
    <circle cx="48" cy="804" r="5" fill="var(--sk-navy)" />
    <line x1="62" y1="804" x2="80" y2="804" stroke="var(--sk-navy)" stroke-width="3" stroke-linecap="round" />
    <circle cx="84" cy="804" r="5" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="2.5" />
    <circle cx="32" cy="834" r="3" fill="var(--sk-pale-border)" />
    <circle cx="64" cy="834" r="3" fill="var(--sk-pale-border)" />

    <!-- Main vertical rail column -->
    <rect x="-4" y="264" width="60" height="512" rx="6" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="4" stroke-linejoin="round" />
    <rect x="-4" y="264" width="20" height="512" fill="var(--sk-card)" />
    <line x1="16" y1="268" x2="16" y2="772" stroke="var(--sk-blue-line)" stroke-width="2.5" />
    <line x1="36" y1="278" x2="36" y2="762" stroke="var(--sk-pale-border)" stroke-width="2" stroke-dasharray="10 8" />
    <!-- Top cap flange -->
    <rect x="-4" y="256" width="68" height="16" rx="5" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="3.5" />
    <circle cx="24" cy="264" r="3" fill="var(--sk-pale)" />
    <circle cx="48" cy="264" r="3" fill="var(--sk-pale)" />

    <!-- Three lane-aligned mounting brackets / feed bearings -->
    <g id="noise-hides-event-bracket-1">
      <rect x="44" y="331" width="28" height="40" rx="6" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="3" />
      <rect x="72" y="343" width="12" height="16" rx="3" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="2.5" />
      <circle cx="58" cy="341" r="2.5" fill="var(--sk-card)" />
      <circle cx="58" cy="361" r="2.5" fill="var(--sk-card)" />
    </g>
    <g id="noise-hides-event-bracket-2">
      <rect x="44" y="475" width="28" height="40" rx="6" fill="var(--sk-pale-strong)" stroke="var(--sk-blue-line)" stroke-width="3" />
      <rect x="72" y="487" width="12" height="16" rx="3" fill="var(--sk-pale)" stroke="var(--sk-blue-line)" stroke-width="2.5" />
      <circle cx="58" cy="485" r="2.5" fill="var(--sk-navy)" />
      <circle cx="58" cy="505" r="2.5" fill="var(--sk-navy)" />
    </g>
    <g id="noise-hides-event-bracket-3">
      <rect x="44" y="658" width="28" height="40" rx="6" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="3" />
      <rect x="72" y="670" width="12" height="16" rx="3" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="2.5" />
      <circle cx="58" cy="668" r="2.5" fill="var(--sk-card)" />
      <circle cx="58" cy="688" r="2.5" fill="var(--sk-card)" />
    </g>
  </g>

  <!-- Subtle vertical inter-lane alignment guides (script populates 1..8) -->
  <g id="noise-hides-event-align-guides"></g>

  <!-- Right-edge compact take-up roller nibs (clear before x=1020) -->
  <g id="noise-hides-event-rollers">
    <rect x="970" y="335" width="16" height="32" rx="4" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="2.5" />
    <circle cx="978" cy="343" r="2" fill="var(--sk-card)" />
    <circle cx="978" cy="359" r="2" fill="var(--sk-card)" />

    <rect x="970" y="479" width="16" height="32" rx="4" fill="var(--sk-pale-strong)" stroke="var(--sk-blue-line)" stroke-width="2.5" />
    <circle cx="978" cy="487" r="2" fill="var(--sk-navy)" />
    <circle cx="978" cy="503" r="2" fill="var(--sk-navy)" />

    <rect x="970" y="662" width="16" height="32" rx="4" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="2.5" />
    <circle cx="978" cy="670" r="2" fill="var(--sk-card)" />
    <circle cx="978" cy="686" r="2" fill="var(--sk-card)" />
  </g>

  <!-- LANE 1: Clean (±1.5 m/s², yTop=294, yZero=351, yBot=408, 38 px per m/s²) -->
  <g id="noise-hides-event-lane1">
    <rect x="268" y="294" width="704" height="114" rx="10" fill="var(--sk-card)" opacity="0.92" />
    <line x1="268" y1="351" x2="972" y2="351" stroke="var(--sk-navy)" stroke-width="3" />
    <line x1="268" y1="294" x2="972" y2="294" stroke="var(--sk-pale-border)" stroke-width="2" stroke-dasharray="6 6" />
    <line x1="268" y1="408" x2="972" y2="408" stroke="var(--sk-pale-border)" stroke-width="2" stroke-dasharray="6 6" />
    <rect x="268" y="294" width="704" height="114" rx="10" fill="none" stroke="var(--sk-blue-line)" stroke-width="3.5" />
  </g>

  <!-- LANE 2: Background drop lane (±1.5 m/s², yTop=438, yZero=495, yBot=552) -->
  <g id="noise-hides-event-lane2">
    <rect x="268" y="438" width="704" height="114" rx="10" fill="var(--sk-pale)" opacity="0.86" />
    <g id="noise-hides-event-lane2-mist" clip-path="url(#noise-hides-event-lane2-clip)">
      <path d="M220 492 C290 462 370 478 440 468 C520 456 610 484 700 470 C790 456 890 478 1020 464 L1020 556 L220 556 Z" fill="var(--sk-pale-strong)" opacity="0.7" />
    </g>
    <line x1="268" y1="495" x2="972" y2="495" stroke="var(--sk-blue-line)" stroke-width="2.5" stroke-dasharray="8 6" />
    <rect x="268" y="438" width="704" height="114" rx="10" fill="none" stroke="var(--sk-pale-border)" stroke-width="3" stroke-dasharray="10 7" />
  </g>

  <!-- LANE 3: With background (±1.5 m/s², yTop=621, yZero=678, yBot=735) -->
  <g id="noise-hides-event-lane3">
    <rect x="268" y="621" width="704" height="114" rx="10" fill="var(--sk-card)" opacity="0.95" />
    <g id="noise-hides-event-lane3-mist" clip-path="url(#noise-hides-event-lane3-clip)">
      <path d="M240 698 C350 682 470 704 600 690 C730 676 860 696 1000 686 L1000 738 L240 738 Z" fill="var(--sk-pale)" opacity="0.65" />
    </g>
    <line x1="268" y1="678" x2="972" y2="678" stroke="var(--sk-navy)" stroke-width="3" />
    <line x1="268" y1="621" x2="972" y2="621" stroke="var(--sk-pale-border)" stroke-width="2" stroke-dasharray="6 6" />
    <line x1="268" y1="735" x2="972" y2="735" stroke="var(--sk-pale-border)" stroke-width="2" stroke-dasharray="6 6" />
    <rect x="268" y="621" width="704" height="114" rx="10" fill="none" stroke="var(--sk-navy)" stroke-width="4" />
  </g>

  <!-- Hero orange vertical lantern beam & dashed index-4 alignment guide -->
  <rect id="noise-hides-event-event-beam" x="556" y="288" width="40" height="447" fill="var(--sk-accent-soft)" opacity="0.58" />
  <line id="noise-hides-event-guide-4" x1="576" y1="288" x2="576" y2="751" stroke="var(--sk-accent)" stroke-width="3.5" stroke-dasharray="10 8" stroke-linecap="round" />

  <!-- Detailed flat-2D field lantern cap anchored directly over sample 4 (x=576) -->
  <g id="noise-hides-event-lantern">
    <!-- Carry bail ring -->
    <path d="M564 249 A12 10 0 0 1 588 249" fill="none" stroke="var(--sk-navy)" stroke-width="3" stroke-linecap="round" />
    <!-- Vented domed chimney hood (two flat tones) -->
    <path d="M548 261 C548 248 560 245 576 245 C592 245 604 248 604 261 Z" fill="var(--sk-blue-deep)" stroke="var(--sk-navy)" stroke-width="3.5" stroke-linejoin="round" />
    <path d="M576 245 C592 245 604 248 604 261 L576 261 Z" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="2" stroke-linejoin="round" />
    <line x1="560" y1="254" x2="567" y2="254" stroke="var(--sk-pale-border)" stroke-width="2.5" stroke-linecap="round" />
    <line x1="572" y1="254" x2="580" y2="254" stroke="var(--sk-pale-border)" stroke-width="2.5" stroke-linecap="round" />
    <line x1="585" y1="254" x2="592" y2="254" stroke="var(--sk-pale-border)" stroke-width="2.5" stroke-linecap="round" />
    <!-- Lantern glass cage -->
    <rect x="556" y="261" width="40" height="20" rx="3" fill="var(--sk-accent-soft)" stroke="var(--sk-navy)" stroke-width="3" />
    <!-- Animated flame tongue (transform origin centered at 576, 278) -->
    <path id="noise-hides-event-lantern-flame" d="M576 264 C582 269 583 276 576 279 C569 276 570 269 576 264 Z" fill="var(--sk-accent)" />
    <!-- Protective wire guard struts -->
    <line x1="565" y1="261" x2="565" y2="281" stroke="var(--sk-navy)" stroke-width="2" />
    <line x1="587" y1="261" x2="587" y2="281" stroke="var(--sk-navy)" stroke-width="2" />
    <!-- Bolted mounting collar flange -->
    <rect x="546" y="281" width="60" height="8" rx="3" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="3" />
    <circle cx="554" cy="285" r="2" fill="var(--sk-card)" />
    <circle cx="598" cy="285" r="2" fill="var(--sk-card)" />
  </g>

  <!-- Data layers populated by setup() in scene.js (exact xOf/yOf mapping) -->
  <g id="noise-hides-event-clean-stems"></g>
  <g id="noise-hides-event-bg-stems"></g>
  <g id="noise-hides-event-bg-drops"></g>
  <g id="noise-hides-event-noisy-overlay"></g>
  <g id="noise-hides-event-noisy-stems"></g>
  <g id="noise-hides-event-bg-values"></g>
  <g id="noise-hides-event-noisy-values"></g>

  <!-- Moving cursor (Lane 1) & recorder stylus carriage (Lane 3), rest position at sample 4 (x=576) -->
  <g id="noise-hides-event-clean-cursor" transform="translate(576 0)">
    <line x1="0" y1="306" x2="0" y2="408" stroke="var(--sk-accent)" stroke-width="2.5" opacity="0.5" />
    <path d="M-12 294 L12 294 L8 304 L0 310 L-8 304 Z" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="2.5" stroke-linejoin="round" />
    <circle cx="0" cy="299" r="2" fill="var(--sk-card)" />
  </g>

  <g id="noise-hides-event-noisy-head" transform="translate(576 0)">
    <line x1="0" y1="629" x2="0" y2="735" stroke="var(--sk-blue-line)" stroke-width="2" opacity="0.45" />
    <rect x="-14" y="617" width="28" height="12" rx="4" fill="var(--sk-blue-deep)" stroke="var(--sk-navy)" stroke-width="2.5" />
    <path d="M-5 629 L5 629 L0 636 Z" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="2" stroke-linejoin="round" />
    <circle cx="-7" cy="623" r="2" fill="var(--sk-card)" />
    <circle cx="7" cy="623" r="2" fill="var(--sk-card)" />
  </g>

  <!-- Highlighted sample-4 readout plates (rest position; script updates noisy value from "–" to "0.4") -->
  <g id="noise-hides-event-readout-clean">
    <rect x="546" y="356" width="60" height="50" rx="10" fill="var(--sk-card)" stroke="var(--sk-accent)" stroke-width="3" />
    <text id="noise-hides-event-readout-clean-val" x="576" y="400" text-anchor="middle" font-family="inherit" font-size="56" font-weight="650" fill="var(--sk-accent)">1</text>
  </g>

  <g id="noise-hides-event-readout-bg">
    <rect x="524" y="442" width="104" height="46" rx="10" fill="var(--sk-card)" stroke="var(--sk-blue-line)" stroke-width="2.5" />
    <text id="noise-hides-event-readout-bg-val" x="576" y="479" text-anchor="middle" font-family="inherit" font-size="43" font-weight="650" fill="var(--sk-navy)">&#x2212;0.6</text>
  </g>

  <g id="noise-hides-event-readout-noisy">
    <rect x="524" y="683" width="104" height="50" rx="10" fill="var(--sk-card)" stroke="var(--sk-accent)" stroke-width="3" />
    <text id="noise-hides-event-readout-noisy-val" x="576" y="726" text-anchor="middle" font-family="inherit" font-size="56" font-weight="650" fill="var(--sk-navy)">&#x2013;</text>
  </g>

  <!-- Allowed lane title plaques (both right-aligned on x=972, clear of orange beam) -->
  <g id="noise-hides-event-label-clean">
    <rect x="824" y="240" width="148" height="46" rx="10" fill="var(--sk-card)" stroke="var(--sk-blue-line)" stroke-width="2.5" />
    <text x="954" y="277" text-anchor="end" font-family="inherit" font-size="43" font-weight="650" fill="var(--sk-navy)">Clean</text>
  </g>

  <g id="noise-hides-event-label-noisy">
    <rect x="574" y="564" width="398" height="46" rx="10" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2.5" />
    <text x="954" y="601" text-anchor="end" font-family="inherit" font-size="43" font-weight="650" fill="var(--sk-navy)">With background</text>
  </g>

  <!-- Static Y-axis ticks & rotated Acceleration m/s² label -->
  <g id="noise-hides-event-axis-y">
    <!-- Lane 1 ticks -->
    <line x1="258" y1="294" x2="268" y2="294" stroke="var(--sk-navy)" stroke-width="3" stroke-linecap="round" />
    <line x1="258" y1="351" x2="268" y2="351" stroke="var(--sk-navy)" stroke-width="3" stroke-linecap="round" />
    <line x1="258" y1="408" x2="268" y2="408" stroke="var(--sk-navy)" stroke-width="3" stroke-linecap="round" />
    <text x="248" y="308" text-anchor="end" font-family="inherit" font-size="43" font-weight="650" fill="var(--sk-navy)">1.5</text>
    <text x="248" y="365" text-anchor="end" font-family="inherit" font-size="43" font-weight="650" fill="var(--sk-navy)">0</text>
    <text x="248" y="422" text-anchor="end" font-family="inherit" font-size="43" font-weight="650" fill="var(--sk-navy)">&#x2212;1.5</text>

    <!-- Lane 2 ticks (zero number + subtle ±1.5 scale ticks aligned with Lanes 1 & 3) -->
    <line x1="258" y1="438" x2="268" y2="438" stroke="var(--sk-blue-line)" stroke-width="2.5" stroke-linecap="round" />
    <line x1="258" y1="495" x2="268" y2="495" stroke="var(--sk-blue-line)" stroke-width="3" stroke-linecap="round" />
    <line x1="258" y1="552" x2="268" y2="552" stroke="var(--sk-blue-line)" stroke-width="2.5" stroke-linecap="round" />
    <text x="248" y="509" text-anchor="end" font-family="inherit" font-size="43" font-weight="650" fill="var(--sk-navy)">0</text>

    <!-- Lane 3 ticks -->
    <line x1="258" y1="621" x2="268" y2="621" stroke="var(--sk-navy)" stroke-width="3" stroke-linecap="round" />
    <line x1="258" y1="678" x2="268" y2="678" stroke="var(--sk-navy)" stroke-width="3" stroke-linecap="round" />
    <line x1="258" y1="735" x2="268" y2="735" stroke="var(--sk-navy)" stroke-width="3" stroke-linecap="round" />
    <text x="248" y="635" text-anchor="end" font-family="inherit" font-size="43" font-weight="650" fill="var(--sk-navy)">1.5</text>
    <text x="248" y="692" text-anchor="end" font-family="inherit" font-size="43" font-weight="650" fill="var(--sk-navy)">0</text>
    <text x="248" y="749" text-anchor="end" font-family="inherit" font-size="43" font-weight="650" fill="var(--sk-navy)">&#x2212;1.5</text>

    <!-- Axis unit label -->
    <text transform="translate(146 515) rotate(-90)" text-anchor="middle" font-family="inherit" font-size="43" font-weight="650" fill="var(--sk-navy)">Acceleration m/s&#x00B2;</text>
  </g>

  <!-- Static shared X-axis ticks (samples 1..8) & Sample index label -->
  <g id="noise-hides-event-axis-x">
    <line x1="312" y1="735" x2="312" y2="744" stroke="var(--sk-navy)" stroke-width="3" stroke-linecap="round" />
    <line x1="400" y1="735" x2="400" y2="744" stroke="var(--sk-navy)" stroke-width="3" stroke-linecap="round" />
    <line x1="488" y1="735" x2="488" y2="744" stroke="var(--sk-navy)" stroke-width="3" stroke-linecap="round" />
    <line x1="576" y1="735" x2="576" y2="744" stroke="var(--sk-accent)" stroke-width="3.5" stroke-linecap="round" />
    <line x1="664" y1="735" x2="664" y2="744" stroke="var(--sk-navy)" stroke-width="3" stroke-linecap="round" />
    <line x1="752" y1="735" x2="752" y2="744" stroke="var(--sk-navy)" stroke-width="3" stroke-linecap="round" />
    <line x1="840" y1="735" x2="840" y2="744" stroke="var(--sk-navy)" stroke-width="3" stroke-linecap="round" />
    <line x1="928" y1="735" x2="928" y2="744" stroke="var(--sk-navy)" stroke-width="3" stroke-linecap="round" />

    <!-- Orange collar highlight for index 4 -->
    <rect id="noise-hides-event-tick-4-pill" x="551" y="751" width="50" height="42" rx="10" fill="var(--sk-accent-soft)" stroke="var(--sk-accent)" stroke-width="3" />

    <text x="312" y="786" text-anchor="middle" font-family="inherit" font-size="43" font-weight="650" fill="var(--sk-navy)">1</text>
    <text x="400" y="786" text-anchor="middle" font-family="inherit" font-size="43" font-weight="650" fill="var(--sk-navy)">2</text>
    <text x="488" y="786" text-anchor="middle" font-family="inherit" font-size="43" font-weight="650" fill="var(--sk-navy)">3</text>
    <text x="576" y="786" text-anchor="middle" font-family="inherit" font-size="43" font-weight="650" fill="var(--sk-accent)">4</text>
    <text x="664" y="786" text-anchor="middle" font-family="inherit" font-size="43" font-weight="650" fill="var(--sk-navy)">5</text>
    <text x="752" y="786" text-anchor="middle" font-family="inherit" font-size="43" font-weight="650" fill="var(--sk-navy)">6</text>
    <text x="840" y="786" text-anchor="middle" font-family="inherit" font-size="43" font-weight="650" fill="var(--sk-navy)">7</text>
    <text x="928" y="786" text-anchor="middle" font-family="inherit" font-size="43" font-weight="650" fill="var(--sk-navy)">8</text>

    <text x="620" y="840" text-anchor="middle" font-family="inherit" font-size="43" font-weight="650" fill="var(--sk-navy)">Sample index</text>
  </g>
  </g>
</svg>
`;
