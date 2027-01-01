const ART = `<svg viewBox="0 236 1920 628" width="1920" height="628" xmlns="http://www.w3.org/2000/svg">
  <defs>
    <clipPath id="permutation-signal-entropy-clip">
      <rect x="717" y="616" width="46" height="156" rx="8"/>
    </clipPath>
    <clipPath id="permutation-signal-uniform-clip">
      <rect x="987" y="616" width="36" height="156" rx="6"/>
    </clipPath>
    <g id="permutation-signal-bolt">
      <circle cx="0" cy="0" r="4" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="2"/>
      <line x1="-2.5" y1="0" x2="2.5" y2="0" stroke="var(--sk-navy)" stroke-width="1.8" stroke-linecap="round"/>
    </g>
    <g id="permutation-signal-roller">
      <circle cx="0" cy="0" r="10" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="3"/>
      <circle cx="0" cy="0" r="3.5" fill="var(--sk-blue-mid)"/>
      <line x1="-7" y1="0" x2="7" y2="0" stroke="var(--sk-navy)" stroke-width="2" stroke-linecap="round"/>
      <line x1="0" y1="-7" x2="0" y2="7" stroke="var(--sk-navy)" stroke-width="2" stroke-linecap="round"/>
    </g>
  </defs><g transform="translate(9 42) scale(.93)">

  <!-- Soft flat ground shadows -->
  <ellipse cx="413" cy="744" rx="250" ry="10" fill="var(--sk-pale-strong)"/>
  <ellipse cx="740" cy="786" rx="44" ry="7" fill="var(--sk-pale-strong)"/>

  <!-- TOP DECK: Stem Plot & Sorting Machine Gantry (x: 245..1055, y: 246..422) -->
  <g id="permutation-signal-top-deck">
    <!-- Subtle plot backing panel -->
    <rect x="245" y="254" width="810" height="156" fill="var(--sk-card)" stroke="var(--sk-pale-border)" stroke-width="2"/>
    <!-- Horizontal reference grid lines for 12 and 6 -->
    <line x1="245" y1="254" x2="1055" y2="254" stroke="var(--sk-pale-border)" stroke-width="2" stroke-dasharray="8 8"/>
    <line x1="245" y1="332" x2="1055" y2="332" stroke="var(--sk-pale-border)" stroke-width="2" stroke-dasharray="8 8"/>

    <!-- Overhead gantry rail for the 3-place stencil -->
    <rect x="245" y="242" width="810" height="10" rx="4" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="3"/>
    <rect x="235" y="238" width="16" height="18" rx="4" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="3"/>
    <rect x="1049" y="238" width="16" height="18" rx="4" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="3"/>
    <use href="#permutation-signal-bolt" x="243" y="247"/>
    <use href="#permutation-signal-bolt" x="1057" y="247"/>

    <!-- Value axis (left vertical) and Zero conveyor bed (bottom horizontal) -->
    <line x1="245" y1="252" x2="245" y2="412" stroke="var(--sk-navy)" stroke-width="4" stroke-linecap="round"/>
    <rect x="245" y="410" width="810" height="14" rx="5" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="4" stroke-linejoin="round"/>
    <line x1="255" y1="417" x2="1045" y2="417" stroke="var(--sk-pale-border)" stroke-width="2" stroke-dasharray="12 10"/>

    <!-- Conveyor end rollers (rotated gently in scene.js) -->
    <g id="permutation-signal-roller-left" transform="translate(245 417)">
      <use href="#permutation-signal-roller"/>
    </g>
    <g id="permutation-signal-roller-right" transform="translate(1055 417)">
      <use href="#permutation-signal-roller"/>
    </g>

    <!-- Dynamic groups populated in setup() from data [4, 7, 9, 10, 6, 11, 3] -->
    <g id="permutation-signal-y-ticks"></g>
    <g id="permutation-signal-x-ticks"></g>
    <g id="permutation-signal-stems"></g>

    <!-- Axis labels (40 px house minimum) -->
    <text x="142" y="332" font-family="inherit" font-size="44" font-weight="650" fill="var(--sk-navy)" text-anchor="middle" transform="rotate(-90 142 332)">Value</text>
    <text x="800" y="526" font-family="inherit" font-size="44" font-weight="650" fill="var(--sk-navy)" text-anchor="middle">Sample index</text>
  </g>

  <!-- MOVING THREE-PLACE STENCIL CARRIAGE (rest position over indices 1, 2, 3: x=305, 421, 537) -->
  <g id="permutation-signal-stencil" transform="translate(0 0)">
    <!-- Soft highlight tint inside the 3-place window -->
    <rect x="262" y="256" width="318" height="154" rx="10" fill="var(--sk-accent-soft)" opacity="0.55"/>
    <!-- Three position guide dividers inside the stencil -->
    <line x1="363" y1="258" x2="363" y2="408" stroke="var(--sk-accent)" stroke-width="2" stroke-dasharray="6 6" opacity="0.6"/>
    <line x1="479" y1="258" x2="479" y2="408" stroke="var(--sk-accent)" stroke-width="2" stroke-dasharray="6 6" opacity="0.6"/>

    <!-- Top wheeled trolley riding on gantry rail -->
    <rect x="278" y="238" width="286" height="16" rx="6" fill="var(--sk-accent)" stroke="var(--sk-navy)" stroke-width="3.5" stroke-linejoin="round"/>
    <g id="permutation-signal-stencil-wheel-l" transform="translate(305 246)">
      <circle cx="0" cy="0" r="7" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2.5"/>
      <line x1="-4.5" y1="0" x2="4.5" y2="0" stroke="var(--sk-navy)" stroke-width="2"/>
    </g>
    <g id="permutation-signal-stencil-wheel-r" transform="translate(537 246)">
      <circle cx="0" cy="0" r="7" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2.5"/>
      <line x1="-4.5" y1="0" x2="4.5" y2="0" stroke="var(--sk-navy)" stroke-width="2"/>
    </g>

    <!-- Outer stencil caliper frame -->
    <rect x="262" y="254" width="318" height="160" rx="12" fill="none" stroke="var(--sk-accent)" stroke-width="5" stroke-linejoin="round"/>
    <rect x="268" y="260" width="306" height="148" rx="8" fill="none" stroke="var(--sk-navy)" stroke-width="2"/>

    <!-- Corner caliper lugs with bolts -->
    <rect x="256" y="250" width="14" height="22" rx="4" fill="var(--sk-accent)" stroke="var(--sk-navy)" stroke-width="2.5"/>
    <rect x="572" y="250" width="14" height="22" rx="4" fill="var(--sk-accent)" stroke="var(--sk-navy)" stroke-width="2.5"/>
    <rect x="256" y="394" width="14" height="22" rx="4" fill="var(--sk-accent)" stroke="var(--sk-navy)" stroke-width="2.5"/>
    <rect x="572" y="394" width="14" height="22" rx="4" fill="var(--sk-accent)" stroke="var(--sk-navy)" stroke-width="2.5"/>

    <!-- Bottom discharge nozzle centered under stencil -->
    <path d="M401 414 L441 414 L433 430 L409 430 Z" fill="var(--sk-accent)" stroke="var(--sk-navy)" stroke-width="3" stroke-linejoin="round"/>

    <!-- Active rank-order polyline drawn dynamically inside stencil -->
    <g id="permutation-signal-stencil-ranks"></g>
  </g>

  <!-- MIDDLE DISTRIBUTION CHUTE & SORTING TRACK (y: 528..572) -->
  <g id="permutation-signal-chute">
    <!-- Horizontal sorting manifold rail -->
    <rect x="176" y="554" width="844" height="8" rx="10" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="4" stroke-linejoin="round"/>
    <line x1="190" y1="558" x2="1006" y2="558" stroke="var(--sk-pale-border)" stroke-width="3" stroke-linecap="round"/>

    <!-- End caps with bolts -->
    <rect x="168" y="550" width="16" height="16" rx="5" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="3"/>
    <rect x="1012" y="550" width="16" height="16" rx="5" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="3"/>
    <use href="#permutation-signal-bolt" x="176" y="558"/>
    <use href="#permutation-signal-bolt" x="1020" y="558"/>

    <!-- Six drop-throat funnels connecting rail to the 6 channels -->
    <path d="M198 562 L228 562 L232 574 L194 574 Z" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="3" stroke-linejoin="round"/>
    <path d="M278 562 L308 562 L312 574 L274 574 Z" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="3" stroke-linejoin="round"/>
    <path d="M358 562 L388 562 L392 574 L354 574 Z" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="3" stroke-linejoin="round"/>
    <path d="M438 562 L468 562 L472 574 L434 574 Z" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="3" stroke-linejoin="round"/>
    <path d="M518 562 L548 562 L552 574 L514 574 Z" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="3" stroke-linejoin="round"/>
    <path d="M598 562 L628 562 L632 574 L594 574 Z" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="3" stroke-linejoin="round"/>

    <!-- Dynamic diverter gates built/animated per active channel -->
    <g id="permutation-signal-chute-gates"></g>
  </g>

  <!-- LOWER-LEFT DECK: SIX SORTING CHANNELS (x: 176..650, y: 574..740) -->
  <g id="permutation-signal-channels-rack">
    <!-- Outer mechanical rack housing -->
    <rect x="172" y="574" width="482" height="166" rx="12" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="4.5" stroke-linejoin="round"/>
    <!-- Channel header strip (holds the 6 rank pattern badges) -->
    <rect x="176" y="578" width="474" height="36" rx="8" fill="var(--sk-pale-strong)" stroke="var(--sk-pale-border)" stroke-width="2"/>
    <!-- Base beam with bolts -->
    <rect x="168" y="730" width="490" height="14" rx="5" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="3.5" stroke-linejoin="round"/>
    <use href="#permutation-signal-bolt" x="180" y="737"/>
    <use href="#permutation-signal-bolt" x="413" y="737"/>
    <use href="#permutation-signal-bolt" x="646" y="737"/>

    <!-- Six individual channel interiors (width 66, gap 14; centers 213, 293, 373, 453, 533, 613) -->
    <rect x="180" y="616" width="66" height="114" rx="6" fill="var(--sk-card)" stroke="var(--sk-blue-line)" stroke-width="3"/>
    <rect x="260" y="616" width="66" height="114" rx="6" fill="var(--sk-card)" stroke="var(--sk-blue-line)" stroke-width="3"/>
    <rect x="340" y="616" width="66" height="114" rx="6" fill="var(--sk-card)" stroke="var(--sk-blue-line)" stroke-width="3"/>
    <rect x="420" y="616" width="66" height="114" rx="6" fill="var(--sk-card)" stroke="var(--sk-blue-line)" stroke-width="3"/>
    <rect x="500" y="616" width="66" height="114" rx="6" fill="var(--sk-card)" stroke="var(--sk-blue-line)" stroke-width="3"/>
    <rect x="580" y="616" width="66" height="114" rx="6" fill="var(--sk-card)" stroke="var(--sk-blue-line)" stroke-width="3"/>

    <!-- Dynamic groups populated in setup() -->
    <g id="permutation-signal-channel-badges"></g>
    <g id="permutation-signal-channel-tiles"></g>
    <g id="permutation-signal-channel-counts"></g>

    <!-- Label below count numbers (40 px) -->
    <text x="413" y="859" font-family="inherit" font-size="44" font-weight="650" fill="var(--sk-navy)" text-anchor="middle">Pattern counts</text>
  </g>

  <!-- TRAVELING RANK-PATTERN PUCK (rest position at stencil nozzle, animated in scene.js) -->
  <g id="permutation-signal-travel-puck" transform="translate(421 548)" opacity="0">
    <rect x="-28" y="-20" width="56" height="40" rx="8" fill="var(--sk-accent-soft)" stroke="var(--sk-accent)" stroke-width="3.5" stroke-linejoin="round"/>
    <polyline id="permutation-signal-puck-line" points="-16,10 0,0 16,-10" fill="none" stroke="var(--sk-navy)" stroke-width="2.5" stroke-linecap="round" stroke-linejoin="round"/>
    <circle id="permutation-signal-puck-d0" cx="-16" cy="10" r="4.5" fill="var(--sk-accent)" stroke="var(--sk-navy)" stroke-width="2"/>
    <circle id="permutation-signal-puck-d1" cx="0" cy="0" r="4.5" fill="var(--sk-accent)" stroke="var(--sk-navy)" stroke-width="2"/>
    <circle id="permutation-signal-puck-d2" cx="16" cy="-10" r="4.5" fill="var(--sk-accent)" stroke="var(--sk-navy)" stroke-width="2"/>
  </g>

  <!-- FLOW CONDUIT: Channels -> Vertical Entropy Scale -->
  <g id="permutation-signal-flow-conduit">
    <path d="M654 708 L715 708 L715 728 L654 728 Z" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="3.5" stroke-linejoin="round"/>
    <rect x="652" y="703" width="10" height="30" rx="3" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="2.5"/>
    <rect x="706" y="703" width="10" height="30" rx="3" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="2.5"/>
    <!-- Animated probability beads flowing in Step 2 -->
    <g id="permutation-signal-flow-beads"></g>
  </g>

  <!-- LOWER-CENTER-RIGHT: VERTICAL ENTROPY SCALE (0 to 2.58 bit) -->
  <g id="permutation-signal-entropy-scale">
    <!-- Dashed maximum ceiling line at y=560 (log2(6) = 2.58 bit) spanning to uniform comparison -->
    <line x1="943" y1="624" x2="1082" y2="624" stroke="var(--sk-blue-line)" stroke-width="3" stroke-dasharray="10 8" stroke-linecap="round"/>

    <!-- Gauge outer housing -->
    <rect x="715" y="614" width="50" height="160" rx="10" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="4.5" stroke-linejoin="round"/>
    <!-- Base pedestal with bolts -->
    <rect x="705" y="770" width="70" height="14" rx="5" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="3.5" stroke-linejoin="round"/>
    <use href="#permutation-signal-bolt" x="716" y="777"/>
    <use href="#permutation-signal-bolt" x="764" y="777"/>

    <!-- Clipped live entropy bar fill (rest: height 0 at y=770) -->
    <g clip-path="url(#permutation-signal-entropy-clip)">
      <rect id="permutation-signal-entropy-fill" x="717" y="770" width="46" height="0" fill="var(--sk-accent-soft)"/>
      <line id="permutation-signal-entropy-meniscus" x1="717" y1="770" x2="763" y2="770" stroke="var(--sk-accent)" stroke-width="5"/>
    </g>

    <!-- Graduation ticks (0, 1, 2, 2.58) -->
    <line x1="765" y1="624" x2="779" y2="624" stroke="var(--sk-navy)" stroke-width="3.5" stroke-linecap="round"/>
    <line x1="765" y1="657" x2="775" y2="657" stroke="var(--sk-blue-line)" stroke-width="2.5" stroke-linecap="round"/>
    <line x1="765" y1="714" x2="775" y2="714" stroke="var(--sk-blue-line)" stroke-width="2.5" stroke-linecap="round"/>
    <line x1="765" y1="770" x2="779" y2="770" stroke="var(--sk-navy)" stroke-width="3.5" stroke-linecap="round"/>

    <!-- Dynamic pointer triangle moving with the entropy level -->
    <polygon id="permutation-signal-entropy-pointer" points="766,770 780,762 780,778" fill="var(--sk-accent)" stroke="var(--sk-navy)" stroke-width="2" stroke-linejoin="round" opacity="0"/>

    <!-- Scale tick numbers (40 px) and main live result (56 px) -->
    <text x="806" y="639" font-family="inherit" font-size="44" font-weight="650" fill="var(--sk-navy)" text-anchor="start">2.58</text>
    <text id="permutation-signal-entropy-value" x="806" y="718" font-family="inherit" font-size="56" font-weight="650" fill="var(--sk-accent)" text-anchor="start">–</text>
    <text x="810" y="786" font-family="inherit" font-size="44" font-weight="650" fill="var(--sk-navy)" text-anchor="start">0</text>
  </g>

  <!-- SMALL PARALLEL UNIFORM 6-CHANNEL COMPARISON (x: 930..1080, y: 550..836) -->
  <g id="permutation-signal-uniform-group" opacity="0.28">
    <!-- Uniform reference column reaching log2(6) = 2.58 -->
    <rect x="985" y="614" width="40" height="160" rx="8" fill="var(--sk-card)" stroke="var(--sk-blue-line)" stroke-width="4" stroke-linejoin="round"/>
    <g clip-path="url(#permutation-signal-uniform-clip)">
      <rect id="permutation-signal-uniform-fill" x="987" y="770" width="36" height="0" fill="var(--sk-pale-strong)"/>
      <line id="permutation-signal-uniform-meniscus" x1="987" y1="770" x2="1023" y2="770" stroke="var(--sk-blue-mid)" stroke-width="4"/>
    </g>

    <!-- Collector funnel from the 6 equal mini channels up to the uniform column -->
    <path d="M936 786 L1074 786 L1022 770 L988 770 Z" fill="var(--sk-pale)" stroke="var(--sk-blue-line)" stroke-width="3" stroke-linejoin="round"/>

    <!-- Mini 6-channel rack frame (all 6 filled equally in setup/step 2) -->
    <rect x="928" y="786" width="154" height="52" rx="8" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="3.5" stroke-linejoin="round"/>
    <g id="permutation-signal-uniform-mini"></g>
  </g>
</g></svg>`;


