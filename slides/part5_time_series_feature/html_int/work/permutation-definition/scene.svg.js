const ART = `
<svg id="permutation-definition-svg" xmlns="http://www.w3.org/2000/svg" viewBox="0 236 1920 628" width="1920" height="628">
  <defs>
    <clipPath id="permutation-definition-pin-clip">
      <rect x="160" y="318" width="760" height="314"/>
    </clipPath>
  </defs>
  <g transform="translate(0 48) scale(0.95)">

  <!-- Soft flat ground shadow beneath sorting tray and recorder -->
  <ellipse cx="525" cy="844" rx="435" ry="4" fill="var(--sk-pale-strong)"/>

  <!-- Left structural wall mount and bench edge anchoring apparatus to slide edge -->
  <g id="permutation-definition-frame">
    <rect x="-4" y="274" width="38" height="58" rx="4" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="4" stroke-linejoin="round"/>
    <circle cx="16" cy="285" r="3.5" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2"/>
    <circle cx="16" cy="321" r="3.5" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2"/>
    <rect x="-4" y="766" width="112" height="18" rx="4" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="3.5" stroke-linejoin="round"/>
    <circle cx="26" cy="775" r="3" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2"/>
    <circle cx="62" cy="775" r="3" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2"/>
    <circle cx="92" cy="775" r="3" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2"/>
  </g>

  <!-- Overhead guide rail, drive belt, pulleys, and right end-stop bumper -->
  <g id="permutation-definition-rail">
    <rect x="0" y="288" width="930" height="14" rx="3" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="3.5" stroke-linejoin="round"/>
    <line id="permutation-definition-belt" x1="34" y1="295" x2="918" y2="295" stroke="var(--sk-pale-border)" stroke-width="3" stroke-dasharray="10 10"/>
    <!-- Left pulley housing -->
    <g id="permutation-definition-pulley-left" transform="translate(20 295)">
      <circle r="8" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="2.5"/>
      <line x1="-5" y1="0" x2="5" y2="0" stroke="var(--sk-card)" stroke-width="2" stroke-linecap="round"/>
      <circle r="2.2" fill="var(--sk-card)"/>
    </g>
    <!-- Right end-stop bumper -->
    <rect x="916" y="276" width="22" height="40" rx="5" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="3.5" stroke-linejoin="round"/>
    <rect x="910" y="285" width="7" height="22" rx="2" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="2"/>
    <circle cx="927" cy="285" r="2.8" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="1.8"/>
    <circle cx="927" cy="307" r="2.8" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="1.8"/>
    <g id="permutation-definition-pulley-right" transform="translate(902 295)">
      <circle r="6.5" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="2.2"/>
      <line x1="-4" y1="0" x2="4" y2="0" stroke="var(--sk-card)" stroke-width="1.8" stroke-linecap="round"/>
    </g>
  </g>

  <!-- Data-driven background grid, ticks, and stems (populated by scene.js setup) -->
  <g id="permutation-definition-grid"></g>
  <g id="permutation-definition-yticks"></g>
  <g id="permutation-definition-xticks"></g>

  <!-- Static axes and zero line (plot x: 176..900, y: 318..630) -->
  <g id="permutation-definition-axes">
    <line x1="176" y1="330" x2="176" y2="632" stroke="var(--sk-navy)" stroke-width="4" stroke-linecap="round"/>
    <polyline points="168,340 176,326 184,340" fill="none" stroke="var(--sk-navy)" stroke-width="4" stroke-linecap="round" stroke-linejoin="round"/>
    <line x1="168" y1="630" x2="896" y2="630" stroke="var(--sk-navy)" stroke-width="4.5" stroke-linecap="round"/>
    <polyline points="886,622 900,630 886,638" fill="none" stroke="var(--sk-navy)" stroke-width="4.5" stroke-linecap="round" stroke-linejoin="round"/>
  </g>

  <!-- Data stems, dots, and zero-line collars (populated by scene.js setup) -->
  <g id="permutation-definition-stems"></g>

  <!-- Fraction conduit pipe from Slot 0 outlet to Recorder upper port -->
  <g id="permutation-definition-conduit-group">
    <path id="permutation-definition-conduit-outline" d="M 157 786 L 157 790 Q 157 796 163 796 L 642 796 Q 648 796 648 790 L 648 739 Q 648 733 654 733 L 664 733" fill="none" stroke="var(--sk-navy)" stroke-width="12" stroke-linejoin="round" stroke-linecap="butt"/>
    <path id="permutation-definition-conduit-core" d="M 157 786 L 157 790 Q 157 796 163 796 L 642 796 Q 648 796 648 790 L 648 739 Q 648 733 654 733 L 664 733" fill="none" stroke="var(--sk-card)" stroke-width="6.5" stroke-linejoin="round" stroke-linecap="butt"/>
    <path id="permutation-definition-conduit" d="M 157 786 L 157 790 Q 157 796 163 796 L 642 796 Q 648 796 648 790 L 648 739 Q 648 733 654 733 L 664 733" fill="none" stroke="var(--sk-pale-border)" stroke-width="2.5" stroke-dasharray="6 8" stroke-linecap="round"/>
    <!-- Outlet collar beneath Slot 0 -->
    <rect x="145" y="784" width="24" height="7" rx="2" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="2.5"/>
    <!-- Inlet collar entering Recorder p-window port -->
    <rect x="653" y="722" width="10" height="22" rx="2" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="2.5"/>
  </g>

  <!-- Animated fraction flow beads (populated by scene.js setup) -->
  <g id="permutation-definition-flow"></g>

  <!-- Six pattern slot sorting tray beneath the plot -->
  <g id="permutation-definition-tray">
    <rect x="108" y="692" width="528" height="96" rx="12" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="4" stroke-linejoin="round"/>
    <!-- Tray outer bolts -->
    <circle cx="115" cy="698" r="2.2" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="1.5"/>
    <circle cx="629" cy="698" r="2.2" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="1.5"/>
    <circle cx="115" cy="782" r="2.2" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="1.5"/>
    <circle cx="629" cy="782" r="2.2" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="1.5"/>

    <!-- Slot 0: (1, 2, 3) Rank 1 < 2 < 3 (target slot) -->
    <g id="permutation-definition-slot-0">
      <rect id="permutation-definition-slot-0-rim" x="118" y="700" width="78" height="80" rx="7" fill="var(--sk-accent-soft)" stroke="var(--sk-accent)" stroke-width="3.5"/>
      <line x1="126" y1="739" x2="188" y2="739" stroke="var(--sk-accent)" stroke-width="2" stroke-linecap="round"/>
      <g id="permutation-definition-slot-0-bars" fill="var(--sk-accent)">
        <rect x="130" y="727" width="14" height="9" rx="2.5"/>
        <rect x="150" y="718" width="14" height="18" rx="2.5"/>
        <rect x="170" y="709" width="14" height="27" rx="2.5"/>
      </g>
    </g>

    <!-- Slot 1: (1, 3, 2) -->
    <g id="permutation-definition-slot-1">
      <rect x="204" y="700" width="78" height="80" rx="7" fill="var(--sk-card)" stroke="var(--sk-pale-border)" stroke-width="2.5"/>
      <line x1="212" y1="739" x2="274" y2="739" stroke="var(--sk-pale-border)" stroke-width="2" stroke-linecap="round"/>
      <g fill="var(--sk-pale-border)">
        <rect x="216" y="727" width="14" height="9" rx="2.5"/>
        <rect x="236" y="709" width="14" height="27" rx="2.5"/>
        <rect x="256" y="718" width="14" height="18" rx="2.5"/>
      </g>
    </g>

    <!-- Slot 2: (2, 1, 3) -->
    <g id="permutation-definition-slot-2">
      <rect x="290" y="700" width="78" height="80" rx="7" fill="var(--sk-card)" stroke="var(--sk-pale-border)" stroke-width="2.5"/>
      <line x1="298" y1="739" x2="360" y2="739" stroke="var(--sk-pale-border)" stroke-width="2" stroke-linecap="round"/>
      <g fill="var(--sk-pale-border)">
        <rect x="302" y="718" width="14" height="18" rx="2.5"/>
        <rect x="322" y="727" width="14" height="9" rx="2.5"/>
        <rect x="342" y="709" width="14" height="27" rx="2.5"/>
      </g>
    </g>

    <!-- Slot 3: (2, 3, 1) -->
    <g id="permutation-definition-slot-3">
      <rect x="376" y="700" width="78" height="80" rx="7" fill="var(--sk-card)" stroke="var(--sk-pale-border)" stroke-width="2.5"/>
      <line x1="384" y1="739" x2="446" y2="739" stroke="var(--sk-pale-border)" stroke-width="2" stroke-linecap="round"/>
      <g fill="var(--sk-pale-border)">
        <rect x="388" y="718" width="14" height="18" rx="2.5"/>
        <rect x="408" y="709" width="14" height="27" rx="2.5"/>
        <rect x="428" y="727" width="14" height="9" rx="2.5"/>
      </g>
    </g>

    <!-- Slot 4: (3, 1, 2) -->
    <g id="permutation-definition-slot-4">
      <rect x="462" y="700" width="78" height="80" rx="7" fill="var(--sk-card)" stroke="var(--sk-pale-border)" stroke-width="2.5"/>
      <line x1="470" y1="739" x2="532" y2="739" stroke="var(--sk-pale-border)" stroke-width="2" stroke-linecap="round"/>
      <g fill="var(--sk-pale-border)">
        <rect x="474" y="709" width="14" height="27" rx="2.5"/>
        <rect x="494" y="727" width="14" height="9" rx="2.5"/>
        <rect x="514" y="718" width="14" height="18" rx="2.5"/>
      </g>
    </g>

    <!-- Slot 5: (3, 2, 1) -->
    <g id="permutation-definition-slot-5">
      <rect x="548" y="700" width="78" height="80" rx="7" fill="var(--sk-card)" stroke="var(--sk-pale-border)" stroke-width="2.5"/>
      <line x1="556" y1="739" x2="618" y2="739" stroke="var(--sk-pale-border)" stroke-width="2" stroke-linecap="round"/>
      <g fill="var(--sk-pale-border)">
        <rect x="560" y="709" width="14" height="27" rx="2.5"/>
        <rect x="580" y="718" width="14" height="18" rx="2.5"/>
        <rect x="600" y="727" width="14" height="9" rx="2.5"/>
      </g>
    </g>
  </g>

  <!-- Label plate directly beneath Slot 0 -->
  <g id="permutation-definition-slot-0-label-group">
    <rect id="permutation-definition-slot-0-label-plate" x="114" y="806" width="302" height="42" rx="9" fill="var(--sk-card)" stroke="var(--sk-blue-line)" stroke-width="2.5"/>
    <text id="permutation-definition-slot-0-label" x="265" y="839" text-anchor="middle" font-family="inherit" font-size="43" font-weight="650" fill="var(--sk-navy)">Rank 1 &lt; 2 &lt; 3</text>
  </g>

  <!-- Fraction and entropy recorder bezel -->
  <g id="permutation-definition-recorder">
    <!-- Subtle side cooling fins -->
    <rect x="953" y="716" width="6" height="12" rx="2" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="2"/>
    <rect x="953" y="736" width="6" height="12" rx="2" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="2"/>
    <rect x="953" y="792" width="6" height="12" rx="2" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="2"/>
    <rect x="953" y="812" width="6" height="12" rx="2" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="2"/>
    <!-- Main housing -->
    <rect x="660" y="692" width="294" height="156" rx="14" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="4" stroke-linejoin="round"/>
    <!-- Corner housing bolts -->
    <circle cx="670" cy="702" r="3" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="1.8"/>
    <circle cx="944" cy="702" r="3" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="1.8"/>
    <circle cx="670" cy="838" r="3" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="1.8"/>
    <circle cx="944" cy="838" r="3" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="1.8"/>

    <!-- Upper display: fraction p -->
    <rect id="permutation-definition-frac-window" x="678" y="702" width="258" height="62" rx="8" fill="var(--sk-card)" stroke="var(--sk-blue-line)" stroke-width="2.5"/>
    <text id="permutation-definition-frac-text" x="807" y="752" text-anchor="middle" font-family="inherit" font-size="56" font-weight="650" fill="var(--sk-navy)">p = –</text>

    <!-- Connector link from p window to H window -->
    <g id="permutation-definition-pipe-link">
      <rect x="795" y="764" width="24" height="12" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="2"/>
      <polygon points="801,767 813,767 807,774" fill="var(--sk-blue-line)"/>
    </g>

    <!-- Lower display: entropy H -->
    <rect id="permutation-definition-h-window" x="678" y="776" width="258" height="62" rx="8" fill="var(--sk-card)" stroke="var(--sk-blue-line)" stroke-width="2.5"/>
    <text id="permutation-definition-h-text" x="807" y="826" text-anchor="middle" font-family="inherit" font-size="56" font-weight="650" fill="var(--sk-navy)">H = –</text>
  </g>

  <!-- Sliding three-pin stamp carriage (rest position over Triple 1: indices 1, 2, 3 at x = 246, 360, 474) -->
  <g id="permutation-definition-stamp" transform="translate(0 0)">
    <!-- Dashed rank slope connecting the 3 pin contact points -->
    <polyline id="permutation-definition-rank-line" points="246,584 360,538 474,492" fill="none" stroke="var(--sk-accent)" stroke-width="3.5" stroke-dasharray="10 8" stroke-linecap="round" stroke-linejoin="round"/>

    <!-- Three telescoping ribbed pins (clipped cleanly below crossbar y = 318) -->
    <g id="permutation-definition-pins" clip-path="url(#permutation-definition-pin-clip)">
      <!-- Pin 1 (Rank 1, lowest tip at y = 584, foot bottom at y = 572) -->
      <g id="permutation-definition-pin-1" transform="translate(246 572)">
        <rect x="-6" y="-310" width="12" height="298" rx="3" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="3"/>
        <path d="M -5 -30 L 5 -30 M -5 -48 L 5 -48 M -5 -66 L 5 -66 M -5 -84 L 5 -84 M -5 -102 L 5 -102 M -5 -120 L 5 -120 M -5 -138 L 5 -138 M -5 -156 L 5 -156 M -5 -174 L 5 -174 M -5 -192 L 5 -192 M -5 -210 L 5 -210 M -5 -228 L 5 -228 M -5 -246 L 5 -246 M -5 -264 L 5 -264" stroke="var(--sk-pale-border)" stroke-width="2" stroke-linecap="round"/>
        <rect x="-17" y="-12" width="34" height="12" rx="3.5" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="3" stroke-linejoin="round"/>
        <line id="permutation-definition-pin-1-tip" x1="-14" y1="-2" x2="14" y2="-2" stroke="var(--sk-accent)" stroke-width="3" stroke-linecap="round"/>
        <circle cx="0" cy="-6" r="2" fill="var(--sk-card)"/>
      </g>

      <!-- Pin 2 (Rank 2, middle tip at y = 538, foot bottom at y = 526) -->
      <g id="permutation-definition-pin-2" transform="translate(360 526)">
        <rect x="-6" y="-310" width="12" height="298" rx="3" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="3"/>
        <path d="M -5 -30 L 5 -30 M -5 -48 L 5 -48 M -5 -66 L 5 -66 M -5 -84 L 5 -84 M -5 -102 L 5 -102 M -5 -120 L 5 -120 M -5 -138 L 5 -138 M -5 -156 L 5 -156 M -5 -174 L 5 -174 M -5 -192 L 5 -192 M -5 -210 L 5 -210 M -5 -228 L 5 -228 M -5 -246 L 5 -246 M -5 -264 L 5 -264" stroke="var(--sk-pale-border)" stroke-width="2" stroke-linecap="round"/>
        <rect x="-17" y="-12" width="34" height="12" rx="3.5" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="3" stroke-linejoin="round"/>
        <line id="permutation-definition-pin-2-tip" x1="-14" y1="-2" x2="14" y2="-2" stroke="var(--sk-accent)" stroke-width="3" stroke-linecap="round"/>
        <circle cx="-5" cy="-6" r="2" fill="var(--sk-card)"/>
        <circle cx="5" cy="-6" r="2" fill="var(--sk-card)"/>
      </g>

      <!-- Pin 3 (Rank 3, highest tip at y = 492, foot bottom at y = 480) -->
      <g id="permutation-definition-pin-3" transform="translate(474 480)">
        <rect x="-6" y="-310" width="12" height="298" rx="3" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="3"/>
        <path d="M -5 -30 L 5 -30 M -5 -48 L 5 -48 M -5 -66 L 5 -66 M -5 -84 L 5 -84 M -5 -102 L 5 -102 M -5 -120 L 5 -120 M -5 -138 L 5 -138 M -5 -156 L 5 -156 M -5 -174 L 5 -174 M -5 -192 L 5 -192 M -5 -210 L 5 -210 M -5 -228 L 5 -228 M -5 -246 L 5 -246 M -5 -264 L 5 -264" stroke="var(--sk-pale-border)" stroke-width="2" stroke-linecap="round"/>
        <rect x="-17" y="-12" width="34" height="12" rx="3.5" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="3" stroke-linejoin="round"/>
        <line id="permutation-definition-pin-3-tip" x1="-14" y1="-2" x2="14" y2="-2" stroke="var(--sk-accent)" stroke-width="3" stroke-linecap="round"/>
        <circle cx="-7" cy="-6" r="2" fill="var(--sk-card)"/>
        <circle cx="0" cy="-6" r="2" fill="var(--sk-card)"/>
        <circle cx="7" cy="-6" r="2" fill="var(--sk-card)"/>
      </g>
    </g>

    <!-- Label stanchions bolting plate onto carriage -->
    <rect x="304" y="280" width="10" height="12" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="2.5"/>
    <rect x="406" y="280" width="10" height="12" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="2.5"/>

    <!-- Machined crossbar carriage body holding bushings and guide rollers -->
    <path d="M 212 296 Q 212 287 221 287 L 499 287 Q 508 287 508 296 L 508 311 Q 508 319 500 319 L 220 319 Q 212 319 212 311 Z" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="4" stroke-linejoin="round"/>
    <rect x="224" y="303" width="272" height="10" rx="3" fill="var(--sk-pale)" stroke="var(--sk-pale-border)" stroke-width="2"/>

    <!-- Three pin bushing collars along the bottom of the crossbar -->
    <rect x="233" y="313" width="26" height="9" rx="2.5" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="2.5"/>
    <rect x="347" y="313" width="26" height="9" rx="2.5" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="2.5"/>
    <rect x="461" y="313" width="26" height="9" rx="2.5" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="2.5"/>

    <!-- Token drop nozzle beside center bushing -->
    <polygon id="permutation-definition-nozzle" points="295,319 313,319 309,330 299,330" fill="var(--sk-accent-soft)" stroke="var(--sk-navy)" stroke-width="2.5" stroke-linejoin="round"/>

    <!-- Guide rollers riding along the overhead rail -->
    <g id="permutation-definition-roller-1" transform="translate(232 295)">
      <circle r="7.5" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="2.5"/>
      <line x1="-4.5" y1="0" x2="4.5" y2="0" stroke="var(--sk-card)" stroke-width="1.8" stroke-linecap="round"/>
      <circle r="2" fill="var(--sk-card)"/>
    </g>
    <g id="permutation-definition-roller-2" transform="translate(360 295)">
      <circle r="7.5" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="2.5"/>
      <line x1="-4.5" y1="0" x2="4.5" y2="0" stroke="var(--sk-card)" stroke-width="1.8" stroke-linecap="round"/>
      <circle r="2" fill="var(--sk-card)"/>
    </g>
    <g id="permutation-definition-roller-3" transform="translate(488 295)">
      <circle r="7.5" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="2.5"/>
      <line x1="-4.5" y1="0" x2="4.5" y2="0" stroke="var(--sk-card)" stroke-width="1.8" stroke-linecap="round"/>
      <circle r="2" fill="var(--sk-card)"/>
    </g>

    <!-- Cheek corner bolts -->
    <circle cx="220" cy="311" r="2.5" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="1.8"/>
    <circle cx="500" cy="311" r="2.5" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="1.8"/>

    <!-- Moving white label plate for the bracket -->
    <rect id="permutation-definition-stamp-plate" x="140" y="237" width="440" height="46" rx="10" fill="var(--sk-card)" stroke="var(--sk-blue-line)" stroke-width="3"/>
    <text x="360" y="272" text-anchor="middle" font-family="inherit" font-size="43" font-weight="650" fill="var(--sk-navy)">Three-sample group</text>
  </g>

  <!-- Stacked tokens in Slot 0 and falling token in flight (populated by scene.js setup) -->
  <g id="permutation-definition-tokens"></g>
  </g>
</svg>
`;
