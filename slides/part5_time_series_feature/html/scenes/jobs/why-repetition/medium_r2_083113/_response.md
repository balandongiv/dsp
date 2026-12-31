JavaScript
FILE: scene.svg.js
const ART = `<svg id="why-repetition-svg" viewBox="0 236 1920 628" width="1920" height="628" xmlns="http://www.w3.org/2000/svg">
  <defs>
    <clipPath id="why-repetition-viewport-clip">
      <rect x="0" y="236" width="1920" height="628"/>
    </clipPath>
    <clipPath id="why-repetition-strip-clip">
      <rect id="why-repetition-strip-clip-rect" x="0" y="526" width="994" height="100"/>
    </clipPath>
    <clipPath id="why-repetition-trace-clip">
      <rect id="why-repetition-trace-clip-rect" x="0" y="530" width="992" height="92"/>
    </clipPath>

    <!-- Reusable Detailed Clinic Door -->
    <g id="why-repetition-door-unit">
      <!-- Outer frame jambs and lintel -->
      <rect x="0" y="348" width="196" height="434" rx="4" fill="var(--sk-pale-strong)" stroke="var(--sk-blue-line)" stroke-width="4" stroke-linejoin="round"/>
      <!-- Inner door leaf -->
      <rect x="14" y="362" width="168" height="420" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="3.5" stroke-linejoin="round"/>
      <!-- Two-tone vertical stile -->
      <rect x="14" y="362" width="22" height="420" fill="var(--sk-pale)"/>
      <!-- Upper frosted observation window -->
      <rect x="44" y="394" width="108" height="148" rx="4" fill="var(--sk-pale)" stroke="var(--sk-blue-line)" stroke-width="3" stroke-linejoin="round"/>
      <rect x="52" y="402" width="92" height="132" rx="2" fill="var(--sk-pale-strong)" stroke="var(--sk-pale-border)" stroke-width="2"/>
      <!-- Flat window glass lines -->
      <line x1="64" y1="436" x2="94" y2="412" stroke="var(--sk-card)" stroke-width="3" stroke-linecap="round"/>
      <line x1="72" y1="454" x2="112" y2="422" stroke="var(--sk-card)" stroke-width="2.5" stroke-linecap="round"/>
      <!-- Lower recessed panel -->
      <rect x="44" y="574" width="108" height="114" rx="3" fill="var(--sk-pale)" stroke="var(--sk-pale-border)" stroke-width="2.5"/>
      <!-- Metal kickplate with rivets -->
      <rect x="18" y="718" width="160" height="60" fill="var(--sk-pale-strong)" stroke="var(--sk-blue-line)" stroke-width="2.5"/>
      <circle cx="28" cy="728" r="2.5" fill="var(--sk-blue-line)"/>
      <circle cx="168" cy="728" r="2.5" fill="var(--sk-blue-line)"/>
      <circle cx="28" cy="768" r="2.5" fill="var(--sk-blue-line)"/>
      <circle cx="168" cy="768" r="2.5" fill="var(--sk-blue-line)"/>
      <!-- Lever handle and escutcheon -->
      <rect x="148" y="572" width="18" height="44" rx="4" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="2.5"/>
      <circle cx="157" cy="604" r="2.5" fill="var(--sk-navy)"/>
      <path d="M157 586 L128 586 C124 586 124 594 128 594 L157 594 Z" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2.5" stroke-linejoin="round"/>
      <!-- Barrel hinges -->
      <rect x="10" y="408" width="8" height="24" rx="2" fill="var(--sk-blue-line)" stroke="var(--sk-navy)" stroke-width="2"/>
      <rect x="10" y="566" width="8" height="24" rx="2" fill="var(--sk-blue-line)" stroke="var(--sk-navy)" stroke-width="2"/>
      <rect x="10" y="704" width="8" height="24" rx="2" fill="var(--sk-blue-line)" stroke="var(--sk-navy)" stroke-width="2"/>
      <!-- Hydraulic door closer -->
      <rect x="34" y="370" width="46" height="14" rx="3" fill="var(--sk-pale-strong)" stroke="var(--sk-blue-line)" stroke-width="2"/>
      <path d="M78 377 L112 362 L134 374" fill="none" stroke="var(--sk-blue-line)" stroke-width="2.5" stroke-linecap="round" stroke-linejoin="round"/>
      <!-- Room sign plaque beside door -->
      <rect x="212" y="446" width="42" height="30" rx="4" fill="var(--sk-card)" stroke="var(--sk-blue-line)" stroke-width="2.5"/>
      <line x1="222" y1="457" x2="244" y2="457" stroke="var(--sk-pale-border)" stroke-width="3" stroke-linecap="round"/>
      <line x1="222" y1="466" x2="238" y2="466" stroke="var(--sk-pale-border)" stroke-width="2.5" stroke-linecap="round"/>
    </g>

    <!-- Reusable Ceiling Light Fixture -->
    <g id="why-repetition-light-unit">
      <rect x="0" y="242" width="210" height="22" rx="4" fill="var(--sk-card)" stroke="var(--sk-blue-line)" stroke-width="3"/>
      <rect x="12" y="248" width="186" height="10" rx="2" fill="var(--sk-pale)"/>
      <line x1="74" y1="248" x2="74" y2="258" stroke="var(--sk-pale-border)" stroke-width="2"/>
      <line x1="136" y1="248" x2="136" y2="258" stroke="var(--sk-pale-border)" stroke-width="2"/>
      <circle cx="6" cy="253" r="2" fill="var(--sk-blue-line)"/>
      <circle cx="204" cy="253" r="2" fill="var(--sk-blue-line)"/>
    </g>

    <!-- Reusable Handrail Wall Bracket -->
    <g id="why-repetition-rail-bracket">
      <rect x="-8" y="592" width="16" height="26" rx="3" fill="var(--sk-pale-strong)" stroke="var(--sk-blue-line)" stroke-width="2.5"/>
      <circle cx="0" cy="598" r="2" fill="var(--sk-navy)"/>
      <circle cx="0" cy="612" r="2" fill="var(--sk-navy)"/>
      <path d="M0 605 L0 622 L8 622" fill="none" stroke="var(--sk-navy)" stroke-width="3" stroke-linecap="round" stroke-linejoin="round"/>
    </g>

    <!-- Reusable Corridor Background Architecture (1920px seamless tile) -->
    <g id="why-repetition-corridor-arch">
      <!-- Upper clinic wall -->
      <rect x="0" y="236" width="1920" height="546" fill="#f2f6fb"/>
      <!-- Ceiling soffit band -->
      <rect x="0" y="236" width="1920" height="36" fill="var(--sk-pale)"/>
      <line x1="0" y1="272" x2="1920" y2="272" stroke="var(--sk-pale-border)" stroke-width="3"/>
      <!-- Subtle vertical wall panel joints -->
      <line x1="420" y1="272" x2="420" y2="782" stroke="var(--sk-pale-strong)" stroke-width="2.5"/>
      <line x1="1060" y1="272" x2="1060" y2="782" stroke="var(--sk-pale-strong)" stroke-width="2.5"/>
      <line x1="1700" y1="272" x2="1700" y2="782" stroke="var(--sk-pale-strong)" stroke-width="2.5"/>
      <!-- Lower dado wall band -->
      <rect x="0" y="612" width="1920" height="170" fill="var(--sk-pale)"/>
      <line x1="0" y1="612" x2="1920" y2="612" stroke="var(--sk-pale-border)" stroke-width="2.5"/>
      <!-- Ceiling lights -->
      <use href="#why-repetition-light-unit" x="155" y="0"/>
      <use href="#why-repetition-light-unit" x="795" y="0"/>
      <use href="#why-repetition-light-unit" x="1435" y="0"/>
      <!-- Clinic doors -->
      <use href="#why-repetition-door-unit" x="120" y="0"/>
      <use href="#why-repetition-door-unit" x="760" y="0"/>
      <use href="#why-repetition-door-unit" x="1460" y="0"/>
      <!-- Clinic wall notice board between door 1 and door 2 -->
      <g id="why-repetition-notice-board" transform="translate(462 432)">
        <rect x="0" y="0" width="218" height="126" rx="6" fill="var(--sk-card)" stroke="var(--sk-blue-line)" stroke-width="3.5"/>
        <rect x="10" y="10" width="198" height="106" rx="3" fill="var(--sk-pale)" stroke="var(--sk-pale-border)" stroke-width="2"/>
        <!-- Pinned paper sheets -->
        <rect x="24" y="24" width="68" height="78" rx="2" fill="var(--sk-card)" stroke="var(--sk-pale-border)" stroke-width="2"/>
        <circle cx="58" cy="30" r="3.5" fill="var(--sk-blue-mid)"/>
        <line x1="34" y1="44" x2="82" y2="44" stroke="var(--sk-pale-border)" stroke-width="2.5" stroke-linecap="round"/>
        <line x1="34" y1="56" x2="78" y2="56" stroke="var(--sk-pale-border)" stroke-width="2.5" stroke-linecap="round"/>
        <line x1="34" y1="68" x2="72" y2="68" stroke="var(--sk-pale-border)" stroke-width="2.5" stroke-linecap="round"/>
        <rect x="106" y="28" width="84" height="54" rx="2" fill="var(--sk-card)" stroke="var(--sk-pale-border)" stroke-width="2"/>
        <circle cx="148" cy="34" r="3.5" fill="var(--sk-blue-band)"/>
        <path d="M116 66 L132 52 L148 60 L166 44 L180 54" fill="none" stroke="var(--sk-blue-line)" stroke-width="2.5" stroke-linecap="round" stroke-linejoin="round"/>
      </g>
      <!-- Continuous clinic handrail (breaks across door openings cleanly) -->
      <g id="why-repetition-handrails">
        <!-- Segment 1: 0..108 -->
        <use href="#why-repetition-rail-bracket" x="48" y="0"/>
        <rect x="0" y="618" width="108" height="14" rx="4" fill="var(--sk-card)" stroke="var(--sk-blue-line)" stroke-width="3"/>
        <line x1="4" y1="622" x2="104" y2="622" stroke="var(--sk-pale-strong)" stroke-width="3"/>
        <!-- Segment 2: 332..748 -->
        <use href="#why-repetition-rail-bracket" x="392" y="0"/>
        <use href="#why-repetition-rail-bracket" x="540" y="0"/>
        <use href="#why-repetition-rail-bracket" x="688" y="0"/>
        <rect x="332" y="618" width="416" height="14" rx="6" fill="var(--sk-card)" stroke="var(--sk-blue-line)" stroke-width="3"/>
        <line x1="338" y1="622" x2="742" y2="622" stroke="var(--sk-pale-strong)" stroke-width="3"/>
        <!-- Segment 3: 972..1448 -->
        <use href="#why-repetition-rail-bracket" x="1032" y="0"/>
        <use href="#why-repetition-rail-bracket" x="1210" y="0"/>
        <use href="#why-repetition-rail-bracket" x="1388" y="0"/>
        <rect x="972" y="618" width="476" height="14" rx="6" fill="var(--sk-card)" stroke="var(--sk-blue-line)" stroke-width="3"/>
        <line x1="978" y1="622" x2="1442" y2="622" stroke="var(--sk-pale-strong)" stroke-width="3"/>
        <!-- Segment 4: 1672..1920 -->
        <use href="#why-repetition-rail-bracket" x="1742" y="0"/>
        <use href="#why-repetition-rail-bracket" x="1874" y="0"/>
        <rect x="1672" y="618" width="248" height="14" rx="4" fill="var(--sk-card)" stroke="var(--sk-blue-line)" stroke-width="3"/>
        <line x1="1678" y1="622" x2="1916" y2="622" stroke="var(--sk-pale-strong)" stroke-width="3"/>
      </g>
      <!-- Baseboard molding -->
      <rect x="0" y="762" width="1920" height="20" fill="var(--sk-pale-strong)" stroke="var(--sk-blue-line)" stroke-width="3"/>
      <line x1="0" y1="768" x2="1920" y2="768" stroke="var(--sk-pale-border)" stroke-width="2"/>
      <!-- Corridor floor -->
      <rect x="0" y="782" width="1920" height="82" fill="var(--sk-pale)"/>
      <line x1="0" y1="782" x2="1920" y2="782" stroke="var(--sk-navy)" stroke-width="4"/>
      <!-- Floor walkway guide line -->
      <line x1="0" y1="838" x2="1920" y2="838" stroke="var(--sk-pale-border)" stroke-width="2.5"/>
    </g>

    <!-- Reusable Bench + Waiting Visitor + Potted Plant -->
    <g id="why-repetition-waiting-bench">
      <!-- Ground shadows -->
      <ellipse cx="144" cy="792" rx="134" ry="8" fill="var(--sk-pale-strong)"/>
      <ellipse cx="332" cy="792" rx="34" ry="6" fill="var(--sk-pale-strong)"/>

      <!-- Clinic Bench -->
      <g id="why-repetition-bench-frame">
        <!-- Back legs and rear support posts -->
        <path d="M44 654 L44 788 M244 654 L244 788" fill="none" stroke="var(--sk-navy)" stroke-width="6" stroke-linecap="round"/>
        <!-- Front legs -->
        <path d="M58 726 L58 790 M230 726 L230 790" fill="none" stroke="var(--sk-navy)" stroke-width="6" stroke-linecap="round"/>
        <!-- Horizontal crossbar -->
        <line x1="44" y1="756" x2="244" y2="756" stroke="var(--sk-blue-line)" stroke-width="4.5" stroke-linecap="round"/>
        <!-- Foot caps -->
        <rect x="38" y="784" width="12" height="6" rx="2" fill="var(--sk-blue-deep)"/>
        <rect x="52" y="786" width="12" height="6" rx="2" fill="var(--sk-blue-deep)"/>
        <rect x="224" y="786" width="12" height="6" rx="2" fill="var(--sk-blue-deep)"/>
        <rect x="238" y="784" width="12" height="6" rx="2" fill="var(--sk-blue-deep)"/>
        <!-- Backrest slats -->
        <rect x="24" y="646" width="240" height="22" rx="5" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="3.5"/>
        <rect x="24" y="674" width="240" height="22" rx="5" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="3.5"/>
        <!-- Backrest bolts -->
        <circle cx="44" cy="657" r="2.5" fill="var(--sk-navy)"/>
        <circle cx="244" cy="657" r="2.5" fill="var(--sk-navy)"/>
        <circle cx="44" cy="685" r="2.5" fill="var(--sk-navy)"/>
        <circle cx="244" cy="685" r="2.5" fill="var(--sk-navy)"/>
        <!-- Bench seat deck -->
        <rect x="18" y="714" width="252" height="16" rx="5" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="3.5"/>
        <rect x="20" y="724" width="248" height="6" rx="2" fill="var(--sk-pale-strong)"/>
      </g>

      <!-- Waiting Visitor seated on bench -->
      <g id="why-repetition-visitor">
        <!-- Far leg & shoe -->
        <path d="M126 706 L166 710 L174 774 L156 774 L148 724 L118 722 Z" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="3" stroke-linejoin="round"/>
        <path d="M156 774 L188 776 C194 776 196 786 190 788 L154 788 Z" fill="var(--sk-blue-deep)" stroke="var(--sk-navy)" stroke-width="3" stroke-linejoin="round"/>
        <!-- Near leg & shoe -->
        <path d="M108 706 L156 710 C164 711 168 716 168 724 L166 776 L146 776 L144 728 L104 726 Z" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="3.5" stroke-linejoin="round"/>
        <path d="M144 776 L178 778 C184 778 186 788 180 790 L142 790 Z" fill="var(--sk-navy)" stroke="var(--sk-navy)" stroke-width="3" stroke-linejoin="round"/>
        <line x1="144" y1="786" x2="180" y2="786" stroke="var(--sk-pale-strong)" stroke-width="2.5"/>
        <!-- Seated torso -->
        <path d="M88 614 C84 646 84 686 92 712 L134 712 C140 682 140 644 132 614 Z" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="3.5" stroke-linejoin="round"/>
        <!-- Cardigan lapel & seam -->
        <path d="M114 614 L126 654 L122 712" fill="none" stroke="var(--sk-blue-line)" stroke-width="2.5" stroke-linecap="round"/>
        <path d="M106 614 L120 626 L128 614" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="2.5" stroke-linejoin="round"/>
        <!-- Neck and head -->
        <rect x="104" y="594" width="16" height="22" rx="4" fill="#f2f6fb" stroke="var(--sk-navy)" stroke-width="3"/>
        <path d="M98 564 C98 548 128 548 130 568 C132 578 134 584 130 590 C126 598 110 600 102 592 C98 586 98 574 98 564 Z" fill="#f2f6fb" stroke="var(--sk-navy)" stroke-width="3.5" stroke-linejoin="round"/>
        <!-- Visitor hair -->
        <path d="M96 574 C94 552 108 544 124 548 C132 550 134 558 130 562 C122 560 112 562 108 570 C104 576 104 584 100 584 Z" fill="var(--sk-navy)"/>
        <!-- Eye & ear -->
        <circle cx="122" cy="572" r="2.2" fill="var(--sk-navy)"/>
        <path d="M104 574 C100 574 100 582 104 582" fill="none" stroke="var(--sk-navy)" stroke-width="2"/>
        <!-- Arm & hands holding a folder/book -->
        <path d="M102 628 L112 674 L148 680 L146 694 L102 688 C96 686 92 680 92 672 L88 632 Z" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="3.5" stroke-linejoin="round"/>
        <polygon points="142,664 174,654 182,684 150,694" fill="var(--sk-pale)" stroke="var(--sk-blue-line)" stroke-width="3" stroke-linejoin="round"/>
        <circle cx="152" cy="684" r="7" fill="#f2f6fb" stroke="var(--sk-navy)" stroke-width="2.5"/>
      </g>

      <!-- Potted Clinic Plant -->
      <g id="why-repetition-plant-pot" transform="translate(332 786)">
        <!-- Saucer -->
        <rect x="-28" y="-8" width="56" height="8" rx="3" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="3"/>
        <!-- Ceramic pot -->
        <polygon points="-24,-8 24,-8 30,-68 -30,-68" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="3.5" stroke-linejoin="round"/>
        <polygon points="4,-8 24,-8 30,-68 10,-68" fill="var(--sk-pale)"/>
        <!-- Pot rim -->
        <rect x="-34" y="-78" width="68" height="12" rx="4" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="3.5"/>
        <!-- Soil line -->
        <ellipse cx="0" cy="-78" rx="26" ry="4" fill="var(--sk-blue-deep)"/>
        <!-- Foliage stems and veined leaves -->
        <g class="why-repetition-plant-foliage">
          <path d="M0 -78 Q-4 -118 -14 -156 M0 -78 Q6 -124 18 -164 M0 -78 Q-2 -110 -32 -128 M0 -78 Q8 -108 32 -124" fill="none" stroke="var(--sk-navy)" stroke-width="3" stroke-linecap="round"/>
          <!-- Leaf 1 (far left) -->
          <path d="M-32 -128 C-56 -136 -56 -110 -34 -106 C-20 -104 -18 -120 -32 -128 Z" fill="var(--sk-pale-strong)" stroke="var(--sk-blue-line)" stroke-width="3" stroke-linejoin="round"/>
          <!-- Leaf 2 (upper left) -->
          <path d="M-14 -156 C-42 -176 -38 -144 -14 -136 C-2 -132 -2 -148 -14 -156 Z" fill="var(--sk-pale)" stroke="var(--sk-blue-line)" stroke-width="3" stroke-linejoin="round"/>
          <!-- Leaf 3 (top center) -->
          <path d="M0 -138 C-14 -176 16 -188 18 -150 C18 -134 4 -128 0 -138 Z" fill="var(--sk-pale-strong)" stroke="var(--sk-blue-line)" stroke-width="3" stroke-linejoin="round"/>
          <!-- Leaf 4 (upper right) -->
          <path d="M18 -164 C46 -178 46 -144 20 -138 C8 -136 8 -154 18 -164 Z" fill="var(--sk-pale)" stroke="var(--sk-blue-line)" stroke-width="3" stroke-linejoin="round"/>
          <!-- Leaf 5 (far right) -->
          <path d="M32 -124 C58 -134 56 -104 32 -102 C18 -102 18 -118 32 -124 Z" fill="var(--sk-pale-strong)" stroke="var(--sk-blue-line)" stroke-width="3" stroke-linejoin="round"/>
          <!-- Leaf 6 (center front) -->
          <path d="M-6 -108 C-26 -132 14 -142 12 -108 C10 -96 -2 -98 -6 -108 Z" fill="var(--sk-card)" stroke="var(--sk-blue-line)" stroke-width="3" stroke-linejoin="round"/>
        </g>
      </g>
    </g>
  </defs>

  <!-- Main Viewport Clipped Group -->
  <g id="why-repetition-scene-root" clip-path="url(#why-repetition-viewport-clip)">

    <!-- 1. Scrolling Clinic Corridor (two 1920px seamless tiles) -->
    <g id="why-repetition-corridor-layer">
      <g id="why-repetition-tile-a" transform="translate(0 0)">
        <use href="#why-repetition-corridor-arch"/>
        <use href="#why-repetition-waiting-bench" x="1030" y="0"/>
        <g id="why-repetition-floor-marks-a"></g>
      </g>
      <g id="why-repetition-tile-b" transform="translate(1920 0)">
        <use href="#why-repetition-corridor-arch"/>
        <use href="#why-repetition-waiting-bench" x="1030" y="0"/>
        <g id="why-repetition-floor-marks-b"></g>
      </g>
    </g>

    <!-- 2. Unscaled Paper Strip & Live Trace (Visible in Steps 2 & 3 only) -->
    <g id="why-repetition-strip-group" display="none">
      <!-- Strip drop edge / flat backing shadow -->
      <rect x="0" y="534" width="994" height="94" fill="var(--sk-pale-strong)" opacity="0.7"/>
      <!-- Main white paper strip -->
      <g clip-path="url(#why-repetition-strip-clip)">
        <rect x="0" y="528" width="994" height="94" fill="var(--sk-card)"/>
        <!-- Faint top & bottom sprocket guide bands -->
        <line x1="0" y1="540" x2="994" y2="540" stroke="var(--sk-pale-strong)" stroke-width="1.5"/>
        <line x1="0" y1="610" x2="994" y2="610" stroke="var(--sk-pale-strong)" stroke-width="1.5"/>
        <!-- Center unscaled baseline -->
        <line x1="0" y1="575" x2="994" y2="575" stroke="var(--sk-pale-border)" stroke-width="2" stroke-dasharray="8 8"/>
        <!-- Scrolling paper tractor-feed perforations (populated in setup) -->
        <g id="why-repetition-strip-perfs"></g>
        <!-- Step 3 active span highlight band -->
        <rect id="why-repetition-span-highlight" x="300" y="530" width="189" height="90" fill="var(--sk-accent-soft)" opacity="0"/>
        <!-- Unscaled acceleration trace -->
        <g clip-path="url(#why-repetition-trace-clip)">
          <path id="why-repetition-trace-path" d="" fill="none" stroke="var(--sk-accent)" stroke-width="4.5" stroke-linecap="round" stroke-linejoin="round"/>
        </g>
        <!-- Step 3 sweep cursor line inside strip -->
        <line id="why-repetition-sweep-line" x1="300" y1="530" x2="300" y2="620" stroke="var(--sk-accent)" stroke-width="3" stroke-dasharray="6 4" opacity="0"/>
        <circle id="why-repetition-sweep-dot" cx="300" cy="575" r="6" fill="var(--sk-accent)" stroke="var(--sk-card)" stroke-width="2.5" opacity="0"/>
        <!-- Peak markers for Step 3 bracket alignment -->
        <circle id="why-repetition-peak-dot-1" cx="300" cy="548" r="6.5" fill="var(--sk-card)" stroke="var(--sk-accent)" stroke-width="3.5" opacity="0"/>
        <circle id="why-repetition-peak-dot-2" cx="489" cy="548" r="6.5" fill="var(--sk-card)" stroke="var(--sk-accent)" stroke-width="3.5" opacity="0"/>
      </g>
      <!-- Crisp top and bottom borders of paper strip -->
      <line x1="0" y1="528" x2="994" y2="528" stroke="var(--sk-navy)" stroke-width="4"/>
      <line x1="0" y1="622" x2="994" y2="622" stroke="var(--sk-navy)" stroke-width="4"/>
      <!-- Live recording stylus at waist sensor exit -->
      <g id="why-repetition-stylus" transform="translate(992 575)">
        <line x1="0" y1="-44" x2="0" y2="44" stroke="var(--sk-pale-border)" stroke-width="2"/>
        <circle id="why-repetition-stylus-dot" cx="0" cy="0" r="7" fill="var(--sk-accent)" stroke="var(--sk-navy)" stroke-width="3"/>
      </g>
    </g>

    <!-- 3. Step and Stride Bracket (Visible in Step 3 only) -->
    <g id="why-repetition-bracket-group" display="none">
      <!-- Vertical dashed guides from peaks down to bracket -->
      <line id="why-repetition-guide-1" x1="300" y1="622" x2="300" y2="668" stroke="var(--sk-accent)" stroke-width="2.5" stroke-dasharray="5 5"/>
      <line id="why-repetition-guide-2" x1="489" y1="622" x2="489" y2="668" stroke="var(--sk-accent)" stroke-width="2.5" stroke-dasharray="5 5"/>
      <!-- Dynamic caliper bracket path -->
      <path id="why-repetition-bracket-path" d="M300 648 L300 676 L489 676 L489 648" fill="none" stroke="var(--sk-navy)" stroke-width="4.5" stroke-linecap="round" stroke-linejoin="round"/>
      <!-- Accent inner bar on bracket -->
      <line id="why-repetition-bracket-accent" x1="308" y1="676" x2="481" y2="676" stroke="var(--sk-accent)" stroke-width="4.5" stroke-linecap="round"/>
      <!-- Center pointer tick down to label plate -->
      <line id="why-repetition-bracket-tick" x1="394" y1="676" x2="394" y2="706" stroke="var(--sk-navy)" stroke-width="3.5" stroke-linecap="round"/>
      <!-- Label plate: Step and stride -->
      <g id="why-repetition-step-label-group" transform="translate(320 706)">
        <rect x="0" y="0" width="340" height="56" rx="12" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="3.5"/>
        <text x="170" y="42" text-anchor="middle" font-family="inherit" font-weight="650" font-size="40" fill="var(--sk-navy)">Step and stride</text>
      </g>
    </g>

    <!-- 4. Hero Walker (500 px high: y = 338..838, centered at x = 1040) -->
    <g id="why-repetition-walker-root">
      <!-- Ground shadow -->
      <ellipse id="why-repetition-walker-shadow" cx="1040" cy="842" rx="108" ry="11" fill="var(--sk-pale-strong)"/>

      <!-- Far Arm (behind torso) -->
      <g id="why-repetition-far-arm">
        <g id="why-repetition-far-upper-arm">
          <path d="M-18 -8 C-20 26 -18 76 -14 106 L14 106 C18 76 20 26 18 -8 C16 -22 -16 -22 -18 -8 Z" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="4" stroke-linejoin="round"/>
          <!-- Sleeve cuff seam -->
          <line x1="-14" y1="92" x2="14" y2="92" stroke="var(--sk-blue-line)" stroke-width="2.5"/>
        </g>
        <g id="why-repetition-far-forearm">
          <path d="M-13 0 L-10 88 L10 88 L13 0 Z" fill="#f2f6fb" stroke="var(--sk-navy)" stroke-width="4" stroke-linejoin="round"/>
          <!-- Hand -->
          <path d="M-10 88 C-12 104 -6 116 4 116 C12 116 14 104 12 88 Z" fill="#f2f6fb" stroke="var(--sk-navy)" stroke-width="3.5" stroke-linejoin="round"/>
          <path d="M8 92 C16 96 16 106 8 106" fill="none" stroke="var(--sk-navy)" stroke-width="2.5" stroke-linecap="round"/>
        </g>
      </g>

      <!-- Far Leg (behind torso) -->
      <g id="why-repetition-far-leg">
        <g id="why-repetition-far-thigh">
          <path d="M-24 -8 C-28 36 -24 94 -18 132 L18 132 C24 94 26 36 22 -8 Z" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="4.5" stroke-linejoin="round"/>
          <line x1="2" y1="14" x2="0" y2="124" stroke="var(--sk-blue-deep)" stroke-width="2.5" stroke-linecap="round"/>
        </g>
        <g id="why-repetition-far-shin">
          <path d="M-17 0 L-14 114 L14 114 L17 0 Z" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="4.5" stroke-linejoin="round"/>
          <!-- Trouser cuff & sock -->
          <line x1="-15" y1="104" x2="15" y2="104" stroke="var(--sk-navy)" stroke-width="2.5"/>
          <rect x="-11" y="114" width="22" height="12" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="3"/>
          <!-- Far walking shoe -->
          <g id="why-repetition-far-shoe" transform="translate(0 124)">
            <path d="M-18 -4 L16 -4 L46 6 C54 8 56 16 50 18 L-20 18 C-24 18 -24 4 -18 -4 Z" fill="var(--sk-blue-deep)" stroke="var(--sk-navy)" stroke-width="4" stroke-linejoin="round"/>
            <line x1="-20" y1="13" x2="50" y2="13" stroke="var(--sk-card)" stroke-width="3.5" stroke-linecap="round"/>
            <line x1="16" y1="-1" x2="26" y2="3" stroke="var(--sk-pale-strong)" stroke-width="2.5" stroke-linecap="round"/>
            <line x1="22" y1="2" x2="32" y2="6" stroke="var(--sk-pale-strong)" stroke-width="2.5" stroke-linecap="round"/>
          </g>
        </g>
      </g>

      <!-- Torso, Head, Belt & Waist Sensor (moves with vertical bob) -->
      <g id="why-repetition-upper-body" transform="translate(1040 578)">
        <!-- Torso Jacket / Shirt -->
        <g id="why-repetition-torso">
          <path d="M-36 -148 C-20 -160 22 -160 36 -144 C44 -102 44 -40 36 16 L-36 16 C-44 -38 -44 -102 -36 -148 Z" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="4.5" stroke-linejoin="round"/>
          <!-- Two-tone back/side panel -->
          <path d="M-36 -148 C-24 -155 -10 -156 -4 -152 L-10 16 L-36 16 C-44 -38 -44 -102 -36 -148 Z" fill="var(--sk-pale)"/>
          <!-- Collar -->
          <path d="M-16 -156 L12 -156 L22 -136 L2 -142 L-18 -138 Z" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="3.5" stroke-linejoin="round"/>
          <!-- Front zipper & chest pocket -->
          <line x1="22" y1="-136" x2="24" y2="14" stroke="var(--sk-blue-line)" stroke-width="2.5" stroke-linecap="round"/>
          <rect x="0" y="-108" width="20" height="22" rx="3" fill="var(--sk-pale)" stroke="var(--sk-blue-line)" stroke-width="2.5"/>
          <line x1="2" y1="-102" x2="18" y2="-102" stroke="var(--sk-blue-line)" stroke-width="2"/>
          <!-- Waist belt wrap -->
          <rect x="-41" y="-14" width="82" height="22" rx="5" fill="var(--sk-navy)" stroke="var(--sk-navy)" stroke-width="3"/>
          <line x1="-38" y1="-3" x2="38" y2="-3" stroke="var(--sk-blue-line)" stroke-width="2" stroke-dasharray="5 5"/>
          <!-- Belt buckle at front -->
          <rect x="20" y="-17" width="16" height="28" rx="3" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="3"/>
          <line x1="28" y1="-13" x2="28" y2="7" stroke="var(--sk-navy)" stroke-width="2.5"/>
        </g>

        <!-- Head & Neck -->
        <g id="why-repetition-head" transform="translate(2 -156)">
          <!-- Neck -->
          <path d="M-12 6 L-12 -24 L14 -24 L16 6 Z" fill="#f2f6fb" stroke="var(--sk-navy)" stroke-width="4" stroke-linejoin="round"/>
          <!-- Sculpted profile head -->
          <path d="M-24 -54 C-24 -84 22 -86 28 -58 C30 -50 35 -44 35 -40 C35 -36 30 -35 28 -33 C29 -27 28 -22 23 -19 C16 -14 -4 -14 -16 -22 C-24 -28 -24 -42 -24 -54 Z" fill="#f2f6fb" stroke="var(--sk-navy)" stroke-width="4.5" stroke-linejoin="round"/>
          <!-- Layered Hair -->
          <path d="M-26 -48 C-30 -76 -10 -90 16 -84 C28 -81 34 -72 30 -64 C20 -66 8 -66 -2 -58 C-8 -52 -10 -40 -16 -38 C-22 -36 -25 -42 -26 -48 Z" fill="var(--sk-navy)" stroke="var(--sk-navy)" stroke-width="3" stroke-linejoin="round"/>
          <path d="M-14 -72 C-2 -78 12 -78 22 -72" fill="none" stroke="var(--sk-blue-line)" stroke-width="2.5" stroke-linecap="round"/>
          <!-- Eye, eyebrow, mouth, ear -->
          <circle cx="18" cy="-49" r="3" fill="var(--sk-navy)"/>
          <path d="M13 -56 L24 -55" fill="none" stroke="var(--sk-navy)" stroke-width="2.5" stroke-linecap="round"/>
          <path d="M20 -27 C24 -26 27 -27 28 -28" fill="none" stroke="var(--sk-navy)" stroke-width="2.5" stroke-linecap="round"/>
          <path d="M-10 -48 C-16 -48 -16 -34 -8 -34" fill="#f2f6fb" stroke="var(--sk-navy)" stroke-width="3" stroke-linecap="round"/>
        </g>

        <!-- Waist Sensor mounted at lumbar belt (orange hero focal point!) -->
        <g id="why-repetition-waist-sensor" transform="translate(-44 -3)">
          <!-- Belt clip bracket -->
          <rect x="10" y="-15" width="12" height="30" rx="3" fill="var(--sk-blue-deep)" stroke="var(--sk-navy)" stroke-width="3"/>
          <!-- Sensor main housing -->
          <rect x="-14" y="-21" width="32" height="42" rx="6" fill="var(--sk-accent-soft)" stroke="var(--sk-navy)" stroke-width="4" stroke-linejoin="round"/>
          <!-- Orange active face -->
          <rect x="-10" y="-16" width="22" height="32" rx="4" fill="var(--sk-accent)" stroke="var(--sk-navy)" stroke-width="2.5"/>
          <!-- Recessed lens / status indicator -->
          <rect x="-6" y="-8" width="14" height="16" rx="3" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2"/>
          <circle id="why-repetition-sensor-led" cx="1" cy="0" r="3.5" fill="var(--sk-accent)"/>
          <!-- Corner screws -->
          <circle cx="-8" cy="-14" r="1.6" fill="var(--sk-navy)"/>
          <circle cx="10" cy="-14" r="1.6" fill="var(--sk-navy)"/>
          <circle cx="-8" cy="14" r="1.6" fill="var(--sk-navy)"/>
          <circle cx="10" cy="14" r="1.6" fill="var(--sk-navy)"/>
          <!-- Rear strip output guide lip -->
          <rect x="-19" y="-12" width="6" height="24" rx="2" fill="var(--sk-navy)"/>
        </g>
      </g>

      <!-- Near Leg (in front of torso) -->
      <g id="why-repetition-near-leg">
        <g id="why-repetition-near-thigh">
          <path d="M-26 -8 C-30 36 -26 94 -20 132 L20 132 C26 94 28 36 24 -8 Z" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="4.5" stroke-linejoin="round"/>
          <!-- Pocket seam and trouser crease -->
          <path d="M8 -2 C12 16 14 26 22 30" fill="none" stroke="var(--sk-navy)" stroke-width="2.5" stroke-linecap="round"/>
          <line x1="2" y1="22" x2="0" y2="124" stroke="var(--sk-blue-band)" stroke-width="2.5" stroke-linecap="round"/>
        </g>
        <g id="why-repetition-near-shin">
          <path d="M-19 0 L-15 114 L15 114 L19 0 Z" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="4.5" stroke-linejoin="round"/>
          <!-- Cuffed hem & sock -->
          <line x1="-16" y1="104" x2="16" y2="104" stroke="var(--sk-navy)" stroke-width="2.5"/>
          <rect x="-11" y="114" width="22" height="12" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="3"/>
          <!-- Near walking shoe -->
          <g id="why-repetition-near-shoe" transform="translate(0 124)">
            <path d="M-19 -4 L16 -4 L48 6 C56 8 58 16 52 18 L-21 18 C-25 18 -25 4 -19 -4 Z" fill="var(--sk-blue-deep)" stroke="var(--sk-navy)" stroke-width="4" stroke-linejoin="round"/>
            <!-- Heel counter & midsole -->
            <path d="M-19 -2 L-4 -2 L-4 13 L-21 13 Z" fill="var(--sk-blue-band)"/>
            <line x1="-21" y1="13" x2="52" y2="13" stroke="var(--sk-card)" stroke-width="3.5" stroke-linecap="round"/>
            <!-- Laces -->
            <line x1="16" y1="-1" x2="26" y2="3" stroke="var(--sk-card)" stroke-width="2.5" stroke-linecap="round"/>
            <line x1="22" y1="2" x2="32" y2="6" stroke="var(--sk-card)" stroke-width="2.5" stroke-linecap="round"/>
            <line x1="28" y1="5" x2="38" y2="9" stroke="var(--sk-card)" stroke-width="2.5" stroke-linecap="round"/>
          </g>
        </g>
      </g>

      <!-- Near Arm (in front of torso) -->
      <g id="why-repetition-near-arm">
        <g id="why-repetition-near-upper-arm">
          <path d="M-20 -8 C-22 28 -20 76 -15 106 L15 106 C20 76 22 28 20 -8 C18 -24 -18 -24 -20 -8 Z" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="4.5" stroke-linejoin="round"/>
          <!-- Sleeve highlight seam & cuff -->
          <line x1="-10" y1="8" x2="-8" y2="94" stroke="var(--sk-pale-border)" stroke-width="2.5" stroke-linecap="round"/>
          <line x1="-15" y1="92" x2="15" y2="92" stroke="var(--sk-blue-line)" stroke-width="3"/>
        </g>
        <g id="why-repetition-near-forearm">
          <path d="M-13 0 L-10 88 L10 88 L13 0 Z" fill="#f2f6fb" stroke="var(--sk-navy)" stroke-width="4" stroke-linejoin="round"/>
          <!-- Wristwatch detail -->
          <rect x="-11" y="72" width="22" height="9" rx="2" fill="var(--sk-navy)"/>
          <rect x="-5" y="70" width="10" height="13" rx="2" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2"/>
          <!-- Hand -->
          <path d="M-10 88 C-12 104 -6 116 4 116 C12 116 14 104 12 88 Z" fill="#f2f6fb" stroke="var(--sk-navy)" stroke-width="3.5" stroke-linejoin="round"/>
          <path d="M8 92 C16 96 16 106 8 106" fill="none" stroke="var(--sk-navy)" stroke-width="2.5" stroke-linecap="round"/>
        </g>
      </g>
    </g>

    <!-- 5. Allowed Drawing Labels (all >= 40px, white plates, zero collisions) -->
    <g id="why-repetition-labels">
      <!-- Waist sensor label & dynamic leader -->
      <path id="why-repetition-sensor-leader" d="M966 486 L996 486 L996 552" fill="none" stroke="var(--sk-navy)" stroke-width="3.5" stroke-linecap="round" stroke-linejoin="round"/>
      <circle id="why-repetition-sensor-leader-dot" cx="996" cy="552" r="5" fill="var(--sk-accent)" stroke="var(--sk-navy)" stroke-width="2.5"/>
      <g id="why-repetition-waist-label-group" transform="translate(676 458)">
        <rect x="0" y="0" width="290" height="56" rx="12" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="3.5"/>
        <text x="145" y="42" text-anchor="middle" font-family="inherit" font-weight="650" font-size="40" fill="var(--sk-navy)">Waist sensor</text>
      </g>

      <!-- Schematic label (bottom right, clear of sentences & walker) -->
      <g id="why-repetition-schematic-label-group" transform="translate(1572 786)">
        <rect x="0" y="0" width="240" height="56" rx="12" fill="var(--sk-card)" stroke="var(--sk-pale-border)" stroke-width="3"/>
        <text x="120" y="42" text-anchor="middle" font-family="inherit" font-weight="650" font-size="40" fill="var(--sk-navy)">Schematic</text>
      </g>
    </g>

  </g>
</svg>`;

JavaScript
FILE: scene.js
Scene.register('why-repetition', {
  setup(api) {
    const svgNS = 'http://www.w3.org/2000/svg';
    const q = (id) => api.slide.querySelector('#' + id);

    // Core kinematic and visual constants
    this.STEP_PERIOD = 0.90;           // seconds per step
    this.STRIDE_PERIOD = 1.80;         // seconds per full stride (2 steps)
    this.CORRIDOR_SPEED = 210;         // px/s (exact stance-foot ground speed)
    this.STEP_PX = this.CORRIDOR_SPEED * this.STEP_PERIOD; // 189 px per step
    this.TILE_W = 1920;
    this.WALKER_X = 1040;
    this.HIP_BASE_Y = 588;
    this.ANKLE_GROUND_Y = 820;
    this.THIGH_LEN = 126;
    this.SHIN_LEN = 122;
    this.STRIP_RIGHT_X = 992;
    this.STRIP_CENTER_Y = 575;

    this.currentStep = 1;
    this.stepTimes = { 1: 0, 2: null, 3: null };

    // Cache DOM elements
    this.els = {
      tileA: q('why-repetition-tile-a'),
      tileB: q('why-repetition-tile-b'),
      floorMarksA: q('why-repetition-floor-marks-a'),
      floorMarksB: q('why-repetition-floor-marks-b'),
      stripGroup: q('why-repetition-strip-group'),
      stripClipRect: q('why-repetition-strip-clip-rect'),
      traceClipRect: q('why-repetition-trace-clip-rect'),
      stripPerfs: q('why-repetition-strip-perfs'),
      tracePath: q('why-repetition-trace-path'),
      spanHighlight: q('why-repetition-span-highlight'),
      sweepLine: q('why-repetition-sweep-line'),
      sweepDot: q('why-repetition-sweep-dot'),
      peakDot1: q('why-repetition-peak-dot-1'),
      peakDot2: q('why-repetition-peak-dot-2'),
      stylus: q('why-repetition-stylus'),
      stylusDot: q('why-repetition-stylus-dot'),
      bracketGroup: q('why-repetition-bracket-group'),
      guide1: q('why-repetition-guide-1'),
      guide2: q('why-repetition-guide-2'),
      bracketPath: q('why-repetition-bracket-path'),
      bracketAccent: q('why-repetition-bracket-accent'),
      bracketTick: q('why-repetition-bracket-tick'),
      stepLabelGroup: q('why-repetition-step-label-group'),
      walkerShadow: q('why-repetition-walker-shadow'),
      upperBody: q('why-repetition-upper-body'),
      head: q('why-repetition-head'),
      sensorLed: q('why-repetition-sensor-led'),
      sensorLeader: q('why-repetition-sensor-leader'),
      sensorLeaderDot: q('why-repetition-sensor-leader-dot'),
      farThigh: q('why-repetition-far-thigh'),
      farShin: q('why-repetition-far-shin'),
      farShoe: q('why-repetition-far-shoe'),
      nearThigh: q('why-repetition-near-thigh'),
      nearShin: q('why-repetition-near-shin'),
      nearShoe: q('why-repetition-near-shoe'),
      farUpperArm: q('why-repetition-far-upper-arm'),
      farForearm: q('why-repetition-far-forearm'),
      nearUpperArm: q('why-repetition-near-upper-arm'),
      nearForearm: q('why-repetition-near-forearm'),
    };

    // Build repeating clinic corridor floor marks on both tiles
    const buildFloorMarks = (parent) => {
      if (!parent) return;
      parent.textContent = '';
      const spacing = 192; // 10 evenly spaced marks per 1920px tile
      for (let x = 48; x < this.TILE_W; x += spacing) {
        const seam = document.createElementNS(svgNS, 'line');
        seam.setAttribute('x1', String(x));
        seam.setAttribute('y1', '782');
        seam.setAttribute('x2', String(x));
        seam.setAttribute('y2', '864');
        seam.setAttribute('stroke', 'var(--sk-pale-strong)');
        seam.setAttribute('stroke-width', '2.5');
        parent.appendChild(seam);

        const tick = document.createElementNS(svgNS, 'line');
        tick.setAttribute('x1', String(x));
        tick.setAttribute('y1', '828');
        tick.setAttribute('x2', String(x));
        tick.setAttribute('y2', '848');
        tick.setAttribute('stroke', 'var(--sk-blue-line)');
        tick.setAttribute('stroke-width', '3');
        tick.setAttribute('stroke-linecap', 'round');
        parent.appendChild(tick);

        const diamond = document.createElementNS(svgNS, 'polygon');
        diamond.setAttribute(
          'points',
          `${x},832 ${x + 6},838 ${x},844 ${x - 6},838`
        );
        diamond.setAttribute('fill', 'var(--sk-card)');
        diamond.setAttribute('stroke', 'var(--sk-blue-line)');
        diamond.setAttribute('stroke-width', '2');
        parent.appendChild(diamond);
      }
    };
    buildFloorMarks(this.els.floorMarksA);
    buildFloorMarks(this.els.floorMarksB);

    // Build scrolling tractor-feed perforations on the paper strip
    if (this.els.stripPerfs) {
      this.els.stripPerfs.textContent = '';
      this.PERF_SPACING = 36;
      for (let x = -36; x <= 1044; x += this.PERF_SPACING) {
        const topDot = document.createElementNS(svgNS, 'circle');
        topDot.setAttribute('cx', String(x));
        topDot.setAttribute('cy', '534');
        topDot.setAttribute('r', '2.3');
        topDot.setAttribute('fill', 'var(--sk-pale-border)');
        this.els.stripPerfs.appendChild(topDot);

        const botDot = document.createElementNS(svgNS, 'circle');
        botDot.setAttribute('cx', String(x));
        botDot.setAttribute('cy', '616');
        botDot.setAttribute('r', '2.3');
        botDot.setAttribute('fill', 'var(--sk-pale-border)');
        this.els.stripPerfs.appendChild(botDot);
      }
    }

    // Cache foliage groups inside the tiles for quiet air-current sway
    this.foliageEls = Array.from(
      api.slide.querySelectorAll('.why-repetition-plant-foliage')
    );
  },

  step(n, api) {
    this.currentStep = n;
    const now = typeof api.stepStarted === 'number' ? api.stepStarted : 0;
    this.stepTimes[n] = now;
    if (n < 2) {
      this.stepTimes[2] = null;
      this.stepTimes[3] = null;
    } else if (n < 3) {
      this.stepTimes[3] = null;
    } else if (this.stepTimes[2] === null) {
      // Jumped straight to step 3
      this.stepTimes[2] = now - 2;
    }
  },

  // Smoothstep helper
  smoothstep(edge0, edge1, x) {
    const u = Math.max(0, Math.min(1, (x - edge0) / (edge1 - edge0)));
    return u * u * (3 - 2 * u);
  },

  // Unscaled waist vertical acceleration trace as a function of continuous step count s
  // Peak occurs at integer s (in phase with each footfall); alternating even/odd step amplitude
  traceValue(s) {
    // Distance to nearest integer step
    const k = Math.round(s);
    const d = s - k;
    const isEven = (k % 2 === 0);
    // Primary step bump (Gaussian-like bell) + subtle natural dip & secondary harmonic
    const amp = isEven ? 31 : 25.5;
    const mainBump = amp * Math.exp(-(d * d) / 0.032);
    const preDip = -7.5 * Math.exp(-((d + 0.24) * (d + 0.24)) / 0.025);
    const postDip = -9.0 * Math.exp(-((d - 0.25) * (d - 0.25)) / 0.028);
    const gentleWave = 3.2 * Math.cos(2 * Math.PI * s);
    return mainBump + preDip + postDip + gentleWave;
  },

  // 2-link Inverse Kinematics for a human leg (knee bends forward, +X)
  solveLegIK(hipX, hipY, ankleX, ankleY) {
    const L1 = this.THIGH_LEN;
    const L2 = this.SHIN_LEN;
    const dx = ankleX - hipX;
    const dy = ankleY - hipY;
    let dist = Math.hypot(dx, dy);
    const maxDist = L1 + L2 - 2;
    const minDist = Math.abs(L1 - L2) + 4;
    if (dist > maxDist) dist = maxDist;
    if (dist < minDist) dist = minDist;

    const baseAngle = Math.atan2(dx, dy); // angle from +Y downward, + is forward (+X)
    const cosA = (L1 * L1 + dist * dist - L2 * L2) / (2 * L1 * dist);
    const alpha = Math.acos(Math.max(-1, Math.min(1, cosA)));
    // Knee bends forward (+X), so thigh swings slightly more forward than baseAngle
    const thighAngle = baseAngle + alpha;
    const kneeX = hipX + L1 * Math.sin(thighAngle);
    const kneeY = hipY + L1 * Math.cos(thighAngle);
    const shinAngle = Math.atan2(ankleX - kneeX, ankleY - kneeY);

    return {
      kneeX,
      kneeY,
      thighDeg: (-thighAngle * 180) / Math.PI,
      shinDeg: (-shinAngle * 180) / Math.PI,
    };
  },

  // Compute ankle trajectory for normalized stride phase u in [0, 1)
  // Stance phase u in [0, 0.55]: foot planted on ground, glides backward at exact corridor speed
  // Swing phase u in [0.55, 1.0]: foot lifts smoothly and swings forward
  legPose(u, hipX, hipY) {
    const stanceFrac = 0.55;
    const halfStride = (this.CORRIDOR_SPEED * this.STRIDE_PERIOD * stanceFrac) / 2; // ~103.95 px
    let ankleX, ankleY, footTiltDeg;

    if (u < stanceFrac) {
      const p = u / stanceFrac; // 0 -> 1
      ankleX = hipX + halfStride * (1 - 2 * p);
      ankleY = this.ANKLE_GROUND_Y;
      // Subtle heel-strike settle at start, slight heel-lift at push-off
      if (p < 0.12) {
        footTiltDeg = -14 * (1 - p / 0.12);
      } else if (p > 0.84) {
        const push = (p - 0.84) / 0.16;
        footTiltDeg = 18 * push;
        ankleY -= 6 * push;
      } else {
        footTiltDeg = 0;
      }
    } else {
      const q = (u - stanceFrac) / (1 - stanceFrac); // 0 -> 1
      const ease = q * q * (3 - 2 * q);
      ankleX = hipX + halfStride * (-1 + 2 * ease);
      const lift = Math.pow(Math.sin(Math.PI * q), 1.15);
      ankleY = this.ANKLE_GROUND_Y - 46 * lift;
      // Foot pitches down on toe-off, levels mid-swing, dorsiflexes for heel-strike
      footTiltDeg = 18 * (1 - q) - 14 * q;
    }

    const ik = this.solveLegIK(hipX, hipY, ankleX, ankleY);
    return {
      ...ik,
      footTiltDeg: footTiltDeg - ik.shinDeg,
    };
  },

  draw(api, t) {
    const els = this.els;
    const step = this.currentStep;

    // 1. Clinic corridor seamless scroll (right-to-left)
    const scrollX = (t * this.CORRIDOR_SPEED) % this.TILE_W;
    els.tileA.setAttribute('transform', `translate(${(-scrollX).toFixed(2)} 0)`);
    els.tileB.setAttribute('transform', `translate(${(this.TILE_W - scrollX).toFixed(2)} 0)`);

    // 2. Quiet independent movement: potted plant foliage gentle sway
    const swayDeg = 2.6 * Math.sin(t * 1.45) + 0.9 * Math.sin(t * 2.9);
    for (let i = 0; i < this.foliageEls.length; i++) {
      this.foliageEls[i].setAttribute(
        'transform',
        `rotate(${swayDeg.toFixed(2)} 0 -78)`
      );
    }

    // 3. Walker full-body gait cycle
    const stridePhase = (t / this.STRIDE_PERIOD) % 1;
    const stepCount = t / this.STEP_PERIOD; // continuous step index

    // Vertical hip/waist bob: 2 cycles per stride, synchronized with footfalls
    const bobY = -8.5 * Math.cos(2 * Math.PI * stepCount);
    const hipX = this.WALKER_X;
    const hipY = this.HIP_BASE_Y + bobY;

    // Subtle torso forward lean & breathing, gentle head counter-nod
    const torsoLean = 3.2 + 1.1 * Math.sin(2 * Math.PI * stepCount);
    const headNod = -1.6 * Math.sin(2 * Math.PI * stepCount) - 0.8 * Math.sin(t * 1.1);
    els.upperBody.setAttribute(
      'transform',
      `translate(${hipX} ${(hipY - 10).toFixed(2)}) rotate(${torsoLean.toFixed(2)})`
    );
    els.head.setAttribute(
      'transform',
      `translate(2 -156) rotate(${headNod.toFixed(2)})`
    );

    // Walker ground shadow expands slightly at double support
    const shadowRx = 104 + 12 * Math.cos(2 * Math.PI * stepCount);
    els.walkerShadow.setAttribute('rx', shadowRx.toFixed(1));

    // Waist sensor status LED flat pulse (step-locked)
    const ledPulse = Math.cos(2 * Math.PI * stepCount) > 0.45;
    els.sensorLed.setAttribute(
      'fill',
      ledPulse ? 'var(--sk-accent)' : 'var(--sk-accent-soft)'
    );

    // Dynamic leader line tip follows waist sensor bob cleanly
    const sensorTopY = hipY - 10 - 3 - 21;
    els.sensorLeader.setAttribute(
      'd',
      `M966 486 L996 486 L996 ${sensorTopY.toFixed(1)}`
    );
    els.sensorLeaderDot.setAttribute('cy', sensorTopY.toFixed(1));

    // Solve both legs (180 degrees out of phase)
    const nearLeg = this.legPose(stridePhase, hipX, hipY);
    const farLeg = this.legPose((stridePhase + 0.5) % 1, hipX, hipY);

    els.nearThigh.setAttribute(
      'transform',
      `translate(${hipX} ${hipY.toFixed(2)}) rotate(${nearLeg.thighDeg.toFixed(2)})`
    );
    els.nearShin.setAttribute(
      'transform',
      `translate(${nearLeg.kneeX.toFixed(2)} ${nearLeg.kneeY.toFixed(2)}) rotate(${nearLeg.shinDeg.toFixed(2)})`
    );
    els.nearShoe.setAttribute(
      'transform',
      `translate(0 124) rotate(${nearLeg.footTiltDeg.toFixed(2)})`
    );

    els.farThigh.setAttribute(
      'transform',
      `translate(${hipX} ${hipY.toFixed(2)}) rotate(${farLeg.thighDeg.toFixed(2)})`
    );
    els.farShin.setAttribute(
      'transform',
      `translate(${farLeg.kneeX.toFixed(2)} ${farLeg.kneeY.toFixed(2)}) rotate(${farLeg.shinDeg.toFixed(2)})`
    );
    els.farShoe.setAttribute(
      'transform',
      `translate(0 124) rotate(${farLeg.footTiltDeg.toFixed(2)})`
    );

    // Arms swing naturally in counter-phase to legs
    const shoulderX = hipX + 4;
    const shoulderY = hipY - 134;
    const armSwing = 24 * Math.sin(2 * Math.PI * stridePhase);
    const nearUpperDeg = armSwing;
    const nearElbowBend = -18 - 10 * Math.max(0, -Math.sin(2 * Math.PI * stridePhase));
    const nearElbowX = shoulderX - 102 * Math.sin((nearUpperDeg * Math.PI) / 180);
    const nearElbowY = shoulderY + 102 * Math.cos((nearUpperDeg * Math.PI) / 180);

    els.nearUpperArm.setAttribute(
      'transform',
      `translate(${shoulderX} ${shoulderY.toFixed(2)}) rotate(${nearUpperDeg.toFixed(2)})`
    );
    els.nearForearm.setAttribute(
      'transform',
      `translate(${nearElbowX.toFixed(2)} ${nearElbowY.toFixed(2)}) rotate(${(nearUpperDeg + nearElbowBend).toFixed(2)})`
    );

    const farUpperDeg = -armSwing;
    const farElbowBend = -18 - 10 * Math.max(0, Math.sin(2 * Math.PI * stridePhase));
    const farElbowX = shoulderX - 102 * Math.sin((farUpperDeg * Math.PI) / 180);
    const farElbowY = shoulderY + 102 * Math.cos((farUpperDeg * Math.PI) / 180);

    els.farUpperArm.setAttribute(
      'transform',
      `translate(${shoulderX} ${shoulderY.toFixed(2)}) rotate(${farUpperDeg.toFixed(2)})`
    );
    els.farForearm.setAttribute(
      'transform',
      `translate(${farElbowX.toFixed(2)} ${farElbowY.toFixed(2)}) rotate(${(farUpperDeg + farElbowBend).toFixed(2)})`
    );

    // 4. Unscaled Paper Strip & Live Trace (Steps 2 & 3 only)
    if (step >= 2) {
      els.stripGroup.setAttribute('display', 'inline');
      const tSince2 = this.stepTimes[2] !== null ? Math.max(0, t - this.stepTimes[2]) : 2;
      const reveal = this.smoothstep(0, 0.75, tSince2);
      const visibleW = Math.max(1, 994 * reveal);
      const clipX = 994 - visibleW;

      els.stripClipRect.setAttribute('x', clipX.toFixed(1));
      els.stripClipRect.setAttribute('width', visibleW.toFixed(1));
      els.traceClipRect.setAttribute('x', clipX.toFixed(1));
      els.traceClipRect.setAttribute('width', Math.max(1, visibleW - 2).toFixed(1));

      // Scroll paper perforations smoothly leftward
      const perfOffset = (t * this.CORRIDOR_SPEED) % this.PERF_SPACING;
      els.stripPerfs.setAttribute(
        'transform',
        `translate(${(-perfOffset).toFixed(2)} 0)`
      );

      // Build crisp continuous waveform path across x = 0..992
      let d = '';
      const stepX = 6;
      for (let x = 0; x <= this.STRIP_RIGHT_X; x += stepX) {
        const s = stepCount - (this.STRIP_RIGHT_X - x) / this.STEP_PX;
        const y = this.STRIP_CENTER_Y - this.traceValue(s);
        d += (x === 0 ? 'M' : 'L') + x + ' ' + y.toFixed(1) + ' ';
      }
      els.tracePath.setAttribute('d', d);

      // Update live recording stylus at sensor exit
      const liveY = this.STRIP_CENTER_Y - this.traceValue(stepCount);
      els.stylus.setAttribute(
        'transform',
        `translate(${this.STRIP_RIGHT_X} ${this.STRIP_CENTER_Y})`
      );
      els.stylusDot.setAttribute('cy', (liveY - this.STRIP_CENTER_Y).toFixed(1));
    } else {
      els.stripGroup.setAttribute('display', 'none');
    }

    // 5. Step & Stride Bracket and Sweep Cursor (Step 3 only)
    if (step >= 3) {
      els.bracketGroup.setAttribute('display', 'inline');
      const tSince3 = this.stepTimes[3] !== null ? Math.max(0, t - this.stepTimes[3]) : 1;
      const bracketAlpha = this.smoothstep(0, 0.5, tSince3);
      els.bracketGroup.setAttribute('opacity', bracketAlpha.toFixed(3));

      // Cycle smoothly between 1-step span (bump to next bump) and 1-stride span (across two bumps)
      // Each mode lasts ~3.6s (2 strides) with a smooth 0.6s transition
      const modeCycle = (tSince3 / 3.6) % 2;
      let spanSteps;
      if (modeCycle < 0.82) {
        spanSteps = 1;
      } else if (modeCycle < 1.0) {
        spanSteps = 1 + this.smoothstep(0.82, 1.0, modeCycle);
      } else if (modeCycle < 1.82) {
        spanSteps = 2;
      } else {
        spanSteps = 2 - this.smoothstep(1.82, 2.0, modeCycle);
      }

      // Anchor right peak to a scrolling bump positioned cleanly around x = 620..809
      const frac = stepCount - Math.floor(stepCount); // 0..1
      const rightPeakIdx = Math.floor(stepCount) - 1;
      const x2 = this.STRIP_RIGHT_X - (1 + frac) * this.STEP_PX; // ~614..803
      const x1 = x2 - spanSteps * this.STEP_PX;

      const s2 = rightPeakIdx;
      const s1 = rightPeakIdx - spanSteps;
      const y2 = this.STRIP_CENTER_Y - this.traceValue(s2);
      const y1 = this.STRIP_CENTER_Y - this.traceValue(s1);

      // Update span highlight inside paper strip
      els.spanHighlight.setAttribute('x', x1.toFixed(1));
      els.spanHighlight.setAttribute('width', Math.max(4, x2 - x1).toFixed(1));
      els.spanHighlight.setAttribute('opacity', (0.65 * bracketAlpha).toFixed(3));

      // Update sweep cursor gliding across the measured span
      const sweepProg = (tSince3 * 0.72) % 1;
      const sweepX = x1 + (x2 - x1) * sweepProg;
      const sweepS = stepCount - (this.STRIP_RIGHT_X - sweepX) / this.STEP_PX;
      const sweepY = this.STRIP_CENTER_Y - this.traceValue(sweepS);
      els.sweepLine.setAttribute('x1', sweepX.toFixed(1));
      els.sweepLine.setAttribute('x2', sweepX.toFixed(1));
      els.sweepLine.setAttribute('opacity', (0.9 * bracketAlpha).toFixed(3));
      els.sweepDot.setAttribute('cx', sweepX.toFixed(1));
      els.sweepDot.setAttribute('cy', sweepY.toFixed(1));
      els.sweepDot.setAttribute('opacity', bracketAlpha.toFixed(3));

      // Peak marker dots on the trace
      els.peakDot1.setAttribute('cx', x1.toFixed(1));
      els.peakDot1.setAttribute('cy', y1.toFixed(1));
      els.peakDot1.setAttribute('opacity', bracketAlpha.toFixed(3));
      els.peakDot2.setAttribute('cx', x2.toFixed(1));
      els.peakDot2.setAttribute('cy', y2.toFixed(1));
      els.peakDot2.setAttribute('opacity', bracketAlpha.toFixed(3));

      // Dashed vertical guides and dynamic caliper bracket below the strip
      els.guide1.setAttribute('x1', x1.toFixed(1));
      els.guide1.setAttribute('x2', x1.toFixed(1));
      els.guide2.setAttribute('x1', x2.toFixed(1));
      els.guide2.setAttribute('x2', x2.toFixed(1));

      els.bracketPath.setAttribute(
        'd',
        `M${x1.toFixed(1)} 644 L${x1.toFixed(1)} 674 L${x2.toFixed(1)} 674 L${x2.toFixed(1)} 644`
      );
      els.bracketAccent.setAttribute('x1', (x1 + 8).toFixed(1));
      els.bracketAccent.setAttribute('x2', (x2 - 8).toFixed(1));

      // Center tick & label plate follow the bracket smoothly within safe bounds
      const midX = (x1 + x2) * 0.5;
      els.bracketTick.setAttribute('x1', midX.toFixed(1));
      els.bracketTick.setAttribute('x2', midX.toFixed(1));

      const labelX = Math.max(120, Math.min(540, midX - 170));
      els.stepLabelGroup.setAttribute(
        'transform',
        `translate(${labelX.toFixed(1)} 706)`
      );
    } else {
      els.bracketGroup.setAttribute('display', 'none');
      els.spanHighlight.setAttribute('opacity', '0');
      els.sweepLine.setAttribute('opacity', '0');
      els.sweepDot.setAttribute('opacity', '0');
      els.peakDot1.setAttribute('opacity', '0');
      els.peakDot2.setAttribute('opacity', '0');
    }
  },

  dispose() {
    this.els = null;
    this.foliageEls = null;
  },
});

JSON