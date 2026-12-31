const ART = `<svg id="why-pattern-entropy-svg" viewBox="0 236 1920 628" width="1920" height="628" xmlns="http://www.w3.org/2000/svg" fill="none" stroke-linecap="round" stroke-linejoin="round">
  <defs>
    <clipPath id="why-pattern-entropy-screen-clip">
      <rect x="1160" y="652" width="146" height="90" rx="4"/>
    </clipPath>
    <clipPath id="why-pattern-entropy-attic-clip">
      <polygon points="96,784 1036,576 1036,844 96,844"/>
    </clipPath>
    <clipPath id="why-pattern-entropy-tray-clip">
      <rect x="1346" y="672" width="100" height="92" rx="3"/>
    </clipPath>
  </defs>

  <!-- Calm sky backdrop elements -->
  <g id="why-pattern-entropy-sky">
    <path d="M1260 326 Q1282 310 1310 314 Q1332 296 1368 304 Q1398 298 1418 318 Q1442 318 1450 334 H1244 Q1244 324 1260 326 Z" fill="var(--sk-card)" stroke="var(--sk-pale-border)" stroke-width="2.5"/>
    <path d="M1488 304 Q1502 294 1522 296 Q1538 286 1558 294 Q1574 294 1580 306 H1476 Q1476 300 1488 304 Z" fill="var(--sk-card)" stroke="var(--sk-pale-border)" stroke-width="2"/>
    <line x1="0" y1="858" x2="1920" y2="858" stroke="var(--sk-pale-border)" stroke-width="2.5"/>
  </g>

  <!-- Sun in upper right -->
  <g id="why-pattern-entropy-sun">
    <circle cx="1665" cy="375" r="49" fill="var(--sk-pale-strong)" stroke="var(--sk-pale-border)" stroke-width="2.5"/>
    <circle cx="1665" cy="375" r="36" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="4"/>
    <circle cx="1665" cy="375" r="24" fill="var(--sk-pale)" stroke="var(--sk-blue-line)" stroke-width="2.5"/>
  </g>

  <!-- Rotating sun corona ticks -->
  <g id="why-pattern-entropy-sun-corona" transform="translate(1665 375)">
    <line x1="0" y1="-54" x2="0" y2="-63" stroke="var(--sk-blue-line)" stroke-width="3.5"/>
    <line x1="27" y1="-47" x2="31.5" y2="-54.5" stroke="var(--sk-blue-line)" stroke-width="3"/>
    <line x1="47" y1="-27" x2="54.5" y2="-31.5" stroke="var(--sk-blue-line)" stroke-width="3.5"/>
    <line x1="54" y1="0" x2="63" y2="0" stroke="var(--sk-blue-line)" stroke-width="3"/>
    <line x1="47" y1="27" x2="54.5" y2="31.5" stroke="var(--sk-blue-line)" stroke-width="3.5"/>
    <line x1="27" y1="47" x2="31.5" y2="54.5" stroke="var(--sk-blue-line)" stroke-width="3"/>
    <line x1="0" y1="54" x2="0" y2="63" stroke="var(--sk-blue-line)" stroke-width="3.5"/>
    <line x1="-27" y1="47" x2="-31.5" y2="54.5" stroke="var(--sk-blue-line)" stroke-width="3"/>
    <line x1="-47" y1="27" x2="-54.5" y2="31.5" stroke="var(--sk-blue-line)" stroke-width="3.5"/>
    <line x1="-54" y1="0" x2="-63" y2="0" stroke="var(--sk-blue-line)" stroke-width="3"/>
    <line x1="-47" y1="-27" x2="-54.5" y2="-31.5" stroke="var(--sk-blue-line)" stroke-width="3.5"/>
    <line x1="-27" y1="-47" x2="-31.5" y2="-54.5" stroke="var(--sk-blue-line)" stroke-width="3"/>
  </g>

  <!-- Light rays traveling steadily from sun to PV panels -->
  <g id="why-pattern-entropy-light-rays">
    <line x1="1605" y1="404" x2="848" y2="574" stroke="var(--sk-pale-border)" stroke-width="2" stroke-dasharray="6 10"/>
    <line x1="1610" y1="412" x2="652" y2="618" stroke="var(--sk-pale-border)" stroke-width="2" stroke-dasharray="6 10"/>
    <line x1="1616" y1="420" x2="456" y2="661" stroke="var(--sk-pale-border)" stroke-width="2" stroke-dasharray="6 10"/>
    <line x1="1622" y1="428" x2="260" y2="704" stroke="var(--sk-pale-border)" stroke-width="2" stroke-dasharray="6 10"/>
    <g id="why-pattern-entropy-ray-pulses"></g>
  </g>

  <!-- House cross-section shell & attic room -->
  <g id="why-pattern-entropy-house-shell">
    <ellipse cx="535" cy="860" rx="545" ry="6" fill="var(--sk-pale-strong)"/>
    <!-- Attic back wall -->
    <polygon points="96,784 1036,576 1036,844 96,844" fill="var(--sk-pale)"/>
    <!-- Subtle vertical wall studs inside attic -->
    <g clip-path="url(#why-pattern-entropy-attic-clip)">
      <line x1="210" y1="580" x2="210" y2="844" stroke="var(--sk-pale-border)" stroke-width="2"/>
      <line x1="365" y1="580" x2="365" y2="844" stroke="var(--sk-pale-border)" stroke-width="2"/>
      <line x1="520" y1="580" x2="520" y2="844" stroke="var(--sk-pale-border)" stroke-width="2"/>
      <line x1="675" y1="580" x2="675" y2="844" stroke="var(--sk-pale-border)" stroke-width="2"/>
      <line x1="830" y1="580" x2="830" y2="844" stroke="var(--sk-pale-border)" stroke-width="2"/>
      <line x1="940" y1="580" x2="940" y2="844" stroke="var(--sk-pale-border)" stroke-width="2"/>
      <!-- Baseboard molding -->
      <rect x="96" y="832" width="940" height="12" fill="var(--sk-pale-strong)" stroke="var(--sk-pale-border)" stroke-width="2"/>
    </g>
    <!-- Left exterior cut wall -->
    <rect x="46" y="792" width="50" height="66" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="4"/>
    <path d="M56 804 L86 814 M56 818 L86 828 M56 832 L86 842" stroke="var(--sk-pale-border)" stroke-width="2"/>
    <!-- Right attic partition wall -->
    <rect x="1036" y="574" width="32" height="284" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="4"/>
    <line x1="1052" y1="582" x2="1052" y2="850" stroke="var(--sk-pale-border)" stroke-width="2"/>
    <rect x="1038" y="576" width="28" height="16" fill="var(--sk-card)" stroke="var(--sk-blue-line)" stroke-width="2"/>
    <rect x="1038" y="836" width="28" height="18" fill="var(--sk-card)" stroke="var(--sk-blue-line)" stroke-width="2"/>
    <!-- Attic floor deck & joist ends -->
    <rect x="46" y="844" width="1022" height="14" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="4"/>
    <rect x="145" y="846" width="18" height="10" fill="var(--sk-pale-strong)" stroke="var(--sk-blue-line)" stroke-width="2"/>
    <rect x="335" y="846" width="18" height="10" fill="var(--sk-pale-strong)" stroke="var(--sk-blue-line)" stroke-width="2"/>
    <rect x="525" y="846" width="18" height="10" fill="var(--sk-pale-strong)" stroke="var(--sk-blue-line)" stroke-width="2"/>
    <rect x="715" y="846" width="18" height="10" fill="var(--sk-pale-strong)" stroke="var(--sk-blue-line)" stroke-width="2"/>
    <rect x="905" y="846" width="18" height="10" fill="var(--sk-pale-strong)" stroke="var(--sk-blue-line)" stroke-width="2"/>
  </g>

  <!-- Small attic window on left side of back wall -->
  <g id="why-pattern-entropy-attic-window">
    <rect x="238" y="766" width="108" height="58" rx="3" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="3.5"/>
    <rect x="246" y="774" width="92" height="42" fill="var(--sk-pale)" stroke="var(--sk-blue-line)" stroke-width="2"/>
    <line x1="292" y1="774" x2="292" y2="816" stroke="var(--sk-blue-line)" stroke-width="2.5"/>
    <line x1="246" y1="795" x2="338" y2="795" stroke="var(--sk-blue-line)" stroke-width="2.5"/>
    <rect x="230" y="822" width="124" height="8" rx="2" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="3"/>
  </g>

  <!-- Attic timber framing: collar beam, struts, gusset plates -->
  <g id="why-pattern-entropy-attic-framing">
    <!-- Vertical post supporting right end of collar beam -->
    <rect x="910" y="758" width="22" height="86" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="3.5"/>
    <line x1="921" y1="766" x2="921" y2="836" stroke="var(--sk-pale-border)" stroke-width="2"/>
    <!-- Diagonal knee brace -->
    <polygon points="846,758 870,758 910,796 910,820" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="3.5"/>
    <!-- Left angled strut -->
    <polygon points="565,758 589,758 548,844 524,844" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="3.5"/>
    <!-- Horizontal attic collar beam -->
    <rect x="444" y="736" width="592" height="24" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="4"/>
    <line x1="464" y1="748" x2="1018" y2="748" stroke="var(--sk-pale-border)" stroke-width="2"/>
    <!-- Steel gusset plates with bolts -->
    <rect x="444" y="734" width="34" height="28" rx="2" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="3"/>
    <circle cx="454" cy="742" r="2.5" fill="var(--sk-navy)"/>
    <circle cx="468" cy="742" r="2.5" fill="var(--sk-navy)"/>
    <circle cx="454" cy="754" r="2.5" fill="var(--sk-navy)"/>
    <circle cx="468" cy="754" r="2.5" fill="var(--sk-navy)"/>
    <rect x="904" y="734" width="34" height="28" rx="2" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="3"/>
    <circle cx="914" cy="742" r="2.5" fill="var(--sk-navy)"/>
    <circle cx="928" cy="742" r="2.5" fill="var(--sk-navy)"/>
    <circle cx="914" cy="754" r="2.5" fill="var(--sk-navy)"/>
    <circle cx="928" cy="754" r="2.5" fill="var(--sk-navy)"/>
    <rect x="1008" y="734" width="28" height="28" rx="2" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="3"/>
    <circle cx="1018" cy="743" r="2.5" fill="var(--sk-navy)"/>
    <circle cx="1018" cy="753" r="2.5" fill="var(--sk-navy)"/>
  </g>

  <!-- Sleeping cat curled on the attic beam -->
  <g id="why-pattern-entropy-cat" transform="translate(768 736)">
    <!-- Soft contact shadow on beam -->
    <ellipse cx="44" cy="0" rx="48" ry="3.5" fill="var(--sk-pale-border)"/>
    <!-- Dangling tail animated independently -->
    <g id="why-pattern-entropy-cat-tail" transform="translate(86 -10)">
      <path d="M0 0 C18 2 24 18 16 34 C12 42 4 46 -2 42 C-7 38 -3 30 3 26 C8 22 6 12 -4 10 Z" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="3.5"/>
      <path d="M9 12 L16 14 M8 22 L15 24" stroke="var(--sk-blue-deep)" stroke-width="2.5"/>
    </g>
    <!-- Breathing torso group -->
    <g id="why-pattern-entropy-cat-body" transform="translate(46 0)">
      <path d="M-40 0 C-42 -28 -22 -44 6 -44 C30 -44 44 -28 42 -6 C42 0 36 0 28 0 Z" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="4"/>
      <!-- Soft belly / curled flank patch -->
      <path d="M-24 0 C-22 -14 -8 -22 10 -20 C22 -18 28 -10 26 0 Z" fill="var(--sk-pale)" stroke="var(--sk-blue-line)" stroke-width="2"/>
      <!-- Back tabby stripes -->
      <path d="M-8 -42 L-6 -32 M6 -43 L6 -31 M20 -39 L17 -29" stroke="var(--sk-blue-deep)" stroke-width="3"/>
    </g>
    <!-- Tucked front paws -->
    <ellipse cx="22" cy="-3" rx="11" ry="5" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="3"/>
    <ellipse cx="8" cy="-3" rx="9" ry="4.5" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="3"/>
    <!-- Cat head resting on paws -->
    <g id="why-pattern-entropy-cat-head" transform="translate(10 -18)">
      <!-- Ears -->
      <polygon points="-14,-10 -18,-26 -4,-18" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="3.5"/>
      <polygon points="-13,-13 -15,-21 -7,-17" fill="var(--sk-pale)"/>
      <polygon points="4,-16 14,-26 16,-8" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="3.5"/>
      <polygon points="7,-15 12,-21 13,-11" fill="var(--sk-pale)"/>
      <!-- Head silhouette -->
      <ellipse cx="0" cy="-2" rx="19" ry="15" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="3.8"/>
      <!-- Muzzle patch -->
      <ellipse cx="-5" cy="4" rx="10" ry="7" fill="var(--sk-pale)"/>
      <!-- Closed sleeping eyes -->
      <path d="M-12 -1 Q-8 3 -4 -1" stroke="var(--sk-navy)" stroke-width="2.5"/>
      <path d="M2 -1 Q6 3 10 -1" stroke="var(--sk-navy)" stroke-width="2.5"/>
      <!-- Tiny nose -->
      <polygon points="-6,3 -3,3 -4.5,5.5" fill="var(--sk-navy)"/>
      <!-- Whiskers -->
      <line x1="-15" y1="3" x2="-25" y2="1" stroke="var(--sk-navy)" stroke-width="1.8"/>
      <line x1="-15" y1="6" x2="-24" y2="7" stroke="var(--sk-navy)" stroke-width="1.8"/>
      <line x1="6" y1="4" x2="16" y2="3" stroke="var(--sk-navy)" stroke-width="1.8"/>
      <line x1="6" y1="7" x2="15" y2="8" stroke="var(--sk-navy)" stroke-width="1.8"/>
    </g>
  </g>

  <!-- Sloping roof assembly in local slope coordinates: origin (0,805), rotated -12.34 deg -->
  <g id="why-pattern-entropy-roof-assembly" transform="translate(0 805) rotate(-12.34)">
    <!-- Roof timber structure: rafter, fascia, gutter, sheathing, battens -->
    <g id="why-pattern-entropy-roof-structure">
      <!-- Gutter & fascia board at left eaves -->
      <path d="M-14 -16 H14 V22 H-6 Z" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="3.5"/>
      <path d="M-26 -14 C-26 2 -14 4 -10 -14 Z" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="3.5"/>
      <!-- Main sloping rafter -->
      <rect x="8" y="0" width="1076" height="24" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="4"/>
      <line x1="22" y1="12" x2="1068" y2="12" stroke="var(--sk-pale-border)" stroke-width="2"/>
      <!-- Roof sheathing deck -->
      <rect x="6" y="-8" width="1080" height="8" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="3"/>
      <!-- Cross-battens along slope -->
      <rect x="44" y="-14" width="12" height="6" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="2"/>
      <rect x="134" y="-14" width="12" height="6" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="2"/>
      <rect x="224" y="-14" width="12" height="6" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="2"/>
      <rect x="314" y="-14" width="12" height="6" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="2"/>
      <rect x="404" y="-14" width="12" height="6" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="2"/>
      <rect x="494" y="-14" width="12" height="6" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="2"/>
      <rect x="584" y="-14" width="12" height="6" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="2"/>
      <rect x="674" y="-14" width="12" height="6" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="2"/>
      <rect x="764" y="-14" width="12" height="6" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="2"/>
      <rect x="854" y="-14" width="12" height="6" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="2"/>
      <rect x="944" y="-14" width="12" height="6" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="2"/>
      <rect x="1034" y="-14" width="12" height="6" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="2"/>
    </g>

    <!-- Overlapping roof tiles -->
    <g id="why-pattern-entropy-roof-tiles">
      <path d="M10 -14 L98 -22 L102 -14 Z" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="3"/>
      <path d="M92 -14 L182 -22 L186 -14 Z" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="3"/>
      <path d="M176 -14 L266 -22 L270 -14 Z" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="3"/>
      <path d="M260 -14 L350 -22 L354 -14 Z" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="3"/>
      <path d="M344 -14 L434 -22 L438 -14 Z" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="3"/>
      <path d="M428 -14 L518 -22 L522 -14 Z" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="3"/>
      <path d="M512 -14 L602 -22 L606 -14 Z" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="3"/>
      <path d="M596 -14 L686 -22 L690 -14 Z" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="3"/>
      <path d="M680 -14 L770 -22 L774 -14 Z" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="3"/>
      <path d="M764 -14 L854 -22 L858 -14 Z" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="3"/>
      <path d="M848 -14 L938 -22 L942 -14 Z" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="3"/>
      <path d="M932 -14 L1022 -22 L1026 -14 Z" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="3"/>
      <path d="M1016 -14 L1078 -22 L1088 -12 L1084 0 H1072 L1068 -14 Z" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="3.5"/>
    </g>

    <!-- PV mounting hooks, bolts, and aluminum rail -->
    <g id="why-pattern-entropy-pv-mounts">
      <path d="M214 -10 V-30 H226" stroke="var(--sk-navy)" stroke-width="4"/>
      <path d="M364 -10 V-30 H376" stroke="var(--sk-navy)" stroke-width="4"/>
      <path d="M514 -10 V-30 H526" stroke="var(--sk-navy)" stroke-width="4"/>
      <path d="M664 -10 V-30 H676" stroke="var(--sk-navy)" stroke-width="4"/>
      <path d="M814 -10 V-30 H826" stroke="var(--sk-navy)" stroke-width="4"/>
      <path d="M934 -10 V-30 H946" stroke="var(--sk-navy)" stroke-width="4"/>
      <!-- Aluminum support rail -->
      <rect x="164" y="-34" width="816" height="8" rx="2" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="3"/>
      <circle cx="220" cy="-30" r="2.2" fill="var(--sk-navy)"/>
      <circle cx="370" cy="-30" r="2.2" fill="var(--sk-navy)"/>
      <circle cx="520" cy="-30" r="2.2" fill="var(--sk-navy)"/>
      <circle cx="670" cy="-30" r="2.2" fill="var(--sk-navy)"/>
      <circle cx="820" cy="-30" r="2.2" fill="var(--sk-navy)"/>
      <circle cx="940" cy="-30" r="2.2" fill="var(--sk-navy)"/>
    </g>

    <!-- Row of 4 photovoltaic panels with frames, cell grids, and clamps -->
    <g id="why-pattern-entropy-pv-array">
      <!-- Panel 1 -->
      <g id="why-pattern-entropy-pv-1">
        <rect x="174" y="-56" width="186" height="22" rx="2" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="3.8"/>
        <rect x="180" y="-52" width="174" height="14" fill="var(--sk-blue-band)"/>
        <rect x="180" y="-45" width="174" height="7" fill="var(--sk-blue-deep)"/>
        <path d="M209 -52 V-38 M238 -52 V-38 M267 -52 V-38 M296 -52 V-38 M325 -52 V-38 M180 -45 H354" stroke="var(--sk-pale-border)" stroke-width="1.6"/>
      </g>
      <!-- Panel 2 -->
      <g id="why-pattern-entropy-pv-2">
        <rect x="372" y="-56" width="186" height="22" rx="2" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="3.8"/>
        <rect x="378" y="-52" width="174" height="14" fill="var(--sk-blue-band)"/>
        <rect x="378" y="-45" width="174" height="7" fill="var(--sk-blue-deep)"/>
        <path d="M407 -52 V-38 M436 -52 V-38 M465 -52 V-38 M494 -52 V-38 M523 -52 V-38 M378 -45 H552" stroke="var(--sk-pale-border)" stroke-width="1.6"/>
      </g>
      <!-- Panel 3 -->
      <g id="why-pattern-entropy-pv-3">
        <rect x="570" y="-56" width="186" height="22" rx="2" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="3.8"/>
        <rect x="576" y="-52" width="174" height="14" fill="var(--sk-blue-band)"/>
        <rect x="576" y="-45" width="174" height="7" fill="var(--sk-blue-deep)"/>
        <path d="M605 -52 V-38 M634 -52 V-38 M663 -52 V-38 M692 -52 V-38 M721 -52 V-38 M576 -45 H750" stroke="var(--sk-pale-border)" stroke-width="1.6"/>
      </g>
      <!-- Panel 4 -->
      <g id="why-pattern-entropy-pv-4">
        <rect x="768" y="-56" width="186" height="22" rx="2" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="3.8"/>
        <rect x="774" y="-52" width="174" height="14" fill="var(--sk-blue-band)"/>
        <rect x="774" y="-45" width="174" height="7" fill="var(--sk-blue-deep)"/>
        <path d="M803 -52 V-38 M832 -52 V-38 M861 -52 V-38 M890 -52 V-38 M919 -52 V-38 M774 -45 H948" stroke="var(--sk-pale-border)" stroke-width="1.6"/>
      </g>
      <!-- End clamps and mid clamps -->
      <rect x="166" y="-58" width="8" height="26" rx="1.5" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="2.5"/>
      <rect x="361" y="-58" width="10" height="26" rx="1.5" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="2.5"/>
      <rect x="559" y="-58" width="10" height="26" rx="1.5" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="2.5"/>
      <rect x="757" y="-58" width="10" height="26" rx="1.5" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="2.5"/>
      <rect x="954" y="-58" width="8" height="26" rx="1.5" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="2.5"/>
    </g>

    <!-- Weatherproof roof cable gland penetration -->
    <g id="why-pattern-entropy-roof-gland">
      <path d="M982 -26 H1006 L1012 -14 H976 Z" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="3"/>
      <rect x="988" y="-32" width="12" height="8" rx="2" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2.5"/>
    </g>
  </g>

  <!-- Attic junction box on right partition wall -->
  <g id="why-pattern-entropy-junction-box">
    <!-- Mounting flanges -->
    <rect x="944" y="646" width="88" height="10" rx="2" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="2.5"/>
    <rect x="944" y="704" width="88" height="10" rx="2" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="2.5"/>
    <!-- Enclosure body -->
    <rect x="950" y="640" width="76" height="80" rx="6" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="4"/>
    <rect x="958" y="648" width="60" height="64" rx="3" fill="var(--sk-pale)" stroke="var(--sk-blue-line)" stroke-width="2.2"/>
    <!-- Hinges and latches -->
    <rect x="948" y="654" width="6" height="12" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="2"/>
    <rect x="948" y="694" width="6" height="12" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="2"/>
    <rect x="1022" y="672" width="6" height="16" rx="1" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="2"/>
    <!-- Corner screws & internal schematic terminal mark -->
    <circle cx="964" cy="654" r="2.2" fill="var(--sk-navy)"/>
    <circle cx="1012" cy="654" r="2.2" fill="var(--sk-navy)"/>
    <circle cx="964" cy="706" r="2.2" fill="var(--sk-navy)"/>
    <circle cx="1012" cy="706" r="2.2" fill="var(--sk-navy)"/>
    <rect x="974" y="668" width="28" height="24" rx="2" fill="var(--sk-card)" stroke="var(--sk-blue-line)" stroke-width="2"/>
    <line x1="980" y1="676" x2="996" y2="676" stroke="var(--sk-navy)" stroke-width="2"/>
    <line x1="980" y1="684" x2="996" y2="684" stroke="var(--sk-navy)" stroke-width="2"/>
    <!-- Top and right cable glands -->
    <rect x="981" y="630" width="14" height="10" rx="2" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="2.5"/>
    <rect x="1026" y="678" width="12" height="14" rx="2" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="2.5"/>
  </g>

  <!-- DC cable from PV array through roof, junction box, wall, into workbench instrument -->
  <g id="why-pattern-entropy-dc-cable">
    <!-- Roof-top jumper into flashing gland -->
    <path d="M936 566 C954 562 962 560 966 566" stroke="var(--sk-navy)" stroke-width="5"/>
    <!-- Attic drop from roof penetration into junction box top gland -->
    <path id="why-pattern-entropy-cable-seg1" d="M976 604 C982 616 988 620 988 630" stroke="var(--sk-navy)" stroke-width="5"/>
    <!-- Conduit from junction box through partition wall into Station 1 BNC -->
    <path id="why-pattern-entropy-cable-seg2" d="M1038 685 H1082 C1106 685 1106 715 1126 715 H1140" stroke="var(--sk-navy)" stroke-width="5"/>
    <!-- Wall penetration grommet -->
    <rect x="1064" y="677" width="10" height="16" rx="2" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2.5"/>
    <!-- Cable clips -->
    <rect x="1084" y="680" width="6" height="10" rx="1" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="2"/>
    <rect x="1116" y="710" width="6" height="10" rx="1" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="2"/>
    <!-- Animated current pulses along cable -->
    <g id="why-pattern-entropy-cable-pulses"></g>
  </g>

  <!-- Laboratory workbench on the right -->
  <g id="why-pattern-entropy-workbench">
    <ellipse cx="1505" cy="860" rx="382" ry="6" fill="var(--sk-pale-strong)"/>
    <!-- Back cross-bar & lower shelf -->
    <rect x="1166" y="838" width="676" height="10" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="3"/>
    <!-- Legs -->
    <rect x="1152" y="808" width="22" height="50" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="3.8"/>
    <rect x="1836" y="808" width="22" height="50" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="3.8"/>
    <!-- Rubber leveling feet -->
    <rect x="1148" y="852" width="30" height="6" rx="2" fill="var(--sk-navy)"/>
    <rect x="1832" y="852" width="30" height="6" rx="2" fill="var(--sk-navy)"/>
    <!-- Under-bench drawer -->
    <rect x="1352" y="808" width="306" height="26" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="3.5"/>
    <line x1="1478" y1="821" x2="1532" y2="821" stroke="var(--sk-navy)" stroke-width="4"/>
    <!-- Bench tabletop -->
    <rect x="1124" y="785" width="762" height="23" rx="4" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="4"/>
    <line x1="1132" y1="796" x2="1878" y2="796" stroke="var(--sk-pale-border)" stroke-width="2"/>
  </g>

  <!-- Station 1: Unscaled current trace strip recorder -->
  <g id="why-pattern-entropy-station-strip">
    <!-- Instrument feet -->
    <rect x="1160" y="779" width="18" height="6" rx="1.5" fill="var(--sk-navy)"/>
    <rect x="1288" y="779" width="18" height="6" rx="1.5" fill="var(--sk-navy)"/>
    <!-- BNC input connector on left -->
    <rect x="1138" y="709" width="10" height="12" rx="1.5" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="2.5"/>
    <!-- Main housing -->
    <rect x="1148" y="636" width="170" height="145" rx="8" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="4"/>
    <rect x="1154" y="642" width="158" height="133" rx="5" fill="var(--sk-pale)" stroke="var(--sk-pale-border)" stroke-width="2"/>
    <!-- Recessed strip screen -->
    <rect x="1160" y="652" width="146" height="90" rx="4" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="3"/>
    <!-- Subtle unscaled grid lines and segment divider -->
    <line x1="1160" y1="682" x2="1306" y2="682" stroke="var(--sk-pale-strong)" stroke-width="1.5"/>
    <line x1="1160" y1="712" x2="1306" y2="712" stroke="var(--sk-pale-strong)" stroke-width="1.5"/>
    <line x1="1233" y1="654" x2="1233" y2="740" stroke="var(--sk-pale-border)" stroke-width="2" stroke-dasharray="4 4"/>
    <!-- Clipped trace + cursor + Step 2 sampling window -->
    <g clip-path="url(#why-pattern-entropy-screen-clip)">
      <!-- Step 2 local window highlight band (hidden in Step 1) -->
      <rect id="why-pattern-entropy-window-band" x="1180" y="652" width="22" height="90" fill="var(--sk-accent-soft)" opacity="0"/>
      <!-- Unscaled continuous current trace (populated in setup for exact math match) -->
      <path id="why-pattern-entropy-trace-path" d="M1162 706 L1304 706" stroke="var(--sk-blue-band)" stroke-width="3.2"/>
      <!-- Moving cursor line -->
      <g id="why-pattern-entropy-cursor-group">
        <line id="why-pattern-entropy-cursor-line" x1="1190" y1="652" x2="1190" y2="742" stroke="var(--sk-accent)" stroke-width="3"/>
        <polygon id="why-pattern-entropy-cursor-top" points="1185,652 1195,652 1190,659" fill="var(--sk-accent)"/>
        <polygon id="why-pattern-entropy-cursor-bot" points="1185,742 1195,742 1190,735" fill="var(--sk-accent)"/>
      </g>
      <!-- Step 2 three neighbouring sample dots on the curve (hidden in Step 1) -->
      <g id="why-pattern-entropy-sample-dots" opacity="0">
        <circle id="why-pattern-entropy-dot-0" cx="1180" cy="700" r="4.5" fill="var(--sk-accent)" stroke="var(--sk-card)" stroke-width="1.8"/>
        <circle id="why-pattern-entropy-dot-1" cx="1190" cy="690" r="4.5" fill="var(--sk-accent)" stroke="var(--sk-card)" stroke-width="1.8"/>
        <circle id="why-pattern-entropy-dot-2" cx="1200" cy="680" r="4.5" fill="var(--sk-accent)" stroke="var(--sk-card)" stroke-width="1.8"/>
      </g>
    </g>
    <!-- Front panel controls below strip -->
    <circle cx="1178" cy="760" r="9" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2.5"/>
    <line x1="1178" y1="760" x2="1183" y2="754" stroke="var(--sk-navy)" stroke-width="2.5"/>
    <circle cx="1204" cy="760" r="4.5" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="2"/>
    <line x1="1264" y1="756" x2="1296" y2="756" stroke="var(--sk-blue-line)" stroke-width="2.5"/>
    <line x1="1264" y1="764" x2="1296" y2="764" stroke="var(--sk-blue-line)" stroke-width="2.5"/>
    <!-- Output connector to Station 2 -->
    <path d="M1318 715 H1336" stroke="var(--sk-navy)" stroke-width="4.5"/>
    <polygon points="1330,710 1337,715 1330,720" fill="var(--sk-navy)"/>
  </g>

  <!-- Station 2: Pattern measure tray -->
  <g id="why-pattern-entropy-station-tray">
    <!-- Feet -->
    <rect x="1348" y="779" width="16" height="6" rx="1.5" fill="var(--sk-navy)"/>
    <rect x="1428" y="779" width="16" height="6" rx="1.5" fill="var(--sk-navy)"/>
    <!-- Tray housing -->
    <rect x="1336" y="652" width="120" height="129" rx="8" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="4"/>
    <!-- Recessed well -->
    <rect id="why-pattern-entropy-tray-well" x="1346" y="666" width="100" height="100" rx="4" fill="var(--sk-pale)" stroke="var(--sk-blue-line)" stroke-width="2.5"/>
    <!-- Three vertical guide slots -->
    <rect x="1355" y="676" width="22" height="82" rx="3" fill="var(--sk-card)" stroke="var(--sk-pale-border)" stroke-width="2"/>
    <rect x="1385" y="676" width="22" height="82" rx="3" fill="var(--sk-card)" stroke="var(--sk-pale-border)" stroke-width="2"/>
    <rect x="1415" y="676" width="22" height="82" rx="3" fill="var(--sk-card)" stroke="var(--sk-pale-border)" stroke-width="2"/>
    <!-- Base rail -->
    <line x1="1350" y1="758" x2="1442" y2="758" stroke="var(--sk-navy)" stroke-width="3"/>
    <!-- Step 2 dynamic low/middle/high neighbouring sample bars (hidden in Step 1) -->
    <g id="why-pattern-entropy-pattern-bars" clip-path="url(#why-pattern-entropy-tray-clip)" opacity="0">
      <rect id="why-pattern-entropy-bar-0" x="1357" y="728" width="18" height="30" rx="2" fill="var(--sk-accent-soft)" stroke="var(--sk-accent)" stroke-width="3"/>
      <rect id="why-pattern-entropy-bar-1" x="1387" y="708" width="18" height="50" rx="2" fill="var(--sk-accent-soft)" stroke="var(--sk-accent)" stroke-width="3"/>
      <rect id="why-pattern-entropy-bar-2" x="1417" y="688" width="18" height="70" rx="2" fill="var(--sk-accent)" stroke="var(--sk-navy)" stroke-width="3"/>
      <line id="why-pattern-entropy-bar-cap-0" x1="1357" y1="728" x2="1375" y2="728" stroke="var(--sk-accent)" stroke-width="4"/>
      <line id="why-pattern-entropy-bar-cap-1" x1="1387" y1="708" x2="1405" y2="708" stroke="var(--sk-accent)" stroke-width="4"/>
      <line id="why-pattern-entropy-bar-cap-2" x1="1417" y1="688" x2="1435" y2="688" stroke="var(--sk-navy)" stroke-width="4"/>
    </g>
    <!-- Output connector to Station 3 -->
    <path d="M1456 715 H1474" stroke="var(--sk-navy)" stroke-width="4.5"/>
    <polygon points="1468,710 1475,715 1468,720" fill="var(--sk-navy)"/>
  </g>

  <!-- Station 3: Closed box 'Other processing' -->
  <g id="why-pattern-entropy-station-other">
    <!-- Feet -->
    <rect x="1486" y="779" width="16" height="6" rx="1.5" fill="var(--sk-navy)"/>
    <rect x="1558" y="779" width="16" height="6" rx="1.5" fill="var(--sk-navy)"/>
    <!-- Closed enclosure body -->
    <rect x="1474" y="638" width="112" height="143" rx="8" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="4"/>
    <!-- Bolted front access plate -->
    <rect x="1484" y="650" width="92" height="118" rx="4" fill="var(--sk-card)" stroke="var(--sk-blue-line)" stroke-width="2.5"/>
    <!-- Corner bolts -->
    <circle cx="1493" cy="659" r="3" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="2"/>
    <circle cx="1567" cy="659" r="3" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="2"/>
    <circle cx="1493" cy="759" r="3" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="2"/>
    <circle cx="1567" cy="759" r="3" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="2"/>
    <!-- Closed ventilation louvers -->
    <line x1="1502" y1="686" x2="1558" y2="686" stroke="var(--sk-navy)" stroke-width="3"/>
    <line x1="1502" y1="698" x2="1558" y2="698" stroke="var(--sk-navy)" stroke-width="3"/>
    <line x1="1502" y1="710" x2="1558" y2="710" stroke="var(--sk-navy)" stroke-width="3"/>
    <line x1="1502" y1="722" x2="1558" y2="722" stroke="var(--sk-navy)" stroke-width="3"/>
    <!-- Recessed panel seam & indicator -->
    <rect x="1502" y="738" width="56" height="12" rx="3" fill="var(--sk-pale)" stroke="var(--sk-pale-border)" stroke-width="2"/>
    <circle id="why-pattern-entropy-other-led" cx="1512" cy="744" r="3.5" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="1.8"/>
    <!-- Output stem to result tag -->
    <path d="M1586 712 H1608" stroke="var(--sk-navy)" stroke-width="4"/>
  </g>

  <!-- Plain tag at end of pipeline: 98.10% overall -->
  <g id="why-pattern-entropy-result-tag">
    <rect x="1604" y="652" width="206" height="120" rx="12" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="4"/>
    <circle cx="1616" cy="712" r="5" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="2.5"/>
    <text x="1714" y="708" text-anchor="middle" font-family="inherit" font-size="56" font-weight="650" fill="var(--sk-navy)">98.10%</text>
    <text x="1714" y="752" text-anchor="middle" font-family="inherit" font-size="40" font-weight="650" fill="var(--sk-navy)">overall</text>
  </g>

  <!-- White-plated labels (only allowed labels, >= 40 px) -->
  <g id="why-pattern-entropy-labels">
    <!-- Schematic badge in upper right -->
    <rect x="1584" y="244" width="226" height="54" rx="10" fill="var(--sk-card)" stroke="var(--sk-pale-border)" stroke-width="2.5"/>
    <text x="1697" y="285" text-anchor="middle" font-family="inherit" font-size="40" font-weight="650" fill="var(--sk-navy)">Schematic</text>

    <!-- Pattern measure label above Station 2 -->
    <line x1="1396" y1="618" x2="1396" y2="650" stroke="var(--sk-navy)" stroke-width="3"/>
    <rect id="why-pattern-entropy-label-pattern-plate" x="1296" y="526" width="190" height="92" rx="10" fill="var(--sk-card)" stroke="var(--sk-pale-border)" stroke-width="2.5"/>
    <text x="1391" y="564" text-anchor="middle" font-family="inherit" font-size="40" font-weight="650" fill="var(--sk-navy)">Pattern</text>
    <text x="1391" y="605" text-anchor="middle" font-family="inherit" font-size="40" font-weight="650" fill="var(--sk-navy)">measure</text>

    <!-- Other processing label above Station 3 -->
    <line x1="1530" y1="618" x2="1530" y2="636" stroke="var(--sk-navy)" stroke-width="3"/>
    <rect x="1506" y="526" width="234" height="92" rx="10" fill="var(--sk-card)" stroke="var(--sk-pale-border)" stroke-width="2.5"/>
    <text x="1623" y="564" text-anchor="middle" font-family="inherit" font-size="40" font-weight="650" fill="var(--sk-navy)">Other</text>
    <text x="1623" y="605" text-anchor="middle" font-family="inherit" font-size="40" font-weight="650" fill="var(--sk-navy)">processing</text>
  </g>
</svg>`;
