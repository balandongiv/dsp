const ART = `
<svg id="clearance-definition-svg" viewBox="0 236 1920 628" width="1920" height="628" xmlns="http://www.w3.org/2000/svg">
  <defs>
    <clipPath id="clearance-definition-clip-st1">
      <rect x="316" y="458" width="352" height="162"/>
    </clipPath>
    <clipPath id="clearance-definition-clip-belt">
      <rect x="0" y="616" width="1920" height="12"/>
    </clipPath>
    <clipPath id="clearance-definition-clip-st3">
      <rect x="950" y="486" width="288" height="130"/>
    </clipPath>
    <clipPath id="clearance-definition-clip-st4">
      <rect x="1346" y="536" width="80" height="80"/>
    </clipPath>
    <g id="clearance-definition-bolt-def">
      <circle cx="0" cy="0" r="4.5" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2.2"/>
      <circle cx="0" cy="0" r="1.6" fill="var(--sk-navy)"/>
    </g>
    <g id="clearance-definition-roller-def">
      <circle cx="0" cy="0" r="12" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="2.8"/>
      <circle cx="0" cy="0" r="5" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2"/>
      <line x1="0" y1="-10" x2="0" y2="-5" stroke="var(--sk-blue-line)" stroke-width="2.2" stroke-linecap="round"/>
      <line x1="0" y1="5" x2="0" y2="10" stroke="var(--sk-blue-line)" stroke-width="2.2" stroke-linecap="round"/>
      <line x1="-10" y1="0" x2="-5" y2="0" stroke="var(--sk-blue-line)" stroke-width="2.2" stroke-linecap="round"/>
      <line x1="5" y1="0" x2="10" y2="0" stroke="var(--sk-blue-line)" stroke-width="2.2" stroke-linecap="round"/>
      <circle cx="0" cy="0" r="2" fill="var(--sk-navy)"/>
    </g>
  </defs>
  <g id="clearance-definition-art" transform="translate(0 34)">

  <!-- Subtle floor line & flat ground shadow ellipses (kept above y 684 for remember plate at y 690) -->
  <g id="clearance-definition-floor">
    <ellipse cx="178" cy="677" rx="34" ry="4.5" fill="var(--sk-pale-strong)"/>
    <ellipse cx="492" cy="677" rx="38" ry="4.5" fill="var(--sk-pale-strong)"/>
    <ellipse cx="794" cy="677" rx="38" ry="4.5" fill="var(--sk-pale-strong)"/>
    <ellipse cx="1094" cy="677" rx="38" ry="4.5" fill="var(--sk-pale-strong)"/>
    <ellipse cx="1386" cy="677" rx="36" ry="4.5" fill="var(--sk-pale-strong)"/>
    <ellipse cx="1650" cy="677" rx="36" ry="4.5" fill="var(--sk-pale-strong)"/>
    <ellipse cx="1834" cy="677" rx="32" ry="4.5" fill="var(--sk-pale-strong)"/>
    <line x1="0" y1="676" x2="1920" y2="676" stroke="var(--sk-pale-border)" stroke-width="2.5"/>
  </g>

  <!-- Rear structural gantry columns supporting the overhead rail -->
  <g id="clearance-definition-gantry-cols">
    <!-- Left return column (also mounts the ratio bezel beside B) -->
    <rect x="167" y="446" width="14" height="170" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="3.5" stroke-linejoin="round"/>
    <path d="M167 446 L167 466 L146 446 Z" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="2.5" stroke-linejoin="round"/>
    <path d="M181 446 L181 466 L202 446 Z" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="2.5" stroke-linejoin="round"/>
    <!-- Mid-left column between St.1 and St.2 -->
    <rect x="684" y="446" width="14" height="170" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="3.5" stroke-linejoin="round"/>
    <path d="M684 446 L684 466 L664 446 Z" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="2.5" stroke-linejoin="round"/>
    <path d="M698 446 L698 466 L718 446 Z" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="2.5" stroke-linejoin="round"/>
    <!-- Mid-right column between St.4 and Fraction -->
    <rect x="1450" y="446" width="14" height="170" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="3.5" stroke-linejoin="round"/>
    <path d="M1450 446 L1450 466 L1430 446 Z" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="2.5" stroke-linejoin="round"/>
    <path d="M1464 446 L1464 466 L1484 446 Z" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="2.5" stroke-linejoin="round"/>
    <!-- Far-right gantry column outside safe text margin -->
    <rect x="1827" y="446" width="14" height="170" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="3.5" stroke-linejoin="round"/>
    <path d="M1827 446 L1827 466 L1807 446 Z" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="2.5" stroke-linejoin="round"/>
  </g>

  <!-- Overhead steel I-beam rail carrying peak 4 to numerator and returning ratio -->
  <g id="clearance-definition-overhead-rail">
    <rect x="140" y="430" width="1720" height="5" rx="2" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="2.5"/>
    <rect x="140" y="435" width="1720" height="6" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="2"/>
    <rect x="140" y="441" width="1720" height="5" rx="2" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="2.5"/>
    <!-- Left and right rail end-stop bumpers -->
    <rect x="134" y="427" width="8" height="22" rx="3" fill="var(--sk-navy)"/>
    <rect x="1858" y="427" width="8" height="22" rx="3" fill="var(--sk-navy)"/>
    <!-- Numerator drop chute jaws above fraction at x=1550 -->
    <path d="M1524 446 L1534 464 L1528 468 L1516 446 Z" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="2.5" stroke-linejoin="round"/>
    <path d="M1576 446 L1566 464 L1572 468 L1584 446 Z" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="2.5" stroke-linejoin="round"/>
    <polygon points="1542,452 1558,452 1550,464" fill="var(--sk-accent)"/>
  </g>

  <!-- Conveyor belt housing spanning slide edge to edge (top datum y=616) -->
  <g id="clearance-definition-conveyor">
    <!-- Support legs & bolted feet -->
    <rect x="166" y="656" width="24" height="14" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="3" stroke-linejoin="round"/>
    <rect x="152" y="669" width="52" height="7" rx="2.5" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="3"/>
    <rect x="480" y="656" width="24" height="14" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="3" stroke-linejoin="round"/>
    <rect x="466" y="669" width="52" height="7" rx="2.5" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="3"/>
    <rect x="782" y="656" width="24" height="14" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="3" stroke-linejoin="round"/>
    <rect x="768" y="669" width="52" height="7" rx="2.5" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="3"/>
    <rect x="1082" y="656" width="24" height="14" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="3" stroke-linejoin="round"/>
    <rect x="1068" y="669" width="52" height="7" rx="2.5" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="3"/>
    <rect x="1374" y="656" width="24" height="14" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="3" stroke-linejoin="round"/>
    <rect x="1360" y="669" width="52" height="7" rx="2.5" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="3"/>
    <rect x="1638" y="656" width="24" height="14" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="3" stroke-linejoin="round"/>
    <rect x="1624" y="669" width="52" height="7" rx="2.5" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="3"/>
    <rect x="1822" y="656" width="24" height="14" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="3" stroke-linejoin="round"/>
    <rect x="1808" y="669" width="52" height="7" rx="2.5" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="3"/>

    <!-- Conveyor belt top running surface (datum y=616) and skirt girder -->
    <rect x="-8" y="616" width="1936" height="11" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="3.5"/>
    <g id="clearance-definition-belt-treads" clip-path="url(#clearance-definition-clip-belt)"></g>
    <rect x="-8" y="627" width="1936" height="30" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="4"/>
    <rect x="-8" y="652" width="1936" height="5" fill="var(--sk-pale-strong)"/>

    <!-- Script builds spinning conveyor rollers here -->
    <g id="clearance-definition-belt-rollers"></g>

    <!-- Static transfer chevron arrows on conveyor skirt between stations -->
    <g id="clearance-definition-belt-chevrons" fill="none" stroke="var(--sk-blue-line)" stroke-width="2.6" stroke-linecap="round" stroke-linejoin="round">
      <polyline points="682,636 690,642 682,648"/>
      <polyline points="692,636 700,642 692,648"/>
      <polyline points="888,636 896,642 888,648"/>
      <polyline points="898,636 906,642 898,648"/>
      <polyline points="1274,636 1282,642 1274,648"/>
      <polyline points="1284,636 1292,642 1284,648"/>
      <polyline points="1452,636 1460,642 1452,648"/>
      <polyline points="1462,636 1470,642 1462,648"/>
    </g>
    <!-- Static end rollers anchored at slide edges -->
    <use href="#clearance-definition-roller-def" transform="translate(18 642)"/>
    <use href="#clearance-definition-roller-def" transform="translate(1902 642)"/>
  </g>

  <!-- Returned ratio bezel clamped beside Station 1 (B) -->
  <g id="clearance-definition-ratio-bezel">
    <rect x="108" y="512" width="140" height="72" rx="12" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="4.5" stroke-linejoin="round"/>
    <rect x="114" y="518" width="128" height="60" rx="8" fill="var(--sk-pale)" stroke="var(--sk-pale-border)" stroke-width="2"/>
    <rect x="163" y="498" width="22" height="14" rx="3" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="2.5"/>
    <use href="#clearance-definition-bolt-def" transform="translate(121 525) scale(0.65)"/>
    <use href="#clearance-definition-bolt-def" transform="translate(235 525) scale(0.65)"/>
    <use href="#clearance-definition-bolt-def" transform="translate(121 571) scale(0.65)"/>
    <use href="#clearance-definition-bolt-def" transform="translate(235 571) scale(0.65)"/>
    <text id="clearance-definition-ratio-bezel-val" x="178" y="567" font-family="inherit" font-size="56" font-weight="650" text-anchor="middle" fill="var(--sk-navy)">&#8211;</text>
  </g>

  <!-- Station 1: Eight magnitudes of B ([0,0,4,0,0,0,4,0], scale 34 px per m/s^2) -->
  <g id="clearance-definition-st1">
    <!-- Inspection window glass backing & subtle diagonal pane lines -->
    <rect x="316" y="468" width="352" height="148" fill="var(--sk-card)"/>
    <path d="M352 468 L328 512 M368 468 L334 530 M624 556 L590 616 M642 556 L614 606" stroke="var(--sk-pale)" stroke-width="5" stroke-linecap="round"/>

    <!-- Peak guide line at y=480 (magnitude 4) -->
    <line id="clearance-definition-peak-guide" x1="316" y1="480" x2="668" y2="480" stroke="var(--sk-accent)" stroke-width="2.8" stroke-dasharray="10 8" stroke-linecap="round"/>

    <!-- Empty group for 8 vertical slot dividers built in setup -->
    <g id="clearance-definition-st1-grid"></g>

    <!-- Empty clipped group for B stems and dots built in setup -->
    <g id="clearance-definition-st1-stems" clip-path="url(#clearance-definition-clip-st1)"></g>

    <!-- Window arch frame, mounting rivets, axis & ticks -->
    <rect x="308" y="458" width="368" height="12" rx="4" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="3.5" stroke-linejoin="round"/>
    <use href="#clearance-definition-bolt-def" transform="translate(324 464) scale(0.7)"/>
    <use href="#clearance-definition-bolt-def" transform="translate(492 464) scale(0.7)"/>
    <use href="#clearance-definition-bolt-def" transform="translate(660 464) scale(0.7)"/>
    <line x1="668" y1="470" x2="668" y2="616" stroke="var(--sk-blue-line)" stroke-width="4" stroke-linecap="round"/>
    <line x1="316" y1="470" x2="316" y2="616" stroke="var(--sk-navy)" stroke-width="4.5" stroke-linecap="round"/>
    <line x1="312" y1="616" x2="672" y2="616" stroke="var(--sk-navy)" stroke-width="4.5" stroke-linecap="round"/>

    <!-- Left Y-axis ticks (4 and 0) -->
    <line x1="306" y1="480" x2="316" y2="480" stroke="var(--sk-navy)" stroke-width="4" stroke-linecap="round"/>
    <line x1="306" y1="616" x2="316" y2="616" stroke="var(--sk-navy)" stroke-width="4" stroke-linecap="round"/>
    <text x="294" y="494" font-family="inherit" font-size="40" font-weight="650" text-anchor="end" fill="var(--sk-navy)">4</text>
    <text x="294" y="614" font-family="inherit" font-size="40" font-weight="650" text-anchor="end" fill="var(--sk-navy)">0</text>
  </g>

  <!-- Station 2: Square-Root Press (detailed hydraulic press converting 4 to root 2) -->
  <g id="clearance-definition-st2">
    <!-- Bolted die anvil base resting flush on conveyor y=616 -->
    <rect x="714" y="602" width="160" height="14" rx="3" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="3.5" stroke-linejoin="round"/>
    <rect x="742" y="592" width="104" height="10" rx="2" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="3"/>
    <use href="#clearance-definition-bolt-def" transform="translate(726 609) scale(0.75)"/>
    <use href="#clearance-definition-bolt-def" transform="translate(862 609) scale(0.75)"/>

    <!-- Twin guide columns with cooling collars & base flanges -->
    <rect x="724" y="468" width="14" height="134" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="3.5"/>
    <rect x="850" y="468" width="14" height="134" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="3.5"/>
    <rect x="720" y="556" width="22" height="8" rx="2" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="2.5"/>
    <rect x="846" y="556" width="22" height="8" rx="2" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="2.5"/>

    <!-- Inner die recess backing & billet slot (empty when idle; press-billet moves here) -->
    <rect x="746" y="510" width="96" height="82" fill="var(--sk-pale)" opacity="0.7"/>
    <g id="clearance-definition-press-billet"></g>

    <!-- Heavy bolted crown header -->
    <rect x="714" y="454" width="160" height="16" rx="4" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="4" stroke-linejoin="round"/>
    <rect x="756" y="450" width="76" height="6" rx="2" fill="var(--sk-blue-deep)" stroke="var(--sk-navy)" stroke-width="2.5"/>
    <use href="#clearance-definition-bolt-def" transform="translate(730 462) scale(0.7)"/>
    <use href="#clearance-definition-bolt-def" transform="translate(858 462) scale(0.7)"/>

    <!-- Side-mounted round analog pressure gauge (no tiny text) -->
    <line x1="864" y1="482" x2="873" y2="482" stroke="var(--sk-navy)" stroke-width="3.5" stroke-linecap="round"/>
    <circle cx="885" cy="482" r="13" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="3"/>
    <circle cx="885" cy="482" r="9.5" fill="none" stroke="var(--sk-pale-border)" stroke-width="1.5"/>
    <line x1="876" y1="482" x2="879" y2="482" stroke="var(--sk-navy)" stroke-width="2"/>
    <line x1="885" y1="473" x2="885" y2="476" stroke="var(--sk-navy)" stroke-width="2"/>
    <line x1="891" y1="482" x2="894" y2="482" stroke="var(--sk-navy)" stroke-width="2"/>
    <line id="clearance-definition-press-needle" x1="885" y1="484" x2="879" y2="477" stroke="var(--sk-accent)" stroke-width="2.5" stroke-linecap="round"/>
    <circle cx="885" cy="482" r="2.2" fill="var(--sk-navy)"/>

    <!-- Moving hydraulic ram platen (translates down along twin guide columns) -->
    <g id="clearance-definition-press-ram" transform="translate(0 0)">
      <rect x="782" y="470" width="24" height="10" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="2.8"/>
      <rect x="744" y="476" width="100" height="42" rx="6" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="4" stroke-linejoin="round"/>
      <rect x="744" y="509" width="100" height="9" rx="3" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="3"/>
      <text x="794" y="506" font-family="inherit" font-size="40" font-weight="650" text-anchor="middle" fill="var(--sk-navy)">&#8730;</text>
    </g>
  </g>

  <!-- Station 3: Eight roots basin & mean level 0.5 (scale 60 px per root unit) -->
  <g id="clearance-definition-st3">
    <!-- Calibrated basin interior -->
    <rect x="950" y="486" width="288" height="130" fill="var(--sk-card)"/>

    <!-- Empty group for 8 vertical slot dividers (36 px each) -->
    <g id="clearance-definition-st3-slots"></g>

    <!-- Mean liquid/block fill at exact height 30 px (0.5 * 60 px, rest state) -->
    <g id="clearance-definition-st3-mean-wrap" clip-path="url(#clearance-definition-clip-st3)">
      <rect id="clearance-definition-mean-fill" x="950" y="586" width="288" height="30" fill="var(--sk-pale-strong)" stroke="var(--sk-blue-line)" stroke-width="3"/>
      <rect id="clearance-definition-mean-band" x="950" y="586" width="288" height="7" fill="var(--sk-blue-mid)"/>
    </g>

    <!-- Empty clipped group for individual root bars (two of height 120, six empty places) -->
    <g id="clearance-definition-st3-bars" clip-path="url(#clearance-definition-clip-st3)"></g>

    <!-- Basin walls & bolted datum base -->
    <line x1="950" y1="484" x2="950" y2="616" stroke="var(--sk-navy)" stroke-width="4.5" stroke-linecap="round"/>
    <line x1="1238" y1="484" x2="1238" y2="616" stroke="var(--sk-navy)" stroke-width="4.5" stroke-linecap="round"/>
    <line x1="946" y1="616" x2="1242" y2="616" stroke="var(--sk-navy)" stroke-width="4.5" stroke-linecap="round"/>
    <!-- Left tick marks for 2 and 0 -->
    <line x1="940" y1="496" x2="950" y2="496" stroke="var(--sk-navy)" stroke-width="4" stroke-linecap="round"/>
    <line x1="940" y1="616" x2="950" y2="616" stroke="var(--sk-navy)" stroke-width="4" stroke-linecap="round"/>
    <text x="928" y="510" font-family="inherit" font-size="40" font-weight="650" text-anchor="end" fill="var(--sk-navy)">2</text>
    <text x="928" y="614" font-family="inherit" font-size="40" font-weight="650" text-anchor="end" fill="var(--sk-navy)">0</text>

    <!-- Movable horizontal leveling screed bar with end rollers (y=586 rest position) -->
    <g id="clearance-definition-mean-screed" transform="translate(0 0)">
      <rect x="945" y="582" width="298" height="8" rx="4" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="3"/>
      <circle cx="942" cy="586" r="5" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2.5"/>
      <circle cx="1246" cy="586" r="5" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2.5"/>
    </g>

    <!-- Mean value readout sitting cleanly on a white plate above screed -->
    <rect id="clearance-definition-mean-plate" x="1041" y="502" width="106" height="58" rx="10" fill="var(--sk-card)" stroke="var(--sk-pale-border)" stroke-width="2.5"/>
    <text id="clearance-definition-mean-val" x="1094" y="550" font-family="inherit" font-size="56" font-weight="650" text-anchor="middle" fill="var(--sk-navy)">&#8211;</text>
  </g>

  <!-- Station 4: Real square of side 0.5 with area 0.25 (80x80 px, resting on belt y=616) -->
  <g id="clearance-definition-st4">
    <!-- Left dimension caliper with equal-side midpoint tick mark -->
    <line x1="1334" y1="536" x2="1334" y2="616" stroke="var(--sk-navy)" stroke-width="3" stroke-linecap="round"/>
    <line x1="1328" y1="536" x2="1340" y2="536" stroke="var(--sk-navy)" stroke-width="3" stroke-linecap="round"/>
    <line x1="1328" y1="616" x2="1340" y2="616" stroke="var(--sk-navy)" stroke-width="3" stroke-linecap="round"/>
    <line x1="1329" y1="576" x2="1339" y2="576" stroke="var(--sk-blue-line)" stroke-width="3" stroke-linecap="round"/>
    <text id="clearance-definition-side-val" x="1320" y="590" font-family="inherit" font-size="40" font-weight="650" text-anchor="end" fill="var(--sk-navy)">&#8211;</text>

    <!-- Empty dashed square bed (80x80) -->
    <rect x="1346" y="536" width="80" height="80" fill="var(--sk-card)" stroke="var(--sk-pale-border)" stroke-width="3" stroke-dasharray="7 6"/>

    <!-- Growing flat area square fill (rest state full 0.5 x 0.5) -->
    <g id="clearance-definition-st4-fill-wrap" clip-path="url(#clearance-definition-clip-st4)">
      <rect id="clearance-definition-sq-fill" x="1346" y="536" width="80" height="80" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="4" stroke-linejoin="round"/>
    </g>

    <!-- Drafting L-caliper hinged side bars (length 80 each) -->
    <line id="clearance-definition-sq-arm-x" x1="1346" y1="616" x2="1426" y2="616" stroke="var(--sk-navy)" stroke-width="5" stroke-linecap="round"/>
    <line id="clearance-definition-sq-arm-y" x1="1346" y1="616" x2="1346" y2="536" stroke="var(--sk-navy)" stroke-width="5" stroke-linecap="round"/>
    <!-- Bottom equal-side midpoint tick mark matching left caliper -->
    <line x1="1386" y1="611" x2="1386" y2="621" stroke="var(--sk-blue-line)" stroke-width="3" stroke-linecap="round"/>
    <circle cx="1346" cy="616" r="5" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="3"/>

    <!-- Area readout above the square (stays clear of overhead rail y=446 and square y=536) -->
    <text id="clearance-definition-area-val" x="1386" y="522" font-family="inherit" font-size="44" font-weight="650" text-anchor="middle" fill="var(--sk-navy)">&#8211;</text>
  </g>

  <!-- Fraction & Result: 4 / 0.25 = 16.0 -->
  <g id="clearance-definition-fraction">
    <text id="clearance-definition-frac-num" x="1550" y="516" font-family="inherit" font-size="56" font-weight="650" text-anchor="middle" fill="var(--sk-navy)">&#8211;</text>
    <rect x="1488" y="537" width="124" height="6" rx="3" fill="var(--sk-navy)"/>
    <text id="clearance-definition-frac-den" x="1550" y="602" font-family="inherit" font-size="56" font-weight="650" text-anchor="middle" fill="var(--sk-navy)">&#8211;</text>
    <text x="1644" y="560" font-family="inherit" font-size="56" font-weight="650" text-anchor="middle" fill="var(--sk-navy)">=</text>
    <text id="clearance-definition-frac-res" x="1744" y="563" font-family="inherit" font-size="64" font-weight="650" text-anchor="middle" fill="var(--sk-navy)">&#8211;</text>
  </g>

  <!-- Traveling operation elements (empty or parked in clean rest state) -->
  <g id="clearance-definition-st1-travel"></g>

  <!-- Area traveller carrying 0.25 from Station 4 to denominator -->
  <g id="clearance-definition-area-traveller" transform="translate(1386 576)" opacity="0">
    <rect x="-50" y="-24" width="100" height="48" rx="8" fill="var(--sk-card)" stroke="var(--sk-blue-line)" stroke-width="3.5"/>
    <text x="0" y="14" font-family="inherit" font-size="40" font-weight="650" text-anchor="middle" fill="var(--sk-navy)">0.25</text>
  </g>

  <!-- Return ratio traveller carrying 16.0 along overhead rail back beside B -->
  <g id="clearance-definition-ratio-traveller" transform="translate(1744 474)" opacity="0">
    <rect x="-54" y="-24" width="108" height="48" rx="8" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="3.5"/>
    <text x="0" y="14" font-family="inherit" font-size="40" font-weight="650" text-anchor="middle" fill="var(--sk-navy)">16.0</text>
  </g>

  <!-- Overhead peak trolley carriage (orange ONLY for peak 4; rest parked above slot 3 peak at x=426) -->
  <g id="clearance-definition-peak-trolley" transform="translate(426 0)">
    <circle cx="-15" cy="426" r="5.5" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="3"/>
    <circle cx="15" cy="426" r="5.5" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="3"/>
    <rect x="-26" y="429" width="52" height="22" rx="4" fill="var(--sk-accent-soft)" stroke="var(--sk-navy)" stroke-width="3" stroke-linejoin="round"/>
    <circle cx="-14" cy="440" r="2.2" fill="var(--sk-navy)"/>
    <circle cx="14" cy="440" r="2.2" fill="var(--sk-navy)"/>
    <polygon points="-9,451 9,451 0,464" fill="var(--sk-accent)" stroke="var(--sk-navy)" stroke-width="2.5" stroke-linejoin="round"/>
    <g id="clearance-definition-peak-badge" opacity="0">
      <rect x="-24" y="454" width="48" height="48" rx="8" fill="var(--sk-accent-soft)" stroke="var(--sk-accent)" stroke-width="3.5"/>
      <text x="0" y="492" font-family="inherit" font-size="40" font-weight="650" text-anchor="middle" fill="var(--sk-navy)">4</text>
    </g>
  </g>

  <!-- Allowed labels on small white plates (24 px above overhead rail, clear of p2 and p3) -->
  <g id="clearance-definition-labels">
    <rect x="1028" y="348" width="256" height="50" rx="10" fill="var(--sk-card)" stroke="var(--sk-pale-border)" stroke-width="2.5"/>
    <text x="1156" y="387" font-family="inherit" font-size="40" font-weight="650" text-anchor="middle" fill="var(--sk-navy)">Eight roots</text>

    <rect x="1364" y="348" width="324" height="50" rx="10" fill="var(--sk-card)" stroke="var(--sk-pale-border)" stroke-width="2.5"/>
    <text x="1526" y="387" font-family="inherit" font-size="40" font-weight="650" text-anchor="middle" fill="var(--sk-navy)">Absolute peak</text>
  </g>
  </g>
</svg>
`;
