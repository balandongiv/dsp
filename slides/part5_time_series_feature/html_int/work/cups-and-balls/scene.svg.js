const ART = `<svg viewBox="0 236 1920 628" width="1920" height="628" xmlns="http://www.w3.org/2000/svg">
  <defs>
    <clipPath id="cups-and-balls-clip-hopper">
      <polygon points="694,274 826,274 794,358 726,358"/>
    </clipPath>
    <clipPath id="cups-and-balls-clip-cup-1">
      <polygon points="684,644 836,644 826,784 694,784"/>
    </clipPath>
    <clipPath id="cups-and-balls-clip-cup-2">
      <polygon points="954,644 1106,644 1096,784 964,784"/>
    </clipPath>
    <clipPath id="cups-and-balls-clip-cup-3">
      <polygon points="1224,644 1376,644 1366,784 1234,784"/>
    </clipPath>
    <clipPath id="cups-and-balls-clip-cup-4">
      <polygon points="1494,644 1646,644 1636,784 1504,784"/>
    </clipPath>
    <clipPath id="cups-and-balls-above-table">
      <rect x="0" y="236" width="1920" height="554"/>
    </clipPath>
  </defs>
  <g transform="translate(115 99) scale(.88)">

  <!-- 1. Backdrop & Floor Anchor -->
  <g id="cups-and-balls-backdrop">
    <line x1="0" y1="858" x2="1920" y2="858" stroke="var(--sk-pale-border)" stroke-width="2.5"/>
    <ellipse cx="148" cy="858" rx="92" ry="6" fill="var(--sk-pale-strong)"/>
    <ellipse cx="595" cy="858" rx="110" ry="6" fill="var(--sk-pale-strong)"/>
    <ellipse cx="1165" cy="858" rx="140" ry="6" fill="var(--sk-pale-strong)"/>
    <ellipse cx="1765" cy="858" rx="98" ry="6" fill="var(--sk-pale-strong)"/>
  </g>

  <!-- 2. Wooden Table Legs & Under-Frame -->
  <g id="cups-and-balls-table-legs" stroke-linejoin="round" stroke-linecap="round">
    <rect x="116" y="838" width="44" height="22" rx="4" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="4"/>
    <rect x="160" y="844" width="396" height="12" fill="var(--sk-pale)" stroke="var(--sk-blue-line)" stroke-width="2.5"/>
    <rect x="556" y="838" width="48" height="22" rx="4" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="4"/>
    <rect x="604" y="844" width="1132" height="12" fill="var(--sk-pale)" stroke="var(--sk-blue-line)" stroke-width="2.5"/>
    <rect x="1736" y="838" width="48" height="22" rx="4" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="4"/>
    <polygon points="160,838 192,838 160,854" fill="var(--sk-pale-strong)" stroke="var(--sk-blue-line)" stroke-width="2.5"/>
    <polygon points="556,838 524,838 556,854" fill="var(--sk-pale-strong)" stroke="var(--sk-blue-line)" stroke-width="2.5"/>
    <polygon points="604,838 636,838 604,854" fill="var(--sk-pale-strong)" stroke="var(--sk-blue-line)" stroke-width="2.5"/>
    <polygon points="1736,838 1704,838 1736,854" fill="var(--sk-pale-strong)" stroke="var(--sk-blue-line)" stroke-width="2.5"/>
  </g>

  <!-- 3. Timber Support Columns & Gantry Bracing -->
  <g id="cups-and-balls-frame-posts" stroke-linejoin="round" stroke-linecap="round">
    <!-- Hopper gantry left & right columns -->
    <rect x="676" y="348" width="18" height="444" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="4"/>
    <line x1="685" y1="358" x2="685" y2="782" stroke="var(--sk-pale-border)" stroke-width="2"/>
    <rect x="826" y="348" width="18" height="444" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="4"/>
    <line x1="835" y1="358" x2="835" y2="782" stroke="var(--sk-pale-border)" stroke-width="2"/>
    <!-- Gantry cross-ties -->
    <rect x="694" y="424" width="132" height="14" fill="var(--sk-pale)" stroke="var(--sk-blue-line)" stroke-width="3"/>
    <rect x="694" y="590" width="132" height="14" fill="var(--sk-pale)" stroke="var(--sk-blue-line)" stroke-width="3"/>
    <polygon points="694,438 726,438 694,468" fill="var(--sk-pale-strong)" stroke="var(--sk-blue-line)" stroke-width="2.5"/>
    <polygon points="826,438 794,438 826,468" fill="var(--sk-pale-strong)" stroke="var(--sk-blue-line)" stroke-width="2.5"/>
    <!-- Gantry base flanges & bolts -->
    <rect x="666" y="778" width="38" height="14" rx="3" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="3"/>
    <rect x="816" y="778" width="38" height="14" rx="3" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="3"/>
    <circle cx="674" cy="785" r="2.5" fill="var(--sk-card)"/>
    <circle cx="696" cy="785" r="2.5" fill="var(--sk-card)"/>
    <circle cx="824" cy="785" r="2.5" fill="var(--sk-card)"/>
    <circle cx="846" cy="785" r="2.5" fill="var(--sk-card)"/>

    <!-- Mid-rail column 1 (between Cup 1 & Cup 2, x=895) -->
    <rect x="886" y="502" width="18" height="290" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="4"/>
    <line x1="895" y1="510" x2="895" y2="782" stroke="var(--sk-pale-border)" stroke-width="2"/>
    <polygon points="886,518 862,518 886,544" fill="var(--sk-pale)" stroke="var(--sk-blue-line)" stroke-width="2.5"/>
    <polygon points="904,520 928,520 904,546" fill="var(--sk-pale)" stroke="var(--sk-blue-line)" stroke-width="2.5"/>
    <rect x="876" y="778" width="38" height="14" rx="3" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="3"/>
    <circle cx="884" cy="785" r="2.5" fill="var(--sk-card)"/>
    <circle cx="906" cy="785" r="2.5" fill="var(--sk-card)"/>

    <!-- Mid-rail column 2 (between Cup 2 & Cup 3, x=1165) -->
    <rect x="1156" y="528" width="18" height="264" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="4"/>
    <line x1="1165" y1="536" x2="1165" y2="782" stroke="var(--sk-pale-border)" stroke-width="2"/>
    <polygon points="1156,544 1132,544 1156,570" fill="var(--sk-pale)" stroke="var(--sk-blue-line)" stroke-width="2.5"/>
    <polygon points="1174,546 1198,546 1174,572" fill="var(--sk-pale)" stroke="var(--sk-blue-line)" stroke-width="2.5"/>
    <rect x="1146" y="778" width="38" height="14" rx="3" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="3"/>
    <circle cx="1154" cy="785" r="2.5" fill="var(--sk-card)"/>
    <circle cx="1176" cy="785" r="2.5" fill="var(--sk-card)"/>

    <!-- Mid-rail column 3 (between Cup 3 & Cup 4, x=1435) -->
    <rect x="1426" y="554" width="18" height="238" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="4"/>
    <line x1="1435" y1="562" x2="1435" y2="782" stroke="var(--sk-pale-border)" stroke-width="2"/>
    <polygon points="1426,570 1402,570 1426,596" fill="var(--sk-pale)" stroke="var(--sk-blue-line)" stroke-width="2.5"/>
    <polygon points="1444,572 1468,572 1444,598" fill="var(--sk-pale)" stroke="var(--sk-blue-line)" stroke-width="2.5"/>
    <rect x="1416" y="778" width="38" height="14" rx="3" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="3"/>
    <circle cx="1424" cy="785" r="2.5" fill="var(--sk-card)"/>
    <circle cx="1446" cy="785" r="2.5" fill="var(--sk-card)"/>

    <!-- Right end support column (x=1676) -->
    <rect x="1667" y="554" width="20" height="238" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="4"/>
    <line x1="1677" y1="564" x2="1677" y2="782" stroke="var(--sk-pale-border)" stroke-width="2"/>
    <polygon points="1667,584 1622,584 1667,628" fill="var(--sk-pale)" stroke="var(--sk-blue-line)" stroke-width="2.5"/>
    <rect x="1657" y="778" width="40" height="14" rx="3" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="3"/>
    <circle cx="1666" cy="785" r="2.5" fill="var(--sk-card)"/>
    <circle cx="1688" cy="785" r="2.5" fill="var(--sk-card)"/>

    <!-- Diagonal stabilizer strut from lift tower to hopper gantry -->
    <polygon points="628,370 676,342 676,358 628,386" fill="var(--sk-pale)" stroke="var(--sk-blue-line)" stroke-width="3"/>
    <polygon points="628,608 676,636 676,652 628,624" fill="var(--sk-pale)" stroke="var(--sk-blue-line)" stroke-width="3"/>
  </g>

  <!-- 4. Under-Cup Return Trough & Trapdoor Shutters -->
  <g id="cups-and-balls-return-trough" stroke-linejoin="round" stroke-linecap="round">
    <rect x="614" y="774" width="1028" height="20" rx="4" fill="var(--sk-pale)" stroke="var(--sk-blue-line)" stroke-width="3"/>
    <line x1="624" y1="784" x2="1632" y2="784" stroke="var(--sk-pale-border)" stroke-width="2" stroke-dasharray="10 8"/>
    <rect x="1636" y="770" width="14" height="24" rx="3" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="3"/>
    <!-- Individual trapdoor shutters under each cup (pivotable by script in Step 3) -->
    <g id="cups-and-balls-trap-1">
      <rect x="734" y="782" width="52" height="9" rx="3" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="2.5"/>
      <circle cx="740" cy="786.5" r="2.5" fill="var(--sk-card)"/>
    </g>
    <g id="cups-and-balls-trap-2">
      <rect x="1004" y="782" width="52" height="9" rx="3" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="2.5"/>
      <circle cx="1010" cy="786.5" r="2.5" fill="var(--sk-card)"/>
    </g>
    <g id="cups-and-balls-trap-3">
      <rect x="1274" y="782" width="52" height="9" rx="3" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="2.5"/>
      <circle cx="1280" cy="786.5" r="2.5" fill="var(--sk-card)"/>
    </g>
    <g id="cups-and-balls-trap-4">
      <rect x="1544" y="782" width="52" height="9" rx="3" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="2.5"/>
      <circle cx="1550" cy="786.5" r="2.5" fill="var(--sk-card)"/>
    </g>
  </g>

  <!-- 5. Vertical Lift Chain Tower & Discharge Hood -->
  <g id="cups-and-balls-lift-housing" stroke-linejoin="round" stroke-linecap="round">
    <!-- Tower timber columns -->
    <rect x="562" y="274" width="66" height="518" rx="10" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="4"/>
    <rect x="574" y="288" width="42" height="492" rx="6" fill="var(--sk-card)" stroke="var(--sk-blue-line)" stroke-width="2.5"/>
    <!-- Inner chain guide tracks -->
    <line x1="584" y1="306" x2="584" y2="762" stroke="var(--sk-pale-border)" stroke-width="2.5"/>
    <line x1="606" y1="306" x2="606" y2="762" stroke="var(--sk-pale-border)" stroke-width="2.5"/>
    <!-- Upper curved discharge chute into hopper -->
    <path d="M562 292 C562 262 592 254 624 256 L686 266 L686 300 L628 294 L628 318" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="4"/>
    <path d="M622 272 L680 280" fill="none" stroke="var(--sk-blue-line)" stroke-width="2.5"/>
    <!-- Lower intake boot -->
    <path d="M558 750 L634 750 L640 792 L552 792 Z" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="4"/>
    <rect x="572" y="762" width="46" height="20" rx="3" fill="var(--sk-pale)" stroke="var(--sk-blue-line)" stroke-width="2.5"/>
    <!-- Tower horizontal reinforcing bands with rivets -->
    <rect x="558" y="424" width="74" height="12" rx="3" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="3"/>
    <circle cx="566" cy="430" r="2.2" fill="var(--sk-card)"/>
    <circle cx="624" cy="430" r="2.2" fill="var(--sk-card)"/>
    <rect x="558" y="590" width="74" height="12" rx="3" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="3"/>
    <circle cx="566" cy="596" r="2.2" fill="var(--sk-card)"/>
    <circle cx="624" cy="596" r="2.2" fill="var(--sk-card)"/>
  </g>

  <!-- 6. Lift Chain Sprockets (Animated Rotors) -->
  <g id="cups-and-balls-lift-sprocket-top" transform="translate(595 304)" stroke-linejoin="round" stroke-linecap="round">
    <circle cx="0" cy="0" r="21" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="3.5"/>
    <line x1="-24" y1="0" x2="24" y2="0" stroke="var(--sk-navy)" stroke-width="4"/>
    <line x1="0" y1="-24" x2="0" y2="24" stroke="var(--sk-navy)" stroke-width="4"/>
    <line x1="-17" y1="-17" x2="17" y2="17" stroke="var(--sk-navy)" stroke-width="4"/>
    <line x1="-17" y1="17" x2="17" y2="-17" stroke="var(--sk-navy)" stroke-width="4"/>
    <circle cx="0" cy="0" r="14" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="3"/>
    <circle cx="0" cy="0" r="5" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2.5"/>
  </g>

  <g id="cups-and-balls-lift-sprocket-bottom" transform="translate(595 764)" stroke-linejoin="round" stroke-linecap="round">
    <circle cx="0" cy="0" r="21" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="3.5"/>
    <line x1="-24" y1="0" x2="24" y2="0" stroke="var(--sk-navy)" stroke-width="4"/>
    <line x1="0" y1="-24" x2="0" y2="24" stroke="var(--sk-navy)" stroke-width="4"/>
    <line x1="-17" y1="-17" x2="17" y2="17" stroke="var(--sk-navy)" stroke-width="4"/>
    <line x1="-17" y1="17" x2="17" y2="-17" stroke="var(--sk-navy)" stroke-width="4"/>
    <circle cx="0" cy="0" r="14" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="3"/>
    <circle cx="0" cy="0" r="5" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2.5"/>
  </g>

  <!-- 7. Empty Named Groups for Script-Generated Lift Chain Links & Buckets -->
  <g id="cups-and-balls-lift-links"></g>
  <g id="cups-and-balls-lift-buckets"></g>

  <!-- 8. Side Mechanical Drive Wheel / Crank (Quiet Continuous / Coupled Motion) -->
  <g id="cups-and-balls-crank-mount" stroke-linejoin="round" stroke-linecap="round">
    <rect x="536" y="704" width="28" height="28" rx="4" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="3.5"/>
    <circle cx="550" cy="718" r="6" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="2.5"/>
  </g>
  <g id="cups-and-balls-crank-drive" transform="translate(550 718)" stroke-linejoin="round" stroke-linecap="round">
    <circle cx="0" cy="0" r="30" fill="none" stroke="var(--sk-navy)" stroke-width="4.5"/>
    <circle cx="0" cy="0" r="24" fill="none" stroke="var(--sk-blue-line)" stroke-width="2.5"/>
    <line x1="-24" y1="0" x2="24" y2="0" stroke="var(--sk-navy)" stroke-width="3.5"/>
    <line x1="0" y1="-24" x2="0" y2="24" stroke="var(--sk-navy)" stroke-width="3.5"/>
    <circle cx="0" cy="0" r="8" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="3"/>
    <circle cx="0" cy="-22" r="6" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="3"/>
  </g>

  <!-- 9. Hopper Back Wall & Interior Chute -->
  <g id="cups-and-balls-hopper-back" stroke-linejoin="round" stroke-linecap="round">
    <polygon points="670,264 850,264 804,370 716,370" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="4"/>
    <polygon points="694,274 826,274 794,358 726,358" fill="var(--sk-card)" stroke="var(--sk-pale-border)" stroke-width="2.5"/>
    <!-- Interior guide baffle ribs -->
    <line x1="710" y1="276" x2="736" y2="356" stroke="var(--sk-pale-border)" stroke-width="2.2"/>
    <line x1="810" y1="276" x2="784" y2="356" stroke="var(--sk-pale-border)" stroke-width="2.2"/>
    <line x1="760" y1="276" x2="760" y2="356" stroke="var(--sk-pale-border)" stroke-width="2"/>
    <!-- Throat sleeve connecting hopper to turning gate -->
    <rect x="734" y="366" width="52" height="58" rx="6" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="4"/>
    <circle cx="760" cy="396" r="30" fill="var(--sk-card)" stroke="var(--sk-blue-line)" stroke-width="3"/>
  </g>

  <!-- 10. Wooden Rails & Four Drop Chutes (Back Layer) -->
  <g id="cups-and-balls-rails-back" stroke-linejoin="round" stroke-linecap="round">
    <!-- Entry curved wooden elbow from turning gate onto main rail -->
    <path d="M736 420 L736 458 C736 482 752 492 778 494 L778 468 C768 466 764 460 764 448 L764 420 Z" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="4"/>
    <!-- Main descending wooden track backbeam (x=736..1604, y=476..562) -->
    <polygon points="736,464 1604,548 1604,580 736,496" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="4"/>
    <line x1="744" y1="478" x2="1596" y2="562" stroke="var(--sk-pale-border)" stroke-width="2.5"/>

    <!-- Drop Chute 1 (into Cup 1, cx=760) -->
    <path d="M738 494 L782 498 L782 618 L738 618 Z" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="4"/>
    <line x1="752" y1="504" x2="752" y2="612" stroke="var(--sk-pale-border)" stroke-width="2"/>
    <line x1="768" y1="504" x2="768" y2="612" stroke="var(--sk-pale-border)" stroke-width="2"/>

    <!-- Drop Chute 2 (into Cup 2, cx=1030) -->
    <path d="M1008 520 L1052 524 L1052 618 L1008 618 Z" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="4"/>
    <line x1="1022" y1="530" x2="1022" y2="612" stroke="var(--sk-pale-border)" stroke-width="2"/>
    <line x1="1038" y1="530" x2="1038" y2="612" stroke="var(--sk-pale-border)" stroke-width="2"/>

    <!-- Drop Chute 3 (into Cup 3, cx=1300 - Converging hero chute) -->
    <path d="M1278 546 L1322 550 L1322 618 L1278 618 Z" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="4"/>
    <line x1="1292" y1="556" x2="1292" y2="612" stroke="var(--sk-pale-border)" stroke-width="2"/>
    <line x1="1308" y1="556" x2="1308" y2="612" stroke="var(--sk-pale-border)" stroke-width="2"/>

    <!-- Drop Chute 4 (into Cup 4, cx=1570 - Curved end elbow) -->
    <path d="M1548 572 C1548 552 1564 544 1592 548 L1604 550 C1616 552 1622 562 1622 576 L1622 618 L1548 618 Z" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="4"/>
    <path d="M1562 578 L1562 612 M1582 572 L1582 612" fill="none" stroke="var(--sk-pale-border)" stroke-width="2"/>
  </g>

  <!-- 11. Four Glass Cups (Back Walls, Shadows & Graduation Marks) -->
  <g id="cups-and-balls-cups-back" stroke-linejoin="round" stroke-linecap="round">
    <!-- Cup 1 Back (cx=760) -->
    <g id="cups-and-balls-cup-1-back">
      <ellipse cx="760" cy="792" rx="84" ry="8" fill="var(--sk-pale-strong)"/>
      <polygon points="676,638 844,638 832,790 688,790" fill="var(--sk-card)" stroke="var(--sk-blue-line)" stroke-width="3"/>
      <ellipse cx="760" cy="638" rx="84" ry="11" fill="var(--sk-pale)" stroke="var(--sk-blue-line)" stroke-width="3"/>
      <line x1="704" y1="686" x2="722" y2="686" stroke="var(--sk-pale-border)" stroke-width="2.5"/>
      <line x1="706" y1="718" x2="728" y2="718" stroke="var(--sk-pale-border)" stroke-width="2.5"/>
      <line x1="708" y1="750" x2="722" y2="750" stroke="var(--sk-pale-border)" stroke-width="2.5"/>
    </g>

    <!-- Cup 2 Back (cx=1030) -->
    <g id="cups-and-balls-cup-2-back">
      <ellipse cx="1030" cy="792" rx="84" ry="8" fill="var(--sk-pale-strong)"/>
      <polygon points="946,638 1114,638 1102,790 958,790" fill="var(--sk-card)" stroke="var(--sk-blue-line)" stroke-width="3"/>
      <ellipse cx="1030" cy="638" rx="84" ry="11" fill="var(--sk-pale)" stroke="var(--sk-blue-line)" stroke-width="3"/>
      <line x1="974" y1="686" x2="992" y2="686" stroke="var(--sk-pale-border)" stroke-width="2.5"/>
      <line x1="976" y1="718" x2="998" y2="718" stroke="var(--sk-pale-border)" stroke-width="2.5"/>
      <line x1="978" y1="750" x2="992" y2="750" stroke="var(--sk-pale-border)" stroke-width="2.5"/>
    </g>

    <!-- Cup 3 Back (cx=1300) -->
    <g id="cups-and-balls-cup-3-back">
      <ellipse cx="1300" cy="792" rx="84" ry="8" fill="var(--sk-pale-strong)"/>
      <polygon points="1216,638 1384,638 1372,790 1228,790" fill="var(--sk-card)" stroke="var(--sk-blue-line)" stroke-width="3"/>
      <ellipse cx="1300" cy="638" rx="84" ry="11" fill="var(--sk-pale)" stroke="var(--sk-blue-line)" stroke-width="3"/>
      <line x1="1244" y1="686" x2="1262" y2="686" stroke="var(--sk-pale-border)" stroke-width="2.5"/>
      <line x1="1246" y1="718" x2="1268" y2="718" stroke="var(--sk-pale-border)" stroke-width="2.5"/>
      <line x1="1248" y1="750" x2="1262" y2="750" stroke="var(--sk-pale-border)" stroke-width="2.5"/>
    </g>

    <!-- Cup 4 Back (cx=1570) -->
    <g id="cups-and-balls-cup-4-back">
      <ellipse cx="1570" cy="792" rx="84" ry="8" fill="var(--sk-pale-strong)"/>
      <polygon points="1486,638 1654,638 1642,790 1498,790" fill="var(--sk-card)" stroke="var(--sk-blue-line)" stroke-width="3"/>
      <ellipse cx="1570" cy="638" rx="84" ry="11" fill="var(--sk-pale)" stroke="var(--sk-blue-line)" stroke-width="3"/>
      <line x1="1514" y1="686" x2="1532" y2="686" stroke="var(--sk-pale-border)" stroke-width="2.5"/>
      <line x1="1516" y1="718" x2="1538" y2="718" stroke="var(--sk-pale-border)" stroke-width="2.5"/>
      <line x1="1518" y1="750" x2="1532" y2="750" stroke="var(--sk-pale-border)" stroke-width="2.5"/>
    </g>
  </g>

  <!-- 12. Eight Equal Balls (Rest Position: 2 per Cup, Touching) -->
  <g id="cups-and-balls-balls" clip-path="url(#cups-and-balls-above-table)">
    <g id="cups-and-balls-ball-0" transform="translate(743 761)">
      <g id="cups-and-balls-ball-0-spin">
        <circle cx="0" cy="0" r="17" fill="var(--sk-accent)" stroke="var(--sk-navy)" stroke-width="3.5"/>
        <path d="M-11 -6 A12 12 0 0 1 6 -11 A10 10 0 0 0 -6 4 Z" fill="var(--sk-accent-soft)"/>
        <circle cx="6" cy="5" r="3" fill="var(--sk-navy)"/>
      </g>
    </g>
    <g id="cups-and-balls-ball-1" transform="translate(777 761)">
      <g id="cups-and-balls-ball-1-spin">
        <circle cx="0" cy="0" r="17" fill="var(--sk-accent)" stroke="var(--sk-navy)" stroke-width="3.5"/>
        <path d="M-11 -6 A12 12 0 0 1 6 -11 A10 10 0 0 0 -6 4 Z" fill="var(--sk-accent-soft)"/>
        <circle cx="6" cy="5" r="3" fill="var(--sk-navy)"/>
      </g>
    </g>
    <g id="cups-and-balls-ball-2" transform="translate(1013 761)">
      <g id="cups-and-balls-ball-2-spin">
        <circle cx="0" cy="0" r="17" fill="var(--sk-accent)" stroke="var(--sk-navy)" stroke-width="3.5"/>
        <path d="M-11 -6 A12 12 0 0 1 6 -11 A10 10 0 0 0 -6 4 Z" fill="var(--sk-accent-soft)"/>
        <circle cx="6" cy="5" r="3" fill="var(--sk-navy)"/>
      </g>
    </g>
    <g id="cups-and-balls-ball-3" transform="translate(1047 761)">
      <g id="cups-and-balls-ball-3-spin">
        <circle cx="0" cy="0" r="17" fill="var(--sk-accent)" stroke="var(--sk-navy)" stroke-width="3.5"/>
        <path d="M-11 -6 A12 12 0 0 1 6 -11 A10 10 0 0 0 -6 4 Z" fill="var(--sk-accent-soft)"/>
        <circle cx="6" cy="5" r="3" fill="var(--sk-navy)"/>
      </g>
    </g>
    <g id="cups-and-balls-ball-4" transform="translate(1283 761)">
      <g id="cups-and-balls-ball-4-spin">
        <circle cx="0" cy="0" r="17" fill="var(--sk-accent)" stroke="var(--sk-navy)" stroke-width="3.5"/>
        <path d="M-11 -6 A12 12 0 0 1 6 -11 A10 10 0 0 0 -6 4 Z" fill="var(--sk-accent-soft)"/>
        <circle cx="6" cy="5" r="3" fill="var(--sk-navy)"/>
      </g>
    </g>
    <g id="cups-and-balls-ball-5" transform="translate(1317 761)">
      <g id="cups-and-balls-ball-5-spin">
        <circle cx="0" cy="0" r="17" fill="var(--sk-accent)" stroke="var(--sk-navy)" stroke-width="3.5"/>
        <path d="M-11 -6 A12 12 0 0 1 6 -11 A10 10 0 0 0 -6 4 Z" fill="var(--sk-accent-soft)"/>
        <circle cx="6" cy="5" r="3" fill="var(--sk-navy)"/>
      </g>
    </g>
    <g id="cups-and-balls-ball-6" transform="translate(1553 761)">
      <g id="cups-and-balls-ball-6-spin">
        <circle cx="0" cy="0" r="17" fill="var(--sk-accent)" stroke="var(--sk-navy)" stroke-width="3.5"/>
        <path d="M-11 -6 A12 12 0 0 1 6 -11 A10 10 0 0 0 -6 4 Z" fill="var(--sk-accent-soft)"/>
        <circle cx="6" cy="5" r="3" fill="var(--sk-navy)"/>
      </g>
    </g>
    <g id="cups-and-balls-ball-7" transform="translate(1587 761)">
      <g id="cups-and-balls-ball-7-spin">
        <circle cx="0" cy="0" r="17" fill="var(--sk-accent)" stroke="var(--sk-navy)" stroke-width="3.5"/>
        <path d="M-11 -6 A12 12 0 0 1 6 -11 A10 10 0 0 0 -6 4 Z" fill="var(--sk-accent-soft)"/>
        <circle cx="6" cy="5" r="3" fill="var(--sk-navy)"/>
      </g>
    </g>
  </g>

  <!-- 13. Turning Gate (Escapement Star-Wheel at Hopper Throat) -->
  <g id="cups-and-balls-gate" transform="translate(760 396)" stroke-linejoin="round" stroke-linecap="round">
    <path d="M-5 -25 L5 -25 L8 -6 L25 -5 L25 5 L6 8 L5 25 L-5 25 L-8 6 L-25 5 L-25 -5 L-6 -8 Z" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="3.5"/>
    <circle cx="0" cy="0" r="10" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="3"/>
    <circle cx="0" cy="0" r="4" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2"/>
  </g>

  <!-- 14. Hopper Front Frame, Window & Escapement Housing -->
  <g id="cups-and-balls-hopper-front" stroke-linejoin="round" stroke-linecap="round">
    <!-- Glass reflection bands across hopper window -->
    <g clip-path="url(#cups-and-balls-clip-hopper)">
      <polygon points="712,272 726,272 702,360 688,360" fill="var(--sk-pale)" fill-opacity="0.55"/>
      <polygon points="736,272 742,272 718,360 712,360" fill="var(--sk-pale)" fill-opacity="0.45"/>
    </g>
    <!-- Hopper side timber rails & riveted straps -->
    <polygon points="670,264 694,264 728,364 714,370" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="4"/>
    <polygon points="850,264 826,264 792,364 806,370" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="4"/>
    <!-- Flared top rim -->
    <rect x="658" y="252" width="204" height="16" rx="5" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="4"/>
    <circle cx="672" cy="260" r="2.5" fill="var(--sk-card)"/>
    <circle cx="760" cy="260" r="2.5" fill="var(--sk-card)"/>
    <circle cx="848" cy="260" r="2.5" fill="var(--sk-card)"/>
    <!-- Bottom collar & escapement bezel -->
    <rect x="712" y="358" width="96" height="14" rx="4" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="3.5"/>
    <circle cx="760" cy="396" r="30" fill="none" stroke="var(--sk-navy)" stroke-width="4"/>
    <circle cx="728" cy="365" r="2.5" fill="var(--sk-card)"/>
    <circle cx="792" cy="365" r="2.5" fill="var(--sk-card)"/>
    <!-- Escapement click pawl on right side of turning gate -->
    <g id="cups-and-balls-pawl" transform="translate(804 388)">
      <path d="M0 0 L-18 8 L-14 14 L4 6 Z" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="3"/>
      <circle cx="0" cy="3" r="4.5" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="2.5"/>
    </g>
  </g>

  <!-- 15. Pivoting Rail Switches / Points (Rest Position: Bridge Closed) -->
  <g id="cups-and-balls-switch-1" transform="translate(738 482)" stroke-linejoin="round" stroke-linecap="round">
    <path d="M-4 -4 L48 1 L46 11 L-6 6 Z" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="3.5"/>
    <polygon points="34,-1 48,1 46,11 32,9" fill="var(--sk-accent)" stroke="var(--sk-navy)" stroke-width="2.5"/>
    <circle cx="0" cy="1" r="8" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="3"/>
    <circle cx="0" cy="1" r="3" fill="var(--sk-navy)"/>
  </g>

  <g id="cups-and-balls-switch-2" transform="translate(1008 508)" stroke-linejoin="round" stroke-linecap="round">
    <path d="M-4 -4 L48 1 L46 11 L-6 6 Z" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="3.5"/>
    <polygon points="34,-1 48,1 46,11 32,9" fill="var(--sk-accent)" stroke="var(--sk-navy)" stroke-width="2.5"/>
    <circle cx="0" cy="1" r="8" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="3"/>
    <circle cx="0" cy="1" r="3" fill="var(--sk-navy)"/>
  </g>

  <g id="cups-and-balls-switch-3" transform="translate(1278 534)" stroke-linejoin="round" stroke-linecap="round">
    <path d="M-4 -4 L48 1 L46 11 L-6 6 Z" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="3.5"/>
    <polygon points="34,-1 48,1 46,11 32,9" fill="var(--sk-accent)" stroke="var(--sk-navy)" stroke-width="2.5"/>
    <circle cx="0" cy="1" r="8" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="3"/>
    <circle cx="0" cy="1" r="3" fill="var(--sk-navy)"/>
  </g>

  <!-- 16. Wooden Rails Front Lip, Splice Plates, Chute Collars & End Bumper -->
  <g id="cups-and-balls-rails-front" stroke-linejoin="round" stroke-linecap="round">
    <!-- Front lower guide lip along main rail (segments between switch openings) -->
    <polygon points="784,486 1006,508 1006,522 784,500" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="4"/>
    <polygon points="1054,512 1276,534 1276,548 1054,526" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="4"/>
    <polygon points="1324,538 1546,560 1546,574 1324,552" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="4"/>
    <!-- Splice brackets with bolts over support posts -->
    <rect x="884" y="494" width="22" height="20" rx="3" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="3"/>
    <circle cx="895" cy="500" r="2.2" fill="var(--sk-card)"/>
    <circle cx="895" cy="508" r="2.2" fill="var(--sk-card)"/>
    <rect x="1154" y="520" width="22" height="20" rx="3" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="3"/>
    <circle cx="1165" cy="526" r="2.2" fill="var(--sk-card)"/>
    <circle cx="1165" cy="534" r="2.2" fill="var(--sk-card)"/>
    <rect x="1424" y="546" width="22" height="20" rx="3" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="3"/>
    <circle cx="1435" cy="552" r="2.2" fill="var(--sk-card)"/>
    <circle cx="1435" cy="560" r="2.2" fill="var(--sk-card)"/>
    <!-- Chute mouth collars above each cup -->
    <rect x="730" y="610" width="60" height="12" rx="4" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="3.5"/>
    <rect x="1000" y="610" width="60" height="12" rx="4" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="3.5"/>
    <rect x="1270" y="610" width="60" height="12" rx="4" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="3.5"/>
    <rect x="1540" y="610" width="90" height="12" rx="4" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="3.5"/>
    <!-- Far-right cushioned end-bumper block -->
    <rect x="1608" y="546" width="18" height="36" rx="4" fill="var(--sk-blue-deep)" stroke="var(--sk-navy)" stroke-width="3.5"/>
    <line x1="1617" y1="554" x2="1617" y2="574" stroke="var(--sk-card)" stroke-width="2.5"/>
  </g>

  <!-- 17. Four Big Glass Cups (Front Translucent Walls, Rolled Rims & Heavy Bases) -->
  <g id="cups-and-balls-cup-1-front" stroke-linejoin="round" stroke-linecap="round">
    <polygon points="676,638 844,638 832,790 688,790" fill="var(--sk-pale)" fill-opacity="0.05" stroke="var(--sk-navy)" stroke-width="4.5"/>
    <polygon points="688,776 832,776 830,790 690,790" fill="var(--sk-pale-strong)" fill-opacity="0.72" stroke="var(--sk-blue-line)" stroke-width="2.5"/>
    <g clip-path="url(#cups-and-balls-clip-cup-1)">
      <polygon points="692,644 706,644 714,774 700,774" fill="var(--sk-card)" fill-opacity="0.62"/>
      <polygon points="818,644 824,644 816,774 810,774" fill="var(--sk-card)" fill-opacity="0.45"/>
    </g>
    <path d="M670 638 C670 649 850 649 850 638 C850 629 670 629 670 638 Z" fill="none" stroke="var(--sk-navy)" stroke-width="4.5"/>
    <path d="M676 638 C676 646 844 646 844 638" fill="none" stroke="var(--sk-card)" stroke-width="2.5"/>
  </g>

  <g id="cups-and-balls-cup-2-front" stroke-linejoin="round" stroke-linecap="round">
    <polygon points="946,638 1114,638 1102,790 958,790" fill="var(--sk-pale)" fill-opacity="0.05" stroke="var(--sk-navy)" stroke-width="4.5"/>
    <polygon points="958,776 1102,776 1100,790 960,790" fill="var(--sk-pale-strong)" fill-opacity="0.72" stroke="var(--sk-blue-line)" stroke-width="2.5"/>
    <g clip-path="url(#cups-and-balls-clip-cup-2)">
      <polygon points="962,644 976,644 984,774 970,774" fill="var(--sk-card)" fill-opacity="0.62"/>
      <polygon points="1088,644 1094,644 1086,774 1080,774" fill="var(--sk-card)" fill-opacity="0.45"/>
    </g>
    <path d="M940 638 C940 649 1120 649 1120 638 C1120 629 940 629 940 638 Z" fill="none" stroke="var(--sk-navy)" stroke-width="4.5"/>
    <path d="M946 638 C946 646 1114 646 1114 638" fill="none" stroke="var(--sk-card)" stroke-width="2.5"/>
  </g>

  <g id="cups-and-balls-cup-3-front" stroke-linejoin="round" stroke-linecap="round">
    <!-- Step 2 focus ring (hidden before Step 2) -->
    <rect id="cups-and-balls-cup3-highlight" x="1206" y="624" width="188" height="172" rx="14" fill="none" stroke="var(--sk-accent)" stroke-width="4.5" stroke-dasharray="12 8" opacity="0"/>
    <polygon points="1216,638 1384,638 1372,790 1228,790" fill="var(--sk-pale)" fill-opacity="0.05" stroke="var(--sk-navy)" stroke-width="4.5"/>
    <polygon points="1228,776 1372,776 1370,790 1230,790" fill="var(--sk-pale-strong)" fill-opacity="0.72" stroke="var(--sk-blue-line)" stroke-width="2.5"/>
    <g clip-path="url(#cups-and-balls-clip-cup-3)">
      <polygon points="1232,644 1246,644 1254,774 1240,774" fill="var(--sk-card)" fill-opacity="0.62"/>
      <polygon points="1358,644 1364,644 1356,774 1350,774" fill="var(--sk-card)" fill-opacity="0.45"/>
    </g>
    <path d="M1210 638 C1210 649 1390 649 1390 638 C1390 629 1210 629 1210 638 Z" fill="none" stroke="var(--sk-navy)" stroke-width="4.5"/>
    <path d="M1216 638 C1216 646 1384 646 1384 638" fill="none" stroke="var(--sk-card)" stroke-width="2.5"/>
  </g>

  <g id="cups-and-balls-cup-4-front" stroke-linejoin="round" stroke-linecap="round">
    <polygon points="1486,638 1654,638 1642,790 1498,790" fill="var(--sk-pale)" fill-opacity="0.05" stroke="var(--sk-navy)" stroke-width="4.5"/>
    <polygon points="1498,776 1642,776 1640,790 1500,790" fill="var(--sk-pale-strong)" fill-opacity="0.72" stroke="var(--sk-blue-line)" stroke-width="2.5"/>
    <g clip-path="url(#cups-and-balls-clip-cup-4)">
      <polygon points="1502,644 1516,644 1524,774 1510,774" fill="var(--sk-card)" fill-opacity="0.62"/>
      <polygon points="1628,644 1634,644 1626,774 1620,774" fill="var(--sk-card)" fill-opacity="0.45"/>
    </g>
    <path d="M1480 638 C1480 649 1660 649 1660 638 C1660 629 1480 629 1480 638 Z" fill="none" stroke="var(--sk-navy)" stroke-width="4.5"/>
    <path d="M1486 638 C1486 646 1654 646 1654 638" fill="none" stroke="var(--sk-card)" stroke-width="2.5"/>
  </g>

  <!-- 18. Full-Width Wooden Table Top & Front Apron -->
  <g id="cups-and-balls-table-top" stroke-linejoin="round" stroke-linecap="round">
    <rect x="-4" y="792" width="1928" height="16" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="4"/>
    <rect x="-4" y="808" width="1928" height="34" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="4"/>
    <!-- Recessed apron panel seams & wooden dowels -->
    <rect x="108" y="815" width="420" height="20" rx="4" fill="var(--sk-pale)" stroke="var(--sk-pale-border)" stroke-width="2.2"/>
    <rect x="572" y="815" width="460" height="20" rx="4" fill="var(--sk-pale)" stroke="var(--sk-pale-border)" stroke-width="2.2"/>
    <rect x="1300" y="815" width="496" height="20" rx="4" fill="var(--sk-pale)" stroke="var(--sk-pale-border)" stroke-width="2.2"/>
    <circle cx="138" cy="825" r="3" fill="var(--sk-blue-line)"/>
    <circle cx="580" cy="825" r="3" fill="var(--sk-blue-line)"/>
    <circle cx="1760" cy="825" r="3" fill="var(--sk-blue-line)"/>
  </g>

  <!-- 19. Allowed Labels on White Plates -->
  <g id="cups-and-balls-labels" stroke-linejoin="round" stroke-linecap="round">
    <!-- Label 1: Eight balls (at the hopper) -->
    <g id="cups-and-balls-label-balls">
      <line x1="850" y1="295" x2="870" y2="295" stroke="var(--sk-navy)" stroke-width="3.5"/>
      <circle cx="850" cy="295" r="4" fill="var(--sk-navy)"/>
      <rect x="870" y="258" width="248" height="67" rx="12" fill="var(--sk-card)" stroke="var(--sk-pale-border)" stroke-width="2.5"/>
      <text x="994" y="307" text-anchor="middle" font-family="inherit" font-weight="650" font-size="46" fill="var(--sk-navy)">Eight balls</text>
    </g>

    <!-- Label 2: Four cups (centered below the four cups on the table front) -->
    <g id="cups-and-balls-label-cups">
      <rect x="1040" y="784" width="250" height="66" rx="12" fill="var(--sk-card)" stroke="var(--sk-pale-border)" stroke-width="2.5"/>
      <text x="1165" y="833" text-anchor="middle" font-family="inherit" font-weight="650" font-size="46" fill="var(--sk-navy)">Four cups</text>
    </g>
  </g>
  </g>
</svg>`;
