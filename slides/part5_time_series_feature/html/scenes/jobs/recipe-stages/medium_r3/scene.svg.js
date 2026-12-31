const ART = `<svg viewBox="0 236 1920 628" width="1920" height="628" xmlns="http://www.w3.org/2000/svg">
  <defs>
    <clipPath id="recipe-stages-window-clip">
      <rect x="1352" y="454" width="376" height="176" rx="4"/>
    </clipPath>
    <clipPath id="recipe-stages-firebox-clip">
      <path d="M276 742 V696 A26 26 0 0 1 302 670 H392 A26 26 0 0 1 418 696 V742 Z"/>
    </clipPath>
  </defs>

  <!-- 1. Kitchen Room Backdrop (calm upper wall for sentences, wainscoting & wood floor below) -->
  <g id="recipe-stages-room">
    <rect x="0" y="236" width="1920" height="538" fill="#f2f6fb"/>
    <!-- Lower wainscoting band -->
    <rect x="0" y="546" width="1920" height="228" fill="var(--sk-pale)"/>
    <line x1="0" y1="546" x2="1920" y2="546" stroke="var(--sk-pale-border)" stroke-width="4"/>
    <line x1="0" y1="556" x2="1920" y2="556" stroke="var(--sk-pale-border)" stroke-width="2"/>
    <!-- Vertical wainscoting planks -->
    <g stroke="var(--sk-pale-border)" stroke-width="2">
      <line x1="120" y1="556" x2="120" y2="758"/>
      <line x1="240" y1="556" x2="240" y2="758"/>
      <line x1="590" y1="556" x2="590" y2="758"/>
      <line x1="710" y1="556" x2="710" y2="758"/>
      <line x1="1190" y1="556" x2="1190" y2="758"/>
      <line x1="1310" y1="556" x2="1310" y2="758"/>
      <line x1="1800" y1="556" x2="1800" y2="758"/>
    </g>
    <!-- Baseboard -->
    <rect x="0" y="756" width="1920" height="18" fill="var(--sk-pale-strong)" stroke="var(--sk-pale-border)" stroke-width="2.5"/>
    <!-- Kitchen wooden floorboards -->
    <rect x="0" y="774" width="1920" height="90" fill="var(--sk-pale-strong)"/>
    <line x1="0" y1="774" x2="1920" y2="774" stroke="var(--sk-blue-line)" stroke-width="3.5"/>
    <g stroke="var(--sk-pale-border)" stroke-width="2">
      <line x1="0" y1="802" x2="1920" y2="802"/>
      <line x1="0" y1="832" x2="1920" y2="832"/>
      <line x1="165" y1="774" x2="165" y2="802"/>
      <line x1="510" y1="802" x2="510" y2="832"/>
      <line x1="825" y1="774" x2="825" y2="802"/>
      <line x1="1140" y1="802" x2="1140" y2="832"/>
      <line x1="1430" y1="774" x2="1430" y2="802"/>
      <line x1="1730" y1="802" x2="1730" y2="832"/>
    </g>
  </g>

  <!-- 2. Left Wall Shelf with Pitcher & Spice Jar -->
  <g id="recipe-stages-left-shelf">
    <!-- Shelf brackets -->
    <path d="M134 494 V526 L158 494 Z" fill="var(--sk-pale-strong)" stroke="var(--sk-blue-line)" stroke-width="2.5" stroke-linejoin="round"/>
    <path d="M236 494 V526 L212 494 Z" fill="var(--sk-pale-strong)" stroke="var(--sk-blue-line)" stroke-width="2.5" stroke-linejoin="round"/>
    <circle cx="141" cy="503" r="2.2" fill="var(--sk-navy)"/>
    <circle cx="229" cy="503" r="2.2" fill="var(--sk-navy)"/>
    <!-- Wooden plank -->
    <rect x="116" y="482" width="140" height="12" rx="4" fill="var(--sk-pale)" stroke="var(--sk-blue-line)" stroke-width="3"/>
    <!-- Ceramic pitcher -->
    <path d="M138 482 L134 446 C134 434 142 426 148 424 V416 H172 V424 C178 426 184 434 184 446 L180 482 Z" fill="var(--sk-card)" stroke="var(--sk-blue-line)" stroke-width="3" stroke-linejoin="round"/>
    <path d="M182 434 C196 434 196 462 181 464" fill="none" stroke="var(--sk-blue-line)" stroke-width="3" stroke-linecap="round"/>
    <line x1="138" y1="456" x2="180" y2="456" stroke="var(--sk-pale-border)" stroke-width="2.5"/>
    <line x1="139" y1="464" x2="179" y2="464" stroke="var(--sk-pale-border)" stroke-width="2.5"/>
    <!-- Small spice canister -->
    <rect x="204" y="446" width="34" height="36" rx="5" fill="var(--sk-pale-strong)" stroke="var(--sk-blue-line)" stroke-width="2.8"/>
    <rect x="201" y="438" width="40" height="9" rx="3" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="2.5"/>
    <circle cx="221" cy="434" r="4" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="2.2"/>
    <rect x="211" y="457" width="20" height="12" rx="2" fill="var(--sk-card)" stroke="var(--sk-pale-border)" stroke-width="1.8"/>
  </g>

  <!-- 3. Wall Clock with One Running Hand -->
  <g id="recipe-stages-clock">
    <circle cx="678" cy="454" r="54" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="4"/>
    <circle cx="678" cy="454" r="44" fill="var(--sk-card)" stroke="var(--sk-blue-line)" stroke-width="2.5"/>
    <!-- 12 hour ticks -->
    <g stroke="var(--sk-navy)" stroke-linecap="round">
      <line x1="678" y1="416" x2="678" y2="424" stroke-width="3"/>
      <line x1="678" y1="484" x2="678" y2="492" stroke-width="3"/>
      <line x1="640" y1="454" x2="648" y2="454" stroke-width="3"/>
      <line x1="708" y1="454" x2="716" y2="454" stroke-width="3"/>
      <line x1="697" y1="421" x2="694" y2="427" stroke-width="2"/>
      <line x1="711" y1="435" x2="705" y2="438" stroke-width="2"/>
      <line x1="711" y1="473" x2="705" y2="470" stroke-width="2"/>
      <line x1="697" y1="487" x2="694" y2="481" stroke-width="2"/>
      <line x1="659" y1="487" x2="662" y2="481" stroke-width="2"/>
      <line x1="645" y1="473" x2="651" y2="470" stroke-width="2"/>
      <line x1="645" y1="435" x2="651" y2="438" stroke-width="2"/>
      <line x1="659" y1="421" x2="662" y2="427" stroke-width="2"/>
    </g>
    <!-- Single running hand (rotated around 678, 454 in scene.js) -->
    <g id="recipe-stages-clock-hand" transform="rotate(0 678 454)">
      <line x1="678" y1="464" x2="678" y2="422" stroke="var(--sk-navy)" stroke-width="4" stroke-linecap="round"/>
      <polygon points="678,417 673,427 683,427" fill="var(--sk-navy)"/>
    </g>
    <circle cx="678" cy="454" r="5.5" fill="var(--sk-accent)" stroke="var(--sk-navy)" stroke-width="2.5"/>
  </g>

  <!-- 4. Middle Wall Shelf with Jars, Rail, Ladle & Hanging Herbs -->
  <g id="recipe-stages-mid-shelf">
    <!-- Corbels -->
    <path d="M1156 494 V522 L1178 494 Z" fill="var(--sk-pale-strong)" stroke="var(--sk-blue-line)" stroke-width="2.5" stroke-linejoin="round"/>
    <path d="M1292 494 V522 L1270 494 Z" fill="var(--sk-pale-strong)" stroke="var(--sk-blue-line)" stroke-width="2.5" stroke-linejoin="round"/>
    <!-- Plank -->
    <rect x="1142" y="482" width="164" height="12" rx="4" fill="var(--sk-pale)" stroke="var(--sk-blue-line)" stroke-width="3"/>
    <!-- Glass spice jars -->
    <rect x="1160" y="444" width="32" height="38" rx="6" fill="var(--sk-card)" stroke="var(--sk-blue-line)" stroke-width="2.5"/>
    <rect x="1165" y="458" width="22" height="20" rx="2" fill="var(--sk-pale-strong)"/>
    <rect x="1162" y="437" width="28" height="8" rx="3" fill="var(--sk-blue-line)" stroke="var(--sk-navy)" stroke-width="2.2"/>
    <rect x="1204" y="450" width="28" height="32" rx="5" fill="var(--sk-card)" stroke="var(--sk-blue-line)" stroke-width="2.5"/>
    <rect x="1209" y="462" width="18" height="16" rx="2" fill="var(--sk-pale-strong)"/>
    <rect x="1206" y="443" width="24" height="8" rx="3" fill="var(--sk-blue-line)" stroke="var(--sk-navy)" stroke-width="2.2"/>
    <rect x="1244" y="440" width="36" height="42" rx="6" fill="var(--sk-card)" stroke="var(--sk-blue-line)" stroke-width="2.5"/>
    <rect x="1250" y="454" width="24" height="24" rx="2" fill="var(--sk-pale-strong)"/>
    <rect x="1247" y="433" width="30" height="8" rx="3" fill="var(--sk-blue-line)" stroke="var(--sk-navy)" stroke-width="2.2"/>
    <!-- Hanging utensil rail -->
    <line x1="1152" y1="514" x2="1296" y2="514" stroke="var(--sk-navy)" stroke-width="3.5" stroke-linecap="round"/>
    <circle cx="1152" cy="514" r="4" fill="var(--sk-navy)"/>
    <circle cx="1296" cy="514" r="4" fill="var(--sk-navy)"/>
    <!-- S-hooks -->
    <path d="M1182 514 C1182 522 1176 522 1176 528" fill="none" stroke="var(--sk-navy)" stroke-width="2.5" stroke-linecap="round"/>
    <path d="M1230 514 C1230 522 1224 522 1224 528" fill="none" stroke="var(--sk-navy)" stroke-width="2.5" stroke-linecap="round"/>
    <path d="M1270 514 C1270 522 1264 522 1264 528" fill="none" stroke="var(--sk-navy)" stroke-width="2.5" stroke-linecap="round"/>
  </g>

  <!-- 5. Hanging Ladle (gently sways) -->
  <g id="recipe-stages-ladle" transform="rotate(0 1178 524)">
    <path d="M1178 524 V594" stroke="var(--sk-navy)" stroke-width="4" stroke-linecap="round"/>
    <circle cx="1178" cy="532" r="2.2" fill="var(--sk-card)"/>
    <path d="M1162 594 H1194 C1194 612 1162 612 1162 594 Z" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="3" stroke-linejoin="round"/>
    <line x1="1166" y1="598" x2="1190" y2="598" stroke="var(--sk-blue-line)" stroke-width="2"/>
  </g>

  <!-- 6. Hanging Herb Bundles (gently sway independently) -->
  <g id="recipe-stages-herb-1" transform="rotate(0 1226 524)">
    <line x1="1226" y1="524" x2="1226" y2="538" stroke="var(--sk-navy)" stroke-width="2.2"/>
    <path d="M1226 538 L1214 584 M1226 538 L1226 590 M1226 538 L1238 582" stroke="var(--sk-blue-line)" stroke-width="2.5" stroke-linecap="round"/>
    <ellipse cx="1214" cy="558" rx="6" ry="3.5" transform="rotate(-30 1214 558)" fill="var(--sk-pale-strong)" stroke="var(--sk-blue-line)" stroke-width="2"/>
    <ellipse cx="1238" cy="558" rx="6" ry="3.5" transform="rotate(30 1238 558)" fill="var(--sk-pale-strong)" stroke="var(--sk-blue-line)" stroke-width="2"/>
    <ellipse cx="1212" cy="574" rx="6.5" ry="3.5" transform="rotate(-25 1212 574)" fill="var(--sk-pale-strong)" stroke="var(--sk-blue-line)" stroke-width="2"/>
    <ellipse cx="1239" cy="572" rx="6.5" ry="3.5" transform="rotate(25 1239 572)" fill="var(--sk-pale-strong)" stroke="var(--sk-blue-line)" stroke-width="2"/>
    <ellipse cx="1226" cy="578" rx="4" ry="7" fill="var(--sk-pale-strong)" stroke="var(--sk-blue-line)" stroke-width="2"/>
    <rect x="1220" y="535" width="12" height="6" rx="2" fill="var(--sk-accent-soft)" stroke="var(--sk-navy)" stroke-width="2"/>
  </g>
  <g id="recipe-stages-herb-2" transform="rotate(0 1266 524)">
    <line x1="1266" y1="524" x2="1266" y2="536" stroke="var(--sk-navy)" stroke-width="2.2"/>
    <path d="M1266 536 L1256 576 M1266 536 L1266 582 M1266 536 L1276 574" stroke="var(--sk-blue-line)" stroke-width="2.5" stroke-linecap="round"/>
    <ellipse cx="1256" cy="554" rx="5.5" ry="3" transform="rotate(-28 1256 554)" fill="var(--sk-pale-strong)" stroke="var(--sk-blue-line)" stroke-width="2"/>
    <ellipse cx="1276" cy="554" rx="5.5" ry="3" transform="rotate(28 1276 554)" fill="var(--sk-pale-strong)" stroke="var(--sk-blue-line)" stroke-width="2"/>
    <ellipse cx="1256" cy="568" rx="5.5" ry="3" transform="rotate(-20 1256 568)" fill="var(--sk-pale-strong)" stroke="var(--sk-blue-line)" stroke-width="2"/>
    <ellipse cx="1276" cy="566" rx="5.5" ry="3" transform="rotate(20 1276 566)" fill="var(--sk-pale-strong)" stroke="var(--sk-blue-line)" stroke-width="2"/>
    <rect x="1261" y="533" width="10" height="6" rx="2" fill="var(--sk-accent-soft)" stroke="var(--sk-navy)" stroke-width="2"/>
  </g>

  <!-- 7. Open Country Casement Window (Right, cleanly below Remember plate) -->
  <g id="recipe-stages-window">
    <!-- Outer wooden trim -->
    <rect x="1338" y="440" width="404" height="202" rx="6" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="4"/>
    <!-- Window sky & rolling hill inside clip -->
    <g clip-path="url(#recipe-stages-window-clip)">
      <rect x="1352" y="454" width="376" height="176" fill="var(--sk-card)"/>
      <path d="M1352 574 Q1445 538 1540 562 T1728 552 V630 H1352 Z" fill="var(--sk-pale)"/>
      <path d="M1352 598 Q1465 572 1585 592 T1728 584 V630 H1352 Z" fill="var(--sk-pale-strong)"/>
      <!-- Soft distant cloud -->
      <path d="M1448 504 H1518 C1526 504 1528 492 1518 490 C1516 480 1502 478 1496 485 C1488 476 1470 480 1468 491 C1456 490 1446 496 1448 504 Z" fill="var(--sk-pale)" stroke="var(--sk-pale-border)" stroke-width="2"/>
    </g>
    <!-- Inner opening border -->
    <rect x="1352" y="454" width="376" height="176" fill="none" stroke="var(--sk-blue-line)" stroke-width="3"/>
    <!-- Left casement sash swung open outward/inward -->
    <g id="recipe-stages-window-sash">
      <polygon points="1352,454 1424,468 1424,616 1352,630" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="3.5" stroke-linejoin="round"/>
      <polygon points="1364,468 1412,477 1412,607 1364,616" fill="var(--sk-card)" stroke="var(--sk-blue-line)" stroke-width="2.5" stroke-linejoin="round"/>
      <line x1="1364" y1="542" x2="1412" y2="542" stroke="var(--sk-blue-line)" stroke-width="2.5"/>
      <!-- Brass hinges & latch -->
      <rect x="1348" y="482" width="9" height="16" rx="2" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="2"/>
      <rect x="1348" y="586" width="9" height="16" rx="2" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="2"/>
      <path d="M1424 536 H1434 V548" fill="none" stroke="var(--sk-navy)" stroke-width="3" stroke-linecap="round"/>
    </g>
    <!-- Window sill -->
    <rect x="1328" y="630" width="424" height="16" rx="4" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="3.5"/>
  </g>

  <!-- 8. Curtain Rod & Billowing Window Curtain -->
  <g id="recipe-stages-curtain-rod">
    <line x1="1322" y1="442" x2="1770" y2="442" stroke="var(--sk-navy)" stroke-width="4" stroke-linecap="round"/>
    <circle cx="1320" cy="442" r="6" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="2.5"/>
    <circle cx="1772" cy="442" r="6" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="2.5"/>
  </g>
  <g id="recipe-stages-curtain" transform="skewX(0)">
    <!-- Curtain rings -->
    <circle cx="1672" cy="444" r="4.5" fill="none" stroke="var(--sk-navy)" stroke-width="2.5"/>
    <circle cx="1696" cy="444" r="4.5" fill="none" stroke="var(--sk-navy)" stroke-width="2.5"/>
    <circle cx="1720" cy="444" r="4.5" fill="none" stroke="var(--sk-navy)" stroke-width="2.5"/>
    <circle cx="1744" cy="444" r="4.5" fill="none" stroke="var(--sk-navy)" stroke-width="2.5"/>
    <!-- Curtain fabric with pleats -->
    <path id="recipe-stages-curtain-body" d="M1664 448 H1754 C1762 504 1766 566 1756 626 C1736 620 1716 630 1696 624 C1678 618 1662 628 1648 620 C1660 564 1664 506 1664 448 Z" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="3.5" stroke-linejoin="round"/>
    <path id="recipe-stages-curtain-fold1" d="M1692 448 C1690 508 1686 566 1676 622" fill="none" stroke="var(--sk-blue-line)" stroke-width="2.5" stroke-linecap="round"/>
    <path id="recipe-stages-curtain-fold2" d="M1722 448 C1724 508 1726 566 1718 624" fill="none" stroke="var(--sk-blue-line)" stroke-width="2.5" stroke-linecap="round"/>
    <!-- Subtle hem band -->
    <path id="recipe-stages-curtain-hem" d="M1652 604 C1676 610 1716 604 1756 608" fill="none" stroke="var(--sk-pale-border)" stroke-width="3" stroke-linecap="round"/>
  </g>

  <!-- 9. Cool Breeze Draft Lines (animated softly in scene.js) -->
  <g id="recipe-stages-breeze" fill="none" stroke="var(--sk-blue-line)" stroke-width="2.5" stroke-linecap="round">
    <path id="recipe-stages-breeze-1" d="M1634 494 C1596 490 1564 504 1528 500 C1504 498 1486 486 1468 492"/>
    <path id="recipe-stages-breeze-2" d="M1648 532 C1608 526 1574 542 1534 536 C1506 532 1486 520 1462 528"/>
    <path id="recipe-stages-breeze-3" d="M1618 566 C1584 562 1554 574 1520 570"/>
  </g>

  <!-- 10. Cast-Iron Flue Pipe (Far Left, clear of p1) -->
  <g id="recipe-stages-flue">
    <!-- Vertical flue pipe -->
    <rect x="44" y="236" width="44" height="402" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="4"/>
    <rect x="70" y="236" width="18" height="402" fill="var(--sk-blue-deep)"/>
    <!-- 90-degree elbow into left side of stove -->
    <path d="M44 634 V662 C44 684 62 698 84 698 H210 V654 H94 C89 654 88 651 88 646 V634 Z" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="4" stroke-linejoin="round"/>
    <!-- Riveted collars -->
    <rect x="38" y="346" width="56" height="14" rx="4" fill="var(--sk-blue-deep)" stroke="var(--sk-navy)" stroke-width="3"/>
    <circle cx="48" cy="353" r="2.2" fill="var(--sk-pale)"/>
    <circle cx="84" cy="353" r="2.2" fill="var(--sk-pale)"/>
    <rect x="38" y="518" width="56" height="14" rx="4" fill="var(--sk-blue-deep)" stroke="var(--sk-navy)" stroke-width="3"/>
    <circle cx="48" cy="525" r="2.2" fill="var(--sk-pale)"/>
    <circle cx="84" cy="525" r="2.2" fill="var(--sk-pale)"/>
    <!-- Wall bracket -->
    <rect x="0" y="426" width="44" height="12" fill="var(--sk-navy)"/>
    <!-- Damper handle -->
    <line x1="88" y1="576" x2="116" y2="576" stroke="var(--sk-navy)" stroke-width="4" stroke-linecap="round"/>
    <circle cx="118" cy="576" r="5.5" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="3"/>
    <!-- Stove connection flange -->
    <rect x="196" y="646" width="14" height="60" rx="3" fill="var(--sk-blue-deep)" stroke="var(--sk-navy)" stroke-width="3"/>
  </g>

  <!-- 11. Station 1 (Left): Cast-Iron Stove ("Heat") -->
  <g id="recipe-stages-stove">
    <!-- Ground shadow -->
    <ellipse cx="380" cy="790" rx="188" ry="12" fill="var(--sk-pale-border)" opacity="0.55"/>
    <!-- Curved cast-iron legs -->
    <path d="M230 760 L216 790 H244 L254 760 Z" fill="var(--sk-blue-deep)" stroke="var(--sk-navy)" stroke-width="4" stroke-linejoin="round"/>
    <path d="M530 760 L544 790 H516 L506 760 Z" fill="var(--sk-blue-deep)" stroke="var(--sk-navy)" stroke-width="4" stroke-linejoin="round"/>
    <!-- Main iron body -->
    <rect x="208" y="628" width="344" height="134" rx="10" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="4.5"/>
    <!-- Side depth panel (flat second tone) -->
    <rect x="498" y="630" width="52" height="130" rx="4" fill="var(--sk-blue-deep)"/>
    <line x1="498" y1="630" x2="498" y2="760" stroke="var(--sk-navy)" stroke-width="3"/>
    <!-- Cast-iron cooktop lip -->
    <rect x="196" y="616" width="368" height="16" rx="5" fill="var(--sk-blue-deep)" stroke="var(--sk-navy)" stroke-width="4"/>
    <!-- Burner grate under pot -->
    <rect x="284" y="608" width="192" height="8" rx="3" fill="var(--sk-navy)"/>
    <line x1="308" y1="604" x2="308" y2="616" stroke="var(--sk-navy)" stroke-width="4" stroke-linecap="round"/>
    <line x1="344" y1="604" x2="344" y2="616" stroke="var(--sk-navy)" stroke-width="4" stroke-linecap="round"/>
    <line x1="380" y1="604" x2="380" y2="616" stroke="var(--sk-navy)" stroke-width="4" stroke-linecap="round"/>
    <line x1="416" y1="604" x2="416" y2="616" stroke="var(--sk-navy)" stroke-width="4" stroke-linecap="round"/>
    <line x1="452" y1="604" x2="452" y2="616" stroke="var(--sk-navy)" stroke-width="4" stroke-linecap="round"/>
    <!-- Recessed Firebox Door -->
    <rect x="242" y="646" width="212" height="106" rx="8" fill="var(--sk-blue-deep)" stroke="var(--sk-navy)" stroke-width="3.5"/>
    <!-- Firebox glowing interior window -->
    <g clip-path="url(#recipe-stages-firebox-clip)">
      <path d="M276 742 V696 A26 26 0 0 1 302 670 H392 A26 26 0 0 1 418 696 V742 Z" fill="var(--sk-navy)"/>
      <!-- Glowing coals & embers -->
      <path id="recipe-stages-embers" d="M272 742 C288 716 312 722 332 710 C350 720 374 712 394 724 C406 716 418 726 424 742 Z" fill="var(--sk-accent)"/>
      <path d="M294 742 C308 726 326 732 346 722 C366 732 384 724 402 742 Z" fill="var(--sk-accent-soft)"/>
      <!-- Vertical iron grate bars -->
      <line x1="306" y1="670" x2="306" y2="742" stroke="var(--sk-navy)" stroke-width="5"/>
      <line x1="334" y1="670" x2="334" y2="742" stroke="var(--sk-navy)" stroke-width="5"/>
      <line x1="362" y1="670" x2="362" y2="742" stroke="var(--sk-navy)" stroke-width="5"/>
      <line x1="390" y1="670" x2="390" y2="742" stroke="var(--sk-navy)" stroke-width="5"/>
    </g>
    <path d="M276 742 V696 A26 26 0 0 1 302 670 H392 A26 26 0 0 1 418 696 V742 Z" fill="none" stroke="var(--sk-navy)" stroke-width="3.5"/>
    <!-- Door hinges & latch -->
    <rect x="236" y="664" width="12" height="18" rx="3" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="2.5"/>
    <rect x="236" y="718" width="12" height="18" rx="3" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="2.5"/>
    <rect x="436" y="692" width="10" height="22" rx="3" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="2.5"/>
    <line x1="446" y1="702" x2="462" y2="696" stroke="var(--sk-navy)" stroke-width="3.5" stroke-linecap="round"/>
    <!-- Corner rivets & front vent slots -->
    <circle cx="222" cy="642" r="3" fill="var(--sk-pale)"/>
    <circle cx="222" cy="748" r="3" fill="var(--sk-pale)"/>
    <circle cx="484" cy="642" r="3" fill="var(--sk-pale)"/>
    <circle cx="484" cy="748" r="3" fill="var(--sk-pale)"/>
    <rect x="514" y="654" width="22" height="6" rx="3" fill="var(--sk-navy)"/>
    <rect x="514" y="668" width="22" height="6" rx="3" fill="var(--sk-navy)"/>
    <rect x="514" y="682" width="22" height="6" rx="3" fill="var(--sk-navy)"/>
    <!-- Side towel rail -->
    <path d="M552 648 H572 V708 H552" fill="none" stroke="var(--sk-navy)" stroke-width="3.5" stroke-linecap="round" stroke-linejoin="round"/>
  </g>

  <!-- 12. Animated Stove Flames (orange ONLY for the active heat source) -->
  <g id="recipe-stages-flames">
    <path id="recipe-stages-flame-1" d="M306 610 C298 594 306 580 314 574 C318 586 326 594 320 610 Z" fill="var(--sk-accent)" stroke="var(--sk-navy)" stroke-width="2.2" stroke-linejoin="round"/>
    <path id="recipe-stages-flame-2" d="M338 610 C328 588 340 568 352 560 C358 578 370 590 360 610 Z" fill="var(--sk-accent)" stroke="var(--sk-navy)" stroke-width="2.2" stroke-linejoin="round"/>
    <path id="recipe-stages-flame-3" d="M370 610 C360 584 374 562 384 554 C394 572 404 588 394 610 Z" fill="var(--sk-accent)" stroke="var(--sk-navy)" stroke-width="2.2" stroke-linejoin="round"/>
    <path id="recipe-stages-flame-4" d="M402 610 C394 588 406 570 416 562 C424 578 432 590 424 610 Z" fill="var(--sk-accent)" stroke="var(--sk-navy)" stroke-width="2.2" stroke-linejoin="round"/>
    <path id="recipe-stages-flame-5" d="M436 610 C430 594 438 580 446 574 C452 586 458 594 450 610 Z" fill="var(--sk-accent)" stroke="var(--sk-navy)" stroke-width="2.2" stroke-linejoin="round"/>
    <!-- Inner bright flame cores -->
    <path id="recipe-stages-flame-core-1" d="M344 610 C340 596 348 586 352 580 C356 590 360 598 356 610 Z" fill="var(--sk-accent-soft)"/>
    <path id="recipe-stages-flame-core-2" d="M378 610 C374 592 382 580 385 574 C390 586 394 596 389 610 Z" fill="var(--sk-accent-soft)"/>
    <path id="recipe-stages-flame-core-3" d="M410 610 C406 596 412 586 416 582 C420 590 424 598 419 610 Z" fill="var(--sk-accent-soft)"/>
  </g>

  <!-- 13. Sleeping Dog on a Braided Rug (between stove & stand, breathing gently) -->
  <g id="recipe-stages-dog">
    <!-- Braided oval floor rug -->
    <ellipse cx="672" cy="792" rx="88" ry="18" fill="var(--sk-pale)" stroke="var(--sk-blue-line)" stroke-width="3"/>
    <ellipse cx="672" cy="792" rx="70" ry="12" fill="none" stroke="var(--sk-pale-border)" stroke-width="2.2" stroke-dasharray="10 6"/>
    <!-- Curled tail -->
    <path d="M726 774 C746 766 750 784 734 790" fill="none" stroke="var(--sk-navy)" stroke-width="5" stroke-linecap="round"/>
    <!-- Breathing torso (animated subtly around base y=786) -->
    <g id="recipe-stages-dog-body">
      <path d="M622 786 C622 746 664 738 696 744 C724 750 734 768 730 786 Z" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="3.5" stroke-linejoin="round"/>
      <!-- Soft back patch -->
      <path d="M666 744 C684 742 706 748 714 762 C700 766 678 764 664 754 Z" fill="var(--sk-pale-border)"/>
    </g>
    <!-- Collar -->
    <path d="M634 760 C642 768 648 776 648 784" fill="none" stroke="var(--sk-blue-mid)" stroke-width="5" stroke-linecap="round"/>
    <!-- Paws tucked under chin -->
    <ellipse cx="614" cy="786" rx="16" ry="7" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="3"/>
    <ellipse cx="640" cy="788" rx="14" ry="6.5" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="3"/>
    <!-- Sleeping head -->
    <path d="M602 778 C598 760 614 750 632 754 C644 756 648 768 644 780 C634 786 610 786 602 778 Z" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="3.5" stroke-linejoin="round"/>
    <!-- Floppy ear -->
    <path d="M626 756 C638 756 646 768 642 780 C634 782 628 772 626 756 Z" fill="var(--sk-blue-line)" stroke="var(--sk-navy)" stroke-width="3" stroke-linejoin="round"/>
    <!-- Closed eye & nose -->
    <path d="M610 768 Q616 772 622 768" fill="none" stroke="var(--sk-navy)" stroke-width="2.5" stroke-linecap="round"/>
    <circle cx="601" cy="774" r="3.8" fill="var(--sk-navy)"/>
  </g>

  <!-- 14. Station 2 (Middle): Wooden Stand with Cloth ("Hold") -->
  <g id="recipe-stages-stand">
    <!-- Ground shadow -->
    <ellipse cx="960" cy="790" rx="182" ry="12" fill="var(--sk-pale-border)" opacity="0.55"/>
    <!-- Four wooden legs -->
    <rect x="802" y="652" width="22" height="138" rx="3" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="4"/>
    <rect x="1096" y="652" width="22" height="138" rx="3" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="4"/>
    <!-- Lower wooden shelf -->
    <rect x="824" y="742" width="272" height="14" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="3.5"/>
    <!-- Folded kitchen towel & bowl on lower shelf -->
    <rect x="846" y="724" width="66" height="18" rx="4" fill="var(--sk-card)" stroke="var(--sk-blue-line)" stroke-width="2.8"/>
    <line x1="846" y1="733" x2="912" y2="733" stroke="var(--sk-pale-border)" stroke-width="2.5"/>
    <path d="M1016 720 H1072 C1070 738 1058 742 1044 742 C1030 742 1018 738 1016 720 Z" fill="var(--sk-card)" stroke="var(--sk-blue-line)" stroke-width="2.8" stroke-linejoin="round"/>
    <!-- Apron & under-counter drawer -->
    <rect x="824" y="652" width="272" height="54" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="3.5"/>
    <rect x="842" y="660" width="236" height="38" rx="4" fill="var(--sk-pale-strong)" stroke="var(--sk-blue-line)" stroke-width="2.5"/>
    <!-- Drawer cup pull & bolts -->
    <path d="M944 676 H976 C976 688 944 688 944 676 Z" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="2.5" stroke-linejoin="round"/>
    <circle cx="813" cy="664" r="2.8" fill="var(--sk-navy)"/>
    <circle cx="1107" cy="664" r="2.8" fill="var(--sk-navy)"/>
    <circle cx="813" cy="749" r="2.8" fill="var(--sk-navy)"/>
    <circle cx="1107" cy="749" r="2.8" fill="var(--sk-navy)"/>
    <!-- Thick butcher-block plank top -->
    <rect x="782" y="632" width="356" height="22" rx="5" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="4"/>
    <line x1="840" y1="632" x2="840" y2="654" stroke="var(--sk-pale-border)" stroke-width="2"/>
    <line x1="912" y1="632" x2="912" y2="654" stroke="var(--sk-pale-border)" stroke-width="2"/>
    <line x1="1010" y1="632" x2="1010" y2="654" stroke="var(--sk-pale-border)" stroke-width="2"/>
    <line x1="1080" y1="632" x2="1080" y2="654" stroke="var(--sk-pale-border)" stroke-width="2"/>
  </g>

  <!-- 15. Folded Woven Cloth / Trivet Pad on Stand -->
  <g id="recipe-stages-cloth">
    <!-- Top cloth pad -->
    <path d="M842 632 L852 624 H1068 L1078 632 Z" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="3" stroke-linejoin="round"/>
    <!-- Draped cloth front flap -->
    <path d="M842 632 H1078 L1082 674 C1060 668 1038 678 1016 672 C994 666 972 678 950 672 C928 666 906 678 884 672 C866 668 852 676 838 672 Z" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="3.2" stroke-linejoin="round"/>
    <!-- Woven decorative stripes -->
    <line x1="844" y1="648" x2="1076" y2="648" stroke="var(--sk-blue-line)" stroke-width="3"/>
    <line x1="843" y1="656" x2="1077" y2="656" stroke="var(--sk-pale-border)" stroke-width="2.5"/>
    <!-- Subtle vertical weave seams -->
    <line x1="896" y1="634" x2="894" y2="670" stroke="var(--sk-pale-border)" stroke-width="1.8"/>
    <line x1="960" y1="634" x2="960" y2="670" stroke="var(--sk-pale-border)" stroke-width="1.8"/>
    <line x1="1024" y1="634" x2="1026" y2="670" stroke="var(--sk-pale-border)" stroke-width="1.8"/>
  </g>

  <!-- 16. Station 3 (Right): Window-Side Counter & Wire Cooling Rack ("Cool") -->
  <g id="recipe-stages-rack-table">
    <!-- Ground shadow -->
    <ellipse cx="1520" cy="790" rx="188" ry="12" fill="var(--sk-pale-border)" opacity="0.55"/>
    <!-- Counter legs -->
    <rect x="1352" y="654" width="22" height="136" rx="3" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="4"/>
    <rect x="1668" y="654" width="22" height="136" rx="3" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="4"/>
    <!-- Stretcher bar -->
    <rect x="1374" y="746" width="294" height="12" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="3"/>
    <!-- Side corbels -->
    <path d="M1374 654 H1410 L1374 690 Z" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="3" stroke-linejoin="round"/>
    <path d="M1668 654 H1632 L1668 690 Z" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="3" stroke-linejoin="round"/>
    <!-- Tabletop slab -->
    <rect x="1332" y="636" width="378" height="18" rx="4" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="4"/>
  </g>

  <!-- 17. Metal Wire Cooling Rack -->
  <g id="recipe-stages-rack">
    <!-- Arched wire feet -->
    <path d="M1388 636 V624 C1388 618 1396 618 1396 624 V636" fill="none" stroke="var(--sk-navy)" stroke-width="3.5" stroke-linecap="round"/>
    <path d="M1516 636 V624 C1516 618 1524 618 1524 624 V636" fill="none" stroke="var(--sk-navy)" stroke-width="3.5" stroke-linecap="round"/>
    <path d="M1644 636 V624 C1644 618 1652 618 1652 624 V636" fill="none" stroke="var(--sk-navy)" stroke-width="3.5" stroke-linecap="round"/>
    <!-- Outer wire frame -->
    <rect x="1378" y="614" width="284" height="12" rx="6" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="3.5"/>
    <!-- Cross wire grid rods -->
    <g stroke="var(--sk-blue-line)" stroke-width="2.5">
      <line x1="1406" y1="614" x2="1406" y2="626"/>
      <line x1="1434" y1="614" x2="1434" y2="626"/>
      <line x1="1462" y1="614" x2="1462" y2="626"/>
      <line x1="1490" y1="614" x2="1490" y2="626"/>
      <line x1="1518" y1="614" x2="1518" y2="626"/>
      <line x1="1546" y1="614" x2="1546" y2="626"/>
      <line x1="1574" y1="614" x2="1574" y2="626"/>
      <line x1="1602" y1="614" x2="1602" y2="626"/>
      <line x1="1630" y1="614" x2="1630" y2="626"/>
    </g>
    <!-- Top wire rail -->
    <line x1="1382" y1="614" x2="1658" y2="614" stroke="var(--sk-navy)" stroke-width="3.5" stroke-linecap="round"/>
  </g>

  <!-- 18. Directional Progression Arrows (Heat -> Hold -> Cool) -->
  <g id="recipe-stages-arrows" fill="none" stroke="var(--sk-blue-line)" stroke-width="3.5" stroke-linecap="round" stroke-linejoin="round">
    <path d="M608 608 Q674 590 738 608"/>
    <polyline points="724,598 740,608 722,616"/>
    <path d="M1174 608 Q1238 590 1300 608"/>
    <polyline points="1286,598 1302,608 1284,616"/>
  </g>

  <!-- 19. Station Labels (Heat, Hold, Cool — >= 40px, white plates, above y=850) -->
  <g id="recipe-stages-labels">
    <g id="recipe-stages-label-heat">
      <rect id="recipe-stages-plate-heat" x="308" y="794" width="144" height="52" rx="12" fill="var(--sk-card)" stroke="var(--sk-blue-line)" stroke-width="3"/>
      <text x="380" y="834" text-anchor="middle" font-family="inherit" font-weight="650" font-size="42" fill="var(--sk-navy)">Heat</text>
    </g>
    <g id="recipe-stages-label-hold">
      <rect id="recipe-stages-plate-hold" x="888" y="794" width="144" height="52" rx="12" fill="var(--sk-card)" stroke="var(--sk-blue-line)" stroke-width="3"/>
      <text x="960" y="834" text-anchor="middle" font-family="inherit" font-weight="650" font-size="42" fill="var(--sk-navy)">Hold</text>
    </g>
    <g id="recipe-stages-label-cool">
      <rect id="recipe-stages-plate-cool" x="1448" y="794" width="144" height="52" rx="12" fill="var(--sk-card)" stroke="var(--sk-blue-line)" stroke-width="3"/>
      <text x="1520" y="834" text-anchor="middle" font-family="inherit" font-weight="650" font-size="42" fill="var(--sk-navy)">Cool</text>
    </g>
  </g>

  <!-- 20. Steam Layer (populated in scene.js setup, animated in draw) -->
  <g id="recipe-stages-steam-layer"></g>

  <!-- 21. Hero Enamel Soup Pot with Handles, Bubbles & Rattling Lid -->
  <g id="recipe-stages-pot" transform="translate(380 612)">
    <!-- Left & Right riveted arched side handles -->
    <path d="M-86 -72 C-118 -72 -118 -38 -86 -38" fill="none" stroke="var(--sk-navy)" stroke-width="6" stroke-linecap="round"/>
    <path d="M86 -72 C118 -72 118 -38 86 -38" fill="none" stroke="var(--sk-navy)" stroke-width="6" stroke-linecap="round"/>
    <rect x="-92" y="-77" width="10" height="44" rx="3" fill="var(--sk-blue-deep)" stroke="var(--sk-navy)" stroke-width="2.5"/>
    <rect x="82" y="-77" width="10" height="44" rx="3" fill="var(--sk-blue-deep)" stroke="var(--sk-navy)" stroke-width="2.5"/>
    <circle cx="-87" cy="-68" r="2.2" fill="var(--sk-pale)"/>
    <circle cx="-87" cy="-42" r="2.2" fill="var(--sk-pale)"/>
    <circle cx="87" cy="-68" r="2.2" fill="var(--sk-pale)"/>
    <circle cx="87" cy="-42" r="2.2" fill="var(--sk-pale)"/>

    <!-- Main enamel pot body -->
    <path d="M-88 -94 H88 V-24 C88 -6 72 0 54 0 H-54 C-72 0 -88 -6 -88 -24 Z" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="4.5" stroke-linejoin="round"/>
    <!-- Flat second tone side band on pot -->
    <path d="M44 -94 H88 V-24 C88 -6 72 0 54 0 H38 C50 -4 52 -16 52 -32 Z" fill="var(--sk-blue-band)"/>
    <path d="M-88 -94 H88 V-24 C88 -6 72 0 54 0 H-54 C-72 0 -88 -6 -88 -24 Z" fill="none" stroke="var(--sk-navy)" stroke-width="4.5" stroke-linejoin="round"/>
    <!-- Enamel decorative band & rolled rim -->
    <line x1="-86" y1="-22" x2="86" y2="-22" stroke="var(--sk-pale)" stroke-width="3" opacity="0.75"/>
    <rect x="-94" y="-100" width="188" height="10" rx="5" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="3.5"/>

    <!-- Rising boiling bubbles layer (populated in setup, active during Heat) -->
    <g id="recipe-stages-bubbles"></g>

    <!-- Domed Enamel Lid (tilts/rattles gently when boiling, settles when holding/cooling) -->
    <g id="recipe-stages-pot-lid" transform="translate(0 0) rotate(0)">
      <!-- Top loop handle -->
      <path d="M-24 -124 C-24 -144 24 -144 24 -124" fill="none" stroke="var(--sk-navy)" stroke-width="5.5" stroke-linecap="round"/>
      <!-- Domed lid body -->
      <path d="M-90 -100 C-84 -124 -44 -128 0 -128 C44 -128 84 -124 90 -100 Z" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="4" stroke-linejoin="round"/>
      <path d="M36 -126 C64 -124 84 -118 90 -100 H46 C44 -112 40 -120 36 -126 Z" fill="var(--sk-blue-band)"/>
      <path d="M-90 -100 C-84 -124 -44 -128 0 -128 C44 -128 84 -124 90 -100 Z" fill="none" stroke="var(--sk-navy)" stroke-width="4" stroke-linejoin="round"/>
      <!-- Lid rim & handle rivets -->
      <rect x="-95" y="-103" width="190" height="7" rx="3.5" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="3"/>
      <circle cx="-24" cy="-123" r="3" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="2"/>
      <circle cx="24" cy="-123" r="3" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="2"/>
    </g>
  </g>

  <!-- 22. Arm in a Sleeve Coming from Above-Center (between p1 and Remember) -->
  <g id="recipe-stages-arm" opacity="0">
    <!-- Upper arm in rolled shirt sleeve (positioned by JS) -->
    <g id="recipe-stages-arm-upper">
      <path id="recipe-stages-sleeve-path" d="M944 236 L980 236 L976 380 L948 380 Z" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="4" stroke-linejoin="round"/>
      <path id="recipe-stages-sleeve-seam" d="M962 246 L962 368" fill="none" stroke="var(--sk-pale-border)" stroke-width="2.5" stroke-linecap="round"/>
      <rect id="recipe-stages-sleeve-cuff" x="942" y="366" width="40" height="16" rx="5" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="3.5"/>
    </g>
    <!-- Forearm & wrist (positioned by JS) -->
    <g id="recipe-stages-arm-forearm">
      <line id="recipe-stages-forearm-outline" x1="962" y1="378" x2="962" y2="468" stroke="var(--sk-navy)" stroke-width="30" stroke-linecap="round"/>
      <line id="recipe-stages-forearm-fill" x1="962" y1="378" x2="962" y2="468" stroke="var(--sk-pale-strong)" stroke-width="22" stroke-linecap="round"/>
    </g>
    <!-- Detailed hand gripping the pot's top handle (translated to handX, handY by JS) -->
    <g id="recipe-stages-arm-hand" transform="translate(962 468)">
      <!-- Palm & back of hand -->
      <path d="M-20 -16 C-24 -2 -24 14 -14 20 H14 C24 14 24 -2 20 -16 Z" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="3.5" stroke-linejoin="round"/>
      <!-- Curled fingers wrapped around handle -->
      <rect x="-18" y="8" width="9" height="14" rx="4" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="3"/>
      <rect x="-9" y="10" width="9" height="14" rx="4" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="3"/>
      <rect x="0" y="10" width="9" height="14" rx="4" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="3"/>
      <rect x="9" y="8" width="9" height="14" rx="4" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="3"/>
      <!-- Thumb -->
      <path d="M-20 0 C-30 2 -30 14 -18 14" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="3.2" stroke-linecap="round" stroke-linejoin="round"/>
    </g>
  </g>
</svg>`;
