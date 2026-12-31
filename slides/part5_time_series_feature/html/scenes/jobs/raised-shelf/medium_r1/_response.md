JavaScript
FILE: scene.svg.js
const ART = `<svg viewBox="0 236 1920 628" xmlns="http://www.w3.org/2000/svg">
  <defs>
    <clipPath id="raised-shelf-clip-spindle-l">
      <rect x="750" y="524" width="20" height="248"/>
    </clipPath>
    <clipPath id="raised-shelf-clip-spindle-r">
      <rect x="1510" y="524" width="20" height="248"/>
    </clipPath>
    <clipPath id="raised-shelf-clip-chain">
      <rect x="554" y="652" width="44" height="136"/>
    </clipPath>
  </defs>

  <!-- 1. Workshop backdrop, wainscoting, baseboard & floor -->
  <g id="raised-shelf-backdrop">
    <rect x="0" y="616" width="1920" height="218" fill="var(--sk-pale)" opacity="0.55"/>
    <line x1="0" y1="616" x2="1920" y2="616" stroke="var(--sk-pale-border)" stroke-width="3"/>
    <line x1="0" y1="624" x2="1920" y2="624" stroke="var(--sk-pale-border)" stroke-width="1.8"/>
    <g stroke="var(--sk-pale-border)" stroke-width="1.6" opacity="0.65">
      <line x1="140" y1="624" x2="140" y2="814"/>
      <line x1="340" y1="624" x2="340" y2="814"/>
      <line x1="540" y1="624" x2="540" y2="814"/>
      <line x1="740" y1="624" x2="740" y2="814"/>
      <line x1="940" y1="624" x2="940" y2="814"/>
      <line x1="1140" y1="624" x2="1140" y2="814"/>
      <line x1="1340" y1="624" x2="1340" y2="814"/>
      <line x1="1540" y1="624" x2="1540" y2="814"/>
      <line x1="1740" y1="624" x2="1740" y2="814"/>
    </g>
    <rect x="0" y="814" width="1920" height="20" fill="var(--sk-pale-strong)" stroke="var(--sk-pale-border)" stroke-width="2"/>
    <rect x="0" y="834" width="1920" height="30" fill="var(--sk-pale)"/>
    <line x1="0" y1="834" x2="1920" y2="834" stroke="var(--sk-navy)" stroke-width="4.5"/>
    <line x1="220" y1="834" x2="180" y2="864" stroke="var(--sk-pale-border)" stroke-width="2"/>
    <line x1="640" y1="834" x2="615" y2="864" stroke="var(--sk-pale-border)" stroke-width="2"/>
    <line x1="1080" y1="834" x2="1080" y2="864" stroke="var(--sk-pale-border)" stroke-width="2"/>
    <line x1="1490" y1="834" x2="1520" y2="864" stroke="var(--sk-pale-border)" stroke-width="2"/>

    <!-- Ground shadows -->
    <ellipse cx="186" cy="837" rx="76" ry="7" fill="var(--sk-pale-border)" opacity="0.55"/>
    <ellipse cx="428" cy="837" rx="74" ry="8" fill="var(--sk-pale-border)" opacity="0.6"/>
    <ellipse cx="585" cy="837" rx="64" ry="7" fill="var(--sk-pale-border)" opacity="0.55"/>
    <ellipse cx="760" cy="837" rx="54" ry="7" fill="var(--sk-pale-border)" opacity="0.55"/>
    <ellipse cx="1520" cy="837" rx="54" ry="7" fill="var(--sk-pale-border)" opacity="0.55"/>
    <ellipse cx="1655" cy="837" rx="52" ry="7" fill="var(--sk-pale-border)" opacity="0.55"/>
  </g>

  <!-- 2. Quiet ambient workshop dust motes -->
  <g id="raised-shelf-dust" fill="var(--sk-pale-border)" opacity="0.55">
    <circle id="raised-shelf-mote-0" cx="690" cy="540" r="3"/>
    <circle id="raised-shelf-mote-1" cx="980" cy="495" r="2.5"/>
    <circle id="raised-shelf-mote-2" cx="1290" cy="510" r="3"/>
    <circle id="raised-shelf-mote-3" cx="315" cy="555" r="2.5"/>
  </g>

  <!-- 3. Far-left pottery studio stool & clay supplies -->
  <g id="raised-shelf-pottery-bench">
    <!-- Stool legs -->
    <path d="M138 746 L124 834 M234 746 L248 834 M186 746 L186 834" stroke="var(--sk-blue-line)" stroke-width="4" stroke-linecap="round"/>
    <rect x="133" y="790" width="106" height="8" rx="3" fill="var(--sk-pale-strong)" stroke="var(--sk-blue-line)" stroke-width="2.5"/>
    <!-- Stool seat -->
    <rect x="118" y="732" width="136" height="16" rx="6" fill="var(--sk-pale-strong)" stroke="var(--sk-blue-line)" stroke-width="3.5"/>
    <!-- Clay bucket on floor beside stool -->
    <path d="M150 758 L156 828 Q186 834 216 828 L222 758 Z" fill="var(--sk-pale)" stroke="var(--sk-blue-line)" stroke-width="3" stroke-linejoin="round"/>
    <line x1="152" y1="776" x2="220" y2="776" stroke="var(--sk-blue-line)" stroke-width="2.5"/>
    <line x1="154" y1="812" x2="218" y2="812" stroke="var(--sk-blue-line)" stroke-width="2.5"/>
    <line x1="172" y1="758" x2="174" y2="829" stroke="var(--sk-pale-border)" stroke-width="2"/>
    <line x1="200" y1="758" x2="198" y2="829" stroke="var(--sk-pale-border)" stroke-width="2"/>
    <ellipse cx="186" cy="758" rx="36" ry="6" fill="var(--sk-pale-strong)" stroke="var(--sk-blue-line)" stroke-width="2.5"/>
    <!-- Stacked unfired bowls on stool -->
    <path d="M142 710 Q144 732 172 732 Q200 732 202 710 Z" fill="var(--sk-card)" stroke="var(--sk-blue-line)" stroke-width="3" stroke-linejoin="round"/>
    <path d="M150 694 Q152 710 172 710 Q192 710 194 694 Z" fill="var(--sk-pale)" stroke="var(--sk-blue-line)" stroke-width="2.8" stroke-linejoin="round"/>
    <!-- Wooden sponge & rib on stool -->
    <rect x="208" y="720" width="28" height="12" rx="5" fill="var(--sk-pale)" stroke="var(--sk-blue-line)" stroke-width="2.5"/>
  </g>

  <!-- 4. Wall-mounted structural steel frame for the lifting shelf -->
  <g id="raised-shelf-wall-frame">
    <!-- Vertical wall backing posts -->
    <rect x="734" y="502" width="52" height="332" rx="6" fill="var(--sk-pale-strong)" stroke="var(--sk-blue-line)" stroke-width="3.5"/>
    <rect x="1494" y="502" width="52" height="332" rx="6" fill="var(--sk-pale-strong)" stroke="var(--sk-blue-line)" stroke-width="3.5"/>
    <!-- Guide rail slots inside wall posts -->
    <rect x="746" y="524" width="28" height="248" rx="4" fill="var(--sk-card)" stroke="var(--sk-pale-border)" stroke-width="2"/>
    <rect x="1506" y="524" width="28" height="248" rx="4" fill="var(--sk-card)" stroke="var(--sk-pale-border)" stroke-width="2"/>
    <!-- Floor anchor plates -->
    <rect x="716" y="820" width="88" height="14" rx="4" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="3.5"/>
    <rect x="1476" y="820" width="88" height="14" rx="4" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="3.5"/>
    <!-- Top wall anchor brackets & bolts -->
    <rect x="722" y="504" width="76" height="24" rx="5" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="3.5"/>
    <rect x="1482" y="504" width="76" height="24" rx="5" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="3.5"/>
    <circle cx="734" cy="516" r="4" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2"/>
    <circle cx="786" cy="516" r="4" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2"/>
    <circle cx="1494" cy="516" r="4" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2"/>
    <circle cx="1546" cy="516" r="4" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2"/>
    <!-- Horizontal wall tie bar behind lower drive -->
    <rect x="786" y="796" width="708" height="14" rx="3" fill="var(--sk-pale-strong)" stroke="var(--sk-pale-border)" stroke-width="2"/>
  </g>

  <!-- 5. Reference baselines (starting shelf height & level-lifted height) -->
  <g id="raised-shelf-baseline">
    <line x1="728" y1="744" x2="1622" y2="744" stroke="var(--sk-blue-line)" stroke-width="2.5" stroke-dasharray="10 8" opacity="0.75"/>
    <line id="raised-shelf-level-ref" x1="728" y1="676" x2="1560" y2="676" stroke="var(--sk-accent)" stroke-width="2.2" stroke-dasharray="8 8" opacity="0"/>
  </g>

  <!-- 6. Left & right threaded leadscrew spindles -->
  <g id="raised-shelf-left-spindle">
    <rect x="752" y="526" width="16" height="244" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="3"/>
    <g id="raised-shelf-threads-l" clip-path="url(#raised-shelf-clip-spindle-l)"></g>
    <rect x="746" y="524" width="28" height="10" rx="2" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="2.5"/>
  </g>

  <g id="raised-shelf-right-spindle">
    <rect x="1512" y="526" width="16" height="244" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="3"/>
    <g id="raised-shelf-threads-r" clip-path="url(#raised-shelf-clip-spindle-r)"></g>
    <rect x="1506" y="524" width="28" height="10" rx="2" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="2.5"/>
  </g>

  <!-- 7. Horizontal drive shaft & bearings -->
  <g id="raised-shelf-drive-shaft">
    <rect x="580" y="776" width="950" height="12" rx="4" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="3"/>
    <!-- Mid-span pillow block bearing -->
    <path d="M1114 834 L1124 790 L1156 790 L1166 834 Z" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="3" stroke-linejoin="round"/>
    <rect x="1126" y="772" width="28" height="20" rx="4" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="3"/>
    <circle cx="1140" cy="782" r="4" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2"/>
    <!-- Rotating shaft stripe markers (updated in JS) -->
    <g id="raised-shelf-shaft-marks" stroke="var(--sk-blue-line)" stroke-width="2.5" stroke-linecap="round"></g>
  </g>

  <!-- 8. Left bevel gear housing & sliding dog clutch -->
  <g id="raised-shelf-left-bevel">
    <!-- Bevel gear housing base -->
    <path d="M726 794 L794 794 L800 820 L720 820 Z" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="3" stroke-linejoin="round"/>
    <!-- Horizontal pinion gear (on drive shaft, spins with left spindle) -->
    <g id="raised-shelf-bevel-l-pinion">
      <polygon points="736,766 748,772 748,792 736,798" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="3" stroke-linejoin="round"/>
      <line id="raised-shelf-bevel-l-tooth1" x1="738" y1="775" x2="746" y2="775" stroke="var(--sk-card)" stroke-width="2.5"/>
      <line id="raised-shelf-bevel-l-tooth2" x1="738" y1="788" x2="746" y2="788" stroke="var(--sk-card)" stroke-width="2.5"/>
    </g>
    <!-- Vertical crown gear (drives left spindle) -->
    <g id="raised-shelf-bevel-l-crown">
      <polygon points="742,768 778,768 772,780 748,780" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="3" stroke-linejoin="round"/>
      <line id="raised-shelf-crown-l-t1" x1="752" y1="770" x2="752" y2="778" stroke="var(--sk-card)" stroke-width="2.2"/>
      <line id="raised-shelf-crown-l-t2" x1="760" y1="770" x2="760" y2="778" stroke="var(--sk-card)" stroke-width="2.2"/>
      <line id="raised-shelf-crown-l-t3" x1="768" y1="770" x2="768" y2="778" stroke="var(--sk-card)" stroke-width="2.2"/>
    </g>
    <!-- Sliding dog-clutch collar on left of bevel gear -->
    <g id="raised-shelf-clutch">
      <rect x="708" y="769" width="22" height="26" rx="4" fill="var(--sk-accent-soft)" stroke="var(--sk-accent)" stroke-width="3"/>
      <line x1="719" y1="769" x2="719" y2="795" stroke="var(--sk-accent)" stroke-width="2.5"/>
      <path d="M719 795 L719 810 L704 810" fill="none" stroke="var(--sk-navy)" stroke-width="3" stroke-linecap="round" stroke-linejoin="round"/>
      <circle cx="702" cy="810" r="5" fill="var(--sk-accent)" stroke="var(--sk-navy)" stroke-width="2.5"/>
    </g>
  </g>

  <!-- 9. Right bevel gear housing -->
  <g id="raised-shelf-right-bevel">
    <path d="M1486 794 L1554 794 L1560 820 L1480 820 Z" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="3" stroke-linejoin="round"/>
    <!-- Horizontal pinion gear -->
    <g id="raised-shelf-bevel-r-pinion">
      <polygon points="1496,766 1508,772 1508,792 1496,798" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="3" stroke-linejoin="round"/>
      <line id="raised-shelf-bevel-r-tooth1" x1="1498" y1="775" x2="1506" y2="775" stroke="var(--sk-card)" stroke-width="2.5"/>
      <line id="raised-shelf-bevel-r-tooth2" x1="1498" y1="788" x2="1506" y2="788" stroke="var(--sk-card)" stroke-width="2.5"/>
    </g>
    <!-- Vertical crown gear -->
    <g id="raised-shelf-bevel-r-crown">
      <polygon points="1502,768 1538,768 1532,780 1508,780" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="3" stroke-linejoin="round"/>
      <line id="raised-shelf-crown-r-t1" x1="1512" y1="770" x2="1512" y2="778" stroke="var(--sk-card)" stroke-width="2.2"/>
      <line id="raised-shelf-crown-r-t2" x1="1520" y1="770" x2="1520" y2="778" stroke="var(--sk-card)" stroke-width="2.2"/>
      <line id="raised-shelf-crown-r-t3" x1="1528" y1="770" x2="1528" y2="778" stroke="var(--sk-card)" stroke-width="2.2"/>
    </g>
  </g>

  <!-- 10. Measurement brackets (orange, showing equal vs growing height shifts) -->
  <g id="raised-shelf-brackets">
    <g id="raised-shelf-br-0" opacity="0">
      <rect id="raised-shelf-br-fill-0" x="843" y="744" width="24" height="0" fill="var(--sk-accent-soft)"/>
      <path id="raised-shelf-br-path-0" d="" fill="none" stroke="var(--sk-accent)" stroke-width="3.8" stroke-linecap="round" stroke-linejoin="round"/>
    </g>
    <g id="raised-shelf-br-1" opacity="0">
      <rect id="raised-shelf-br-fill-1" x="1033" y="744" width="24" height="0" fill="var(--sk-accent-soft)"/>
      <path id="raised-shelf-br-path-1" d="" fill="none" stroke="var(--sk-accent)" stroke-width="3.8" stroke-linecap="round" stroke-linejoin="round"/>
    </g>
    <g id="raised-shelf-br-2" opacity="0">
      <rect id="raised-shelf-br-fill-2" x="1223" y="744" width="24" height="0" fill="var(--sk-accent-soft)"/>
      <path id="raised-shelf-br-path-2" d="" fill="none" stroke="var(--sk-accent)" stroke-width="3.8" stroke-linecap="round" stroke-linejoin="round"/>
    </g>
    <g id="raised-shelf-br-3" opacity="0">
      <rect id="raised-shelf-br-fill-3" x="1413" y="744" width="24" height="0" fill="var(--sk-accent-soft)"/>
      <path id="raised-shelf-br-path-3" d="" fill="none" stroke="var(--sk-accent)" stroke-width="3.8" stroke-linecap="round" stroke-linejoin="round"/>
    </g>
  </g>

  <!-- 11. Traveling leadscrew nut blocks -->
  <g id="raised-shelf-left-nut">
    <rect x="738" y="718" width="44" height="28" rx="5" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="3.5"/>
    <circle cx="760" cy="732" r="7" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="3"/>
    <circle cx="745" cy="724" r="2.5" fill="var(--sk-pale)"/>
    <circle cx="775" cy="724" r="2.5" fill="var(--sk-pale)"/>
  </g>

  <g id="raised-shelf-right-nut">
    <rect x="1498" y="718" width="44" height="28" rx="5" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="3.5"/>
    <rect x="1508" y="727" width="24" height="10" rx="5" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2.5"/>
    <circle cx="1520" cy="732" r="4" fill="var(--sk-navy)"/>
  </g>

  <!-- 12. The wall shelf + 4 pottery vases & jars (moves & tilts together) -->
  <g id="raised-shelf-shelf">
    <!-- Underside steel stiffener rail -->
    <rect x="752" y="736" width="776" height="8" rx="2" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="2.5"/>
    <!-- Main timber shelf plank -->
    <rect x="736" y="720" width="808" height="20" rx="5" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="4"/>
    <line x1="744" y1="730" x2="1536" y2="730" stroke="var(--sk-pale-border)" stroke-width="2.2"/>
    <!-- End clevis steel plates bolted to shelf -->
    <rect x="744" y="720" width="32" height="24" rx="4" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="3"/>
    <circle cx="760" cy="732" r="5" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2.5"/>
    <rect x="1504" y="720" width="32" height="24" rx="4" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="3"/>
    <circle cx="1520" cy="732" r="5" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2.5"/>

    <!-- Right-end pointer arm reaching toward floor ruler -->
    <path d="M1544 726 L1602 726 L1616 720 L1602 714 L1544 714 Z" fill="var(--sk-accent)" stroke="var(--sk-navy)" stroke-width="2.5" stroke-linejoin="round"/>

    <!-- Vase 1 (x = 855, height = 148 px): Tall slender two-handled amphora -->
    <g id="raised-shelf-vase-1">
      <!-- Left & right ear handles -->
      <path d="M837 606 C815 608 814 640 829 652" fill="none" stroke="var(--sk-navy)" stroke-width="7" stroke-linecap="round"/>
      <path d="M837 606 C815 608 814 640 829 652" fill="none" stroke="var(--sk-pale-strong)" stroke-width="2.5" stroke-linecap="round"/>
      <path d="M873 606 C895 608 896 640 881 652" fill="none" stroke="var(--sk-navy)" stroke-width="7" stroke-linecap="round"/>
      <path d="M873 606 C895 608 896 640 881 652" fill="none" stroke="var(--sk-pale-strong)" stroke-width="2.5" stroke-linecap="round"/>
      <!-- Amphora body -->
      <path d="M833 720 L837 710 C820 694 818 656 832 630 C838 618 840 600 838 584 L830 572 L880 572 L872 584 C870 600 872 618 878 630 C892 656 890 694 873 710 L877 720 Z" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="4" stroke-linejoin="round"/>
      <!-- Second flat tone on right side -->
      <path d="M858 574 L878 574 L870 585 C868 600 870 618 876 630 C889 655 887 693 871 709 L874 718 L858 718 C868 692 872 655 862 628 C858 614 858 595 858 574 Z" fill="var(--sk-pale-strong)"/>
      <!-- Decorative glaze bands -->
      <path d="M826 648 Q855 654 884 648 L886 664 Q855 670 824 664 Z" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="2.5"/>
      <line x1="836" y1="600" x2="874" y2="600" stroke="var(--sk-blue-line)" stroke-width="2.5"/>
      <rect x="828" y="572" width="54" height="8" rx="4" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="3"/>
      <line x1="837" y1="710" x2="873" y2="710" stroke="var(--sk-navy)" stroke-width="2.5"/>
    </g>

    <!-- Vase 2 (x = 1045, height = 66 px): Wide squat ceramic jar -->
    <g id="raised-shelf-vase-2">
      <!-- Small side lugs -->
      <circle cx="1001" cy="679" r="7" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="3"/>
      <circle cx="1089" cy="679" r="7" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="3"/>
      <!-- Jar body -->
      <path d="M1014 720 L1012 713 C996 700 996 676 1014 664 L1014 654 L1076 654 L1076 664 C1094 676 1094 700 1078 713 L1076 720 Z" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="4" stroke-linejoin="round"/>
      <!-- Fluted ribs -->
      <path d="M1026 666 C1020 682 1021 700 1028 714" fill="none" stroke="var(--sk-pale-border)" stroke-width="2.5" stroke-linecap="round"/>
      <path d="M1045 666 L1045 714" fill="none" stroke="var(--sk-pale-border)" stroke-width="2.5" stroke-linecap="round"/>
      <path d="M1064 666 C1070 682 1069 700 1062 714" fill="none" stroke="var(--sk-pale-border)" stroke-width="2.5" stroke-linecap="round"/>
      <!-- Rolled rim & base line -->
      <rect x="1010" y="654" width="70" height="10" rx="5" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="3"/>
      <line x1="1012" y1="713" x2="1078" y2="713" stroke="var(--sk-navy)" stroke-width="2.5"/>
    </g>

    <!-- Vase 3 (x = 1235, height = 112 px): Sculpted ceramic pitcher with spout & handle -->
    <g id="raised-shelf-vase-3">
      <!-- Strap handle on right -->
      <path d="M1255 628 C1284 626 1288 672 1266 690" fill="none" stroke="var(--sk-navy)" stroke-width="8" stroke-linecap="round"/>
      <path d="M1255 628 C1284 626 1288 672 1266 690" fill="none" stroke="var(--sk-pale)" stroke-width="3" stroke-linecap="round"/>
      <!-- Pitcher body with pouring spout -->
      <path d="M1208 720 L1210 712 C1196 692 1198 660 1214 640 L1214 622 L1200 612 L1216 608 L1254 608 L1256 624 L1256 640 C1272 660 1274 692 1260 712 L1262 720 Z" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="4" stroke-linejoin="round"/>
      <!-- Glaze collar & wavy pattern -->
      <path d="M1214 636 L1256 636" stroke="var(--sk-blue-line)" stroke-width="3"/>
      <path d="M1203 674 Q1214 666 1225 674 T1247 674 T1267 674" fill="none" stroke="var(--sk-blue-mid)" stroke-width="3" stroke-linecap="round"/>
      <path d="M1206 692 L1264 692" stroke="var(--sk-blue-line)" stroke-width="2.5"/>
      <line x1="1210" y1="712" x2="1260" y2="712" stroke="var(--sk-navy)" stroke-width="2.5"/>
    </g>

    <!-- Vase 4 (x = 1425, height = 88 px): Lidded stoneware apothecary crock -->
    <g id="raised-shelf-vase-4">
      <!-- Crock body -->
      <path d="M1396 720 L1393 662 C1393 652 1400 648 1404 648 L1446 648 C1450 648 1457 652 1457 662 L1454 720 Z" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="4" stroke-linejoin="round"/>
      <!-- Second flat tone -->
      <path d="M1432 650 L1446 650 C1449 650 1455 654 1455 662 L1452 718 L1432 718 Z" fill="var(--sk-pale-strong)"/>
      <!-- Decorative band -->
      <rect x="1395" y="674" width="60" height="22" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="2.5"/>
      <line x1="1396" y1="685" x2="1454" y2="685" stroke="var(--sk-pale)" stroke-width="2"/>
      <!-- Fitted lid & finial knob -->
      <path d="M1397 648 Q1425 636 1453 648 Z" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="3.5" stroke-linejoin="round"/>
      <circle cx="1425" cy="637" r="6" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="3"/>
    </g>
  </g>

  <!-- 13. Standing vertical floor ruler -->
  <g id="raised-shelf-ruler">
    <!-- Weighted floor base -->
    <path d="M1616 834 L1624 816 L1686 816 L1694 834 Z" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="3.5" stroke-linejoin="round"/>
    <circle cx="1634" cy="825" r="3" fill="var(--sk-card)"/>
    <circle cx="1676" cy="825" r="3" fill="var(--sk-card)"/>
    <!-- Ruler vertical body -->
    <rect x="1634" y="504" width="42" height="312" rx="5" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="4"/>
    <rect x="1660" y="506" width="14" height="308" fill="var(--sk-pale)"/>
    <!-- Ruler graduation ticks (populated in setup) -->
    <g id="raised-shelf-ruler-ticks" stroke="var(--sk-navy)" stroke-linecap="round"></g>
    <!-- Top brass cap -->
    <rect x="1632" y="502" width="46" height="10" rx="3" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="3"/>
  </g>

  <!-- 14. Crank pedestal & chain drive -->
  <g id="raised-shelf-crank-pedestal">
    <!-- Cast iron pedestal A-frame -->
    <path d="M542 834 L554 646 L614 646 L626 834 Z" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="4" stroke-linejoin="round"/>
    <path d="M566 806 L572 688 L596 688 L602 806 Z" fill="var(--sk-card)" stroke="var(--sk-blue-line)" stroke-width="2.5" stroke-linejoin="round"/>
    <!-- Pedestal floor flange -->
    <rect x="530" y="820" width="108" height="14" rx="4" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="3.5"/>
    <!-- Vertical chain drive loop -->
    <rect x="562" y="658" width="28" height="124" rx="14" fill="none" stroke="var(--sk-navy)" stroke-width="5"/>
    <g id="raised-shelf-chain-links" clip-path="url(#raised-shelf-clip-chain)"></g>
    <!-- Lower drive sprocket -->
    <circle cx="576" cy="782" r="16" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="3.5"/>
    <circle cx="576" cy="782" r="6" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2.5"/>
    <!-- Upper bearing pillow block & oil cup -->
    <rect x="548" y="640" width="56" height="14" rx="4" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="3"/>
    <rect x="571" y="630" width="10" height="10" rx="2" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="2.5"/>
  </g>

  <!-- 15. Potter (behind crank wheel, front arm overlays crank handle) -->
  <g id="raised-shelf-potter">
    <!-- Back arm reaching to steady pedestal -->
    <g id="raised-shelf-potter-arm-back">
      <path d="M466 600 L504 632 L546 638" fill="none" stroke="var(--sk-navy)" stroke-width="22" stroke-linecap="round" stroke-linejoin="round"/>
      <path d="M466 600 L504 632 L546 638" fill="none" stroke="var(--sk-pale)" stroke-width="14" stroke-linecap="round" stroke-linejoin="round"/>
      <circle cx="550" cy="638" r="9" fill="#f2f6fb" stroke="var(--sk-navy)" stroke-width="3"/>
    </g>

    <!-- Legs & work boots -->
    <g id="raised-shelf-potter-legs">
      <!-- Back leg -->
      <path d="M424 706 L396 774 L388 818 L412 818 L424 776 L444 714 Z" fill="var(--sk-blue-deep)" stroke="var(--sk-navy)" stroke-width="3.8" stroke-linejoin="round"/>
      <!-- Front braced leg -->
      <path d="M446 706 L464 768 L458 818 L484 818 L492 766 L474 706 Z" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="3.8" stroke-linejoin="round"/>
      <line x1="464" y1="766" x2="482" y2="762" stroke="var(--sk-navy)" stroke-width="2.5" stroke-linecap="round"/>
      <!-- Back boot -->
      <path d="M384 816 L414 816 L426 826 L426 834 L382 834 Z" fill="var(--sk-navy)" stroke="var(--sk-navy)" stroke-width="3" stroke-linejoin="round"/>
      <line x1="384" y1="830" x2="424" y2="830" stroke="var(--sk-pale-border)" stroke-width="2"/>
      <!-- Front boot -->
      <path d="M456 816 L486 816 L502 825 L502 834 L454 834 Z" fill="var(--sk-navy)" stroke="var(--sk-navy)" stroke-width="3" stroke-linejoin="round"/>
      <line x1="456" y1="830" x2="500" y2="830" stroke="var(--sk-pale-border)" stroke-width="2"/>
    </g>

    <!-- Torso, shirt, apron & head (animated subtle breathing) -->
    <g id="raised-shelf-potter-upper">
      <!-- Shirt torso -->
      <path d="M422 590 C422 574 476 574 478 594 L480 710 L420 710 Z" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="4" stroke-linejoin="round"/>
      <!-- Potter's canvas apron -->
      <path d="M440 600 L476 600 L484 748 Q456 756 422 746 L430 662 Z" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="3.8" stroke-linejoin="round"/>
      <!-- Apron pocket & wooden pottery rib -->
      <rect x="448" y="656" width="24" height="22" rx="3" fill="var(--sk-pale)" stroke="var(--sk-blue-line)" stroke-width="2.5"/>
      <path d="M456 656 L460 644 L468 646 L465 656" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="2.2" stroke-linejoin="round"/>
      <!-- Apron waist tie & swaying ribbon -->
      <line x1="420" y1="674" x2="480" y2="674" stroke="var(--sk-blue-mid)" stroke-width="5" stroke-linecap="round"/>
      <path id="raised-shelf-apron-tie" d="M422 674 C406 686 402 706 406 724" fill="none" stroke="var(--sk-blue-mid)" stroke-width="4" stroke-linecap="round"/>
      <!-- Apron neck strap -->
      <path d="M448 600 L452 576" stroke="var(--sk-blue-mid)" stroke-width="3.5" stroke-linecap="round"/>

      <!-- Head, face & hair -->
      <g id="raised-shelf-potter-head">
        <!-- Neck -->
        <rect x="446" y="560" width="18" height="20" rx="6" fill="#f2f6fb" stroke="var(--sk-navy)" stroke-width="3.5"/>
        <!-- Hair back bun -->
        <circle cx="428" cy="536" r="12" fill="var(--sk-navy)"/>
        <!-- Face profile -->
        <path d="M438 534 C438 514 474 514 478 534 L484 544 L478 547 C478 558 470 564 456 564 C444 564 438 554 438 534 Z" fill="#f2f6fb" stroke="var(--sk-navy)" stroke-width="3.8" stroke-linejoin="round"/>
        <!-- Hair crown -->
        <path d="M434 536 C432 512 466 502 480 520 C470 524 458 524 450 532 C448 540 444 546 438 546 Z" fill="var(--sk-navy)"/>
        <!-- Ear, eye, brow, smile -->
        <circle cx="448" cy="542" r="4.5" fill="#f2f6fb" stroke="var(--sk-navy)" stroke-width="2.5"/>
        <circle cx="470" cy="536" r="2.6" fill="var(--sk-navy)"/>
        <path d="M466 530 Q471 528 475 530" fill="none" stroke="var(--sk-navy)" stroke-width="2.2" stroke-linecap="round"/>
        <path d="M468 553 Q473 555 476 552" fill="none" stroke="var(--sk-navy)" stroke-width="2.2" stroke-linecap="round"/>
      </g>
    </g>
  </g>

  <!-- 16. Hand crank wheel (turns with lift + tilt) -->
  <g id="raised-shelf-crank-wheel">
    <g id="raised-shelf-wheel-rotor">
      <!-- Outer cast-iron rim -->
      <circle cx="565" cy="658" r="54" fill="none" stroke="var(--sk-navy)" stroke-width="11"/>
      <circle cx="565" cy="658" r="54" fill="none" stroke="var(--sk-blue-mid)" stroke-width="4.5"/>
      <!-- 4 spokes -->
      <line x1="565" y1="606" x2="565" y2="710" stroke="var(--sk-navy)" stroke-width="6.5"/>
      <line x1="513" y1="658" x2="617" y2="658" stroke="var(--sk-navy)" stroke-width="6.5"/>
      <!-- Central hub -->
      <circle cx="565" cy="658" r="13" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="3.5"/>
      <circle cx="565" cy="658" r="5" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2.2"/>
    </g>
    <!-- Crank handle pin & grip (positioned in JS) -->
    <g id="raised-shelf-crank-handle">
      <circle cx="605" cy="658" r="9" fill="var(--sk-accent)" stroke="var(--sk-navy)" stroke-width="3"/>
    </g>
  </g>

  <!-- 17. Potter's front arm (IK-driven in JS so hand stays locked on crank handle) -->
  <g id="raised-shelf-potter-arm-front">
    <!-- Rolled shirt sleeve + upper arm -->
    <line id="raised-shelf-arm-upper-out" x1="452" y1="598" x2="516" y2="656" stroke="var(--sk-navy)" stroke-width="24" stroke-linecap="round"/>
    <line id="raised-shelf-arm-upper-in" x1="452" y1="598" x2="516" y2="656" stroke="var(--sk-pale-strong)" stroke-width="16" stroke-linecap="round"/>
    <!-- Forearm -->
    <line id="raised-shelf-arm-fore-out" x1="516" y1="656" x2="605" y2="658" stroke="var(--sk-navy)" stroke-width="19" stroke-linecap="round"/>
    <line id="raised-shelf-arm-fore-in" x1="516" y1="656" x2="605" y2="658" stroke="#f2f6fb" stroke-width="11.5" stroke-linecap="round"/>
    <!-- Hand gripping crank handle -->
    <circle id="raised-shelf-arm-hand" cx="605" cy="658" r="11" fill="#f2f6fb" stroke="var(--sk-navy)" stroke-width="3.5"/>
  </g>

  <!-- 18. Allowed labels on crisp white plates -->
  <g id="raised-shelf-labels">
    <g id="raised-shelf-label-level" opacity="0">
      <rect x="815" y="384" width="270" height="62" rx="14" fill="var(--sk-card)" stroke="var(--sk-accent)" stroke-width="3.5"/>
      <text x="950" y="429" text-anchor="middle" font-family="inherit" font-weight="650" font-size="42" fill="var(--sk-navy)">Level lift</text>
    </g>
    <g id="raised-shelf-label-tilt" opacity="0">
      <rect x="795" y="384" width="310" height="62" rx="14" fill="var(--sk-card)" stroke="var(--sk-accent)" stroke-width="3.5"/>
      <text x="950" y="429" text-anchor="middle" font-family="inherit" font-weight="650" font-size="42" fill="var(--sk-navy)">Tilted shelf</text>
    </g>
  </g>
</svg>`;

JavaScript
FILE: scene.js
Scene.register('raised-shelf', {
  setup(api) {
    const svg = api.slide;
    const NS = 'http://www.w3.org/2000/svg';
    const q = (id) => svg.querySelector('#raised-shelf-' + id);

    this.els = {
      shelf: q('shelf'),
      leftNut: q('left-nut'),
      rightNut: q('right-nut'),
      threadsL: q('threads-l'),
      threadsR: q('threads-r'),
      wheelRotor: q('wheel-rotor'),
      crankHandle: q('crank-handle'),
      chainLinks: q('chain-links'),
      shaftMarks: q('shaft-marks'),
      clutch: q('clutch'),
      bevelLT1: q('bevel-l-tooth1'),
      bevelLT2: q('bevel-l-tooth2'),
      crownLT1: q('crown-l-t1'),
      crownLT2: q('crown-l-t2'),
      crownLT3: q('crown-l-t3'),
      bevelRT1: q('bevel-r-tooth1'),
      bevelRT2: q('bevel-r-tooth2'),
      crownRT1: q('crown-r-t1'),
      crownRT2: q('crown-r-t2'),
      crownRT3: q('crown-r-t3'),
      levelRef: q('level-ref'),
      labelLevel: q('label-level'),
      labelTilt: q('label-tilt'),
      potterUpper: q('potter-upper'),
      potterHead: q('potter-head'),
      apronTie: q('apron-tie'),
      armUpperOut: q('arm-upper-out'),
      armUpperIn: q('arm-upper-in'),
      armForeOut: q('arm-fore-out'),
      armForeIn: q('arm-fore-in'),
      armHand: q('arm-hand'),
      motes: [q('mote-0'), q('mote-1'), q('mote-2'), q('mote-3')],
      brackets: [0, 1, 2, 3].map((i) => ({
        g: q('br-' + i),
        fill: q('br-fill-' + i),
        path: q('br-path-' + i),
      })),
    };

    // Build repeated fine details once in setup
    const makeEl = (tag, attrs) => {
      const el = document.createElementNS(NS, tag);
      for (const k in attrs) el.setAttribute(k, attrs[k]);
      return el;
    };

    // 1. Helical threads for left and right spindles (scroll by 12 px pitch)
    const buildThreads = (container, xLeft) => {
      if (!container || container.childNodes.length) return;
      for (let y = 512; y <= 786; y += 12) {
        container.appendChild(makeEl('line', {
          x1: xLeft, y1: y, x2: xLeft + 16, y2: y + 5,
          stroke: 'var(--sk-blue-line)', 'stroke-width': '2.2',
        }));
      }
    };
    buildThreads(this.els.threadsL, 752);
    buildThreads(this.els.threadsR, 1512);

    // 2. Floor ruler ticks (0 at floor y=816 up to y=516)
    const ticksG = q('ruler-ticks');
    if (ticksG && !ticksG.childNodes.length) {
      for (let y = 812; y >= 516; y -= 8) {
        const idx = Math.round((812 - y) / 8);
        const major = idx % 5 === 0;
        ticksG.appendChild(makeEl('line', {
          x1: 1636, y1: y, x2: major ? 1658 : 1647, y2: y,
          'stroke-width': major ? '2.8' : '1.6',
        }));
      }
    }

    // 3. Chain drive markers along vertical loop
    const chainG = this.els.chainLinks;
    if (chainG && !chainG.childNodes.length) {
      for (let y = 648; y <= 792; y += 12) {
        chainG.appendChild(makeEl('circle', {
          cx: 562, cy: y, r: '2.4', fill: 'var(--sk-card)',
        }));
        chainG.appendChild(makeEl('circle', {
          cx: 590, cy: y, r: '2.4', fill: 'var(--sk-card)',
        }));
      }
    }

    // 4. Horizontal drive shaft rotation marks
    const shaftG = this.els.shaftMarks;
    if (shaftG && !shaftG.childNodes.length) {
      this.shaftLines = [];
      const xs = [635, 675, 845, 925, 1005, 1085, 1215, 1295, 1375, 1455];
      for (let i = 0; i < xs.length; i++) {
        const l = makeEl('line', { x1: xs[i], y1: 778, x2: xs[i] + 18, y2: 778 });
        shaftG.appendChild(l);
        this.shaftLines.push({ el: l, x: xs[i] });
      }
    }

    // Geometry constants
    this.LIFT_MAX = 68;
    this.TILT_MAX = 72;
    this.PIVOT_X = 760;
    this.PIVOT_Y = 732;
    this.SPAN = 760; // 1520 - 760
    this.BASE_BOTTOM_Y = 744;
    this.VASE_XS = [855, 1045, 1235, 1425];

    // Crank & potter IK geometry
    this.CRANK_CX = 565;
    this.CRANK_CY = 658;
    this.CRANK_R = 40;
    this.L1 = 82;
    this.L2 = 82;

    // Step state
    this.currentStep = 1;
    this.prevState = { lift: 0, tilt: 0, clutch: 0 };
    this.entryState = null;
    this.lastComputed = { lift: 0, tilt: 0, clutch: 0 };
  },

  step(n, api) {
    const prev = this.currentStep;
    this.currentStep = n;
    // Capture smooth transition entry state if advancing live
    if (n === 2 && prev === 1 && api && api.stepStarted > 0.05) {
      this.entryState = { ...this.lastComputed };
    } else {
      this.entryState = null;
    }
  },

  draw(api, t, dt) {
    const els = this.els;
    if (!els) return;

    const u = Math.max(0, t - (api.stepStarted || 0));
    const clamp01 = (v) => (v < 0 ? 0 : v > 1 ? 1 : v);
    const smooth = (v) => {
      const c = clamp01(v);
      return c * c * (3 - 2 * c);
    };

    let lift = 0;
    let tilt = 0;
    let clutch = 0; // 0 = engaged (both spindles), 1 = disengaged (right spindle only)
    let levelLabelOp = 0;
    let tiltLabelOp = 0;
    let levelRefOp = 0;

    if (this.currentStep <= 1) {
      // Step 1: Level lift -> pause -> disengage clutch & tilt -> hold -> smooth reset
      const T1 = 11.4;
      const cyc = u % T1;

      if (cyc < 2.8) {
        // Level lift up
        const p = smooth(cyc / 2.8);
        lift = this.LIFT_MAX * p;
        tilt = 0;
        clutch = 0;
        levelLabelOp = smooth((cyc - 0.5) / 0.6);
      } else if (cyc < 4.2) {
        // Pause at level lift, clutch disengages near end
        lift = this.LIFT_MAX;
        tilt = 0;
        clutch = smooth((cyc - 3.5) / 0.5);
        levelLabelOp = 1 - smooth((cyc - 3.7) / 0.5);
      } else if (cyc < 7.2) {
        // Right spindle only: shelf tilts
        const p = smooth((cyc - 4.2) / 3.0);
        lift = this.LIFT_MAX;
        tilt = this.TILT_MAX * p;
        clutch = 1;
        tiltLabelOp = smooth((cyc - 4.6) / 0.6);
        levelRefOp = smooth((cyc - 4.3) / 0.5) * 0.85;
      } else if (cyc < 9.0) {
        // Hold tilted for reading
        lift = this.LIFT_MAX;
        tilt = this.TILT_MAX;
        clutch = 1;
        tiltLabelOp = 1 - smooth((cyc - 8.5) / 0.5);
        levelRefOp = 0.85 * (1 - smooth((cyc - 8.6) / 0.4));
      } else if (cyc < 10.1) {
        // Smooth unwind tilt
        const p = 1 - smooth((cyc - 9.0) / 1.1);
        lift = this.LIFT_MAX;
        tilt = this.TILT_MAX * p;
        clutch = 1 - smooth((cyc - 9.8) / 0.3);
      } else {
        // Smooth lower back to baseline for next cycle
        const p = 1 - smooth((cyc - 10.1) / 1.1);
        lift = this.LIFT_MAX * p;
        tilt = 0;
        clutch = 0;
      }
    } else {
      // Step 2: Return level -> lower all together -> gentle repeating level lift & lower
      const startLift = this.entryState ? this.entryState.lift : this.LIFT_MAX;
      const startTilt = this.entryState ? this.entryState.tilt : this.TILT_MAX;

      if (u < 2.2) {
        // Return to level from tilted state
        const p = smooth(u / 2.2);
        lift = startLift + (this.LIFT_MAX - startLift) * p;
        tilt = startTilt * (1 - p);
        clutch = 1 - smooth((u - 1.8) / 0.4);
        levelRefOp = (1 - p) * 0.65;
        tiltLabelOp = (1 - smooth(u / 0.6)) * (startTilt > 10 ? 1 : 0);
      } else if (u < 3.0) {
        // Brief pause at level, clutch re-engaged
        lift = this.LIFT_MAX;
        tilt = 0;
        clutch = 0;
        levelLabelOp = smooth((u - 2.2) / 0.4);
      } else if (u < 5.8) {
        // Lower together uniformly (reversing constant offset)
        const p = 1 - smooth((u - 3.0) / 2.8);
        lift = this.LIFT_MAX * p;
        tilt = 0;
        clutch = 0;
        levelLabelOp = 1 - smooth((u - 5.1) / 0.6);
      } else {
        // Continuous calm loop showing reversible uniform offset
        const cyc = (u - 5.8) % 8.4;
        if (cyc < 1.4) {
          lift = 0;
          levelLabelOp = 0;
        } else if (cyc < 4.0) {
          const p = smooth((cyc - 1.4) / 2.6);
          lift = this.LIFT_MAX * p;
          levelLabelOp = smooth((cyc - 2.0) / 0.6);
        } else if (cyc < 5.4) {
          lift = this.LIFT_MAX;
          levelLabelOp = 1;
        } else if (cyc < 8.0) {
          const p = 1 - smooth((cyc - 5.4) / 2.6);
          lift = this.LIFT_MAX * p;
          levelLabelOp = 1 - smooth((cyc - 7.3) / 0.6);
        } else {
          lift = 0;
          levelLabelOp = 0;
        }
        tilt = 0;
        clutch = 0;
      }
    }

    this.lastComputed = { lift, tilt, clutch };

    // 1. Shelf & nut blocks
    const angleRad = Math.atan2(tilt, this.SPAN);
    const angleDeg = (angleRad * 180) / Math.PI;
    els.shelf.setAttribute(
      'transform',
      `translate(0 ${(-lift).toFixed(2)}) rotate(${(-angleDeg).toFixed(3)} ${this.PIVOT_X} ${this.PIVOT_Y})`
    );
    els.leftNut.setAttribute('transform', `translate(0 ${(-lift).toFixed(2)})`);
    els.rightNut.setAttribute('transform', `translate(0 ${(-(lift + tilt)).toFixed(2)})`);

    // 2. Threaded spindles scroll (pitch = 12 px)
    const threadOffsetL = ((lift * 1.4) % 12 + 12) % 12;
    const threadOffsetR = (((lift + tilt) * 1.4) % 12 + 12) % 12;
    els.threadsL.setAttribute('transform', `translate(0 ${(-threadOffsetL).toFixed(2)})`);
    els.threadsR.setAttribute('transform', `translate(0 ${(-threadOffsetR).toFixed(2)})`);

    // 3. Crank wheel, chain drive, shaft & bevel gears
    const crankRad = (lift + tilt) * 0.16;
    const crankDeg = (crankRad * 180) / Math.PI;
    els.wheelRotor.setAttribute(
      'transform',
      `rotate(${crankDeg.toFixed(2)} ${this.CRANK_CX} ${this.CRANK_CY})`
    );

    const handleX = this.CRANK_CX + this.CRANK_R * Math.cos(crankRad);
    const handleY = this.CRANK_CY + this.CRANK_R * Math.sin(crankRad);
    els.crankHandle.setAttribute(
      'transform',
      `translate(${(handleX - 605).toFixed(2)} ${(handleY - 658).toFixed(2)})`
    );

    const chainShift = ((lift + tilt) * 1.35) % 12;
    els.chainLinks.setAttribute('transform', `translate(0 ${chainShift.toFixed(2)})`);

    // Drive shaft rotating stripe illusion
    const shaftPhase = (crankRad * 2) % (Math.PI * 2);
    const shaftY = 782 + Math.sin(shaftPhase) * 3.5;
    if (this.shaftLines) {
      for (let i = 0; i < this.shaftLines.length; i++) {
        const yStr = shaftY.toFixed(2);
        this.shaftLines[i].el.setAttribute('y1', yStr);
        this.shaftLines[i].el.setAttribute('y2', yStr);
      }
    }

    // Clutch collar slides left when disengaged
    els.clutch.setAttribute('transform', `translate(${(-clutch * 14).toFixed(2)} 0)`);

    // Bevel gear teeth motion
    const phaseL = (lift * 0.45) % 1;
    const phaseR = ((lift + tilt) * 0.45) % 1;
    els.bevelLT1.setAttribute('y1', (772 + phaseL * 10).toFixed(1));
    els.bevelLT1.setAttribute('y2', (772 + phaseL * 10).toFixed(1));
    els.bevelLT2.setAttribute('y1', (782 + phaseL * 10).toFixed(1));
    els.bevelLT2.setAttribute('y2', (782 + phaseL * 10).toFixed(1));
    els.crownLT1.setAttribute('x1', (748 + phaseL * 8).toFixed(1));
    els.crownLT1.setAttribute('x2', (748 + phaseL * 8).toFixed(1));
    els.crownLT2.setAttribute('x1', (756 + phaseL * 8).toFixed(1));
    els.crownLT2.setAttribute('x2', (756 + phaseL * 8).toFixed(1));
    els.crownLT3.setAttribute('x1', (764 + phaseL * 8).toFixed(1));
    els.crownLT3.setAttribute('x2', (764 + phaseL * 8).toFixed(1));

    els.bevelRT1.setAttribute('y1', (772 + phaseR * 10).toFixed(1));
    els.bevelRT1.setAttribute('y2', (772 + phaseR * 10).toFixed(1));
    els.bevelRT2.setAttribute('y1', (782 + phaseR * 10).toFixed(1));
    els.bevelRT2.setAttribute('y2', (782 + phaseR * 10).toFixed(1));
    els.crownRT1.setAttribute('x1', (1508 + phaseR * 8).toFixed(1));
    els.crownRT1.setAttribute('x2', (1508 + phaseR * 8).toFixed(1));
    els.crownRT2.setAttribute('x1', (1516 + phaseR * 8).toFixed(1));
    els.crownRT2.setAttribute('x2', (1516 + phaseR * 8).toFixed(1));
    els.crownRT3.setAttribute('x1', (1524 + phaseR * 8).toFixed(1));
    els.crownRT3.setAttribute('x2', (1524 + phaseR * 8).toFixed(1));

    // 4. Orange height-shift brackets under the 4 vases
    const tanA = Math.tan(angleRad);
    for (let i = 0; i < 4; i++) {
      const vx = this.VASE_XS[i];
      const br = els.brackets[i];
      const h = lift + (vx - this.PIVOT_X) * tanA;
      if (h < 3) {
        br.g.setAttribute('opacity', '0');
      } else {
        const yTop = this.BASE_BOTTOM_Y - h;
        const yBot = this.BASE_BOTTOM_Y;
        const op = clamp01((h - 3) / 14);
        br.g.setAttribute('opacity', op.toFixed(3));
        br.fill.setAttribute('y', yTop.toFixed(2));
        br.fill.setAttribute('height', h.toFixed(2));
        const d =
          `M${vx - 14} ${yTop.toFixed(1)} H${vx + 14} ` +
          `M${vx} ${yTop.toFixed(1)} V${yBot.toFixed(1)} ` +
          `M${vx - 14} ${yBot.toFixed(1)} H${vx + 14}`;
        br.path.setAttribute('d', d);
      }
    }

    // 5. Reference line & labels
    els.levelRef.setAttribute('opacity', levelRefOp.toFixed(3));
    els.labelLevel.setAttribute('opacity', levelLabelOp.toFixed(3));
    els.labelTilt.setAttribute('opacity', tiltLabelOp.toFixed(3));

    // 6. Potter breathing, apron sway & 2-bone IK front arm
    const breath = Math.sin(t * 1.9);
    const bodyLeanX = (handleX - this.CRANK_CX) * 0.09;
    const bodyBobY = breath * 1.8 + (handleY - this.CRANK_CY) * 0.04;
    els.potterUpper.setAttribute(
      'transform',
      `translate(${bodyLeanX.toFixed(2)} ${bodyBobY.toFixed(2)})`
    );
    const headNod = Math.sin(t * 1.3 + 0.6) * 2.2 - (tilt / this.TILT_MAX) * 3.5;
    els.potterHead.setAttribute('transform', `rotate(${headNod.toFixed(2)} 455 568)`);

    const sway = Math.sin(t * 2.4 + 0.4) * 5 + bodyLeanX * 0.6;
    els.apronTie.setAttribute(
      'd',
      `M422 674 C${(406 + sway * 0.4).toFixed(1)} 686 ${(402 + sway * 0.8).toFixed(1)} 706 ${(406 + sway).toFixed(1)} 724`
    );

    // 2-bone IK from shoulder to orbiting crank handle (elbow bends downward)
    const sx = 452 + bodyLeanX;
    const sy = 598 + bodyBobY;
    const dx = handleX - sx;
    const dy = handleY - sy;
    const dist = Math.min(Math.hypot(dx, dy), this.L1 + this.L2 - 1);
    const baseA = Math.atan2(dy, dx);
    const cosA = clamp01(
      ((this.L1 * this.L1 + dist * dist - this.L2 * this.L2) / (2 * this.L1 * dist) + 1) / 2
    ) * 2 - 1;
    const elbowA = baseA + Math.acos(cosA); // + bends elbow naturally downward
    const ex = sx + this.L1 * Math.cos(elbowA);
    const ey = sy + this.L1 * Math.sin(elbowA);

    els.armUpperOut.setAttribute('x1', sx.toFixed(1));
    els.armUpperOut.setAttribute('y1', sy.toFixed(1));
    els.armUpperOut.setAttribute('x2', ex.toFixed(1));
    els.armUpperOut.setAttribute('y2', ey.toFixed(1));
    els.armUpperIn.setAttribute('x1', sx.toFixed(1));
    els.armUpperIn.setAttribute('y1', sy.toFixed(1));
    els.armUpperIn.setAttribute('x2', ex.toFixed(1));
    els.armUpperIn.setAttribute('y2', ey.toFixed(1));

    els.armForeOut.setAttribute('x1', ex.toFixed(1));
    els.armForeOut.setAttribute('y1', ey.toFixed(1));
    els.armForeOut.setAttribute('x2', handleX.toFixed(1));
    els.armForeOut.setAttribute('y2', handleY.toFixed(1));
    els.armForeIn.setAttribute('x1', ex.toFixed(1));
    els.armForeIn.setAttribute('y1', ey.toFixed(1));
    els.armForeIn.setAttribute('x2', handleX.toFixed(1));
    els.armForeIn.setAttribute('y2', handleY.toFixed(1));

    els.armHand.setAttribute('cx', handleX.toFixed(1));
    els.armHand.setAttribute('cy', handleY.toFixed(1));

    // 7. Quiet ambient workshop dust motes
    for (let i = 0; i < els.motes.length; i++) {
      const m = els.motes[i];
      if (!m) continue;
      const mx = Math.sin(t * (0.45 + i * 0.13) + i * 1.7) * 14;
      const my = Math.cos(t * (0.35 + i * 0.11) + i * 2.1) * 9;
      m.setAttribute('transform', `translate(${mx.toFixed(1)} ${my.toFixed(1)})`);
    }
  },

  dispose() {
    this.els = null;
    this.shaftLines = null;
  },
});

JSON