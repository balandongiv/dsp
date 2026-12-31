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
