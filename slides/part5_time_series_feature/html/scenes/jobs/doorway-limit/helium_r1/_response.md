JavaScript
FILE: scene.svg.js
const ART = `
<svg id="doorway-limit-svg" viewBox="0 236 1920 628" width="1920" height="628" xmlns="http://www.w3.org/2000/svg">
  <defs>
    <clipPath id="doorway-limit-shutter-clip">
      <rect x="688" y="422" width="320" height="244"/>
    </clipPath>
    <clipPath id="doorway-limit-belt-clip">
      <rect x="-12" y="796" width="1944" height="44"/>
    </clipPath>

    <!-- Hat crown silhouettes reused by real hats, stripe clips, and Step 2 dashed ghosts -->
    <path id="doorway-limit-h1-crown" d="M -51 788 Q -47 720 -58 641 C -28 636 28 636 58 641 Q 47 720 51 788 Z"/>
    <path id="doorway-limit-h2-crown" d="M -54 788 L -56 601 Q -56 596 -50 596 L 50 596 Q 56 596 56 601 L 54 788 Z"/>
    <path id="doorway-limit-h3-crown" d="M -53 788 Q -46 695 -64 558 C -64 553 -58 552 -52 552 L 52 552 C 58 552 64 553 64 558 Q 46 695 53 788 Z"/>

    <!-- Feather silhouettes anchored at their band pivot points -->
    <path id="doorway-limit-h1-feather" d="M -40 768 C -56 742 -60 708 -49 676 C -46 667 -41 655 -30 646 C -29 662 -30 680 -36 698 L -28 703 L -38 714 C -40 732 -37 750 -35 768 Z"/>
    <path id="doorway-limit-h2-feather" d="M 38 766 C 54 736 56 694 46 654 C 42 637 37 619 29 606 C 27 624 27 645 31 666 L 24 672 L 34 686 C 36 710 34 740 33 766 Z"/>
    <path id="doorway-limit-h3-feather-main" d="M -42 764 C -60 726 -62 672 -50 618 C -46 597 -39 576 -29 562 C -26 584 -28 608 -34 634 L -26 641 L -36 655 C -40 686 -38 726 -35 764 Z"/>
    <path id="doorway-limit-h3-feather-sub" d="M -41 764 C -66 738 -74 700 -62 664 C -59 655 -55 648 -49 642 C -48 656 -48 672 -51 688 L -44 694 L -50 708 C -48 728 -43 746 -38 764 Z"/>

    <clipPath id="doorway-limit-h1-clip">
      <use href="#doorway-limit-h1-crown"/>
    </clipPath>
    <clipPath id="doorway-limit-h2-clip">
      <use href="#doorway-limit-h2-crown"/>
    </clipPath>
    <clipPath id="doorway-limit-h3-clip">
      <use href="#doorway-limit-h3-crown"/>
    </clipPath>
  </defs>

  <!-- 1. Calm Workshop Wall & Wainscoting -->
  <g id="doorway-limit-wall">
    <rect x="-10" y="236" width="1940" height="628" fill="#f2f6fb"/>
    <!-- Lower wainscoting panel -->
    <rect x="-10" y="656" width="1940" height="208" fill="var(--sk-pale)"/>
    <rect x="-10" y="650" width="1940" height="10" fill="var(--sk-pale-strong)" stroke="var(--sk-pale-border)" stroke-width="2"/>
    <!-- Vertical tongue-and-groove board lines -->
    <g stroke="var(--sk-pale-border)" stroke-width="1.8" stroke-linecap="round">
      <line x1="72" y1="660" x2="72" y2="800"/>
      <line x1="168" y1="660" x2="168" y2="800"/>
      <line x1="264" y1="660" x2="264" y2="800"/>
      <line x1="360" y1="660" x2="360" y2="800"/>
      <line x1="456" y1="660" x2="456" y2="800"/>
      <line x1="552" y1="660" x2="552" y2="800"/>
      <line x1="1128" y1="660" x2="1128" y2="800"/>
      <line x1="1224" y1="660" x2="1224" y2="800"/>
      <line x1="1320" y1="660" x2="1320" y2="800"/>
      <line x1="1416" y1="660" x2="1416" y2="800"/>
      <line x1="1512" y1="660" x2="1512" y2="800"/>
      <line x1="1608" y1="660" x2="1608" y2="800"/>
      <line x1="1704" y1="660" x2="1704" y2="800"/>
      <line x1="1800" y1="660" x2="1800" y2="800"/>
      <line x1="1896" y1="660" x2="1896" y2="800"/>
    </g>
    <!-- Workshop floor baseboard strip -->
    <rect x="-10" y="838" width="1940" height="26" fill="var(--sk-pale-strong)"/>
    <line x1="-10" y1="848" x2="1930" y2="848" stroke="var(--sk-blue-line)" stroke-width="2.5"/>
  </g>

  <!-- 2. Left Upper Wall Shelf (strictly below p1 y=428, above Hat 3 y=552) -->
  <g id="doorway-limit-shelf-left">
    <!-- Iron brackets behind shelf -->
    <g fill="var(--sk-pale-strong)" stroke="var(--sk-blue-line)" stroke-width="2.5" stroke-linejoin="round">
      <path d="M 96 530 L 112 530 L 112 554 C 102 550 96 542 96 530 Z"/>
      <rect x="92" y="530" width="8" height="22" rx="2"/>
      <path d="M 384 530 L 400 530 L 400 554 C 390 550 384 542 384 530 Z"/>
      <rect x="380" y="530" width="8" height="22" rx="2"/>
    </g>
    <!-- Shelf plank -->
    <rect x="46" y="516" width="408" height="14" rx="4" fill="var(--sk-pale-strong)" stroke="var(--sk-blue-line)" stroke-width="3"/>
    <line x1="56" y1="523" x2="444" y2="523" stroke="var(--sk-pale-border)" stroke-width="2" stroke-linecap="round"/>

    <!-- Hat Block 1: Domed milliner's block -->
    <g id="doorway-limit-block-l1">
      <rect x="78" y="506" width="86" height="10" rx="3" fill="var(--sk-pale)" stroke="var(--sk-blue-line)" stroke-width="2.5"/>
      <path d="M 88 506 C 86 472 100 456 121 456 C 142 456 156 472 154 506 Z" fill="var(--sk-card)" stroke="var(--sk-blue-line)" stroke-width="2.5" stroke-linejoin="round"/>
      <path d="M 121 456 C 142 456 156 472 154 506 L 130 506 C 132 480 128 466 121 456 Z" fill="var(--sk-pale)"/>
      <path d="M 121 456 L 121 506 M 98 480 C 106 478 112 478 121 478" fill="none" stroke="var(--sk-pale-border)" stroke-width="2"/>
      <circle cx="121" cy="454" r="4" fill="var(--sk-pale-strong)" stroke="var(--sk-blue-line)" stroke-width="2"/>
    </g>

    <!-- Hat Block 2: Narrow tall crown block -->
    <g id="doorway-limit-block-l2">
      <rect x="190" y="506" width="66" height="10" rx="3" fill="var(--sk-pale)" stroke="var(--sk-blue-line)" stroke-width="2.5"/>
      <path d="M 199 506 L 201 466 Q 202 452 223 452 Q 244 452 245 466 L 247 506 Z" fill="var(--sk-pale-strong)" stroke="var(--sk-blue-line)" stroke-width="2.5" stroke-linejoin="round"/>
      <line x1="201" y1="472" x2="245" y2="472" stroke="var(--sk-pale-border)" stroke-width="2"/>
      <line x1="223" y1="452" x2="223" y2="506" stroke="var(--sk-pale-border)" stroke-width="2"/>
      <line x1="210" y1="488" x2="236" y2="488" stroke="var(--sk-pale-border)" stroke-width="2"/>
    </g>

    <!-- Stacked Ribbon Spools -->
    <g id="doorway-limit-spools-left">
      <rect x="280" y="510" width="56" height="6" rx="2" fill="var(--sk-pale)" stroke="var(--sk-blue-line)" stroke-width="2"/>
      <rect x="287" y="490" width="42" height="20" fill="var(--sk-blue-mid)" stroke="var(--sk-blue-line)" stroke-width="2"/>
      <line x1="287" y1="497" x2="329" y2="497" stroke="var(--sk-pale)" stroke-width="2"/>
      <line x1="287" y1="504" x2="329" y2="504" stroke="var(--sk-pale)" stroke-width="2"/>
      <rect x="280" y="484" width="56" height="6" rx="2" fill="var(--sk-pale)" stroke="var(--sk-blue-line)" stroke-width="2"/>
      <!-- Upper spool -->
      <rect x="286" y="466" width="44" height="18" fill="var(--sk-pale-strong)" stroke="var(--sk-blue-line)" stroke-width="2"/>
      <rect x="282" y="461" width="52" height="5" rx="2" fill="var(--sk-card)" stroke="var(--sk-blue-line)" stroke-width="2"/>
      <circle cx="308" cy="461" r="2.5" fill="var(--sk-blue-line)"/>
    </g>

    <!-- Upright Ribbon Spindle with swaying short tails -->
    <g id="doorway-limit-spindle-left">
      <rect x="358" y="508" width="76" height="8" rx="2" fill="var(--sk-pale)" stroke="var(--sk-blue-line)" stroke-width="2"/>
      <line x1="396" y1="454" x2="396" y2="508" stroke="var(--sk-blue-line)" stroke-width="3.5" stroke-linecap="round"/>
      <circle cx="396" cy="452" r="4.5" fill="var(--sk-blue-band)" stroke="var(--sk-blue-line)" stroke-width="2"/>
      <rect x="372" y="478" width="48" height="24" rx="3" fill="var(--sk-blue-band)" stroke="var(--sk-blue-line)" stroke-width="2"/>
      <rect x="376" y="462" width="40" height="14" rx="3" fill="var(--sk-pale-strong)" stroke="var(--sk-blue-line)" stroke-width="2"/>
      <g id="doorway-limit-ribbon-l1">
        <path d="M 418 486 C 428 498 432 518 426 544 L 414 538 L 408 544 C 414 520 412 502 410 488 Z" fill="var(--sk-blue-mid)" stroke="var(--sk-blue-line)" stroke-width="2" stroke-linejoin="round"/>
      </g>
      <g id="doorway-limit-ribbon-l2">
        <path d="M 378 468 C 368 482 362 506 364 538 L 356 532 L 348 538 C 350 508 358 484 370 468 Z" fill="var(--sk-pale-strong)" stroke="var(--sk-blue-line)" stroke-width="2" stroke-linejoin="round"/>
      </g>
    </g>
  </g>

  <!-- 3. Left Lower Background Rack (calm tones behind hats) -->
  <g id="doorway-limit-shelf-left-lower">
    <rect x="34" y="698" width="454" height="10" rx="3" fill="var(--sk-pale-strong)" stroke="var(--sk-pale-border)" stroke-width="2"/>
    <path d="M 88 708 L 102 708 L 102 728 Z M 420 708 L 434 708 L 434 728 Z" fill="var(--sk-pale-strong)" stroke="var(--sk-pale-border)" stroke-width="2" stroke-linejoin="round"/>
    <!-- Two stacked hat boxes -->
    <rect x="64" y="662" width="112" height="36" rx="3" fill="var(--sk-card)" stroke="var(--sk-pale-border)" stroke-width="2"/>
    <rect x="58" y="654" width="124" height="10" rx="2" fill="var(--sk-pale-strong)" stroke="var(--sk-pale-border)" stroke-width="2"/>
    <line x1="120" y1="654" x2="120" y2="698" stroke="var(--sk-pale-border)" stroke-width="2.5"/>
    <rect x="206" y="672" width="84" height="26" rx="3" fill="var(--sk-pale-strong)" stroke="var(--sk-pale-border)" stroke-width="2"/>
    <rect x="200" y="665" width="96" height="9" rx="2" fill="var(--sk-card)" stroke="var(--sk-pale-border)" stroke-width="2"/>
    <!-- Milliner's pincushion & pins -->
    <rect x="330" y="688" width="48" height="10" rx="2" fill="var(--sk-pale-strong)" stroke="var(--sk-pale-border)" stroke-width="2"/>
    <path d="M 332 688 C 332 666 376 666 376 688 Z" fill="var(--sk-pale)" stroke="var(--sk-pale-border)" stroke-width="2"/>
    <line x1="344" y1="670" x2="334" y2="652" stroke="var(--sk-pale-border)" stroke-width="2" stroke-linecap="round"/>
    <circle cx="333" cy="650" r="3" fill="var(--sk-blue-line)"/>
    <line x1="354" y1="668" x2="354" y2="646" stroke="var(--sk-pale-border)" stroke-width="2" stroke-linecap="round"/>
    <circle cx="354" cy="644" r="3" fill="var(--sk-pale-strong)" stroke="var(--sk-blue-line)" stroke-width="1.5"/>
    <line x1="364" y1="670" x2="376" y2="654" stroke="var(--sk-pale-border)" stroke-width="2" stroke-linecap="round"/>
    <circle cx="377" cy="652" r="3" fill="var(--sk-blue-line)"/>
    <!-- Hanging ribbons beneath shelf rail -->
    <g id="doorway-limit-ribbon-l3">
      <path d="M 412 708 L 424 708 L 426 774 L 418 766 L 410 774 Z" fill="var(--sk-pale-strong)" stroke="var(--sk-pale-border)" stroke-width="2" stroke-linejoin="round"/>
    </g>
    <g id="doorway-limit-ribbon-l4">
      <path d="M 442 708 L 456 708 L 459 758 L 449 751 L 439 758 Z" fill="var(--sk-pale)" stroke="var(--sk-pale-border)" stroke-width="2" stroke-linejoin="round"/>
    </g>
  </g>

  <!-- 4. Right Lower Background Shelf (below remember y<=526, recessed calm tones) -->
  <g id="doorway-limit-shelf-right">
    <!-- Iron brackets -->
    <g fill="var(--sk-pale-strong)" stroke="var(--sk-blue-line)" stroke-width="2.2" stroke-linejoin="round">
      <path d="M 1244 682 L 1260 682 L 1260 708 C 1249 704 1244 695 1244 682 Z"/>
      <rect x="1240" y="682" width="7" height="24" rx="2"/>
      <path d="M 1538 682 L 1554 682 L 1554 708 C 1543 704 1538 695 1538 682 Z"/>
      <rect x="1534" y="682" width="7" height="24" rx="2"/>
      <path d="M 1806 682 L 1822 682 L 1822 708 C 1811 704 1806 695 1806 682 Z"/>
      <rect x="1802" y="682" width="7" height="24" rx="2"/>
    </g>
    <!-- Shelf plank -->
    <rect x="1192" y="668" width="680" height="14" rx="4" fill="var(--sk-pale-strong)" stroke="var(--sk-blue-line)" stroke-width="2.5"/>
    <line x1="1204" y1="675" x2="1860" y2="675" stroke="var(--sk-pale-border)" stroke-width="2" stroke-linecap="round"/>

    <!-- Hat Block R1: Wide bowler dome -->
    <g id="doorway-limit-block-r1">
      <rect x="1220" y="658" width="96" height="10" rx="3" fill="var(--sk-pale)" stroke="var(--sk-pale-border)" stroke-width="2"/>
      <path d="M 1228 658 C 1228 614 1308 614 1308 658 Z" fill="var(--sk-card)" stroke="var(--sk-pale-border)" stroke-width="2.2"/>
      <path d="M 1268 625 C 1294 625 1308 638 1308 658 L 1276 658 C 1276 640 1274 630 1268 625 Z" fill="var(--sk-pale)"/>
      <line x1="1268" y1="624" x2="1268" y2="658" stroke="var(--sk-pale-border)" stroke-width="2"/>
    </g>

    <!-- Hat Block R2: Boater flat crown -->
    <g id="doorway-limit-block-r2">
      <rect x="1346" y="658" width="84" height="10" rx="3" fill="var(--sk-pale)" stroke="var(--sk-pale-border)" stroke-width="2"/>
      <rect x="1356" y="620" width="64" height="38" rx="6" fill="var(--sk-pale-strong)" stroke="var(--sk-pale-border)" stroke-width="2.2"/>
      <line x1="1356" y1="636" x2="1420" y2="636" stroke="var(--sk-pale-border)" stroke-width="2"/>
      <line x1="1388" y1="620" x2="1388" y2="658" stroke="var(--sk-pale-border)" stroke-width="2"/>
    </g>

    <!-- Folded felt hat-band swatches -->
    <g id="doorway-limit-swatches">
      <rect x="1456" y="654" width="90" height="14" rx="4" fill="var(--sk-pale)" stroke="var(--sk-pale-border)" stroke-width="2"/>
      <rect x="1462" y="640" width="78" height="14" rx="4" fill="var(--sk-pale-strong)" stroke="var(--sk-pale-border)" stroke-width="2"/>
      <rect x="1468" y="626" width="66" height="14" rx="4" fill="var(--sk-card)" stroke="var(--sk-pale-border)" stroke-width="2"/>
    </g>

    <!-- Hat Block R3: Flared bell mold -->
    <g id="doorway-limit-block-r3">
      <rect x="1576" y="658" width="78" height="10" rx="3" fill="var(--sk-pale)" stroke="var(--sk-pale-border)" stroke-width="2"/>
      <path d="M 1588 658 Q 1592 630 1584 606 Q 1615 598 1646 606 Q 1638 630 1642 658 Z" fill="var(--sk-card)" stroke="var(--sk-pale-border)" stroke-width="2.2" stroke-linejoin="round"/>
      <line x1="1615" y1="602" x2="1615" y2="658" stroke="var(--sk-pale-border)" stroke-width="2"/>
      <circle cx="1615" cy="599" r="3.5" fill="var(--sk-pale-strong)" stroke="var(--sk-pale-border)" stroke-width="2"/>
    </g>

    <!-- Right Ribbon Rack with 3 spools & swaying ribbon tails -->
    <g id="doorway-limit-spools-right">
      <rect x="1682" y="660" width="152" height="8" rx="2" fill="var(--sk-pale)" stroke="var(--sk-blue-line)" stroke-width="2"/>
      <line x1="1700" y1="602" x2="1700" y2="660" stroke="var(--sk-pale-border)" stroke-width="4" stroke-linecap="round"/>
      <line x1="1816" y1="602" x2="1816" y2="660" stroke="var(--sk-pale-border)" stroke-width="4" stroke-linecap="round"/>
      <line x1="1690" y1="616" x2="1826" y2="616" stroke="var(--sk-blue-line)" stroke-width="3.5" stroke-linecap="round"/>
      <!-- 3 hanging spools -->
      <rect x="1712" y="604" width="26" height="24" rx="3" fill="var(--sk-pale-strong)" stroke="var(--sk-blue-line)" stroke-width="2"/>
      <rect x="1746" y="604" width="26" height="24" rx="3" fill="var(--sk-blue-mid)" stroke="var(--sk-blue-line)" stroke-width="2"/>
      <rect x="1780" y="604" width="26" height="24" rx="3" fill="var(--sk-pale)" stroke="var(--sk-blue-line)" stroke-width="2"/>
      <!-- Swaying hanging ribbons (own phase per ribbon) -->
      <g id="doorway-limit-ribbon-r1">
        <path d="M 1718 628 L 1732 628 C 1735 674 1731 716 1734 764 L 1724 756 L 1714 764 C 1718 716 1715 674 1718 628 Z" fill="var(--sk-pale-strong)" stroke="var(--sk-pale-border)" stroke-width="2" stroke-linejoin="round"/>
      </g>
      <g id="doorway-limit-ribbon-r2">
        <path d="M 1752 628 L 1766 628 C 1769 668 1766 706 1768 746 L 1758 738 L 1748 746 C 1752 706 1749 668 1752 628 Z" fill="var(--sk-blue-mid)" stroke="var(--sk-blue-line)" stroke-width="2" stroke-linejoin="round"/>
      </g>
      <g id="doorway-limit-ribbon-r3">
        <path d="M 1786 628 L 1800 628 C 1803 680 1798 724 1802 772 L 1792 764 L 1782 772 C 1786 724 1783 680 1786 628 Z" fill="var(--sk-pale)" stroke="var(--sk-pale-border)" stroke-width="2" stroke-linejoin="round"/>
      </g>
    </g>
  </g>

  <!-- 5. Workshop Wall Lamps (left bolted to doorway post; right in right margin) -->
  <g id="doorway-limit-lamp-left">
    <!-- Wall flange on left outer side of doorway post x=640 -->
    <rect x="630" y="448" width="12" height="36" rx="3" fill="var(--sk-blue-deep)" stroke="var(--sk-navy)" stroke-width="2.5"/>
    <circle cx="636" cy="455" r="2.2" fill="var(--sk-card)"/>
    <circle cx="636" cy="477" r="2.2" fill="var(--sk-card)"/>
    <!-- Curved gooseneck pipe -->
    <path d="M 630 466 L 598 466 C 570 466 550 452 544 468 L 544 476" fill="none" stroke="var(--sk-navy)" stroke-width="8" stroke-linecap="round" stroke-linejoin="round"/>
    <path d="M 630 466 L 598 466 C 570 466 550 452 544 468 L 544 476" fill="none" stroke="var(--sk-blue-mid)" stroke-width="3.5" stroke-linecap="round" stroke-linejoin="round"/>
    <rect x="612" y="460" width="9" height="12" rx="2" fill="var(--sk-blue-deep)" stroke="var(--sk-navy)" stroke-width="2"/>
    <!-- Swinging shade assembly -->
    <g id="doorway-limit-lamp-left-shade">
      <rect x="536" y="472" width="16" height="12" rx="3" fill="var(--sk-blue-deep)" stroke="var(--sk-navy)" stroke-width="2.5"/>
      <ellipse cx="544" cy="512" rx="11" ry="8" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2.5"/>
      <path d="M 534 484 L 554 484 C 572 490 582 500 584 510 L 504 510 C 506 500 516 490 534 484 Z" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="3" stroke-linejoin="round"/>
      <line x1="538" y1="489" x2="550" y2="489" stroke="var(--sk-pale)" stroke-width="2" stroke-linecap="round"/>
      <line x1="504" y1="510" x2="584" y2="510" stroke="var(--sk-navy)" stroke-width="3.5" stroke-linecap="round"/>
      <!-- Pull chain -->
      <line x1="556" y1="510" x2="556" y2="526" stroke="var(--sk-navy)" stroke-width="2" stroke-dasharray="2 2"/>
      <circle cx="556" cy="528" r="3" fill="var(--sk-blue-deep)" stroke="var(--sk-navy)" stroke-width="1.8"/>
    </g>
  </g>

  <g id="doorway-limit-lamp-right">
    <!-- Far-right wall margin flange -->
    <rect x="1906" y="420" width="14" height="36" rx="3" fill="var(--sk-blue-deep)" stroke="var(--sk-navy)" stroke-width="2.5"/>
    <path d="M 1906 438 L 1882 438 C 1868 438 1860 442 1860 452 L 1860 456" fill="none" stroke="var(--sk-navy)" stroke-width="7.5" stroke-linecap="round" stroke-linejoin="round"/>
    <path d="M 1906 438 L 1882 438 C 1868 438 1860 442 1860 452 L 1860 456" fill="none" stroke="var(--sk-blue-mid)" stroke-width="3" stroke-linecap="round" stroke-linejoin="round"/>
    <g id="doorway-limit-lamp-right-shade">
      <rect x="1853" y="452" width="14" height="10" rx="2.5" fill="var(--sk-blue-deep)" stroke="var(--sk-navy)" stroke-width="2.2"/>
      <ellipse cx="1860" cy="488" rx="9" ry="7" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2.2"/>
      <path d="M 1851 462 L 1869 462 C 1884 467 1892 476 1894 486 L 1826 486 C 1828 476 1836 467 1851 462 Z" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="2.8" stroke-linejoin="round"/>
      <line x1="1826" y1="486" x2="1894" y2="486" stroke="var(--sk-navy)" stroke-width="3.2" stroke-linecap="round"/>
      <line x1="1871" y1="486" x2="1871" y2="500" stroke="var(--sk-navy)" stroke-width="2" stroke-dasharray="2 2"/>
      <circle cx="1871" cy="502" r="2.8" fill="var(--sk-blue-deep)" stroke="var(--sk-navy)" stroke-width="1.6"/>
    </g>
  </g>

  <!-- 6. Doorway Back Jamb Recess & Floor Support Legs (behind hats) -->
  <g id="doorway-limit-doorway-back">
    <rect x="674" y="666" width="348" height="134" fill="var(--sk-pale-strong)" stroke="var(--sk-blue-line)" stroke-width="2.5"/>
    <rect x="674" y="666" width="14" height="134" fill="var(--sk-blue-deep)"/>
    <rect x="1008" y="666" width="14" height="134" fill="var(--sk-blue-deep)"/>
    <!-- Rear vertical steel legs resting on workshop floor -->
    <rect x="646" y="796" width="32" height="52" fill="var(--sk-blue-deep)" stroke="var(--sk-navy)" stroke-width="3"/>
    <rect x="1018" y="796" width="32" height="52" fill="var(--sk-blue-deep)" stroke="var(--sk-navy)" stroke-width="3"/>
  </g>

  <!-- 7. Three Striped Top Hats (full height; occluded smoothly when behind wooden shutter) -->
  <g id="doorway-limit-hats">

    <!-- Hat 3: Grand Tall Flared Stovepipe (Height 248px, top y=552, hidden 118px) -->
    <g id="doorway-limit-hat-3" transform="translate(128 0)">
      <ellipse cx="0" cy="801" rx="92" ry="5" fill="var(--sk-pale-strong)"/>
      <!-- Double-plume feather behind left crown side -->
      <g id="doorway-limit-feather-3">
        <use href="#doorway-limit-h3-feather-sub" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="3.2" stroke-linejoin="round"/>
        <use href="#doorway-limit-h3-feather-main" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="3.5" stroke-linejoin="round"/>
        <path d="M -40 760 C -50 706 -46 632 -32 574" fill="none" stroke="var(--sk-card)" stroke-width="2.5" stroke-linecap="round"/>
        <path d="M -41 758 C -56 720 -60 688 -52 652" fill="none" stroke="var(--sk-blue-line)" stroke-width="2" stroke-linecap="round"/>
      </g>
      <!-- Crown base + horizontal bold stripes -->
      <use href="#doorway-limit-h3-crown" fill="var(--sk-pale)"/>
      <g clip-path="url(#doorway-limit-h3-clip)">
        <rect x="-76" y="550" width="152" height="32" fill="var(--sk-blue-band)"/>
        <rect x="-76" y="582" width="152" height="30" fill="var(--sk-pale)"/>
        <rect x="-76" y="612" width="152" height="32" fill="var(--sk-blue-mid)"/>
        <rect x="-76" y="644" width="152" height="30" fill="var(--sk-card)"/>
        <rect x="-76" y="674" width="152" height="32" fill="var(--sk-blue-band)"/>
        <rect x="-76" y="706" width="152" height="30" fill="var(--sk-pale)"/>
        <rect x="-76" y="736" width="152" height="22" fill="var(--sk-blue-mid)"/>
        <!-- Flat secondary face tone along right side -->
        <rect x="20" y="550" width="56" height="240" fill="var(--sk-blue-deep)" opacity="0.16"/>
        <!-- Crisp horizontal seam stitches -->
        <g stroke="var(--sk-navy)" stroke-width="2">
          <line x1="-70" y1="582" x2="70" y2="582"/>
          <line x1="-70" y1="612" x2="70" y2="612"/>
          <line x1="-70" y1="644" x2="70" y2="644"/>
          <line x1="-70" y1="674" x2="70" y2="674"/>
          <line x1="-70" y1="706" x2="70" y2="706"/>
          <line x1="-70" y1="736" x2="70" y2="736"/>
        </g>
      </g>
      <use href="#doorway-limit-h3-crown" fill="none" stroke="var(--sk-navy)" stroke-width="4.5" stroke-linejoin="round"/>
      <line x1="-60" y1="560" x2="60" y2="560" stroke="var(--sk-pale)" stroke-width="2.5" stroke-linecap="round"/>
      <!-- Double-stitched tailored hatband & oval clasp -->
      <path d="M -52 756 L 52 756 L 54 788 L -54 788 Z" fill="var(--sk-blue-deep)" stroke="var(--sk-navy)" stroke-width="3.5" stroke-linejoin="round"/>
      <line x1="-51" y1="762" x2="51" y2="762" stroke="var(--sk-pale-border)" stroke-width="1.8" stroke-dasharray="6 5"/>
      <ellipse cx="0" cy="772" rx="16" ry="11" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="3"/>
      <ellipse cx="0" cy="772" rx="9" ry="5.5" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="2"/>
      <!-- Curved wide brim -->
      <path d="M -91 784 C -68 790 -32 786 0 786 C 32 786 68 790 91 784 C 82 798 56 800 0 800 C -56 800 -82 798 -91 784 Z" fill="var(--sk-blue-deep)" stroke="var(--sk-navy)" stroke-width="4.5" stroke-linejoin="round"/>
      <path d="M -82 790 C -56 794 -26 792 0 792 C 26 792 56 794 82 790" fill="none" stroke="var(--sk-blue-line)" stroke-width="2.2" stroke-linecap="round"/>
    </g>

    <!-- Hat 2: Straight-Walled Victorian (Height 204px, top y=596, hidden 74px) -->
    <g id="doorway-limit-hat-2" transform="translate(848 0)">
      <ellipse cx="0" cy="801" rx="88" ry="5" fill="var(--sk-pale-strong)"/>
      <!-- Sweeping feather behind right rosette -->
      <g id="doorway-limit-feather-2">
        <use href="#doorway-limit-h2-feather" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="3.5" stroke-linejoin="round"/>
        <path d="M 37 758 C 46 710 46 660 32 616" fill="none" stroke="var(--sk-blue-band)" stroke-width="2.5" stroke-linecap="round"/>
      </g>
      <!-- Crown base + vertical stripes -->
      <use href="#doorway-limit-h2-crown" fill="var(--sk-card)"/>
      <g clip-path="url(#doorway-limit-h2-clip)">
        <rect x="-56" y="594" width="22" height="196" fill="var(--sk-blue-band)"/>
        <rect x="-24" y="594" width="18" height="196" fill="var(--sk-blue-mid)"/>
        <rect x="4" y="594" width="18" height="196" fill="var(--sk-blue-band)"/>
        <rect x="32" y="594" width="24" height="196" fill="var(--sk-blue-mid)"/>
        <!-- Pinstripe seams -->
        <g stroke="var(--sk-navy)" stroke-width="2">
          <line x1="-34" y1="594" x2="-34" y2="790"/>
          <line x1="-6" y1="594" x2="-6" y2="790"/>
          <line x1="22" y1="594" x2="22" y2="790"/>
        </g>
        <!-- Subtle vertical face tone on right -->
        <rect x="22" y="594" width="40" height="196" fill="var(--sk-blue-deep)" opacity="0.14"/>
      </g>
      <use href="#doorway-limit-h2-crown" fill="none" stroke="var(--sk-navy)" stroke-width="4.5" stroke-linejoin="round"/>
      <line x1="-48" y1="604" x2="48" y2="604" stroke="var(--sk-pale)" stroke-width="2.5" stroke-linecap="round"/>
      <!-- Hatband with rosette medallion & ribbon tails -->
      <rect x="-55" y="756" width="110" height="32" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="3.5"/>
      <line x1="-54" y1="762" x2="54" y2="762" stroke="var(--sk-pale-strong)" stroke-width="2"/>
      <line x1="-54" y1="782" x2="54" y2="782" stroke="var(--sk-pale-strong)" stroke-width="2"/>
      <path d="M 32 778 L 22 794 L 30 792 L 36 798 L 40 780 Z" fill="var(--sk-blue-deep)" stroke="var(--sk-navy)" stroke-width="2.2" stroke-linejoin="round"/>
      <path d="M 42 776 L 54 792 L 46 791 L 42 797 L 36 778 Z" fill="var(--sk-blue-deep)" stroke="var(--sk-navy)" stroke-width="2.2" stroke-linejoin="round"/>
      <circle cx="37" cy="772" r="13" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="3"/>
      <circle cx="37" cy="772" r="6" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="2"/>
      <!-- Crisp Victorian brim -->
      <path d="M -87 786 C -64 791 -30 787 0 787 C 30 787 64 791 87 786 C 78 799 54 800 0 800 C -54 800 -78 799 -87 786 Z" fill="var(--sk-blue-deep)" stroke="var(--sk-navy)" stroke-width="4.5" stroke-linejoin="round"/>
      <path d="M -76 791 C -50 794 -24 793 0 793 C 24 793 50 794 76 791" fill="none" stroke="var(--sk-blue-line)" stroke-width="2.2" stroke-linecap="round"/>
    </g>

    <!-- Hat 1: Classic Gentle-Bell Top Hat (Height 162px, top y=638, hidden 32px) -->
    <g id="doorway-limit-hat-1" transform="translate(1568 0)">
      <ellipse cx="0" cy="801" rx="85" ry="5" fill="var(--sk-pale-strong)"/>
      <!-- Feather tucked behind left buckle band -->
      <g id="doorway-limit-feather-1">
        <use href="#doorway-limit-h1-feather" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="3.5" stroke-linejoin="round"/>
        <path d="M -39 762 C -47 724 -44 684 -32 654" fill="none" stroke="var(--sk-card)" stroke-width="2.2" stroke-linecap="round"/>
      </g>
      <!-- Crown base + diagonal bold stripes -->
      <use href="#doorway-limit-h1-crown" fill="var(--sk-pale)"/>
      <g clip-path="url(#doorway-limit-h1-clip)">
        <polygon points="-90,692 -56,692 26,610 -8,610" fill="var(--sk-blue-mid)"/>
        <polygon points="-80,750 -46,750 84,620 50,620" fill="var(--sk-blue-band)"/>
        <polygon points="-40,796 -6,796 96,694 62,694" fill="var(--sk-blue-mid)"/>
        <polygon points="22,796 56,796 108,744 74,744" fill="var(--sk-blue-band)"/>
        <!-- Flat tone accent on right face -->
        <rect x="20" y="636" width="46" height="156" fill="var(--sk-blue-deep)" opacity="0.14"/>
        <!-- Crisp diagonal seam lines -->
        <g stroke="var(--sk-navy)" stroke-width="2">
          <line x1="-88" y1="692" x2="-6" y2="610"/>
          <line x1="-56" y1="692" x2="26" y2="610"/>
          <line x1="-80" y1="750" x2="50" y2="620"/>
          <line x1="-46" y1="750" x2="84" y2="620"/>
          <line x1="-40" y1="796" x2="62" y2="694"/>
          <line x1="-6" y1="796" x2="96" y2="694"/>
        </g>
      </g>
      <use href="#doorway-limit-h1-crown" fill="none" stroke="var(--sk-navy)" stroke-width="4.5" stroke-linejoin="round"/>
      <path d="M -52 648 C -24 643 24 643 52 648" fill="none" stroke="var(--sk-card)" stroke-width="2.2" stroke-linecap="round"/>
      <!-- Hatband + rounded rectangular buckle -->
      <path d="M -50 758 L 50 758 L 52 788 L -52 788 Z" fill="var(--sk-blue-deep)" stroke="var(--sk-navy)" stroke-width="3.5" stroke-linejoin="round"/>
      <rect x="-15" y="761" width="30" height="24" rx="4" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="3"/>
      <rect x="-8" y="767" width="16" height="12" rx="2" fill="var(--sk-blue-deep)" stroke="var(--sk-navy)" stroke-width="2"/>
      <line x1="0" y1="767" x2="0" y2="779" stroke="var(--sk-card)" stroke-width="2.2" stroke-linecap="round"/>
      <!-- Gentle curled brim -->
      <path d="M -84 787 C -62 791 -28 787 0 787 C 28 787 62 791 84 787 C 76 799 52 800 0 800 C -52 800 -76 799 -84 787 Z" fill="var(--sk-blue-deep)" stroke="var(--sk-navy)" stroke-width="4.5" stroke-linejoin="round"/>
      <path d="M -73 792 C -48 794 -22 793 0 793 C 22 793 48 794 73 792" fill="none" stroke="var(--sk-blue-line)" stroke-width="2.2" stroke-linecap="round"/>
    </g>
  </g>

  <!-- 8. Heavy Timber Doorway Foreground (occludes hat tops above y=670!) -->
  <g id="doorway-limit-doorway-front">
    <!-- Steel side gusset brackets bolting posts onto conveyor bed -->
    <path d="M 640 778 L 624 800 L 640 800 Z" fill="var(--sk-blue-deep)" stroke="var(--sk-navy)" stroke-width="3" stroke-linejoin="round"/>
    <path d="M 1056 778 L 1072 800 L 1056 800 Z" fill="var(--sk-blue-deep)" stroke="var(--sk-navy)" stroke-width="3" stroke-linejoin="round"/>

    <!-- Left Heavy Timber Post (x=640..684) -->
    <g id="doorway-limit-post-left">
      <rect x="640" y="418" width="44" height="382" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="4.5" stroke-linejoin="round"/>
      <rect x="670" y="420" width="12" height="378" fill="var(--sk-blue-deep)"/>
      <path d="M 652 444 L 652 548 M 662 512 L 662 678 M 650 612 L 650 762" fill="none" stroke="var(--sk-blue-line)" stroke-width="2" stroke-linecap="round"/>
      <!-- Post anchor plate & bolts -->
      <rect x="636" y="782" width="52" height="18" rx="3" fill="var(--sk-blue-deep)" stroke="var(--sk-navy)" stroke-width="3"/>
      <circle cx="648" cy="791" r="3" fill="var(--sk-pale-strong)"/>
      <circle cx="676" cy="791" r="3" fill="var(--sk-pale-strong)"/>
      <!-- Wooden tenon pegs -->
      <circle cx="655" cy="434" r="3.5" fill="var(--sk-pale-border)" stroke="var(--sk-navy)" stroke-width="1.8"/>
      <circle cx="655" cy="670" r="3.5" fill="var(--sk-pale-border)" stroke="var(--sk-navy)" stroke-width="1.8"/>
    </g>

    <!-- Right Heavy Timber Post (x=1012..1056) -->
    <g id="doorway-limit-post-right">
      <rect x="1012" y="418" width="44" height="382" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="4.5" stroke-linejoin="round"/>
      <rect x="1014" y="420" width="12" height="378" fill="var(--sk-blue-deep)"/>
      <path d="M 1038 438 L 1038 564 M 1046 532 L 1046 692 M 1036 638 L 1036 770" fill="none" stroke="var(--sk-blue-line)" stroke-width="2" stroke-linecap="round"/>
      <!-- Post anchor plate & bolts -->
      <rect x="1008" y="782" width="52" height="18" rx="3" fill="var(--sk-blue-deep)" stroke="var(--sk-navy)" stroke-width="3"/>
      <circle cx="1020" cy="791" r="3" fill="var(--sk-pale-strong)"/>
      <circle cx="1048" cy="791" r="3" fill="var(--sk-pale-strong)"/>
      <!-- Wooden tenon pegs -->
      <circle cx="1041" cy="434" r="3.5" fill="var(--sk-pale-border)" stroke="var(--sk-navy)" stroke-width="1.8"/>
      <circle cx="1041" cy="670" r="3.5" fill="var(--sk-pale-border)" stroke="var(--sk-navy)" stroke-width="1.8"/>
    </g>

    <!-- Wooden Shutter Above Opening (x=684..1012, y=418..670) -->
    <g id="doorway-limit-shutter">
      <rect x="684" y="418" width="328" height="238" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="4.5" stroke-linejoin="round"/>
      <!-- Alternating flat wood planks -->
      <rect x="740" y="420" width="54" height="234" fill="var(--sk-pale)"/>
      <rect x="848" y="420" width="54" height="234" fill="var(--sk-pale)"/>
      <rect x="956" y="420" width="54" height="234" fill="var(--sk-pale)"/>
      <!-- Vertical plank seams -->
      <g stroke="var(--sk-blue-line)" stroke-width="2.5">
        <line x1="740" y1="420" x2="740" y2="654"/>
        <line x1="794" y1="420" x2="794" y2="654"/>
        <line x1="848" y1="420" x2="848" y2="654"/>
        <line x1="902" y1="420" x2="902" y2="654"/>
        <line x1="956" y1="420" x2="956" y2="654"/>
      </g>
      <!-- Subtle wood-grain dashes -->
      <g fill="none" stroke="var(--sk-pale-border)" stroke-width="2" stroke-linecap="round">
        <path d="M 712 456 Q 716 488 712 520"/>
        <path d="M 766 530 Q 770 572 764 608"/>
        <path d="M 822 444 Q 826 490 820 536"/>
        <path d="M 876 544 Q 880 584 875 620"/>
        <path d="M 928 450 Q 932 504 928 548"/>
        <path d="M 982 522 Q 986 574 980 618"/>
      </g>
      <!-- Top & lower cross-battens -->
      <rect x="688" y="424" width="320" height="14" fill="var(--sk-pale)" stroke="var(--sk-blue-line)" stroke-width="2"/>
      <rect x="688" y="638" width="320" height="16" fill="var(--sk-pale)" stroke="var(--sk-blue-line)" stroke-width="2"/>

      <!-- Forged Iron Strap Hinges (left side, 2 big hinges) -->
      <g id="doorway-limit-hinge-top">
        <rect x="676" y="454" width="16" height="32" rx="4" fill="var(--sk-blue-deep)" stroke="var(--sk-navy)" stroke-width="2.5"/>
        <line x1="678" y1="464" x2="690" y2="464" stroke="var(--sk-pale-border)" stroke-width="1.8"/>
        <line x1="678" y1="476" x2="690" y2="476" stroke="var(--sk-pale-border)" stroke-width="1.8"/>
        <path d="M 692 462 L 732 462 Q 742 462 742 470 Q 742 478 732 478 L 692 478 Z" fill="var(--sk-blue-deep)" stroke="var(--sk-navy)" stroke-width="2.5" stroke-linejoin="round"/>
        <circle cx="705" cy="470" r="3" fill="var(--sk-card)"/>
        <circle cx="728" cy="470" r="3" fill="var(--sk-card)"/>
      </g>
      <g id="doorway-limit-hinge-bot">
        <rect x="676" y="590" width="16" height="32" rx="4" fill="var(--sk-blue-deep)" stroke="var(--sk-navy)" stroke-width="2.5"/>
        <line x1="678" y1="600" x2="690" y2="600" stroke="var(--sk-pale-border)" stroke-width="1.8"/>
        <line x1="678" y1="612" x2="690" y2="612" stroke="var(--sk-pale-border)" stroke-width="1.8"/>
        <path d="M 692 598 L 758 598 Q 768 598 768 606 Q 768 614 758 614 L 692 614 Z" fill="var(--sk-blue-deep)" stroke="var(--sk-navy)" stroke-width="2.5" stroke-linejoin="round"/>
        <circle cx="705" cy="606" r="3" fill="var(--sk-card)"/>
        <circle cx="732" cy="606" r="3" fill="var(--sk-card)"/>
        <circle cx="754" cy="606" r="3" fill="var(--sk-card)"/>
      </g>

      <!-- Iron Slide-Bolt Latch (right side) -->
      <g id="doorway-limit-latch">
        <rect x="954" y="594" width="48" height="22" rx="3" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="2.5"/>
        <rect x="944" y="601" width="84" height="8" rx="3" fill="var(--sk-blue-deep)" stroke="var(--sk-navy)" stroke-width="2.2"/>
        <rect x="1018" y="592" width="12" height="26" rx="2" fill="var(--sk-blue-deep)" stroke="var(--sk-navy)" stroke-width="2.2"/>
        <circle cx="964" cy="605" r="5" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="2"/>
        <line x1="964" y1="605" x2="964" y2="586" stroke="var(--sk-navy)" stroke-width="4" stroke-linecap="round"/>
        <circle cx="964" cy="585" r="4" fill="var(--sk-blue-deep)" stroke="var(--sk-navy)" stroke-width="2"/>
      </g>

      <!-- Bottom Orange Measurement Beam (THE one focal orange boundary!) -->
      <g id="doorway-limit-gauge-beam">
        <rect x="680" y="654" width="336" height="16" rx="3" fill="var(--sk-accent)" stroke="var(--sk-navy)" stroke-width="4"/>
        <circle cx="702" cy="662" r="3" fill="var(--sk-accent-soft)" stroke="var(--sk-navy)" stroke-width="1.5"/>
        <circle cx="775" cy="662" r="3" fill="var(--sk-accent-soft)" stroke="var(--sk-navy)" stroke-width="1.5"/>
        <circle cx="848" cy="662" r="3" fill="var(--sk-accent-soft)" stroke="var(--sk-navy)" stroke-width="1.5"/>
        <circle cx="921" cy="662" r="3" fill="var(--sk-accent-soft)" stroke="var(--sk-navy)" stroke-width="1.5"/>
        <circle cx="994" cy="662" r="3" fill="var(--sk-accent-soft)" stroke="var(--sk-navy)" stroke-width="1.5"/>
      </g>
    </g>

    <!-- Heavy Timber Top Lintel & Stepped Cornice Cap -->
    <g id="doorway-limit-lintel">
      <rect x="632" y="346" width="432" height="72" rx="4" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="4.5" stroke-linejoin="round"/>
      <rect x="634" y="400" width="428" height="16" fill="var(--sk-blue-deep)"/>
      <path d="M 664 366 L 732 366 M 964 366 L 1032 366 M 664 388 L 722 388 M 974 388 L 1032 388" fill="none" stroke="var(--sk-blue-line)" stroke-width="2" stroke-linecap="round"/>
      <!-- Stepped cornice top cap -->
      <rect x="626" y="328" width="444" height="18" rx="4" fill="var(--sk-blue-deep)" stroke="var(--sk-navy)" stroke-width="4.5" stroke-linejoin="round"/>
      <!-- Iron corner mending straps with rivets -->
      <path d="M 632 350 L 672 350 L 672 414 L 632 414 Z" fill="var(--sk-blue-deep)" stroke="var(--sk-navy)" stroke-width="3" opacity="0.9"/>
      <circle cx="646" cy="364" r="3.2" fill="var(--sk-pale-strong)"/>
      <circle cx="658" cy="396" r="3.2" fill="var(--sk-pale-strong)"/>
      <path d="M 1024 350 L 1064 350 L 1064 414 L 1024 414 Z" fill="var(--sk-blue-deep)" stroke="var(--sk-navy)" stroke-width="3" opacity="0.9"/>
      <circle cx="1050" cy="364" r="3.2" fill="var(--sk-pale-strong)"/>
      <circle cx="1038" cy="396" r="3.2" fill="var(--sk-pale-strong)"/>
      <!-- Doorway label on white plate -->
      <g id="doorway-limit-label-doorway">
        <rect x="748" y="355" width="200" height="54" rx="10" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="3"/>
        <text x="848" y="396" text-anchor="middle" font-family="inherit" font-weight="650" font-size="40" fill="var(--sk-navy)">Doorway</text>
      </g>
    </g>

    <!-- Dynamic Top-Edge Contact Mark (always at exact same height y=670!) -->
    <rect id="doorway-limit-mark-bar" x="793" y="665" width="110" height="10" rx="3" fill="var(--sk-accent)" stroke="var(--sk-navy)" stroke-width="2.5"/>
  </g>

  <!-- 9. Step 2 Overlay: Hidden dashed silhouettes inside shutter + datum line + label (STRICTLY hidden in Step 1!) -->
  <g id="doorway-limit-step2-overlay" opacity="0">
    <!-- Dashed continuation of the doorway ceiling line across emerging hats -->
    <line id="doorway-limit-datum-line" x1="1060" y1="670" x2="1810" y2="670" stroke="var(--sk-accent)" stroke-width="3.5" stroke-dasharray="14 10" stroke-linecap="round"/>
    <line x1="1810" y1="658" x2="1810" y2="682" stroke="var(--sk-accent)" stroke-width="3.5" stroke-linecap="round"/>

    <!-- Dashed hidden-height hat silhouettes strictly clipped to the wooden shutter -->
    <g clip-path="url(#doorway-limit-shutter-clip)">
      <g id="doorway-limit-ghost-3" transform="translate(128 0)">
        <g id="doorway-limit-ghost-feather-3">
          <use href="#doorway-limit-h3-feather-sub" fill="var(--sk-accent-soft)" fill-opacity="0.65" stroke="var(--sk-accent)" stroke-width="3.5" stroke-dasharray="10 7" stroke-linejoin="round" stroke-linecap="round"/>
          <use href="#doorway-limit-h3-feather-main" fill="var(--sk-accent-soft)" fill-opacity="0.8" stroke="var(--sk-accent)" stroke-width="3.5" stroke-dasharray="10 7" stroke-linejoin="round" stroke-linecap="round"/>
        </g>
        <use href="#doorway-limit-h3-crown" fill="var(--sk-accent-soft)" fill-opacity="0.82" stroke="var(--sk-accent)" stroke-width="4" stroke-dasharray="12 8" stroke-linejoin="round" stroke-linecap="round"/>
      </g>
      <g id="doorway-limit-ghost-2" transform="translate(848 0)">
        <g id="doorway-limit-ghost-feather-2">
          <use href="#doorway-limit-h2-feather" fill="var(--sk-accent-soft)" fill-opacity="0.8" stroke="var(--sk-accent)" stroke-width="3.5" stroke-dasharray="10 7" stroke-linejoin="round" stroke-linecap="round"/>
        </g>
        <use href="#doorway-limit-h2-crown" fill="var(--sk-accent-soft)" fill-opacity="0.82" stroke="var(--sk-accent)" stroke-width="4" stroke-dasharray="12 8" stroke-linejoin="round" stroke-linecap="round"/>
      </g>
      <g id="doorway-limit-ghost-1" transform="translate(1568 0)">
        <g id="doorway-limit-ghost-feather-1">
          <use href="#doorway-limit-h1-feather" fill="var(--sk-accent-soft)" fill-opacity="0.8" stroke="var(--sk-accent)" stroke-width="3.5" stroke-dasharray="10 7" stroke-linejoin="round" stroke-linecap="round"/>
        </g>
        <use href="#doorway-limit-h1-crown" fill="var(--sk-accent-soft)" fill-opacity="0.82" stroke="var(--sk-accent)" stroke-width="4" stroke-dasharray="12 8" stroke-linejoin="round" stroke-linecap="round"/>
      </g>
    </g>

    <!-- Hidden height label on white plate inside shutter, above Hat 3 top (y=552) -->
    <g id="doorway-limit-label-hidden">
      <rect x="698" y="452" width="300" height="56" rx="10" fill="var(--sk-card)" stroke="var(--sk-accent)" stroke-width="3"/>
      <text x="848" y="494" text-anchor="middle" font-family="inherit" font-weight="650" font-size="40" fill="var(--sk-navy)">Hidden height</text>
    </g>
  </g>

  <!-- 10. Conveyor Belt Running Edge-to-Edge at y=800 -->
  <g id="doorway-limit-belt">
    <!-- Ground contact shadow beneath belt legs -->
    <ellipse cx="960" cy="850" rx="940" ry="6" fill="var(--sk-pale-border)" opacity="0.45"/>

    <!-- Sturdy steel support legs grounded at y=848 -->
    <g id="doorway-limit-belt-legs" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="3" stroke-linejoin="round">
      <rect x="132" y="832" width="24" height="16"/>
      <rect x="122" y="846" width="44" height="6" rx="2" fill="var(--sk-blue-deep)"/>
      <rect x="468" y="832" width="24" height="16"/>
      <rect x="458" y="846" width="44" height="6" rx="2" fill="var(--sk-blue-deep)"/>
      <rect x="836" y="832" width="24" height="16"/>
      <rect x="826" y="846" width="44" height="6" rx="2" fill="var(--sk-blue-deep)"/>
      <rect x="1216" y="832" width="24" height="16"/>
      <rect x="1206" y="846" width="44" height="6" rx="2" fill="var(--sk-blue-deep)"/>
      <rect x="1604" y="832" width="24" height="16"/>
      <rect x="1594" y="846" width="44" height="6" rx="2" fill="var(--sk-blue-deep)"/>
      <rect x="1808" y="832" width="24" height="16"/>
      <rect x="1798" y="846" width="44" height="6" rx="2" fill="var(--sk-blue-deep)"/>
    </g>

    <!-- Main belt loop casing (top surface strictly at y=800!) -->
    <rect x="-12" y="800" width="1944" height="36" fill="var(--sk-blue-deep)" stroke="var(--sk-navy)" stroke-width="4"/>
    <!-- Moving belt top grip cleats populated once in setup() -->
    <g clip-path="url(#doorway-limit-belt-clip)">
      <g id="doorway-limit-cleats"></g>
    </g>
    <!-- Recessed inner roller bed channel -->
    <rect x="-12" y="807" width="1944" height="24" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="2.5"/>
    <!-- Rotating rollers populated once in setup() -->
    <g id="doorway-limit-rollers"></g>
    <!-- Lower steel flange trim rail -->
    <rect x="-12" y="831" width="1944" height="9" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="2.5"/>
    <g fill="var(--sk-pale-strong)">
      <circle cx="144" cy="835.5" r="2.2"/>
      <circle cx="384" cy="835.5" r="2.2"/>
      <circle cx="624" cy="835.5" r="2.2"/>
      <circle cx="848" cy="835.5" r="2.2"/>
      <circle cx="1072" cy="835.5" r="2.2"/>
      <circle cx="1312" cy="835.5" r="2.2"/>
      <circle cx="1552" cy="835.5" r="2.2"/>
      <circle cx="1792" cy="835.5" r="2.2"/>
    </g>
  </g>
</svg>
`;

JavaScript
FILE: scene.js
Scene.register('doorway-limit', {
  _els: null,
  _step: 1,
  _prevStep: 0,
  _rollers: null,
  _cleatSpacing: 60,
  _beltSpeed: 80,      // px/s left to right
  _loopSpan: 2160,     // 3 hats spaced 720 px apart across [-120, 2040)
  _loopStart: -120,
  _rollerRadius: 10.5, // matches inner channel y=807..831 (height 24, center y=819)
  _openingLeft: 684,
  _openingRight: 1012,

  // Hat specs match exact SVG geometry & half-widths at ceiling line y=670
  _hats: [
    { key: '3', offset: 248, halfW: 53.0, pivotX: -42, pivotY: 764, ampDeg: 1.9, freq: 1.45, phase: 0.4 },
    { key: '2', offset: 968, halfW: 55.3, pivotX: 38,  pivotY: 766, ampDeg: 1.6, freq: 1.25, phase: 2.1 },
    { key: '1', offset: 1688, halfW: 54.2, pivotX: -40, pivotY: 768, ampDeg: 1.75, freq: 1.6, phase: 4.0 },
  ],

  // Calm independent workshop ribbon phases
  _ribbons: [
    { id: 'ribbon-l1', px: 414, py: 487, amp: 3.4, freq: 0.54, phase: 0.2 },
    { id: 'ribbon-l2', px: 374, py: 468, amp: 3.8, freq: 0.43, phase: 1.9 },
    { id: 'ribbon-l3', px: 418, py: 708, amp: 2.8, freq: 0.49, phase: 3.1 },
    { id: 'ribbon-l4', px: 449, py: 708, amp: 3.2, freq: 0.61, phase: 4.7 },
    { id: 'ribbon-r1', px: 1725, py: 628, amp: 2.5, freq: 0.39, phase: 0.8 },
    { id: 'ribbon-r2', px: 1759, py: 628, amp: 3.1, freq: 0.52, phase: 2.5 },
    { id: 'ribbon-r3', px: 1793, py: 628, amp: 2.3, freq: 0.34, phase: 4.2 },
  ],

  _svgEl(tag, attrs) {
    const el = document.createElementNS('http://www.w3.org/2000/svg', tag);
    for (const k in attrs) {
      el.setAttribute(k, String(attrs[k]));
    }
    return el;
  },

  _clear(node) {
    while (node && node.firstChild) {
      node.removeChild(node.firstChild);
    }
  },

  _easeOutCubic(u) {
    const inv = 1 - u;
    return 1 - inv * inv * inv;
  },

  _wrapX(offset, t) {
    const span = this._loopSpan;
    const raw = (offset + this._beltSpeed * t) % span;
    const pos = raw < 0 ? raw + span : raw;
    return this._loopStart + pos;
  },

  setup(api) {
    const slide = api.slide;
    const q = (id) => slide.querySelector('#doorway-limit-' + id);

    const els = {
      step2Overlay: q('step2-overlay'),
      markBar: q('mark-bar'),
      cleats: q('cleats'),
      rollers: q('rollers'),
      lampLeftShade: q('lamp-left-shade'),
      lampRightShade: q('lamp-right-shade'),
      hats: this._hats.map((spec) => ({
        spec,
        real: q('hat-' + spec.key),
        ghost: q('ghost-' + spec.key),
        feather: q('feather-' + spec.key),
        ghostFeather: q('ghost-feather-' + spec.key),
      })),
      ribbons: this._ribbons.map((spec) => ({
        spec,
        el: q(spec.id),
      })),
    };

    // Build moving top belt cleats once (1 group shifted smoothly per frame)
    if (els.cleats) {
      this._clear(els.cleats);
      const spacing = this._cleatSpacing;
      for (let x = -spacing * 2; x <= 1920 + spacing * 2; x += spacing) {
        els.cleats.appendChild(this._svgEl('rect', {
          x: x,
          y: 798,
          width: 24,
          height: 7,
          rx: 2,
          fill: 'var(--sk-blue-mid)',
          stroke: 'var(--sk-navy)',
          'stroke-width': 2,
        }));
      }
    }

    // Build conveyor belt rollers once inside the channel (y=819 center)
    const rollers = [];
    if (els.rollers) {
      this._clear(els.rollers);
      const r = this._rollerRadius;
      const cy = 819;
      for (let cx = 24; cx <= 1940; cx += 120) {
        const g = this._svgEl('g', {
          transform: 'translate(' + cx + ' ' + cy + ')',
        });
        g.appendChild(this._svgEl('circle', {
          cx: 0,
          cy: 0,
          r: r,
          fill: 'var(--sk-blue-mid)',
          stroke: 'var(--sk-navy)',
          'stroke-width': 2.5,
        }));
        const rot = this._svgEl('g', {});
        rot.appendChild(this._svgEl('line', {
          x1: -(r - 3),
          y1: 0,
          x2: r - 3,
          y2: 0,
          stroke: 'var(--sk-pale)',
          'stroke-width': 2,
          'stroke-linecap': 'round',
        }));
        rot.appendChild(this._svgEl('line', {
          x1: 0,
          y1: -(r - 3),
          x2: 0,
          y2: r - 3,
          stroke: 'var(--sk-pale)',
          'stroke-width': 2,
          'stroke-linecap': 'round',
        }));
        rot.appendChild(this._svgEl('circle', {
          cx: 0,
          cy: 0,
          r: 3.4,
          fill: 'var(--sk-card)',
          stroke: 'var(--sk-navy)',
          'stroke-width': 2,
        }));
        g.appendChild(rot);
        els.rollers.appendChild(g);
        rollers.push(rot);
      }
    }

    this._els = els;
    this._rollers = rollers;
    this._step = 1;
    this._prevStep = 0;

    // Paint initial coherent frame immediately
    this.draw(api, 0, 0);
  },

  step(n, api) {
    this._prevStep = this._step;
    this._step = n;
    this._jumpedDirect = (this._prevStep === 0 && n >= 2);
  },

  draw(api, t) {
    const els = this._els;
    if (!els) return;

    const time = Math.max(0, t || 0);
    const stepStarted = typeof api.stepStarted === 'number' ? api.stepStarted : 0;

    // 1. Conveyor belt cleats travel smoothly left-to-right (1 transform)
    if (els.cleats) {
      const shift = (this._beltSpeed * time) % this._cleatSpacing;
      els.cleats.setAttribute('transform', 'translate(' + shift.toFixed(2) + ' 0)');
    }

    // 2. All rollers rotate at exact belt surface angular velocity omega = v / r
    const angleDeg = ((this._beltSpeed * time) / this._rollerRadius) * (180 / Math.PI);
    const normDeg = angleDeg % 360;
    const rollers = this._rollers;
    if (rollers) {
      const rotStr = 'rotate(' + normDeg.toFixed(2) + ')';
      for (let i = 0; i < rollers.length; i++) {
        rollers[i].setAttribute('transform', rotStr);
      }
    }

    // 3. Hats & clipped dashed shutter silhouettes advance in exact lockstep
    let bestMarkLeft = null;
    let bestMarkRight = null;
    const openL = this._openingLeft;
    const openR = this._openingRight;

    for (let i = 0; i < els.hats.length; i++) {
      const item = els.hats[i];
      const spec = item.spec;
      const hx = this._wrapX(spec.offset, time);
      const tx = 'translate(' + hx.toFixed(2) + ' 0)';

      if (item.real) item.real.setAttribute('transform', tx);
      if (item.ghost) item.ghost.setAttribute('transform', tx);

      // Gentle air-drag sway on each hat's plume feather (individual phase)
      const fDeg = Math.sin(time * spec.freq + spec.phase) * spec.ampDeg;
      const fRot = 'rotate(' + fDeg.toFixed(2) + ' ' + spec.pivotX + ' ' + spec.pivotY + ')';
      if (item.feather) item.feather.setAttribute('transform', fRot);
      if (item.ghostFeather) item.ghostFeather.setAttribute('transform', fRot);

      // Check crown intersection with doorway ceiling edge (y=670)
      const cL = hx - spec.halfW;
      const cR = hx + spec.halfW;
      const hitL = Math.max(openL, cL);
      const hitR = Math.min(openR, cR);
      if (hitR > hitL) {
        bestMarkLeft = bestMarkLeft === null ? hitL : Math.min(bestMarkLeft, hitL);
        bestMarkRight = bestMarkRight === null ? hitR : Math.max(bestMarkRight, hitR);
      }
    }

    // 4. Consequence: top-edge contact mark indicator locked strictly at y=670
    if (els.markBar) {
      if (bestMarkLeft !== null && bestMarkRight !== null) {
        els.markBar.setAttribute('x', bestMarkLeft.toFixed(2));
        els.markBar.setAttribute('width', (bestMarkRight - bestMarkLeft).toFixed(2));
        els.markBar.setAttribute('opacity', '1');
      } else {
        els.markBar.setAttribute('opacity', '0');
      }
    }

    // 5. Step 2 reveal: dashed hidden-height silhouettes + datum line + label
    if (els.step2Overlay) {
      if (this._step >= 2) {
        let alpha = 1;
        if (!this._jumpedDirect) {
          const elapsed = Math.max(0, time - stepStarted);
          if (elapsed < 0.6) {
            alpha = this._easeOutCubic(elapsed / 0.6);
          }
        }
        els.step2Overlay.setAttribute('opacity', alpha.toFixed(3));
      } else {
        // Never visible before Step 2, not even pale
        els.step2Overlay.setAttribute('opacity', '0');
      }
    }

    // 6. Quiet ambient motion: trailing workshop ribbons drift in soft air currents
    for (let i = 0; i < els.ribbons.length; i++) {
      const rItem = els.ribbons[i];
      if (!rItem.el) continue;
      const rs = rItem.spec;
      const deg = Math.sin(time * rs.freq + rs.phase) * rs.amp
        + Math.sin(time * (rs.freq * 1.9) + rs.phase * 0.7) * (rs.amp * 0.28);
      rItem.el.setAttribute('transform', 'rotate(' + deg.toFixed(2) + ' ' + rs.px + ' ' + rs.py + ')');
    }

    // 7. Quiet ambient motion: subtle micro-sway on the two mounted workshop lamp shades
    if (els.lampLeftShade) {
      const lDeg = Math.sin(time * 0.42 + 0.5) * 0.9;
      els.lampLeftShade.setAttribute('transform', 'rotate(' + lDeg.toFixed(2) + ' 544 474)');
    }
    if (els.lampRightShade) {
      const rDeg = Math.sin(time * 0.35 + 2.2) * 0.8;
      els.lampRightShade.setAttribute('transform', 'rotate(' + rDeg.toFixed(2) + ' 1860 454)');
    }
  },

  dispose() {
    this._els = null;
    this._rollers = null;
  },
});

JSON
FILE: layout.json
{
  "p1": { "x": 108, "y": 266, "w": 496 },
  "remember": { "x": 1094, "y": 256, "w": 718, "plate": true }
}
