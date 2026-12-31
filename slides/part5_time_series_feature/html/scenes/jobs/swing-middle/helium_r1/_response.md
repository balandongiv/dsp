JavaScript
FILE: scene.svg.js
const ART = `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 236 1920 628" width="1920" height="628">
  <g id="swing-middle-sky">
    <rect x="0" y="236" width="1920" height="628" fill="#f2f6fb"/>
    <rect x="0" y="546" width="1920" height="100" fill="var(--sk-pale)"/>
  </g>

  <g id="swing-middle-clouds">
    <g id="swing-middle-cloud-1" transform="translate(210 388)">
      <path d="M-82 14 C-92 14 -98 6 -96 -2 C-94 -12 -82 -16 -72 -13 C-66 -28 -44 -34 -26 -24 C-16 -38 14 -40 28 -26 C42 -32 62 -24 66 -8 C78 -10 88 -2 86 10 C85 16 78 18 70 18 L-74 18 C-78 18 -80 16 -82 14 Z" fill="var(--sk-card)" stroke="var(--sk-pale-border)" stroke-width="2" stroke-linejoin="round"/>
      <line x1="-64" y1="12" x2="62" y2="12" stroke="var(--sk-pale-strong)" stroke-width="3" stroke-linecap="round"/>
    </g>
    <g id="swing-middle-cloud-2" transform="translate(920 402)">
      <path d="M-58 10 C-68 10 -72 2 -68 -6 C-64 -14 -52 -16 -44 -12 C-38 -26 -16 -30 0 -20 C12 -30 34 -26 40 -10 C52 -12 64 -4 62 6 C60 12 52 14 44 14 L-50 14 C-54 14 -56 12 -58 10 Z" fill="var(--sk-card)" stroke="var(--sk-pale-border)" stroke-width="2" stroke-linejoin="round"/>
      <line x1="-42" y1="8" x2="38" y2="8" stroke="var(--sk-pale-strong)" stroke-width="2.5" stroke-linecap="round"/>
    </g>
    <g id="swing-middle-cloud-3" transform="translate(1680 412)">
      <path d="M-70 12 C-80 12 -86 4 -82 -4 C-78 -14 -66 -16 -56 -12 C-50 -28 -26 -34 -8 -22 C4 -34 30 -32 42 -14 C56 -18 72 -8 70 6 C69 12 62 14 54 14 L-62 14 C-66 14 -68 14 -70 12 Z" fill="var(--sk-card)" stroke="var(--sk-pale-border)" stroke-width="2" stroke-linejoin="round"/>
      <line x1="-50" y1="9" x2="46" y2="9" stroke="var(--sk-pale-strong)" stroke-width="2.5" stroke-linecap="round"/>
    </g>
  </g>

  <g id="swing-middle-hill">
    <path d="M0 578 Q240 534 520 562 T1080 554 T1620 544 T1920 568 V650 H0 Z" fill="var(--sk-pale)" stroke="var(--sk-pale-border)" stroke-width="2.5"/>
    <path d="M0 606 Q320 578 660 598 T1340 590 T1920 602 V664 H0 Z" fill="var(--sk-pale-strong)" stroke="var(--sk-pale-border)" stroke-width="2"/>
  </g>

  <g id="swing-middle-trees-left">
    <g id="swing-middle-tree-l1">
      <path d="M54 624 C56 592 60 556 56 516 L76 516 C72 556 76 594 86 624 Z" fill="var(--sk-pale-border)" stroke="var(--sk-blue-line)" stroke-width="3" stroke-linejoin="round"/>
      <path d="M68 538 L42 508 L48 503 L70 526 Z" fill="var(--sk-pale-border)" stroke="var(--sk-blue-line)" stroke-width="2" stroke-linejoin="round"/>
      <path d="M72 544 L106 512 L111 518 L75 554 Z" fill="var(--sk-pale-border)" stroke="var(--sk-blue-line)" stroke-width="2" stroke-linejoin="round"/>
      <line x1="65" y1="534" x2="67" y2="612" stroke="var(--sk-blue-line)" stroke-width="2" stroke-linecap="round"/>
      <g id="swing-middle-canopy-l1">
        <path d="M-12 526 C-28 518 -32 486 -14 470 C-18 446 6 424 32 428 C44 406 82 406 96 428 C126 424 148 448 140 474 C156 490 148 522 124 528 C108 542 74 544 58 534 C38 546 4 544 -12 526 Z" fill="var(--sk-pale-strong)" stroke="var(--sk-blue-line)" stroke-width="3.5" stroke-linejoin="round"/>
        <path d="M10 470 C20 452 46 446 64 456 C78 444 106 448 118 466 C132 478 124 504 104 510 C86 520 56 520 42 512 C22 520 0 508 4 490 C-2 482 2 474 10 470 Z" fill="var(--sk-pale)"/>
        <path d="M28 486 Q44 476 62 484 M82 496 Q98 486 114 494 M52 452 Q66 444 82 452" fill="none" stroke="var(--sk-pale-border)" stroke-width="2.5" stroke-linecap="round"/>
      </g>
    </g>
    <g id="swing-middle-tree-l2">
      <path d="M238 622 C240 594 242 570 240 546 L256 546 C254 570 256 594 264 622 Z" fill="var(--sk-pale-border)" stroke="var(--sk-blue-line)" stroke-width="2.8" stroke-linejoin="round"/>
      <path d="M244 566 L220 544 L224 539 L246 558 Z" fill="var(--sk-pale-border)" stroke="var(--sk-blue-line)" stroke-width="2" stroke-linejoin="round"/>
      <path d="M254 568 L280 546 L284 551 L256 576 Z" fill="var(--sk-pale-border)" stroke="var(--sk-blue-line)" stroke-width="2" stroke-linejoin="round"/>
      <g id="swing-middle-canopy-l2">
        <path d="M180 548 C166 538 166 514 182 502 C180 482 200 464 224 468 C236 450 268 450 280 468 C306 466 322 484 316 504 C330 518 324 542 302 548 C288 558 258 560 244 552 C226 562 196 560 180 548 Z" fill="var(--sk-pale)" stroke="var(--sk-blue-line)" stroke-width="3" stroke-linejoin="round"/>
        <path d="M204 510 C216 492 246 488 264 498 C280 490 300 500 300 518 C294 532 272 540 252 534 C232 542 208 536 202 522 Z" fill="var(--sk-pale-strong)"/>
        <path d="M214 516 Q230 508 244 516 M266 520 Q280 512 292 520" fill="none" stroke="var(--sk-pale-border)" stroke-width="2" stroke-linecap="round"/>
      </g>
    </g>
  </g>

  <g id="swing-middle-trees-right">
    <g id="swing-middle-tree-r1">
      <path d="M1612 624 C1614 596 1616 572 1614 548 L1630 548 C1628 572 1630 596 1638 624 Z" fill="var(--sk-pale-border)" stroke="var(--sk-blue-line)" stroke-width="2.8" stroke-linejoin="round"/>
      <path d="M1622 570 L1596 548 L1601 543 L1624 562 Z" fill="var(--sk-pale-border)" stroke="var(--sk-blue-line)" stroke-width="2" stroke-linejoin="round"/>
      <g id="swing-middle-canopy-r1">
        <path d="M1558 552 C1546 542 1546 518 1560 508 C1560 486 1580 470 1602 474 C1616 456 1646 458 1658 476 C1682 474 1698 492 1692 512 C1704 524 1698 548 1678 552 C1664 562 1636 562 1622 554 C1604 564 1574 562 1558 552 Z" fill="var(--sk-pale)" stroke="var(--sk-blue-line)" stroke-width="3" stroke-linejoin="round"/>
        <path d="M1584 514 C1598 498 1626 494 1644 504 C1660 498 1676 508 1676 526 C1668 538 1646 544 1628 538 C1610 544 1588 538 1582 526 Z" fill="var(--sk-pale-strong)"/>
        <path d="M1592 522 Q1608 514 1624 522 M1644 524 Q1658 516 1670 524" fill="none" stroke="var(--sk-pale-border)" stroke-width="2" stroke-linecap="round"/>
      </g>
    </g>
    <g id="swing-middle-tree-r2">
      <path d="M1814 624 C1818 588 1820 554 1816 514 L1838 514 C1834 554 1838 588 1850 624 Z" fill="var(--sk-pale-border)" stroke="var(--sk-blue-line)" stroke-width="3" stroke-linejoin="round"/>
      <path d="M1822 544 L1790 512 L1796 506 L1825 534 Z" fill="var(--sk-pale-border)" stroke="var(--sk-blue-line)" stroke-width="2" stroke-linejoin="round"/>
      <path d="M1834 548 L1866 518 L1872 524 L1837 558 Z" fill="var(--sk-pale-border)" stroke="var(--sk-blue-line)" stroke-width="2" stroke-linejoin="round"/>
      <g id="swing-middle-canopy-r2">
        <path d="M1744 526 C1728 516 1726 488 1744 472 C1742 448 1766 426 1794 430 C1808 408 1848 408 1862 432 C1892 428 1916 452 1908 478 C1924 494 1918 524 1892 530 C1874 544 1840 546 1822 536 C1802 548 1764 546 1744 526 Z" fill="var(--sk-pale-strong)" stroke="var(--sk-blue-line)" stroke-width="3.5" stroke-linejoin="round"/>
        <path d="M1768 472 C1780 452 1812 446 1832 458 C1848 446 1878 452 1888 470 C1900 484 1894 510 1872 516 C1852 526 1822 524 1806 514 C1784 524 1762 512 1764 492 Z" fill="var(--sk-pale)"/>
        <path d="M1786 486 Q1804 476 1824 484 M1842 496 Q1862 486 1878 494 M1816 452 Q1832 444 1848 452" fill="none" stroke="var(--sk-pale-border)" stroke-width="2.5" stroke-linecap="round"/>
      </g>
    </g>
  </g>

  <g id="swing-middle-fence">
    <rect x="0" y="592" width="1920" height="10" fill="var(--sk-card)" stroke="var(--sk-blue-line)" stroke-width="2.5"/>
    <rect x="0" y="618" width="1920" height="10" fill="var(--sk-pale)" stroke="var(--sk-blue-line)" stroke-width="2.5"/>
    <g id="swing-middle-fence-posts"></g>
  </g>

  <g id="swing-middle-bird" transform="translate(1508 577)">
    <g id="swing-middle-bird-body">
      <line x1="-2" y1="0" x2="-4" y2="8" stroke="var(--sk-navy)" stroke-width="2.2" stroke-linecap="round"/>
      <line x1="4" y1="0" x2="3" y2="8" stroke="var(--sk-navy)" stroke-width="2.2" stroke-linecap="round"/>
      <path d="M-12 -6 L-24 -12 L-22 -4 L-12 0 Z" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="2" stroke-linejoin="round"/>
      <path d="M-14 -4 C-14 -14 -4 -20 6 -18 C12 -17 16 -12 16 -6 C16 2 8 6 -2 6 C-9 6 -14 2 -14 -4 Z" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="2.4"/>
      <path d="M-6 -6 C-2 -11 6 -10 8 -4 C6 0 -2 1 -6 -2 Z" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="1.8"/>
      <path d="M16 -12 L24 -10 L16 -7 Z" fill="var(--sk-pale-border)" stroke="var(--sk-navy)" stroke-width="1.8" stroke-linejoin="round"/>
      <circle cx="10" cy="-12" r="2" fill="var(--sk-navy)"/>
    </g>
  </g>

  <g id="swing-middle-lawn">
    <rect x="0" y="640" width="1920" height="224" fill="var(--sk-pale-strong)"/>
    <line x1="0" y1="640" x2="1920" y2="640" stroke="var(--sk-blue-line)" stroke-width="3"/>
    <path d="M0 726 Q210 706 420 718 M1500 716 Q1710 704 1920 724" fill="none" stroke="var(--sk-pale-border)" stroke-width="2.5" stroke-linecap="round"/>
    <g id="swing-middle-grass-tufts"></g>
    <g id="swing-middle-bush-left">
      <path d="M294 644 C290 626 306 614 322 618 C328 600 356 598 368 614 C384 612 396 626 392 644 Z" fill="var(--sk-pale)" stroke="var(--sk-blue-line)" stroke-width="2.8" stroke-linejoin="round"/>
      <path d="M312 638 C316 626 334 622 346 630 C358 622 374 628 378 638" fill="none" stroke="var(--sk-pale-border)" stroke-width="2" stroke-linecap="round"/>
    </g>
    <g id="swing-middle-bush-right">
      <path d="M1532 644 C1528 628 1542 616 1558 618 C1566 602 1592 602 1602 616 C1616 614 1628 628 1624 644 Z" fill="var(--sk-pale)" stroke="var(--sk-blue-line)" stroke-width="2.8" stroke-linejoin="round"/>
      <path d="M1548 638 C1554 626 1570 622 1582 630 C1594 624 1606 628 1612 638" fill="none" stroke="var(--sk-pale-border)" stroke-width="2" stroke-linecap="round"/>
    </g>
  </g>

  <g id="swing-middle-sandpit">
    <ellipse cx="222" cy="774" rx="146" ry="20" fill="var(--sk-pale-border)" opacity="0.35"/>
    <rect x="82" y="690" width="276" height="86" rx="12" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="4" stroke-linejoin="round"/>
    <rect x="94" y="700" width="252" height="58" rx="8" fill="var(--sk-card)" stroke="var(--sk-blue-line)" stroke-width="2.5"/>
    <path d="M98 738 Q144 714 198 730 Q254 710 304 728 Q326 720 344 736 V756 H98 Z" fill="var(--sk-pale)"/>
    <path d="M98 746 Q160 728 228 744 Q290 732 344 746" fill="none" stroke="var(--sk-pale-border)" stroke-width="2" stroke-linecap="round"/>
    <rect x="78" y="684" width="284" height="14" rx="5" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="3.2"/>
    <rect x="78" y="758" width="284" height="22" rx="5" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="3.5"/>
    <line x1="98" y1="769" x2="342" y2="769" stroke="var(--sk-blue-band)" stroke-width="2.5" stroke-linecap="round"/>
    <rect x="82" y="686" width="16" height="92" rx="4" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="3"/>
    <rect x="342" y="686" width="16" height="92" rx="4" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="3"/>
    <circle cx="90" cy="693" r="2.5" fill="var(--sk-pale-strong)"/>
    <circle cx="90" cy="769" r="2.5" fill="var(--sk-pale-strong)"/>
    <circle cx="350" cy="693" r="2.5" fill="var(--sk-pale-strong)"/>
    <circle cx="350" cy="769" r="2.5" fill="var(--sk-pale-strong)"/>
    <g id="swing-middle-sand-pebbles"></g>
  </g>

  <g id="swing-middle-bucket">
    <path d="M236 742 L242 718 C242 715 246 713 250 713 L268 713 C272 713 276 715 276 718 L282 742 Z" fill="var(--sk-pale-strong)" stroke="var(--sk-blue-line)" stroke-width="2.8" stroke-linejoin="round"/>
    <path d="M248 713 L248 706 L254 706 L254 713 M264 713 L264 706 L270 706 L270 713 M256 713 L256 706 L262 706 L262 713" fill="var(--sk-pale-strong)" stroke="var(--sk-blue-line)" stroke-width="2" stroke-linejoin="round"/>
    <line x1="244" y1="726" x2="274" y2="726" stroke="var(--sk-pale-border)" stroke-width="2"/>
    <g transform="translate(178 730) rotate(-6)">
      <path d="M-24 -16 C-24 -34 24 -34 24 -16" fill="none" stroke="var(--sk-navy)" stroke-width="3" stroke-linecap="round"/>
      <polygon points="-22,-18 22,-18 16,20 -16,20" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="3.5" stroke-linejoin="round"/>
      <polygon points="-19,0 19,0 18,7 -18,7" fill="var(--sk-pale)"/>
      <rect x="-25" y="-22" width="50" height="7" rx="3.5" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="2.8"/>
      <circle cx="-22" cy="-18" r="3" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2"/>
      <circle cx="22" cy="-18" r="3" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2"/>
    </g>
    <g transform="translate(298 738) rotate(28)">
      <rect x="-3" y="-36" width="6" height="32" rx="3" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="2.5"/>
      <path d="M-8 -42 C-8 -50 8 -50 8 -42 L6 -36 L-6 -36 Z" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="2.5" stroke-linejoin="round"/>
      <circle cx="0" cy="-42" r="2.6" fill="var(--sk-card)"/>
      <path d="M-9 -4 L9 -4 L11 10 C11 16 6 20 0 20 C-6 20 -11 16 -11 10 Z" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="2.8" stroke-linejoin="round"/>
      <line x1="0" y1="-2" x2="0" y2="14" stroke="var(--sk-navy)" stroke-width="2" stroke-linecap="round"/>
    </g>
  </g>

  <g id="swing-middle-bike" transform="translate(1588 602)">
    <ellipse cx="96" cy="96" rx="108" ry="10" fill="var(--sk-pale-border)" opacity="0.4"/>
    <g id="swing-middle-bike-rear-wheel" transform="translate(36 62)">
      <g id="swing-middle-bike-spokes-r"></g>
      <circle cx="0" cy="0" r="33" fill="none" stroke="var(--sk-navy)" stroke-width="5.5"/>
      <circle cx="0" cy="0" r="28" fill="none" stroke="var(--sk-pale-border)" stroke-width="2.5"/>
      <path d="M-36 -8 A38 38 0 0 1 20 -33" fill="none" stroke="var(--sk-blue-line)" stroke-width="4" stroke-linecap="round"/>
      <circle cx="0" cy="0" r="6" fill="var(--sk-blue-deep)" stroke="var(--sk-navy)" stroke-width="2.2"/>
    </g>
    <g id="swing-middle-bike-front-wheel" transform="translate(158 62)">
      <g id="swing-middle-bike-spokes-f"></g>
      <circle cx="0" cy="0" r="33" fill="none" stroke="var(--sk-navy)" stroke-width="5.5"/>
      <circle cx="0" cy="0" r="28" fill="none" stroke="var(--sk-pale-border)" stroke-width="2.5"/>
      <path d="M-24 -28 A38 38 0 0 1 26 -24" fill="none" stroke="var(--sk-blue-line)" stroke-width="4" stroke-linecap="round"/>
      <circle cx="0" cy="0" r="6" fill="var(--sk-blue-deep)" stroke="var(--sk-navy)" stroke-width="2.2"/>
    </g>
    <line x1="88" y1="62" x2="72" y2="92" stroke="var(--sk-navy)" stroke-width="3.2" stroke-linecap="round"/>
    <line x1="68" y1="92" x2="78" y2="92" stroke="var(--sk-navy)" stroke-width="3.5" stroke-linecap="round"/>
    <path d="M36 62 L88 62 L134 18 L66 18 Z" fill="none" stroke="var(--sk-blue-mid)" stroke-width="6" stroke-linejoin="round" stroke-linecap="round"/>
    <line x1="66" y1="18" x2="88" y2="62" stroke="var(--sk-blue-mid)" stroke-width="6" stroke-linecap="round"/>
    <line x1="134" y1="18" x2="158" y2="62" stroke="var(--sk-blue-mid)" stroke-width="5.5" stroke-linecap="round"/>
    <line x1="66" y1="18" x2="62" y2="4" stroke="var(--sk-navy)" stroke-width="4.5" stroke-linecap="round"/>
    <path d="M46 0 C54 -4 68 -4 76 0 L72 7 C64 5 54 5 48 6 Z" fill="var(--sk-blue-deep)" stroke="var(--sk-navy)" stroke-width="2.8" stroke-linejoin="round"/>
    <line x1="134" y1="18" x2="128" y2="-6" stroke="var(--sk-navy)" stroke-width="5" stroke-linecap="round"/>
    <path d="M116 -6 C122 -14 140 -14 148 -6" fill="none" stroke="var(--sk-navy)" stroke-width="4.8" stroke-linecap="round"/>
    <line x1="112" y1="-5" x2="120" y2="-6" stroke="var(--sk-blue-deep)" stroke-width="7" stroke-linecap="round"/>
    <line x1="145" y1="-6" x2="154" y2="-4" stroke="var(--sk-blue-deep)" stroke-width="7" stroke-linecap="round"/>
    <circle cx="136" cy="-14" r="4.5" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="2"/>
    <path d="M36 58 L84 54 C96 54 96 70 84 70 L36 66 Z" fill="var(--sk-pale-strong)" stroke="var(--sk-blue-line)" stroke-width="2.5"/>
    <circle cx="88" cy="62" r="11" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="3"/>
    <circle cx="88" cy="62" r="4" fill="var(--sk-blue-deep)"/>
    <line x1="88" y1="62" x2="100" y2="76" stroke="var(--sk-navy)" stroke-width="3.5" stroke-linecap="round"/>
    <rect x="95" y="74" width="12" height="5" rx="2" fill="var(--sk-blue-deep)" stroke="var(--sk-navy)" stroke-width="1.8"/>
    <path d="M36 62 L24 30 L56 30" fill="none" stroke="var(--sk-blue-line)" stroke-width="3" stroke-linecap="round" stroke-linejoin="round"/>
    <rect x="14" y="25" width="44" height="6" rx="3" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="2.2"/>
  </g>

  <g id="swing-middle-pad">
    <rect x="372" y="714" width="1176" height="72" rx="14" fill="var(--sk-card)" stroke="var(--sk-blue-line)" stroke-width="3.5"/>
    <rect x="380" y="720" width="1160" height="60" rx="10" fill="var(--sk-pale)"/>
    <line x1="382" y1="744" x2="1538" y2="744" stroke="var(--sk-pale-border)" stroke-width="2" stroke-dasharray="10 8"/>
    <rect x="372" y="714" width="1176" height="10" rx="5" fill="var(--sk-pale-strong)" stroke="var(--sk-blue-line)" stroke-width="2.5"/>
  </g>

  <g id="swing-middle-guides">
    <path d="M560 674 A225 225 0 0 0 720 674" fill="none" stroke="var(--sk-pale-border)" stroke-width="3" stroke-dasharray="7 7" stroke-linecap="round"/>
    <path d="M1200 524 A100 100 0 0 0 1360 524" fill="none" stroke="var(--sk-pale-border)" stroke-width="3" stroke-dasharray="7 7" stroke-linecap="round"/>
    <line x1="560" y1="674" x2="560" y2="788" stroke="var(--sk-pale-border)" stroke-width="2.5" stroke-dasharray="6 6"/>
    <line x1="720" y1="674" x2="720" y2="788" stroke="var(--sk-pale-border)" stroke-width="2.5" stroke-dasharray="6 6"/>
    <line x1="1200" y1="524" x2="1200" y2="788" stroke="var(--sk-pale-border)" stroke-width="2.5" stroke-dasharray="6 6"/>
    <line x1="1360" y1="524" x2="1360" y2="788" stroke="var(--sk-pale-border)" stroke-width="2.5" stroke-dasharray="6 6"/>
    <circle cx="560" cy="674" r="5" fill="var(--sk-pale-strong)" stroke="var(--sk-blue-line)" stroke-width="2.5"/>
    <circle cx="720" cy="674" r="5" fill="var(--sk-pale-strong)" stroke="var(--sk-blue-line)" stroke-width="2.5"/>
    <circle cx="1200" cy="524" r="5" fill="var(--sk-pale-strong)" stroke="var(--sk-blue-line)" stroke-width="2.5"/>
    <circle cx="1360" cy="524" r="5" fill="var(--sk-pale-strong)" stroke="var(--sk-blue-line)" stroke-width="2.5"/>
  </g>

  <g id="swing-middle-stripes">
    <rect x="624" y="718" width="32" height="36" rx="4" fill="var(--sk-accent-soft)"/>
    <line x1="640" y1="718" x2="640" y2="754" stroke="var(--sk-accent)" stroke-width="8" stroke-linecap="round"/>
    <rect x="1264" y="718" width="32" height="36" rx="4" fill="var(--sk-accent-soft)"/>
    <line x1="1280" y1="718" x2="1280" y2="754" stroke="var(--sk-accent)" stroke-width="8" stroke-linecap="round"/>
    <g id="swing-middle-chalk-stipples"></g>
    <ellipse id="swing-middle-left-ripple" cx="640" cy="735" rx="18" ry="8" fill="none" stroke="var(--sk-accent)" stroke-width="4" opacity="0"/>
    <ellipse id="swing-middle-left-ripple2" cx="640" cy="735" rx="12" ry="6" fill="var(--sk-accent-soft)" opacity="0"/>
    <ellipse id="swing-middle-right-ripple" cx="1280" cy="735" rx="18" ry="8" fill="none" stroke="var(--sk-accent)" stroke-width="4" opacity="0"/>
    <ellipse id="swing-middle-right-ripple2" cx="1280" cy="735" rx="12" ry="6" fill="var(--sk-accent-soft)" opacity="0"/>
  </g>

  <g id="swing-middle-shadows">
    <ellipse id="swing-middle-shadow-left" cx="640" cy="734" rx="44" ry="8" fill="var(--sk-pale-border)" opacity="0.55"/>
    <ellipse id="swing-middle-shadow-right" cx="1280" cy="734" rx="34" ry="6.5" fill="var(--sk-pale-border)" opacity="0.38"/>
  </g>

  <g id="swing-middle-frame-back">
    <rect x="488" y="720" width="44" height="14" rx="4" fill="var(--sk-pale-border)" stroke="var(--sk-navy)" stroke-width="2.8"/>
    <rect x="1388" y="720" width="44" height="14" rx="4" fill="var(--sk-pale-border)" stroke="var(--sk-navy)" stroke-width="2.8"/>
    <polygon points="454,462 474,462 522,724 500,724" fill="var(--sk-blue-deep)" stroke="var(--sk-navy)" stroke-width="4" stroke-linejoin="round"/>
    <polygon points="1446,462 1466,462 1420,724 1398,724" fill="var(--sk-blue-deep)" stroke="var(--sk-navy)" stroke-width="4" stroke-linejoin="round"/>
  </g>

  <g id="swing-middle-frame-beam">
    <polygon points="468,464 514,464 480,508 468,494" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="3.5" stroke-linejoin="round"/>
    <polygon points="1452,464 1406,464 1440,508 1452,494" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="3.5" stroke-linejoin="round"/>
    <rect x="404" y="436" width="1112" height="28" rx="6" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="4.5"/>
    <rect x="408" y="439" width="1104" height="12" rx="3" fill="var(--sk-blue-mid)"/>
    <line x1="428" y1="455" x2="1492" y2="455" stroke="var(--sk-navy)" stroke-width="2" stroke-linecap="round"/>
    <line x1="560" y1="444" x2="610" y2="444" stroke="var(--sk-pale-border)" stroke-width="2" stroke-linecap="round"/>
    <line x1="890" y1="444" x2="980" y2="444" stroke="var(--sk-pale-border)" stroke-width="2" stroke-linecap="round"/>
    <line x1="1120" y1="444" x2="1180" y2="444" stroke="var(--sk-pale-border)" stroke-width="2" stroke-linecap="round"/>
    <rect x="400" y="433" width="14" height="34" rx="4" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="3.2"/>
    <circle cx="407" cy="443" r="2.2" fill="var(--sk-navy)"/>
    <circle cx="407" cy="457" r="2.2" fill="var(--sk-navy)"/>
    <rect x="1506" y="433" width="14" height="34" rx="4" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="3.2"/>
    <circle cx="1513" cy="443" r="2.2" fill="var(--sk-navy)"/>
    <circle cx="1513" cy="457" r="2.2" fill="var(--sk-navy)"/>
    <rect x="624" y="432" width="32" height="36" rx="5" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="3.2"/>
    <circle cx="632" cy="442" r="2.4" fill="var(--sk-navy)"/>
    <circle cx="648" cy="442" r="2.4" fill="var(--sk-navy)"/>
    <circle cx="632" cy="456" r="2.4" fill="var(--sk-navy)"/>
    <circle cx="648" cy="456" r="2.4" fill="var(--sk-navy)"/>
    <rect x="1264" y="432" width="32" height="36" rx="5" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="3.2"/>
    <circle cx="1272" cy="442" r="2.4" fill="var(--sk-navy)"/>
    <circle cx="1288" cy="442" r="2.4" fill="var(--sk-navy)"/>
    <circle cx="1272" cy="456" r="2.4" fill="var(--sk-navy)"/>
    <circle cx="1288" cy="456" r="2.4" fill="var(--sk-navy)"/>
  </g>

  <g id="swing-middle-frame-front">
    <rect x="372" y="720" width="44" height="14" rx="4" fill="var(--sk-pale-border)" stroke="var(--sk-navy)" stroke-width="2.8"/>
    <rect x="1504" y="720" width="44" height="14" rx="4" fill="var(--sk-pale-border)" stroke="var(--sk-navy)" stroke-width="2.8"/>
    <polygon points="444,462 464,462 406,724 384,724" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="4" stroke-linejoin="round"/>
    <polygon points="449,466 456,466 398,720 391,720" fill="var(--sk-blue-mid)"/>
    <polygon points="1456,462 1476,462 1536,724 1514,724" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="4" stroke-linejoin="round"/>
    <polygon points="1464,466 1471,466 1529,720 1522,720" fill="var(--sk-blue-mid)"/>
    <rect x="412" y="604" width="84" height="16" rx="4" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="3.5"/>
    <circle cx="424" cy="612" r="2.5" fill="var(--sk-navy)"/>
    <circle cx="484" cy="612" r="2.5" fill="var(--sk-navy)"/>
    <rect x="1424" y="604" width="84" height="16" rx="4" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="3.5"/>
    <circle cx="1436" cy="612" r="2.5" fill="var(--sk-navy)"/>
    <circle cx="1496" cy="612" r="2.5" fill="var(--sk-navy)"/>
    <polygon points="434,432 480,432 488,476 462,482 440,482 428,474" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="3.5" stroke-linejoin="round"/>
    <circle cx="445" cy="446" r="2.8" fill="var(--sk-navy)"/>
    <circle cx="469" cy="446" r="2.8" fill="var(--sk-navy)"/>
    <circle cx="448" cy="468" r="2.8" fill="var(--sk-navy)"/>
    <circle cx="466" cy="468" r="2.8" fill="var(--sk-navy)"/>
    <polygon points="1440,432 1486,432 1492,474 1480,482 1458,482 1432,476" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="3.5" stroke-linejoin="round"/>
    <circle cx="1451" cy="446" r="2.8" fill="var(--sk-navy)"/>
    <circle cx="1475" cy="446" r="2.8" fill="var(--sk-navy)"/>
    <circle cx="1454" cy="468" r="2.8" fill="var(--sk-navy)"/>
    <circle cx="1472" cy="468" r="2.8" fill="var(--sk-navy)"/>
  </g>

  <g id="swing-middle-step2-fx" opacity="0">
    <path d="M1200 524 A100 100 0 0 0 1360 524" fill="none" stroke="var(--sk-accent)" stroke-width="4" stroke-dasharray="10 8" stroke-linecap="round"/>
    <path d="M1254 736 L1242 736 M1248 730 L1242 736 L1248 742" fill="none" stroke="var(--sk-accent)" stroke-width="3.2" stroke-linecap="round" stroke-linejoin="round"/>
    <path d="M1306 736 L1318 736 M1312 730 L1318 736 L1312 742" fill="none" stroke="var(--sk-accent)" stroke-width="3.2" stroke-linecap="round" stroke-linejoin="round"/>
    <rect x="1113" y="749" width="334" height="34" rx="10" fill="none" stroke="var(--sk-accent)" stroke-width="3.5"/>
  </g>

  <g id="swing-middle-swing-left" transform="translate(640 464)">
    <g id="swing-middle-left-pivot-ring">
      <circle cx="0" cy="0" r="7" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="3"/>
      <circle cx="0" cy="0" r="2.5" fill="var(--sk-navy)"/>
    </g>
    <g id="swing-middle-left-chain-back"></g>
    <g id="swing-middle-left-child" transform="translate(0 225)">
      <path d="M-21 -3 L21 -3 L21 7 L-21 7 Z" rx="3" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="3.5" stroke-linejoin="round"/>
      <line x1="-18" y1="0" x2="18" y2="0" stroke="var(--sk-blue-mid)" stroke-width="2.5"/>
      <g id="swing-middle-left-body">
        <path d="M-12 -14 L2 -22 L10 -28" fill="none" stroke="var(--sk-blue-band)" stroke-width="8" stroke-linecap="round" stroke-linejoin="round"/>
        <path d="M-14 -6 L16 -6 C21 -6 22 2 16 2 L-14 2 Z" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="2.8" stroke-linejoin="round"/>
        <g id="swing-middle-left-legs" transform="translate(15 -2)">
          <path d="M2 0 L6 22" stroke="var(--sk-blue-deep)" stroke-width="9" stroke-linecap="round"/>
          <path d="M0 20 L18 20 C21 20 22 26 18 27 L-2 27 Z" fill="var(--sk-blue-deep)" stroke="var(--sk-navy)" stroke-width="2.2" stroke-linejoin="round"/>
          <path d="M-1 0 L2 23" stroke="var(--sk-blue-band)" stroke-width="10" stroke-linecap="round"/>
          <line x1="-5" y1="18" x2="6" y2="18" stroke="var(--sk-pale-strong)" stroke-width="2.5"/>
          <path d="M-4 21 L14 21 C18 21 20 24 20 27 C20 28 19 29 17 29 L-6 29 C-8 29 -8 23 -4 21 Z" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2.6" stroke-linejoin="round"/>
          <line x1="-6" y1="26.5" x2="19" y2="26.5" stroke="var(--sk-navy)" stroke-width="2.2"/>
          <line x1="6" y1="21" x2="9" y2="24" stroke="var(--sk-blue-line)" stroke-width="1.8" stroke-linecap="round"/>
          <line x1="10" y1="21" x2="13" y2="24" stroke="var(--sk-blue-line)" stroke-width="1.8" stroke-linecap="round"/>
        </g>
        <path d="M-14 -4 C-16 -18 -16 -32 -11 -41 C-4 -43 6 -41 8 -34 C10 -24 6 -12 2 -4 Z" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="3" stroke-linejoin="round"/>
        <path d="M-8 -41 L2 -41 L4 -35 L-10 -34 Z" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="2"/>
        <line x1="-3" y1="-34" x2="-4" y2="-8" stroke="var(--sk-navy)" stroke-width="2" stroke-linecap="round"/>
        <rect x="-8" y="-47" width="8" height="8" rx="3" fill="#f2f6fb" stroke="var(--sk-navy)" stroke-width="2.2"/>
        <g id="swing-middle-left-hair" transform="translate(-14 -59)">
          <path d="M0 0 C-9 -4 -20 0 -27 10 C-17 12 -6 10 1 4 Z" fill="var(--sk-navy)" stroke="var(--sk-navy)" stroke-width="1.5" stroke-linejoin="round"/>
          <circle cx="0" cy="2" r="3.4" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="1.8"/>
        </g>
        <path d="M-15 -56 C-15 -64 -9 -69 -1 -69 C7 -69 12 -63 12 -56 C12 -55 14 -53 13 -51 C12 -50 11 -50 11 -49 C10 -44 5 -43 -2 -43 C-10 -43 -15 -49 -15 -56 Z" fill="#f2f6fb" stroke="var(--sk-navy)" stroke-width="2.8" stroke-linejoin="round"/>
        <path d="M-16 -56 C-17 -66 -8 -72 2 -71 C9 -70 13 -65 13 -60 C7 -62 0 -63 -5 -60 C-8 -58 -10 -53 -11 -49 C-14 -50 -16 -53 -16 -56 Z" fill="var(--sk-navy)"/>
        <circle cx="-6" cy="-54" r="3" fill="#f2f6fb" stroke="var(--sk-navy)" stroke-width="1.8"/>
        <circle cx="5" cy="-56" r="1.9" fill="var(--sk-navy)"/>
        <path d="M4 -50 Q7 -48 10 -50" fill="none" stroke="var(--sk-navy)" stroke-width="1.8" stroke-linecap="round"/>
      </g>
    </g>
    <g id="swing-middle-left-chain-front"></g>
    <g id="swing-middle-left-hand-front" transform="translate(0 225)">
      <path d="M-5 -32 C-1 -26 4 -24 7 -27" fill="none" stroke="var(--sk-blue-mid)" stroke-width="9" stroke-linecap="round" stroke-linejoin="round"/>
      <path d="M-5 -32 C-1 -26 4 -24 7 -27" fill="none" stroke="var(--sk-navy)" stroke-width="2.5" stroke-linecap="round"/>
      <circle cx="5" cy="-27" r="4.6" fill="#f2f6fb" stroke="var(--sk-navy)" stroke-width="2.4"/>
    </g>
  </g>

  <g id="swing-middle-swing-right" transform="translate(1280 464)">
    <g id="swing-middle-right-pivot-ring">
      <circle cx="0" cy="0" r="7" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="3"/>
      <circle cx="0" cy="0" r="2.5" fill="var(--sk-navy)"/>
    </g>
    <g id="swing-middle-right-chain-back"></g>
    <g id="swing-middle-right-child" transform="translate(0 100)">
      <path d="M-19 -3 L19 -3 L19 6 L-19 6 Z" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="3.2" stroke-linejoin="round"/>
      <line x1="-16" y1="0" x2="16" y2="0" stroke="var(--sk-blue-mid)" stroke-width="2.2"/>
      <g id="swing-middle-right-body">
        <path d="M10 -12 L-2 -20 L-8 -26" fill="none" stroke="var(--sk-blue-band)" stroke-width="7.5" stroke-linecap="round" stroke-linejoin="round"/>
        <path d="M12 -6 L-15 -6 C-20 -6 -20 2 -14 2 L12 2 Z" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="2.6" stroke-linejoin="round"/>
        <g id="swing-middle-right-legs" transform="translate(-14 -2)">
          <path d="M-2 0 L-5 20" stroke="var(--sk-blue-deep)" stroke-width="8.5" stroke-linecap="round"/>
          <path d="M0 18 L-16 18 C-19 18 -20 24 -16 25 L2 25 Z" fill="var(--sk-blue-deep)" stroke="var(--sk-navy)" stroke-width="2" stroke-linejoin="round"/>
          <path d="M1 0 L-2 21" stroke="var(--sk-blue-band)" stroke-width="9.5" stroke-linecap="round"/>
          <line x1="-6" y1="16" x2="5" y2="16" stroke="var(--sk-pale-strong)" stroke-width="2.2"/>
          <path d="M4 19 L-12 19 C-16 19 -18 22 -18 25 C-18 26 -17 27 -15 27 L6 27 C8 27 8 21 4 19 Z" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2.5" stroke-linejoin="round"/>
          <line x1="6" y1="24.5" x2="-17" y2="24.5" stroke="var(--sk-navy)" stroke-width="2"/>
          <line x1="-6" y1="19" x2="-9" y2="22" stroke="var(--sk-blue-mid)" stroke-width="1.8" stroke-linecap="round"/>
        </g>
        <path d="M12 -4 C14 -16 14 -28 10 -37 C3 -39 -6 -37 -7 -30 C-9 -22 -5 -12 -1 -4 Z" fill="var(--sk-blue-deep)" stroke="var(--sk-navy)" stroke-width="2.8" stroke-linejoin="round"/>
        <line x1="-6" y1="-26" x2="12" y2="-26" stroke="var(--sk-pale)" stroke-width="3"/>
        <line x1="-5" y1="-19" x2="12" y2="-19" stroke="var(--sk-pale)" stroke-width="3"/>
        <rect x="0" y="-43" width="7" height="7" rx="3" fill="#f2f6fb" stroke="var(--sk-navy)" stroke-width="2"/>
        <g id="swing-middle-right-hair" transform="translate(13 -54)">
          <path d="M0 0 C8 -4 18 0 24 10 C15 12 6 10 -1 4 Z" fill="var(--sk-navy)" stroke="var(--sk-navy)" stroke-width="1.5" stroke-linejoin="round"/>
          <circle cx="0" cy="2" r="3" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="1.6"/>
        </g>
        <path d="M14 -51 C14 -59 8 -63 1 -63 C-6 -63 -11 -58 -11 -51 C-11 -50 -13 -48 -12 -46 C-11 -45 -10 -45 -10 -44 C-9 -40 -4 -39 2 -39 C9 -39 14 -45 14 -51 Z" fill="#f2f6fb" stroke="var(--sk-navy)" stroke-width="2.6" stroke-linejoin="round"/>
        <path d="M15 -51 C16 -60 7 -66 -2 -65 C-8 -64 -12 -59 -12 -55 C-6 -57 0 -58 5 -55 C8 -53 9 -49 10 -45 C13 -46 15 -48 15 -51 Z" fill="var(--sk-navy)"/>
        <circle cx="6" cy="-50" r="2.7" fill="#f2f6fb" stroke="var(--sk-navy)" stroke-width="1.7"/>
        <circle cx="-4" cy="-52" r="1.8" fill="var(--sk-navy)"/>
        <path d="M-3 -46 Q-6 -44 -9 -46" fill="none" stroke="var(--sk-navy)" stroke-width="1.7" stroke-linecap="round"/>
      </g>
    </g>
    <g id="swing-middle-right-chain-front"></g>
    <g id="swing-middle-right-hand-front" transform="translate(0 100)">
      <path d="M5 -28 C1 -23 -3 -21 -6 -24" fill="none" stroke="var(--sk-blue-deep)" stroke-width="8.5" stroke-linecap="round"/>
      <circle cx="-4" cy="-24" r="4.3" fill="#f2f6fb" stroke="var(--sk-navy)" stroke-width="2.2"/>
    </g>
  </g>

  <g id="swing-middle-counter-left">
    <rect x="476" y="752" width="328" height="28" rx="8" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="3.2"/>
    <rect x="476" y="752" width="14" height="28" rx="4" fill="var(--sk-blue-deep)" stroke="var(--sk-navy)" stroke-width="2.5"/>
    <rect x="790" y="752" width="14" height="28" rx="4" fill="var(--sk-blue-deep)" stroke="var(--sk-navy)" stroke-width="2.5"/>
    <line x1="490" y1="766" x2="790" y2="766" stroke="var(--sk-pale-border)" stroke-width="4" stroke-linecap="round"/>
    <line x1="640" y1="752" x2="640" y2="780" stroke="var(--sk-accent)" stroke-width="3.5"/>
    <rect id="swing-middle-left-tally-bar" x="642" y="775" width="0" height="4" rx="2" fill="var(--sk-accent)" opacity="0"/>
    <g id="swing-middle-left-beads"></g>
  </g>

  <g id="swing-middle-counter-right">
    <rect x="1116" y="752" width="328" height="28" rx="8" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="3.2"/>
    <rect x="1116" y="752" width="14" height="28" rx="4" fill="var(--sk-blue-deep)" stroke="var(--sk-navy)" stroke-width="2.5"/>
    <rect x="1430" y="752" width="14" height="28" rx="4" fill="var(--sk-blue-deep)" stroke="var(--sk-navy)" stroke-width="2.5"/>
    <line x1="1130" y1="766" x2="1430" y2="766" stroke="var(--sk-pale-border)" stroke-width="4" stroke-linecap="round"/>
    <line x1="1280" y1="752" x2="1280" y2="780" stroke="var(--sk-accent)" stroke-width="3.5"/>
    <rect id="swing-middle-right-tally-bar" x="1282" y="775" width="0" height="4" rx="2" fill="var(--sk-accent)" opacity="0"/>
    <g id="swing-middle-right-beads"></g>
  </g>

  <g id="swing-middle-brackets">
    <path d="M560 785 L560 795 L720 795 L720 785" fill="none" stroke="var(--sk-navy)" stroke-width="3.8" stroke-linecap="round" stroke-linejoin="round"/>
    <line x1="640" y1="795" x2="640" y2="804" stroke="var(--sk-navy)" stroke-width="3.5" stroke-linecap="round"/>
    <path d="M1200 785 L1200 795 L1360 795 L1360 785" fill="none" stroke="var(--sk-navy)" stroke-width="3.8" stroke-linecap="round" stroke-linejoin="round"/>
    <line x1="1280" y1="795" x2="1280" y2="804" stroke="var(--sk-navy)" stroke-width="3.5" stroke-linecap="round"/>
  </g>

  <g id="swing-middle-labels">
    <path d="M820 698 L754 714 L658 732" fill="none" stroke="var(--sk-accent)" stroke-width="3" stroke-linecap="round" stroke-linejoin="round"/>
    <polygon points="652,733 664,725 666,736" fill="var(--sk-accent)"/>
    <path d="M1100 698 L1166 714 L1262 732" fill="none" stroke="var(--sk-accent)" stroke-width="3" stroke-linecap="round" stroke-linejoin="round"/>
    <polygon points="1268,733 1254,736 1256,725" fill="var(--sk-accent)"/>
    <rect x="816" y="660" width="288" height="52" rx="12" fill="var(--sk-card)" stroke="var(--sk-pale-border)" stroke-width="2.5"/>
    <text x="960" y="698" text-anchor="middle" font-family="inherit" font-size="40" font-weight="650" fill="var(--sk-navy)">Centre stripe</text>
    <rect x="486" y="804" width="308" height="44" rx="12" fill="var(--sk-card)" stroke="var(--sk-pale-border)" stroke-width="2.5"/>
    <text x="640" y="840" text-anchor="middle" font-family="inherit" font-size="40" font-weight="650" fill="var(--sk-navy)">Matched reach</text>
    <rect x="1126" y="804" width="308" height="44" rx="12" fill="var(--sk-card)" stroke="var(--sk-pale-border)" stroke-width="2.5"/>
    <text x="1280" y="840" text-anchor="middle" font-family="inherit" font-size="40" font-weight="650" fill="var(--sk-navy)">Matched reach</text>
  </g>

  <g id="swing-middle-bushes-fg">
    <path d="M22 830 Q30 806 38 830 Q44 812 52 830" fill="none" stroke="var(--sk-blue-line)" stroke-width="2.5" stroke-linecap="round" stroke-linejoin="round"/>
    <path d="M1856 828 Q1864 806 1872 828 Q1878 810 1886 828" fill="none" stroke="var(--sk-blue-line)" stroke-width="2.5" stroke-linecap="round" stroke-linejoin="round"/>
  </g>
</svg>`;

JavaScript
FILE: scene.js
Scene.register('swing-middle', {
  _refs: null,
  _step: 1,
  _leftBeads: null,
  _rightBeads: null,
  _leftBeadFill: null,
  _rightBeadFill: null,
  _lastLeftX: null,
  _lastRightX: null,
  _lastStep2Op: -1,
  _lastLeftTallyW: -1,
  _lastRightTallyW: -1,

  // Exact physics parameters: period ratio = sqrt(L1 / L2) = sqrt(225 / 100) = 1.5
  _cfg: {
    L1: 225,
    L2: 100,
    reach: 80,
    pivotLeftX: 640,
    pivotRightX: 1280,
    pivotY: 464,
    T1: 3.6,
    T2: 2.4,
    beadCount: 10,
    beadSpacing: 13,
    beadEdgeOffset: 142,
    beadInnerOffset: 25,
    beadSlideDur: 0.22,
    beadHoldDur: 0.40,
    beadResetDur: 0.42,
    beadStagger: 0.015,
    maxTallyBarW: 146,
  },

  _ns: 'http://www.w3.org/2000/svg',

  _el(tag, attrs, parent) {
    const node = document.createElementNS(this._ns, tag);
    for (const k in attrs) {
      node.setAttribute(k, attrs[k]);
    }
    if (parent) parent.appendChild(node);
    return node;
  },

  _clear(node) {
    if (!node) return;
    while (node.firstChild) node.removeChild(node.firstChild);
  },

  _clamp(v, lo, hi) {
    return v < lo ? lo : v > hi ? hi : v;
  },

  _easeOutCubic(x) {
    const u = 1 - this._clamp(x, 0, 1);
    return 1 - u * u * u;
  },

  _easeInOutCubic(x) {
    const u = this._clamp(x, 0, 1);
    return u < 0.5 ? 4 * u * u * u : 1 - Math.pow(-2 * u + 2, 3) / 2;
  },

  _buildFencePosts(container) {
    this._clear(container);
    for (let x = 24; x < 1920; x += 96) {
      this._el('rect', {
        x: x - 6,
        y: 582,
        width: 12,
        height: 60,
        rx: 2,
        fill: 'var(--sk-pale-strong)',
        stroke: 'var(--sk-blue-line)',
        'stroke-width': '2.4',
      }, container);
      this._el('polygon', {
        points: `${x - 8},582 ${x},575 ${x + 8},582`,
        fill: 'var(--sk-card)',
        stroke: 'var(--sk-blue-line)',
        'stroke-width': '2',
        'stroke-linejoin': 'round',
      }, container);
      this._el('circle', {
        cx: x,
        cy: 597,
        r: 1.6,
        fill: 'var(--sk-blue-line)',
      }, container);
      this._el('circle', {
        cx: x,
        cy: 623,
        r: 1.6,
        fill: 'var(--sk-blue-line)',
      }, container);
    }
  },

  _buildSpokes(container, count) {
    this._clear(container);
    for (let i = 0; i < count; i++) {
      const ang = (i * Math.PI * 2) / count;
      const x2 = (Math.cos(ang) * 28).toFixed(1);
      const y2 = (Math.sin(ang) * 28).toFixed(1);
      this._el('line', {
        x1: 0,
        y1: 0,
        x2,
        y2,
        stroke: 'var(--sk-pale-border)',
        'stroke-width': '1.6',
      }, container);
    }
  },

  _buildChain(container, topX, botX, totalLen, strokeColor) {
    this._clear(container);
    const linkStep = 13.5;
    const count = Math.max(4, Math.floor((totalLen - 8) / linkStep));
    const dx = (botX - topX) / count;
    const dy = (totalLen - 6) / count;
    for (let i = 0; i < count; i++) {
      const cx = topX + dx * (i + 0.5);
      const cy = 4 + dy * (i + 0.5);
      if (i % 2 === 0) {
        this._el('rect', {
          x: (cx - 3.2).toFixed(1),
          y: (cy - 5.2).toFixed(1),
          width: 6.4,
          height: 10.4,
          rx: 3.1,
          fill: 'none',
          stroke: strokeColor,
          'stroke-width': '2.3',
        }, container);
      } else {
        this._el('line', {
          x1: cx.toFixed(1),
          y1: (cy - 5).toFixed(1),
          x2: cx.toFixed(1),
          y2: (cy + 5).toFixed(1),
          stroke: strokeColor,
          'stroke-width': '3',
          'stroke-linecap': 'round',
        }, container);
      }
    }
  },

  _buildBeads(container, centerX) {
    this._clear(container);
    const beads = [];
    const fills = [];
    const cfg = this._cfg;
    for (let i = 0; i < cfg.beadCount; i++) {
      const x = centerX - cfg.beadEdgeOffset + i * cfg.beadSpacing;
      const g = this._el('g', {
        transform: `translate(${x.toFixed(1)} 766)`,
      }, container);
      const body = this._el('rect', {
        x: -5.5,
        y: -9,
        width: 11,
        height: 18,
        rx: 5,
        fill: 'var(--sk-blue-mid)',
        stroke: 'var(--sk-navy)',
        'stroke-width': '2',
      }, g);
      this._el('line', {
        x1: -1.8,
        y1: -5,
        x2: -1.8,
        y2: 5,
        stroke: 'var(--sk-card)',
        'stroke-width': '1.6',
        'stroke-linecap': 'round',
        opacity: '0.65',
      }, g);
      beads.push({ group: g, body });
      fills.push('var(--sk-blue-mid)');
    }
    return { beads, fills };
  },

  _buildGrassTufts(container) {
    this._clear(container);
    const spots = [
      { x: 48, y: 654 }, { x: 146, y: 652 }, { x: 268, y: 650 },
      { x: 356, y: 682 }, { x: 960, y: 652 }, { x: 1584, y: 656 },
      { x: 1712, y: 650 }, { x: 1862, y: 654 }, { x: 1824, y: 742 },
      { x: 132, y: 814 }, { x: 288, y: 826 }, { x: 1648, y: 794 },
    ];
    for (let i = 0; i < spots.length; i++) {
      const s = spots[i];
      this._el('path', {
        d: `M${s.x - 8} ${s.y} Q${s.x - 10} ${s.y - 12} ${s.x - 13} ${s.y - 15} M${s.x} ${s.y} Q${s.x + 1} ${s.y - 14} ${s.x + 2} ${s.y - 18} M${s.x + 8} ${s.y} Q${s.x + 11} ${s.y - 11} ${s.x + 14} ${s.y - 14}`,
        fill: 'none',
        stroke: 'var(--sk-blue-line)',
        'stroke-width': '2.2',
        'stroke-linecap': 'round',
      }, container);
    }
  },

  _buildChalkAndSand(chalkNode, sandNode) {
    this._clear(chalkNode);
    const chalkPts = [
      [629, 722], [651, 728], [631, 741], [652, 747], [634, 750], [648, 721],
      [1269, 723], [1291, 727], [1272, 742], [1290, 749], [1270, 749], [1288, 721],
    ];
    for (let i = 0; i < chalkPts.length; i++) {
      this._el('circle', {
        cx: chalkPts[i][0],
        cy: chalkPts[i][1],
        r: i % 2 === 0 ? 1.8 : 1.4,
        fill: 'var(--sk-accent)',
        opacity: '0.65',
      }, chalkNode);
    }

    this._clear(sandNode);
    const pebbles = [
      [118, 744], [134, 738], [156, 748], [218, 740], [236, 750],
      [278, 748], [312, 740], [328, 749], [198, 728], [262, 724],
    ];
    for (let i = 0; i < pebbles.length; i++) {
      this._el('circle', {
        cx: pebbles[i][0],
        cy: pebbles[i][1],
        r: i % 3 === 0 ? 2.2 : 1.6,
        fill: 'var(--sk-pale-border)',
      }, sandNode);
    }
  },

  setup(api) {
    const q = (id) => api.slide.querySelector(`#swing-middle-${id}`);
    this._refs = {
      cloud1: q('cloud-1'),
      cloud2: q('cloud-2'),
      cloud3: q('cloud-3'),
      canopyL1: q('canopy-l1'),
      canopyL2: q('canopy-l2'),
      canopyR1: q('canopy-r1'),
      canopyR2: q('canopy-r2'),
      birdBody: q('bird-body'),
      swingLeft: q('swing-left'),
      leftHair: q('left-hair'),
      leftLegs: q('left-legs'),
      leftBody: q('left-body'),
      leftHandFront: q('left-hand-front'),
      shadowLeft: q('shadow-left'),
      leftRipple: q('left-ripple'),
      leftRipple2: q('left-ripple2'),
      leftTallyBar: q('left-tally-bar'),
      swingRight: q('swing-right'),
      rightHair: q('right-hair'),
      rightLegs: q('right-legs'),
      rightBody: q('right-body'),
      rightHandFront: q('right-hand-front'),
      shadowRight: q('shadow-right'),
      rightRipple: q('right-ripple'),
      rightRipple2: q('right-ripple2'),
      rightTallyBar: q('right-tally-bar'),
      step2Fx: q('step2-fx'),
    };

    this._buildFencePosts(q('fence-posts'));
    this._buildSpokes(q('bike-spokes-r'), 12);
    this._buildSpokes(q('bike-spokes-f'), 12);
    this._buildChain(q('left-chain-back'), -3, -10, this._cfg.L1, 'var(--sk-blue-line)');
    this._buildChain(q('left-chain-front'), 3, 5, this._cfg.L1 - 24, 'var(--sk-navy)');
    this._buildChain(q('right-chain-back'), 3, 10, this._cfg.L2, 'var(--sk-blue-line)');
    this._buildChain(q('right-chain-front'), -3, -4, this._cfg.L2 - 22, 'var(--sk-navy)');
    this._buildGrassTufts(q('grass-tufts'));
    this._buildChalkAndSand(q('chalk-stipples'), q('sand-pebbles'));

    const leftBuilt = this._buildBeads(q('left-beads'), this._cfg.pivotLeftX);
    this._leftBeads = leftBuilt.beads;
    this._leftBeadFill = leftBuilt.fills;
    this._lastLeftX = this._leftBeads.map((_, i) => this._cfg.pivotLeftX - this._cfg.beadEdgeOffset + i * this._cfg.beadSpacing);

    const rightBuilt = this._buildBeads(q('right-beads'), this._cfg.pivotRightX);
    this._rightBeads = rightBuilt.beads;
    this._rightBeadFill = rightBuilt.fills;
    this._lastRightX = this._rightBeads.map((_, i) => this._cfg.pivotRightX - this._cfg.beadEdgeOffset + i * this._cfg.beadSpacing);

    this._lastStep2Op = -1;
    this._lastLeftTallyW = -1;
    this._lastRightTallyW = -1;
    this._step = 1;
    this._refs.step2Fx.setAttribute('opacity', '0');
    this._refs.leftTallyBar.setAttribute('opacity', '0');
    this._refs.rightTallyBar.setAttribute('opacity', '0');
  },

  step(n, api) {
    this._step = n >= 2 ? 2 : 1;
    if (this._step === 1 && this._refs) {
      this._refs.step2Fx.setAttribute('opacity', '0');
      this._refs.leftTallyBar.setAttribute('opacity', '0');
      this._refs.rightTallyBar.setAttribute('opacity', '0');
      this._lastStep2Op = 0;
    }
  },

  // Compute bead progress (0 = left side waiting, 1 = right side crossed) as a pure function of t
  _updateBeadCounter(beads, fills, lastX, centerX, tSafe, period, tallyBar, lastTallyKey, step2Op) {
    const cfg = this._cfg;
    const halfPeriod = period / 2;
    const u = (2 * tSafe) / period + 0.5;
    const totalPasses = Math.floor(u);
    const timeSincePass = (u - totalPasses) * halfPeriod;
    const N = cfg.beadCount;
    let rightSum = 0;

    for (let i = 0; i < N; i++) {
      // Beads move from right-most waiting slot (i = 9) first, stacking at right wall (slot 9)
      const rank = N - 1 - i; // 0 = first to cross, 9 = last (10th) to cross
      const xWait = centerX - cfg.beadEdgeOffset + i * cfg.beadSpacing;
      const xCross = centerX + cfg.beadEdgeOffset - rank * cfg.beadSpacing;
      let p = 0;

      if (totalPasses >= 1) {
        const mod = ((totalPasses - 1) % N) + 1; // 1..10
        if (mod < N) {
          if (rank < mod - 1) {
            p = 1;
          } else if (rank === mod - 1) {
            p = this._easeOutCubic(timeSincePass / cfg.beadSlideDur);
          } else {
            p = 0;
          }
        } else {
          // 10th bead crosses, holds briefly showing all 10, then all 10 sweep smoothly back left
          if (timeSincePass < cfg.beadSlideDur) {
            p = rank < N - 1 ? 1 : this._easeOutCubic(timeSincePass / cfg.beadSlideDur);
          } else if (timeSincePass < cfg.beadSlideDur + cfg.beadHoldDur) {
            p = 1;
          } else {
            const resetStart = cfg.beadSlideDur + cfg.beadHoldDur + (N - 1 - rank) * cfg.beadStagger;
            const rt = (timeSincePass - resetStart) / cfg.beadResetDur;
            p = 1 - this._easeInOutCubic(rt);
          }
        }
      }

      rightSum += p;
      const x = xWait + (xCross - xWait) * p;
      if (Math.abs(x - lastX[i]) > 0.08) {
        beads[i].group.setAttribute('transform', `translate(${x.toFixed(1)} 766)`);
        lastX[i] = x;
      }

      const wantFill = p > 0.42 ? 'var(--sk-accent)' : 'var(--sk-blue-mid)';
      if (fills[i] !== wantFill) {
        beads[i].body.setAttribute('fill', wantFill);
        fills[i] = wantFill;
      }
    }

    const barW = (rightSum / N) * cfg.maxTallyBarW;
    if (step2Op > 0.005) {
      if (Math.abs(barW - this[lastTallyKey]) > 0.3) {
        tallyBar.setAttribute('width', barW.toFixed(1));
        this[lastTallyKey] = barW;
      }
      tallyBar.setAttribute('opacity', step2Op.toFixed(3));
    } else if (this[lastTallyKey] !== 0) {
      tallyBar.setAttribute('opacity', '0');
      this[lastTallyKey] = 0;
    }

    return { totalPasses, timeSincePass };
  },

  _updateRipple(ring, soft, timeSincePass, totalPasses, baseRx, baseRy) {
    if (totalPasses < 1 || timeSincePass > 0.46) {
      ring.setAttribute('opacity', '0');
      soft.setAttribute('opacity', '0');
      return;
    }
    const p = this._easeOutCubic(timeSincePass / 0.46);
    const fade = (1 - p) * 0.9;
    ring.setAttribute('rx', (baseRx + p * 34).toFixed(1));
    ring.setAttribute('ry', (baseRy + p * 11).toFixed(1));
    ring.setAttribute('opacity', fade.toFixed(3));
    soft.setAttribute('rx', (baseRx * 0.8 + p * 22).toFixed(1));
    soft.setAttribute('ry', (baseRy * 0.8 + p * 8).toFixed(1));
    soft.setAttribute('opacity', ((1 - p) * 0.72).toFixed(3));
  },

  draw(api, t) {
    const r = this._refs;
    if (!r) return;
    const cfg = this._cfg;
    const tSafe = Math.max(0, t || 0);

    // Smooth Step 2 fade without restarting motion
    let step2Op = 0;
    if (this._step >= 2) {
      const started = typeof api.stepStarted === 'number' ? api.stepStarted : 0;
      step2Op = this._easeOutCubic((tSafe - started) / 0.42);
    }
    if (Math.abs(step2Op - this._lastStep2Op) > 0.004) {
      r.step2Fx.setAttribute('opacity', step2Op.toFixed(3));
      this._lastStep2Op = step2Op;
    }

    // 1. Main motion: both pendulums released simultaneously from matched reach (+80 px)
    const w1 = (2 * Math.PI) / cfg.T1;
    const w2 = (2 * Math.PI) / cfg.T2;
    const x1 = cfg.reach * Math.cos(w1 * tSafe);
    const x2 = cfg.reach * Math.cos(w2 * tSafe);
    const v1 = -Math.sin(w1 * tSafe); // normalized velocity [-1..1]
    const v2 = -Math.sin(w2 * tSafe);

    const deg1 = -(Math.asin(x1 / cfg.L1) * 180) / Math.PI;
    const deg2 = -(Math.asin(x2 / cfg.L2) * 180) / Math.PI;
    r.swingLeft.setAttribute('transform', `translate(${cfg.pivotLeftX} ${cfg.pivotY}) rotate(${deg1.toFixed(2)})`);
    r.swingRight.setAttribute('transform', `translate(${cfg.pivotRightX} ${cfg.pivotY}) rotate(${deg2.toFixed(2)})`);

    // 2. Consequence: hair trailing, legs kicking/lagging, subtle breathing
    const breath1 = Math.sin(tSafe * 1.9) * 0.6;
    const breath2 = Math.sin(tSafe * 2.3 + 1.1) * 0.6;
    const leftHairDeg = -v1 * 18 + Math.sin(tSafe * 3.1) * 2.5;
    const rightHairDeg = -v2 * 22 + Math.sin(tSafe * 3.7 + 0.8) * 3;
    const leftLegDeg = -v1 * 17 - 4;
    const rightLegDeg = -v2 * 20 + 4;

    r.leftHair.setAttribute('transform', `translate(-14 -59) rotate(${leftHairDeg.toFixed(1)})`);
    r.leftLegs.setAttribute('transform', `translate(15 -2) rotate(${leftLegDeg.toFixed(1)})`);
    r.leftBody.setAttribute('transform', `translate(0 ${breath1.toFixed(2)})`);

    r.rightHair.setAttribute('transform', `translate(13 -54) rotate(${rightHairDeg.toFixed(1)})`);
    r.rightLegs.setAttribute('transform', `translate(-14 -2) rotate(${rightLegDeg.toFixed(1)})`);
    r.rightBody.setAttribute('transform', `translate(0 ${breath2.toFixed(2)})`);

    // Ground shadows follow seat x and shrink/fade as seats rise above ground
    const rise1 = cfg.L1 - Math.sqrt(Math.max(0, cfg.L1 * cfg.L1 - x1 * x1));
    const rise2 = cfg.L2 - Math.sqrt(Math.max(0, cfg.L2 * cfg.L2 - x2 * x2));
    r.shadowLeft.setAttribute('cx', (cfg.pivotLeftX + x1).toFixed(1));
    r.shadowLeft.setAttribute('rx', (44 - rise1 * 0.45).toFixed(1));
    r.shadowLeft.setAttribute('opacity', this._clamp(0.56 - rise1 * 0.008, 0.25, 0.56).toFixed(3));

    r.shadowRight.setAttribute('cx', (cfg.pivotRightX + x2).toFixed(1));
    r.shadowRight.setAttribute('rx', (34 - rise2 * 0.22).toFixed(1));
    r.shadowRight.setAttribute('opacity', this._clamp(0.38 - rise2 * 0.004, 0.16, 0.38).toFixed(3));

    // Bead counters + crossing chalk ripples
    const leftState = this._updateBeadCounter(
      this._leftBeads, this._leftBeadFill, this._lastLeftX,
      cfg.pivotLeftX, tSafe, cfg.T1, r.leftTallyBar, '_lastLeftTallyW', step2Op
    );
    const rightState = this._updateBeadCounter(
      this._rightBeads, this._rightBeadFill, this._lastRightX,
      cfg.pivotRightX, tSafe, cfg.T2, r.rightTallyBar, '_lastRightTallyW', step2Op
    );

    this._updateRipple(r.leftRipple, r.leftRipple2, leftState.timeSincePass, leftState.totalPasses, 16, 7);
    this._updateRipple(r.rightRipple, r.rightRipple2, rightState.timeSincePass, rightState.totalPasses, 16, 7);

    // 3. Quiet independent rhythms: clouds, tree canopies, perched bird
    const c1x = 210 + Math.sin(tSafe * 0.09) * 28;
    const c2x = 920 + Math.sin(tSafe * 0.07 + 1.5) * 34;
    const c3x = 1680 + Math.sin(tSafe * 0.08 + 3.0) * 26;
    r.cloud1.setAttribute('transform', `translate(${c1x.toFixed(1)} 388)`);
    r.cloud2.setAttribute('transform', `translate(${c2x.toFixed(1)} 402)`);
    r.cloud3.setAttribute('transform', `translate(${c3x.toFixed(1)} 412)`);

    r.canopyL1.setAttribute('transform', `rotate(${(Math.sin(tSafe * 0.9) * 1.1).toFixed(2)} 66 530)`);
    r.canopyL2.setAttribute('transform', `rotate(${(Math.sin(tSafe * 1.15 + 1.2) * 1.3).toFixed(2)} 248 548)`);
    r.canopyR1.setAttribute('transform', `rotate(${(Math.sin(tSafe * 1.05 + 2.1) * 1.2).toFixed(2)} 1622 552)`);
    r.canopyR2.setAttribute('transform', `rotate(${(Math.sin(tSafe * 0.82 + 0.6) * 1.0).toFixed(2)} 1826 530)`);

    // Bird bobs gently every few seconds
    const birdCycle = Math.sin(tSafe * 1.7);
    const birdTilt = birdCycle > 0.72 ? (birdCycle - 0.72) * 18 : 0;
    const birdHop = birdCycle > 0.82 ? -(birdCycle - 0.82) * 14 : 0;
    r.birdBody.setAttribute('transform', `translate(0 ${birdHop.toFixed(2)}) rotate(${birdTilt.toFixed(1)} 0 4)`);
  },

  dispose() {
    this._refs = null;
    this._leftBeads = null;
    this._rightBeads = null;
    this._leftBeadFill = null;
    this._rightBeadFill = null;
    this._lastLeftX = null;
    this._lastRightX = null;
  },
});

JSON