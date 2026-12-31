FILE: scene.svg.js

JavaScript
const ART = `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 236 1920 628" role="img" aria-label="Coastal windsock schematic with 1 minute averaging clock and fixed 64 knots threshold board">
  <defs>
    <clipPath id="why-centre-clip-scene">
      <rect x="0" y="236" width="1920" height="628"/>
    </clipPath>
    <clipPath id="why-centre-clip-clock">
      <circle cx="1176" cy="376" r="85"/>
    </clipPath>
    <clipPath id="why-centre-clip-sea">
      <rect x="0" y="736" width="1920" height="128"/>
    </clipPath>
    <clipPath id="why-centre-clip-ribbons-sock">
      <rect x="1298" y="290" width="622" height="256"/>
    </clipPath>
    <g id="why-centre-bolt">
      <circle r="5" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="2"/>
      <circle r="1.8" fill="var(--sk-navy)"/>
    </g>
    <g id="why-centre-rivet">
      <circle r="3" fill="var(--sk-pale-border)" stroke="var(--sk-navy)" stroke-width="1.5"/>
    </g>
    <g id="why-centre-coconut">
      <circle r="6.5" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="2"/>
      <circle cx="-2" cy="-2" r="1.8" fill="var(--sk-pale-border)"/>
    </g>
  </defs>

  <g id="why-centre-bg">
    <rect x="0" y="236" width="1920" height="628" fill="#f2f6fb"/>
  </g>

  <g id="why-centre-clouds" clip-path="url(#why-centre-clip-scene)">
    <g id="why-centre-cloud-1" transform="translate(0 0)">
      <path d="M1268 278 H1398 C1408 278 1412 268 1404 261 C1398 256 1388 257 1381 259 C1376 248 1358 242 1344 248 C1333 241 1312 246 1306 258 C1292 254 1272 260 1268 278 Z" fill="var(--sk-card)" stroke="var(--sk-pale-border)" stroke-width="2.5" stroke-linejoin="round"/>
      <path d="M1284 274 H1388" fill="none" stroke="var(--sk-pale-strong)" stroke-width="4" stroke-linecap="round"/>
    </g>
    <g id="why-centre-cloud-2" transform="translate(0 0)">
      <path d="M1446 296 H1552 C1560 296 1564 287 1557 281 C1551 276 1543 277 1538 280 C1533 270 1517 265 1506 271 C1496 266 1479 270 1475 281 C1463 278 1448 283 1446 296 Z" fill="var(--sk-pale)" stroke="var(--sk-pale-border)" stroke-width="2.2" stroke-linejoin="round"/>
      <line x1="1462" y1="292" x2="1542" y2="292" stroke="var(--sk-card)" stroke-width="3" stroke-linecap="round"/>
    </g>
    <g id="why-centre-cloud-3" transform="translate(0 0)">
      <path d="M1800 326 H1906 C1914 326 1918 318 1911 312 C1906 308 1898 308 1893 311 C1888 302 1872 298 1861 304 C1851 299 1835 303 1831 313 C1818 311 1803 315 1800 326 Z" fill="var(--sk-card)" stroke="var(--sk-pale-border)" stroke-width="2.2" stroke-linejoin="round"/>
      <line x1="1814" y1="322" x2="1896" y2="322" stroke="var(--sk-pale-strong)" stroke-width="3" stroke-linecap="round"/>
    </g>
    <g id="why-centre-cloud-4" transform="translate(0 0)">
      <path d="M-24 720 H88 C95 720 98 712 91 707 C85 702 76 704 71 706 C66 697 50 694 39 700 C29 694 12 699 8 708 C-6 705 -20 710 -24 720 Z" fill="var(--sk-pale)" stroke="var(--sk-pale-border)" stroke-width="2" stroke-linejoin="round"/>
    </g>
  </g>

  <g id="why-centre-distant-coast">
    <path d="M-10 748 Q48 726 112 732 Q185 718 265 734 Q338 724 415 742 L462 748 Z" fill="var(--sk-pale-strong)" stroke="var(--sk-pale-border)" stroke-width="2.2" stroke-linejoin="round"/>
    <path d="M112 732 Q168 730 220 748" fill="none" stroke="var(--sk-pale-border)" stroke-width="2"/>
    <path d="M1505 748 Q1568 722 1646 728 Q1732 708 1824 720 Q1882 710 1930 726 L1930 748 Z" fill="var(--sk-pale-strong)" stroke="var(--sk-pale-border)" stroke-width="2.2" stroke-linejoin="round"/>
    <path d="M1646 728 Q1700 726 1742 746 M1824 720 Q1864 722 1900 744" fill="none" stroke="var(--sk-pale-border)" stroke-width="2"/>
  </g>

  <g id="why-centre-sea-far" clip-path="url(#why-centre-clip-sea)">
    <path id="why-centre-wave-far" d="M-180 746 Q-120 738 -60 746 T60 746 T180 746 T300 746 T420 746 T540 746 T660 746 T780 746 T900 746 T1020 746 T1140 746 T1260 746 T1380 746 T1500 746 T1620 746 T1740 746 T1860 746 T1980 746 T2100 746 V864 H-180 Z" fill="var(--sk-pale-strong)" stroke="var(--sk-blue-line)" stroke-width="3" stroke-linejoin="round"/>
  </g>

  <g id="why-centre-sea-mid" clip-path="url(#why-centre-clip-sea)">
    <path id="why-centre-wave-mid" d="M-180 766 Q-130 755 -70 764 Q-10 773 50 762 Q110 752 170 764 Q230 773 290 762 Q350 752 410 764 Q470 773 530 762 Q590 752 650 764 Q710 773 770 762 Q830 752 890 764 Q950 773 1010 762 Q1070 752 1130 764 Q1190 773 1250 762 Q1310 752 1370 764 Q1430 773 1490 762 Q1550 752 1610 764 Q1670 773 1730 762 Q1790 752 1850 764 Q1910 773 1970 762 Q2030 752 2090 764 V864 H-180 Z" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="3.5" stroke-linejoin="round"/>
    <g id="why-centre-whitecaps-mid">
      <path d="M118 762 Q146 752 174 756 Q160 761 136 764 Z" fill="var(--sk-card)"/>
      <path d="M446 760 Q478 750 506 754 Q492 759 466 763 Z" fill="var(--sk-card)"/>
      <path d="M774 762 Q808 751 838 756 Q822 761 794 764 Z" fill="var(--sk-card)"/>
      <path d="M912 760 Q940 751 966 755 Q950 760 926 763 Z" fill="var(--sk-card)"/>
      <path d="M1518 761 Q1546 751 1574 756 Q1558 761 1534 763 Z" fill="var(--sk-card)"/>
    </g>
  </g>

  <g id="why-centre-ribbons-coast" clip-path="url(#why-centre-clip-scene)">
    <path id="why-centre-ribbon-c1" d="M-260 706 Q-80 698 100 706 T460 706 T820 706 T1180 706 T1540 706 T1900 706 T2260 706" fill="none" stroke="var(--sk-pale-border)" stroke-width="3.5" stroke-linecap="round" stroke-dasharray="210 310"/>
    <path id="why-centre-ribbon-c2" d="M-260 722 Q-110 714 40 722 T340 722 T640 722 T940 722 T1240 722 T1540 722 T1840 722 T2140 722" fill="none" stroke="var(--sk-blue-line)" stroke-width="3.5" stroke-linecap="round" stroke-dasharray="250 380"/>
    <path id="why-centre-ribbon-c3" d="M-260 738 Q-120 732 20 738 T300 738 T580 738 T860 738 T1140 738 T1420 738 T1700 738 T1980 738 T2260 738" fill="none" stroke="var(--sk-pale-border)" stroke-width="3" stroke-linecap="round" stroke-dasharray="170 290"/>
    <path id="why-centre-ribbon-c4" d="M-260 754 Q-60 747 140 754 T540 754 T940 754 T1340 754 T1740 754 T2140 754" fill="none" stroke="var(--sk-blue-line)" stroke-width="2.8" stroke-linecap="round" stroke-dasharray="140 340"/>
  </g>

  <g id="why-centre-sea-front" clip-path="url(#why-centre-clip-sea)">
    <path id="why-centre-wave-front" d="M-180 792 Q-120 780 -60 790 Q0 801 60 789 Q120 778 180 790 Q240 801 300 789 Q360 778 420 790 Q480 801 540 789 Q600 778 660 790 Q720 801 780 789 Q840 778 900 790 Q960 801 1020 789 Q1080 778 1140 790 Q1200 801 1260 789 Q1320 778 1380 790 Q1440 801 1500 789 Q1560 778 1620 790 Q1680 801 1740 789 Q1800 778 1860 790 Q1920 801 1980 789 Q2040 778 2100 790 V864 H-180 Z" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="4" stroke-linejoin="round"/>
    <path id="why-centre-wave-swell-1" d="M18 824 Q96 814 176 822 M392 818 Q480 808 564 818 M846 820 Q926 809 998 818" fill="none" stroke="var(--sk-blue-line)" stroke-width="3.2" stroke-linecap="round"/>
    <path id="why-centre-wave-swell-2" d="M418 844 Q492 835 556 844 M858 846 Q924 836 984 845" fill="none" stroke="var(--sk-blue-deep)" stroke-width="3.2" stroke-linecap="round"/>
    <g id="why-centre-whitecaps-front">
      <path d="M362 790 Q398 776 436 781 Q418 789 384 792 Z" fill="var(--sk-card)"/>
      <path d="M482 793 Q514 781 548 786 Q532 793 502 796 Z" fill="var(--sk-card)"/>
      <path d="M876 791 Q914 777 952 782 Q934 789 898 793 Z" fill="var(--sk-card)"/>
      <path d="M1820 792 Q1858 778 1894 783 Q1876 790 1842 794 Z" fill="var(--sk-card)"/>
    </g>
    <path id="why-centre-foam-spray-1" d="M428 776 L456 772 M450 783 L472 781" fill="none" stroke="var(--sk-card)" stroke-width="2.6" stroke-linecap="round"/>
    <path id="why-centre-foam-spray-2" d="M928 777 L958 772 M948 785 L970 782" fill="none" stroke="var(--sk-card)" stroke-width="2.6" stroke-linecap="round"/>
  </g>

  <g id="why-centre-left-spit">
    <path d="M-10 818 Q45 798 118 806 Q198 814 268 806 Q348 798 408 824 Q430 834 438 864 H-10 Z" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="4" stroke-linejoin="round"/>
    <path d="M-10 836 Q72 824 152 832 Q256 840 348 828 Q402 822 436 864 H-10 Z" fill="var(--sk-pale-strong)"/>
    <path d="M22 824 Q94 812 178 820 M246 822 Q324 812 378 828" fill="none" stroke="var(--sk-pale-border)" stroke-width="2.5" stroke-linecap="round"/>
    <ellipse cx="110" cy="836" rx="44" ry="8" fill="var(--sk-pale-border)" opacity="0.45"/>
    <ellipse cx="288" cy="840" rx="34" ry="7" fill="var(--sk-pale-border)" opacity="0.45"/>
    <path d="M18 846 Q38 832 62 836 Q78 842 84 854 H14 Z" fill="var(--sk-pale-strong)" stroke="var(--sk-blue-line)" stroke-width="2.8" stroke-linejoin="round"/>
    <path d="M326 848 Q344 834 368 838 Q382 842 386 854 H322 Z" fill="var(--sk-card)" stroke="var(--sk-blue-line)" stroke-width="2.5" stroke-linejoin="round"/>
    <circle cx="204" cy="844" r="5" fill="var(--sk-pale-border)"/>
    <circle cx="222" cy="849" r="3.5" fill="var(--sk-blue-line)"/>
  </g>

  <g id="why-centre-mid-islet">
    <path d="M532 864 Q544 824 584 810 Q646 792 716 802 Q776 808 822 824 Q852 836 868 864 Z" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="4" stroke-linejoin="round"/>
    <path d="M686 802 Q754 810 818 830 Q844 840 864 864 H682 Q694 832 686 802 Z" fill="var(--sk-pale-strong)"/>
    <path d="M578 822 Q646 812 712 818 M724 828 Q786 826 826 842" fill="none" stroke="var(--sk-pale-border)" stroke-width="2.5" stroke-linecap="round"/>
    <ellipse cx="604" cy="828" rx="34" ry="7" fill="var(--sk-pale-border)" opacity="0.45"/>
    <ellipse cx="702" cy="832" rx="28" ry="6" fill="var(--sk-pale-border)" opacity="0.45"/>
    <path d="M556 848 Q574 832 598 836 Q614 840 618 854 H552 Z" fill="var(--sk-pale-strong)" stroke="var(--sk-blue-line)" stroke-width="2.8" stroke-linejoin="round"/>
    <path d="M776 850 Q794 836 818 840 Q830 844 834 856 H772 Z" fill="var(--sk-pale-border)" stroke="var(--sk-blue-line)" stroke-width="2.5" stroke-linejoin="round"/>
    <path d="M540 854 Q635 846 730 854 Q800 858 860 854" fill="none" stroke="var(--sk-card)" stroke-width="3" stroke-linecap="round"/>
  </g>

  <g id="why-centre-palm-1">
    <g id="why-centre-palm-1-trunk" transform="translate(110 832) rotate(0)">
      <path d="M-11 0 C-2 -52 54 -84 146 -80 L150 -69 C64 -70 20 -42 13 0 Z" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="3.5" stroke-linejoin="round"/>
      <path d="M-7 -12 L14 -14 M3 -28 L22 -27 M18 -43 L34 -39 M38 -56 L51 -49 M62 -66 L72 -57 M89 -74 L96 -63 M116 -78 L120 -67" fill="none" stroke="var(--sk-blue-line)" stroke-width="2.2" stroke-linecap="round"/>
      <g id="why-centre-palm-1-crown" transform="translate(148 -74) rotate(0)">
        <use href="#why-centre-coconut" x="-4" y="6"/>
        <use href="#why-centre-coconut" x="8" y="8"/>
        <use href="#why-centre-coconut" x="2" y="15"/>
        <path d="M0 0 C22 -26 66 -38 118 -26 L104 -18 L92 -23 L82 -14 L69 -19 L58 -10 L46 -15 L34 -5 L20 -10 Z" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="2.6" stroke-linejoin="round"/>
        <path d="M0 0 C32 -14 82 -16 140 0 L124 6 L112 -2 L99 6 L86 -2 L72 6 L58 -2 L44 6 L28 -1 Z" fill="var(--sk-blue-line)" stroke="var(--sk-navy)" stroke-width="2.8" stroke-linejoin="round"/>
        <path d="M0 0 C30 2 76 14 132 34 L116 32 L106 23 L94 28 L83 18 L70 22 L57 12 L43 16 L28 6 Z" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="2.6" stroke-linejoin="round"/>
        <path d="M0 0 C22 14 58 34 102 58 L88 53 L80 43 L68 46 L59 35 L47 37 L37 25 L24 27 L14 13 Z" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="2.5" stroke-linejoin="round"/>
        <path d="M0 0 C-10 -24 22 -42 64 -38 L52 -30 L42 -34 L34 -24 L23 -27 L14 -16 Z" fill="var(--sk-blue-line)" stroke="var(--sk-navy)" stroke-width="2.4" stroke-linejoin="round"/>
        <path d="M0 0 C-18 8 -46 14 -72 28 L-58 28 L-49 20 L-38 22 L-28 13 L-16 14 Z" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="2.4" stroke-linejoin="round"/>
        <path d="M0 0 C38 -12 88 -12 134 0 M0 0 C30 4 72 16 124 31" fill="none" stroke="var(--sk-pale-strong)" stroke-width="1.8" stroke-linecap="round"/>
        <circle cx="0" cy="0" r="6" fill="var(--sk-blue-deep)"/>
      </g>
    </g>
  </g>

  <g id="why-centre-palm-2">
    <g id="why-centre-palm-2-trunk" transform="translate(284 836) rotate(0)">
      <path d="M-9 0 C-2 -38 42 -60 112 -58 L116 -49 C50 -50 18 -30 11 0 Z" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="3.2" stroke-linejoin="round"/>
      <path d="M-5 -11 L11 -12 M6 -24 L20 -22 M23 -36 L34 -31 M44 -46 L53 -39 M68 -53 L74 -45 M90 -56 L94 -47" fill="none" stroke="var(--sk-blue-line)" stroke-width="2" stroke-linecap="round"/>
      <g id="why-centre-palm-2-crown" transform="translate(114 -54) rotate(0)">
        <use href="#why-centre-coconut" x="-2" y="5" transform="scale(0.85)"/>
        <use href="#why-centre-coconut" x="8" y="6" transform="scale(0.85)"/>
        <path d="M0 0 C18 -20 56 -28 96 -16 L84 -11 L73 -15 L63 -8 L52 -12 L41 -4 L28 -8 Z" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="2.4" stroke-linejoin="round"/>
        <path d="M0 0 C26 -8 66 -8 110 8 L96 11 L85 4 L74 10 L62 3 L49 9 L36 2 L22 6 Z" fill="var(--sk-blue-line)" stroke="var(--sk-navy)" stroke-width="2.5" stroke-linejoin="round"/>
        <path d="M0 0 C24 8 56 22 96 40 L83 37 L74 28 L63 31 L52 21 L40 24 L28 13 L15 15 Z" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="2.4" stroke-linejoin="round"/>
        <path d="M0 0 C-10 -16 14 -32 48 -28 L39 -22 L29 -24 L21 -16 L12 -18 Z" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="2.2" stroke-linejoin="round"/>
        <path d="M0 0 C-14 6 -36 12 -56 22 L-45 21 L-37 14 L-26 16 L-17 8 Z" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="2.2" stroke-linejoin="round"/>
      </g>
    </g>
  </g>

  <g id="why-centre-palm-3">
    <g id="why-centre-palm-3-trunk" transform="translate(600 824) rotate(0)">
      <path d="M-10 0 C0 -46 46 -72 126 -70 L130 -60 C56 -61 18 -38 12 0 Z" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="3.4" stroke-linejoin="round"/>
      <path d="M-6 -11 L12 -13 M3 -25 L19 -24 M18 -39 L31 -34 M38 -51 L49 -44 M62 -61 L70 -52 M88 -66 L93 -56 M108 -69 L111 -59" fill="none" stroke="var(--sk-blue-line)" stroke-width="2" stroke-linecap="round"/>
      <g id="why-centre-palm-3-crown" transform="translate(128 -65) rotate(0)">
        <use href="#why-centre-coconut" x="-3" y="6" transform="scale(0.9)"/>
        <use href="#why-centre-coconut" x="8" y="8" transform="scale(0.9)"/>
        <path d="M0 0 C20 -24 62 -32 108 -20 L95 -13 L84 -18 L73 -10 L61 -15 L49 -7 L36 -11 L22 -4 Z" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="2.5" stroke-linejoin="round"/>
        <path d="M0 0 C30 -10 76 -10 128 6 L112 10 L101 2 L88 9 L76 1 L62 8 L48 0 L34 6 L19 -1 Z" fill="var(--sk-blue-line)" stroke="var(--sk-navy)" stroke-width="2.6" stroke-linejoin="round"/>
        <path d="M0 0 C26 6 66 20 114 38 L100 35 L90 25 L78 29 L67 19 L54 22 L42 12 L28 15 L14 6 Z" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="2.5" stroke-linejoin="round"/>
        <path d="M0 0 C18 14 48 34 86 54 L74 49 L66 40 L54 42 L45 31 L34 32 L24 20 L12 20 Z" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="2.3" stroke-linejoin="round"/>
        <path d="M0 0 C-10 -20 18 -36 56 -32 L46 -25 L36 -28 L27 -19 L17 -21 Z" fill="var(--sk-blue-line)" stroke="var(--sk-navy)" stroke-width="2.3" stroke-linejoin="round"/>
        <path d="M0 0 C-16 6 -40 12 -64 24 L-52 24 L-43 16 L-32 18 L-22 10 Z" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="2.2" stroke-linejoin="round"/>
      </g>
    </g>
  </g>

  <g id="why-centre-palm-4">
    <g id="why-centre-palm-4-trunk" transform="translate(700 828) rotate(0)">
      <path d="M-8 0 C0 -36 38 -56 102 -54 L106 -46 C46 -47 16 -28 10 0 Z" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="3" stroke-linejoin="round"/>
      <path d="M-4 -10 L10 -11 M6 -22 L18 -20 M21 -34 L31 -29 M42 -43 L50 -36 M66 -50 L72 -42 M84 -53 L88 -45" fill="none" stroke="var(--sk-blue-line)" stroke-width="1.9" stroke-linecap="round"/>
      <g id="why-centre-palm-4-crown" transform="translate(104 -50) rotate(0)">
        <use href="#why-centre-coconut" x="0" y="5" transform="scale(0.8)"/>
        <use href="#why-centre-coconut" x="9" y="6" transform="scale(0.8)"/>
        <path d="M0 0 C18 -18 52 -24 88 -14 L77 -9 L66 -13 L56 -6 L45 -10 L34 -3 L21 -7 Z" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="2.3" stroke-linejoin="round"/>
        <path d="M0 0 C26 -8 62 -6 102 8 L88 11 L78 4 L67 10 L55 3 L42 9 L28 2 Z" fill="var(--sk-blue-line)" stroke="var(--sk-navy)" stroke-width="2.4" stroke-linejoin="round"/>
        <path d="M0 0 C22 8 52 22 88 38 L76 35 L67 26 L56 29 L45 19 L33 21 L20 10 Z" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="2.3" stroke-linejoin="round"/>
        <path d="M0 0 C-10 -14 12 -28 42 -24 L34 -18 L24 -20 L16 -12 Z" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="2.1" stroke-linejoin="round"/>
      </g>
    </g>
  </g>

  <g id="why-centre-headland">
    <path d="M960 864 Q972 828 1002 812 Q1038 798 1090 806 Q1160 802 1245 810 L1520 808 Q1608 794 1705 802 Q1805 794 1882 808 Q1912 814 1930 822 V864 Z" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="4" stroke-linejoin="round"/>
    <path d="M964 864 L986 824 L1022 814 L1052 832 L1068 864 Z" fill="var(--sk-pale-border)" stroke="var(--sk-navy)" stroke-width="3.2" stroke-linejoin="round"/>
    <path d="M986 824 L1010 838 L1022 864" fill="none" stroke="var(--sk-blue-line)" stroke-width="2.4"/>
    <path d="M1610 806 Q1652 786 1704 796 Q1750 788 1806 802 L1858 830 L1602 830 Z" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="3.5" stroke-linejoin="round"/>
    <path d="M1704 796 L1732 812 L1758 828" fill="none" stroke="var(--sk-pale-border)" stroke-width="2.4"/>
    <path d="M1806 802 Q1844 796 1884 812 L1914 834 L1890 864 H1784 L1804 826 Z" fill="var(--sk-pale-border)" stroke="var(--sk-navy)" stroke-width="3.2" stroke-linejoin="round"/>
    <path d="M1840 818 L1854 844 L1882 856" fill="none" stroke="var(--sk-blue-line)" stroke-width="2.4"/>
    <path d="M1496 864 L1528 828 L1582 824 L1618 844 L1634 864 Z" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="3" stroke-linejoin="round"/>
    <path d="M1582 824 L1564 846 L1546 864" fill="none" stroke="var(--sk-pale-border)" stroke-width="2.2"/>
    <path d="M1664 864 L1688 834 L1734 830 L1762 850 L1768 864 Z" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="3" stroke-linejoin="round"/>
    <ellipse cx="1624" cy="822" rx="34" ry="8" fill="var(--sk-pale-border)" opacity="0.45"/>
    <ellipse cx="1740" cy="826" rx="28" ry="7" fill="var(--sk-pale-border)" opacity="0.45"/>
  </g>

  <g id="why-centre-seawall">
    <rect x="1008" y="824" width="332" height="40" rx="4" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="4"/>
    <rect x="1000" y="814" width="346" height="14" rx="4" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="3.5"/>
    <rect x="1340" y="838" width="248" height="26" rx="3" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="4"/>
    <rect x="1334" y="830" width="258" height="12" rx="3" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="3.2"/>
    <line x1="1084" y1="828" x2="1084" y2="862" stroke="var(--sk-pale-border)" stroke-width="2.5"/>
    <line x1="1176" y1="828" x2="1176" y2="862" stroke="var(--sk-pale-border)" stroke-width="2.5"/>
    <line x1="1268" y1="828" x2="1268" y2="862" stroke="var(--sk-pale-border)" stroke-width="2.5"/>
    <line x1="1496" y1="842" x2="1496" y2="862" stroke="var(--sk-pale-border)" stroke-width="2.2"/>
    <ellipse cx="1176" cy="816" rx="112" ry="6" fill="var(--sk-pale-border)" opacity="0.5"/>
    <ellipse cx="1420" cy="836" rx="64" ry="7" fill="var(--sk-pale-border)" opacity="0.5"/>
    <g id="why-centre-bollard">
      <rect x="1006" y="808" width="32" height="7" rx="2" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="2.5"/>
      <rect x="1013" y="786" width="18" height="24" rx="2" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="2.8"/>
      <rect x="1008" y="780" width="28" height="8" rx="4" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="2.8"/>
      <path d="M1010 798 Q1022 794 1034 798 M1010 804 Q1022 800 1034 804" fill="none" stroke="var(--sk-card)" stroke-width="3" stroke-linecap="round"/>
      <path d="M1032 804 Q1048 806 1052 814" fill="none" stroke="var(--sk-pale-border)" stroke-width="3" stroke-linecap="round"/>
    </g>
    <rect x="1050" y="838" width="20" height="12" rx="3" fill="var(--sk-blue-deep)" stroke="var(--sk-navy)" stroke-width="2"/>
    <rect x="1282" y="838" width="20" height="12" rx="3" fill="var(--sk-blue-deep)" stroke="var(--sk-navy)" stroke-width="2"/>
  </g>

  <g id="why-centre-dune-grass">
    <g id="why-centre-grass-1" transform="translate(56 814) rotate(0)">
      <path d="M0 0 Q10 -20 34 -26 M8 2 Q22 -14 48 -18 M-6 2 Q2 -16 20 -28 M16 2 Q32 -12 56 -12" fill="none" stroke="var(--sk-blue-line)" stroke-width="3" stroke-linecap="round"/>
    </g>
    <g id="why-centre-grass-2" transform="translate(658 808) rotate(0)">
      <path d="M0 0 Q12 -18 36 -24 M10 2 Q24 -12 46 -14 M-4 2 Q4 -14 22 -24" fill="none" stroke="var(--sk-blue-line)" stroke-width="2.8" stroke-linecap="round"/>
    </g>
    <g id="why-centre-grass-3" transform="translate(1668 804) rotate(0)">
      <path d="M0 0 Q14 -24 44 -30 M10 2 Q28 -16 58 -20 M-6 2 Q6 -18 28 -32 M18 2 Q38 -12 62 -10" fill="none" stroke="var(--sk-blue-line)" stroke-width="3" stroke-linecap="round"/>
    </g>
  </g>

  <g id="why-centre-palm-5">
    <g id="why-centre-palm-5-trunk" transform="translate(1622 818) rotate(0)">
      <path d="M-13 0 C-8 -66 26 -136 116 -178 L124 -166 C42 -124 18 -60 15 0 Z" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="4" stroke-linejoin="round"/>
      <path d="M-9 -16 L15 -18 M-6 -34 L19 -33 M-1 -54 L24 -50 M8 -74 L33 -68 M22 -96 L44 -87 M38 -116 L59 -105 M58 -136 L77 -124 M80 -155 L97 -142 M100 -169 L114 -156" fill="none" stroke="var(--sk-blue-line)" stroke-width="2.5" stroke-linecap="round"/>
      <g id="why-centre-palm-5-crown" transform="translate(120 -172) rotate(0)">
        <use href="#why-centre-coconut" x="-4" y="8"/>
        <use href="#why-centre-coconut" x="10" y="9"/>
        <use href="#why-centre-coconut" x="2" y="18"/>
        <path d="M0 0 C22 -36 74 -58 140 -48 L124 -36 L112 -43 L98 -31 L84 -38 L70 -26 L56 -32 L41 -19 L25 -24 Z" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="3" stroke-linejoin="round"/>
        <path d="M0 0 C38 -22 100 -28 172 -12 L154 -3 L140 -12 L124 -1 L108 -10 L91 0 L74 -9 L56 1 L38 -8 L20 2 Z" fill="var(--sk-blue-line)" stroke="var(--sk-navy)" stroke-width="3" stroke-linejoin="round"/>
        <path d="M0 0 C36 -2 94 12 162 34 L144 33 L132 22 L117 29 L103 17 L88 23 L73 11 L57 17 L40 6 L22 10 Z" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="3" stroke-linejoin="round"/>
        <path d="M0 0 C28 14 74 38 128 66 L110 60 L100 48 L86 52 L75 39 L61 42 L49 29 L34 31 L21 17 Z" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="2.8" stroke-linejoin="round"/>
        <path d="M0 0 C-12 -28 24 -54 78 -54 L66 -43 L54 -48 L43 -36 L30 -40 L18 -26 Z" fill="var(--sk-blue-line)" stroke="var(--sk-navy)" stroke-width="2.6" stroke-linejoin="round"/>
        <path d="M0 0 C-24 10 -62 20 -96 36 L-78 36 L-66 25 L-52 28 L-39 17 L-24 18 Z" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="2.6" stroke-linejoin="round"/>
        <path d="M0 0 C44 -18 104 -22 164 -10 M0 0 C40 4 92 16 154 32" fill="none" stroke="var(--sk-pale-strong)" stroke-width="2" stroke-linecap="round"/>
        <circle cx="0" cy="0" r="7" fill="var(--sk-blue-deep)"/>
      </g>
    </g>
  </g>

  <g id="why-centre-palm-6">
    <g id="why-centre-palm-6-trunk" transform="translate(1740 824) rotate(0)">
      <path d="M-10 0 C-4 -48 24 -94 94 -128 L100 -118 C38 -86 18 -44 12 0 Z" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="3.4" stroke-linejoin="round"/>
      <path d="M-6 -12 L12 -14 M-2 -28 L17 -27 M6 -46 L25 -42 M18 -64 L36 -58 M34 -83 L50 -74 M52 -100 L68 -90 M74 -116 L86 -105" fill="none" stroke="var(--sk-blue-line)" stroke-width="2.2" stroke-linecap="round"/>
      <g id="why-centre-palm-6-crown" transform="translate(97 -123) rotate(0)">
        <use href="#why-centre-coconut" x="-3" y="7" transform="scale(0.9)"/>
        <use href="#why-centre-coconut" x="8" y="8" transform="scale(0.9)"/>
        <path d="M0 0 C22 -26 68 -40 118 -28 L104 -20 L92 -25 L80 -16 L66 -20 L52 -11 L38 -15 L22 -6 Z" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="2.6" stroke-linejoin="round"/>
        <path d="M0 0 C32 -12 80 -14 132 2 L116 8 L104 0 L90 7 L76 -1 L61 6 L46 -2 L30 4 Z" fill="var(--sk-blue-line)" stroke="var(--sk-navy)" stroke-width="2.6" stroke-linejoin="round"/>
        <path d="M0 0 C26 8 68 24 118 44 L104 41 L94 31 L81 35 L69 24 L56 27 L43 16 L28 19 L14 8 Z" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="2.6" stroke-linejoin="round"/>
        <path d="M0 0 C-18 8 -46 18 -72 30 L-58 29 L-49 20 L-37 22 L-26 12 Z" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="2.4" stroke-linejoin="round"/>
      </g>
    </g>
  </g>

  <g id="why-centre-ref-frame">
    <rect x="1094" y="384" width="16" height="430" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="3.5"/>
    <rect x="1242" y="384" width="16" height="430" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="3.5"/>
    <rect x="1102" y="386" width="6" height="426" fill="var(--sk-pale-border)"/>
    <rect x="1250" y="386" width="6" height="426" fill="var(--sk-pale-border)"/>
    <line x1="1110" y1="734" x2="1242" y2="806" stroke="var(--sk-blue-line)" stroke-width="7" stroke-linecap="round"/>
    <line x1="1242" y1="734" x2="1110" y2="806" stroke="var(--sk-navy)" stroke-width="7" stroke-linecap="round"/>
    <use href="#why-centre-bolt" x="1176" y="770"/>
    <rect x="1084" y="556" width="184" height="14" rx="3" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="3"/>
    <use href="#why-centre-bolt" x="1102" y="563"/>
    <use href="#why-centre-bolt" x="1250" y="563"/>
    <polygon points="1078,814 1126,814 1126,804 1110,804 1110,784 1102,804 1078,804" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="3" stroke-linejoin="round"/>
    <polygon points="1226,814 1274,814 1274,804 1250,804 1242,784 1242,804 1226,804" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="3" stroke-linejoin="round"/>
    <use href="#why-centre-bolt" x="1086" y="809"/>
    <use href="#why-centre-bolt" x="1118" y="809"/>
    <use href="#why-centre-bolt" x="1234" y="809"/>
    <use href="#why-centre-bolt" x="1266" y="809"/>
  </g>

  <g id="why-centre-clock-body">
    <rect x="1162" y="256" width="28" height="22" rx="4" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="3.5"/>
    <rect x="1152" y="248" width="48" height="12" rx="6" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="3.5"/>
    <circle cx="1176" cy="376" r="102" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="4.5"/>
    <circle cx="1176" cy="376" r="88" fill="var(--sk-card)" stroke="var(--sk-blue-line)" stroke-width="3"/>
    <use href="#why-centre-rivet" x="1109" y="309"/>
    <use href="#why-centre-rivet" x="1243" y="309"/>
    <use href="#why-centre-rivet" x="1109" y="443"/>
    <use href="#why-centre-rivet" x="1243" y="443"/>
  </g>

  <g id="why-centre-clock-sweep" opacity="0" clip-path="url(#why-centre-clip-clock)">
    <path id="why-centre-sweep-sector" d="M1176 376 Z" fill="var(--sk-pale-strong)"/>
    <path id="why-centre-sweep-edge" d="M1176 376 L1176 306" fill="none" stroke="var(--sk-blue-mid)" stroke-width="2.5" stroke-linecap="round"/>
    <path id="why-centre-sweep-arc" d="M1176 298" fill="none" stroke="var(--sk-blue-mid)" stroke-width="7" stroke-linecap="round"/>
  </g>

  <g id="why-centre-clock-ticks">
    <g id="why-centre-clock-ticks-minor"></g>
    <line x1="1176" y1="304" x2="1176" y2="292" stroke="var(--sk-navy)" stroke-width="4" stroke-linecap="round"/>
    <line x1="1212" y1="313.6" x2="1218" y2="303.2" stroke="var(--sk-navy)" stroke-width="3.5" stroke-linecap="round"/>
    <line x1="1238.4" y1="340" x2="1248.8" y2="334" stroke="var(--sk-navy)" stroke-width="3.5" stroke-linecap="round"/>
    <line x1="1248" y1="376" x2="1260" y2="376" stroke="var(--sk-navy)" stroke-width="4" stroke-linecap="round"/>
    <line x1="1238.4" y1="412" x2="1248.8" y2="418" stroke="var(--sk-navy)" stroke-width="3.5" stroke-linecap="round"/>
    <line x1="1212" y1="438.4" x2="1218" y2="448.8" stroke="var(--sk-navy)" stroke-width="3.5" stroke-linecap="round"/>
    <line x1="1176" y1="448" x2="1176" y2="460" stroke="var(--sk-navy)" stroke-width="4" stroke-linecap="round"/>
    <line x1="1140" y1="438.4" x2="1134" y2="448.8" stroke="var(--sk-navy)" stroke-width="3.5" stroke-linecap="round"/>
    <line x1="1113.6" y1="412" x2="1103.2" y2="418" stroke="var(--sk-navy)" stroke-width="3.5" stroke-linecap="round"/>
    <line x1="1104" y1="376" x2="1092" y2="376" stroke="var(--sk-navy)" stroke-width="4" stroke-linecap="round"/>
    <line x1="1113.6" y1="340" x2="1103.2" y2="334" stroke="var(--sk-navy)" stroke-width="3.5" stroke-linecap="round"/>
    <line x1="1140" y1="313.6" x2="1134" y2="303.2" stroke="var(--sk-navy)" stroke-width="3.5" stroke-linecap="round"/>
  </g>

  <g id="why-centre-clock-hand" transform="rotate(0 1176 376)">
    <polygon points="1171,394 1181,394 1178.5,316 1176,304 1173.5,316" fill="var(--sk-navy)" stroke="var(--sk-navy)" stroke-width="1.5" stroke-linejoin="round"/>
    <circle cx="1176" cy="396" r="6" fill="var(--sk-navy)"/>
    <circle cx="1176" cy="376" r="10.5" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="3.5"/>
    <circle cx="1176" cy="376" r="4" fill="var(--sk-blue-mid)"/>
  </g>

  <g id="why-centre-clock-plate">
    <rect x="1070" y="492" width="212" height="52" rx="10" fill="var(--sk-card)" stroke="var(--sk-blue-line)" stroke-width="3"/>
    <text x="1176" y="532" text-anchor="middle" font-family="inherit" font-size="40" font-weight="650" fill="var(--sk-navy)">1 minute</text>
  </g>

  <g id="why-centre-board-64">
    <rect x="1084" y="576" width="184" height="10" rx="2" fill="var(--sk-blue-deep)" stroke="var(--sk-navy)" stroke-width="2.5"/>
    <rect x="1084" y="726" width="184" height="10" rx="2" fill="var(--sk-blue-deep)" stroke="var(--sk-navy)" stroke-width="2.5"/>
    <rect x="1044" y="584" width="264" height="144" rx="14" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="4.5"/>
    <rect x="1058" y="598" width="236" height="116" rx="8" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2.5"/>
    <use href="#why-centre-rivet" x="1052" y="592"/>
    <use href="#why-centre-rivet" x="1300" y="592"/>
    <use href="#why-centre-rivet" x="1052" y="720"/>
    <use href="#why-centre-rivet" x="1300" y="720"/>
    <text x="1176" y="655" text-anchor="middle" font-family="inherit" font-size="60" font-weight="650" fill="var(--sk-navy)">64</text>
    <text x="1176" y="702" text-anchor="middle" font-family="inherit" font-size="40" font-weight="650" fill="var(--sk-navy)">knots</text>
  </g>

  <g id="why-centre-mast-guys">
    <line x1="1410" y1="508" x2="1328" y2="816" stroke="var(--sk-navy)" stroke-width="2.6" stroke-linecap="round"/>
    <line x1="1430" y1="508" x2="1560" y2="828" stroke="var(--sk-navy)" stroke-width="2.6" stroke-linecap="round"/>
    <g transform="translate(1352 726) rotate(-75)">
      <rect x="-15" y="-4" width="30" height="8" rx="3" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="2.2"/>
      <line x1="-6" y1="0" x2="6" y2="0" stroke="var(--sk-blue-line)" stroke-width="2"/>
    </g>
    <g transform="translate(1524 740) rotate(68)">
      <rect x="-15" y="-4" width="30" height="8" rx="3" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="2.2"/>
      <line x1="-6" y1="0" x2="6" y2="0" stroke="var(--sk-blue-line)" stroke-width="2"/>
    </g>
    <rect x="1316" y="814" width="24" height="10" rx="2" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="2.5"/>
    <rect x="1548" y="822" width="24" height="10" rx="2" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="2.5"/>
    <circle cx="1328" cy="813" r="4" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2"/>
    <circle cx="1560" cy="821" r="4" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2"/>
  </g>

  <g id="why-centre-mast">
    <path d="M1406 640 L1434 640 L1436 832 L1404 832 Z" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="4" stroke-linejoin="round"/>
    <path d="M1420 642 L1433 642 L1434 830 L1420 830 Z" fill="var(--sk-pale-border)"/>
    <path d="M1409 470 L1431 470 L1432 634 L1408 634 Z" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="4" stroke-linejoin="round"/>
    <path d="M1420 472 L1430 472 L1431 632 L1420 632 Z" fill="var(--sk-pale-border)"/>
    <path d="M1412 290 L1428 290 L1429 464 L1411 464 Z" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="4" stroke-linejoin="round"/>
    <path d="M1420 292 L1427 292 L1428 462 L1420 462 Z" fill="var(--sk-pale-border)"/>
    <rect x="1398" y="632" width="44" height="12" rx="3" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="3"/>
    <use href="#why-centre-rivet" x="1407" y="638"/>
    <use href="#why-centre-rivet" x="1420" y="638"/>
    <use href="#why-centre-rivet" x="1433" y="638"/>
    <rect x="1401" y="462" width="38" height="12" rx="3" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="3"/>
    <use href="#why-centre-rivet" x="1410" y="468"/>
    <use href="#why-centre-rivet" x="1430" y="468"/>
    <rect x="1402" y="502" width="36" height="12" rx="3" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="2.8"/>
    <circle cx="1407" cy="508" r="3.5" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2"/>
    <circle cx="1433" cy="508" r="3.5" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2"/>
    <g id="why-centre-mast-rungs">
      <line x1="1395" y1="538" x2="1409" y2="538" stroke="var(--sk-navy)" stroke-width="3.5" stroke-linecap="round"/>
      <line x1="1431" y1="572" x2="1445" y2="572" stroke="var(--sk-navy)" stroke-width="3.5" stroke-linecap="round"/>
      <line x1="1395" y1="606" x2="1409" y2="606" stroke="var(--sk-navy)" stroke-width="3.5" stroke-linecap="round"/>
      <line x1="1391" y1="670" x2="1406" y2="670" stroke="var(--sk-navy)" stroke-width="3.5" stroke-linecap="round"/>
      <line x1="1434" y1="704" x2="1449" y2="704" stroke="var(--sk-navy)" stroke-width="3.5" stroke-linecap="round"/>
      <line x1="1390" y1="738" x2="1405" y2="738" stroke="var(--sk-navy)" stroke-width="3.5" stroke-linecap="round"/>
      <line x1="1435" y1="772" x2="1450" y2="772" stroke="var(--sk-navy)" stroke-width="3.5" stroke-linecap="round"/>
    </g>
    <g id="why-centre-mast-box">
      <line x1="1440" y1="738" x2="1440" y2="832" stroke="var(--sk-navy)" stroke-width="3.5"/>
      <rect x="1434" y="718" width="22" height="32" rx="4" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2.8"/>
      <line x1="1439" y1="726" x2="1451" y2="726" stroke="var(--sk-pale-border)" stroke-width="2"/>
      <circle cx="1451" cy="742" r="2.2" fill="var(--sk-blue-mid)"/>
      <rect x="1434" y="794" width="12" height="5" rx="1" fill="var(--sk-blue-band)"/>
    </g>
    <path d="M1384 832 L1456 832 L1456 840 L1384 840 Z" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="3.5" stroke-linejoin="round"/>
    <polygon points="1394,832 1406,832 1406,804" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="2.8" stroke-linejoin="round"/>
    <polygon points="1446,832 1434,832 1434,804" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="2.8" stroke-linejoin="round"/>
    <use href="#why-centre-bolt" x="1392" y="832"/>
    <use href="#why-centre-bolt" x="1448" y="832"/>
    <path d="M1414 290 L1417 268 L1423 268 L1426 290 Z" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="3"/>
    <path d="M1408 268 C1408 253 1432 253 1432 268 Z" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="3.5" stroke-linejoin="round"/>
    <rect x="1405" y="266" width="30" height="6" rx="2" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="2.6"/>
    <line x1="1420" y1="255" x2="1420" y2="240" stroke="var(--sk-navy)" stroke-width="3.5" stroke-linecap="round"/>
  </g>

  <g id="why-centre-ribbons-sock" clip-path="url(#why-centre-clip-ribbons-sock)">
    <path id="why-centre-ribbon-s1" d="M1260 326 Q1375 316 1490 326 T1720 326 T1950 326 T2180 326" fill="none" stroke="var(--sk-pale-border)" stroke-width="3.5" stroke-linecap="round" stroke-dasharray="150 220"/>
    <path id="why-centre-ribbon-s2" d="M1260 376 Q1365 368 1470 376 T1680 376 T1890 376 T2100 376" fill="none" stroke="var(--sk-blue-line)" stroke-width="3.8" stroke-linecap="round" stroke-dasharray="190 250"/>
    <path id="why-centre-ribbon-s3" d="M1260 434 Q1375 444 1490 434 T1720 434 T1950 434 T2180 434" fill="none" stroke="var(--sk-blue-line)" stroke-width="3.6" stroke-linecap="round" stroke-dasharray="165 245"/>
    <path id="why-centre-ribbon-s4" d="M1260 510 Q1385 500 1510 510 T1760 510 T2010 510 T2260 510" fill="none" stroke="var(--sk-pale-border)" stroke-width="3.2" stroke-linecap="round" stroke-dasharray="135 230"/>
  </g>

  <g id="why-centre-windsock-yoke">
    <rect x="1407" y="334" width="26" height="18" rx="4" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="3"/>
    <rect x="1407" y="454" width="26" height="18" rx="4" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="3"/>
    <rect x="1410" y="352" width="20" height="102" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="3"/>
    <line x1="1430" y1="343" x2="1474" y2="336" stroke="var(--sk-navy)" stroke-width="4.5" stroke-linecap="round"/>
    <line x1="1430" y1="463" x2="1474" y2="472" stroke="var(--sk-navy)" stroke-width="4.5" stroke-linecap="round"/>
    <rect x="1428" y="392" width="12" height="24" rx="4" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="2.6"/>
    <ellipse cx="1474" cy="404" rx="18" ry="68" fill="var(--sk-blue-deep)" stroke="var(--sk-navy)" stroke-width="4.5"/>
    <path d="M1474 340 A15 64 0 0 1 1474 468 A24 64 0 0 0 1474 340 Z" fill="var(--sk-accent-soft)"/>
    <line x1="1440" y1="398" x2="1474" y2="336" stroke="var(--sk-navy)" stroke-width="2.4" stroke-linecap="round"/>
    <line x1="1440" y1="402" x2="1459" y2="366" stroke="var(--sk-navy)" stroke-width="2.4" stroke-linecap="round"/>
    <line x1="1440" y1="406" x2="1459" y2="442" stroke="var(--sk-navy)" stroke-width="2.4" stroke-linecap="round"/>
    <line x1="1440" y1="410" x2="1474" y2="472" stroke="var(--sk-navy)" stroke-width="2.4" stroke-linecap="round"/>
  </g>

  <g id="why-centre-windsock-fabric">
    <path id="why-centre-sock-b0" d="M1474 338 L1536 348 L1536 474 L1474 470 A18 66 0 0 0 1474 338 Z" fill="var(--sk-accent)" stroke="var(--sk-navy)" stroke-width="4" stroke-linejoin="round"/>
    <path id="why-centre-sock-s0" d="M1480 347 L1530 356" fill="none" stroke="var(--sk-accent-soft)" stroke-width="3.5" stroke-linecap="round"/>
    <path id="why-centre-sock-b1" d="M1536 348 L1598 360 L1598 476 L1536 474 Z" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="4" stroke-linejoin="round"/>
    <path id="why-centre-sock-s1" d="M1538 446 L1596 450 L1596 474 L1538 472 Z" fill="var(--sk-pale-strong)"/>
    <path id="why-centre-sock-b2" d="M1598 360 L1660 374 L1660 479 L1598 476 Z" fill="var(--sk-accent)" stroke="var(--sk-navy)" stroke-width="4" stroke-linejoin="round"/>
    <path id="why-centre-sock-s2" d="M1604 369 L1654 381" fill="none" stroke="var(--sk-accent-soft)" stroke-width="3.2" stroke-linecap="round"/>
    <path id="why-centre-sock-b3" d="M1660 374 L1722 390 L1722 482 L1660 479 Z" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="4" stroke-linejoin="round"/>
    <path id="why-centre-sock-s3" d="M1662 460 L1720 464 L1720 480 L1662 477 Z" fill="var(--sk-pale-strong)"/>
    <path id="why-centre-sock-b4" d="M1722 390 L1784 408 L1784 484 L1722 482 Z" fill="var(--sk-accent)" stroke="var(--sk-navy)" stroke-width="4" stroke-linejoin="round"/>
    <path id="why-centre-sock-s4" d="M1728 399 L1778 415" fill="none" stroke="var(--sk-accent-soft)" stroke-width="3" stroke-linecap="round"/>
    <path id="why-centre-sock-hem" d="M1776 406 L1784 408 L1784 484 L1776 484 Z" fill="var(--sk-accent-soft)" stroke="var(--sk-navy)" stroke-width="3" stroke-linejoin="round"/>
    <path d="M1474 336 A18 68 0 0 0 1474 472" fill="none" stroke="var(--sk-navy)" stroke-width="5" stroke-linecap="round"/>
    <circle cx="1474" cy="340" r="3.5" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2"/>
    <circle cx="1461" cy="364" r="3.5" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2"/>
    <circle cx="1456" cy="404" r="3.5" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2"/>
    <circle cx="1461" cy="444" r="3.5" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2"/>
    <circle cx="1474" cy="468" r="3.5" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2"/>
  </g>

  <g id="why-centre-schematic-plate">
    <rect x="1572" y="248" width="238" height="52" rx="10" fill="var(--sk-card)" stroke="var(--sk-blue-line)" stroke-width="3"/>
    <text x="1691" y="288" text-anchor="middle" font-family="inherit" font-size="40" font-weight="650" fill="var(--sk-navy)">Schematic</text>
  </g>
</svg>`;


FILE: scene.js

JavaScript
Scene.register('why-centre', {
  _refs: null,
  _step: 1,
  _prevStep: 1,

  setup(api) {
    const root = api.slide;
    const q = (id) => root.querySelector(`#why-centre-${id}`);

    const minorTicksGroup = q('clock-ticks-minor');
    if (minorTicksGroup && minorTicksGroup.childElementCount === 0) {
      const ns = 'http://www.w3.org/2000/svg';
      const cx = 1176;
      const cy = 376;
      for (let i = 0; i < 60; i++) {
        if (i % 5 === 0) continue;
        const rad = ((i * 6 - 90) * Math.PI) / 180;
        const x1 = cx + Math.cos(rad) * 77;
        const y1 = cy + Math.sin(rad) * 77;
        const x2 = cx + Math.cos(rad) * 84;
        const y2 = cy + Math.sin(rad) * 84;
        const line = document.createElementNS(ns, 'line');
        line.setAttribute('x1', x1.toFixed(1));
        line.setAttribute('y1', y1.toFixed(1));
        line.setAttribute('x2', x2.toFixed(1));
        line.setAttribute('y2', y2.toFixed(1));
        line.setAttribute('stroke', 'var(--sk-pale-border)');
        line.setAttribute('stroke-width', '2');
        line.setAttribute('stroke-linecap', 'round');
        minorTicksGroup.appendChild(line);
      }
    }

    this._refs = {
      cloud1: q('cloud-1'),
      cloud2: q('cloud-2'),
      cloud3: q('cloud-3'),
      cloud4: q('cloud-4'),
      waveFar: q('wave-far'),
      waveMid: q('wave-mid'),
      waveFront: q('wave-front'),
      whitecapsMid: q('whitecaps-mid'),
      whitecapsFront: q('whitecaps-front'),
      spray1: q('foam-spray-1'),
      spray2: q('foam-spray-2'),
      ribbonsCoast: [
        { el: q('ribbon-c1'), speed: 124, period: 520, phase: 40 },
        { el: q('ribbon-c2'), speed: 148, period: 630, phase: 190 },
        { el: q('ribbon-c3'), speed: 108, period: 460, phase: 310 },
        { el: q('ribbon-c4'), speed: 136, period: 480, phase: 95 },
      ],
      ribbonsSock: [
        { el: q('ribbon-s1'), speed: 162, period: 370, phase: 15 },
        { el: q('ribbon-s2'), speed: 196, period: 440, phase: 185 },
        { el: q('ribbon-s3'), speed: 182, period: 410, phase: 70 },
        { el: q('ribbon-s4'), speed: 150, period: 365, phase: 240 },
      ],
      palms: [
        { trunk: q('palm-1-trunk'), crown: q('palm-1-crown'), bx: 110, by: 832, cx: 148, cy: -74, x: 180, kT: 4.5, kC: 8.5, w: 2.3 },
        { trunk: q('palm-2-trunk'), crown: q('palm-2-crown'), bx: 284, by: 836, cx: 114, cy: -54, x: 340, kT: 3.8, kC: 7.5, w: 2.7 },
        { trunk: q('palm-3-trunk'), crown: q('palm-3-crown'), bx: 600, by: 824, cx: 128, cy: -65, x: 660, kT: 4.2, kC: 8.0, w: 2.5 },
        { trunk: q('palm-4-trunk'), crown: q('palm-4-crown'), bx: 700, by: 828, cx: 104, cy: -50, x: 750, kT: 3.6, kC: 7.2, w: 2.9 },
        { trunk: q('palm-5-trunk'), crown: q('palm-5-crown'), bx: 1622, by: 818, cx: 120, cy: -172, x: 1680, kT: 5.2, kC: 9.5, w: 2.1 },
        { trunk: q('palm-6-trunk'), crown: q('palm-6-crown'), bx: 1740, by: 824, cx: 97, cy: -123, x: 1790, kT: 4.4, kC: 8.4, w: 2.6 },
      ],
      grasses: [
        { el: q('grass-1'), x: 56, y: 814, k: 11, w: 4.6, delay: 0.06 },
        { el: q('grass-2'), x: 658, y: 808, k: 10, w: 4.2, delay: 0.72 },
        { el: q('grass-3'), x: 1668, y: 804, k: 12, w: 4.9, delay: 1.85 },
      ],
      clockSweep: q('clock-sweep'),
      sweepSector: q('sweep-sector'),
      sweepEdge: q('sweep-edge'),
      sweepArc: q('sweep-arc'),
      clockHand: q('clock-hand'),
      sockBands: [
        q('sock-b0'),
        q('sock-b1'),
        q('sock-b2'),
        q('sock-b3'),
        q('sock-b4'),
      ],
      sockDetails: [
        q('sock-s0'),
        q('sock-s1'),
        q('sock-s2'),
        q('sock-s3'),
        q('sock-s4'),
      ],
      sockHem: q('sock-hem'),
    };
  },

  step(n, api) {
    const clamped = Math.max(1, Math.min(3, Math.round(n || 1)));
    this._prevStep = this._step;
    this._step = clamped;
    if (this._refs && this._step < 3) {
      this._refs.clockSweep.setAttribute('opacity', '0');
      this._refs.clockHand.setAttribute('transform', 'rotate(0 1176 376)');
    }
  },

  _smoothstep(a, b, x) {
    const t = Math.max(0, Math.min(1, (x - a) / (b - a)));
    return t * t * (3 - 2 * t);
  },

  _gustAt(t, xPos) {
    const tl = t - xPos / 900;
    const raw =
      0.48 +
      0.32 * Math.sin(0.92 * tl) +
      0.16 * Math.sin(2.18 * tl + 1.05) +
      0.04 * Math.sin(3.7 * tl - 0.6);
    const c = Math.max(0, Math.min(1, raw));
    return Math.pow(c, 1.55);
  },

  _updateWindsock(refs, t, gustMix) {
    const x0 = 1474;
    const y0 = 404;
    const r0 = 66;
    const r1 = 29;
    const localGust = this._gustAt(t, 1480);
    const g = gustMix * localGust;
    const baseLen = 308 + 24 * g + 4 * gustMix;
    const droopMax = 78 - 72 * g;
    const tailLift = -14 * g;

    const segs = 5;
    const sub = 4;
    const total = segs * sub;
    const pts = [];

    for (let i = 0; i <= total; i++) {
      const s = i / total;
      const x = x0 + baseLen * s;
      const droop = droopMax * Math.pow(s, 1.32) + tailLift * Math.pow(s, 1.8);
      const calmWave = (2.2 + 9.5 * Math.pow(s, 1.25)) * Math.sin(7.2 * s - 5.4 * t);
      const gustWave =
        g *
        (17.5 * Math.pow(s, 1.15) * Math.sin(9.6 * s - 13.8 * t) +
          5.2 * s * Math.sin(15.4 * s - 19.6 * t + 0.8));
      const billow =
        1 +
        0.04 * Math.sin(5.2 * s - 8.2 * t) * (0.4 + 0.8 * g) +
        0.03 * g * Math.sin(s * Math.PI);
      const rad = (r0 + (r1 - r0) * s) * billow;
      const cy = y0 + droop + calmWave + gustWave;
      pts.push({
        x,
        top: cy - rad,
        bot: cy + rad,
        rad,
        cy,
        s,
      });
    }

    const f = (v) => v.toFixed(1);

    for (let b = 0; b < segs; b++) {
      const start = b * sub;
      const end = start + sub;
      let d = '';

      if (b === 0) {
        d = `M ${f(pts[0].x)} ${f(pts[0].top)}`;
        for (let k = 1; k <= end; k++) {
          d += ` L ${f(pts[k].x)} ${f(pts[k].top)}`;
        }
        d += ` L ${f(pts[end].x)} ${f(pts[end].bot)}`;
        for (let k = end - 1; k >= 0; k--) {
          d += ` L ${f(pts[k].x)} ${f(pts[k].bot)}`;
        }
        d += ` A 18 66 0 0 0 ${f(pts[0].x)} ${f(pts[0].top)} Z`;
      } else {
        d = `M ${f(pts[start].x)} ${f(pts[start].top)}`;
        for (let k = start + 1; k <= end; k++) {
          d += ` L ${f(pts[k].x)} ${f(pts[k].top)}`;
        }
        for (let k = end; k >= start; k--) {
          d += ` L ${f(pts[k].x)} ${f(pts[k].bot)}`;
        }
        d += ' Z';
      }

      refs.sockBands[b].setAttribute('d', d);

      if (b % 2 === 0) {
        const pA = pts[start + 0];
        const pB = pts[start + 1];
        const pC = pts[end - 1];
        const pD = pts[end];
        const dH = `M ${f(pA.x + 5)} ${f(pA.top + 9)} L ${f(pB.x)} ${f(pB.top + 8)} L ${f(pC.x)} ${f(pC.top + 8)} L ${f(pD.x - 5)} ${f(pD.top + 8)}`;
        refs.sockDetails[b].setAttribute('d', dH);
      } else {
        let dS = `M ${f(pts[start].x + 2)} ${f(pts[start].cy + pts[start].rad * 0.44)}`;
        for (let k = start + 1; k <= end; k++) {
          const px = k === end ? pts[k].x - 2 : pts[k].x;
          dS += ` L ${f(px)} ${f(pts[k].cy + pts[k].rad * 0.44)}`;
        }
        for (let k = end; k >= start; k--) {
          const px = k === end ? pts[k].x - 2 : k === start ? pts[k].x + 2 : pts[k].x;
          dS += ` L ${f(px)} ${f(pts[k].bot - 2)}`;
        }
        dS += ' Z';
        refs.sockDetails[b].setAttribute('d', dS);
      }
    }

    const pTail = pts[total];
    const pPre = pts[total - 1];
    const hx = pTail.x - 8;
    const preRatio = (hx - pPre.x) / Math.max(1, pTail.x - pPre.x);
    const hTop = pPre.top + (pTail.top - pPre.top) * preRatio;
    const hBot = pPre.bot + (pTail.bot - pPre.bot) * preRatio;
    const dHem = `M ${f(hx)} ${f(hTop)} L ${f(pTail.x)} ${f(pTail.top)} L ${f(pTail.x)} ${f(pTail.bot)} L ${f(hx)} ${f(hBot)} Z`;
    refs.sockHem.setAttribute('d', dHem);
  },

  draw(api, t) {
    const refs = this._refs;
    if (!refs) return;

    const step = this._step;
    const stepElapsed = Math.max(0, t - (api.stepStarted || 0));

    let gustMix = 0;
    if (step === 1) {
      if (this._prevStep >= 2) {
        gustMix = 1 - this._smoothstep(0, 0.9, stepElapsed);
      } else {
        gustMix = 0;
      }
    } else if (this._prevStep === 1) {
      gustMix = this._smoothstep(0, 0.85, stepElapsed);
    } else {
      gustMix = 1;
    }

    // 1. Quiet drifting clouds
    const drift = (speed, span, base) => ((t * speed + base) % span) - 90;
    refs.cloud1.setAttribute('transform', `translate(${(Math.sin(t * 0.14) * 26 + ((t * 9) % 180) - 90).toFixed(1)} 0)`);
    refs.cloud2.setAttribute('transform', `translate(${(Math.sin(t * 0.11 + 1.2) * 22 + ((t * 6.5) % 140) - 70).toFixed(1)} 0)`);
    refs.cloud3.setAttribute('transform', `translate(${(Math.sin(t * 0.16 + 2.4) * 18 + drift(5, 90, 20) * 0.2).toFixed(1)} 0)`);
    refs.cloud4.setAttribute('transform', `translate(${(Math.sin(t * 0.12 + 0.5) * 14).toFixed(1)} 0)`);

    // 2. Rolling sea & wind-driven whitecaps
    const wFarX = ((t * 14) % 120) - 60;
    const wMidX = ((t * 30 + gustMix * 8 * Math.sin(0.9 * t)) % 120) - 60;
    const wFrontX = ((t * 42 + gustMix * 11 * Math.sin(0.92 * t)) % 120) - 60;
    const wFarY = Math.sin(t * 1.1) * 1.8;
    const wMidY = Math.sin(t * 1.6 + 0.8) * (2.6 + 1.6 * gustMix);
    const wFrontY = Math.sin(t * 1.9 + 2.1) * (3.2 + 2.2 * gustMix);

    refs.waveFar.setAttribute('transform', `translate(${wFarX.toFixed(1)} ${wFarY.toFixed(1)})`);
    refs.waveMid.setAttribute('transform', `translate(${wMidX.toFixed(1)} ${wMidY.toFixed(1)})`);
    refs.waveFront.setAttribute('transform', `translate(${wFrontX.toFixed(1)} ${wFrontY.toFixed(1)})`);

    const capMidX = Math.sin(t * 1.6 + 0.8) * (10 + 8 * gustMix);
    const capFrontX = Math.sin(t * 1.9 + 2.1) * (12 + 10 * gustMix);
    refs.whitecapsMid.setAttribute('transform', `translate(${capMidX.toFixed(1)} ${wMidY.toFixed(1)})`);
    refs.whitecapsFront.setAttribute('transform', `translate(${capFrontX.toFixed(1)} ${wFrontY.toFixed(1)})`);

    const sp1 = Math.sin(t * 3.1) * (4 + 8 * gustMix);
    const sp2 = Math.sin(t * 3.4 + 1.4) * (4 + 9 * gustMix);
    refs.spray1.setAttribute('transform', `translate(${(capFrontX + sp1).toFixed(1)} ${(wFrontY - 2 * gustMix).toFixed(1)})`);
    refs.spray2.setAttribute('transform', `translate(${(capFrontX + sp2).toFixed(1)} ${(wFrontY - 2 * gustMix).toFixed(1)})`);

    // 3. Streaming wind ribbons (always forward left -> right)
    const ribbonSurge = gustMix * 28 * Math.sin(0.92 * t);
    for (let i = 0; i < refs.ribbonsCoast.length; i++) {
      const r = refs.ribbonsCoast[i];
      const off = -((r.speed * t + ribbonSurge * (0.7 + 0.1 * i) + r.phase) % r.period);
      r.el.setAttribute('stroke-dashoffset', off.toFixed(1));
    }
    const sockSurge = gustMix * 34 * Math.sin(0.92 * (t - 1.64));
    for (let i = 0; i < refs.ribbonsSock.length; i++) {
      const r = refs.ribbonsSock[i];
      const off = -((r.speed * t + sockSurge * (0.8 + 0.08 * i) + r.phase) % r.period);
      r.el.setAttribute('stroke-dashoffset', off.toFixed(1));
    }

    // 4. Palms & dune grass bending in travelling coastal gusts
    for (let i = 0; i < refs.palms.length; i++) {
      const p = refs.palms[i];
      const gLoc = gustMix * this._gustAt(t, p.x);
      const calmOsc = 0.65 * (0.5 + 0.5 * Math.sin(p.w * t + i * 1.1));
      const flutter = gLoc * 1.6 * Math.sin(p.w * 2.4 * t + i);
      const trunkRot = Math.max(0, calmOsc * 0.8 + gLoc * p.kT + flutter * 0.35);
      const crownRot = Math.max(0, calmOsc * 1.8 + gLoc * p.kC + flutter);
      p.trunk.setAttribute('transform', `translate(${p.bx} ${p.by}) rotate(${trunkRot.toFixed(2)})`);
      p.crown.setAttribute('transform', `translate(${p.cx} ${p.cy}) rotate(${crownRot.toFixed(2)})`);
    }

    for (let i = 0; i < refs.grasses.length; i++) {
      const gr = refs.grasses[i];
      const gLoc = gustMix * this._gustAt(t, gr.x);
      const sway = 2.2 * (0.5 + 0.5 * Math.sin(gr.w * t + i)) + gLoc * gr.k + gLoc * 3 * Math.sin(gr.w * 2.2 * t);
      gr.el.setAttribute('transform', `translate(${gr.x} ${gr.y}) rotate(${sway.toFixed(2)})`);
    }

    // 5. Hero windsock fabric dynamics
    this._updateWindsock(refs, t, gustMix);

    // 6. Round 1-minute averaging clock (sweep hidden in steps 1 & 2)
    if (step === 3) {
      const period = 16.0;
      const fillFrac = 0.92;
      const u = (stepElapsed % period) / period;
      const sweepRatio = Math.min(1, u / fillFrac);
      const deg = Math.min(359.8, sweepRatio * 360);

      let op = this._smoothstep(0, 0.35, stepElapsed);
      if (u > fillFrac) {
        op *= 1 - this._smoothstep(fillFrac, 1.0, u);
      }

      const cx = 1176;
      const cy = 376;
      const rSec = 70;
      const rArc = 78;
      const rad = ((deg - 90) * Math.PI) / 180;
      const large = deg > 180 ? 1 : 0;

      const sx = cx + Math.cos(rad) * rSec;
      const sy = cy + Math.sin(rad) * rSec;
      const ax = cx + Math.cos(rad) * rArc;
      const ay = cy + Math.sin(rad) * rArc;

      refs.clockSweep.setAttribute('opacity', op.toFixed(3));
      if (deg > 0.3) {
        refs.sweepSector.setAttribute(
          'd',
          `M ${cx} ${cy} L ${cx} ${cy - rSec} A ${rSec} ${rSec} 0 ${large} 1 ${sx.toFixed(1)} ${sy.toFixed(1)} Z`
        );
        refs.sweepEdge.setAttribute(
          'd',
          `M ${cx} ${cy} L ${sx.toFixed(1)} ${sy.toFixed(1)}`
        );
        refs.sweepArc.setAttribute(
          'd',
          `M ${cx} ${cy - rArc} A ${rArc} ${rArc} 0 ${large} 1 ${ax.toFixed(1)} ${ay.toFixed(1)}`
        );
      } else {
        refs.sweepSector.setAttribute('d', `M ${cx} ${cy} Z`);
        refs.sweepEdge.setAttribute('d', `M ${cx} ${cy} L ${cx} ${cy - rSec}`);
        refs.sweepArc.setAttribute('d', `M ${cx} ${cy - rArc}`);
      }

      refs.clockHand.setAttribute('transform', `rotate(${deg.toFixed(2)} ${cx} ${cy})`);
    } else {
      refs.clockSweep.setAttribute('opacity', '0');
      refs.clockHand.setAttribute('transform', 'rotate(0 1176 376)');
    }
  },

  dispose() {
    this._refs = null;
  },
});


FILE: layout.json

JSON
{
  "p1": { "x": 108, "y": 254, "w": 880 },
  "p2": { "x": 108, "y": 392, "w": 880 },
  "p3": { "x": 108, "y": 530, "w": 880 }
}
