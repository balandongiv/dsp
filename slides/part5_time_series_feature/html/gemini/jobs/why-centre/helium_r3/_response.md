JavaScript
FILE: scene.svg.js
const ART = `
<svg id="why-centre-svg" viewBox="0 236 1920 628" width="1920" height="628" xmlns="http://www.w3.org/2000/svg">
  <defs>
    <clipPath id="why-centre-scene-clip">
      <rect x="0" y="236" width="1920" height="628"/>
    </clipPath>
    <clipPath id="why-centre-sea-clip">
      <rect x="0" y="690" width="1240" height="174"/>
    </clipPath>
    <clipPath id="why-centre-dial-clip">
      <circle cx="1152" cy="480" r="89"/>
    </clipPath>
  </defs>

  <g id="why-centre-backdrop" clip-path="url(#why-centre-scene-clip)">
    <rect x="0" y="236" width="1920" height="628" fill="#f2f6fb"/>

    <g id="why-centre-clouds">
      <g id="why-centre-cloud-1">
        <path d="M998 408 H1114 C1126 408 1134 399 1134 388 C1134 377 1124 369 1112 371 C1106 355 1090 347 1074 352 C1063 341 1043 342 1033 355 C1018 355 1006 365 1005 379 C995 381 989 389 989 398 C989 404 993 408 998 408 Z" fill="var(--sk-pale)"/>
        <path d="M994 405 H1126 C1131 402 1134 397 1134 391 H990 C989 398 990 402 994 405 Z" fill="var(--sk-pale-strong)"/>
      </g>
      <g id="why-centre-cloud-2">
        <path d="M1480 468 H1652 C1668 468 1678 457 1678 443 C1678 429 1666 419 1651 421 C1643 398 1618 386 1595 393 C1581 378 1554 378 1540 395 C1520 394 1502 407 1499 426 C1483 427 1471 439 1471 453 C1471 462 1475 468 1480 468 Z" fill="var(--sk-pale)"/>
        <path d="M1475 464 H1668 C1674 460 1678 454 1678 448 H1472 C1471 455 1472 461 1475 464 Z" fill="var(--sk-pale-strong)"/>
      </g>
      <g id="why-centre-cloud-3">
        <path d="M1745 418 H1860 C1871 418 1879 410 1879 400 C1879 390 1871 382 1860 384 C1854 369 1838 361 1823 366 C1813 356 1796 357 1788 369 C1774 369 1763 379 1762 392 C1751 394 1744 401 1744 409 C1744 414 1744 418 1745 418 Z" fill="var(--sk-pale)"/>
      </g>
      <g id="why-centre-cloud-4">
        <path d="M1196 322 H1306 C1317 322 1324 314 1324 304 C1324 295 1316 287 1305 289 C1299 275 1283 268 1269 273 C1259 264 1244 265 1236 276 C1222 276 1212 286 1211 298 C1200 299 1193 306 1193 314 C1193 319 1194 322 1196 322 Z" fill="var(--sk-pale)"/>
      </g>
    </g>

    <g id="why-centre-ribbons-calm" fill="none" stroke-linecap="round" stroke-linejoin="round">
      <path id="why-centre-rl-0" d="M-90 692 C120 687 340 697 560 692 C780 687 930 692 1030 686 C1120 680 1200 668 1310 666 C1450 663 1680 664 1950 658" stroke="var(--sk-pale-border)" stroke-width="3.5"/>
      <path id="why-centre-rl-1" d="M-90 704 C160 709 360 698 580 704 C790 709 945 702 1060 694 C1170 686 1270 682 1400 682 C1580 682 1760 676 1960 672" stroke="var(--sk-blue-line)" stroke-width="3.5"/>
      <path id="why-centre-rl-2" d="M-110 716 C110 712 310 720 530 715 C740 710 925 715 1045 706 C1155 698 1295 696 1445 696 C1625 696 1780 690 1960 686" stroke="var(--sk-pale-border)" stroke-width="3"/>
      <path id="why-centre-ru-0" d="M986 274 C1100 270 1220 278 1345 274 C1475 270 1630 275 1945 270" stroke="var(--sk-blue-line)" stroke-width="3.5"/>
      <path id="why-centre-ru-1" d="M990 294 C1110 298 1235 290 1358 294 C1490 298 1645 292 1950 288" stroke="var(--sk-pale-border)" stroke-width="3.5"/>
      <path id="why-centre-ru-2" d="M986 314 C1120 310 1250 318 1368 313 C1500 308 1650 314 1955 310" stroke="var(--sk-blue-line)" stroke-width="3.5"/>
      <path id="why-centre-ru-3" d="M992 334 C1108 338 1230 330 1352 334 C1485 338 1640 332 1950 328" stroke="var(--sk-pale-border)" stroke-width="3"/>
      <path id="why-centre-ru-4" d="M1010 352 C1130 348 1250 356 1380 352 C1520 348 1690 353 1950 349" stroke="var(--sk-pale-border)" stroke-width="2.5"/>
      <path id="why-centre-rm-0" d="M1000 622 C1085 616 1160 606 1275 588 C1390 570 1480 540 1620 536 C1740 532 1840 526 1960 520" stroke="var(--sk-pale-border)" stroke-width="3"/>
      <path id="why-centre-rm-1" d="M1010 690 C1140 688 1290 684 1430 682 C1585 679 1750 676 1960 672" stroke="var(--sk-blue-line)" stroke-width="3"/>
      <path id="why-centre-rm-2" d="M1000 732 C1150 726 1300 720 1450 718 C1610 715 1775 712 1960 708" stroke="var(--sk-pale-border)" stroke-width="3"/>
    </g>

    <g id="why-centre-ribbons-gust" fill="none" stroke-linecap="round" stroke-linejoin="round" visibility="hidden">
      <path id="why-centre-gl-0" d="M-120 694 C90 688 280 698 490 692 C700 686 880 692 985 676 C1005 630 1002 520 1008 410 C1012 332 1030 296 1110 294 C1225 292 1350 296 1445 294 C1590 290 1765 292 1960 288" stroke="var(--sk-accent)" stroke-width="5"/>
      <path id="why-centre-gl-1" d="M-120 708 C110 712 300 702 520 708 C725 714 895 704 996 686 C1016 642 1018 538 1022 428 C1026 350 1044 316 1122 314 C1235 312 1365 316 1458 312 C1605 308 1770 310 1960 306" stroke="var(--sk-accent)" stroke-width="4.5"/>
      <path id="why-centre-gl-2" d="M-120 702 C100 696 320 706 550 700 C780 694 940 702 1080 692 C1240 682 1390 684 1560 680 C1720 676 1840 672 1960 668" stroke="var(--sk-accent)" stroke-width="4.5"/>
      <path id="why-centre-gl-3" d="M998 278 C1120 274 1260 282 1392 278 C1530 274 1700 278 1960 272" stroke="var(--sk-accent-soft)" stroke-width="8"/>
      <path id="why-centre-gl-4" d="M998 330 C1125 326 1265 334 1400 330 C1540 326 1705 330 1960 326" stroke="var(--sk-accent)" stroke-width="4"/>
    </g>

    <g id="why-centre-far-coast">
      <path d="M960 724 C1010 718 1068 712 1140 714 C1210 716 1260 722 1340 722 C1430 722 1500 716 1590 718 C1685 720 1770 722 1920 718 V790 H960 Z" fill="var(--sk-pale)" stroke="var(--sk-pale-border)" stroke-width="2"/>
      <line x1="0" y1="724" x2="1040" y2="724" stroke="var(--sk-pale-border)" stroke-width="2.5"/>
    </g>

    <g id="why-centre-sea" clip-path="url(#why-centre-sea-clip)">
      <rect x="0" y="724" width="1240" height="140" fill="var(--sk-pale-strong)"/>

      <g id="why-centre-sea-far">
        <path d="M-160 734 Q-100 726 -40 734 T80 734 T200 734 T320 734 T440 734 T560 734 T680 734 T800 734 T920 734 T1040 734 T1160 734 T1280 734 T1400 734 V864 H-160 Z" fill="var(--sk-pale)" stroke="var(--sk-blue-line)" stroke-width="2.5"/>
        <path d="M80 740 H152 M298 738 H386 M526 742 H600 M748 738 H822 M958 742 H1014" fill="none" stroke="var(--sk-pale-border)" stroke-width="2.5" stroke-linecap="round"/>
      </g>

      <g id="why-centre-sea-mid1">
        <path d="M-160 756 Q-105 744 -50 756 T60 756 T170 756 T280 756 T390 756 T500 756 T610 756 T720 756 T830 756 T940 756 T1050 756 T1160 756 T1270 756 T1380 756 V864 H-160 Z" fill="var(--sk-pale-border)" stroke="var(--sk-blue-line)" stroke-width="3"/>
        <path id="why-centre-crest-1" d="M168 752 C178 742 194 742 204 750 C196 749 186 750 176 754 Z" fill="var(--sk-card)"/>
        <path id="why-centre-crest-2" d="M488 752 C500 740 518 740 528 749 C518 748 506 749 496 754 Z" fill="var(--sk-card)"/>
        <path id="why-centre-crest-3" d="M812 752 C824 740 842 741 852 750 C840 748 830 750 820 754 Z" fill="var(--sk-card)"/>
      </g>

      <g id="why-centre-pilings">
        <g id="why-centre-piling-1">
          <rect x="652" y="750" width="16" height="46" rx="4" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="3"/>
          <rect x="660" y="751" width="7" height="44" fill="var(--sk-blue-deep)"/>
          <line x1="652" y1="762" x2="668" y2="762" stroke="var(--sk-navy)" stroke-width="2"/>
        </g>
        <g id="why-centre-piling-2">
          <rect x="692" y="742" width="18" height="54" rx="4" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="3"/>
          <rect x="701" y="743" width="8" height="52" fill="var(--sk-blue-deep)"/>
          <line x1="692" y1="756" x2="710" y2="756" stroke="var(--sk-navy)" stroke-width="2"/>
          <line x1="692" y1="760" x2="710" y2="760" stroke="var(--sk-navy)" stroke-width="2"/>
        </g>
        <g id="why-centre-piling-3">
          <rect x="734" y="734" width="18" height="62" rx="4" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="3"/>
          <rect x="743" y="735" width="8" height="60" fill="var(--sk-blue-deep)"/>
          <line x1="734" y1="749" x2="752" y2="749" stroke="var(--sk-navy)" stroke-width="2"/>
        </g>
        <g id="why-centre-piling-4">
          <rect x="776" y="746" width="16" height="50" rx="4" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="3"/>
          <rect x="784" y="747" width="7" height="48" fill="var(--sk-blue-deep)"/>
        </g>
        <rect x="646" y="762" width="152" height="10" rx="3" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="2.5"/>
        <circle cx="660" cy="767" r="2.2" fill="var(--sk-navy)"/>
        <circle cx="701" cy="767" r="2.2" fill="var(--sk-navy)"/>
        <circle cx="743" cy="767" r="2.2" fill="var(--sk-navy)"/>
        <circle cx="784" cy="767" r="2.2" fill="var(--sk-navy)"/>
        <path d="M645 780 Q660 775 676 780 M684 780 Q701 774 718 780 M726 779 Q743 773 760 779 M768 781 Q784 776 800 781" fill="none" stroke="var(--sk-card)" stroke-width="3.5" stroke-linecap="round"/>
      </g>

      <g id="why-centre-sea-mid2">
        <path d="M-180 786 Q-120 768 -60 786 T60 786 T180 786 T300 786 T420 786 T540 786 T660 786 T780 786 T900 786 T1020 786 T1140 786 T1260 786 T1380 786 V864 H-180 Z" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="3.5"/>
        <path id="why-centre-crest-4" d="M270 779 C285 765 306 765 320 778 C306 774 290 776 278 782 Z" fill="var(--sk-card)"/>
        <path id="why-centre-crest-5" d="M622 779 C638 764 662 764 676 778 C660 774 644 776 632 782 Z" fill="var(--sk-card)"/>
        <path id="why-centre-crest-6" d="M890 778 C908 760 936 760 952 777 C936 772 918 774 902 781 Z" fill="var(--sk-card)"/>
        <path d="M120 798 H220 M420 802 H516 M760 798 H848" fill="none" stroke="var(--sk-pale-strong)" stroke-width="3" stroke-linecap="round"/>
      </g>

      <g id="why-centre-sea-front">
        <path d="M-180 822 Q-110 802 -40 822 T100 822 T240 822 T380 822 T520 822 T660 822 T800 822 T940 822 T1080 822 T1220 822 T1360 822 V864 H-180 Z" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="4"/>
        <path d="M-20 836 Q60 828 140 836 M280 840 Q370 832 460 840 M580 836 Q680 828 780 836 M860 840 Q940 832 1020 840" fill="none" stroke="var(--sk-blue-deep)" stroke-width="4" stroke-linecap="round"/>
        <path d="M402 820 C424 812 448 814 468 820 M702 818 C728 809 758 811 778 819" fill="none" stroke="var(--sk-pale)" stroke-width="3.5" stroke-linecap="round"/>
      </g>
    </g>

    <g id="why-centre-surf">
      <path d="M928 820 C938 800 962 794 980 804 C990 786 1018 784 1030 798 L1048 836 H922 Z" fill="var(--sk-card)" stroke="var(--sk-blue-line)" stroke-width="3" stroke-linejoin="round"/>
      <g id="why-centre-spray-burst" visibility="hidden">
        <path d="M936 782 C944 756 968 746 984 762 C992 742 1016 742 1024 764 C1012 762 996 768 986 778 C968 768 952 772 936 782 Z" fill="var(--sk-card)" stroke="var(--sk-blue-line)" stroke-width="2.5" stroke-linejoin="round"/>
        <circle cx="944" cy="738" r="5" fill="var(--sk-card)" stroke="var(--sk-blue-line)" stroke-width="2"/>
        <circle cx="972" cy="726" r="4" fill="var(--sk-card)" stroke="var(--sk-blue-line)" stroke-width="2"/>
        <circle cx="1006" cy="722" r="5.5" fill="var(--sk-card)" stroke="var(--sk-blue-line)" stroke-width="2"/>
        <circle cx="1028" cy="736" r="3.5" fill="var(--sk-card)" stroke="var(--sk-blue-line)" stroke-width="2"/>
      </g>
    </g>

    <g id="why-centre-left-islet">
      <path d="M0 782 C28 776 58 780 84 794 C100 804 114 824 116 864 H0 Z" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="4" stroke-linejoin="round"/>
      <path d="M0 808 C32 802 68 810 92 828 C104 838 112 850 116 864 H0 Z" fill="var(--sk-pale-strong)"/>
      <path d="M8 788 L30 784 L48 796 L32 808 L6 804 Z" fill="var(--sk-pale-border)" stroke="var(--sk-navy)" stroke-width="2.5" stroke-linejoin="round"/>
      <path d="M46 800 L68 796 L86 812 L74 824 L48 818 Z" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="2.5" stroke-linejoin="round"/>
    </g>

    <g id="why-centre-dune-back">
      <path d="M1040 778 C1130 742 1240 738 1340 752 C1440 766 1545 734 1665 738 C1765 740 1845 726 1920 732 V800 H1040 Z" fill="var(--sk-pale)" stroke="var(--sk-blue-line)" stroke-width="3.5" stroke-linejoin="round"/>
      <path d="M1110 756 C1175 748 1245 749 1310 758 M1520 752 C1585 742 1650 743 1715 749 M1765 744 C1820 737 1875 737 1918 740" fill="none" stroke="var(--sk-pale-border)" stroke-width="2.5" stroke-linecap="round"/>
      <g id="why-centre-bush-1">
        <path d="M1248 776 C1246 756 1262 742 1280 746 C1288 730 1314 730 1322 748 C1338 746 1350 758 1348 776 Z" fill="var(--sk-pale-strong)" stroke="var(--sk-blue-line)" stroke-width="3" stroke-linejoin="round"/>
        <path d="M1274 756 C1280 762 1282 768 1282 775 M1314 752 C1310 758 1308 766 1308 775" fill="none" stroke="var(--sk-blue-line)" stroke-width="2" stroke-linecap="round"/>
      </g>
      <g id="why-centre-bush-2">
        <path d="M1678 776 C1676 754 1694 740 1714 746 C1726 728 1756 728 1766 748 C1784 746 1798 758 1796 776 Z" fill="var(--sk-pale-strong)" stroke="var(--sk-blue-line)" stroke-width="3" stroke-linejoin="round"/>
        <path d="M1708 754 C1712 762 1714 768 1714 775 M1756 752 C1752 760 1750 768 1750 775" fill="none" stroke="var(--sk-blue-line)" stroke-width="2" stroke-linecap="round"/>
      </g>
    </g>

    <g id="why-centre-palms">
      <g id="why-centre-palm-left">
        <path id="why-centre-pl-trunk" d="M24 800 C24 750 32 708 50 676" fill="none" stroke="var(--sk-pale)" stroke-width="16" stroke-linecap="round"/>
        <path id="why-centre-pl-outline" d="M24 800 C24 750 32 708 50 676" fill="none" stroke="var(--sk-navy)" stroke-width="3.5" stroke-linecap="round"/>
        <g id="why-centre-pl-crown" transform="translate(50 676)">
          <g id="why-centre-pl-f-back">
            <path d="M0 0 C-18 -20 -44 -28 -68 -14 C-56 -8 -44 -12 -32 -4 C-22 -14 -12 -10 0 0 Z" fill="var(--sk-pale-strong)" stroke="var(--sk-blue-line)" stroke-width="2.5" stroke-linejoin="round"/>
            <path d="M0 0 C-8 -28 8 -48 30 -50 C26 -38 20 -30 22 -18 C14 -24 6 -16 0 0 Z" fill="var(--sk-pale-strong)" stroke="var(--sk-blue-line)" stroke-width="2.5" stroke-linejoin="round"/>
          </g>
          <g id="why-centre-pl-f-front">
            <path d="M0 0 C-24 -6 -50 4 -66 26 C-52 24 -40 16 -26 20 C-16 10 -8 8 0 0 Z" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="2.5" stroke-linejoin="round"/>
            <path d="M0 0 C18 -22 44 -24 60 -8 C46 -8 34 -12 24 -4 C16 -12 8 -8 0 0 Z" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="2.5" stroke-linejoin="round"/>
            <path d="M0 0 C22 -2 42 8 50 26 C38 20 28 12 18 16 C12 8 6 4 0 0 Z" fill="var(--sk-blue-line)" stroke="var(--sk-navy)" stroke-width="2.5" stroke-linejoin="round"/>
          </g>
          <circle cx="-6" cy="5" r="5.5" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="2"/>
          <circle cx="6" cy="6" r="5.5" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="2"/>
          <circle cx="0" cy="-2" r="5" fill="var(--sk-blue-deep)" stroke="var(--sk-navy)" stroke-width="2"/>
        </g>
      </g>

      <g id="why-centre-palm-mid">
        <path id="why-centre-pm-trunk" d="M1304 776 C1304 720 1316 668 1338 622" fill="none" stroke="var(--sk-pale)" stroke-width="15" stroke-linecap="round"/>
        <path id="why-centre-pm-outline" d="M1304 776 C1304 720 1316 668 1338 622" fill="none" stroke="var(--sk-blue-line)" stroke-width="3.5" stroke-linecap="round"/>
        <g id="why-centre-pm-crown" transform="translate(1338 622)">
          <g id="why-centre-pm-f-back">
            <path d="M0 0 C-18 -26 -42 -36 -66 -20 C-54 -14 -40 -16 -28 -8 C-18 -16 -8 -12 0 0 Z" fill="var(--sk-pale-strong)" stroke="var(--sk-blue-line)" stroke-width="2.5" stroke-linejoin="round"/>
            <path d="M0 0 C2 -32 24 -52 50 -48 C40 -36 30 -28 28 -16 C18 -24 8 -14 0 0 Z" fill="var(--sk-pale-strong)" stroke="var(--sk-blue-line)" stroke-width="2.5" stroke-linejoin="round"/>
          </g>
          <g id="why-centre-pm-f-front">
            <path d="M0 0 C-26 -8 -52 4 -64 28 C-50 24 -36 16 -24 20 C-14 10 -6 8 0 0 Z" fill="var(--sk-blue-line)" stroke="var(--sk-navy)" stroke-width="2.5" stroke-linejoin="round"/>
            <path d="M0 0 C22 -24 52 -24 72 -4 C56 -4 44 -10 30 -2 C22 -12 10 -8 0 0 Z" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="2.5" stroke-linejoin="round"/>
            <path d="M0 0 C26 2 50 18 62 40 C46 32 34 22 20 26 C14 14 8 8 0 0 Z" fill="var(--sk-blue-line)" stroke="var(--sk-navy)" stroke-width="2.5" stroke-linejoin="round"/>
            <path d="M0 0 C-10 18 -16 38 -8 56 C-4 42 4 30 0 18 C4 10 2 6 0 0 Z" fill="var(--sk-pale-border)" stroke="var(--sk-navy)" stroke-width="2.5" stroke-linejoin="round"/>
          </g>
          <circle cx="-5" cy="5" r="5" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="2"/>
          <circle cx="6" cy="5" r="5" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="2"/>
        </g>
      </g>

      <g id="why-centre-palm-right-1">
        <path id="why-centre-pr1-trunk" d="M1768 784 C1766 704 1784 622 1824 554" fill="none" stroke="var(--sk-pale)" stroke-width="20" stroke-linecap="round"/>
        <path id="why-centre-pr1-outline" d="M1768 784 C1766 704 1784 622 1824 554" fill="none" stroke="var(--sk-navy)" stroke-width="4" stroke-linecap="round"/>
        <g id="why-centre-pr1-crown" transform="translate(1824 554)">
          <g id="why-centre-pr1-f-back">
            <path d="M0 0 C-26 -30 -60 -42 -90 -24 C-72 -18 -54 -22 -40 -10 C-28 -22 -14 -14 0 0 Z" fill="var(--sk-pale-strong)" stroke="var(--sk-blue-line)" stroke-width="3" stroke-linejoin="round"/>
            <path d="M0 0 C-8 -40 12 -72 48 -78 C40 -58 28 -44 30 -28 C18 -38 8 -20 0 0 Z" fill="var(--sk-pale-strong)" stroke="var(--sk-blue-line)" stroke-width="3" stroke-linejoin="round"/>
            <path d="M0 0 C30 -34 72 -44 106 -22 C86 -16 66 -20 50 -8 C36 -20 18 -14 0 0 Z" fill="var(--sk-pale-strong)" stroke="var(--sk-blue-line)" stroke-width="3" stroke-linejoin="round"/>
          </g>
          <g id="why-centre-pr1-f-front">
            <path d="M0 0 C-30 -6 -62 12 -82 40 C-64 34 -46 22 -30 28 C-18 14 -8 10 0 0 Z" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="3" stroke-linejoin="round"/>
            <path d="M0 0 C28 -26 68 -24 94 2 C74 2 58 -8 40 2 C28 -12 14 -8 0 0 Z" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="3" stroke-linejoin="round"/>
            <path d="M0 0 C34 4 68 24 84 54 C64 42 46 28 28 32 C18 16 10 10 0 0 Z" fill="var(--sk-blue-line)" stroke="var(--sk-navy)" stroke-width="3" stroke-linejoin="round"/>
            <path d="M0 0 C-6 24 -4 50 12 72 C14 52 14 34 8 20 C6 10 2 6 0 0 Z" fill="var(--sk-blue-line)" stroke="var(--sk-navy)" stroke-width="3" stroke-linejoin="round"/>
          </g>
          <circle cx="-8" cy="7" r="7" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="2.5"/>
          <circle cx="8" cy="8" r="7" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="2.5"/>
          <circle cx="0" cy="-2" r="6.5" fill="var(--sk-blue-deep)" stroke="var(--sk-navy)" stroke-width="2.5"/>
        </g>
      </g>

      <g id="why-centre-palm-right-2">
        <path id="why-centre-pr2-trunk" d="M1858 788 C1860 738 1874 688 1898 648" fill="none" stroke="var(--sk-pale)" stroke-width="14" stroke-linecap="round"/>
        <path id="why-centre-pr2-outline" d="M1858 788 C1860 738 1874 688 1898 648" fill="none" stroke="var(--sk-navy)" stroke-width="3.5" stroke-linecap="round"/>
        <g id="why-centre-pr2-crown" transform="translate(1898 648)">
          <g id="why-centre-pr2-f-back">
            <path d="M0 0 C-22 -24 -46 -30 -70 -14 C-56 -8 -44 -12 -32 -4 C-20 -14 -10 -10 0 0 Z" fill="var(--sk-pale-strong)" stroke="var(--sk-blue-line)" stroke-width="2.5" stroke-linejoin="round"/>
            <path d="M0 0 C6 -30 28 -48 52 -42 C42 -32 32 -24 28 -14 C18 -20 8 -12 0 0 Z" fill="var(--sk-pale-strong)" stroke="var(--sk-blue-line)" stroke-width="2.5" stroke-linejoin="round"/>
          </g>
          <g id="why-centre-pr2-f-front">
            <path d="M0 0 C-24 -2 -48 12 -62 34 C-48 28 -34 18 -22 22 C-12 12 -6 8 0 0 Z" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="2.5" stroke-linejoin="round"/>
            <path d="M0 0 C20 -16 48 -14 66 8 C52 6 40 -2 26 4 C18 -6 8 -4 0 0 Z" fill="var(--sk-blue-line)" stroke="var(--sk-navy)" stroke-width="2.5" stroke-linejoin="round"/>
          </g>
          <circle cx="-5" cy="5" r="5" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="2"/>
          <circle cx="5" cy="6" r="5" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="2"/>
        </g>
      </g>
    </g>

    <g id="why-centre-promenade">
      <g id="why-centre-railing" fill="none" stroke-linecap="round">
        <line x1="1064" y1="744" x2="1912" y2="744" stroke="var(--sk-blue-line)" stroke-width="4.5"/>
        <line x1="1064" y1="758" x2="1912" y2="758" stroke="var(--sk-pale-border)" stroke-width="2.5"/>
        <line x1="1064" y1="770" x2="1912" y2="770" stroke="var(--sk-pale-border)" stroke-width="2.5"/>
      </g>

      <rect x="1038" y="776" width="882" height="88" fill="var(--sk-pale-strong)"/>
      <rect x="1026" y="776" width="894" height="22" rx="4" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="4"/>
      <line x1="1038" y1="818" x2="1920" y2="818" stroke="var(--sk-pale-border)" stroke-width="2.5"/>
      <path d="M1196 776 V798 M1346 776 V798 M1496 776 V798 M1646 776 V798 M1796 776 V798" stroke="var(--sk-pale-border)" stroke-width="2.5"/>
      <rect x="1038" y="798" width="882" height="66" fill="none" stroke="var(--sk-navy)" stroke-width="4"/>

      <g id="why-centre-weep-holes">
        <circle cx="1220" cy="838" r="6.5" fill="var(--sk-blue-deep)" stroke="var(--sk-navy)" stroke-width="2.5"/>
        <circle cx="1450" cy="838" r="6.5" fill="var(--sk-blue-deep)" stroke="var(--sk-navy)" stroke-width="2.5"/>
        <circle cx="1680" cy="838" r="6.5" fill="var(--sk-blue-deep)" stroke="var(--sk-navy)" stroke-width="2.5"/>
        <circle cx="1860" cy="838" r="6.5" fill="var(--sk-blue-deep)" stroke="var(--sk-navy)" stroke-width="2.5"/>
      </g>

      <g id="why-centre-bollard">
        <ellipse cx="1068" cy="790" rx="18" ry="4" fill="var(--sk-pale-border)" opacity="0.6"/>
        <rect x="1054" y="782" width="28" height="8" rx="2" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="2.5"/>
        <rect x="1059" y="758" width="18" height="24" rx="2" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="2.5"/>
        <rect x="1056" y="754" width="24" height="8" rx="4" fill="var(--sk-blue-deep)" stroke="var(--sk-navy)" stroke-width="2.5"/>
        <rect x="1061" y="762" width="5" height="16" fill="var(--sk-blue-line)"/>
      </g>

      <g id="why-centre-riprap">
        <path d="M948 864 L962 824 L1002 812 L1038 828 L1046 864 Z" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="3.5" stroke-linejoin="round"/>
        <path d="M982 818 L1002 812 L1038 828 L1026 864 L986 864 Z" fill="var(--sk-pale-border)"/>
        <path d="M982 818 L1004 834 L992 858" fill="none" stroke="var(--sk-navy)" stroke-width="2"/>
        <path d="M976 822 L992 786 L1026 776 L1054 794 L1048 826 L998 830 Z" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="3.5" stroke-linejoin="round"/>
        <path d="M1012 780 L1026 776 L1054 794 L1048 826 L1022 824 Z" fill="var(--sk-pale-strong)"/>
        <path d="M1016 822 L1036 798 L1068 802 L1086 828 L1068 864 L1020 864 Z" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="3.5" stroke-linejoin="round"/>
        <path d="M1050 800 L1068 802 L1086 828 L1068 864 L1048 852 Z" fill="var(--sk-pale-border)"/>
        <path d="M926 864 L938 842 L968 836 L986 854 L980 864 Z" fill="var(--sk-pale-border)" stroke="var(--sk-navy)" stroke-width="3" stroke-linejoin="round"/>
        <path d="M1052 798 L1064 776 L1096 774 L1116 794 L1106 816 L1062 814 Z" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="3" stroke-linejoin="round"/>
      </g>
    </g>

    <g id="why-centre-grass" fill="none" stroke-linecap="round">
      <g id="why-centre-grass-left" transform="translate(46 792)">
        <path d="M0 0 C0 -14 4 -24 10 -30 M-6 0 C-10 -14 -12 -24 -8 -32 M6 0 C12 -12 20 -20 28 -24 M-10 0 C-18 -10 -24 -16 -28 -18" stroke="var(--sk-blue-line)" stroke-width="3"/>
      </g>
      <g id="why-centre-grass-1" transform="translate(1110 775)">
        <path d="M0 0 C-2 -18 2 -32 10 -40 M-6 0 C-12 -16 -16 -26 -14 -36 M6 0 C14 -14 24 -22 32 -26 M2 0 C6 -16 14 -26 24 -32" stroke="var(--sk-blue-line)" stroke-width="3"/>
      </g>
      <g id="why-centre-grass-2" transform="translate(1248 775)">
        <path d="M0 0 C2 -16 10 -28 18 -34 M-6 0 C-10 -14 -12 -22 -8 -30 M6 0 C16 -12 26 -18 34 -22" stroke="var(--sk-blue-line)" stroke-width="2.8"/>
      </g>
      <g id="why-centre-grass-3" transform="translate(1426 775)">
        <path d="M0 0 C2 -18 8 -30 16 -36 M-6 0 C-12 -14 -12 -24 -6 -30 M6 0 C14 -12 24 -18 34 -20" stroke="var(--sk-blue-line)" stroke-width="2.8"/>
      </g>
      <g id="why-centre-grass-4" transform="translate(1816 775)">
        <path d="M0 0 C0 -20 6 -34 16 -42 M-6 0 C-12 -16 -14 -28 -8 -36 M6 0 C16 -14 26 -22 36 -26 M12 0 C22 -10 34 -14 42 -14" stroke="var(--sk-blue-line)" stroke-width="3"/>
      </g>
    </g>

    <g id="why-centre-clock">
      <ellipse cx="1152" cy="831" rx="52" ry="9" fill="var(--sk-pale-border)" opacity="0.55"/>

      <g id="why-centre-clock-stand">
        <rect x="1116" y="794" width="72" height="36" rx="4" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="3.5"/>
        <rect x="1152" y="796" width="34" height="32" fill="var(--sk-pale-strong)"/>
        <rect x="1124" y="786" width="56" height="10" rx="2" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="3"/>
        <path d="M1132 786 L1142 764 V786 Z M1172 786 L1162 764 V786 Z" fill="var(--sk-blue-deep)" stroke="var(--sk-navy)" stroke-width="2.5" stroke-linejoin="round"/>
        <circle cx="1132" cy="791" r="2.6" fill="var(--sk-card)"/>
        <circle cx="1172" cy="791" r="2.6" fill="var(--sk-card)"/>
        <rect x="1142" y="590" width="20" height="196" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="3.5"/>
        <rect x="1152" y="592" width="9" height="192" fill="var(--sk-pale-strong)"/>
        <rect x="1136" y="586" width="32" height="14" rx="4" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="3"/>
      </g>

      <g id="why-centre-clock-crown">
        <rect x="1145" y="357" width="14" height="14" rx="2" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="3"/>
        <rect x="1136" y="349" width="32" height="11" rx="4" fill="var(--sk-blue-deep)" stroke="var(--sk-navy)" stroke-width="3"/>
        <line x1="1144" y1="354" x2="1160" y2="354" stroke="var(--sk-blue-line)" stroke-width="2"/>
        <rect x="1032" y="473" width="10" height="14" rx="3" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="2.5"/>
        <rect x="1262" y="473" width="10" height="14" rx="3" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="2.5"/>
      </g>

      <circle cx="1152" cy="480" r="112" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="4.5"/>
      <circle cx="1152" cy="480" r="100" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="3"/>
      <circle cx="1152" cy="480" r="90" fill="var(--sk-card)" stroke="var(--sk-pale-border)" stroke-width="2"/>

      <g id="why-centre-clock-sweep" visibility="hidden" clip-path="url(#why-centre-dial-clip)">
        <path id="why-centre-clock-sector" d="M1152 480 Z" fill="var(--sk-pale-strong)"/>
        <path id="why-centre-clock-arc" d="M1152 394" fill="none" stroke="var(--sk-blue-mid)" stroke-width="9" stroke-linecap="butt"/>
      </g>

      <g id="why-centre-clock-ticks"></g>

      <g id="why-centre-clock-hand" transform="translate(1152 480) rotate(0)">
        <polygon points="0,-76 6,4 0,20 -6,4" fill="var(--sk-navy)" stroke="var(--sk-navy)" stroke-width="2" stroke-linejoin="round"/>
        <circle cx="0" cy="0" r="9.5" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="3"/>
        <circle cx="0" cy="0" r="3.5" fill="var(--sk-card)"/>
      </g>

      <g id="why-centre-clock-plate">
        <rect x="1028" y="612" width="248" height="62" rx="12" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="3.5"/>
        <circle cx="1044" cy="643" r="3.2" fill="var(--sk-pale-border)" stroke="var(--sk-navy)" stroke-width="1.5"/>
        <circle cx="1260" cy="643" r="3.2" fill="var(--sk-pale-border)" stroke="var(--sk-navy)" stroke-width="1.5"/>
        <text x="1152" y="657" text-anchor="middle" font-family="inherit" font-weight="650" fill="var(--sk-navy)"><tspan font-size="56">1</tspan><tspan font-size="42"> minute</tspan></text>
      </g>
    </g>

    <g id="why-centre-mast">
      <ellipse cx="1385" cy="832" rx="58" ry="10" fill="var(--sk-pale-border)" opacity="0.55"/>

      <g id="why-centre-mast-footing">
        <rect x="1344" y="792" width="82" height="40" rx="5" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="4"/>
        <rect x="1385" y="794" width="39" height="36" fill="var(--sk-pale-strong)"/>
        <rect x="1352" y="782" width="66" height="12" rx="3" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="3.5"/>
        <path d="M1360 782 L1373 748 V782 Z M1410 782 L1397 748 V782 Z" fill="var(--sk-blue-deep)" stroke="var(--sk-navy)" stroke-width="3" stroke-linejoin="round"/>
        <circle cx="1361" cy="788" r="2.8" fill="var(--sk-card)"/>
        <circle cx="1409" cy="788" r="2.8" fill="var(--sk-card)"/>
        <circle cx="1374" cy="788" r="2.4" fill="var(--sk-card)"/>
        <circle cx="1396" cy="788" r="2.4" fill="var(--sk-card)"/>
      </g>

      <polygon points="1373,782 1378,266 1392,266 1397,782" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="4.5" stroke-linejoin="round"/>
      <polygon points="1385,782 1385,266 1391,266 1396,782" fill="var(--sk-pale-strong)"/>
      <polygon points="1373,782 1378,266 1392,266 1397,782" fill="none" stroke="var(--sk-navy)" stroke-width="4.5" stroke-linejoin="round"/>

      <g id="why-centre-mast-collars">
        <rect x="1370" y="704" width="30" height="10" rx="2" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="2.5"/>
        <rect x="1372" y="576" width="26" height="10" rx="2" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="2.5"/>
        <rect x="1374" y="438" width="22" height="10" rx="2" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="2.5"/>
      </g>

      <g id="why-centre-mast-rungs"></g>

      <g id="why-centre-mast-finial">
        <rect x="1374" y="262" width="22" height="10" rx="3" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="3"/>
        <path d="M1376 262 A9 9 0 0 1 1394 262 Z" fill="var(--sk-blue-deep)" stroke="var(--sk-navy)" stroke-width="3"/>
        <line x1="1385" y1="246" x2="1385" y2="254" stroke="var(--sk-navy)" stroke-width="3.5" stroke-linecap="round"/>
      </g>
    </g>

    <g id="why-centre-windsock-assembly">
      <g id="why-centre-swivel">
        <rect x="1373" y="290" width="24" height="28" rx="4" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="3"/>
        <rect x="1370" y="290" width="30" height="6" rx="2" fill="var(--sk-blue-deep)" stroke="var(--sk-navy)" stroke-width="2.5"/>
        <rect x="1370" y="312" width="30" height="6" rx="2" fill="var(--sk-blue-deep)" stroke="var(--sk-navy)" stroke-width="2.5"/>
        <line x1="1397" y1="304" x2="1418" y2="304" stroke="var(--sk-navy)" stroke-width="4.5" stroke-linecap="round"/>
        <line x1="1395" y1="338" x2="1414" y2="306" stroke="var(--sk-navy)" stroke-width="3" stroke-linecap="round"/>
        <circle cx="1418" cy="304" r="5" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2.8"/>
      </g>

      <g id="why-centre-sock-wake" fill="none" stroke-linecap="round">
        <path id="why-centre-sw-0" d="M1784 402 C1818 398 1848 408 1880 400" stroke="var(--sk-pale-border)" stroke-width="3"/>
        <path id="why-centre-sw-1" d="M1786 416 C1826 412 1854 422 1894 416" stroke="var(--sk-blue-line)" stroke-width="3"/>
        <path id="why-centre-sw-2" d="M1780 430 C1814 428 1842 436 1872 430" stroke="var(--sk-pale-border)" stroke-width="2.5"/>
      </g>

      <g id="why-centre-sock-bridle">
        <line x1="1418" y1="304" x2="1434" y2="268" stroke="var(--sk-navy)" stroke-width="3" stroke-linecap="round"/>
        <line x1="1418" y1="304" x2="1434" y2="340" stroke="var(--sk-navy)" stroke-width="3" stroke-linecap="round"/>
        <ellipse id="why-centre-sock-throat" cx="1434" cy="304" rx="11" ry="37" fill="var(--sk-blue-deep)" stroke="var(--sk-navy)" stroke-width="4"/>
      </g>

      <g id="why-centre-sock-bands">
        <polygon id="why-centre-sb-0" points="1434,267 1506,282 1506,348 1434,341" fill="var(--sk-accent)" stroke="var(--sk-navy)" stroke-width="4" stroke-linejoin="round"/>
        <polygon id="why-centre-ss-0" points="1434,322 1506,331 1506,348 1434,341" fill="var(--sk-navy)" opacity="0.18"/>
        <polygon id="why-centre-sb-1" points="1506,282 1578,302 1578,360 1506,348" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="4" stroke-linejoin="round"/>
        <polygon id="why-centre-ss-1" points="1506,331 1578,345 1578,360 1506,348" fill="var(--sk-pale-strong)"/>
        <polygon id="why-centre-sb-2" points="1578,302 1648,326 1648,376 1578,360" fill="var(--sk-accent)" stroke="var(--sk-navy)" stroke-width="4" stroke-linejoin="round"/>
        <polygon id="why-centre-ss-2" points="1578,345 1648,362 1648,376 1578,360" fill="var(--sk-navy)" opacity="0.18"/>
        <polygon id="why-centre-sb-3" points="1648,326 1716,352 1716,396 1648,376" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="4" stroke-linejoin="round"/>
        <polygon id="why-centre-ss-3" points="1648,362 1716,383 1716,396 1648,376" fill="var(--sk-pale-strong)"/>
        <polygon id="why-centre-sb-4" points="1716,352 1782,380 1782,418 1716,396" fill="var(--sk-accent)" stroke="var(--sk-navy)" stroke-width="4" stroke-linejoin="round"/>
        <polygon id="why-centre-ss-4" points="1716,383 1782,407 1782,418 1716,396" fill="var(--sk-navy)" opacity="0.18"/>
        <ellipse id="why-centre-sock-tail" cx="1782" cy="399" rx="7" ry="19" fill="var(--sk-accent-soft)" stroke="var(--sk-navy)" stroke-width="3.5"/>
      </g>

      <g id="why-centre-sock-hoop-front">
        <path d="M1434 267 A11 37 0 0 0 1434 341" fill="none" stroke="var(--sk-navy)" stroke-width="4.5" stroke-linecap="round"/>
      </g>
      <g id="why-centre-sock-grommets"></g>
    </g>

    <g id="why-centre-board">
      <ellipse cx="1585" cy="831" rx="134" ry="11" fill="var(--sk-pale-border)" opacity="0.55"/>

      <g id="why-centre-board-structure">
        <rect x="1464" y="794" width="62" height="36" rx="4" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="3.5"/>
        <rect x="1495" y="796" width="29" height="32" fill="var(--sk-pale-strong)"/>
        <rect x="1471" y="786" width="48" height="10" rx="2" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="3"/>
        <circle cx="1479" cy="791" r="2.4" fill="var(--sk-card)"/>
        <circle cx="1511" cy="791" r="2.4" fill="var(--sk-card)"/>

        <rect x="1644" y="794" width="62" height="36" rx="4" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="3.5"/>
        <rect x="1675" y="796" width="29" height="32" fill="var(--sk-pale-strong)"/>
        <rect x="1651" y="786" width="48" height="10" rx="2" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="3"/>
        <circle cx="1659" cy="791" r="2.4" fill="var(--sk-card)"/>
        <circle cx="1691" cy="791" r="2.4" fill="var(--sk-card)"/>

        <line x1="1504" y1="736" x2="1666" y2="736" stroke="var(--sk-blue-deep)" stroke-width="7" stroke-linecap="round"/>
        <line x1="1502" y1="780" x2="1552" y2="736" stroke="var(--sk-blue-band)" stroke-width="5" stroke-linecap="round"/>
        <line x1="1668" y1="780" x2="1618" y2="736" stroke="var(--sk-blue-band)" stroke-width="5" stroke-linecap="round"/>

        <rect x="1486" y="712" width="18" height="74" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="3.5"/>
        <rect x="1495" y="714" width="8" height="70" fill="var(--sk-blue-deep)"/>
        <rect x="1666" y="712" width="18" height="74" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="3.5"/>
        <rect x="1675" y="714" width="8" height="70" fill="var(--sk-blue-deep)"/>

        <rect x="1481" y="710" width="28" height="12" rx="3" fill="var(--sk-navy)"/>
        <rect x="1661" y="710" width="28" height="12" rx="3" fill="var(--sk-navy)"/>
      </g>

      <g id="why-centre-board-face">
        <path d="M1440 544 H1730 L1722 532 H1448 Z" fill="var(--sk-blue-deep)" stroke="var(--sk-navy)" stroke-width="3.5" stroke-linejoin="round"/>
        <rect x="1447" y="544" width="276" height="172" rx="14" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="4.5"/>
        <rect x="1461" y="558" width="248" height="144" rx="8" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="3"/>
        <rect x="1469" y="566" width="232" height="128" rx="5" fill="none" stroke="var(--sk-pale-border)" stroke-width="2"/>

        <circle cx="1478" cy="575" r="4" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="1.8"/>
        <line x1="1475.5" y1="575" x2="1480.5" y2="575" stroke="var(--sk-navy)" stroke-width="1.5"/>
        <circle cx="1692" cy="575" r="4" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="1.8"/>
        <line x1="1689.5" y1="575" x2="1694.5" y2="575" stroke="var(--sk-navy)" stroke-width="1.5"/>
        <circle cx="1478" cy="685" r="4" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="1.8"/>
        <line x1="1475.5" y1="685" x2="1480.5" y2="685" stroke="var(--sk-navy)" stroke-width="1.5"/>
        <circle cx="1692" cy="685" r="4" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="1.8"/>
        <line x1="1689.5" y1="685" x2="1694.5" y2="685" stroke="var(--sk-navy)" stroke-width="1.5"/>

        <text x="1585" y="630" text-anchor="middle" font-family="inherit" font-weight="650" font-size="68" fill="var(--sk-navy)">64</text>
        <text x="1585" y="680" text-anchor="middle" font-family="inherit" font-weight="650" font-size="44" fill="var(--sk-navy)">knots</text>
      </g>
    </g>

    <g id="why-centre-schematic">
      <rect x="108" y="788" width="246" height="58" rx="12" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="3.5"/>
      <text x="231" y="831" text-anchor="middle" font-family="inherit" font-weight="650" font-size="40" fill="var(--sk-navy)">Schematic</text>
    </g>
  </g>
</svg>
`;

JavaScript
FILE: scene.js
Scene.register('why-centre', {
  _state: null,

  _ns: 'http://www.w3.org/2000/svg',

  _el(tag, attrs, parent) {
    const node = document.createElementNS(this._ns, tag);
    if (attrs) {
      for (const key in attrs) {
        node.setAttribute(key, String(attrs[key]));
      }
    }
    if (parent) parent.appendChild(node);
    return node;
  },

  _smoothstep(edge0, edge1, x) {
    const t = Math.max(0, Math.min(1, (x - edge0) / (edge1 - edge0)));
    return t * t * (3 - 2 * t);
  },

  _gustAtX(x, frontX, enable) {
    if (enable <= 0.001) return 0;
    const d = frontX - x;
    const sigma = d < 0 ? 115 : 235;
    const raw = Math.exp(-((d * d) / (sigma * sigma)));
    return raw * enable;
  },

  _describeArc(cx, cy, r, frac) {
    const clamped = Math.max(0.0001, Math.min(0.9999, frac));
    const endAngle = clamped * Math.PI * 2 - Math.PI / 2;
    const sx = cx;
    const sy = cy - r;
    const ex = cx + r * Math.cos(endAngle);
    const ey = cy + r * Math.sin(endAngle);
    const largeArc = clamped > 0.5 ? 1 : 0;
    return `M${sx.toFixed(1)} ${sy.toFixed(1)} A${r} ${r} 0 ${largeArc} 1 ${ex.toFixed(1)} ${ey.toFixed(1)}`;
  },

  _describeSector(cx, cy, r, frac) {
    if (frac <= 0.0005) return `M${cx} ${cy} Z`;
    if (frac >= 0.999) {
      return `M${cx} ${cy - r} A${r} ${r} 0 1 1 ${(cx - 0.1).toFixed(1)} ${cy - r} Z`;
    }
    const arc = this._describeArc(cx, cy, r, frac);
    return `M${cx} ${cy} L${cx} ${cy - r} ${arc.slice(arc.indexOf('A'))} Z`;
  },

  _buildStaticDetails(root) {
    const ticksGroup = root.querySelector('#why-centre-clock-ticks');
    if (ticksGroup && ticksGroup.children.length === 0) {
      const cx = 1152;
      const cy = 480;
      for (let i = 0; i < 60; i++) {
        const angle = (i / 60) * Math.PI * 2 - Math.PI / 2;
        const isMajor = i % 5 === 0;
        const isQuarter = i % 15 === 0;
        const rOut = 87;
        const rIn = isQuarter ? 69 : isMajor ? 73 : 80;
        const x1 = cx + rIn * Math.cos(angle);
        const y1 = cy + rIn * Math.sin(angle);
        const x2 = cx + rOut * Math.cos(angle);
        const y2 = cy + rOut * Math.sin(angle);
        this._el('line', {
          x1: x1.toFixed(1),
          y1: y1.toFixed(1),
          x2: x2.toFixed(1),
          y2: y2.toFixed(1),
          stroke: isMajor ? 'var(--sk-navy)' : 'var(--sk-pale-border)',
          'stroke-width': isQuarter ? '5' : isMajor ? '3.5' : '2',
          'stroke-linecap': 'round',
        }, ticksGroup);
      }
    }

    const railGroup = root.querySelector('#why-centre-railing');
    if (railGroup && railGroup.querySelectorAll('rect').length === 0) {
      const postXs = [1066, 1210, 1344, 1446, 1585, 1732, 1882];
      for (let i = 0; i < postXs.length; i++) {
        this._el('rect', {
          x: postXs[i] - 4,
          y: 742,
          width: 8,
          height: 36,
          rx: 2,
          fill: 'var(--sk-pale)',
          stroke: 'var(--sk-blue-line)',
          'stroke-width': 2.5,
        }, railGroup);
        this._el('circle', {
          cx: postXs[i],
          cy: 744,
          r: 3,
          fill: 'var(--sk-blue-line)',
        }, railGroup);
      }
    }

    const rungsGroup = root.querySelector('#why-centre-mast-rungs');
    if (rungsGroup && rungsGroup.children.length === 0) {
      for (let i = 0; i < 8; i++) {
        const y = 736 - i * 38;
        const side = i % 2 === 0 ? -1 : 1;
        const xBase = 1385 + side * 8;
        const xEnd = 1385 + side * 24;
        this._el('path', {
          d: `M${xBase} ${y} H${xEnd} V${y - 6}`,
          fill: 'none',
          stroke: 'var(--sk-blue-line)',
          'stroke-width': 2.8,
          'stroke-linecap': 'round',
          'stroke-linejoin': 'round',
        }, rungsGroup);
      }
    }

    const grommetsGroup = root.querySelector('#why-centre-sock-grommets');
    if (grommetsGroup && grommetsGroup.children.length === 0) {
      for (let i = 0; i < 7; i++) {
        const frac = i / 6;
        const ang = -Math.PI / 2 + frac * Math.PI;
        const gx = 1434 - 10 * Math.cos(ang);
        const gy = 304 + 34 * Math.sin(ang);
        this._el('circle', {
          cx: gx.toFixed(1),
          cy: gy.toFixed(1),
          r: 2.6,
          fill: 'var(--sk-card)',
          stroke: 'var(--sk-navy)',
          'stroke-width': 1.8,
        }, grommetsGroup);
      }
    }

    const palms = [
      { id: '#why-centre-palm-left', bx: 24, by: 800, h: 124, w: 16, segs: 6, stroke: 'var(--sk-navy)' },
      { id: '#why-centre-palm-mid', bx: 1304, by: 776, h: 154, w: 15, segs: 7, stroke: 'var(--sk-blue-line)' },
      { id: '#why-centre-palm-right-1', bx: 1768, by: 784, h: 230, w: 20, segs: 9, stroke: 'var(--sk-navy)' },
      { id: '#why-centre-palm-right-2', bx: 1858, by: 788, h: 140, w: 14, segs: 6, stroke: 'var(--sk-navy)' },
    ];
    for (let p = 0; p < palms.length; p++) {
      const cfg = palms[p];
      const pg = root.querySelector(cfg.id);
      if (pg && !pg.querySelector('[data-bark="1"]')) {
        const bg = this._el('g', { 'data-bark': '1', fill: 'none', stroke: cfg.stroke, 'stroke-width': 2, 'stroke-linecap': 'round' });
        const crown = pg.querySelector('[id$="-crown"]');
        pg.insertBefore(bg, crown);
        for (let s = 1; s < cfg.segs; s++) {
          this._el('line', { x1: cfg.bx, y1: cfg.by, x2: cfg.bx + 6, y2: cfg.by }, bg);
        }
      }
    }
  },

  setup(api) {
    const root = api.slide;
    this._buildStaticDetails(root);

    const calmIds = [
      { id: '#why-centre-rl-0', seg: 170, speed: 240, phase: 0.0 },
      { id: '#why-centre-rl-1', seg: 220, speed: 280, phase: 0.34 },
      { id: '#why-centre-rl-2', seg: 150, speed: 210, phase: 0.72 },
      { id: '#why-centre-ru-0', seg: 165, speed: 260, phase: 0.08 },
      { id: '#why-centre-ru-1', seg: 205, speed: 295, phase: 0.42 },
      { id: '#why-centre-ru-2', seg: 175, speed: 270, phase: 0.78 },
      { id: '#why-centre-ru-3', seg: 155, speed: 245, phase: 0.22 },
      { id: '#why-centre-ru-4', seg: 140, speed: 225, phase: 0.61 },
      { id: '#why-centre-rm-0', seg: 160, speed: 230, phase: 0.16 },
      { id: '#why-centre-rm-1', seg: 190, speed: 255, phase: 0.52 },
      { id: '#why-centre-rm-2', seg: 145, speed: 215, phase: 0.86 },
    ];
    const calmRibbons = [];
    for (let i = 0; i < calmIds.length; i++) {
      const item = calmIds[i];
      const node = root.querySelector(item.id);
      if (node) {
        const len = node.getTotalLength();
        node.setAttribute('stroke-dasharray', `${item.seg} ${len.toFixed(1)}`);
        calmRibbons.push({ node, len, seg: item.seg, speed: item.speed, phase: item.phase });
      }
    }

    const gustDefs = [
      { id: '#why-centre-gl-0', seg: 320, delay: 0.0 },
      { id: '#why-centre-gl-1', seg: 290, delay: 0.07 },
      { id: '#why-centre-gl-2', seg: 350, delay: 0.03 },
      { id: '#why-centre-gl-3', seg: 310, delay: 0.12 },
      { id: '#why-centre-gl-4', seg: 260, delay: 0.15 },
    ];
    const gustRibbons = [];
    for (let i = 0; i < gustDefs.length; i++) {
      const g = gustDefs[i];
      const node = root.querySelector(g.id);
      if (node) {
        const len = node.getTotalLength();
        node.setAttribute('stroke-dasharray', `${g.seg} ${(len + 200).toFixed(1)}`);
        gustRibbons.push({ node, len, seg: g.seg, delay: g.delay });
      }
    }

    const sockBands = [];
    for (let i = 0; i < 5; i++) {
      sockBands.push({
        main: root.querySelector(`#why-centre-sb-${i}`),
        shade: root.querySelector(`#why-centre-ss-${i}`),
      });
    }

    const palmCfg = [
      {
        id: '#why-centre-palm-left',
        bx: 24, by: 800, baseLean: 24, gustLean: 22, h: 124, w: 16, segs: 6,
        trunk: root.querySelector('#why-centre-pl-trunk'),
        outline: root.querySelector('#why-centre-pl-outline'),
        crown: root.querySelector('#why-centre-pl-crown'),
        fBack: root.querySelector('#why-centre-pl-f-back'),
        fFront: root.querySelector('#why-centre-pl-f-front'),
        phase: 0.2,
      },
      {
        id: '#why-centre-palm-mid',
        bx: 1304, by: 776, baseLean: 32, gustLean: 26, h: 154, w: 15, segs: 7,
        trunk: root.querySelector('#why-centre-pm-trunk'),
        outline: root.querySelector('#why-centre-pm-outline'),
        crown: root.querySelector('#why-centre-pm-crown'),
        fBack: root.querySelector('#why-centre-pm-f-back'),
        fFront: root.querySelector('#why-centre-pm-f-front'),
        phase: 1.4,
      },
      {
        id: '#why-centre-palm-right-1',
        bx: 1768, by: 784, baseLean: 52, gustLean: 40, h: 230, w: 20, segs: 9,
        trunk: root.querySelector('#why-centre-pr1-trunk'),
        outline: root.querySelector('#why-centre-pr1-outline'),
        crown: root.querySelector('#why-centre-pr1-crown'),
        fBack: root.querySelector('#why-centre-pr1-f-back'),
        fFront: root.querySelector('#why-centre-pr1-f-front'),
        phase: 2.3,
      },
      {
        id: '#why-centre-palm-right-2',
        bx: 1858, by: 788, baseLean: 38, gustLean: 28, h: 140, w: 14, segs: 6,
        trunk: root.querySelector('#why-centre-pr2-trunk'),
        outline: root.querySelector('#why-centre-pr2-outline'),
        crown: root.querySelector('#why-centre-pr2-crown'),
        fBack: root.querySelector('#why-centre-pr2-f-back'),
        fFront: root.querySelector('#why-centre-pr2-f-front'),
        phase: 3.1,
      },
    ];
    for (let i = 0; i < palmCfg.length; i++) {
      const pg = root.querySelector(palmCfg[i].id);
      palmCfg[i].barkLines = pg ? pg.querySelectorAll('[data-bark="1"] line') : [];
    }

    const grassCfg = [
      { node: root.querySelector('#why-centre-grass-left'), x: 46, y: 792, base: 4, amp: 5, gust: 22, p: 0.4 },
      { node: root.querySelector('#why-centre-grass-1'), x: 1110, y: 775, base: 6, amp: 6, gust: 24, p: 1.1 },
      { node: root.querySelector('#why-centre-grass-2'), x: 1248, y: 775, base: 6, amp: 6, gust: 22, p: 1.9 },
      { node: root.querySelector('#why-centre-grass-3'), x: 1426, y: 775, base: 7, amp: 5, gust: 24, p: 2.7 },
      { node: root.querySelector('#why-centre-grass-4'), x: 1816, y: 775, base: 8, amp: 6, gust: 26, p: 3.4 },
    ];

    const wakePaths = [
      root.querySelector('#why-centre-sw-0'),
      root.querySelector('#why-centre-sw-1'),
      root.querySelector('#why-centre-sw-2'),
    ];

    this._state = {
      step: 1,
      calmRibbons,
      gustRibbons,
      gustGroup: root.querySelector('#why-centre-ribbons-gust'),
      sprayBurst: root.querySelector('#why-centre-spray-burst'),
      sockBands,
      sockTail: root.querySelector('#why-centre-sock-tail'),
      sockThroat: root.querySelector('#why-centre-sock-throat'),
      swivel: root.querySelector('#why-centre-swivel'),
      wakePaths,
      palms: palmCfg,
      grass: grassCfg,
      clouds: [
        { node: root.querySelector('#why-centre-cloud-1'), speed: 3.2, span: 120, off: 0 },
        { node: root.querySelector('#why-centre-cloud-2'), speed: 4.5, span: 140, off: 30 },
        { node: root.querySelector('#why-centre-cloud-3'), speed: 2.6, span: 100, off: 60 },
        { node: root.querySelector('#why-centre-cloud-4'), speed: 3.8, span: 120, off: 15 },
      ],
      seaFar: root.querySelector('#why-centre-sea-far'),
      seaMid1: root.querySelector('#why-centre-sea-mid1'),
      seaMid2: root.querySelector('#why-centre-sea-mid2'),
      seaFront: root.querySelector('#why-centre-sea-front'),
      crests: [
        { node: root.querySelector('#why-centre-crest-1'), x: 186, y: 752 },
        { node: root.querySelector('#why-centre-crest-2'), x: 508, y: 752 },
        { node: root.querySelector('#why-centre-crest-3'), x: 832, y: 752 },
        { node: root.querySelector('#why-centre-crest-4'), x: 295, y: 779 },
        { node: root.querySelector('#why-centre-crest-5'), x: 649, y: 779 },
        { node: root.querySelector('#why-centre-crest-6'), x: 921, y: 778 },
      ],
      clockSweepGroup: root.querySelector('#why-centre-clock-sweep'),
      clockSector: root.querySelector('#why-centre-clock-sector'),
      clockArc: root.querySelector('#why-centre-clock-arc'),
      clockHand: root.querySelector('#why-centre-clock-hand'),
      lastGustVis: null,
      lastClockVis: null,
      lastSprayVis: null,
    };
  },

  step(n, api) {
    if (!this._state) return;
    this._state.step = Math.max(1, Math.min(3, n));
  },

  _updateSock(st, t, localGust) {
    const mx = 1434;
    const my = 304;
    const baseLen = 348 + 20 * localGust;
    const baseAngle = 0.30 - 0.35 * localGust;
    const droopCurve = 0.14 * (1 - 0.72 * localGust);
    const waveFreq = 5.4 + 4.8 * localGust;
    const waveAmp = 5.5 + 15.5 * localGust;
    const breath = 1 + (0.04 + 0.06 * localGust) * Math.sin(t * 7.2);

    const ptsTop = [];
    const ptsBot = [];
    const ptsMid = [];
    const ptsMidShade = [];

    for (let i = 0; i <= 5; i++) {
      const s = i / 5;
      const dist = s * baseLen;
      const localAngle = baseAngle + droopCurve * s * s;
      const flutter = waveAmp * (0.08 + 0.92 * Math.pow(s, 1.3)) * Math.sin(waveFreq * t - 5.2 * s);
      const cx = mx + dist * Math.cos(localAngle);
      const cy = my + dist * Math.sin(localAngle) + flutter;
      const rad = (37 - 19 * s) * (s === 0 ? 1 : breath * (0.94 + 0.08 * localGust));
      const nx = -Math.sin(localAngle);
      const ny = Math.cos(localAngle);
      const tx = cx + nx * -rad;
      const ty = cy + ny * -rad;
      const bx = cx + nx * rad;
      const by = cy + ny * rad;
      const sx = cx + nx * (rad * 0.42);
      const sy = cy + ny * (rad * 0.42);
      ptsTop.push([tx, ty]);
      ptsBot.push([bx, by]);
      ptsMid.push([cx, cy]);
      ptsMidShade.push([sx, sy]);
    }

    for (let i = 0; i < 5; i++) {
      const b = st.sockBands[i];
      if (!b.main) continue;
      const t0 = ptsTop[i], t1 = ptsTop[i + 1];
      const b1 = ptsBot[i + 1], b0 = ptsBot[i];
      const s0 = ptsMidShade[i], s1 = ptsMidShade[i + 1];
      b.main.setAttribute(
        'points',
        `${t0[0].toFixed(1)},${t0[1].toFixed(1)} ${t1[0].toFixed(1)},${t1[1].toFixed(1)} ${b1[0].toFixed(1)},${b1[1].toFixed(1)} ${b0[0].toFixed(1)},${b0[1].toFixed(1)}`
      );
      if (b.shade) {
        b.shade.setAttribute(
          'points',
          `${s0[0].toFixed(1)},${s0[1].toFixed(1)} ${s1[0].toFixed(1)},${s1[1].toFixed(1)} ${b1[0].toFixed(1)},${b1[1].toFixed(1)} ${b0[0].toFixed(1)},${b0[1].toFixed(1)}`
        );
      }
    }

    const tailCenter = ptsMid[5];
    const tailTop = ptsTop[5];
    const tailBot = ptsBot[5];
    const tailR = Math.hypot(tailBot[0] - tailTop[0], tailBot[1] - tailTop[1]) * 0.5;
    if (st.sockTail) {
      st.sockTail.setAttribute('cx', tailCenter[0].toFixed(1));
      st.sockTail.setAttribute('cy', tailCenter[1].toFixed(1));
      st.sockTail.setAttribute('ry', tailR.toFixed(1));
      st.sockTail.setAttribute('rx', (5.5 + 3 * localGust).toFixed(1));
    }

    const wakeReach = 54 + 52 * localGust;
    for (let i = 0; i < st.wakePaths.length; i++) {
      const wp = st.wakePaths[i];
      if (!wp) continue;
      const offY = (i - 1) * 14;
      const wx = tailCenter[0] + 8;
      const wy = tailCenter[1] + offY;
      const wobble = 7 * Math.sin(t * (4.8 + 3.2 * localGust) + i * 2.1);
      const ex = Math.min(1914, wx + wakeReach);
      wp.setAttribute(
        'd',
        `M${wx.toFixed(1)} ${wy.toFixed(1)} C${(wx + wakeReach * 0.35).toFixed(1)} ${(wy + wobble).toFixed(1)} ${(wx + wakeReach * 0.68).toFixed(1)} ${(wy - wobble).toFixed(1)} ${ex.toFixed(1)} ${(wy + wobble * 0.3).toFixed(1)}`
      );
      wp.setAttribute('opacity', (0.42 + 0.45 * localGust).toFixed(2));
    }
  },

  _updatePalms(st, t, frontX, gustEnable) {
    for (let i = 0; i < st.palms.length; i++) {
      const p = st.palms[i];
      const g = this._gustAtX(p.bx, frontX, gustEnable);
      const sway = Math.sin(t * 1.45 + p.phase) * 4.5 + Math.sin(t * 3.1 + p.phase * 1.7) * 2.0;
      const lean = p.baseLean + p.gustLean * g + sway * (1 + g * 0.8);
      const cx = p.bx + lean;
      const cy = p.by - p.h + lean * lean * 0.0028;
      const midX = p.bx + lean * 0.28;
      const midY = p.by - p.h * 0.56;
      const d = `M${p.bx} ${p.by} Q${midX.toFixed(1)} ${midY.toFixed(1)} ${cx.toFixed(1)} ${cy.toFixed(1)}`;
      if (p.trunk) p.trunk.setAttribute('d', d);
      if (p.outline) p.outline.setAttribute('d', d);

      const bark = p.barkLines;
      for (let s = 0; s < bark.length; s++) {
        const u = (s + 1) / p.segs;
        const inv = 1 - u;
        const bx = inv * inv * p.bx + 2 * inv * u * midX + u * u * cx;
        const by = inv * inv * p.by + 2 * inv * u * midY + u * u * cy;
        const hw = (p.w * 0.44) * (1 - 0.16 * u);
        bark[s].setAttribute('x1', (bx - hw).toFixed(1));
        bark[s].setAttribute('y1', (by + 1.5).toFixed(1));
        bark[s].setAttribute('x2', (bx + hw).toFixed(1));
        bark[s].setAttribute('y2', (by - 1.5).toFixed(1));
      }

      if (p.crown) {
        const crownRot = 4 + g * 14 + Math.sin(t * (2.6 + g * 3.4) + p.phase) * (2.8 + g * 5.2);
        p.crown.setAttribute('transform', `translate(${cx.toFixed(1)} ${cy.toFixed(1)}) rotate(${crownRot.toFixed(2)})`);
      }
      if (p.fBack) {
        const rBack = Math.sin(t * (3.4 + g * 4.2) + p.phase + 0.9) * (3 + g * 6);
        p.fBack.setAttribute('transform', `rotate(${rBack.toFixed(2)})`);
      }
      if (p.fFront) {
        const rFront = Math.sin(t * (4.1 + g * 5.0) + p.phase) * (3.5 + g * 7.5);
        p.fFront.setAttribute('transform', `rotate(${rFront.toFixed(2)})`);
      }
    }
  },

  draw(api, t, dt) {
    const st = this._state;
    if (!st) return;

    const step = st.step;
    const stepElapsed = Math.max(0, t - (api.stepStarted || 0));

    // Gentle cloud drift (quiet continuous movement)
    for (let i = 0; i < st.clouds.length; i++) {
      const c = st.clouds[i];
      if (!c.node) continue;
      const dx = Math.sin((t * c.speed + c.off) * 0.045) * 18;
      c.node.setAttribute('transform', `translate(${dx.toFixed(1)} 0)`);
    }

    // Gust cycle strictly a function of t so transitions 2 -> 3 never jump
    const gustPeriod = 4.2;
    const gustSweep = 2.65;
    const gustPhase = t % gustPeriod;
    const gustFrontX = gustPhase <= gustSweep
      ? -240 + (gustPhase / gustSweep) * 2380
      : 2200;

    let gustEnable = 0;
    if (step === 2) {
      gustEnable = this._smoothstep(0, 0.4, stepElapsed);
    } else if (step >= 3) {
      gustEnable = 1;
    }

    // Calm wind ribbons stream continuously left to right
    for (let i = 0; i < st.calmRibbons.length; i++) {
      const r = st.calmRibbons[i];
      const p = ((t * r.speed) / r.len + r.phase) % 1;
      const offset = -p * r.len;
      const fadeIn = this._smoothstep(0, 0.14, p);
      const fadeOut = 1 - this._smoothstep(0.84, 1.0, p);
      r.node.setAttribute('stroke-dashoffset', offset.toFixed(1));
      r.node.setAttribute('opacity', (0.78 * fadeIn * fadeOut).toFixed(2));
    }

    // Gust ribbons (Step 2+ ONLY)
    const showGust = step >= 2 && gustEnable > 0.01 && gustPhase <= gustSweep + 0.25;
    if (showGust !== st.lastGustVis) {
      st.gustGroup.setAttribute('visibility', showGust ? 'visible' : 'hidden');
      st.lastGustVis = showGust;
    }
    if (showGust) {
      const baseFrac = gustPhase / gustSweep;
      for (let i = 0; i < st.gustRibbons.length; i++) {
        const gr = st.gustRibbons[i];
        const f = Math.max(0, Math.min(1.08, baseFrac - gr.delay));
        const offset = gr.seg - f * (gr.len + gr.seg);
        const fade = this._smoothstep(0, 0.12, f) * (1 - this._smoothstep(0.88, 1.05, f)) * gustEnable;
        gr.node.setAttribute('stroke-dashoffset', offset.toFixed(1));
        gr.node.setAttribute('opacity', (0.9 * fade).toFixed(2));
      }
    }

    // Sea waves (quiet continuous roll + slight gust chop)
    const seaGust = this._gustAtX(520, gustFrontX, gustEnable);
    if (st.seaFar) {
      const sx = -((t * 14) % 120);
      const sy = Math.sin(t * 0.9) * 1.8;
      st.seaFar.setAttribute('transform', `translate(${sx.toFixed(1)} ${sy.toFixed(1)})`);
    }
    if (st.seaMid1) {
      const sx = -((t * 22) % 110);
      const sy = Math.sin(t * 1.25 + 1.1) * (2.2 + seaGust * 2.5);
      st.seaMid1.setAttribute('transform', `translate(${sx.toFixed(1)} ${sy.toFixed(1)})`);
    }
    if (st.seaMid2) {
      const sx = -((t * 32) % 120);
      const sy = Math.sin(t * 1.55 + 2.2) * (2.8 + seaGust * 3.5);
      st.seaMid2.setAttribute('transform', `translate(${sx.toFixed(1)} ${sy.toFixed(1)})`);
    }
    if (st.seaFront) {
      const sx = -((t * 42) % 140);
      const sy = Math.sin(t * 1.85 + 0.5) * (3.2 + seaGust * 3.0);
      st.seaFront.setAttribute('transform', `translate(${sx.toFixed(1)} ${sy.toFixed(1)})`);
    }

    for (let i = 0; i < st.crests.length; i++) {
      const c = st.crests[i];
      if (!c.node) continue;
      const g = this._gustAtX(c.x, gustFrontX, gustEnable);
      const op = 0.55 + 0.45 * g + 0.1 * Math.sin(t * 2.1 + i);
      c.node.setAttribute('opacity', Math.min(1, Math.max(0.25, op)).toFixed(2));
    }

    // Coastal spray burst against seawall when gust hits shoreline
    const surfGust = this._gustAtX(985, gustFrontX, gustEnable);
    const showSpray = step >= 2 && surfGust > 0.22;
    if (showSpray !== st.lastSprayVis) {
      st.sprayBurst.setAttribute('visibility', showSpray ? 'visible' : 'hidden');
      st.lastSprayVis = showSpray;
    }
    if (showSpray) {
      const scale = 0.72 + surfGust * 0.48;
      st.sprayBurst.setAttribute('transform', `translate(985 780) scale(${scale.toFixed(2)}) translate(-985 -780)`);
      st.sprayBurst.setAttribute('opacity', Math.min(1, surfGust * 1.25).toFixed(2));
    }

    // Palms bend & whip sequentially as gust crosses each x coordinate
    this._updatePalms(st, t, gustFrontX, gustEnable);

    // Coastal dune grass flattens in gusts
    for (let i = 0; i < st.grass.length; i++) {
      const gr = st.grass[i];
      if (!gr.node) continue;
      const g = this._gustAtX(gr.x, gustFrontX, gustEnable);
      const skew = -(gr.base + gr.gust * g + Math.sin(t * (2.5 + g * 3.8) + gr.p) * gr.amp);
      gr.node.setAttribute('transform', `translate(${gr.x} ${gr.y}) skewX(${skew.toFixed(1)})`);
    }

    // Hero windsock flutters strongly when gust arrives at x = 1434
    const sockGust = this._gustAtX(1434, gustFrontX, gustEnable);
    this._updateSock(st, t, sockGust);

    // Fixed "64 knots" board deliberately untouched — zero motion

    // Schematic 1-minute clock hand & filled sector (Step 3 ONLY)
    const clockActive = step >= 3;
    if (clockActive !== st.lastClockVis) {
      st.clockSweepGroup.setAttribute('visibility', clockActive ? 'visible' : 'hidden');
      st.lastClockVis = clockActive;
    }
    if (clockActive) {
      const cycle = 12.8;
      const sweepDur = 12.0;
      const raw = stepElapsed % cycle;
      const frac = raw <= sweepDur ? raw / sweepDur : 1;
      const fade = raw <= sweepDur ? 1 : 1 - this._smoothstep(sweepDur, cycle, raw);
      const deg = frac * 360;
      st.clockHand.setAttribute('transform', `translate(1152 480) rotate(${deg.toFixed(2)})`);
      st.clockSector.setAttribute('d', this._describeSector(1152, 480, 88, frac));
      st.clockArc.setAttribute('d', this._describeArc(1152, 480, 86, frac));
      st.clockSweepGroup.setAttribute('opacity', fade.toFixed(2));
    } else {
      st.clockHand.setAttribute('transform', 'translate(1152 480) rotate(0)');
    }
  },

  dispose() {
    this._state = null;
  },
});

JSON
FILE: layout.json
{
  "p1": { "x": 108, "y": 252, "w": 880 },
  "p2": { "x": 108, "y": 380, "w": 880 },
  "p3": { "x": 108, "y": 508, "w": 880 }
}
