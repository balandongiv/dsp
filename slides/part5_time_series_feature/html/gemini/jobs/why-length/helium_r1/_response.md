JavaScript
FILE: scene.svg.js
const ART = `
<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 236 1920 640" overflow="hidden">
  <defs>
    <pattern id="why-length-sprockets" patternUnits="userSpaceOnUse" x="0" y="0" width="26" height="14">
      <rect x="7" y="3.5" width="12" height="7" rx="2" fill="var(--sk-card)" stroke="var(--sk-pale-border)" stroke-width="1.4"/>
    </pattern>

    <pattern id="why-length-ecg-grid" patternUnits="userSpaceOnUse" x="0" y="0" width="32" height="64">
      <line x1="0" y1="0" x2="0" y2="64" stroke="var(--sk-pale)" stroke-width="1.5"/>
      <line x1="0" y1="22" x2="32" y2="22" stroke="var(--sk-pale)" stroke-width="1.2"/>
      <line x1="0" y1="48" x2="32" y2="48" stroke="var(--sk-pale)" stroke-width="1.2"/>
    </pattern>

    <path id="why-length-ecg-geom" d="M 462 0 L 474 0 C 478 -8 488 -8 492 0 L 501 0 L 507 4 L 512 -31 L 518 6 L 524 0 L 530 0 C 534 -12 550 -12 554 0 L 580 0 C 584 -8 594 -8 598 0 L 607 0 L 613 4 L 618 -31 L 624 6 L 630 0 L 636 0 C 640 -12 656 -12 660 0 L 692 0 C 696 -8 706 -8 710 0 L 719 0 L 725 4 L 730 -31 L 736 6 L 742 0 L 748 0 C 752 -12 768 -12 772 0 L 804 0 C 808 -8 818 -8 822 0 L 831 0 L 837 4 L 842 -31 L 848 6 L 854 0 L 860 0 C 864 -12 880 -12 884 0 L 902 0 C 906 -8 916 -8 920 0 L 929 0 L 935 4 L 940 -31 L 946 6 L 952 0 L 958 0 C 962 -12 978 -12 982 0 L 1016 0 C 1020 -8 1030 -8 1034 0 L 1043 0 L 1049 4 L 1054 -31 L 1060 6 L 1066 0 L 1072 0 C 1076 -12 1092 -12 1096 0 L 1118 0 C 1122 -8 1132 -8 1136 0 L 1145 0 L 1151 4 L 1156 -31 L 1162 6 L 1168 0 L 1174 0 C 1178 -12 1194 -12 1198 0 L 1236 0 C 1240 -8 1250 -8 1254 0 L 1263 0 L 1269 4 L 1274 -31 L 1280 6 L 1286 0 L 1292 0 C 1296 -12 1312 -12 1316 0 L 1336 0 C 1340 -8 1350 -8 1354 0 L 1363 0 L 1369 4 L 1374 -31 L 1380 6 L 1386 0 L 1392 0 C 1396 -12 1412 -12 1416 0 L 1448 0 C 1452 -8 1462 -8 1466 0 L 1475 0 L 1481 4 L 1486 -31 L 1492 6 L 1498 0 L 1504 0 C 1508 -12 1524 -12 1528 0 L 1548 0 C 1552 -8 1562 -8 1566 0 L 1575 0 L 1581 4 L 1586 -31 L 1592 6 L 1598 0 L 1604 0 C 1608 -12 1624 -12 1628 0 L 1658 0 C 1662 -8 1672 -8 1676 0 L 1685 0 L 1691 4 L 1696 -31 L 1702 6 L 1708 0 L 1714 0 C 1718 -12 1734 -12 1738 0 L 1784 0"/>

    <clipPath id="why-length-clip-r1">
      <rect x="462" y="394" width="336" height="64"/>
    </clipPath>
    <clipPath id="why-length-clip-r2">
      <rect x="462" y="518" width="766" height="64"/>
    </clipPath>
    <clipPath id="why-length-clip-r3">
      <rect x="462" y="642" width="1322" height="64"/>
    </clipPath>

    <clipPath id="why-length-sweep-clip-r1">
      <rect id="why-length-sweep-rect-r1" x="462" y="394" width="0" height="64"/>
    </clipPath>
    <clipPath id="why-length-sweep-clip-r2">
      <rect id="why-length-sweep-rect-r2" x="462" y="518" width="0" height="64"/>
    </clipPath>
    <clipPath id="why-length-sweep-clip-r3">
      <rect id="why-length-sweep-rect-r3" x="462" y="642" width="0" height="64"/>
    </clipPath>

    <clipPath id="why-length-frame-clip-r1">
      <rect x="450" y="380" width="360" height="92" rx="10"/>
    </clipPath>
    <clipPath id="why-length-frame-clip-r2">
      <rect x="450" y="504" width="790" height="92" rx="10"/>
    </clipPath>
    <clipPath id="why-length-frame-clip-r3">
      <rect x="450" y="628" width="1346" height="92" rx="10"/>
    </clipPath>

    <g id="why-length-plug">
      <rect x="-16" y="-11" width="16" height="22" rx="4" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="3"/>
      <circle cx="-8" cy="-5" r="1.8" fill="var(--sk-navy)"/>
      <circle cx="-8" cy="5" r="1.8" fill="var(--sk-navy)"/>
    </g>
  </defs>

  <ellipse id="why-length-shadow" cx="132" cy="792" rx="158" ry="12" fill="var(--sk-pale-strong)"/>

  <g id="why-length-cable-system">
    <path id="why-length-cable-flex" d="M 332 550 C 354 550 370 550 390 550" fill="none" stroke="var(--sk-navy)" stroke-width="11" stroke-linecap="round"/>
    <path id="why-length-cable-flex-in" d="M 332 550 C 354 550 370 550 390 550" fill="none" stroke="var(--sk-blue-line)" stroke-width="5" stroke-linecap="round"/>

    <path d="M 396 550 V 442 Q 396 426 412 426 H 436 M 396 550 H 436 M 396 550 V 658 Q 396 674 412 674 H 436" fill="none" stroke="var(--sk-navy)" stroke-width="10" stroke-linecap="round" stroke-linejoin="round"/>
    <path d="M 396 550 V 442 Q 396 426 412 426 H 436 M 396 550 H 436 M 396 550 V 658 Q 396 674 412 674 H 436" fill="none" stroke="var(--sk-blue-line)" stroke-width="4.5" stroke-linecap="round" stroke-linejoin="round"/>

    <rect x="382" y="532" width="28" height="36" rx="7" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="3.5"/>
    <circle cx="389" cy="540" r="2" fill="var(--sk-navy)"/>
    <circle cx="403" cy="540" r="2" fill="var(--sk-navy)"/>
    <circle cx="389" cy="560" r="2" fill="var(--sk-navy)"/>
    <circle cx="403" cy="560" r="2" fill="var(--sk-navy)"/>
    <circle cx="396" cy="550" r="4.5" fill="var(--sk-blue-mid)"/>

    <use href="#why-length-plug" x="450" y="426"/>
    <use href="#why-length-plug" x="450" y="550"/>
    <use href="#why-length-plug" x="450" y="674"/>

    <circle id="why-length-pulse-main" cx="340" cy="550" r="6" fill="var(--sk-accent)" stroke="var(--sk-card)" stroke-width="2" opacity="0"/>
    <circle id="why-length-pulse-r1" cx="396" cy="550" r="5" fill="var(--sk-accent)" stroke="var(--sk-card)" stroke-width="1.5" opacity="0"/>
    <circle id="why-length-pulse-r2" cx="396" cy="550" r="5" fill="var(--sk-accent)" stroke="var(--sk-card)" stroke-width="1.5" opacity="0"/>
    <circle id="why-length-pulse-r3" cx="396" cy="550" r="5" fill="var(--sk-accent)" stroke="var(--sk-card)" stroke-width="1.5" opacity="0"/>
  </g>

  <g id="why-length-heart">
    <g id="why-length-ivc">
      <path d="M -38 620 L 28 618 L 32 722 Q 0 734 -38 724 Z" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="4.5" stroke-linejoin="round"/>
      <path d="M 8 624 L 24 624 L 27 716 Q 18 722 8 722 Z" fill="var(--sk-blue-deep)" opacity="0.45"/>
      <ellipse cx="-4" cy="722" rx="34" ry="8" fill="var(--sk-blue-deep)" stroke="var(--sk-navy)" stroke-width="3.5"/>
    </g>

    <g id="why-length-pulm-veins">
      <path d="M 244 426 L 306 410 L 314 438 L 252 454 Z" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="4" stroke-linejoin="round"/>
      <ellipse cx="310" cy="424" rx="7" ry="14" transform="rotate(-14 310 424)" fill="var(--sk-blue-deep)" stroke="var(--sk-navy)" stroke-width="3"/>
      <path d="M 252 462 L 312 456 L 314 484 L 254 490 Z" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="4" stroke-linejoin="round"/>
      <ellipse cx="313" cy="470" rx="6.5" ry="13.5" transform="rotate(-5 313 470)" fill="var(--sk-blue-deep)" stroke="var(--sk-navy)" stroke-width="3"/>
    </g>

    <g id="why-length-svc">
      <path d="M -18 308 L 54 308 L 56 456 L -18 468 Z" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="4.5" stroke-linejoin="round"/>
      <path d="M 22 312 L 50 312 L 52 450 L 22 454 Z" fill="var(--sk-blue-band)"/>
      <ellipse cx="18" cy="308" rx="36" ry="10" fill="var(--sk-blue-deep)" stroke="var(--sk-navy)" stroke-width="3.5"/>
    </g>

    <g id="why-length-aorta-group">
      <path d="M 48 392 L 106 392 L 106 420 L 48 420 Z" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="4" stroke-linejoin="round"/>
      <path d="M 76 318 L 72 269 L 104 268 L 108 312 Z" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="4" stroke-linejoin="round"/>
      <ellipse cx="88" cy="268.5" rx="16" ry="6" fill="var(--sk-blue-deep)" stroke="var(--sk-navy)" stroke-width="3"/>
      <path d="M 122 308 L 122 268 L 148 268 L 148 308 Z" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="4" stroke-linejoin="round"/>
      <ellipse cx="135" cy="268" rx="13" ry="5.5" fill="var(--sk-blue-deep)" stroke="var(--sk-navy)" stroke-width="3"/>
      <path d="M 162 316 L 166 271 L 194 274 L 190 326 Z" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="4" stroke-linejoin="round"/>
      <ellipse cx="180" cy="272.5" rx="14" ry="5.5" transform="rotate(6 180 272.5)" fill="var(--sk-blue-deep)" stroke="var(--sk-navy)" stroke-width="3"/>

      <path d="M 88 456 C 62 372 78 306 142 306 C 204 306 232 356 226 436 L 168 436 C 168 386 158 364 140 364 C 122 364 126 396 144 452 Z" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="4.5" stroke-linejoin="round"/>
      <path d="M 140 364 C 158 364 168 386 168 436 L 194 436 C 194 374 176 340 138 340 C 108 340 96 364 106 420 L 128 432 C 118 386 124 364 140 364 Z" fill="var(--sk-blue-band)"/>
    </g>

    <g id="why-length-pulm-trunk">
      <path d="M 178 380 L 266 376 L 268 412 L 182 414 Z" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="4.5" stroke-linejoin="round"/>
      <ellipse cx="267" cy="394" rx="8" ry="18" fill="var(--sk-blue-deep)" stroke="var(--sk-navy)" stroke-width="3.5"/>
      <path d="M 118 506 C 112 448 122 396 178 378 L 210 388 L 204 422 C 174 428 168 456 176 502 Z" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="4.5" stroke-linejoin="round"/>
      <path d="M 134 494 C 130 448 138 408 178 394 L 186 404 C 156 418 148 450 156 494 Z" fill="var(--sk-pale)"/>
    </g>

    <path id="why-length-heart-core" d="M -58 520 C 14 500 98 486 138 486 C 184 476 236 482 274 504 C 312 522 322 552 316 588 C 322 652 296 738 252 782 C 226 772 212 764 198 756 C 126 738 12 718 -58 704 Z" fill="var(--sk-pale-strong)"/>

    <g id="why-length-atrium-l">
      <path d="M 176 490 C 194 438 242 426 270 446 C 288 460 288 486 274 510 C 242 500 206 494 176 490 Z" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="4.5" stroke-linejoin="round"/>
      <path d="M 184 474 C 194 452 224 446 244 462 C 234 468 220 478 214 490" fill="var(--sk-pale-strong)" stroke="var(--sk-blue-line)" stroke-width="2.5" stroke-linecap="round"/>
    </g>

    <g id="why-length-atrium-r">
      <path d="M -58 430 C -20 418 44 422 86 446 C 106 458 118 476 114 496 C 64 498 -10 508 -58 524 Z" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="4.5" stroke-linejoin="round"/>
      <path d="M -18 446 C 22 436 68 442 94 466 C 82 478 62 480 42 482" fill="none" stroke="var(--sk-blue-line)" stroke-width="2.5" stroke-linecap="round"/>
    </g>

    <path id="why-length-rv-path" d="M -58 520 C 14 500 98 486 138 486 C 142 546 148 576 156 610 C 174 678 184 720 198 756 C 126 738 12 718 -58 704 Z" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="4.5" stroke-linejoin="round"/>

    <path id="why-length-lv-path" d="M 138 486 C 184 476 236 482 274 504 C 312 522 322 552 316 588 C 322 652 296 738 252 782 C 226 772 212 764 198 756 C 184 720 174 678 156 610 C 148 576 142 546 138 486 Z" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="4.5" stroke-linejoin="round"/>

    <path id="why-length-lv-wall-hint" d="M 178 518 C 218 508 250 516 268 532 C 288 552 290 582 284 614 C 282 666 264 714 238 742 C 222 718 206 672 192 622 C 182 586 176 552 178 518 Z" fill="none" stroke="var(--sk-pale-border)" stroke-width="2.5" stroke-dasharray="8 6" stroke-linejoin="round"/>

    <path id="why-length-coronary-lad" d="M 138 492 C 142 546 148 576 156 610 C 174 678 184 718 198 752" fill="none" stroke="var(--sk-blue-line)" stroke-width="3.2" stroke-linecap="round"/>
    <path id="why-length-coronary-diag" d="M 152 572 C 186 584 226 600 264 624 M 168 648 C 204 656 238 668 272 688" fill="none" stroke="var(--sk-blue-line)" stroke-width="2.5" stroke-linecap="round"/>
    <path id="why-length-coronary-marg" d="M 142 544 C 102 560 54 576 14 598 M 156 612 C 118 626 78 640 34 658" fill="none" stroke="var(--sk-pale-border)" stroke-width="2.5" stroke-linecap="round"/>

    <g id="why-length-av-valve-groove">
      <path d="M 124 494 C 168 482 222 486 262 504" fill="none" stroke="var(--sk-blue-band)" stroke-width="3.5" stroke-linecap="round"/>
      <path d="M -38 518 C 12 502 68 494 114 492" fill="none" stroke="var(--sk-blue-band)" stroke-width="3.5" stroke-linecap="round"/>
    </g>

    <g id="why-length-electrode" transform="translate(316 550)">
      <circle id="why-length-electrode-ring" cx="0" cy="0" r="14" fill="none" stroke="var(--sk-accent)" stroke-width="3.5" opacity="0"/>
      <circle cx="0" cy="0" r="19" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="3.5"/>
      <circle cx="-11" cy="-11" r="1.8" fill="var(--sk-navy)"/>
      <circle cx="11" cy="-11" r="1.8" fill="var(--sk-navy)"/>
      <circle cx="-11" cy="11" r="1.8" fill="var(--sk-navy)"/>
      <circle cx="11" cy="11" r="1.8" fill="var(--sk-navy)"/>
      <circle cx="0" cy="0" r="9.5" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="2.5"/>
      <circle id="why-length-electrode-core" cx="0" cy="0" r="5" fill="var(--sk-accent)" opacity="0.25"/>
    </g>
  </g>

  <g id="why-length-schematic-tag">
    <rect x="142" y="810" width="216" height="44" rx="12" fill="var(--sk-card)" stroke="var(--sk-pale-border)" stroke-width="2.5"/>
    <text x="250" y="844" text-anchor="middle" font-family="inherit" font-weight="650" font-size="36" fill="var(--sk-navy)">Schematic</text>
  </g>

  <g id="why-length-strip-r1">
    <g clip-path="url(#why-length-frame-clip-r1)">
      <rect x="450" y="380" width="360" height="92" fill="var(--sk-card)"/>
      <rect x="462" y="394" width="336" height="64" fill="url(#why-length-ecg-grid)" transform="translate(0 0)"/>
      <rect id="why-length-sweep-bg-r1" x="462" y="394" width="0" height="64" fill="var(--sk-pale)" opacity="0.8"/>

      <g id="why-length-beats-r1" clip-path="url(#why-length-clip-r1)"></g>

      <g clip-path="url(#why-length-clip-r1)">
        <use href="#why-length-ecg-geom" transform="translate(0 442)" fill="none" stroke="var(--sk-navy)" stroke-width="3.4" stroke-linecap="round" stroke-linejoin="round"/>
      </g>
      <g clip-path="url(#why-length-sweep-clip-r1)">
        <use href="#why-length-ecg-geom" transform="translate(0 442)" fill="none" stroke="var(--sk-blue-mid)" stroke-width="4" stroke-linecap="round" stroke-linejoin="round"/>
      </g>

      <g id="why-length-dots-r1" clip-path="url(#why-length-clip-r1)"></g>

      <g transform="translate(450 380)">
        <rect x="0" y="0" width="360" height="14" fill="var(--sk-pale-strong)"/>
        <rect x="0" y="0" width="360" height="14" fill="url(#why-length-sprockets)"/>
      </g>
      <g transform="translate(450 458)">
        <rect x="0" y="0" width="360" height="14" fill="var(--sk-pale-strong)"/>
        <rect x="0" y="0" width="360" height="14" fill="url(#why-length-sprockets)"/>
      </g>
      <line x1="450" y1="394" x2="810" y2="394" stroke="var(--sk-pale-border)" stroke-width="2"/>
      <line x1="450" y1="458" x2="810" y2="458" stroke="var(--sk-pale-border)" stroke-width="2"/>

      <line id="why-length-cursor-r1" x1="462" y1="394" x2="462" y2="458" stroke="var(--sk-accent)" stroke-width="4" stroke-linecap="round"/>
      <circle id="why-length-cursor-dot-r1" cx="462" cy="442" r="5.5" fill="var(--sk-accent)" stroke="var(--sk-card)" stroke-width="2"/>
    </g>
    <rect x="450" y="380" width="360" height="92" rx="10" fill="none" stroke="var(--sk-blue-line)" stroke-width="4"/>

    <line x1="810" y1="426" x2="836" y2="426" stroke="var(--sk-pale-border)" stroke-width="3"/>
    <circle cx="810" cy="426" r="4.5" fill="var(--sk-card)" stroke="var(--sk-blue-line)" stroke-width="2.5"/>
    <rect id="why-length-r1-plate" x="836" y="392" width="256" height="68" rx="14" fill="var(--sk-card)" stroke="var(--sk-pale-border)" stroke-width="2.5"/>
    <text x="964" y="446" text-anchor="middle" font-family="inherit" font-weight="650" font-size="56" fill="var(--sk-navy)">r ≈ 0.76</text>

    <rect x="472" y="362" width="104" height="42" rx="10" fill="var(--sk-card)" stroke="var(--sk-blue-line)" stroke-width="2.5"/>
    <text x="524" y="396" text-anchor="middle" font-family="inherit" font-weight="650" font-size="36" fill="var(--sk-navy)">10 s</text>
  </g>

  <g id="why-length-strip-r2">
    <g clip-path="url(#why-length-frame-clip-r2)">
      <rect x="450" y="504" width="790" height="92" fill="var(--sk-card)"/>
      <rect x="462" y="518" width="766" height="64" fill="url(#why-length-ecg-grid)"/>
      <rect id="why-length-sweep-bg-r2" x="462" y="518" width="0" height="64" fill="var(--sk-pale)" opacity="0.8"/>

      <g id="why-length-beats-r2" clip-path="url(#why-length-clip-r2)"></g>

      <g clip-path="url(#why-length-clip-r2)">
        <use href="#why-length-ecg-geom" transform="translate(0 566)" fill="none" stroke="var(--sk-navy)" stroke-width="3.4" stroke-linecap="round" stroke-linejoin="round"/>
      </g>
      <g clip-path="url(#why-length-sweep-clip-r2)">
        <use href="#why-length-ecg-geom" transform="translate(0 566)" fill="none" stroke="var(--sk-blue-mid)" stroke-width="4" stroke-linecap="round" stroke-linejoin="round"/>
      </g>

      <g id="why-length-dots-r2" clip-path="url(#why-length-clip-r2)"></g>

      <g transform="translate(450 504)">
        <rect x="0" y="0" width="790" height="14" fill="var(--sk-pale-strong)"/>
        <rect x="0" y="0" width="790" height="14" fill="url(#why-length-sprockets)"/>
      </g>
      <g transform="translate(450 582)">
        <rect x="0" y="0" width="790" height="14" fill="var(--sk-pale-strong)"/>
        <rect x="0" y="0" width="790" height="14" fill="url(#why-length-sprockets)"/>
      </g>
      <line x1="450" y1="518" x2="1240" y2="518" stroke="var(--sk-pale-border)" stroke-width="2"/>
      <line x1="450" y1="582" x2="1240" y2="582" stroke="var(--sk-pale-border)" stroke-width="2"/>

      <line id="why-length-cursor-r2" x1="462" y1="518" x2="462" y2="582" stroke="var(--sk-accent)" stroke-width="4" stroke-linecap="round"/>
      <circle id="why-length-cursor-dot-r2" cx="462" cy="566" r="5.5" fill="var(--sk-accent)" stroke="var(--sk-card)" stroke-width="2"/>
    </g>
    <rect x="450" y="504" width="790" height="92" rx="10" fill="none" stroke="var(--sk-blue-line)" stroke-width="4"/>

    <line x1="1240" y1="550" x2="1266" y2="550" stroke="var(--sk-pale-border)" stroke-width="3"/>
    <circle cx="1240" cy="550" r="4.5" fill="var(--sk-card)" stroke="var(--sk-blue-line)" stroke-width="2.5"/>
    <rect id="why-length-r2-plate" x="1266" y="516" width="290" height="68" rx="14" fill="var(--sk-card)" stroke="var(--sk-pale-border)" stroke-width="2.5"/>
    <text x="1411" y="570" text-anchor="middle" font-family="inherit" font-weight="650" font-size="56" fill="var(--sk-navy)">r = 0.956</text>

    <rect x="472" y="486" width="128" height="42" rx="10" fill="var(--sk-card)" stroke="var(--sk-blue-line)" stroke-width="2.5"/>
    <text x="536" y="520" text-anchor="middle" font-family="inherit" font-weight="650" font-size="36" fill="var(--sk-navy)">120 s</text>
  </g>

  <g id="why-length-strip-r3">
    <g clip-path="url(#why-length-frame-clip-r3)">
      <rect x="450" y="628" width="1346" height="92" fill="var(--sk-card)"/>
      <rect x="462" y="642" width="1322" height="64" fill="url(#why-length-ecg-grid)"/>
      <rect id="why-length-sweep-bg-r3" x="462" y="642" width="0" height="64" fill="var(--sk-pale)" opacity="0.8"/>

      <g id="why-length-beats-r3" clip-path="url(#why-length-clip-r3)"></g>

      <g clip-path="url(#why-length-clip-r3)">
        <use href="#why-length-ecg-geom" transform="translate(0 690)" fill="none" stroke="var(--sk-navy)" stroke-width="3.4" stroke-linecap="round" stroke-linejoin="round"/>
      </g>
      <g clip-path="url(#why-length-sweep-clip-r3)">
        <use href="#why-length-ecg-geom" transform="translate(0 690)" fill="none" stroke="var(--sk-blue-mid)" stroke-width="4" stroke-linecap="round" stroke-linejoin="round"/>
      </g>

      <g id="why-length-dots-r3" clip-path="url(#why-length-clip-r3)"></g>

      <g transform="translate(450 628)">
        <rect x="0" y="0" width="1346" height="14" fill="var(--sk-pale-strong)"/>
        <rect x="0" y="0" width="1346" height="14" fill="url(#why-length-sprockets)"/>
      </g>
      <g transform="translate(450 706)">
        <rect x="0" y="0" width="1346" height="14" fill="var(--sk-pale-strong)"/>
        <rect x="0" y="0" width="1346" height="14" fill="url(#why-length-sprockets)"/>
      </g>
      <line x1="450" y1="642" x2="1796" y2="642" stroke="var(--sk-pale-border)" stroke-width="2"/>
      <line x1="450" y1="706" x2="1796" y2="706" stroke="var(--sk-pale-border)" stroke-width="2"/>

      <line id="why-length-cursor-r3" x1="462" y1="642" x2="462" y2="706" stroke="var(--sk-accent)" stroke-width="4" stroke-linecap="round"/>
      <circle id="why-length-cursor-dot-r3" cx="462" cy="690" r="5.5" fill="var(--sk-accent)" stroke="var(--sk-card)" stroke-width="2"/>
    </g>
    <rect x="450" y="628" width="1346" height="92" rx="10" fill="none" stroke="var(--sk-navy)" stroke-width="4.5"/>

    <rect x="472" y="610" width="356" height="42" rx="10" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2.5"/>
    <text x="650" y="644" text-anchor="middle" font-family="inherit" font-weight="650" font-size="36" fill="var(--sk-navy)">4–5 min reference</text>
  </g>
</svg>
`;

JavaScript
FILE: scene.js
Scene.register('why-length', (() => {
  const SVG_NS = 'http://www.w3.org/2000/svg';
  const BEAT_PERIOD = 1.15;
  const SWEEP_CYCLE = 14.0;
  const X_START = 462;
  const X_END = 1784;
  const BEATS = [512, 618, 730, 842, 940, 1054, 1156, 1274, 1374, 1486, 1586, 1696];

  const ROWS = [
    { id: 'r1', baseY: 442, endX: 798, count: 3, plateId: 'why-length-r1-plate', centerY: 426 },
    { id: 'r2', baseY: 566, endX: 1228, count: 7, plateId: 'why-length-r2-plate', centerY: 550 },
    { id: 'r3', baseY: 690, endX: 1784, count: 12, plateId: null, centerY: 674 },
  ];

  let els = null;
  let currentStep = 1;
  let cache = {};

  function clamp(v, lo, hi) {
    return v < lo ? lo : v > hi ? hi : v;
  }

  function smoothstep(edge0, edge1, x) {
    const t = clamp((x - edge0) / (edge1 - edge0), 0, 1);
    return t * t * (3 - 2 * t);
  }

  function lerp(a, b, s) {
    return (a + (b - a) * s).toFixed(1);
  }

  function setAttr(el, name, val, key) {
    if (!el) return;
    if (cache[key] === val) return;
    cache[key] = val;
    el.setAttribute(name, val);
  }

  function ecgOffset(x) {
    for (let i = 0; i < BEATS.length; i++) {
      const dx = x - BEATS[i];
      if (dx >= -38 && dx <= -20) {
        return -6 * Math.sin(((dx + 38) / 18) * Math.PI);
      }
      if (dx >= -11 && dx < -5) {
        return 4 * ((dx + 11) / 6);
      }
      if (dx >= -5 && dx < 0) {
        return 4 + (-35) * ((dx + 5) / 5);
      }
      if (dx >= 0 && dx < 6) {
        return -31 + 37 * (dx / 6);
      }
      if (dx >= 6 && dx <= 12) {
        return 6 * (1 - (dx - 6) / 6);
      }
      if (dx >= 18 && dx <= 42) {
        return -9 * Math.sin(((dx - 18) / 24) * Math.PI);
      }
      if (dx < -38) break;
    }
    return 0;
  }

  function heartCycle(phi) {
    let atrium = 0;
    if (phi >= 0.08 && phi <= 0.28) {
      atrium = Math.sin(((phi - 0.08) / 0.20) * Math.PI);
      atrium = atrium * atrium;
    }

    let vent = 0;
    if (phi >= 0.34 && phi < 0.43) {
      const u = (phi - 0.34) / 0.09;
      vent = Math.sin(u * Math.PI * 0.5);
    } else if (phi >= 0.43 && phi < 0.62) {
      const u = (phi - 0.43) / 0.19;
      vent = Math.cos(u * Math.PI * 0.5);
    } else if (phi >= 0.62 && phi < 0.80) {
      const u = (phi - 0.62) / 0.18;
      vent = -0.065 * Math.sin(u * Math.PI);
    } else if (phi >= 0.08 && phi <= 0.28) {
      vent = -0.04 * atrium;
    }

    let aorta = 0;
    if (phi >= 0.39 && phi <= 0.66) {
      const u = (phi - 0.39) / 0.27;
      aorta = Math.pow(Math.sin(u * Math.PI), 1.4);
    }

    let pulseFlash = 0;
    if (phi >= 0.34 && phi <= 0.50) {
      pulseFlash = Math.sin(((phi - 0.34) / 0.16) * Math.PI);
    }

    let ringT = -1;
    if (phi >= 0.35 && phi <= 0.60) {
      ringT = (phi - 0.35) / 0.25;
    }

    let wireT = -1;
    if (phi >= 0.36 && phi <= 0.56) {
      wireT = (phi - 0.36) / 0.20;
    }

    return { atrium, vent, aorta, pulseFlash, ringT, wireT };
  }

  function makeSvg(tag, attrs) {
    const node = document.createElementNS(SVG_NS, tag);
    for (const k in attrs) {
      node.setAttribute(k, attrs[k]);
    }
    return node;
  }

  function clearChildren(node) {
    while (node && node.firstChild) {
      node.removeChild(node.firstChild);
    }
  }

  function buildRowMarkers(slide) {
    return ROWS.map((row) => {
      const beatGroup = slide.querySelector(`#why-length-beats-${row.id}`);
      const dotGroup = slide.querySelector(`#why-length-dots-${row.id}`);
      clearChildren(beatGroup);
      clearChildren(dotGroup);

      const ticks = [];
      const dots = [];
      const brackets = [];

      const peakY = row.baseY - 31;
      const bracketY = row.baseY + 11;

      for (let i = 0; i < row.count; i++) {
        const bx = BEATS[i];
        const tick = makeSvg('line', {
          x1: bx,
          y1: peakY + 4,
          x2: bx,
          y2: bracketY,
          stroke: 'var(--sk-blue-mid)',
          'stroke-width': '1.6',
          'stroke-dasharray': '3 3',
          opacity: '0',
        });
        beatGroup.appendChild(tick);
        ticks.push(tick);

        const dot = makeSvg('circle', {
          cx: bx,
          cy: peakY,
          r: '4',
          fill: 'var(--sk-blue-mid)',
          stroke: 'var(--sk-card)',
          'stroke-width': '1.5',
          opacity: '0',
        });
        dotGroup.appendChild(dot);
        dots.push(dot);

        if (i < row.count - 1) {
          const x1 = bx + 2;
          const x2 = BEATS[i + 1] - 2;
          const d = `M ${x1} ${bracketY - 3} V ${bracketY} H ${x2} V ${bracketY - 3}`;
          const br = makeSvg('path', {
            d,
            fill: 'none',
            stroke: 'var(--sk-blue-mid)',
            'stroke-width': '2.4',
            'stroke-linecap': 'round',
            'stroke-linejoin': 'round',
            opacity: '0',
          });
          beatGroup.appendChild(br);
          brackets.push(br);
        }
      }

      return {
        ...row,
        sweepRect: slide.querySelector(`#why-length-sweep-rect-${row.id}`),
        sweepBg: slide.querySelector(`#why-length-sweep-bg-${row.id}`),
        cursor: slide.querySelector(`#why-length-cursor-${row.id}`),
        cursorDot: slide.querySelector(`#why-length-cursor-dot-${row.id}`),
        plate: row.plateId ? slide.querySelector(`#${row.plateId}`) : null,
        ticks,
        dots,
        brackets,
      };
    });
  }

  return {
    setup(api) {
      const s = api.slide;
      cache = {};
      currentStep = 1;
      els = {
        shadow: s.querySelector('#why-length-shadow'),
        aorta: s.querySelector('#why-length-aorta-group'),
        atriumL: s.querySelector('#why-length-atrium-l'),
        atriumR: s.querySelector('#why-length-atrium-r'),
        heartCore: s.querySelector('#why-length-heart-core'),
        rvPath: s.querySelector('#why-length-rv-path'),
        lvPath: s.querySelector('#why-length-lv-path'),
        lvWallHint: s.querySelector('#why-length-lv-wall-hint'),
        lad: s.querySelector('#why-length-coronary-lad'),
        diag: s.querySelector('#why-length-coronary-diag'),
        marg: s.querySelector('#why-length-coronary-marg'),
        avGroove: s.querySelector('#why-length-av-valve-groove'),
        electrode: s.querySelector('#why-length-electrode'),
        electrodeRing: s.querySelector('#why-length-electrode-ring'),
        electrodeCore: s.querySelector('#why-length-electrode-core'),
        cableFlex: s.querySelector('#why-length-cable-flex'),
        cableFlexIn: s.querySelector('#why-length-cable-flex-in'),
        pulseMain: s.querySelector('#why-length-pulse-main'),
        pulseBranches: [
          s.querySelector('#why-length-pulse-r1'),
          s.querySelector('#why-length-pulse-r2'),
          s.querySelector('#why-length-pulse-r3'),
        ],
        rows: buildRowMarkers(s),
      };
    },

    step(n) {
      currentStep = n >= 2 ? 2 : 1;
    },

    draw(api, t) {
      if (!els) return;
      const safeT = Number.isFinite(t) ? t : 0;
      const stepStarted = typeof api.stepStarted === 'number' ? api.stepStarted : 0;
      const s2 = currentStep >= 2 ? smoothstep(0, 0.75, Math.max(0, safeT - stepStarted)) : 0;

      const phi = (((safeT % BEAT_PERIOD) + BEAT_PERIOD) % BEAT_PERIOD) / BEAT_PERIOD;
      const hc = heartCycle(phi);
      const vs = hc.vent;
      const as = hc.atrium;
      const ao = hc.aorta;

      // Heart chambers morphing (differential diastole <-> systole)
      const rvD =
        `M -58 ${lerp(520, 526, vs)} ` +
        `C ${lerp(14, 12, vs)} ${lerp(500, 508, vs)} ${lerp(98, 96, vs)} ${lerp(486, 494, vs)} ${lerp(138, 134, vs)} ${lerp(486, 490, vs)} ` +
        `C ${lerp(142, 136, vs)} ${lerp(546, 536, vs)} ${lerp(148, 140, vs)} ${lerp(576, 566, vs)} ${lerp(156, 144, vs)} ${lerp(610, 594, vs)} ` +
        `C ${lerp(174, 162, vs)} ${lerp(678, 658, vs)} ${lerp(184, 174, vs)} ${lerp(720, 698, vs)} ${lerp(198, 186, vs)} ${lerp(756, 734, vs)} ` +
        `C ${lerp(126, 120, vs)} ${lerp(738, 720, vs)} ${lerp(12, 18, vs)} ${lerp(718, 704, vs)} -58 ${lerp(704, 692, vs)} Z`;

      const lvD =
        `M ${lerp(138, 134, vs)} ${lerp(486, 490, vs)} ` +
        `C ${lerp(184, 180, vs)} ${lerp(476, 484, vs)} ${lerp(236, 230, vs)} ${lerp(482, 490, vs)} ${lerp(274, 264, vs)} ${lerp(504, 512, vs)} ` +
        `C ${lerp(312, 294, vs)} ${lerp(522, 528, vs)} ${lerp(322, 302, vs)} ${lerp(552, 554, vs)} ${lerp(316, 296, vs)} ${lerp(588, 586, vs)} ` +
        `C ${lerp(322, 296, vs)} ${lerp(652, 646, vs)} ${lerp(296, 274, vs)} ${lerp(738, 718, vs)} ${lerp(252, 238, vs)} ${lerp(782, 756, vs)} ` +
        `C ${lerp(226, 212, vs)} ${lerp(772, 750, vs)} ${lerp(212, 198, vs)} ${lerp(764, 742, vs)} ${lerp(198, 186, vs)} ${lerp(756, 734, vs)} ` +
        `C ${lerp(184, 174, vs)} ${lerp(720, 698, vs)} ${lerp(174, 162, vs)} ${lerp(678, 658, vs)} ${lerp(156, 144, vs)} ${lerp(610, 594, vs)} ` +
        `C ${lerp(148, 140, vs)} ${lerp(576, 566, vs)} ${lerp(142, 136, vs)} ${lerp(546, 536, vs)} ${lerp(138, 134, vs)} ${lerp(486, 490, vs)} Z`;

      const coreD =
        `M -58 ${lerp(520, 526, vs)} ` +
        `C ${lerp(14, 12, vs)} ${lerp(500, 508, vs)} ${lerp(98, 96, vs)} ${lerp(486, 494, vs)} ${lerp(138, 134, vs)} ${lerp(486, 490, vs)} ` +
        `C ${lerp(184, 180, vs)} ${lerp(476, 484, vs)} ${lerp(236, 230, vs)} ${lerp(482, 490, vs)} ${lerp(274, 264, vs)} ${lerp(504, 512, vs)} ` +
        `C ${lerp(312, 294, vs)} ${lerp(522, 528, vs)} ${lerp(322, 302, vs)} ${lerp(552, 554, vs)} ${lerp(316, 296, vs)} ${lerp(588, 586, vs)} ` +
        `C ${lerp(322, 296, vs)} ${lerp(652, 646, vs)} ${lerp(296, 274, vs)} ${lerp(738, 718, vs)} ${lerp(252, 238, vs)} ${lerp(782, 756, vs)} ` +
        `C ${lerp(226, 212, vs)} ${lerp(772, 750, vs)} ${lerp(212, 198, vs)} ${lerp(764, 742, vs)} ${lerp(198, 186, vs)} ${lerp(756, 734, vs)} ` +
        `C ${lerp(126, 120, vs)} ${lerp(738, 720, vs)} ${lerp(12, 18, vs)} ${lerp(718, 704, vs)} -58 ${lerp(704, 692, vs)} Z`;

      const ladD =
        `M ${lerp(138, 134, vs)} ${lerp(492, 496, vs)} ` +
        `C ${lerp(142, 136, vs)} ${lerp(546, 536, vs)} ${lerp(148, 140, vs)} ${lerp(576, 566, vs)} ${lerp(156, 144, vs)} ${lerp(610, 594, vs)} ` +
        `C ${lerp(174, 162, vs)} ${lerp(678, 658, vs)} ${lerp(184, 174, vs)} ${lerp(718, 698, vs)} ${lerp(198, 186, vs)} ${lerp(752, 730, vs)}`;

      const diagD =
        `M ${lerp(152, 142, vs)} ${lerp(572, 562, vs)} ` +
        `C ${lerp(186, 172, vs)} ${lerp(584, 574, vs)} ${lerp(226, 208, vs)} ${lerp(600, 592, vs)} ${lerp(264, 244, vs)} ${lerp(624, 616, vs)} ` +
        `M ${lerp(168, 156, vs)} ${lerp(648, 632, vs)} ` +
        `C ${lerp(204, 190, vs)} ${lerp(656, 642, vs)} ${lerp(238, 220, vs)} ${lerp(668, 654, vs)} ${lerp(272, 250, vs)} ${lerp(688, 672, vs)}`;

      const margD =
        `M ${lerp(142, 136, vs)} ${lerp(544, 538, vs)} ` +
        `C ${lerp(102, 98, vs)} ${lerp(560, 554, vs)} ${lerp(54, 52, vs)} ${lerp(576, 570, vs)} ${lerp(14, 14, vs)} ${lerp(598, 590, vs)} ` +
        `M ${lerp(156, 144, vs)} ${lerp(612, 596, vs)} ` +
        `C ${lerp(118, 108, vs)} ${lerp(626, 612, vs)} ${lerp(78, 72, vs)} ${lerp(640, 626, vs)} ${lerp(34, 32, vs)} ${lerp(658, 644, vs)}`;

      const wallD =
        `M ${lerp(178, 170, vs)} ${lerp(518, 522, vs)} ` +
        `C ${lerp(218, 204, vs)} ${lerp(508, 514, vs)} ${lerp(250, 232, vs)} ${lerp(516, 522, vs)} ${lerp(268, 248, vs)} ${lerp(532, 538, vs)} ` +
        `C ${lerp(288, 262, vs)} ${lerp(552, 556, vs)} ${lerp(290, 264, vs)} ${lerp(582, 580, vs)} ${lerp(284, 258, vs)} ${lerp(614, 608, vs)} ` +
        `C ${lerp(282, 258, vs)} ${lerp(666, 650, vs)} ${lerp(264, 244, vs)} ${lerp(714, 692, vs)} ${lerp(238, 224, vs)} ${lerp(742, 718, vs)} ` +
        `C ${lerp(222, 208, vs)} ${lerp(718, 696, vs)} ${lerp(206, 192, vs)} ${lerp(672, 654, vs)} ${lerp(192, 180, vs)} ${lerp(622, 604, vs)} ` +
        `C ${lerp(182, 172, vs)} ${lerp(586, 572, vs)} ${lerp(176, 168, vs)} ${lerp(552, 546, vs)} ${lerp(178, 170, vs)} ${lerp(518, 522, vs)} Z`;

      const avD =
        `M ${lerp(124, 122, vs)} ${lerp(494, 500, vs)} C ${lerp(168, 164, vs)} ${lerp(482, 490, vs)} ${lerp(222, 216, vs)} ${lerp(486, 494, vs)} ${lerp(262, 254, vs)} ${lerp(504, 512, vs)} ` +
        `M -38 ${lerp(518, 524, vs)} C ${lerp(12, 10, vs)} ${lerp(502, 510, vs)} ${lerp(68, 64, vs)} ${lerp(494, 502, vs)} ${lerp(114, 110, vs)} ${lerp(492, 498, vs)}`;

      setAttr(els.rvPath, 'd', rvD, 'rvD');
      setAttr(els.lvPath, 'd', lvD, 'lvD');
      setAttr(els.heartCore, 'd', coreD, 'coreD');
      setAttr(els.lad, 'd', ladD, 'ladD');
      setAttr(els.diag, 'd', diagD, 'diagD');
      setAttr(els.marg, 'd', margD, 'margD');
      setAttr(els.lvWallHint, 'd', wallD, 'wallD');
      setAttr(els.avGroove, 'd', avD, 'avD');

      // Atrial kick (precedes ventricular systole) + subtle AV plane descent
      const avDrop = (vs * 5.5).toFixed(1);
      const aSx = (1 - 0.085 * as).toFixed(3);
      const aSy = (1 - 0.045 * as).toFixed(3);
      setAttr(els.atriumL, 'transform', `translate(226 492) translate(0 ${avDrop}) scale(${aSx} ${aSy}) translate(-226 -492)`, 'atL');
      setAttr(els.atriumR, 'transform', `translate(64 496) translate(0 ${avDrop}) scale(${aSx} ${aSy}) translate(-64 -496)`, 'atR');

      // Aortic arch Windkessel recoil (lags behind ventricular peak)
      const aoSx = (1 + 0.028 * ao).toFixed(3);
      const aoSy = (1 + 0.018 * ao).toFixed(3);
      setAttr(els.aorta, 'transform', `translate(142 406) scale(${aoSx} ${aoSy}) translate(-142 -406)`, 'ao');

      // Ground shadow shifts gently with apex lift
      setAttr(els.shadow, 'rx', (158 - 11 * vs).toFixed(1), 'shRx');
      setAttr(els.shadow, 'ry', (12 - 1.2 * vs).toFixed(2), 'shRy');

      // Electrode tracks morphing LV epicardium
      const ex = 316 - 19 * vs;
      const ey = 550;
      setAttr(els.electrode, 'transform', `translate(${ex.toFixed(1)} ${ey})`, 'elTr');
      setAttr(els.electrodeCore, 'opacity', (0.22 + 0.78 * hc.pulseFlash).toFixed(2), 'elCore');

      if (hc.ringT >= 0) {
        const ringR = (13 + 17 * hc.ringT).toFixed(1);
        const ringOp = (0.9 * (1 - hc.ringT)).toFixed(2);
        setAttr(els.electrodeRing, 'r', ringR, 'ringR');
        setAttr(els.electrodeRing, 'opacity', ringOp, 'ringOp');
      } else {
        setAttr(els.electrodeRing, 'opacity', '0', 'ringOp');
      }

      // Flex cable from electrode to junction block
      const cx0 = (ex + 16).toFixed(1);
      const mid1 = (ex + 40).toFixed(1);
      const cableD = `M ${cx0} ${ey} C ${mid1} ${ey} 366 550 388 550`;
      setAttr(els.cableFlex, 'd', cableD, 'cbD');
      setAttr(els.cableFlexIn, 'd', cableD, 'cbDi');

      // Signal pulse travels down cable into all three film strips on every beat
      if (hc.wireT >= 0) {
        const w = hc.wireT;
        if (w < 0.42) {
          const u = w / 0.42;
          const px = (ex + 18) + (396 - (ex + 18)) * u;
          setAttr(els.pulseMain, 'cx', px.toFixed(1), 'pmX');
          setAttr(els.pulseMain, 'opacity', '0.95', 'pmO');
          for (let b = 0; b < 3; b++) {
            setAttr(els.pulseBranches[b], 'opacity', '0', `pbO${b}`);
          }
        } else {
          const u = (w - 0.42) / 0.58;
          setAttr(els.pulseMain, 'opacity', '0', 'pmO');
          const bOp = (1 - u * 0.65).toFixed(2);
          for (let b = 0; b < 3; b++) {
            const targetY = els.rows[b].centerY;
            let px = 396;
            let py = 550;
            if (b === 1) {
              px = 396 + (436 - 396) * u;
              py = 550;
            } else {
              const distV = Math.abs(targetY - 550);
              const distH = 40;
              const fracV = distV / (distV + distH);
              if (u < fracV) {
                const vu = u / fracV;
                px = 396;
                py = 550 + (targetY - 550) * vu;
              } else {
                const hu = (u - fracV) / (1 - fracV);
                px = 396 + 40 * hu;
                py = targetY;
              }
            }
            setAttr(els.pulseBranches[b], 'cx', px.toFixed(1), `pbX${b}`);
            setAttr(els.pulseBranches[b], 'cy', py.toFixed(1), `pbY${b}`);
            setAttr(els.pulseBranches[b], 'opacity', bOp, `pbO${b}`);
          }
        }
      } else {
        setAttr(els.pulseMain, 'opacity', '0', 'pmO');
        for (let b = 0; b < 3; b++) {
          setAttr(els.pulseBranches[b], 'opacity', '0', `pbO${b}`);
        }
      }

      // Continuous unscaled cursor sweep along common strip x-coordinate
      const u = (((safeT % SWEEP_CYCLE) + SWEEP_CYCLE) % SWEEP_CYCLE) / SWEEP_CYCLE;
      let cursorX = X_START;
      let cursorAlpha = 1;
      if (u <= 0.92) {
        cursorX = X_START + (X_END - X_START) * (u / 0.92);
        cursorAlpha = u < 0.04 ? u / 0.04 : 1;
      } else if (u <= 0.97) {
        cursorX = X_END;
        cursorAlpha = 1 - (u - 0.92) / 0.05;
      } else {
        cursorX = X_START;
        cursorAlpha = 0;
      }

      const bgOp = (0.52 + 0.36 * s2).toFixed(2);
      const bgFill = s2 > 0.35 ? 'var(--sk-pale-strong)' : 'var(--sk-pale)';

      for (let r = 0; r < els.rows.length; r++) {
        const row = els.rows[r];
        const rowW = clamp(cursorX - X_START, 0, row.endX - X_START);
        const wStr = rowW.toFixed(1);
        setAttr(row.sweepRect, 'width', wStr, `swR${r}`);
        setAttr(row.sweepBg, 'width', wStr, `swB${r}`);
        setAttr(row.sweepBg, 'opacity', bgOp, `swBO${r}`);
        setAttr(row.sweepBg, 'fill', bgFill, `swBF${r}`);

        const activeInRow = cursorX <= row.endX;
        const cx = clamp(cursorX, X_START, row.endX);
        const cStr = cx.toFixed(1);
        const cy = (row.baseY + ecgOffset(cx)).toFixed(1);
        const rowCursorOp = (activeInRow ? cursorAlpha : 0.22 * cursorAlpha).toFixed(2);

        setAttr(row.cursor, 'x1', cStr, `cx1${r}`);
        setAttr(row.cursor, 'x2', cStr, `cx2${r}`);
        setAttr(row.cursor, 'opacity', rowCursorOp, `co${r}`);
        setAttr(row.cursor, 'stroke', activeInRow ? 'var(--sk-accent)' : 'var(--sk-blue-line)', `cs${r}`);

        setAttr(row.cursorDot, 'cx', cStr, `dx${r}`);
        setAttr(row.cursorDot, 'cy', cy, `dy${r}`);
        setAttr(row.cursorDot, 'opacity', activeInRow ? cursorAlpha.toFixed(2) : '0', `do${r}`);

        if (row.plate) {
          const done = cursorX >= row.endX && u <= 0.96;
          setAttr(row.plate, 'stroke', done ? 'var(--sk-blue-line)' : 'var(--sk-pale-border)', `plS${r}`);
          setAttr(row.plate, 'stroke-width', done ? '3.5' : '2.5', `plW${r}`);
        }

        // Step 2: successive beat markers & inter-beat interval brackets accumulate as cursor passes
        for (let i = 0; i < row.count; i++) {
          const bx = BEATS[i];
          const passed = smoothstep(bx - 6, bx + 10, cursorX);
          const mOp = (s2 * passed * cursorAlpha).toFixed(2);
          setAttr(row.ticks[i], 'opacity', (0.7 * s2 * passed * cursorAlpha).toFixed(2), `tk${r}_${i}`);
          setAttr(row.dots[i], 'opacity', mOp, `dt${r}_${i}`);

          if (Math.abs(cursorX - bx) < 18 && s2 > 0.1) {
            setAttr(row.dots[i], 'fill', 'var(--sk-accent)', `df${r}_${i}`);
          } else {
            setAttr(row.dots[i], 'fill', 'var(--sk-blue-mid)', `df${r}_${i}`);
          }

          if (i < row.count - 1) {
            const nextBx = BEATS[i + 1];
            const brPass = smoothstep(nextBx - 4, nextBx + 14, cursorX);
            setAttr(row.brackets[i], 'opacity', (s2 * brPass * cursorAlpha).toFixed(2), `br${r}_${i}`);
          }
        }
      }
    },

    dispose() {
      els = null;
      cache = {};
    },
  };
})());

JSON