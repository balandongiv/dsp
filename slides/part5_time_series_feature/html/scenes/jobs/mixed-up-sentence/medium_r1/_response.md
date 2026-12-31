JavaScript
FILE: scene.svg.js
const ART = `<svg id="mixed-up-sentence-svg" viewBox="0 236 1920 628" width="1920" height="628" xmlns="http://www.w3.org/2000/svg">
  <defs>
    <pattern id="mixed-up-sentence-picket-pat" width="46" height="210" patternUnits="userSpaceOnUse" x="10" y="544">
      <path d="M5 26 L19 6 L33 26 L33 196 L5 196 Z" fill="var(--sk-card)" stroke="var(--sk-blue-line)" stroke-width="3.2" stroke-linejoin="round"/>
      <path d="M27 18 L33 26 L33 196 L27 196 Z" fill="var(--sk-pale)"/>
      <line x1="15" y1="36" x2="15" y2="180" stroke="var(--sk-pale-border)" stroke-width="1.8" stroke-linecap="round"/>
      <circle cx="19" cy="56" r="2.2" fill="var(--sk-blue-line)"/>
      <circle cx="19" cy="148" r="2.2" fill="var(--sk-blue-line)"/>
    </pattern>
    <clipPath id="mixed-up-sentence-stage-clip">
      <rect x="0" y="236" width="1920" height="628"/>
    </clipPath>
  </defs>

  <g id="mixed-up-sentence-stage" clip-path="url(#mixed-up-sentence-stage-clip)">
    <!-- Sky and distant backyard hedge -->
    <g id="mixed-up-sentence-sky">
      <rect x="0" y="236" width="1920" height="628" fill="#f2f6fb"/>
      <path d="M0 590 Q120 556 260 572 Q390 546 540 568 Q710 542 880 566 Q1060 544 1230 570 Q1410 548 1590 568 Q1760 544 1920 564 L1920 740 L0 740 Z" fill="var(--sk-pale)"/>
      <path d="M0 590 Q120 556 260 572 Q390 546 540 568 Q710 542 880 566 Q1060 544 1230 570 Q1410 548 1590 568 Q1760 544 1920 564" fill="none" stroke="var(--sk-pale-border)" stroke-width="2.5" stroke-linecap="round"/>
    </g>

    <!-- Backyard tree on far right -->
    <g id="mixed-up-sentence-tree-canopy-back">
      <path d="M1672 478 C1642 442 1656 382 1702 362 C1708 310 1756 264 1818 262 C1864 260 1904 282 1926 314 L1926 518 C1890 532 1838 534 1790 520 C1744 532 1694 514 1672 478 Z" fill="var(--sk-pale-strong)" stroke="var(--sk-blue-line)" stroke-width="4" stroke-linejoin="round"/>
    </g>

    <g id="mixed-up-sentence-tree-trunk">
      <ellipse cx="1828" cy="752" rx="76" ry="15" fill="var(--sk-pale-strong)"/>
      <path d="M1794 752 C1804 710 1806 620 1804 512 L1758 468 L1776 456 L1812 490 L1824 446 L1846 446 L1854 494 L1896 458 L1910 472 L1858 518 C1856 622 1858 708 1874 752 Z" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="4.5" stroke-linejoin="round"/>
      <path d="M1836 450 L1846 450 L1854 494 L1858 518 C1856 622 1858 708 1874 752 L1844 752 C1838 696 1836 608 1836 450 Z" fill="var(--sk-pale-strong)"/>
      <path d="M1814 548 C1818 590 1816 648 1810 718 M1832 530 C1834 574 1832 628 1834 686 M1848 566 C1850 612 1850 668 1858 724" fill="none" stroke="var(--sk-blue-line)" stroke-width="2.4" stroke-linecap="round"/>
      <ellipse cx="1824" cy="618" rx="9" ry="14" fill="var(--sk-pale-strong)" stroke="var(--sk-blue-line)" stroke-width="2.4"/>
    </g>

    <g id="mixed-up-sentence-tree-canopy-mid">
      <path d="M1696 468 C1676 438 1692 396 1728 386 C1738 346 1778 322 1824 330 C1864 316 1906 336 1924 374 L1924 494 C1884 510 1832 508 1796 492 C1758 504 1714 494 1696 468 Z" fill="var(--sk-pale)" stroke="var(--sk-blue-line)" stroke-width="4" stroke-linejoin="round"/>
      <path d="M1744 416 Q1772 398 1804 414 M1838 390 Q1868 374 1898 392 M1766 464 Q1800 450 1834 466" fill="none" stroke="var(--sk-pale-border)" stroke-width="2.5" stroke-linecap="round"/>
    </g>

    <g id="mixed-up-sentence-tree-canopy-front">
      <path d="M1738 492 C1726 466 1744 438 1774 434 C1788 408 1828 404 1852 426 C1882 418 1912 436 1918 468 C1918 494 1894 514 1862 512 C1834 524 1794 520 1776 504 C1758 508 1744 502 1738 492 Z" fill="var(--sk-pale-strong)" stroke="var(--sk-blue-line)" stroke-width="3.5" stroke-linejoin="round"/>
      <path d="M1776 472 Q1802 458 1828 472 M1852 464 Q1876 452 1894 468" fill="none" stroke="var(--sk-blue-line)" stroke-width="2.2" stroke-linecap="round"/>
    </g>

    <!-- Full-width backyard picket fence -->
    <g id="mixed-up-sentence-fence-rails">
      <rect x="0" y="592" width="1920" height="18" fill="var(--sk-pale-strong)" stroke="var(--sk-blue-line)" stroke-width="3.5"/>
      <rect x="0" y="684" width="1920" height="18" fill="var(--sk-pale-strong)" stroke="var(--sk-blue-line)" stroke-width="3.5"/>
    </g>

    <g id="mixed-up-sentence-fence-pickets">
      <rect x="0" y="544" width="1920" height="198" fill="url(#mixed-up-sentence-picket-pat)"/>
    </g>

    <g id="mixed-up-sentence-fence-posts">
      <g id="mixed-up-sentence-post-1">
        <rect x="64" y="542" width="26" height="202" rx="3" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="4" stroke-linejoin="round"/>
        <path d="M58 542 L77 528 L96 542 Z" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="3.5" stroke-linejoin="round"/>
        <line x1="77" y1="554" x2="77" y2="732" stroke="var(--sk-pale-border)" stroke-width="2"/>
      </g>
      <g id="mixed-up-sentence-post-2">
        <rect x="340" y="542" width="26" height="202" rx="3" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="4" stroke-linejoin="round"/>
        <path d="M334 542 L353 528 L372 542 Z" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="3.5" stroke-linejoin="round"/>
        <line x1="353" y1="554" x2="353" y2="732" stroke="var(--sk-pale-border)" stroke-width="2"/>
      </g>
      <g id="mixed-up-sentence-post-3">
        <rect x="662" y="542" width="26" height="202" rx="3" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="4" stroke-linejoin="round"/>
        <path d="M656 542 L675 528 L694 542 Z" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="3.5" stroke-linejoin="round"/>
        <line x1="675" y1="554" x2="675" y2="732" stroke="var(--sk-pale-border)" stroke-width="2"/>
      </g>
      <g id="mixed-up-sentence-post-4">
        <rect x="942" y="542" width="26" height="202" rx="3" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="4" stroke-linejoin="round"/>
        <path d="M936 542 L955 528 L974 542 Z" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="3.5" stroke-linejoin="round"/>
        <line x1="955" y1="554" x2="955" y2="732" stroke="var(--sk-pale-border)" stroke-width="2"/>
      </g>
      <g id="mixed-up-sentence-post-5">
        <rect x="1218" y="542" width="26" height="202" rx="3" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="4" stroke-linejoin="round"/>
        <path d="M1212 542 L1231 528 L1250 542 Z" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="3.5" stroke-linejoin="round"/>
        <line x1="1231" y1="554" x2="1231" y2="732" stroke="var(--sk-pale-border)" stroke-width="2"/>
      </g>
      <g id="mixed-up-sentence-post-6">
        <rect x="1588" y="542" width="26" height="202" rx="3" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="4" stroke-linejoin="round"/>
        <path d="M1582 542 L1601 528 L1620 542 Z" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="3.5" stroke-linejoin="round"/>
        <line x1="1601" y1="554" x2="1601" y2="732" stroke="var(--sk-pale-border)" stroke-width="2"/>
      </g>
      <g id="mixed-up-sentence-post-7">
        <rect x="1874" y="542" width="26" height="202" rx="3" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="4" stroke-linejoin="round"/>
        <path d="M1868 542 L1887 528 L1906 542 Z" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="3.5" stroke-linejoin="round"/>
        <line x1="1887" y1="554" x2="1887" y2="732" stroke="var(--sk-pale-border)" stroke-width="2"/>
      </g>
    </g>

    <!-- Fence signs: Original order (left) and Reordered words (right) -->
    <g id="mixed-up-sentence-sign-original" transform="translate(465 612)">
      <rect x="-188" y="-34" width="12" height="68" rx="3" fill="var(--sk-pale-border)" stroke="var(--sk-navy)" stroke-width="2.5"/>
      <rect x="176" y="-34" width="12" height="68" rx="3" fill="var(--sk-pale-border)" stroke="var(--sk-navy)" stroke-width="2.5"/>
      <rect id="mixed-up-sentence-sign-original-plate" x="-180" y="-38" width="360" height="76" rx="12" fill="var(--sk-accent-soft)" stroke="var(--sk-accent)" stroke-width="5"/>
      <circle id="mixed-up-sentence-sign-original-bolt-l" cx="-162" cy="0" r="5" fill="var(--sk-accent)" stroke="var(--sk-navy)" stroke-width="2"/>
      <circle id="mixed-up-sentence-sign-original-bolt-r" cx="162" cy="0" r="5" fill="var(--sk-accent)" stroke="var(--sk-navy)" stroke-width="2"/>
      <polygon id="mixed-up-sentence-sign-original-tab" points="-20,-48 20,-48 0,-36" fill="var(--sk-accent)" stroke="var(--sk-navy)" stroke-width="2.5" stroke-linejoin="round"/>
      <text x="0" y="14" text-anchor="middle" font-family="inherit" font-size="40" font-weight="650" fill="var(--sk-navy)">Original order</text>
    </g>

    <g id="mixed-up-sentence-sign-reordered" transform="translate(1435 612)">
      <rect x="-203" y="-34" width="12" height="68" rx="3" fill="var(--sk-pale-border)" stroke="var(--sk-navy)" stroke-width="2.5"/>
      <rect x="191" y="-34" width="12" height="68" rx="3" fill="var(--sk-pale-border)" stroke="var(--sk-navy)" stroke-width="2.5"/>
      <rect id="mixed-up-sentence-sign-reordered-plate" x="-195" y="-38" width="390" height="76" rx="12" fill="var(--sk-card)" stroke="var(--sk-blue-line)" stroke-width="4"/>
      <circle id="mixed-up-sentence-sign-reordered-bolt-l" cx="-177" cy="0" r="5" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="2"/>
      <circle id="mixed-up-sentence-sign-reordered-bolt-r" cx="177" cy="0" r="5" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="2"/>
      <polygon id="mixed-up-sentence-sign-reordered-tab" points="-20,-48 20,-48 0,-36" fill="var(--sk-accent)" stroke="var(--sk-navy)" stroke-width="2.5" stroke-linejoin="round" opacity="0"/>
      <text x="0" y="14" text-anchor="middle" font-family="inherit" font-size="40" font-weight="650" fill="var(--sk-navy)">Reordered words</text>
    </g>

    <!-- Backyard lawn and running track -->
    <g id="mixed-up-sentence-lawn">
      <rect x="0" y="734" width="1920" height="130" fill="var(--sk-pale)"/>
      <line x1="0" y1="734" x2="1920" y2="734" stroke="var(--sk-blue-line)" stroke-width="4"/>
      <path d="M0 788 Q480 782 960 788 T1920 786 L1920 848 Q1440 854 960 848 T0 850 Z" fill="var(--sk-pale-strong)"/>
      <path d="M0 788 Q480 782 960 788 T1920 786" fill="none" stroke="var(--sk-pale-border)" stroke-width="2.5"/>
      <path d="M0 850 Q480 844 960 848 T1920 848" fill="none" stroke="var(--sk-pale-border)" stroke-width="2.5"/>
      <!-- Flat stepping stones -->
      <ellipse cx="420" cy="762" rx="44" ry="8" fill="var(--sk-card)" stroke="var(--sk-pale-border)" stroke-width="2.5"/>
      <ellipse cx="560" cy="766" rx="38" ry="7" fill="var(--sk-card)" stroke="var(--sk-pale-border)" stroke-width="2.5"/>
      <ellipse cx="1320" cy="764" rx="42" ry="8" fill="var(--sk-card)" stroke="var(--sk-pale-border)" stroke-width="2.5"/>
    </g>

    <!-- Galvanized metal dustbin on the left -->
    <g id="mixed-up-sentence-dustbin" transform="translate(158 686)">
      <ellipse cx="0" cy="68" rx="58" ry="12" fill="var(--sk-pale-strong)"/>
      <!-- Side carry handles -->
      <path d="M-46 -22 C-62 -22 -64 4 -44 6" fill="none" stroke="var(--sk-navy)" stroke-width="4" stroke-linecap="round"/>
      <path d="M46 -22 C62 -22 64 4 44 6" fill="none" stroke="var(--sk-navy)" stroke-width="4" stroke-linecap="round"/>
      <!-- Tapered body -->
      <path d="M-48 -46 L48 -46 L40 62 C40 67 -40 67 -40 62 Z" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="4.5" stroke-linejoin="round"/>
      <path d="M12 -46 L48 -46 L40 62 L10 65 Z" fill="var(--sk-pale-border)"/>
      <!-- Corrugation ribs -->
      <line x1="-28" y1="-36" x2="-24" y2="56" stroke="var(--sk-blue-line)" stroke-width="3" stroke-linecap="round"/>
      <line x1="-10" y1="-36" x2="-8" y2="58" stroke="var(--sk-blue-line)" stroke-width="3" stroke-linecap="round"/>
      <line x1="10" y1="-36" x2="8" y2="58" stroke="var(--sk-blue-line)" stroke-width="3" stroke-linecap="round"/>
      <line x1="28" y1="-36" x2="24" y2="56" stroke="var(--sk-blue-line)" stroke-width="3" stroke-linecap="round"/>
      <!-- Rolled rim -->
      <rect x="-54" y="-54" width="108" height="12" rx="5" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="4"/>
      <!-- Domed lid and top handle -->
      <path d="M-50 -54 C-46 -74 46 -74 50 -54 Z" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="4" stroke-linejoin="round"/>
      <path d="M-16 -70 C-16 -84 16 -84 16 -70" fill="none" stroke="var(--sk-navy)" stroke-width="4.5" stroke-linecap="round"/>
    </g>

    <!-- Backyard watering can near right tree -->
    <g id="mixed-up-sentence-watering-can" transform="translate(1734 724)">
      <ellipse cx="0" cy="28" rx="40" ry="8" fill="var(--sk-pale-strong)"/>
      <!-- Spout and rose -->
      <path d="M-24 12 L-62 -24 L-54 -32 L-22 -4 Z" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="3.5" stroke-linejoin="round"/>
      <ellipse cx="-62" cy="-30" rx="8" ry="13" transform="rotate(-42 -62 -30)" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="3.5"/>
      <!-- Rear curved handle -->
      <path d="M22 -24 C46 -26 48 16 24 18" fill="none" stroke="var(--sk-navy)" stroke-width="4.5" stroke-linecap="round"/>
      <path d="M-14 -24 C-14 -44 18 -44 22 -24" fill="none" stroke="var(--sk-navy)" stroke-width="4" stroke-linecap="round"/>
      <!-- Main can body -->
      <path d="M-24 -24 L24 -24 L26 24 C26 28 -26 28 -26 24 Z" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="4" stroke-linejoin="round"/>
      <rect x="6" y="-22" width="18" height="44" fill="var(--sk-blue-band)"/>
      <line x1="-24" y1="-8" x2="24" y2="-8" stroke="var(--sk-pale)" stroke-width="2.5"/>
    </g>

    <!-- Clothesline T-posts (left and right) -->
    <g id="mixed-up-sentence-post-left">
      <ellipse cx="250" cy="754" rx="22" ry="6" fill="var(--sk-pale-strong)"/>
      <rect x="238" y="732" width="24" height="22" rx="3" fill="var(--sk-blue-deep)" stroke="var(--sk-navy)" stroke-width="3.5"/>
      <rect x="243" y="452" width="14" height="282" rx="3" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="4"/>
      <!-- Diagonal braces -->
      <line x1="250" y1="504" x2="220" y2="462" stroke="var(--sk-navy)" stroke-width="4" stroke-linecap="round"/>
      <line x1="250" y1="504" x2="280" y2="462" stroke="var(--sk-navy)" stroke-width="4" stroke-linecap="round"/>
      <!-- Crossbar -->
      <rect x="210" y="450" width="80" height="14" rx="5" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="4"/>
      <circle cx="250" cy="457" r="4" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2"/>
      <!-- Rope cleat -->
      <path d="M234 568 L266 568 M242 560 L242 576" stroke="var(--sk-navy)" stroke-width="3.5" stroke-linecap="round"/>
      <!-- Pulley wheel -->
      <g id="mixed-up-sentence-pulley-left" transform="translate(274 468)">
        <circle cx="0" cy="0" r="10" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="3"/>
        <line x1="-7" y1="0" x2="7" y2="0" stroke="var(--sk-blue-line)" stroke-width="2"/>
        <circle cx="0" cy="0" r="3" fill="var(--sk-navy)"/>
      </g>
    </g>

    <g id="mixed-up-sentence-post-right">
      <ellipse cx="1660" cy="754" rx="22" ry="6" fill="var(--sk-pale-strong)"/>
      <rect x="1648" y="732" width="24" height="22" rx="3" fill="var(--sk-blue-deep)" stroke="var(--sk-navy)" stroke-width="3.5"/>
      <rect x="1653" y="452" width="14" height="282" rx="3" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="4"/>
      <!-- Diagonal braces -->
      <line x1="1660" y1="504" x2="1630" y2="462" stroke="var(--sk-navy)" stroke-width="4" stroke-linecap="round"/>
      <line x1="1660" y1="504" x2="1690" y2="462" stroke="var(--sk-navy)" stroke-width="4" stroke-linecap="round"/>
      <!-- Crossbar -->
      <rect x="1620" y="450" width="80" height="14" rx="5" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="4"/>
      <circle cx="1660" cy="457" r="4" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2"/>
      <!-- Rope cleat -->
      <path d="M1644 568 L1676 568 M1668 560 L1668 576" stroke="var(--sk-navy)" stroke-width="3.5" stroke-linecap="round"/>
      <!-- Pulley wheel -->
      <g id="mixed-up-sentence-pulley-right" transform="translate(1636 468)">
        <circle cx="0" cy="0" r="10" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="3"/>
        <line x1="-7" y1="0" x2="7" y2="0" stroke="var(--sk-blue-line)" stroke-width="2"/>
        <circle cx="0" cy="0" r="3" fill="var(--sk-navy)"/>
      </g>
    </g>

    <!-- Washing line rope -->
    <g id="mixed-up-sentence-washing-line">
      <path id="mixed-up-sentence-rope-path" d="M274 462 Q955 510 1636 462" fill="none" stroke="var(--sk-navy)" stroke-width="4" stroke-linecap="round"/>
    </g>

    <!-- Step 2 tracking indicators (hidden in Step 1, fades in smoothly in Step 2) -->
    <g id="mixed-up-sentence-step2-trackers" opacity="0">
      <!-- Subtle set bracket grouping all 3 unchanged word tiles -->
      <path d="M582 464 L582 452 L1328 452 L1328 464" fill="none" stroke="var(--sk-blue-line)" stroke-width="3" stroke-dasharray="10 8" stroke-linecap="round"/>
      <!-- Live chaser slot marker under left tile -->
      <g id="mixed-up-sentence-tracker-left" transform="translate(670 564)">
        <rect x="-56" y="-5" width="112" height="10" rx="5" fill="var(--sk-accent)" stroke="var(--sk-navy)" stroke-width="2"/>
      </g>
      <!-- Live chased slot marker under right tile -->
      <g id="mixed-up-sentence-tracker-right" transform="translate(1240 564)">
        <rect x="-56" y="-5" width="112" height="10" rx="5" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="2"/>
      </g>
    </g>

    <!-- Wooden word tile: CHASES (stays center) -->
    <g id="mixed-up-sentence-tile-chases" transform="translate(955 486)">
      <!-- Left clothes peg -->
      <g transform="translate(-88 -12)">
        <rect x="-7" y="-14" width="14" height="32" rx="4" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="3"/>
        <line x1="-6" y1="0" x2="6" y2="0" stroke="var(--sk-blue-line)" stroke-width="2.5"/>
      </g>
      <!-- Right clothes peg -->
      <g transform="translate(88 -12)">
        <rect x="-7" y="-14" width="14" height="32" rx="4" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="3"/>
        <line x1="-6" y1="0" x2="6" y2="0" stroke="var(--sk-blue-line)" stroke-width="2.5"/>
      </g>
      <!-- Wooden board -->
      <rect x="-124" y="4" width="248" height="72" rx="10" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="4.5"/>
      <rect x="-116" y="12" width="232" height="56" rx="6" fill="var(--sk-pale)" stroke="var(--sk-pale-border)" stroke-width="2"/>
      <line x1="-102" y1="22" x2="-34" y2="22" stroke="var(--sk-pale-border)" stroke-width="2" stroke-linecap="round"/>
      <line x1="48" y1="60" x2="104" y2="60" stroke="var(--sk-pale-border)" stroke-width="2" stroke-linecap="round"/>
      <text x="0" y="55" text-anchor="middle" font-family="inherit" font-size="44" font-weight="650" fill="var(--sk-navy)">CHASES</text>
    </g>

    <!-- Wooden word tile: DOG (swaps left <-> right) -->
    <g id="mixed-up-sentence-tile-dog" transform="translate(670 482)">
      <g transform="translate(-54 -12)">
        <rect id="mixed-up-sentence-peg-dog-l" x="-7" y="-14" width="14" height="32" rx="4" fill="var(--sk-accent-soft)" stroke="var(--sk-navy)" stroke-width="3"/>
        <line x1="-6" y1="0" x2="6" y2="0" stroke="var(--sk-accent)" stroke-width="2.5"/>
      </g>
      <g transform="translate(54 -12)">
        <rect id="mixed-up-sentence-peg-dog-r" x="-7" y="-14" width="14" height="32" rx="4" fill="var(--sk-accent-soft)" stroke="var(--sk-navy)" stroke-width="3"/>
        <line x1="-6" y1="0" x2="6" y2="0" stroke="var(--sk-accent)" stroke-width="2.5"/>
      </g>
      <rect id="mixed-up-sentence-tile-dog-board" x="-84" y="4" width="168" height="72" rx="10" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="4.5"/>
      <rect id="mixed-up-sentence-tile-dog-inner" x="-76" y="12" width="152" height="56" rx="6" fill="var(--sk-accent-soft)" stroke="var(--sk-accent)" stroke-width="2.5"/>
      <line x1="-64" y1="22" x2="-18" y2="22" stroke="var(--sk-pale-border)" stroke-width="2" stroke-linecap="round"/>
      <text x="0" y="55" text-anchor="middle" font-family="inherit" font-size="44" font-weight="650" fill="var(--sk-navy)">DOG</text>
    </g>

    <!-- Wooden word tile: CAT (swaps right <-> left) -->
    <g id="mixed-up-sentence-tile-cat" transform="translate(1240 482)">
      <g transform="translate(-54 -12)">
        <rect id="mixed-up-sentence-peg-cat-l" x="-7" y="-14" width="14" height="32" rx="4" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="3"/>
        <line x1="-6" y1="0" x2="6" y2="0" stroke="var(--sk-blue-line)" stroke-width="2.5"/>
      </g>
      <g transform="translate(54 -12)">
        <rect id="mixed-up-sentence-peg-cat-r" x="-7" y="-14" width="14" height="32" rx="4" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="3"/>
        <line x1="-6" y1="0" x2="6" y2="0" stroke="var(--sk-blue-line)" stroke-width="2.5"/>
      </g>
      <rect id="mixed-up-sentence-tile-cat-board" x="-84" y="4" width="168" height="72" rx="10" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="4.5"/>
      <rect id="mixed-up-sentence-tile-cat-inner" x="-76" y="12" width="152" height="56" rx="6" fill="var(--sk-pale)" stroke="var(--sk-pale-border)" stroke-width="2.5"/>
      <line x1="18" y1="60" x2="64" y2="60" stroke="var(--sk-pale-border)" stroke-width="2" stroke-linecap="round"/>
      <text x="0" y="55" text-anchor="middle" font-family="inherit" font-size="44" font-weight="650" fill="var(--sk-navy)">CAT</text>
    </g>

    <!-- Dust puffs behind running paws -->
    <g id="mixed-up-sentence-dust-puffs">
      <ellipse id="mixed-up-sentence-dust-0" cx="-200" cy="832" rx="16" ry="7" fill="var(--sk-card)" stroke="var(--sk-pale-border)" stroke-width="2" opacity="0"/>
      <ellipse id="mixed-up-sentence-dust-1" cx="-200" cy="834" rx="12" ry="5" fill="var(--sk-card)" stroke="var(--sk-pale-border)" stroke-width="2" opacity="0"/>
      <ellipse id="mixed-up-sentence-dust-2" cx="-200" cy="830" rx="14" ry="6" fill="var(--sk-card)" stroke="var(--sk-pale-border)" stroke-width="2" opacity="0"/>
      <ellipse id="mixed-up-sentence-dust-3" cx="-200" cy="833" rx="15" ry="6" fill="var(--sk-card)" stroke="var(--sk-pale-border)" stroke-width="2" opacity="0"/>
    </g>

    <!-- Running Dog (~295 px long, articulated legs, torso, head, floppy ear, tail) -->
    <g id="mixed-up-sentence-dog" transform="translate(520 768)">
      <ellipse id="mixed-up-sentence-dog-shadow" cx="0" cy="68" rx="96" ry="12" fill="var(--sk-pale-border)" opacity="0.7"/>
      <g id="mixed-up-sentence-dog-body-rig">
        <!-- Far back leg -->
        <g id="mixed-up-sentence-dog-leg-bl" transform="translate(-66 10)">
          <path d="M-12 -4 C-22 14 -24 30 -14 42 L-8 56 L10 56 C12 48 4 46 2 40 L10 18 C14 6 6 -6 -12 -4 Z" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="4" stroke-linejoin="round"/>
        </g>
        <!-- Far front leg -->
        <g id="mixed-up-sentence-dog-leg-fl" transform="translate(54 12)">
          <path d="M-8 -4 L-6 46 L12 54 C14 46 6 42 5 36 L10 -2 Z" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="4" stroke-linejoin="round"/>
        </g>
        <!-- Tail -->
        <g id="mixed-up-sentence-dog-tail" transform="translate(-88 -14)">
          <path d="M2 6 C-26 2 -48 -14 -60 -34 C-46 -36 -30 -24 -12 -12 C-4 -6 2 -2 6 2 Z" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="4" stroke-linejoin="round"/>
          <path d="M-40 -26 C-48 -31 -55 -34 -60 -34 C-54 -25 -46 -18 -36 -12 Z" fill="var(--sk-pale)"/>
        </g>
        <!-- Torso -->
        <g id="mixed-up-sentence-dog-torso">
          <path d="M-86 -14 C-64 -26 -14 -24 34 -24 C56 -24 72 -30 84 -24 C90 -10 86 12 68 22 C44 34 10 24 -24 22 C-52 20 -72 26 -88 12 C-94 2 -92 -8 -86 -14 Z" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="4.5" stroke-linejoin="round"/>
          <!-- Saddle patch -->
          <path d="M-54 -21 C-22 -24 14 -24 40 -23 C36 -4 14 4 -18 2 C-40 0 -52 -8 -54 -21 Z" fill="var(--sk-blue-band)"/>
          <!-- Pale chest trim -->
          <path d="M48 22 C66 18 80 6 84 -10 C74 0 60 8 42 12 Z" fill="var(--sk-pale)"/>
          <!-- Collar and round tag -->
          <path d="M66 -25 C76 -16 84 -4 86 8 L76 14 C72 2 64 -10 56 -22 Z" fill="var(--sk-blue-deep)" stroke="var(--sk-navy)" stroke-width="3.5" stroke-linejoin="round"/>
          <circle cx="84" cy="18" r="7" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2.5"/>
        </g>
        <!-- Head and floppy ear -->
        <g id="mixed-up-sentence-dog-head" transform="translate(78 -24)">
          <path d="M-6 4 C-4 -14 10 -28 30 -26 C42 -24 48 -14 66 -10 C72 -8 72 2 64 6 L38 10 C42 16 36 22 22 18 L4 14 Z" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="4.5" stroke-linejoin="round"/>
          <!-- Pale muzzle -->
          <path d="M36 -10 C46 -12 58 -10 66 -8 C70 -4 68 3 62 5 L38 8 Z" fill="var(--sk-pale)"/>
          <!-- Open mouth and tongue -->
          <path d="M38 8 L58 6 C54 14 44 16 36 14 Z" fill="var(--sk-navy)"/>
          <path d="M44 11 C48 18 54 18 56 12" fill="var(--sk-accent-soft)" stroke="var(--sk-navy)" stroke-width="2.5" stroke-linecap="round"/>
          <!-- Nose and eye -->
          <ellipse cx="66" cy="-6" rx="6" ry="5" fill="var(--sk-navy)"/>
          <circle cx="28" cy="-12" r="4.8" fill="var(--sk-navy)"/>
          <circle cx="29.5" cy="-13.5" r="1.6" fill="var(--sk-card)"/>
          <!-- Floppy ear -->
          <g id="mixed-up-sentence-dog-ear" transform="translate(10 -18)">
            <path d="M0 0 C-14 2 -22 18 -14 32 C-6 36 6 26 8 10 C8 4 5 0 0 0 Z" fill="var(--sk-blue-deep)" stroke="var(--sk-navy)" stroke-width="4" stroke-linejoin="round"/>
          </g>
        </g>
        <!-- Near back leg -->
        <g id="mixed-up-sentence-dog-leg-br" transform="translate(-58 12)">
          <path d="M-12 -6 C-24 14 -24 30 -14 42 L-6 56 L14 56 C16 48 6 46 4 40 L12 16 C16 4 8 -8 -12 -6 Z" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="4.5" stroke-linejoin="round"/>
          <path d="M-4 48 L12 48 L14 56 L-6 56 Z" fill="var(--sk-pale)"/>
        </g>
        <!-- Near front leg -->
        <g id="mixed-up-sentence-dog-leg-fr" transform="translate(62 12)">
          <path d="M-8 -4 L-6 46 L14 54 C16 46 6 42 6 36 L12 -2 Z" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="4.5" stroke-linejoin="round"/>
          <path d="M-4 46 L12 48 L14 54 L-6 52 Z" fill="var(--sk-pale)"/>
        </g>
      </g>
    </g>

    <!-- Running Cat (~290 px long, articulated legs, torso, tabby stripes, head, whiskers, S-tail) -->
    <g id="mixed-up-sentence-cat" transform="translate(940 772)">
      <ellipse id="mixed-up-sentence-cat-shadow" cx="0" cy="64" rx="88" ry="11" fill="var(--sk-pale-border)" opacity="0.7"/>
      <g id="mixed-up-sentence-cat-body-rig">
        <!-- Far back leg -->
        <g id="mixed-up-sentence-cat-leg-bl" transform="translate(-60 10)">
          <path d="M-10 -4 C-18 12 -18 28 -10 38 L-4 52 L10 52 C12 46 4 44 2 38 L10 14 C12 4 4 -6 -10 -4 Z" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="4" stroke-linejoin="round"/>
        </g>
        <!-- Far front leg -->
        <g id="mixed-up-sentence-cat-leg-fl" transform="translate(52 10)">
          <path d="M-6 -4 L-4 44 L10 52 C12 46 4 42 4 36 L8 -2 Z" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="4" stroke-linejoin="round"/>
        </g>
        <!-- Long streaming S-tail -->
        <g id="mixed-up-sentence-cat-tail" transform="translate(-78 -10)">
          <path d="M2 2 C-24 6 -44 -14 -74 -26 C-78 -28 -80 -22 -74 -18 C-46 -4 -26 16 4 10 Z" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="4" stroke-linejoin="round"/>
          <line x1="-22" y1="6" x2="-18" y2="-1" stroke="var(--sk-blue-line)" stroke-width="3.5" stroke-linecap="round"/>
          <line x1="-44" y1="-6" x2="-40" y2="-14" stroke="var(--sk-blue-line)" stroke-width="3.5" stroke-linecap="round"/>
          <line x1="-64" y1="-16" x2="-60" y2="-23" stroke="var(--sk-blue-line)" stroke-width="3.5" stroke-linecap="round"/>
        </g>
        <!-- Sleek torso with tabby stripes -->
        <g id="mixed-up-sentence-cat-torso">
          <path d="M-78 -12 C-54 -24 -8 -24 36 -20 C54 -18 68 -20 76 -14 C80 -2 74 14 58 18 C32 24 -8 18 -36 18 C-58 18 -74 20 -82 8 C-86 0 -84 -8 -78 -12 Z" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="4.5" stroke-linejoin="round"/>
          <path d="M-64 -16 C-30 -24 14 -24 44 -18 C34 -6 0 -6 -48 -8 Z" fill="var(--sk-pale-strong)"/>
          <!-- Tabby stripes -->
          <path d="M-42 -19 L-38 -4 M-22 -21 L-18 -4 M-2 -21 L2 -5 M18 -20 L20 -5" stroke="var(--sk-blue-line)" stroke-width="4" stroke-linecap="round"/>
          <!-- Collar and bell -->
          <path d="M62 -18 C70 -10 74 0 74 10" fill="none" stroke="var(--sk-blue-mid)" stroke-width="5" stroke-linecap="round"/>
          <circle cx="75" cy="14" r="5.5" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="2.5"/>
        </g>
        <!-- Feline head, pointed ears, whiskers -->
        <g id="mixed-up-sentence-cat-head" transform="translate(74 -18)">
          <!-- Far ear -->
          <polygon points="18,-22 28,-44 36,-20" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="4" stroke-linejoin="round"/>
          <!-- Head silhouette -->
          <path d="M-4 4 C-4 -14 10 -24 24 -22 C38 -20 46 -10 46 2 C46 14 34 18 20 18 C8 18 -4 14 -4 4 Z" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="4.5" stroke-linejoin="round"/>
          <!-- Near ear -->
          <polygon points="4,-18 10,-44 24,-22" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="4" stroke-linejoin="round"/>
          <polygon points="9,-22 12,-35 20,-23" fill="var(--sk-pale-strong)"/>
          <!-- Eye, triangular nose, mouth -->
          <ellipse cx="28" cy="-4" rx="4.2" ry="5" fill="var(--sk-navy)"/>
          <circle cx="29.5" cy="-5.5" r="1.5" fill="var(--sk-card)"/>
          <polygon points="42,0 47,0 44.5,4" fill="var(--sk-navy)"/>
          <path d="M38 8 Q43 11 46 6" fill="none" stroke="var(--sk-navy)" stroke-width="2.5" stroke-linecap="round"/>
          <!-- Whiskers -->
          <line x1="44" y1="3" x2="62" y2="-1" stroke="var(--sk-navy)" stroke-width="2" stroke-linecap="round"/>
          <line x1="44" y1="6" x2="62" y2="6" stroke="var(--sk-navy)" stroke-width="2" stroke-linecap="round"/>
          <line x1="43" y1="9" x2="60" y2="13" stroke="var(--sk-navy)" stroke-width="2" stroke-linecap="round"/>
        </g>
        <!-- Near back leg -->
        <g id="mixed-up-sentence-cat-leg-br" transform="translate(-52 10)">
          <path d="M-10 -4 C-18 12 -18 28 -10 38 L-4 54 L12 54 C14 48 6 44 4 38 L10 14 C14 4 6 -6 -10 -4 Z" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="4.5" stroke-linejoin="round"/>
        </g>
        <!-- Near front leg -->
        <g id="mixed-up-sentence-cat-leg-fr" transform="translate(58 10)">
          <path d="M-6 -4 L-4 44 L12 54 C14 46 6 42 5 36 L10 -2 Z" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="4.5" stroke-linejoin="round"/>
        </g>
      </g>
    </g>

    <!-- Foreground grass tufts (sway gently in breeze) -->
    <g id="mixed-up-sentence-grass-tufts">
      <g id="mixed-up-sentence-grass-1" transform="translate(102 742)">
        <path d="M0 0 Q-8 -18 -14 -26 M0 0 Q2 -20 0 -30 M0 0 Q10 -16 16 -24" fill="none" stroke="var(--sk-blue-line)" stroke-width="3.2" stroke-linecap="round"/>
      </g>
      <g id="mixed-up-sentence-grass-2" transform="translate(310 744)">
        <path d="M0 0 Q-6 -16 -12 -22 M0 0 Q4 -18 6 -26 M0 0 Q12 -12 16 -18" fill="none" stroke="var(--sk-blue-line)" stroke-width="3.2" stroke-linecap="round"/>
      </g>
      <g id="mixed-up-sentence-grass-3" transform="translate(760 742)">
        <path d="M0 0 Q-8 -14 -14 -20 M0 0 Q0 -20 2 -28 M0 0 Q10 -14 14 -20" fill="none" stroke="var(--sk-blue-line)" stroke-width="3.2" stroke-linecap="round"/>
      </g>
      <g id="mixed-up-sentence-grass-4" transform="translate(1160 744)">
        <path d="M0 0 Q-8 -16 -12 -24 M0 0 Q2 -18 4 -26 M0 0 Q12 -14 16 -20" fill="none" stroke="var(--sk-blue-line)" stroke-width="3.2" stroke-linecap="round"/>
      </g>
      <g id="mixed-up-sentence-grass-5" transform="translate(1540 742)">
        <path d="M0 0 Q-8 -16 -14 -22 M0 0 Q2 -20 0 -28 M0 0 Q10 -14 16 -22" fill="none" stroke="var(--sk-blue-line)" stroke-width="3.2" stroke-linecap="round"/>
      </g>
      <g id="mixed-up-sentence-grass-6" transform="translate(1840 756)">
        <path d="M0 0 Q-8 -16 -14 -24 M0 0 Q2 -20 4 -28 M0 0 Q10 -14 16 -20" fill="none" stroke="var(--sk-blue-line)" stroke-width="3.2" stroke-linecap="round"/>
      </g>
    </g>

    <!-- Drifting backyard leaves near the tree -->
    <g id="mixed-up-sentence-drifting-leaves">
      <path id="mixed-up-sentence-leaf-1" d="M-8 0 Q0 -7 8 0 Q0 7 -8 0 Z" fill="var(--sk-pale-strong)" stroke="var(--sk-blue-line)" stroke-width="2" transform="translate(1690 520)"/>
      <path id="mixed-up-sentence-leaf-2" d="M-7 0 Q0 -6 7 0 Q0 6 -7 0 Z" fill="var(--sk-pale)" stroke="var(--sk-blue-line)" stroke-width="2" transform="translate(1760 560)"/>
    </g>
  </g>
</svg>`;

JavaScript
FILE: scene.js
Scene.register('mixed-up-sentence', {
  setup(api) {
    const root = api.slide;
    const q = (id) => root.querySelector('#mixed-up-sentence-' + id);

    this.stepNum = 1;

    // Scene elements
    this.el = {
      canopyMid: q('tree-canopy-mid'),
      canopyFront: q('tree-canopy-front'),
      ropePath: q('rope-path'),
      pulleyL: q('pulley-left'),
      pulleyR: q('pulley-right'),

      // Fence signs
      signOrig: q('sign-original'),
      signOrigPlate: q('sign-original-plate'),
      signOrigBoltL: q('sign-original-bolt-l'),
      signOrigBoltR: q('sign-original-bolt-r'),
      signOrigTab: q('sign-original-tab'),

      signReord: q('sign-reordered'),
      signReordPlate: q('sign-reordered-plate'),
      signReordBoltL: q('sign-reordered-bolt-l'),
      signReordBoltR: q('sign-reordered-bolt-r'),
      signReordTab: q('sign-reordered-tab'),

      // Step 2 trackers
      step2Trackers: q('step2-trackers'),
      trackerLeft: q('tracker-left'),
      trackerRight: q('tracker-right'),

      // Word tiles
      tileDog: q('tile-dog'),
      tileDogInner: q('tile-dog-inner'),
      pegDogL: q('peg-dog-l'),
      pegDogR: q('peg-dog-r'),

      tileChases: q('tile-chases'),

      tileCat: q('tile-cat'),
      tileCatInner: q('tile-cat-inner'),
      pegCatL: q('peg-cat-l'),
      pegCatR: q('peg-cat-r'),

      // Dog rig
      dog: q('dog'),
      dogShadow: q('dog-shadow'),
      dogBodyRig: q('dog-body-rig'),
      dogHead: q('dog-head'),
      dogEar: q('dog-ear'),
      dogTail: q('dog-tail'),
      dogLegFL: q('dog-leg-fl'),
      dogLegFR: q('dog-leg-fr'),
      dogLegBL: q('dog-leg-bl'),
      dogLegBR: q('dog-leg-br'),

      // Cat rig
      cat: q('cat'),
      catShadow: q('cat-shadow'),
      catBodyRig: q('cat-body-rig'),
      catHead: q('cat-head'),
      catTail: q('cat-tail'),
      catLegFL: q('cat-leg-fl'),
      catLegFR: q('cat-leg-fr'),
      catLegBL: q('cat-leg-bl'),
      catLegBR: q('cat-leg-br'),

      // Ambient details
      dust: [q('dust-0'), q('dust-1'), q('dust-2'), q('dust-3')],
      grass: [
        q('grass-1'), q('grass-2'), q('grass-3'),
        q('grass-4'), q('grass-5'), q('grass-6'),
      ],
      leaf1: q('leaf-1'),
      leaf2: q('leaf-2'),
    };

    // Track last sign/tile highlight state to avoid redundant attribute writes
    this.lastActiveMode = -1;
  },

  step(n, api) {
    this.stepNum = n;
  },

  draw(api, t, dt) {
    const el = this.el;
    if (!el || !el.dog) return;

    // ------------------------------------------------------------------
    // 1. Cycle choreography (12 s total: 6 s DOG CHASES CAT, 6 s CAT CHASES DOG)
    // ------------------------------------------------------------------
    const CYCLE = 12.0;
    const HALF = 6.0;
    const SWAP_DUR = 0.9;
    const u = ((t % CYCLE) + CYCLE) % CYCLE;
    const isPhaseB = u >= HALF;
    const phaseTime = isPhaseB ? (u - HALF) : u; // 0 .. 6.0
    const p = phaseTime / HALF;                  // 0 .. 1.0

    // Lead animal runs left-to-right from x = -180 to x = 2420; chaser follows 380 px behind
    const leadX = -180 + p * 2600;
    const followX = leadX - 380;

    // In Phase A (Original order: DOG CHASES CAT), Cat leads and Dog follows.
    // In Phase B (Reordered words: CAT CHASES DOG), Dog leads and Cat follows.
    const catX = isPhaseB ? followX : leadX;
    const dogX = isPhaseB ? leadX : followX;

    // ------------------------------------------------------------------
    // 2. Washing line catenary & breeze sway
    // ------------------------------------------------------------------
    const xL = 274;
    const xR = 1636;
    const xMid = 955;
    const halfSpan = (xR - xL) * 0.5;
    const yAnchor = 462;
    const sag = 24 + Math.sin(t * 1.45) * 3.2;

    const ropeY = (x) => {
      const nx = (x - xMid) / halfSpan;
      return yAnchor + sag * (1 - nx * nx);
    };

    const ctrlY = yAnchor + sag * 2;
    el.ropePath.setAttribute('d', `M${xL} ${yAnchor} Q${xMid} ${ctrlY.toFixed(1)} ${xR} ${yAnchor}`);

    // Subtle pulley rotation responding to rope sway
    const pulleyAngle = Math.sin(t * 1.45) * 8;
    el.pulleyL.setAttribute('transform', `translate(274 468) rotate(${pulleyAngle.toFixed(1)})`);
    el.pulleyR.setAttribute('transform', `translate(1636 468) rotate(${(-pulleyAngle).toFixed(1)})`);

    // ------------------------------------------------------------------
    // 3. Wooden word tiles (DOG, CHASES, CAT) & smooth swap on washing line
    // ------------------------------------------------------------------
    const X_LEFT = 670;
    const X_RIGHT = 1240;

    // swapProgress: 0 = DOG left / CAT right, 1 = CAT left / DOG right
    let swapProgress = isPhaseB ? 1 : 0;
    let swapVel = 0;
    let arcFactor = 0;

    if (u >= HALF - SWAP_DUR && u < HALF) {
      // Transitioning from Phase A -> Phase B
      const s = (u - (HALF - SWAP_DUR)) / SWAP_DUR;
      swapProgress = s * s * (3 - 2 * s);
      swapVel = 6 * s * (1 - s); // positive rightward for DOG
      arcFactor = Math.sin(Math.PI * s);
    } else if (u >= CYCLE - SWAP_DUR) {
      // Transitioning from Phase B -> Phase A
      const s = (u - (CYCLE - SWAP_DUR)) / SWAP_DUR;
      swapProgress = 1 - (s * s * (3 - 2 * s));
      swapVel = -6 * s * (1 - s); // negative leftward for DOG
      arcFactor = Math.sin(Math.PI * s);
    }

    const dogTileX = X_LEFT + (X_RIGHT - X_LEFT) * swapProgress;
    const catTileX = X_RIGHT - (X_RIGHT - X_LEFT) * swapProgress;

    // Slight vertical clearance arc during the cross-over so tiles glide cleanly past each other
    const dogTileY = ropeY(dogTileX) + arcFactor * (swapVel >= 0 ? 10 : -5);
    const catTileY = ropeY(catTileX) + arcFactor * (swapVel >= 0 ? -5 : 10);
    const chasesTileY = ropeY(xMid);

    // Gentle pendulum sway in the breeze + inertia tilt during swap
    const dogTileRot = Math.sin(t * 2.1 + 0.4) * 1.8 - swapVel * 7.5;
    const chasesTileRot = Math.sin(t * 1.85 + 1.6) * 1.5;
    const catTileRot = Math.sin(t * 2.25 + 2.8) * 1.8 + swapVel * 7.5;

    el.tileDog.setAttribute('transform', `translate(${dogTileX.toFixed(1)} ${dogTileY.toFixed(1)}) rotate(${dogTileRot.toFixed(2)})`);
    el.tileChases.setAttribute('transform', `translate(${xMid} ${chasesTileY.toFixed(1)}) rotate(${chasesTileRot.toFixed(2)})`);
    el.tileCat.setAttribute('transform', `translate(${catTileX.toFixed(1)} ${catTileY.toFixed(1)}) rotate(${catTileRot.toFixed(2)})`);

    // ------------------------------------------------------------------
    // 4. Fence sign & active chaser tile highlighting
    // ------------------------------------------------------------------
    const activeMode = swapProgress >= 0.5 ? 1 : 0; // 0 = Original order, 1 = Reordered words

    if (activeMode !== this.lastActiveMode) {
      this.lastActiveMode = activeMode;
      const origOn = activeMode === 0;

      // Original order sign
      el.signOrigPlate.setAttribute('fill', origOn ? 'var(--sk-accent-soft)' : 'var(--sk-card)');
      el.signOrigPlate.setAttribute('stroke', origOn ? 'var(--sk-accent)' : 'var(--sk-blue-line)');
      el.signOrigPlate.setAttribute('stroke-width', origOn ? '5' : '3.5');
      el.signOrigBoltL.setAttribute('fill', origOn ? 'var(--sk-accent)' : 'var(--sk-pale-strong)');
      el.signOrigBoltR.setAttribute('fill', origOn ? 'var(--sk-accent)' : 'var(--sk-pale-strong)');
      el.signOrigTab.setAttribute('opacity', origOn ? '1' : '0');
      el.signOrig.setAttribute('opacity', origOn ? '1' : '0.58');

      // Reordered words sign
      el.signReordPlate.setAttribute('fill', origOn ? 'var(--sk-card)' : 'var(--sk-accent-soft)');
      el.signReordPlate.setAttribute('stroke', origOn ? 'var(--sk-blue-line)' : 'var(--sk-accent)');
      el.signReordPlate.setAttribute('stroke-width', origOn ? '3.5' : '5');
      el.signReordBoltL.setAttribute('fill', origOn ? 'var(--sk-pale-strong)' : 'var(--sk-accent)');
      el.signReordBoltR.setAttribute('fill', origOn ? 'var(--sk-pale-strong)' : 'var(--sk-accent)');
      el.signReordTab.setAttribute('opacity', origOn ? '0' : '1');
      el.signReord.setAttribute('opacity', origOn ? '0.58' : '1');

      // Highlight the leftmost tile (who is chasing) with accent-soft
      el.tileDogInner.setAttribute('fill', origOn ? 'var(--sk-accent-soft)' : 'var(--sk-pale)');
      el.tileDogInner.setAttribute('stroke', origOn ? 'var(--sk-accent)' : 'var(--sk-pale-border)');
      el.pegDogL.setAttribute('fill', origOn ? 'var(--sk-accent-soft)' : 'var(--sk-pale-strong)');
      el.pegDogR.setAttribute('fill', origOn ? 'var(--sk-accent-soft)' : 'var(--sk-pale-strong)');

      el.tileCatInner.setAttribute('fill', origOn ? 'var(--sk-pale)' : 'var(--sk-accent-soft)');
      el.tileCatInner.setAttribute('stroke', origOn ? 'var(--sk-pale-border)' : 'var(--sk-accent)');
      el.pegCatL.setAttribute('fill', origOn ? 'var(--sk-pale-strong)' : 'var(--sk-accent-soft)');
      el.pegCatR.setAttribute('fill', origOn ? 'var(--sk-pale-strong)' : 'var(--sk-accent-soft)');
    }

    // Gentle pulse on active sign scale
    const activePulse = 1 + Math.sin(t * 3.2) * 0.012;
    if (activeMode === 0) {
      el.signOrig.setAttribute('transform', `translate(465 612) scale(${activePulse.toFixed(4)})`);
      el.signReord.setAttribute('transform', 'translate(1435 612) scale(1)');
    } else {
      el.signOrig.setAttribute('transform', 'translate(465 612) scale(1)');
      el.signReord.setAttribute('transform', `translate(1435 612) scale(${activePulse.toFixed(4)})`);
    }

    // ------------------------------------------------------------------
    // 5. Step 2 tracking bars (hidden in Step 1, smooth fade-in in Step 2)
    // ------------------------------------------------------------------
    if (this.stepNum >= 2) {
      const elapsed = Math.max(0, t - (api.stepStarted || 0));
      const alpha = Math.min(1, elapsed / 0.45);
      el.step2Trackers.setAttribute('opacity', alpha.toFixed(3));

      const leftY = ropeY(X_LEFT) + 86 + Math.sin(t * 4.5) * 1.8;
      const rightY = ropeY(X_RIGHT) + 86 + Math.sin(t * 4.5 + 1.5) * 1.8;
      el.trackerLeft.setAttribute('transform', `translate(${X_LEFT} ${leftY.toFixed(1)})`);
      el.trackerRight.setAttribute('transform', `translate(${X_RIGHT} ${rightY.toFixed(1)})`);
    } else {
      el.step2Trackers.setAttribute('opacity', '0');
    }

    // ------------------------------------------------------------------
    // 6. Articulated Dog running gait
    // ------------------------------------------------------------------
    const phDog = t * 11.2;
    const dogBob = -Math.abs(Math.cos(phDog)) * 10;
    const dogPitch = Math.cos(phDog) * 6.5;
    const dogHeadRot = -dogPitch * 0.6 + Math.sin(phDog) * 2.5;
    const dogEarRot = -10 + Math.sin(phDog - 1.1) * 17;
    const dogTailRot = Math.sin(phDog * 0.9 - 0.8) * 14;

    const dogFR = Math.sin(phDog) * 42;
    const dogFL = Math.sin(phDog + 0.62) * 40;
    const dogBR = -Math.sin(phDog - 0.35) * 44;
    const dogBL = -Math.sin(phDog + 0.28) * 42;

    el.dog.setAttribute('transform', `translate(${dogX.toFixed(1)} 768)`);
    el.dogBodyRig.setAttribute('transform', `translate(0 ${dogBob.toFixed(1)}) rotate(${dogPitch.toFixed(2)})`);
    el.dogHead.setAttribute('transform', `translate(78 -24) rotate(${dogHeadRot.toFixed(2)})`);
    el.dogEar.setAttribute('transform', `translate(10 -18) rotate(${dogEarRot.toFixed(2)})`);
    el.dogTail.setAttribute('transform', `translate(-88 -14) rotate(${dogTailRot.toFixed(2)})`);
    el.dogLegFR.setAttribute('transform', `translate(62 12) rotate(${dogFR.toFixed(1)})`);
    el.dogLegFL.setAttribute('transform', `translate(54 12) rotate(${dogFL.toFixed(1)})`);
    el.dogLegBR.setAttribute('transform', `translate(-58 12) rotate(${dogBR.toFixed(1)})`);
    el.dogLegBL.setAttribute('transform', `translate(-66 10) rotate(${dogBL.toFixed(1)})`);
    el.dogShadow.setAttribute('rx', (96 - Math.abs(Math.cos(phDog)) * 12).toFixed(1));

    // ------------------------------------------------------------------
    // 7. Articulated Cat running gait (quicker, sleeker feline bound)
    // ------------------------------------------------------------------
    const phCat = t * 13.0 + 1.1;
    const catBob = -Math.abs(Math.cos(phCat)) * 12;
    const catPitch = Math.cos(phCat) * 8.0;
    const catHeadRot = -catPitch * 0.72 + Math.sin(phCat) * 2.0;
    const catTailRot = Math.sin(phCat * 0.85 - 0.6) * 16;

    const catFR = Math.sin(phCat) * 48;
    const catFL = Math.sin(phCat + 0.55) * 46;
    const catBR = -Math.sin(phCat - 0.30) * 50;
    const catBL = -Math.sin(phCat + 0.25) * 48;

    el.cat.setAttribute('transform', `translate(${catX.toFixed(1)} 772)`);
    el.catBodyRig.setAttribute('transform', `translate(0 ${catBob.toFixed(1)}) rotate(${catPitch.toFixed(2)})`);
    el.catHead.setAttribute('transform', `translate(74 -18) rotate(${catHeadRot.toFixed(2)})`);
    el.catTail.setAttribute('transform', `translate(-78 -10) rotate(${catTailRot.toFixed(2)})`);
    el.catLegFR.setAttribute('transform', `translate(58 10) rotate(${catFR.toFixed(1)})`);
    el.catLegFL.setAttribute('transform', `translate(52 10) rotate(${catFL.toFixed(1)})`);
    el.catLegBR.setAttribute('transform', `translate(-52 10) rotate(${catBR.toFixed(1)})`);
    el.catLegBL.setAttribute('transform', `translate(-60 10) rotate(${catBL.toFixed(1)})`);
    el.catShadow.setAttribute('rx', (88 - Math.abs(Math.cos(phCat)) * 13).toFixed(1));

    // ------------------------------------------------------------------
    // 8. Paw dust puffs trailing behind both animals
    // ------------------------------------------------------------------
    for (let i = 0; i < 4; i++) {
      const puff = el.dust[i];
      const anchorX = i < 2 ? dogX : catX;
      const offsetPhase = ((t * 2.6 + i * 0.47) % 1);
      const px = anchorX - 74 - offsetPhase * 68;
      const py = 834 - offsetPhase * 16;
      const op = (anchorX > -40 && anchorX < 2040) ? (1 - offsetPhase) * 0.65 : 0;
      const sc = 0.6 + offsetPhase * 0.7;
      puff.setAttribute('cx', px.toFixed(1));
      puff.setAttribute('cy', py.toFixed(1));
      puff.setAttribute('rx', (13 * sc).toFixed(1));
      puff.setAttribute('ry', (5.5 * sc).toFixed(1));
      puff.setAttribute('opacity', op.toFixed(2));
    }

    // ------------------------------------------------------------------
    // 9. Quiet ambient motion: tree canopy, grass tufts, drifting leaves
    // ------------------------------------------------------------------
    const treeSway1 = Math.sin(t * 0.85) * 1.4;
    const treeSway2 = Math.sin(t * 1.15 + 0.9) * 1.9;
    el.canopyMid.setAttribute('transform', `rotate(${treeSway1.toFixed(2)} 1828 490)`);
    el.canopyFront.setAttribute('transform', `rotate(${treeSway2.toFixed(2)} 1828 500)`);

    const grassX = [102, 310, 760, 1160, 1540, 1840];
    const grassY = [742, 744, 742, 744, 742, 756];
    for (let i = 0; i < el.grass.length; i++) {
      const sway = Math.sin(t * 1.7 + i * 1.15) * 5.5;
      el.grass[i].setAttribute('transform', `translate(${grassX[i]} ${grassY[i]}) skewX(${sway.toFixed(1)})`);
    }

    // Two drifting leaves looping gently down from the tree canopy
    const lf1 = (t * 0.14) % 1;
    const lx1 = 1730 - lf1 * 110 + Math.sin(lf1 * Math.PI * 3) * 18;
    const ly1 = 495 + lf1 * 230;
    const lr1 = lf1 * 160 + Math.sin(t * 2.2) * 20;
    const lo1 = Math.sin(lf1 * Math.PI) * 0.85;
    el.leaf1.setAttribute('transform', `translate(${lx1.toFixed(1)} ${ly1.toFixed(1)}) rotate(${lr1.toFixed(1)})`);
    el.leaf1.setAttribute('opacity', lo1.toFixed(2));

    const lf2 = ((t * 0.11) + 0.52) % 1;
    const lx2 = 1785 - lf2 * 95 + Math.cos(lf2 * Math.PI * 3) * 16;
    const ly2 = 505 + lf2 * 220;
    const lr2 = -lf2 * 140 + Math.cos(t * 1.9) * 18;
    const lo2 = Math.sin(lf2 * Math.PI) * 0.85;
    el.leaf2.setAttribute('transform', `translate(${lx2.toFixed(1)} ${ly2.toFixed(1)}) rotate(${lr2.toFixed(1)})`);
    el.leaf2.setAttribute('opacity', lo2.toFixed(2));
  },

  dispose() {
    this.el = null;
  },
});

JSON
FILE: layout.json
{
  "p1": { "x": 108, "y": 256, "w": 680 },
  "remember": { "x": 912, "y": 252, "w": 900, "plate": true }
}
