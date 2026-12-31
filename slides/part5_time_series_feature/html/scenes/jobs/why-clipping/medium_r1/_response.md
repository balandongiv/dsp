JavaScript
FILE: scene.svg.js
const ART = `<svg viewBox="0 236 1920 628" width="1920" height="628" xmlns="http://www.w3.org/2000/svg">
  <!-- 1. Soil strata & ground layers -->
  <g id="why-clipping-ground-layers">
    <!-- Topsoil layer -->
    <path d="M 0 428 L 1920 428 L 1920 476 L 0 476 Z" fill="var(--sk-pale-strong)"/>
    <!-- Subsoil gravel layer -->
    <path d="M 0 476 L 1920 476 L 1920 642 L 0 642 Z" fill="var(--sk-pale)"/>
    <!-- Deep clay / bedrock layer -->
    <path d="M 0 642 L 1920 642 L 1920 864 L 0 864 Z" fill="var(--sk-pale-strong)"/>
    <!-- Strata boundary lines -->
    <path d="M 0 476 Q 190 470 396 478 M 1804 474 Q 1865 478 1920 474" fill="none" stroke="var(--sk-pale-border)" stroke-width="2.5" stroke-linecap="round"/>
    <path d="M 0 642 Q 80 636 152 644 M 256 644 Q 325 638 396 642 M 1804 640 Q 1860 646 1920 640" fill="none" stroke="var(--sk-pale-border)" stroke-width="2.5" stroke-linecap="round"/>
    <!-- Subtle bedrock fracture lines -->
    <path d="M 18 712 L 96 716 L 132 708 M 24 786 L 114 780 M 272 794 L 368 788 M 1818 724 L 1898 718 M 1824 806 L 1908 812" fill="none" stroke="var(--sk-pale-border)" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"/>
    <!-- Main ground surface line -->
    <line x1="0" y1="428" x2="1920" y2="428" stroke="var(--sk-blue-line)" stroke-width="4.5" stroke-linecap="round"/>
  </g>

  <!-- 2. Embedded stones and pebbles in soil -->
  <g id="why-clipping-soil-stones">
    <!-- Left subsoil pebbles -->
    <polygon points="34,518 58,510 74,524 64,540 38,536" fill="var(--sk-pale-strong)" stroke="var(--sk-blue-line)" stroke-width="2.5" stroke-linejoin="round"/>
    <polygon points="94,564 118,558 130,572 116,584 92,578" fill="var(--sk-card)" stroke="var(--sk-pale-border)" stroke-width="2.5" stroke-linejoin="round"/>
    <polygon points="28,602 52,596 66,610 50,620 26,614" fill="var(--sk-pale-strong)" stroke="var(--sk-pale-border)" stroke-width="2.2" stroke-linejoin="round"/>
    <polygon points="292,516 322,508 338,524 324,538 294,534" fill="var(--sk-pale-strong)" stroke="var(--sk-blue-line)" stroke-width="2.5" stroke-linejoin="round"/>
    <polygon points="348,572 372,566 382,580 368,592 346,586" fill="var(--sk-card)" stroke="var(--sk-pale-border)" stroke-width="2.2" stroke-linejoin="round"/>
    <polygon points="280,584 304,578 316,592 300,602 278,596" fill="var(--sk-pale-strong)" stroke="var(--sk-pale-border)" stroke-width="2.2" stroke-linejoin="round"/>
    <!-- Left bedrock stones -->
    <polygon points="44,676 86,668 106,690 88,708 42,702" fill="var(--sk-pale)" stroke="var(--sk-blue-line)" stroke-width="2.5" stroke-linejoin="round"/>
    <polygon points="56,748 92,740 112,758 96,776 54,770" fill="var(--sk-pale)" stroke="var(--sk-pale-border)" stroke-width="2.5" stroke-linejoin="round"/>
    <polygon points="22,812 68,804 86,826 66,842 20,834" fill="var(--sk-pale)" stroke="var(--sk-blue-line)" stroke-width="2.5" stroke-linejoin="round"/>
    <polygon points="154,804 202,796 222,818 198,836 150,828" fill="var(--sk-pale)" stroke="var(--sk-blue-line)" stroke-width="2.5" stroke-linejoin="round"/>
    <polygon points="284,812 332,804 352,824 334,840 282,832" fill="var(--sk-pale)" stroke="var(--sk-pale-border)" stroke-width="2.5" stroke-linejoin="round"/>
    <!-- Right subsoil and bedrock stones -->
    <polygon points="1830,518 1862,510 1880,526 1866,542 1834,538" fill="var(--sk-pale-strong)" stroke="var(--sk-blue-line)" stroke-width="2.5" stroke-linejoin="round"/>
    <polygon points="1854,582 1886,574 1902,590 1888,604 1856,598" fill="var(--sk-card)" stroke="var(--sk-pale-border)" stroke-width="2.2" stroke-linejoin="round"/>
    <polygon points="1822,676 1864,668 1886,690 1866,708 1824,700" fill="var(--sk-pale)" stroke="var(--sk-blue-line)" stroke-width="2.5" stroke-linejoin="round"/>
    <polygon points="1844,752 1884,744 1904,764 1886,782 1842,776" fill="var(--sk-pale)" stroke="var(--sk-pale-border)" stroke-width="2.5" stroke-linejoin="round"/>
    <polygon points="1818,824 1860,816 1882,834 1862,848 1820,842" fill="var(--sk-pale)" stroke="var(--sk-blue-line)" stroke-width="2.5" stroke-linejoin="round"/>
  </g>

  <!-- 3. Grass tufts along ground surface (independently animated breeze sway) -->
  <g id="why-clipping-grass-tufts">
    <g id="why-clipping-grass-1" transform="translate(46 428)">
      <path d="M -10 0 Q -14 -12 -18 -18 M 0 0 Q 2 -15 6 -22 M 9 0 Q 15 -10 20 -15" fill="none" stroke="var(--sk-blue-line)" stroke-width="3" stroke-linecap="round"/>
    </g>
    <g id="why-clipping-grass-2" transform="translate(342 428)">
      <path d="M -8 0 Q -12 -10 -15 -14 M 0 0 Q 2 -12 5 -17 M 8 0 Q 13 -8 17 -12" fill="none" stroke="var(--sk-blue-line)" stroke-width="2.8" stroke-linecap="round"/>
    </g>
    <g id="why-clipping-grass-3" transform="translate(520 428)">
      <path d="M -9 0 Q -12 -9 -14 -13 M 0 0 Q 1 -11 4 -15 M 9 0 Q 13 -8 16 -11" fill="none" stroke="var(--sk-blue-line)" stroke-width="2.8" stroke-linecap="round"/>
    </g>
    <g id="why-clipping-grass-4" transform="translate(760 428)">
      <path d="M -8 0 Q -11 -8 -14 -12 M 0 0 Q 2 -11 5 -16 M 8 0 Q 12 -8 15 -12" fill="none" stroke="var(--sk-blue-line)" stroke-width="2.8" stroke-linecap="round"/>
    </g>
    <g id="why-clipping-grass-5" transform="translate(1060 428)">
      <path d="M -9 0 Q -13 -10 -16 -14 M 0 0 Q 2 -12 4 -17 M 9 0 Q 13 -9 17 -13" fill="none" stroke="var(--sk-blue-line)" stroke-width="2.8" stroke-linecap="round"/>
    </g>
    <g id="why-clipping-grass-6" transform="translate(1340 428)">
      <path d="M -8 0 Q -12 -9 -15 -13 M 0 0 Q 1 -12 5 -16 M 9 0 Q 13 -8 16 -12" fill="none" stroke="var(--sk-blue-line)" stroke-width="2.8" stroke-linecap="round"/>
    </g>
    <g id="why-clipping-grass-7" transform="translate(1640 428)">
      <path d="M -9 0 Q -13 -9 -16 -13 M 0 0 Q 2 -12 5 -16 M 8 0 Q 13 -8 16 -12" fill="none" stroke="var(--sk-blue-line)" stroke-width="2.8" stroke-linecap="round"/>
    </g>
    <g id="why-clipping-grass-8" transform="translate(1856 428)">
      <path d="M -10 0 Q -14 -12 -18 -18 M 0 0 Q 2 -15 6 -21 M 10 0 Q 16 -10 20 -15" fill="none" stroke="var(--sk-blue-line)" stroke-width="3" stroke-linecap="round"/>
    </g>
  </g>

  <!-- 4. Access shaft & crawlway connecting hatch hut to vault -->
  <g id="why-clipping-access-shaft">
    <!-- Outer concrete shaft & tunnel masonry -->
    <path d="M 142 428 L 266 428 L 266 612 L 402 612 L 402 764 L 142 764 Z" fill="var(--sk-pale-strong)" stroke="var(--sk-blue-line)" stroke-width="4" stroke-linejoin="round"/>
    <!-- Inner shaft & passage cavity -->
    <path d="M 162 428 L 246 428 L 246 632 L 420 632 L 420 744 L 162 744 Z" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="3" stroke-linejoin="round"/>
    <!-- Concrete joint lines in shaft wall -->
    <line x1="142" y1="510" x2="162" y2="510" stroke="var(--sk-pale-border)" stroke-width="2"/>
    <line x1="142" y1="595" x2="162" y2="595" stroke="var(--sk-pale-border)" stroke-width="2"/>
    <line x1="142" y1="680" x2="162" y2="680" stroke="var(--sk-pale-border)" stroke-width="2"/>
    <line x1="246" y1="510" x2="266" y2="510" stroke="var(--sk-pale-border)" stroke-width="2"/>
    <!-- Steel bulkhead doorway frame into vault -->
    <rect x="382" y="626" width="24" height="122" rx="3" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="3"/>
    <line x1="394" y1="636" x2="394" y2="738" stroke="var(--sk-blue-line)" stroke-width="2.5"/>
    <!-- Conduit pipe running down shaft wall into vault -->
    <path d="M 234 428 L 234 646 Q 234 654 242 654 L 424 654" fill="none" stroke="var(--sk-blue-band)" stroke-width="4.5" stroke-linecap="round" stroke-linejoin="round"/>
    <circle cx="234" cy="482" r="3" fill="var(--sk-navy)"/>
    <circle cx="234" cy="564" r="3" fill="var(--sk-navy)"/>
    <circle cx="316" cy="654" r="3" fill="var(--sk-navy)"/>
  </g>

  <!-- 5. Steel access ladder inside shaft -->
  <g id="why-clipping-ladder">
    <!-- Left and right vertical rails -->
    <line x1="180" y1="422" x2="180" y2="740" stroke="var(--sk-navy)" stroke-width="4.5" stroke-linecap="round"/>
    <line x1="224" y1="422" x2="224" y2="740" stroke="var(--sk-navy)" stroke-width="4.5" stroke-linecap="round"/>
    <!-- Wall standoffs -->
    <line x1="162" y1="472" x2="180" y2="472" stroke="var(--sk-blue-line)" stroke-width="3"/>
    <line x1="162" y1="592" x2="180" y2="592" stroke="var(--sk-blue-line)" stroke-width="3"/>
    <line x1="162" y1="712" x2="180" y2="712" stroke="var(--sk-blue-line)" stroke-width="3"/>
    <!-- 10 rungs -->
    <line x1="180" y1="448" x2="224" y2="448" stroke="var(--sk-navy)" stroke-width="3.5" stroke-linecap="round"/>
    <line x1="180" y1="478" x2="224" y2="478" stroke="var(--sk-navy)" stroke-width="3.5" stroke-linecap="round"/>
    <line x1="180" y1="508" x2="224" y2="508" stroke="var(--sk-navy)" stroke-width="3.5" stroke-linecap="round"/>
    <line x1="180" y1="538" x2="224" y2="538" stroke="var(--sk-navy)" stroke-width="3.5" stroke-linecap="round"/>
    <line x1="180" y1="568" x2="224" y2="568" stroke="var(--sk-navy)" stroke-width="3.5" stroke-linecap="round"/>
    <line x1="180" y1="598" x2="224" y2="598" stroke="var(--sk-navy)" stroke-width="3.5" stroke-linecap="round"/>
    <line x1="180" y1="628" x2="224" y2="628" stroke="var(--sk-navy)" stroke-width="3.5" stroke-linecap="round"/>
    <line x1="180" y1="658" x2="224" y2="658" stroke="var(--sk-navy)" stroke-width="3.5" stroke-linecap="round"/>
    <line x1="180" y1="688" x2="224" y2="688" stroke="var(--sk-navy)" stroke-width="3.5" stroke-linecap="round"/>
    <line x1="180" y1="718" x2="224" y2="718" stroke="var(--sk-navy)" stroke-width="3.5" stroke-linecap="round"/>
  </g>

  <!-- 6. Surface hatch hut & telemetry antenna (far left above ground) -->
  <g id="why-clipping-antenna" transform="translate(136 332)">
    <!-- Mast pole -->
    <line x1="0" y1="0" x2="0" y2="-82" stroke="var(--sk-navy)" stroke-width="4" stroke-linecap="round"/>
    <!-- Mounting brackets -->
    <line x1="0" y1="-16" x2="18" y2="-16" stroke="var(--sk-navy)" stroke-width="3" stroke-linecap="round"/>
    <line x1="0" y1="-4" x2="18" y2="-4" stroke="var(--sk-navy)" stroke-width="3" stroke-linecap="round"/>
    <!-- Yagi cross elements -->
    <line x1="-24" y1="-72" x2="26" y2="-72" stroke="var(--sk-navy)" stroke-width="3.5" stroke-linecap="round"/>
    <line x1="-18" y1="-58" x2="20" y2="-58" stroke="var(--sk-navy)" stroke-width="3" stroke-linecap="round"/>
    <line x1="-12" y1="-46" x2="14" y2="-46" stroke="var(--sk-navy)" stroke-width="2.8" stroke-linecap="round"/>
    <circle cx="0" cy="-84" r="4" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="2.2"/>
    <!-- Coaxial feed loop -->
    <path d="M 0 -46 Q 16 -40 16 -24 L 16 4" fill="none" stroke="var(--sk-blue-line)" stroke-width="2.2" stroke-linecap="round"/>
    <!-- Quiet telemetry pulse arcs -->
    <path id="why-clipping-signal-arc-1" d="M 28 -78 Q 38 -66 28 -54" fill="none" stroke="var(--sk-blue-line)" stroke-width="2.5" stroke-linecap="round" opacity="0.55"/>
    <path id="why-clipping-signal-arc-2" d="M 38 -84 Q 52 -66 38 -48" fill="none" stroke="var(--sk-pale-border)" stroke-width="2.2" stroke-linecap="round" opacity="0.4"/>
  </g>

  <g id="why-clipping-hatch-hut">
    <!-- Ground shadow ellipse -->
    <ellipse cx="204" cy="428" rx="112" ry="6" fill="var(--sk-pale-border)" opacity="0.5"/>
    <!-- Concrete foundation collar -->
    <rect x="108" y="414" width="192" height="16" rx="4" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="3.5"/>
    <!-- Main hut wall -->
    <rect x="122" y="336" width="164" height="78" rx="4" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="4" stroke-linejoin="round"/>
    <!-- Side panel shade tone -->
    <rect x="244" y="338" width="40" height="74" fill="var(--sk-pale-strong)"/>
    <line x1="244" y1="336" x2="244" y2="414" stroke="var(--sk-blue-line)" stroke-width="2.5"/>
    <!-- Sloped metal roof -->
    <polygon points="108,338 296,322 300,334 110,348" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="4" stroke-linejoin="round"/>
    <!-- Hinged hatch door -->
    <rect x="150" y="352" width="76" height="62" rx="3" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="3"/>
    <!-- Door hinges -->
    <rect x="147" y="362" width="7" height="11" rx="1.5" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="2"/>
    <rect x="147" y="392" width="7" height="11" rx="1.5" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="2"/>
    <!-- Door handle -->
    <line x1="212" y1="382" x2="212" y2="394" stroke="var(--sk-navy)" stroke-width="3.5" stroke-linecap="round"/>
    <!-- Vent louvers on door -->
    <line x1="164" y1="364" x2="206" y2="364" stroke="var(--sk-blue-line)" stroke-width="2.5" stroke-linecap="round"/>
    <line x1="164" y1="371" x2="206" y2="371" stroke="var(--sk-blue-line)" stroke-width="2.5" stroke-linecap="round"/>
    <line x1="164" y1="378" x2="206" y2="378" stroke="var(--sk-blue-line)" stroke-width="2.5" stroke-linecap="round"/>
    <!-- Small side weather box & conduit -->
    <rect x="254" y="360" width="20" height="24" rx="2" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2.2"/>
    <line x1="264" y1="384" x2="264" y2="414" stroke="var(--sk-navy)" stroke-width="2.5"/>
    <!-- Bolts on collar -->
    <circle cx="122" cy="422" r="2.5" fill="var(--sk-navy)"/>
    <circle cx="286" cy="422" r="2.5" fill="var(--sk-navy)"/>
  </g>

  <!-- 7. Underground concrete seismic vault -->
  <g id="why-clipping-vault-shell">
    <!-- Outer reinforced concrete shell -->
    <rect x="396" y="424" width="1408" height="436" rx="8" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="4.5" stroke-linejoin="round"/>
    <!-- Vault interior chamber -->
    <rect x="422" y="444" width="1356" height="346" rx="4" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="3.5" stroke-linejoin="round"/>
    <!-- Opening from left crawlway passage into vault -->
    <rect x="394" y="632" width="32" height="112" fill="var(--sk-card)"/>
    <line x1="396" y1="632" x2="422" y2="632" stroke="var(--sk-navy)" stroke-width="3.5"/>
    <line x1="396" y1="744" x2="422" y2="744" stroke="var(--sk-navy)" stroke-width="3.5"/>
    <!-- Subtle architectural concrete panel joints on back wall -->
    <line x1="640" y1="444" x2="640" y2="790" stroke="var(--sk-pale)" stroke-width="2"/>
    <line x1="870" y1="444" x2="870" y2="790" stroke="var(--sk-pale)" stroke-width="2"/>
    <line x1="1100" y1="444" x2="1100" y2="790" stroke="var(--sk-pale)" stroke-width="2"/>
    <line x1="1330" y1="444" x2="1330" y2="790" stroke="var(--sk-pale)" stroke-width="2"/>
    <line x1="1560" y1="444" x2="1560" y2="790" stroke="var(--sk-pale)" stroke-width="2"/>
    <line x1="422" y1="566" x2="1778" y2="566" stroke="var(--sk-pale)" stroke-width="2"/>
    <!-- Roof expansion joints -->
    <line x1="750" y1="424" x2="750" y2="444" stroke="var(--sk-pale-border)" stroke-width="2.2"/>
    <line x1="1100" y1="424" x2="1100" y2="444" stroke="var(--sk-pale-border)" stroke-width="2.2"/>
    <line x1="1450" y1="424" x2="1450" y2="444" stroke="var(--sk-pale-border)" stroke-width="2.2"/>
    <!-- Foundation concrete aggregate marks -->
    <line x1="436" y1="818" x2="448" y2="818" stroke="var(--sk-pale-border)" stroke-width="2.5" stroke-linecap="round"/>
    <line x1="872" y1="824" x2="914" y2="824" stroke="var(--sk-pale-border)" stroke-width="2.5" stroke-linecap="round"/>
    <line x1="1064" y1="816" x2="1136" y2="816" stroke="var(--sk-pale-border)" stroke-width="2.5" stroke-linecap="round"/>
    <line x1="1220" y1="832" x2="1264" y2="832" stroke="var(--sk-pale-border)" stroke-width="2.5" stroke-linecap="round"/>
  </g>

  <!-- 8. Vault wall fixtures: conduits & junction boxes -->
  <g id="why-clipping-vault-fixtures">
    <!-- Left wall conduit & junction box -->
    <path d="M 422 654 L 444 654 L 444 536" fill="none" stroke="var(--sk-blue-band)" stroke-width="4" stroke-linecap="round" stroke-linejoin="round"/>
    <rect x="430" y="514" width="28" height="34" rx="4" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="2.8"/>
    <circle id="why-clipping-led-left" cx="444" cy="526" r="3.5" fill="var(--sk-blue-mid)"/>
    <circle cx="444" cy="538" r="2.2" fill="var(--sk-navy)"/>
    <!-- Right wall conduit & junction box -->
    <path d="M 1778 536 L 1756 536 L 1756 680 L 1778 680" fill="none" stroke="var(--sk-blue-band)" stroke-width="4" stroke-linecap="round" stroke-linejoin="round"/>
    <rect x="1742" y="514" width="28" height="34" rx="4" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="2.8"/>
    <circle id="why-clipping-led-right" cx="1756" cy="526" r="3.5" fill="var(--sk-blue-mid)"/>
    <circle cx="1756" cy="538" r="2.2" fill="var(--sk-navy)"/>
  </g>

  <!-- 9. Isolation trough & ground-motion reference markers under slab -->
  <g id="why-clipping-isolation-trough">
    <!-- Recessed isolation gap below pier -->
    <rect x="454" y="776" width="1292" height="14" rx="3" fill="var(--sk-pale-border)"/>
    <!-- Center fixed reference tick on vault floor -->
    <line x1="1100" y1="790" x2="1100" y2="804" stroke="var(--sk-blue-line)" stroke-width="3" stroke-linecap="round"/>
    <line x1="1084" y1="794" x2="1084" y2="801" stroke="var(--sk-pale-border)" stroke-width="2.2" stroke-linecap="round"/>
    <line x1="1116" y1="794" x2="1116" y2="801" stroke="var(--sk-pale-border)" stroke-width="2.2" stroke-linecap="round"/>
    <!-- Subtle side-to-side motion chevrons on vault floor -->
    <path d="M 1054 797 L 1062 793 L 1062 801 Z" fill="var(--sk-blue-line)"/>
    <path d="M 1146 797 L 1138 793 L 1138 801 Z" fill="var(--sk-blue-line)"/>
  </g>

  <!-- 10. Dynamic flexible signal cables (updated smoothly in scene.js) -->
  <g id="why-clipping-cables">
    <path id="why-clipping-cable-bb" d="M 458 534 C 488 534 504 596 556 566" fill="none" stroke="var(--sk-navy)" stroke-width="3.5" stroke-linecap="round"/>
    <path id="why-clipping-cable-sm" d="M 1742 534 C 1712 534 1696 596 1636 568" fill="none" stroke="var(--sk-navy)" stroke-width="3.5" stroke-linecap="round"/>
  </g>

  <!-- 11. MOVING CONCRETE SLAB + BOTH CUTAWAY INSTRUMENTS -->
  <g id="why-clipping-slab-group" transform="translate(0 0)">
    <!-- Concrete pier / shared slab -->
    <g id="why-clipping-slab-pier">
      <!-- Soft flat shadow beneath slab -->
      <ellipse cx="1100" cy="784" rx="618" ry="6" fill="var(--sk-blue-deep)" opacity="0.16"/>
      <!-- Main slab body -->
      <polygon points="482,748 1718,748 1726,756 1726,784 474,784 474,756" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="4.5" stroke-linejoin="round"/>
      <!-- Top chamfer face -->
      <polygon points="482,748 1718,748 1722,756 478,756" fill="var(--sk-pale)"/>
      <!-- Slab structural seam & mounting pad lines -->
      <line x1="490" y1="766" x2="1710" y2="766" stroke="var(--sk-pale-border)" stroke-width="2" stroke-dasharray="18 12" stroke-linecap="round"/>
      <!-- Steel mounting plates embedded in slab -->
      <rect x="526" y="746" width="228" height="7" rx="2" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="2.2"/>
      <rect x="1446" y="746" width="228" height="7" rx="2" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="2.2"/>
      <!-- Slab center alignment tick -->
      <line x1="1100" y1="774" x2="1100" y2="784" stroke="var(--sk-navy)" stroke-width="3" stroke-linecap="round"/>
    </g>

    <!-- LEFT INSTRUMENT: Broadband sensor (cutaway) -->
    <g id="why-clipping-bb-sensor">
      <!-- Leveling feet screws & baseplate -->
      <g id="why-clipping-bb-feet">
        <!-- Left screw foot -->
        <rect x="546" y="730" width="8" height="16" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="2.5"/>
        <rect x="539" y="735" width="22" height="6" rx="2" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="2.2"/>
        <path d="M 541 746 L 559 746 L 555 742 L 545 742 Z" fill="var(--sk-navy)"/>
        <!-- Center screw foot -->
        <rect x="636" y="730" width="8" height="16" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="2.5"/>
        <rect x="629" y="735" width="22" height="6" rx="2" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="2.2"/>
        <path d="M 631 746 L 649 746 L 645 742 L 635 742 Z" fill="var(--sk-navy)"/>
        <!-- Right screw foot -->
        <rect x="726" y="730" width="8" height="16" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="2.5"/>
        <rect x="719" y="735" width="22" height="6" rx="2" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="2.2"/>
        <path d="M 721 746 L 739 746 L 735 742 L 725 742 Z" fill="var(--sk-navy)"/>
        <!-- Machined baseplate -->
        <rect x="520" y="720" width="240" height="12" rx="4" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="3.5"/>
      </g>

      <!-- Outer cutaway case -->
      <g id="why-clipping-bb-case">
        <!-- Main housing silhouette -->
        <rect x="528" y="582" width="224" height="138" rx="10" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="4.5" stroke-linejoin="round"/>
        <!-- Inner cutaway cavity -->
        <rect x="542" y="594" width="196" height="118" rx="6" fill="var(--sk-card)" stroke="var(--sk-blue-line)" stroke-width="3"/>
        <!-- Top lid flange -->
        <rect x="522" y="576" width="236" height="10" rx="4" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="3.5"/>
        <!-- Lid hex bolts -->
        <rect x="536" y="571" width="10" height="5" rx="1" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="2"/>
        <rect x="734" y="571" width="10" height="5" rx="1" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="2"/>
        <!-- Cable gland connector on top-left shoulder -->
        <rect x="550" y="564" width="12" height="12" rx="2" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="2.5"/>
        <!-- Bubble spirit level vial on top-right shoulder -->
        <rect x="692" y="568" width="30" height="8" rx="4" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="2.2"/>
        <circle cx="707" cy="572" r="2.2" fill="var(--sk-blue-mid)"/>
      </g>

      <!-- Stationary sensing coil & magnet yoke at bottom of broadband case -->
      <g id="why-clipping-bb-coil">
        <!-- U-shaped magnet yoke -->
        <path d="M 604 712 L 604 690 L 614 690 L 614 704 L 666 704 L 666 690 L 676 690 L 676 712 Z" fill="var(--sk-blue-deep)" stroke="var(--sk-navy)" stroke-width="2.5" stroke-linejoin="round"/>
        <!-- Coil bobbin & windings -->
        <rect x="622" y="688" width="36" height="16" rx="2" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="2.5"/>
        <line x1="628" y1="689" x2="628" y2="703" stroke="var(--sk-blue-line)" stroke-width="2"/>
        <line x1="634" y1="689" x2="634" y2="703" stroke="var(--sk-blue-line)" stroke-width="2"/>
        <line x1="640" y1="689" x2="640" y2="703" stroke="var(--sk-blue-line)" stroke-width="2"/>
        <line x1="646" y1="689" x2="646" y2="703" stroke="var(--sk-blue-line)" stroke-width="2"/>
        <line x1="652" y1="689" x2="652" y2="703" stroke="var(--sk-blue-line)" stroke-width="2"/>
      </g>

      <!-- Left & Right mechanical stops (where pendulum clips!) -->
      <g id="why-clipping-bb-stops">
        <!-- Left stop bracket & bumper -->
        <rect x="542" y="644" width="44" height="24" rx="3" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="2.8"/>
        <rect x="584" y="640" width="9" height="32" rx="3" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="2.5"/>
        <circle cx="554" cy="656" r="2.5" fill="var(--sk-navy)"/>
        <circle cx="572" cy="656" r="2.5" fill="var(--sk-navy)"/>
        <!-- Right stop bracket & bumper -->
        <rect x="694" y="644" width="44" height="24" rx="3" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="2.8"/>
        <rect x="687" y="640" width="9" height="32" rx="3" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="2.5"/>
        <circle cx="708" cy="656" r="2.5" fill="var(--sk-navy)"/>
        <circle cx="726" cy="656" r="2.5" fill="var(--sk-navy)"/>

        <!-- Orange contact highlight overlays (only illuminate when pendulum touches stop!) -->
        <g id="why-clipping-stop-hit-l" opacity="0">
          <rect x="584" y="638" width="12" height="36" rx="4" fill="var(--sk-accent-soft)" stroke="var(--sk-accent)" stroke-width="3.5"/>
          <path d="M 578 634 L 586 640 M 574 656 L 582 656 M 578 678 L 586 672" stroke="var(--sk-accent)" stroke-width="3" stroke-linecap="round"/>
        </g>
        <g id="why-clipping-stop-hit-r" opacity="0">
          <rect x="684" y="638" width="12" height="36" rx="4" fill="var(--sk-accent-soft)" stroke="var(--sk-accent)" stroke-width="3.5"/>
          <path d="M 702 634 L 694 640 M 706 656 L 698 656 M 702 678 L 694 672" stroke="var(--sk-accent)" stroke-width="3" stroke-linecap="round"/>
        </g>
      </g>

      <!-- Upper leaf-spring clamp & dynamic leaf spring -->
      <g id="why-clipping-bb-spring-wrap">
        <rect x="622" y="594" width="36" height="12" rx="2" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="2.5"/>
        <circle cx="630" cy="600" r="2" fill="var(--sk-card)"/>
        <circle cx="650" cy="600" r="2" fill="var(--sk-card)"/>
        <!-- Dynamic flexible leaf spring path (updated in scene.js) -->
        <path id="why-clipping-bb-spring" d="M 640 606 Q 640 622 640 636" fill="none" stroke="var(--sk-navy)" stroke-width="3.5" stroke-linecap="round"/>
      </g>

      <!-- Moving broadband pendulum mass (lags behind slab & hits stops) -->
      <g id="why-clipping-bb-pendulum" transform="translate(0 0)">
        <!-- Lower sensing vane dipping into coil -->
        <rect x="635" y="676" width="10" height="22" rx="2" fill="var(--sk-blue-line)" stroke="var(--sk-navy)" stroke-width="2.5"/>
        <!-- Heavy inertial mass block (width 58 px: x 611..669; clearance to stops 593 & 687 = 18 px) -->
        <rect x="611" y="636" width="58" height="40" rx="6" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="3.5" stroke-linejoin="round"/>
        <!-- Second flat tone band on mass -->
        <rect x="613" y="662" width="54" height="12" rx="3" fill="var(--sk-blue-band)"/>
        <!-- Center clamping screw -->
        <circle cx="640" cy="654" r="5" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="2.2"/>
        <line x1="637" y1="654" x2="643" y2="654" stroke="var(--sk-navy)" stroke-width="2"/>
        <!-- Contact pads on sides of mass -->
        <rect x="608" y="646" width="4" height="20" rx="1.5" fill="var(--sk-navy)"/>
        <rect x="668" y="646" width="4" height="20" rx="1.5" fill="var(--sk-navy)"/>
      </g>
    </g>

    <!-- RIGHT INSTRUMENT: Strong-motion sensor (cutaway) -->
    <g id="why-clipping-sm-sensor">
      <!-- Sturdy bolted base & anchor feet -->
      <g id="why-clipping-sm-feet">
        <!-- Thick flange baseplate -->
        <rect x="1440" y="724" width="240" height="14" rx="4" fill="var(--sk-blue-deep)" stroke="var(--sk-navy)" stroke-width="3.5"/>
        <!-- Heavy left anchor bolt -->
        <rect x="1456" y="716" width="16" height="8" rx="2" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="2.5"/>
        <rect x="1460" y="738" width="8" height="9" fill="var(--sk-navy)"/>
        <!-- Heavy right anchor bolt -->
        <rect x="1648" y="716" width="16" height="8" rx="2" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="2.5"/>
        <rect x="1652" y="738" width="8" height="9" fill="var(--sk-navy)"/>
        <!-- Center alignment stud -->
        <rect x="1552" y="738" width="16" height="9" rx="2" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="2.5"/>
      </g>

      <!-- Sturdy thick-walled cutaway housing -->
      <g id="why-clipping-sm-case">
        <!-- External stiffening fins on left & right -->
        <rect x="1444" y="612" width="10" height="10" rx="2" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="2.5"/>
        <rect x="1444" y="644" width="10" height="10" rx="2" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="2.5"/>
        <rect x="1444" y="676" width="10" height="10" rx="2" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="2.5"/>
        <rect x="1666" y="612" width="10" height="10" rx="2" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="2.5"/>
        <rect x="1666" y="644" width="10" height="10" rx="2" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="2.5"/>
        <rect x="1666" y="676" width="10" height="10" rx="2" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="2.5"/>
        <!-- Heavy outer casing body -->
        <rect x="1454" y="586" width="212" height="138" rx="8" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="4.5" stroke-linejoin="round"/>
        <!-- Cutaway wall cross-section rim -->
        <rect x="1466" y="596" width="188" height="118" rx="5" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="3"/>
        <!-- Compact precision inner cavity -->
        <rect x="1476" y="606" width="168" height="98" rx="4" fill="var(--sk-card)" stroke="var(--sk-blue-line)" stroke-width="2.5"/>
        <!-- Heavy bolted top cover plate -->
        <rect x="1450" y="578" width="220" height="12" rx="4" fill="var(--sk-blue-deep)" stroke="var(--sk-navy)" stroke-width="3.5"/>
        <rect x="1464" y="573" width="12" height="5" rx="1" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="2"/>
        <rect x="1554" y="573" width="12" height="5" rx="1" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="2"/>
        <rect x="1644" y="573" width="12" height="5" rx="1" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="2"/>
        <!-- Rugged waterproof cable connector -->
        <rect x="1628" y="564" width="16" height="14" rx="2" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="2.5"/>
      </g>

      <!-- Fixed parallel capacitive/damping plates & electronics strip -->
      <g id="why-clipping-sm-plates">
        <!-- Left ceramic standoffs & fixed plate -->
        <rect x="1476" y="628" width="32" height="8" rx="2" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="2.2"/>
        <rect x="1476" y="668" width="32" height="8" rx="2" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="2.2"/>
        <rect x="1508" y="618" width="12" height="68" rx="3" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="3"/>
        <!-- Right ceramic standoffs & fixed plate -->
        <rect x="1612" y="628" width="32" height="8" rx="2" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="2.2"/>
        <rect x="1612" y="668" width="32" height="8" rx="2" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="2.2"/>
        <rect x="1600" y="618" width="12" height="68" rx="3" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="3"/>
        <!-- Bottom electronics board & leads -->
        <rect x="1496" y="694" width="128" height="10" rx="2" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="2.2"/>
        <line x1="1514" y1="686" x2="1514" y2="694" stroke="var(--sk-navy)" stroke-width="2.2"/>
        <line x1="1606" y1="686" x2="1606" y2="694" stroke="var(--sk-navy)" stroke-width="2.2"/>
        <rect x="1546" y="696" width="28" height="6" rx="1" fill="var(--sk-blue-band)"/>
      </g>

      <!-- Short stiff top & bottom flexures -->
      <g id="why-clipping-sm-flexures">
        <rect x="1548" y="606" width="24" height="8" rx="1.5" fill="var(--sk-navy)"/>
        <rect x="1548" y="686" width="24" height="8" rx="1.5" fill="var(--sk-navy)"/>
        <path id="why-clipping-sm-flex-top" d="M 1560 614 L 1560 634" fill="none" stroke="var(--sk-navy)" stroke-width="4.5" stroke-linecap="round"/>
        <path id="why-clipping-sm-flex-bot" d="M 1560 670 L 1560 686" fill="none" stroke="var(--sk-navy)" stroke-width="4.5" stroke-linecap="round"/>
      </g>

      <!-- Small stiff proof mass (hardly moves inside its case) -->
      <g id="why-clipping-sm-mass" transform="translate(0 0)">
        <rect x="1544" y="634" width="32" height="36" rx="4" fill="var(--sk-blue-deep)" stroke="var(--sk-navy)" stroke-width="3.5" stroke-linejoin="round"/>
        <rect x="1547" y="638" width="26" height="10" rx="2" fill="var(--sk-blue-mid)"/>
        <circle cx="1560" cy="655" r="3.5" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="2"/>
      </g>
    </g>
  </g>

  <!-- 12. LEFT FIXED SCHEMATIC PAPER: Clipped trace (visible from Step 1) -->
  <g id="why-clipping-paper-bb">
    <!-- Paper shadow & sheet -->
    <rect x="500" y="454" width="288" height="102" rx="8" fill="var(--sk-pale-strong)"/>
    <rect x="496" y="450" width="288" height="102" rx="8" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="3.5" stroke-linejoin="round"/>
    <!-- Wall mounting clip at top center -->
    <rect x="618" y="442" width="44" height="14" rx="4" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="2.5"/>
    <circle cx="640" cy="449" r="2.5" fill="var(--sk-card)"/>
    <!-- Subtle zero baseline -->
    <line x1="514" y1="504" x2="766" y2="504" stroke="var(--sk-pale-border)" stroke-width="2"/>
    <!-- Orange clip-limit highlight bands (pulse gently when pendulum hits stop) -->
    <rect id="why-clipping-clip-band-top" x="514" y="468" width="252" height="12" rx="2" fill="var(--sk-accent-soft)" opacity="0.72"/>
    <rect id="why-clipping-clip-band-bot" x="514" y="528" width="252" height="12" rx="2" fill="var(--sk-accent-soft)" opacity="0.72"/>
    <!-- Dashed horizontal clip-limit lines -->
    <line x1="514" y1="478" x2="766" y2="478" stroke="var(--sk-accent)" stroke-width="2.2" stroke-dasharray="8 6" stroke-linecap="round"/>
    <line x1="514" y1="530" x2="766" y2="530" stroke="var(--sk-accent)" stroke-width="2.2" stroke-dasharray="8 6" stroke-linecap="round"/>
    <!-- Main schematic trace whose tops are cut flat at the limit lines -->
    <path d="M 516 504 L 530 504 L 538 498 L 546 510 L 556 492 L 566 516 L 574 478 L 594 478 L 606 530 L 628 530 L 640 478 L 664 478 L 676 530 L 696 530 L 708 486 L 720 518 L 732 496 L 744 509 L 754 504 L 764 504" fill="none" stroke="var(--sk-navy)" stroke-width="3.5" stroke-linecap="round" stroke-linejoin="round"/>
    <!-- Highlighted orange flat-cut tops -->
    <g id="why-clipping-flat-tops">
      <line x1="574" y1="478" x2="594" y2="478" stroke="var(--sk-accent)" stroke-width="5" stroke-linecap="round"/>
      <line x1="640" y1="478" x2="664" y2="478" stroke="var(--sk-accent)" stroke-width="5" stroke-linecap="round"/>
    </g>
    <g id="why-clipping-flat-bots">
      <line x1="606" y1="530" x2="628" y2="530" stroke="var(--sk-accent)" stroke-width="5" stroke-linecap="round"/>
      <line x1="676" y1="530" x2="696" y2="530" stroke="var(--sk-accent)" stroke-width="5" stroke-linecap="round"/>
    </g>
  </g>

  <!-- 13. RIGHT FIXED SCHEMATIC PAPER: Complete trace (hidden in Step 1, visible from Step 2) -->
  <g id="why-clipping-paper-sm" visibility="hidden" opacity="0">
    <!-- Paper shadow & sheet -->
    <rect x="1420" y="454" width="288" height="102" rx="8" fill="var(--sk-pale-strong)"/>
    <rect x="1416" y="450" width="288" height="102" rx="8" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="3.5" stroke-linejoin="round"/>
    <!-- Wall mounting clip at top center -->
    <rect x="1538" y="442" width="44" height="14" rx="4" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="2.5"/>
    <circle cx="1560" cy="449" r="2.5" fill="var(--sk-card)"/>
    <!-- Subtle zero baseline -->
    <line x1="1434" y1="504" x2="1686" y2="504" stroke="var(--sk-pale-border)" stroke-width="2"/>
    <!-- Complete unclipped schematic trace with full rounded peaks -->
    <path d="M 1436 504 L 1450 504 Q 1454 498 1458 504 Q 1462 510 1466 504 Q 1472 492 1478 504 Q 1484 516 1490 504 Q 1502 456 1514 504 Q 1528 552 1542 504 Q 1556 454 1570 504 Q 1584 550 1598 504 Q 1610 470 1622 504 Q 1632 528 1642 504 Q 1650 492 1658 504 Q 1664 510 1670 504 L 1684 504" fill="none" stroke="var(--sk-blue-mid)" stroke-width="3.8" stroke-linecap="round" stroke-linejoin="round"/>
  </g>

  <!-- 14. Allowed SVG Labels on clean white plates -->
  <g id="why-clipping-labels">
    <!-- Schematic label (centered between papers, above p3) -->
    <rect x="984" y="460" width="232" height="54" rx="10" fill="var(--sk-card)" stroke="var(--sk-pale-border)" stroke-width="2.2"/>
    <text x="1100" y="501" text-anchor="middle" font-family="inherit" font-weight="650" font-size="40" fill="var(--sk-navy)">Schematic</text>

    <!-- Broadband sensor label (below slab, left) -->
    <rect x="454" y="796" width="372" height="52" rx="10" fill="var(--sk-card)" stroke="var(--sk-pale-border)" stroke-width="2.2"/>
    <text x="640" y="835" text-anchor="middle" font-family="inherit" font-weight="650" font-size="40" fill="var(--sk-navy)">Broadband sensor</text>

    <!-- Strong-motion sensor label (below slab, right) -->
    <rect x="1334" y="796" width="452" height="52" rx="10" fill="var(--sk-card)" stroke="var(--sk-pale-border)" stroke-width="2.2"/>
    <text x="1560" y="835" text-anchor="middle" font-family="inherit" font-weight="650" font-size="40" fill="var(--sk-navy)">Strong-motion sensor</text>
  </g>
</svg>`;

JavaScript
FILE: scene.js
Scene.register('why-clipping', {
  setup(api) {
    const q = (id) => api.slide.querySelector('#why-clipping-' + id);

    this.stepNum = 1;
    this.el = {
      slabGroup: q('slab-group'),
      bbPendulum: q('bb-pendulum'),
      bbSpring: q('bb-spring'),
      stopHitL: q('stop-hit-l'),
      stopHitR: q('stop-hit-r'),
      smMass: q('sm-mass'),
      smFlexTop: q('sm-flex-top'),
      smFlexBot: q('sm-flex-bot'),
      cableBB: q('cable-bb'),
      cableSM: q('cable-sm'),
      paperSM: q('paper-sm'),
      clipBandTop: q('clip-band-top'),
      clipBandBot: q('clip-band-bot'),
      antenna: q('antenna'),
      signalArc1: q('signal-arc-1'),
      signalArc2: q('signal-arc-2'),
      ledLeft: q('led-left'),
      ledRight: q('led-right'),
      grass: [],
    };

    for (let i = 1; i <= 8; i++) {
      const g = q('grass-' + i);
      if (g) {
        this.el.grass.push({
          node: g,
          baseX: [46, 342, 520, 760, 1060, 1340, 1640, 1856][i - 1],
          phase: i * 0.93,
          freq: 0.85 + (i % 3) * 0.14,
          amp: 2.2 + (i % 2) * 1.1,
        });
      }
    }

    // Motion parameters (steady, calm display pace)
    this.omega = (2 * Math.PI) / 4.2; // 4.2 s oscillation period
    this.slabAmp = 16;                // +/- 16 px sideways slab travel
    this.bbLag = 0.58;                // soft pendulum phase lag (rad)
    this.bbFreeAmp = 24.5;            // unconstrained lag amplitude
    this.bbStopLimit = 15.0;          // physical stop contact clearance (px)
    this.smLag = 0.12;                // stiff accelerometer tiny phase lag
    this.smAmp = 1.8;                 // tiny relative deflection (px)
  },

  step(n, api) {
    this.stepNum = n;
    // Ensure immediate state consistency even when jumping or stepping back
    if (this.el && this.el.paperSM) {
      if (n < 2) {
        this.el.paperSM.setAttribute('visibility', 'hidden');
        this.el.paperSM.setAttribute('opacity', '0');
      } else {
        this.el.paperSM.setAttribute('visibility', 'visible');
        if (n >= 3) {
          this.el.paperSM.setAttribute('opacity', '1');
        }
      }
    }
  },

  draw(api, t, dt) {
    const el = this.el;
    if (!el || !el.slabGroup) return;

    const clamp = (v, lo, hi) => (v < lo ? lo : v > hi ? hi : v);
    const smoothstep = (e0, e1, x) => {
      const u = clamp((x - e0) / (e1 - e0), 0, 1);
      return u * u * (3 - 2 * u);
    };

    // 1. Main movement: gentle, even sideways ground-motion oscillation of the shared slab
    const phase = this.omega * t;
    const slabX = this.slabAmp * Math.sin(phase);
    el.slabGroup.setAttribute('transform', 'translate(' + slabX.toFixed(2) + ' 0)');

    // 2. Consequence A: Broadband soft pendulum lags behind slab & hits its left/right stop
    const bbRaw = -this.bbFreeAmp * Math.sin(phase - this.bbLag);
    const bbRel = clamp(bbRaw, -this.bbStopLimit, this.bbStopLimit);
    // Subtle vertical arc lift as the leaf spring swings
    const bbLift = -(bbRel * bbRel) * 0.008;

    if (el.bbPendulum) {
      el.bbPendulum.setAttribute(
        'transform',
        'translate(' + bbRel.toFixed(2) + ' ' + bbLift.toFixed(2) + ')'
      );
    }

    // Flex the broadband leaf spring smoothly between top clamp (640, 606) and mass top (640 + bbRel, 636 + bbLift)
    if (el.bbSpring) {
      const topX = 640;
      const topY = 606;
      const endX = 640 + bbRel;
      const endY = 636 + bbLift;
      const ctrlX = 640 + bbRel * 0.28;
      const ctrlY = 621;
      el.bbSpring.setAttribute(
        'd',
        'M ' + topX + ' ' + topY +
        ' Q ' + ctrlX.toFixed(2) + ' ' + ctrlY +
        ' ' + endX.toFixed(2) + ' ' + endY.toFixed(2)
      );
    }

    // Stop contact intensity (0 when clear, 1 when pressed firmly against stop)
    const hitLeft = smoothstep(this.bbStopLimit - 1.2, this.bbStopLimit + 1.5, -bbRaw);
    const hitRight = smoothstep(this.bbStopLimit - 1.2, this.bbStopLimit + 1.5, bbRaw);

    if (el.stopHitL) {
      el.stopHitL.setAttribute('opacity', hitLeft.toFixed(3));
    }
    if (el.stopHitR) {
      el.stopHitR.setAttribute('opacity', hitRight.toFixed(3));
    }

    // Sync subtle highlight pulse on the left paper's flat-cut top/bottom bands with stop contact
    if (el.clipBandTop) {
      const topAlpha = 0.52 + 0.42 * hitRight;
      el.clipBandTop.setAttribute('opacity', topAlpha.toFixed(3));
    }
    if (el.clipBandBot) {
      const botAlpha = 0.52 + 0.42 * hitLeft;
      el.clipBandBot.setAttribute('opacity', botAlpha.toFixed(3));
    }

    // 3. Consequence B: Strong-motion stiff mass barely moves inside its sturdy case
    const smRel = -this.smAmp * Math.sin(phase - this.smLag);
    if (el.smMass) {
      el.smMass.setAttribute('transform', 'translate(' + smRel.toFixed(2) + ' 0)');
    }
    if (el.smFlexTop) {
      const mx = (1560 + smRel).toFixed(2);
      el.smFlexTop.setAttribute('d', 'M 1560 614 Q 1560 624 ' + mx + ' 634');
    }
    if (el.smFlexBot) {
      const mx = (1560 + smRel).toFixed(2);
      el.smFlexBot.setAttribute('d', 'M ' + mx + ' 670 Q 1560 678 1560 686');
    }

    // 4. Flexible signal cables flexing smoothly between fixed vault wall boxes and moving sensors
    if (el.cableBB) {
      const bbPlugX = 556 + slabX;
      const midSagY = 594 + slabX * 0.22;
      el.cableBB.setAttribute(
        'd',
        'M 458 534 C 486 534 ' +
        (502 + slabX * 0.45).toFixed(1) + ' ' + midSagY.toFixed(1) + ' ' +
        bbPlugX.toFixed(1) + ' 565'
      );
    }
    if (el.cableSM) {
      const smPlugX = 1636 + slabX;
      const midSagY = 594 - slabX * 0.22;
      el.cableSM.setAttribute(
        'd',
        'M 1742 534 C 1714 534 ' +
        (1698 + slabX * 0.45).toFixed(1) + ' ' + midSagY.toFixed(1) + ' ' +
        smPlugX.toFixed(1) + ' 565'
      );
    }

    // 5. Step-dependent visibility for the right paper (Step 2+)
    if (el.paperSM) {
      if (this.stepNum < 2) {
        el.paperSM.setAttribute('visibility', 'hidden');
        el.paperSM.setAttribute('opacity', '0');
      } else if (this.stepNum === 2) {
        const elapsed = Math.max(0, t - (api.stepStarted || 0));
        const alpha = smoothstep(0, 0.45, elapsed);
        el.paperSM.setAttribute('visibility', 'visible');
        el.paperSM.setAttribute('opacity', alpha.toFixed(3));
      } else {
        el.paperSM.setAttribute('visibility', 'visible');
        el.paperSM.setAttribute('opacity', '1');
      }
    }

    // 6. Quiet ambient natural movements (own independent rhythms)
    // Grass tufts swaying gently in a slow breeze
    for (let i = 0; i < el.grass.length; i++) {
      const item = el.grass[i];
      const sway = item.amp * Math.sin(t * item.freq + item.phase);
      item.node.setAttribute(
        'transform',
        'translate(' + item.baseX + ' 428) skewX(' + sway.toFixed(2) + ')'
      );
    }

    // Gentle antenna breeze sway & quiet telemetry pulse
    if (el.antenna) {
      const antSway = 0.7 * Math.sin(t * 0.95 + 0.4);
      el.antenna.setAttribute(
        'transform',
        'translate(136 332) rotate(' + antSway.toFixed(2) + ')'
      );
    }
    const sigPhase = (t * 0.55) % 1;
    if (el.signalArc1) {
      const a1 = 0.2 + 0.55 * Math.sin(sigPhase * Math.PI);
      el.signalArc1.setAttribute('opacity', a1.toFixed(2));
    }
    if (el.signalArc2) {
      const p2 = (sigPhase + 0.75) % 1;
      const a2 = 0.12 + 0.45 * Math.sin(p2 * Math.PI);
      el.signalArc2.setAttribute('opacity', a2.toFixed(2));
    }

    // Calm status LED heartbeat on the vault junction boxes
    const ledPulse = 0.45 + 0.55 * (0.5 + 0.5 * Math.sin(t * 2.05));
    if (el.ledLeft) {
      el.ledLeft.setAttribute('opacity', ledPulse.toFixed(2));
    }
    if (el.ledRight) {
      el.ledRight.setAttribute('opacity', ledPulse.toFixed(2));
    }
  },

  dispose() {
    this.el = null;
  },
});

JSON