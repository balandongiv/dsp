JavaScript
FILE: scene.svg.js
const ART = `
<svg id="why-one-spike-svg" viewBox="0 236 1920 640" width="1920" height="640" xmlns="http://www.w3.org/2000/svg">
  <!-- Floor band and ground horizon reaching edge to edge -->
  <rect x="0" y="846" width="1920" height="30" fill="var(--sk-pale)"/>
  <line x1="0" y1="846" x2="1920" y2="846" stroke="var(--sk-pale-border)" stroke-width="3" stroke-linecap="round"/>

  <!-- Soft flat ground shadow ellipses -->
  <ellipse cx="290" cy="848" rx="238" ry="7" fill="var(--sk-pale-strong)"/>
  <ellipse cx="1654" cy="848" rx="72" ry="7" fill="var(--sk-pale-strong)"/>

  <!-- Left posture percentages: Lying -->
  <g id="why-one-spike-lying-stats">
    <text x="112" y="292" font-family="inherit" font-size="40" font-weight="650" fill="var(--sk-navy)">Lying</text>
    <line x1="112" y1="308" x2="428" y2="308" stroke="var(--sk-pale-border)" stroke-width="3" stroke-linecap="round"/>
    <g id="why-one-spike-lying-rmssd">
      <text x="112" y="366" font-family="inherit" font-size="36" font-weight="650" fill="var(--sk-navy)">RMSSD</text>
      <text x="428" y="366" text-anchor="end" font-family="inherit" font-size="56" font-weight="650" fill="var(--sk-navy)">413%</text>
    </g>
    <g id="why-one-spike-lying-sdnn">
      <text x="112" y="432" font-family="inherit" font-size="36" font-weight="650" fill="var(--sk-navy)">SDNN</text>
      <text x="428" y="432" text-anchor="end" font-family="inherit" font-size="56" font-weight="650" fill="var(--sk-navy)">54%</text>
    </g>
  </g>

  <!-- Right posture percentages: Standing -->
  <g id="why-one-spike-standing-stats">
    <text x="1492" y="292" font-family="inherit" font-size="40" font-weight="650" fill="var(--sk-navy)">Standing</text>
    <line x1="1492" y1="308" x2="1808" y2="308" stroke="var(--sk-pale-border)" stroke-width="3" stroke-linecap="round"/>
    <g id="why-one-spike-standing-rmssd">
      <text x="1492" y="366" font-family="inherit" font-size="36" font-weight="650" fill="var(--sk-navy)">RMSSD</text>
      <text x="1808" y="366" text-anchor="end" font-family="inherit" font-size="56" font-weight="650" fill="var(--sk-navy)">269%</text>
    </g>
    <g id="why-one-spike-standing-sdnn">
      <text x="1492" y="432" font-family="inherit" font-size="36" font-weight="650" fill="var(--sk-navy)">SDNN</text>
      <text x="1808" y="432" text-anchor="end" font-family="inherit" font-size="56" font-weight="650" fill="var(--sk-navy)">47%</text>
    </g>
  </g>

  <!-- Left hero: Couch / daybed -->
  <g id="why-one-spike-couch">
    <!-- Legs (flat 2D orthographic view) -->
    <path d="M80 806 L102 806 L98 846 L84 846 Z" fill="var(--sk-blue-deep)" stroke="var(--sk-navy)" stroke-width="4" stroke-linejoin="round"/>
    <path d="M478 806 L500 806 L496 846 L482 846 Z" fill="var(--sk-blue-deep)" stroke="var(--sk-navy)" stroke-width="4" stroke-linejoin="round"/>

    <!-- Backrest cushion -->
    <rect x="70" y="656" width="440" height="92" rx="22" fill="var(--sk-pale)" stroke="var(--sk-blue-line)" stroke-width="4"/>
    <line x1="290" y1="664" x2="290" y2="740" stroke="var(--sk-pale-border)" stroke-width="2.5"/>
    <circle cx="176" cy="698" r="4" fill="var(--sk-pale-strong)" stroke="var(--sk-pale-border)" stroke-width="2"/>
    <circle cx="236" cy="698" r="4" fill="var(--sk-pale-strong)" stroke="var(--sk-pale-border)" stroke-width="2"/>
    <circle cx="344" cy="698" r="4" fill="var(--sk-pale-strong)" stroke="var(--sk-pale-border)" stroke-width="2"/>
    <circle cx="404" cy="698" r="4" fill="var(--sk-pale-strong)" stroke="var(--sk-pale-border)" stroke-width="2"/>

    <!-- Base apron frame with bolt details -->
    <rect x="64" y="786" width="452" height="20" rx="6" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="4"/>
    <circle cx="91" cy="796" r="2.8" fill="var(--sk-pale-strong)"/>
    <circle cx="116" cy="796" r="2.8" fill="var(--sk-pale-strong)"/>
    <circle cx="464" cy="796" r="2.8" fill="var(--sk-pale-strong)"/>
    <circle cx="489" cy="796" r="2.8" fill="var(--sk-pale-strong)"/>

    <!-- Seat cushion -->
    <rect x="98" y="740" width="384" height="48" rx="14" fill="var(--sk-pale-strong)" stroke="var(--sk-blue-line)" stroke-width="4"/>
    <line x1="112" y1="752" x2="468" y2="752" stroke="var(--sk-pale-border)" stroke-width="2"/>

    <!-- Left armrest -->
    <rect x="56" y="696" width="46" height="94" rx="18" fill="var(--sk-pale)" stroke="var(--sk-blue-line)" stroke-width="4"/>
    <rect x="84" y="704" width="16" height="78" rx="6" fill="var(--sk-pale-strong)"/>
    <rect x="56" y="696" width="46" height="94" rx="18" fill="none" stroke="var(--sk-blue-line)" stroke-width="4"/>
    <line x1="70" y1="712" x2="70" y2="774" stroke="var(--sk-pale-border)" stroke-width="2.5" stroke-linecap="round"/>

    <!-- Right armrest -->
    <rect x="478" y="696" width="46" height="94" rx="18" fill="var(--sk-pale)" stroke="var(--sk-blue-line)" stroke-width="4"/>
    <rect x="480" y="704" width="16" height="78" rx="6" fill="var(--sk-pale-strong)"/>
    <rect x="478" y="696" width="46" height="94" rx="18" fill="none" stroke="var(--sk-blue-line)" stroke-width="4"/>
    <line x1="510" y1="712" x2="510" y2="774" stroke="var(--sk-pale-border)" stroke-width="2.5" stroke-linecap="round"/>

    <!-- Pillow -->
    <g transform="translate(136 718) rotate(-14)">
      <rect x="-42" y="-22" width="84" height="44" rx="18" fill="var(--sk-card)" stroke="var(--sk-blue-line)" stroke-width="3.5"/>
      <path d="M-24 -8 Q0 -14 24 -8" fill="none" stroke="var(--sk-pale-border)" stroke-width="2" stroke-linecap="round"/>
      <path d="M-20 10 Q0 5 20 10" fill="none" stroke="var(--sk-pale-border)" stroke-width="2" stroke-linecap="round"/>
    </g>
  </g>

  <!-- Lying person (~380 px long: head crown x=114 to shoe tips x=494) -->
  <g id="why-one-spike-lying-person">
    <!-- Neck and head resting on pillow -->
    <rect x="164" y="698" width="22" height="22" rx="6" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="3.5"/>
    <g transform="translate(142 694) rotate(-10)">
      <ellipse cx="0" cy="0" rx="27" ry="24" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="4"/>
      <!-- Neat dark hair cap -->
      <path d="M-27 2 C-29 -18 -10 -27 10 -22 C4 -16 -6 -10 -12 4 C-14 14 -6 21 -2 23 C-16 25 -26 16 -27 2 Z" fill="var(--sk-blue-deep)" stroke="var(--sk-navy)" stroke-width="3.5" stroke-linejoin="round"/>
      <path d="M-22 -8 Q-12 -18 2 -18" fill="none" stroke="var(--sk-pale-border)" stroke-width="2" stroke-linecap="round"/>
      <!-- Subtle ear and calm resting face profile -->
      <path d="M-10 10 C-14 10 -15 16 -10 17" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2.5" stroke-linecap="round"/>
      <path d="M4 -8 L13 -7" stroke="var(--sk-navy)" stroke-width="2.5" stroke-linecap="round"/>
      <path d="M9 -14 L18 -13" stroke="var(--sk-navy)" stroke-width="2" stroke-linecap="round"/>
      <path d="M18 0 L24 4 L19 7" fill="none" stroke="var(--sk-navy)" stroke-width="2.5" stroke-linecap="round" stroke-linejoin="round"/>
      <path d="M16 12 Q20 13 21 10" fill="none" stroke="var(--sk-navy)" stroke-width="2" stroke-linecap="round"/>
    </g>

    <!-- Legs and trousers (hips to ankle, knee softly bent) -->
    <path d="M310 694 L376 686 C388 684 398 686 410 694 L466 710 L466 740 L310 740 Z" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="4" stroke-linejoin="round"/>
    <!-- Trousers second flat tone band along lower edge -->
    <path d="M312 726 L464 726 L464 738 L312 738 Z" fill="var(--sk-blue-deep)"/>
    <path d="M310 694 L376 686 C388 684 398 686 410 694 L466 710 L466 740 L310 740 Z" fill="none" stroke="var(--sk-navy)" stroke-width="4" stroke-linejoin="round"/>
    <!-- Trouser crease, pocket, and cuff details -->
    <path d="M324 704 Q334 714 328 728" fill="none" stroke="var(--sk-pale-border)" stroke-width="2.5" stroke-linecap="round"/>
    <path d="M376 694 L392 710" fill="none" stroke="var(--sk-pale-border)" stroke-width="2" stroke-linecap="round"/>
    <line x1="456" y1="708" x2="456" y2="738" stroke="var(--sk-pale-border)" stroke-width="2.5"/>

    <!-- Lying shoe resting on cushion right side (toe reaching x=494) -->
    <path d="M466 709 L478 709 L485 691 C487 686 494 688 494 696 L494 736 C494 740 490 741 486 741 L466 741 Z" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="4" stroke-linejoin="round"/>
    <rect x="486" y="694" width="8" height="46" rx="3" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="3"/>
    <line x1="474" y1="712" x2="484" y2="714" stroke="var(--sk-card)" stroke-width="2" stroke-linecap="round"/>
    <line x1="474" y1="720" x2="484" y2="722" stroke="var(--sk-card)" stroke-width="2" stroke-linecap="round"/>

    <!-- Breathing chest, shirt, resting arm, and chest sensor -->
    <g id="why-one-spike-lying-chest">
      <path d="M178 696 C206 678 272 678 314 694 L314 740 L178 740 Z" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="4" stroke-linejoin="round"/>
      <!-- Flat lower side tone -->
      <path d="M180 726 L312 726 L312 738 L180 738 Z" fill="var(--sk-pale)"/>
      <path d="M178 696 C206 678 272 678 314 694 L314 740 L178 740 Z" fill="none" stroke="var(--sk-navy)" stroke-width="4" stroke-linejoin="round"/>
      <!-- Collar rib and shirt hem -->
      <path d="M180 698 Q189 708 184 720" fill="none" stroke="var(--sk-blue-line)" stroke-width="2.5" stroke-linecap="round"/>
      <line x1="306" y1="693" x2="306" y2="738" stroke="var(--sk-pale-border)" stroke-width="2.5"/>
      <!-- Belt edge -->
      <rect x="308" y="694" width="10" height="46" rx="2" fill="var(--sk-blue-deep)" stroke="var(--sk-navy)" stroke-width="3"/>

      <!-- Resting sleeve, forearm, and hand -->
      <path d="M196 706 C208 702 224 704 234 712 L226 734 L198 730 Z" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="3.5" stroke-linejoin="round"/>
      <path d="M228 716 L256 726 L296 720 L299 733 L254 739 L224 729 Z" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="3.5" stroke-linejoin="round"/>
      <path d="M294 720 C306 717 314 721 312 728 C310 734 301 735 294 733 Z" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="3" stroke-linejoin="round"/>
      <line x1="302" y1="724" x2="308" y2="725" stroke="var(--sk-navy)" stroke-width="2" stroke-linecap="round"/>

      <!-- Lying chest sensor pad (no orange) -->
      <circle id="why-one-spike-lying-pulse" cx="248" cy="676" r="8" fill="none" stroke="var(--sk-blue-mid)" stroke-width="2.5" opacity="0"/>
      <rect x="234" y="672" width="28" height="12" rx="4" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="3"/>
      <circle cx="248" cy="678" r="4.5" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="2"/>
    </g>
  </g>

  <!-- Right hero: Standing person (EXACTLY 380 px tall: head crown y=466 to shoe soles y=846) -->
  <g id="why-one-spike-standing-person">
    <!-- Legs and trousers -->
    <path d="M1616 678 L1692 678 L1687 818 L1662 818 L1654 724 L1646 818 L1621 818 Z" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="4" stroke-linejoin="round"/>
    <!-- Subtle flat second tone band on viewer-right leg -->
    <path d="M1673 680 L1690 680 L1685 816 L1671 816 Z" fill="var(--sk-blue-deep)"/>
    <path d="M1616 678 L1692 678 L1687 818 L1662 818 L1654 724 L1646 818 L1621 818 Z" fill="none" stroke="var(--sk-navy)" stroke-width="4" stroke-linejoin="round"/>
    <!-- Pockets, leg cuffs, belt, and buckle -->
    <path d="M1622 690 Q1632 694 1634 708" fill="none" stroke="var(--sk-pale-border)" stroke-width="2.5" stroke-linecap="round"/>
    <path d="M1686 690 Q1676 694 1674 708" fill="none" stroke="var(--sk-pale-border)" stroke-width="2.5" stroke-linecap="round"/>
    <line x1="1622" y1="808" x2="1645" y2="808" stroke="var(--sk-pale-border)" stroke-width="2.5"/>
    <line x1="1663" y1="808" x2="1686" y2="808" stroke="var(--sk-pale-border)" stroke-width="2.5"/>
    <rect x="1615" y="666" width="78" height="14" rx="4" fill="var(--sk-blue-deep)" stroke="var(--sk-navy)" stroke-width="3.5"/>
    <rect x="1646" y="668" width="16" height="10" rx="2" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="2"/>

    <!-- Standing shoes (soles flush at y=846) -->
    <path d="M1620 818 L1647 818 L1647 846 L1608 846 C1603 846 1603 836 1611 831 Z" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="4" stroke-linejoin="round"/>
    <rect x="1605" y="838" width="42" height="8" rx="3" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="3"/>
    <line x1="1619" y1="826" x2="1627" y2="824" stroke="var(--sk-card)" stroke-width="2" stroke-linecap="round"/>
    <line x1="1615" y1="832" x2="1623" y2="830" stroke="var(--sk-card)" stroke-width="2" stroke-linecap="round"/>

    <path d="M1661 818 L1688 818 L1697 831 C1705 836 1705 846 1700 846 L1661 846 Z" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="4" stroke-linejoin="round"/>
    <rect x="1661" y="838" width="42" height="8" rx="3" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="3"/>
    <line x1="1681" y1="824" x2="1689" y2="826" stroke="var(--sk-card)" stroke-width="2" stroke-linecap="round"/>
    <line x1="1685" y1="830" x2="1693" y2="832" stroke="var(--sk-card)" stroke-width="2" stroke-linecap="round"/>

    <!-- Neck, head, and breathing upper torso -->
    <g id="why-one-spike-standing-chest">
      <!-- Arms behind/along torso edges -->
      <path d="M1600 584 L1617 588 L1615 654 L1598 652 Z" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="3.5" stroke-linejoin="round"/>
      <path d="M1598 652 L1615 654 L1614 672 C1614 678 1605 680 1600 676 C1596 673 1597 662 1598 652 Z" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="3" stroke-linejoin="round"/>

      <path d="M1691 588 L1708 584 L1710 652 L1693 654 Z" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="3.5" stroke-linejoin="round"/>
      <path d="M1693 654 L1710 652 C1711 662 1712 673 1708 676 C1703 680 1694 678 1694 672 Z" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="3" stroke-linejoin="round"/>

      <!-- Shirt torso & short sleeves -->
      <path d="M1618 542 L1690 542 C1702 542 1710 550 1712 564 L1712 590 L1690 594 L1691 668 L1617 668 L1618 594 L1596 590 L1596 564 C1598 550 1606 542 1618 542 Z" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="4" stroke-linejoin="round"/>
      <!-- Flat side panel tone on viewer-right side of shirt -->
      <path d="M1672 544 L1690 544 C1700 544 1708 551 1710 564 L1710 588 L1688 592 L1689 666 L1672 666 Z" fill="var(--sk-pale)"/>
      <path d="M1618 542 L1690 542 C1702 542 1710 550 1712 564 L1712 590 L1690 594 L1691 668 L1617 668 L1618 594 L1596 590 L1596 564 C1598 550 1606 542 1618 542 Z" fill="none" stroke="var(--sk-navy)" stroke-width="4" stroke-linejoin="round"/>
      <!-- Sleeve seams, collar, and hem detail -->
      <line x1="1618" y1="566" x2="1618" y2="594" stroke="var(--sk-pale-border)" stroke-width="2.5"/>
      <line x1="1690" y1="566" x2="1690" y2="594" stroke="var(--sk-pale-border)" stroke-width="2.5"/>
      <line x1="1619" y1="656" x2="1689" y2="656" stroke="var(--sk-pale-border)" stroke-width="2.5"/>
      <path d="M1638 542 Q1654 554 1670 542" fill="none" stroke="var(--sk-blue-line)" stroke-width="3" stroke-linecap="round"/>

      <!-- Neck -->
      <rect x="1643" y="520" width="22" height="23" rx="6" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="3.5"/>

      <!-- Head (crown of hair strictly at y=466) -->
      <ellipse cx="1652" cy="496" rx="25" ry="27" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="4"/>
      <circle cx="1677" cy="499" r="5.5" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="3"/>
      <!-- Hair cap (top tangent at y=466) -->
      <path d="M1627 492 C1626 474 1640 466 1656 466 C1672 466 1680 476 1678 494 C1672 482 1662 478 1644 481 C1636 483 1630 488 1627 492 Z" fill="var(--sk-blue-deep)" stroke="var(--sk-navy)" stroke-width="3.5" stroke-linejoin="round"/>
      <path d="M1637 474 Q1652 469 1667 475" fill="none" stroke="var(--sk-pale-border)" stroke-width="2" stroke-linecap="round"/>
      <!-- Calm face looking slightly left toward the beat line -->
      <path d="M1635 490 L1643 490" stroke="var(--sk-navy)" stroke-width="2" stroke-linecap="round"/>
      <path d="M1652 490 L1660 490" stroke="var(--sk-navy)" stroke-width="2" stroke-linecap="round"/>
      <circle cx="1639" cy="496" r="2.2" fill="var(--sk-navy)"/>
      <circle cx="1656" cy="496" r="2.2" fill="var(--sk-navy)"/>
      <path d="M1646 499 L1644 506 L1649 507" fill="none" stroke="var(--sk-navy)" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"/>
      <path d="M1642 513 Q1648 516 1654 513" fill="none" stroke="var(--sk-navy)" stroke-width="2.2" stroke-linecap="round"/>

      <!-- Standing chest sensor pad (no orange) -->
      <circle id="why-one-spike-standing-pulse" cx="1646" cy="582" r="10" fill="none" stroke="var(--sk-blue-mid)" stroke-width="2.5" opacity="0"/>
      <rect x="1632" y="570" width="28" height="24" rx="6" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="3"/>
      <line x1="1637" y1="576" x2="1641" y2="576" stroke="var(--sk-pale-border)" stroke-width="2" stroke-linecap="round"/>
      <line x1="1651" y1="576" x2="1655" y2="576" stroke="var(--sk-pale-border)" stroke-width="2" stroke-linecap="round"/>
      <circle cx="1646" cy="584" r="5.5" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="2"/>
    </g>
  </g>

  <!-- Connecting cables (white casing halo beneath blue lead for crisp separation) -->
  <path d="M262 678 C306 678 332 714 374 734 C418 756 468 762 522 762 C558 762 588 746 620 738" fill="none" stroke="var(--sk-card)" stroke-width="7" stroke-linecap="round"/>
  <path d="M262 678 C306 678 332 714 374 734 C418 756 468 762 522 762 C558 762 588 746 620 738" fill="none" stroke="var(--sk-blue-line)" stroke-width="3.5" stroke-linecap="round"/>

  <path d="M1646 594 C1646 624 1626 632 1592 634 C1560 636 1554 686 1552 732 C1551 752 1542 762 1524 762" fill="none" stroke="var(--sk-card)" stroke-width="7" stroke-linecap="round"/>
  <path d="M1646 594 C1646 624 1626 632 1592 634 C1560 636 1554 686 1552 732 C1551 752 1542 762 1524 762" fill="none" stroke="var(--sk-blue-line)" stroke-width="3.5" stroke-linecap="round"/>

  <!-- Small cable plug collars on couch lead and standing lead -->
  <rect x="614" y="732" width="12" height="12" rx="3" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="2.5"/>
  <rect x="706" y="756" width="14" height="12" rx="3" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="2.5"/>

  <!-- Beat trace background guide line and researcher-added artifact soft highlight -->
  <line x1="720" y1="762" x2="1524" y2="762" stroke="var(--sk-pale-border)" stroke-width="2" stroke-dasharray="6 8"/>

  <!-- Cursor vertical highlight band (moves behind waveform) -->
  <g id="why-one-spike-cursor-bg" transform="translate(860 0)">
    <rect id="why-one-spike-cursor-band" x="-18" y="646" width="36" height="148" rx="6" fill="var(--sk-pale-strong)" opacity="0.58"/>
  </g>

  <!-- ONE orange researcher-added artifact highlight band -->
  <rect id="why-one-spike-artifact-band" x="1144" y="646" width="52" height="144" rx="14" fill="var(--sk-accent-soft)" opacity="0.9"/>

  <!-- Periodic physiological waveform: 5 beats at exact 152 px intervals (784, 936, 1088, 1240, 1392) -->
  <path id="why-one-spike-wave-left" d="M720 762 L742 762 L748 756 L754 751 L760 756 L766 762 L773 762 L778 773 L784 706 L790 780 L797 762 L808 762 L816 750 L822 745 L829 750 L838 762 L894 762 L900 756 L906 751 L912 756 L918 762 L925 762 L930 773 L936 706 L942 780 L949 762 L960 762 L968 750 L974 745 L981 750 L990 762 L1046 762 L1052 756 L1058 751 L1064 756 L1070 762 L1077 762 L1082 773 L1088 706 L1094 780 L1101 762 L1112 762 L1120 750 L1126 745 L1133 750 L1142 762 L1152 762" fill="none" stroke="var(--sk-blue-line)" stroke-width="4.5" stroke-linecap="round" stroke-linejoin="round"/>
  <path id="why-one-spike-wave-right" d="M1186 762 L1198 762 L1204 756 L1210 751 L1216 756 L1222 762 L1229 762 L1234 773 L1240 706 L1246 780 L1253 762 L1264 762 L1272 750 L1278 745 L1285 750 L1294 762 L1350 762 L1356 756 L1362 751 L1368 756 L1374 762 L1381 762 L1386 773 L1392 706 L1398 780 L1405 762 L1416 762 L1424 750 L1430 745 L1437 750 L1446 762 L1524 762" fill="none" stroke="var(--sk-blue-line)" stroke-width="4.5" stroke-linecap="round" stroke-linejoin="round"/>

  <!-- ONE orange researcher-added artifact spike -->
  <g id="why-one-spike-artifact-group">
    <path id="why-one-spike-artifact-path" d="M1152 762 L1162 762 L1165 748 L1169 662 L1172 662 L1175 788 L1180 762 L1186 762" fill="none" stroke="var(--sk-accent)" stroke-width="5" stroke-linecap="round" stroke-linejoin="round"/>
    <circle id="why-one-spike-artifact-ring" cx="1170.5" cy="662" r="10" fill="none" stroke="var(--sk-accent)" stroke-width="3" opacity="0"/>
    <circle id="why-one-spike-artifact-tip" cx="1170.5" cy="662" r="5.5" fill="var(--sk-accent)" stroke="var(--sk-card)" stroke-width="2.5"/>
    <line x1="1170" y1="790" x2="1170" y2="795" stroke="var(--sk-accent)" stroke-width="4" stroke-linecap="round"/>
  </g>

  <!-- Schematic heart (anatomical flat 2D textbook diagram, contracts steadily) -->
  <circle id="why-one-spike-heart-halo" cx="670" cy="724" r="52" fill="none" stroke="var(--sk-pale-border)" stroke-width="2.5" opacity="0"/>
  <g id="why-one-spike-heart" transform="translate(670 724)">
    <!-- Superior vena cava -->
    <path d="M-36 -30 L-36 -50 C-36 -54 -20 -54 -20 -50 L-20 -26 Z" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="3.5" stroke-linejoin="round"/>
    <!-- Aortic arch and three tiny branch stubs -->
    <rect x="-8" y="-60" width="7" height="12" rx="2.5" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="2.5"/>
    <rect x="2" y="-62" width="7" height="13" rx="2.5" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="2.5"/>
    <rect x="12" y="-59" width="7" height="12" rx="2.5" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="2.5"/>
    <path d="M-12 -24 L-12 -42 C-12 -54 22 -54 22 -38 L22 -22 Z" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="3.5" stroke-linejoin="round"/>

    <!-- Ventricular and atrial main body -->
    <path d="M-42 -12 C-48 -32 -24 -42 -2 -34 C16 -40 40 -30 43 -10 C48 16 28 42 12 52 C-6 45 -37 22 -42 -12 Z" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="4.5" stroke-linejoin="round"/>
    <!-- Second flat tone separating left and right chambers -->
    <path d="M-2 -34 C16 -40 40 -30 43 -10 C48 16 28 42 12 52 C4 20 1 -6 -2 -34 Z" fill="var(--sk-pale-strong)"/>
    <path d="M-42 -12 C-48 -32 -24 -42 -2 -34 C16 -40 40 -30 43 -10 C48 16 28 42 12 52 C-6 45 -37 22 -42 -12 Z" fill="none" stroke="var(--sk-navy)" stroke-width="4.5" stroke-linejoin="round"/>

    <!-- Pulmonary trunk crossing upper front -->
    <path d="M-6 -6 C-8 -22 8 -28 24 -24 L26 -14 C14 -16 4 -12 4 -2 Z" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="3" stroke-linejoin="round"/>

    <!-- Internal septum, coronary line, and valve hints -->
    <path d="M-2 -30 C0 -8 4 16 11 46" fill="none" stroke="var(--sk-blue-line)" stroke-width="2.5" stroke-linecap="round"/>
    <path d="M-36 0 Q-18 -8 0 0 Q18 6 38 -2" fill="none" stroke="var(--sk-blue-line)" stroke-width="2.5" stroke-linecap="round"/>
    <path d="M-20 4 Q-13 12 -6 4" fill="none" stroke="var(--sk-blue-line)" stroke-width="2.2" stroke-linecap="round"/>
    <path d="M8 6 Q15 14 22 6" fill="none" stroke="var(--sk-blue-line)" stroke-width="2.2" stroke-linecap="round"/>
  </g>

  <!-- Unscaled sweeping cursor (line, top cap, and dot riding waveform) -->
  <g id="why-one-spike-cursor" transform="translate(860 0)">
    <line id="why-one-spike-cursor-line" x1="0" y1="646" x2="0" y2="794" stroke="var(--sk-navy)" stroke-width="3" stroke-dasharray="8 6" stroke-linecap="round"/>
    <rect id="why-one-spike-cursor-cap" x="-9" y="644" width="18" height="6" rx="3" fill="var(--sk-navy)"/>
    <circle id="why-one-spike-cursor-dot" cx="0" cy="762" r="9" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="3"/>
    <circle id="why-one-spike-cursor-dot-inner" cx="0" cy="762" r="3.2" fill="var(--sk-card)"/>
  </g>

  <!-- Labels on white plates -->
  <g id="why-one-spike-schematic-label">
    <rect x="552" y="794" width="236" height="44" rx="8" fill="var(--sk-card)" stroke="var(--sk-pale-border)" stroke-width="2"/>
    <text x="670" y="827" text-anchor="middle" font-family="inherit" font-size="36" font-weight="650" fill="var(--sk-navy)">Schematic</text>
  </g>

  <g id="why-one-spike-artifact-label">
    <rect x="900" y="794" width="540" height="44" rx="8" fill="var(--sk-card)" stroke="var(--sk-accent)" stroke-width="2.5"/>
    <text x="1170" y="827" text-anchor="middle" font-family="inherit" font-size="36" font-weight="650" fill="var(--sk-navy)">Researcher-added artifact</text>
  </g>
</svg>
`;

JavaScript
FILE: scene.js
Scene.register('why-one-spike', (() => {
  const WAVE_START = 720;
  const WAVE_END = 1524;
  const WAVE_SPAN = WAVE_END - WAVE_START;
  const CURSOR_SPEED = 112;
  const BEAT_PERIOD = 0.96;
  const LYING_BREATH_PERIOD = 4.2;
  const STANDING_BREATH_PERIOD = 3.5;
  const ART_X_MIN = 1158;
  const ART_X_MAX = 1182;

  // Exact polyline vertices matching scene.svg.js paths
  const BEAT_CENTERS = [784, 936, 1088, 1240, 1392];
  const BEAT_SHAPE = [
    [-42, 762], [-36, 756], [-30, 751], [-24, 756], [-18, 762],
    [-11, 762], [-6, 773], [0, 706], [6, 780], [13, 762],
    [24, 762], [32, 750], [38, 745], [45, 750], [54, 762],
  ];
  const ART_POINTS = [
    [1152, 762], [1162, 762], [1165, 748], [1169, 662],
    [1172, 662], [1175, 788], [1180, 762], [1186, 762],
  ];

  const WAVE_PTS = [];
  WAVE_PTS.push([WAVE_START, 762]);
  for (let i = 0; i < 3; i++) {
    const cx = BEAT_CENTERS[i];
    for (let j = 0; j < BEAT_SHAPE.length; j++) {
      WAVE_PTS.push([cx + BEAT_SHAPE[j][0], BEAT_SHAPE[j][1]]);
    }
  }
  for (let j = 0; j < ART_POINTS.length; j++) {
    WAVE_PTS.push(ART_POINTS[j]);
  }
  for (let i = 3; i < BEAT_CENTERS.length; i++) {
    const cx = BEAT_CENTERS[i];
    for (let j = 0; j < BEAT_SHAPE.length; j++) {
      WAVE_PTS.push([cx + BEAT_SHAPE[j][0], BEAT_SHAPE[j][1]]);
    }
  }
  WAVE_PTS.push([WAVE_END, 762]);

  function waveY(x) {
    if (x <= WAVE_PTS[0][0]) return WAVE_PTS[0][1];
    for (let i = 0; i < WAVE_PTS.length - 1; i++) {
      const a = WAVE_PTS[i];
      const b = WAVE_PTS[i + 1];
      if (x >= a[0] && x <= b[0]) {
        const span = b[0] - a[0];
        if (span <= 0) return a[1];
        return a[1] + ((b[1] - a[1]) * (x - a[0])) / span;
      }
    }
    return WAVE_PTS[WAVE_PTS.length - 1][1];
  }

  function clamp01(v) {
    return v < 0 ? 0 : v > 1 ? 1 : v;
  }

  function easeOutCubic(v) {
    const inv = 1 - clamp01(v);
    return 1 - inv * inv * inv;
  }

  // Smooth asymmetric cardiac contraction factor (0 = relaxed, positive = squeezed)
  function heartScale(phase) {
    let s = 1.0;
    if (phase < 0.11) {
      const p = phase / 0.11;
      s = 1.0 - 0.085 * Math.sin(p * Math.PI * 0.5);
    } else if (phase < 0.25) {
      const p = (phase - 0.11) / 0.14;
      s = 0.915 + 0.115 * Math.sin(p * Math.PI * 0.5);
    } else if (phase < 0.42) {
      const p = (phase - 0.25) / 0.17;
      s = 1.03 - 0.03 * easeOutCubic(p) - 0.022 * Math.sin(p * Math.PI);
    }
    return s;
  }

  let els = null;
  let currentStep = 0;
  let prevStep = 0;
  let lastOnArtifact = null;

  return {
    setup(api) {
      const root = api.slide;
      els = {
        heart: root.querySelector('#why-one-spike-heart'),
        heartHalo: root.querySelector('#why-one-spike-heart-halo'),
        lyingChest: root.querySelector('#why-one-spike-lying-chest'),
        standingChest: root.querySelector('#why-one-spike-standing-chest'),
        lyingPulse: root.querySelector('#why-one-spike-lying-pulse'),
        standingPulse: root.querySelector('#why-one-spike-standing-pulse'),
        lyingSdnn: root.querySelector('#why-one-spike-lying-sdnn'),
        standingSdnn: root.querySelector('#why-one-spike-standing-sdnn'),
        artifactBand: root.querySelector('#why-one-spike-artifact-band'),
        artifactRing: root.querySelector('#why-one-spike-artifact-ring'),
        cursor: root.querySelector('#why-one-spike-cursor'),
        cursorBg: root.querySelector('#why-one-spike-cursor-bg'),
        cursorBand: root.querySelector('#why-one-spike-cursor-band'),
        cursorLine: root.querySelector('#why-one-spike-cursor-line'),
        cursorCap: root.querySelector('#why-one-spike-cursor-cap'),
        cursorDot: root.querySelector('#why-one-spike-cursor-dot'),
        cursorDotInner: root.querySelector('#why-one-spike-cursor-dot-inner'),
      };
      currentStep = 1;
      prevStep = 0;
      lastOnArtifact = null;
    },

    step(n, api) {
      if (n !== currentStep) {
        prevStep = currentStep;
        currentStep = n;
      }
      if (!els) return;
      // Ensure immediate deterministic state if paused or jumped on initial call
      if (api && typeof api.stepStarted === 'number') {
        lastOnArtifact = null;
      }
    },

    draw(api, t) {
      if (!els) return;

      const stepStart = (api && typeof api.stepStarted === 'number') ? api.stepStarted : 0;
      const ramp = prevStep === 0 ? 1 : easeOutCubic((t - stepStart) / 0.55);

      // 1. Steady illustrative heart contraction and subtle halo ring
      const beatPhase = ((t % BEAT_PERIOD) + BEAT_PERIOD) % BEAT_PERIOD / BEAT_PERIOD;
      const scale = heartScale(beatPhase);
      if (els.heart) {
        const sy = 1 + (scale - 1) * 1.12;
        els.heart.setAttribute('transform', `translate(670 724) scale(${scale.toFixed(4)} ${sy.toFixed(4)})`);
      }
      if (els.heartHalo) {
        const hp = clamp01(beatPhase / 0.52);
        const hr = 50 + 16 * easeOutCubic(hp);
        const ho = hp < 0.52 ? (1 - hp) * 0.42 : 0;
        els.heartHalo.setAttribute('r', hr.toFixed(2));
        els.heartHalo.setAttribute('opacity', ho.toFixed(3));
      }

      // 2. Independent natural breathing rhythms for lying and standing persons
      const lyingBreath = Math.sin((t * Math.PI * 2) / LYING_BREATH_PERIOD);
      const standingBreath = Math.sin((t * Math.PI * 2) / STANDING_BREATH_PERIOD + 1.4);
      if (els.lyingChest) {
        els.lyingChest.setAttribute('transform', `translate(0 ${(lyingBreath * -1.8).toFixed(2)})`);
      }
      if (els.standingChest) {
        els.standingChest.setAttribute('transform', `translate(0 ${(standingBreath * -1.6).toFixed(2)})`);
      }

      // 3. Chest sensor flat pulse rings synced to cardiac cycle with subtle physiological delay
      const pulsePhaseL = ((t - 0.04) % BEAT_PERIOD + BEAT_PERIOD) % BEAT_PERIOD / BEAT_PERIOD;
      const pulsePhaseS = ((t - 0.07) % BEAT_PERIOD + BEAT_PERIOD) % BEAT_PERIOD / BEAT_PERIOD;
      if (els.lyingPulse) {
        const lp = clamp01(pulsePhaseL / 0.48);
        els.lyingPulse.setAttribute('r', (7 + 16 * easeOutCubic(lp)).toFixed(2));
        els.lyingPulse.setAttribute('opacity', (lp < 1 ? (1 - lp) * 0.65 : 0).toFixed(3));
      }
      if (els.standingPulse) {
        const sp = clamp01(pulsePhaseS / 0.48);
        els.standingPulse.setAttribute('r', (8 + 16 * easeOutCubic(sp)).toFixed(2));
        els.standingPulse.setAttribute('opacity', (sp < 1 ? (1 - sp) * 0.65 : 0).toFixed(3));
      }

      // 4. Unscaled cursor sweeping continuously right without restarting across steps
      const travel = ((t * CURSOR_SPEED + 140) % WAVE_SPAN + WAVE_SPAN) % WAVE_SPAN;
      const cx = WAVE_START + travel;
      const cy = waveY(cx);
      const edgeFade = Math.min(clamp01(travel / 28), clamp01((WAVE_SPAN - travel) / 28));
      const tx = `translate(${cx.toFixed(2)} 0)`;

      if (els.cursor) {
        els.cursor.setAttribute('transform', tx);
        els.cursor.setAttribute('opacity', edgeFade.toFixed(3));
      }
      if (els.cursorBg) {
        els.cursorBg.setAttribute('transform', tx);
        els.cursorBg.setAttribute('opacity', edgeFade.toFixed(3));
      }
      if (els.cursorDot) {
        els.cursorDot.setAttribute('cy', cy.toFixed(2));
      }
      if (els.cursorDotInner) {
        els.cursorDotInner.setAttribute('cy', cy.toFixed(2));
      }

      const onArtifact = cx >= ART_X_MIN && cx <= ART_X_MAX;
      if (onArtifact !== lastOnArtifact) {
        lastOnArtifact = onArtifact;
        if (els.cursorLine) {
          els.cursorLine.setAttribute('stroke', onArtifact ? 'var(--sk-accent)' : 'var(--sk-navy)');
        }
        if (els.cursorCap) {
          els.cursorCap.setAttribute('fill', onArtifact ? 'var(--sk-accent)' : 'var(--sk-navy)');
        }
        if (els.cursorDot) {
          els.cursorDot.setAttribute('fill', onArtifact ? 'var(--sk-accent)' : 'var(--sk-blue-mid)');
        }
        if (els.cursorBand) {
          els.cursorBand.setAttribute('fill', onArtifact ? 'var(--sk-accent-soft)' : 'var(--sk-pale-strong)');
        }
      }

      // 5. Smooth step transitions (Step 1: RMSSD focus; Step 2: SDNN joins; Step 3: artifact focus)
      const fromSdnn = prevStep >= 2 ? 1 : 0.36;
      const toSdnn = currentStep >= 2 ? 1 : 0.36;
      const sdnnOp = prevStep === 0 ? toSdnn : fromSdnn + (toSdnn - fromSdnn) * ramp;
      if (els.lyingSdnn) els.lyingSdnn.setAttribute('opacity', sdnnOp.toFixed(3));
      if (els.standingSdnn) els.standingSdnn.setAttribute('opacity', sdnnOp.toFixed(3));

      const fromArt = prevStep >= 3 ? 1 : 0;
      const toArt = currentStep >= 3 ? 1 : 0;
      const artEmph = prevStep === 0 ? toArt : fromArt + (toArt - fromArt) * ramp;

      if (els.artifactBand) {
        const pulse = artEmph > 0.01 ? 0.08 * Math.sin(t * 2.8) * artEmph : 0;
        const bo = 0.72 + 0.24 * artEmph + pulse + (onArtifact ? 0.14 : 0);
        els.artifactBand.setAttribute('opacity', clamp01(bo).toFixed(3));
      }
      if (els.artifactRing) {
        if (artEmph > 0.02 || onArtifact) {
          const ap = ((t * 0.78) % 1 + 1) % 1;
          const ar = 7 + 14 * easeOutCubic(ap);
          const ao = (1 - ap) * 0.75 * Math.max(artEmph, onArtifact ? 0.85 : 0);
          els.artifactRing.setAttribute('r', ar.toFixed(2));
          els.artifactRing.setAttribute('opacity', ao.toFixed(3));
        } else {
          els.artifactRing.setAttribute('opacity', '0');
        }
      }
    },

    dispose() {
      els = null;
      currentStep = 0;
      prevStep = 0;
      lastOnArtifact = null;
    },
  };
})());

JSON
FILE: layout.json
{
  "p1": {"x": 468, "y": 254, "w": 984},
  "p2": {"x": 468, "y": 440, "w": 984},
  "p3": {"x": 468, "y": 518, "w": 984}
}
