const ART = `
<svg id="why-robust-svg" viewBox="0 236 1920 628" width="1920" height="628" xmlns="http://www.w3.org/2000/svg" fill="none" stroke-linecap="round" stroke-linejoin="round">
  <defs>
    <clipPath id="why-robust-paper-clip">
      <rect x="498" y="610" width="1282" height="174" rx="2"/>
    </clipPath>
    <clipPath id="why-robust-dish-clip">
      <rect x="58" y="706" width="166" height="82" rx="10"/>
    </clipPath>
    <clipPath id="why-robust-gauge-clip">
      <rect x="1504" y="338" width="284" height="132" rx="8"/>
    </clipPath>
    <g id="why-robust-bolt">
      <circle cx="0" cy="0" r="6" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="2.2"/>
      <line x1="-3.2" y1="-2" x2="3.2" y2="2" stroke="var(--sk-navy)" stroke-width="1.8"/>
    </g>
    <g id="why-robust-screw-small">
      <circle cx="0" cy="0" r="4.2" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2"/>
      <line x1="-2.4" y1="0" x2="2.4" y2="0" stroke="var(--sk-navy)" stroke-width="1.6"/>
    </g>
  </defs>

  <!-- 1. GROUND SHADOW & LONG RECORDER BENCH -->
  <g id="why-robust-bench">
    <ellipse cx="960" cy="856" rx="920" ry="7" fill="var(--sk-pale-strong)"/>
    <rect x="0" y="826" width="1920" height="20" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="4.5"/>
    <rect x="0" y="826" width="1920" height="7" fill="var(--sk-pale)"/>
    <line x1="0" y1="833" x2="1920" y2="833" stroke="var(--sk-pale-border)" stroke-width="2"/>
    <rect x="34" y="846" width="38" height="16" rx="3" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="3.5"/>
    <rect x="430" y="846" width="38" height="16" rx="3" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="3.5"/>
    <rect x="1840" y="846" width="42" height="16" rx="3" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="3.5"/>
    <use href="#why-robust-bolt" x="28" y="837"/>
    <use href="#why-robust-bolt" x="448" y="837"/>
    <use href="#why-robust-bolt" x="960" y="837"/>
    <use href="#why-robust-bolt" x="1480" y="837"/>
    <use href="#why-robust-bolt" x="1886" y="837"/>
  </g>

  <!-- 2. MICROSCOPE STAGE & NEURAL TISSUE BATH DISH -->
  <g id="why-robust-stage">
    <rect x="30" y="800" width="218" height="26" rx="4" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="4"/>
    <rect x="46" y="790" width="186" height="12" rx="3" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="3"/>
    <!-- Stage leveling screws -->
    <rect x="40" y="818" width="16" height="8" rx="2" fill="var(--sk-blue-line)" stroke="var(--sk-navy)" stroke-width="2.5"/>
    <rect x="222" y="818" width="16" height="8" rx="2" fill="var(--sk-blue-line)" stroke="var(--sk-navy)" stroke-width="2.5"/>
    <!-- Stage retaining clips -->
    <path d="M40 792 L40 778 L62 778" stroke="var(--sk-navy)" stroke-width="3.2"/>
    <path d="M238 792 L238 778 L216 778" stroke="var(--sk-navy)" stroke-width="3.2"/>
    <circle cx="40" cy="792" r="4" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2.2"/>
    <circle cx="238" cy="792" r="4" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2.2"/>
    <!-- Glass bath dish -->
    <path d="M54 704 L54 780 Q54 790 64 790 L218 790 Q228 790 228 780 L228 704" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="4"/>
    <line x1="48" y1="704" x2="234" y2="704" stroke="var(--sk-navy)" stroke-width="4.5"/>
    <!-- Bath fluid body (clipped to dish interior) -->
    <g clip-path="url(#why-robust-dish-clip)">
      <rect x="54" y="724" width="174" height="68" fill="var(--sk-pale)"/>
      <path id="why-robust-meniscus" d="M54 724 Q96 719 141 724 T228 724 L228 738 L54 738 Z" fill="var(--sk-pale-strong)"/>
      <path id="why-robust-meniscus-line" d="M54 724 Q96 719 141 724 T228 724" stroke="var(--sk-blue-line)" stroke-width="2.4"/>
    </g>
    <!-- Inner glass rim detail -->
    <line x1="62" y1="712" x2="62" y2="778" stroke="var(--sk-pale-border)" stroke-width="2.2"/>
    <line x1="220" y1="712" x2="220" y2="778" stroke="var(--sk-pale-border)" stroke-width="2.2"/>
  </g>

  <!-- 3. OUTLINED NERVE CELLS WITH BRANCHES -->
  <g id="why-robust-neurons">
    <!-- Left neuron -->
    <g id="why-robust-neuron-1">
      <path d="M96 756 C86 746 76 740 66 734 M96 756 C84 762 74 768 64 776 M102 752 C100 740 104 732 110 726 M106 762 C116 768 124 776 130 784" stroke="var(--sk-blue-line)" stroke-width="2.4"/>
      <path d="M74 740 L68 746 M82 764 L78 776" stroke="var(--sk-blue-line)" stroke-width="1.8"/>
      <path d="M92 750 C96 744 106 746 109 754 C112 761 105 768 97 766 C89 764 88 756 92 750 Z" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2.6"/>
      <circle cx="99" cy="756" r="3.6" fill="var(--sk-pale-strong)" stroke="var(--sk-blue-line)" stroke-width="1.8"/>
    </g>
    <!-- Central target neuron near electrode tip -->
    <g id="why-robust-neuron-2">
      <path d="M148 756 C136 748 126 742 116 738 M148 756 C146 742 150 732 158 726 M156 758 C168 750 178 748 188 744 M154 764 C162 772 168 778 176 782 M146 764 C138 772 130 778 120 782" stroke="var(--sk-blue-line)" stroke-width="2.6"/>
      <path d="M126 742 L120 748 M174 750 L182 756 M136 772 L138 782" stroke="var(--sk-blue-line)" stroke-width="2"/>
      <path d="M144 748 C151 744 160 748 162 756 C163 764 155 770 147 767 C139 764 138 753 144 748 Z" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="3"/>
      <circle cx="151" cy="757" r="4.2" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="2"/>
    </g>
    <!-- Right neuron -->
    <g id="why-robust-neuron-3">
      <path d="M196 764 C188 754 184 744 180 734 M204 764 C210 754 214 746 218 738 M200 772 C206 778 212 782 218 784 M192 770 C184 776 178 780 172 784" stroke="var(--sk-blue-line)" stroke-width="2.3"/>
      <path d="M192 760 C197 755 206 758 207 765 C208 772 200 776 194 773 C188 770 188 764 192 760 Z" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2.5"/>
      <circle cx="199" cy="766" r="3.2" fill="var(--sk-pale-strong)" stroke="var(--sk-blue-line)" stroke-width="1.8"/>
    </g>
  </g>

  <!-- 4. MICROMANIPULATOR TOWER, SLIDES, SCREWS & CLAMP -->
  <g id="why-robust-micromanipulator">
    <!-- Heavy baseplate bolted to bench -->
    <path d="M268 826 L268 806 Q268 798 276 798 L412 798 Q420 798 420 806 L420 826 Z" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="4.2"/>
    <rect x="292" y="784" width="106" height="14" rx="3" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="3.5"/>
    <use href="#why-robust-bolt" x="282" y="812"/>
    <use href="#why-robust-bolt" x="406" y="812"/>

    <!-- Vertical dovetail column -->
    <rect x="334" y="586" width="44" height="198" rx="4" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="4"/>
    <rect x="362" y="586" width="16" height="198" fill="var(--sk-pale-strong)"/>
    <line x1="362" y1="588" x2="362" y2="782" stroke="var(--sk-blue-line)" stroke-width="2.4"/>
    <!-- Machined guide slot & rack ticks -->
    <rect x="344" y="604" width="10" height="162" rx="3" fill="var(--sk-card)" stroke="var(--sk-blue-line)" stroke-width="2"/>
    <g id="why-robust-rack-ticks" stroke="var(--sk-pale-border)" stroke-width="2">
      <line x1="365" y1="606" x2="375" y2="606"/>
      <line x1="365" y1="620" x2="375" y2="620"/>
      <line x1="365" y1="634" x2="375" y2="634"/>
      <line x1="365" y1="648" x2="375" y2="648"/>
      <line x1="365" y1="662" x2="375" y2="662"/>
      <line x1="365" y1="676" x2="375" y2="676"/>
      <line x1="365" y1="690" x2="375" y2="690"/>
      <line x1="365" y1="704" x2="375" y2="704"/>
      <line x1="365" y1="718" x2="375" y2="718"/>
      <line x1="365" y1="732" x2="375" y2="732"/>
      <line x1="365" y1="746" x2="375" y2="746"/>
      <line x1="365" y1="760" x2="375" y2="760"/>
    </g>

    <!-- Top Z-axis micrometer drum & knurled thimble -->
    <rect x="340" y="572" width="32" height="14" rx="2" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="3.5"/>
    <rect x="332" y="544" width="48" height="28" rx="5" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="3.8"/>
    <line x1="342" y1="548" x2="342" y2="568" stroke="var(--sk-card)" stroke-width="2.2"/>
    <line x1="352" y1="548" x2="352" y2="568" stroke="var(--sk-card)" stroke-width="2.2"/>
    <line x1="362" y1="548" x2="362" y2="568" stroke="var(--sk-card)" stroke-width="2.2"/>
    <line x1="372" y1="548" x2="372" y2="568" stroke="var(--sk-card)" stroke-width="2.2"/>
    <rect x="346" y="538" width="20" height="6" rx="2" fill="var(--sk-navy)"/>

    <!-- Vertical carriage block & X-axis slide assembly -->
    <rect x="318" y="618" width="70" height="58" rx="6" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="4"/>
    <use href="#why-robust-bolt" x="330" y="630"/>
    <use href="#why-robust-bolt" x="376" y="630"/>
    <use href="#why-robust-bolt" x="330" y="664"/>
    <use href="#why-robust-bolt" x="376" y="664"/>
    <!-- Right-side X-axis micrometer screw -->
    <rect x="388" y="637" width="16" height="20" rx="2" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="3"/>
    <rect x="404" y="629" width="24" height="36" rx="5" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="3.5"/>
    <line x1="409" y1="636" x2="423" y2="636" stroke="var(--sk-card)" stroke-width="2"/>
    <line x1="409" y1="644" x2="423" y2="644" stroke="var(--sk-card)" stroke-width="2"/>
    <line x1="409" y1="652" x2="423" y2="652" stroke="var(--sk-card)" stroke-width="2"/>
    <line x1="409" y1="659" x2="423" y2="659" stroke="var(--sk-card)" stroke-width="2"/>

    <!-- Horizontal sliding arm extending left -->
    <rect x="248" y="634" width="70" height="26" rx="4" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="3.8"/>
    <line x1="256" y1="647" x2="310" y2="647" stroke="var(--sk-blue-line)" stroke-width="2.2"/>
    <!-- Locking thumbscrew on horizontal arm -->
    <rect x="276" y="618" width="14" height="16" rx="2" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="2.8"/>
    <rect x="271" y="610" width="24" height="9" rx="3" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="2.8"/>

    <!-- Pivoting electrode clamp & holder -->
    <g id="why-robust-clamp-assembly">
      <circle cx="250" cy="647" r="15" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="3.8"/>
      <circle cx="250" cy="647" r="6" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="2.4"/>
      <!-- Clamp jaw -->
      <path d="M240 658 L222 678 L238 692 L256 672 Z" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="3.5"/>
      <!-- Electrode holder barrel + headstage preamp pod -->
      <g id="why-robust-electrode-unit">
        <path d="M266 648 L280 660 L254 688 L240 676 Z" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="3.5"/>
        <path d="M242 674 L252 684 L218 716 L208 706 Z" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="3.2"/>
        <!-- Fine tapered glass/metal microelectrode tip -->
        <polygon points="214,712 208,706 160,746 162,748" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2.6"/>
        <line x1="208" y1="710" x2="161" y2="747" stroke="var(--sk-blue-line)" stroke-width="1.6"/>
        <!-- Subtle tip contact halo -->
        <circle id="why-robust-tip-pulse" cx="158" cy="749" r="5" fill="none" stroke="var(--sk-blue-mid)" stroke-width="2.2" opacity="0.45"/>
      </g>
    </g>
  </g>

  <!-- 5. COAXIAL CABLE FROM ELECTRODE TO RECORDER -->
  <g id="why-robust-cable-group">
    <!-- Strain relief boot at headstage -->
    <path d="M274 654 L288 644 L296 654 L282 664 Z" fill="var(--sk-navy)"/>
    <!-- Coaxial cable path -->
    <path id="why-robust-coax-cable" d="M288 650 C316 642 308 730 338 746 C368 762 408 744 446 734" stroke="var(--sk-navy)" stroke-width="7.5"/>
    <path d="M288 650 C316 642 308 730 338 746 C368 762 408 744 446 734" stroke="var(--sk-blue-line)" stroke-width="3"/>
    <!-- Animated quiet signal pulse bead along cable -->
    <circle id="why-robust-cable-pulse" cx="338" cy="746" r="4.5" fill="var(--sk-accent)" stroke="var(--sk-card)" stroke-width="1.8"/>
    <!-- BNC connector plug into recorder left side -->
    <rect x="438" y="724" width="16" height="20" rx="3" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="3"/>
    <rect x="454" y="720" width="10" height="28" rx="2" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="3"/>
    <line x1="444" y1="726" x2="444" y2="742" stroke="var(--sk-navy)" stroke-width="2"/>
  </g>

  <!-- 6. GAUGE MOUNTING POST & CONDUIT TO RECORDER -->
  <g id="why-robust-gauge-mount">
    <!-- Curved signal conduit from recorder to gauge -->
    <path d="M1808 584 C1838 564 1842 468 1816 446" stroke="var(--sk-navy)" stroke-width="8"/>
    <path d="M1808 584 C1838 564 1842 468 1816 446" stroke="var(--sk-pale-strong)" stroke-width="3"/>
    <!-- Rigid vertical mounting pillar -->
    <rect x="1760" y="492" width="28" height="90" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="4"/>
    <rect x="1776" y="494" width="10" height="86" fill="var(--sk-pale-border)"/>
    <!-- Top & bottom mounting flanges -->
    <rect x="1748" y="492" width="52" height="14" rx="3" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="3.5"/>
    <rect x="1746" y="568" width="56" height="14" rx="3" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="3.5"/>
    <use href="#why-robust-screw-small" x="1757" y="575"/>
    <use href="#why-robust-screw-small" x="1791" y="575"/>
  </g>

  <!-- 7. NOISE ESTIMATE GAUGE BOX (TOP RIGHT ABOVE TABLE) -->
  <g id="why-robust-gauge-box">
    <!-- Main housing -->
    <rect x="1476" y="250" width="340" height="244" rx="16" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="4.5"/>
    <rect x="1488" y="262" width="316" height="220" rx="10" fill="var(--sk-pale)" stroke="var(--sk-pale-border)" stroke-width="2.2"/>
    <!-- Corner screws -->
    <use href="#why-robust-screw-small" x="1496" y="270"/>
    <use href="#why-robust-screw-small" x="1796" y="270"/>
    <use href="#why-robust-screw-small" x="1496" y="474"/>
    <use href="#why-robust-screw-small" x="1796" y="474"/>
    <!-- White label plate & allowed label 'Noise estimate' -->
    <rect x="1504" y="272" width="284" height="52" rx="8" fill="var(--sk-card)" stroke="var(--sk-pale-border)" stroke-width="2"/>
    <text x="1646" y="311" text-anchor="middle" font-family="inherit" font-size="40" font-weight="650" fill="var(--sk-navy)">Noise estimate</text>
    <!-- Display window frame -->
    <rect x="1504" y="338" width="284" height="132" rx="8" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="3.5"/>
    <!-- Clipped display interior -->
    <g clip-path="url(#why-robust-gauge-clip)">
      <!-- Unscaled tick marks along left and right edges (no numbers) -->
      <g stroke="var(--sk-pale-border)" stroke-width="2.2">
        <line x1="1506" y1="360" x2="1520" y2="360"/>
        <line x1="1506" y1="382" x2="1516" y2="382"/>
        <line x1="1506" y1="404" x2="1524" y2="404"/>
        <line x1="1506" y1="426" x2="1516" y2="426"/>
        <line x1="1506" y1="448" x2="1520" y2="448"/>
        <line x1="1772" y1="360" x2="1786" y2="360"/>
        <line x1="1776" y1="382" x2="1786" y2="382"/>
        <line x1="1768" y1="404" x2="1786" y2="404"/>
        <line x1="1776" y1="426" x2="1786" y2="426"/>
        <line x1="1772" y1="448" x2="1786" y2="448"/>
      </g>
      <!-- Center dashed reference line -->
      <line x1="1528" y1="404" x2="1764" y2="404" stroke="var(--sk-pale-border)" stroke-width="2" stroke-dasharray="6 6"/>
      <!-- Calm horizontal thin noise band (animated gently in scene.js) -->
      <g id="why-robust-noise-band">
        <rect id="why-robust-band-fill" x="1526" y="393" width="240" height="22" rx="3" fill="var(--sk-pale-strong)"/>
        <line id="why-robust-band-top" x1="1526" y1="393" x2="1766" y2="393" stroke="var(--sk-blue-mid)" stroke-width="3.6"/>
        <line id="why-robust-band-bot" x1="1526" y1="415" x2="1766" y2="415" stroke="var(--sk-blue-mid)" stroke-width="3.6"/>
        <!-- Calm side calipers showing steady spread width -->
        <line id="why-robust-band-cal-l" x1="1534" y1="393" x2="1534" y2="415" stroke="var(--sk-navy)" stroke-width="2.6"/>
        <line id="why-robust-band-cal-r" x1="1758" y1="393" x2="1758" y2="415" stroke="var(--sk-navy)" stroke-width="2.6"/>
      </g>
    </g>
    <!-- Small active pilot LED on bottom-left bezel -->
    <circle id="why-robust-gauge-led" cx="1518" cy="476" r="5" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="2"/>
    <line x1="1534" y1="476" x2="1570" y2="476" stroke="var(--sk-pale-border)" stroke-width="2.5"/>
  </g>

  <!-- 8. PAPER RECORDER CHASSIS (x 460-1920, y 580-832) -->
  <g id="why-robust-recorder-chassis">
    <!-- Main body reaching to right slide edge -->
    <path d="M460 594 Q460 580 474 580 L1920 580 L1920 826 L460 826 Z" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="4.5"/>
    <!-- Lower instrument front fascia -->
    <rect x="462" y="790" width="1456" height="34" fill="var(--sk-pale)"/>
    <line x1="462" y1="790" x2="1918" y2="790" stroke="var(--sk-blue-line)" stroke-width="2.5"/>
    <!-- Left input panel details -->
    <rect x="468" y="618" width="24" height="162" rx="4" fill="var(--sk-pale)" stroke="var(--sk-pale-border)" stroke-width="2"/>
    <rect x="473" y="632" width="14" height="24" rx="3" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="2.4"/>
    <circle id="why-robust-recorder-led" cx="480" cy="672" r="5.5" fill="var(--sk-accent)" stroke="var(--sk-navy)" stroke-width="2.2"/>
    <rect x="472" y="692" width="16" height="12" rx="2" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2"/>

    <!-- Right drive & ventilation panel (x 1804-1912) -->
    <rect x="1806" y="608" width="102" height="176" rx="8" fill="var(--sk-pale)" stroke="var(--sk-blue-line)" stroke-width="2.5"/>
    <!-- Drive knob -->
    <circle cx="1857" cy="648" r="24" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="3.5"/>
    <circle cx="1857" cy="648" r="14" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="2.6"/>
    <line id="why-robust-drive-dial" x1="1857" y1="648" x2="1857" y2="635" stroke="var(--sk-card)" stroke-width="3"/>
    <!-- Ventilation louvers -->
    <g stroke="var(--sk-navy)" stroke-width="3.2">
      <line x1="1822" y1="696" x2="1892" y2="696"/>
      <line x1="1822" y1="710" x2="1892" y2="710"/>
      <line x1="1822" y1="724" x2="1892" y2="724"/>
      <line x1="1822" y1="738" x2="1892" y2="738"/>
      <line x1="1822" y1="752" x2="1892" y2="752"/>
      <line x1="1822" y1="766" x2="1892" y2="766"/>
    </g>

    <!-- Recessed chart paper bed -->
    <rect x="498" y="608" width="1282" height="178" rx="4" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="3.8"/>

    <!-- Left and right paper feed rollers -->
    <rect x="498" y="610" width="16" height="174" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="2.6"/>
    <rect x="1766" y="610" width="14" height="174" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="2.6"/>
    <!-- Roller gear wheels (animated in scene.js) -->
    <g id="why-robust-roller-left" transform="translate(506 808)">
      <circle cx="0" cy="0" r="11" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="2.6"/>
      <line x1="-8" y1="0" x2="8" y2="0" stroke="var(--sk-navy)" stroke-width="2.2"/>
      <line x1="0" y1="-8" x2="0" y2="8" stroke="var(--sk-navy)" stroke-width="2.2"/>
      <circle cx="0" cy="0" r="3" fill="var(--sk-navy)"/>
    </g>
    <g id="why-robust-roller-right" transform="translate(1774 808)">
      <circle cx="0" cy="0" r="11" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="2.6"/>
      <line x1="-8" y1="0" x2="8" y2="0" stroke="var(--sk-navy)" stroke-width="2.2"/>
      <line x1="0" y1="-8" x2="0" y2="8" stroke="var(--sk-navy)" stroke-width="2.2"/>
      <circle cx="0" cy="0" r="3" fill="var(--sk-navy)"/>
    </g>

    <!-- Lower chassis screws -->
    <use href="#why-robust-bolt" x="478" y="808"/>
    <use href="#why-robust-bolt" x="880" y="808"/>
    <use href="#why-robust-bolt" x="1280" y="808"/>
    <use href="#why-robust-bolt" x="1894" y="808"/>

    <!-- Allowed label 'Schematic' on lower bezel plate -->
    <g id="why-robust-schematic-badge">
      <rect x="1552" y="790" width="234" height="44" rx="8" fill="var(--sk-card)" stroke="var(--sk-pale-border)" stroke-width="2.4"/>
      <text x="1669" y="825" text-anchor="middle" font-family="inherit" font-size="40" font-weight="650" fill="var(--sk-navy)">Schematic</text>
    </g>
  </g>

  <!-- 9. PAPER STRIP INTERIOR: CHUNK HIGHLIGHTS, GRID, PERFORATIONS, TRACE -->
  <g id="why-robust-paper-interior" clip-path="url(#why-robust-paper-clip)">
    <!-- Subtle horizontal baseline & unscaled guide lines -->
    <line x1="515" y1="654" x2="1765" y2="654" stroke="var(--sk-pale)" stroke-width="2"/>
    <line x1="515" y1="708" x2="1765" y2="708" stroke="var(--sk-pale-border)" stroke-width="1.8" stroke-dasharray="6 8"/>
    <line x1="515" y1="756" x2="1765" y2="756" stroke="var(--sk-pale)" stroke-width="2"/>

    <!-- Five equal chunk illumination bands (visible from Step 2) -->
    <g id="why-robust-chunk-fills" opacity="0">
      <rect id="why-robust-chunk-0" x="515" y="610" width="250" height="174" fill="var(--sk-accent-soft)" opacity="0"/>
      <rect id="why-robust-chunk-1" x="765" y="610" width="250" height="174" fill="var(--sk-accent-soft)" opacity="0"/>
      <rect id="why-robust-chunk-2" x="1015" y="610" width="250" height="174" fill="var(--sk-accent-soft)" opacity="0"/>
      <rect id="why-robust-chunk-3" x="1265" y="610" width="250" height="174" fill="var(--sk-accent-soft)" opacity="0"/>
      <rect id="why-robust-chunk-4" x="1515" y="610" width="250" height="174" fill="var(--sk-accent-soft)" opacity="0"/>
    </g>

    <!-- Paper sprocket hole tracks (populated in setup() for crisp spacing) -->
    <g id="why-robust-sprocket-holes" fill="var(--sk-pale)" stroke="var(--sk-pale-border)" stroke-width="1.6"></g>

    <!-- Four vertical chunk perforations (visible from Step 2) -->
    <g id="why-robust-perforations" opacity="0">
      <!-- Perf 1 at x=765 -->
      <line x1="765" y1="612" x2="765" y2="782" stroke="var(--sk-blue-line)" stroke-width="2.8" stroke-dasharray="8 7"/>
      <polygon points="759,610 771,610 765,619" fill="var(--sk-blue-line)"/>
      <polygon points="759,784 771,784 765,775" fill="var(--sk-blue-line)"/>
      <!-- Perf 2 at x=1015 -->
      <line x1="1015" y1="612" x2="1015" y2="782" stroke="var(--sk-blue-line)" stroke-width="2.8" stroke-dasharray="8 7"/>
      <polygon points="1009,610 1021,610 1015,619" fill="var(--sk-blue-line)"/>
      <polygon points="1009,784 1021,784 1015,775" fill="var(--sk-blue-line)"/>
      <!-- Perf 3 at x=1265 -->
      <line x1="1265" y1="612" x2="1265" y2="782" stroke="var(--sk-blue-line)" stroke-width="2.8" stroke-dasharray="8 7"/>
      <polygon points="1259,610 1271,610 1265,619" fill="var(--sk-blue-line)"/>
      <polygon points="1259,784 1271,784 1265,775" fill="var(--sk-blue-line)"/>
      <!-- Perf 4 at x=1515 -->
      <line x1="1515" y1="612" x2="1515" y2="782" stroke="var(--sk-blue-line)" stroke-width="2.8" stroke-dasharray="8 7"/>
      <polygon points="1509,610 1521,610 1515,619" fill="var(--sk-blue-line)"/>
      <polygon points="1509,784 1521,784 1515,775" fill="var(--sk-blue-line)"/>
    </g>

    <!-- Unscaled filtered voltage trace: small irregular noise + tall spikes -->
    <polyline id="why-robust-trace" stroke="var(--sk-navy)" stroke-width="2.8" points="
      515,708 525,702 534,715 544,705 554,712 564,699 574,716 584,703 594,711 604,701 614,714 624,704 632,711
      637,682 641,626 646,742 652,718 660,705 670,715 680,701 690,712 700,704 710,716 720,700 730,713 740,703 750,714 760,706 765,710
      775,702 785,715 795,704 805,712 815,699 825,714 834,704 840,676 845,620 850,744 856,716 866,703 876,713 886,700 896,715 906,705
      916,712 926,701 936,714 946,705 955,711 961,678 965,638 970,736 976,714 986,703 996,714 1006,702 1015,710
      1025,704 1035,715 1045,701 1055,713 1065,705 1075,714 1085,700 1095,712 1105,703 1115,716 1125,702 1135,711 1145,704 1155,714 1165,702 1172,710
      1177,680 1181,642 1186,734 1192,715 1202,702 1212,713 1222,704 1232,715 1242,701 1252,712 1265,705
      1275,714 1285,702 1295,713 1305,701 1315,712 1322,705 1327,672 1331,618 1336,746 1343,716 1353,704 1363,713 1369,676 1374,626 1379,740
      1386,715 1396,702 1406,714 1416,703 1426,715 1436,700 1446,713 1456,704 1463,711 1468,678 1472,634 1477,738 1484,714 1494,703 1504,714 1515,706
      1525,715 1535,701 1545,713 1555,704 1565,716 1575,700 1585,712 1595,703 1605,714 1612,705 1617,674 1621,622 1626,744 1633,716 1643,703
      1653,715 1663,702 1673,713 1683,704 1693,715 1703,701 1713,712 1723,703 1733,714 1743,702 1753,712 1765,706
    "/>
  </g>

  <!-- 10. GUIDE RAIL & MOVING READING HEAD CARRIAGE -->
  <g id="why-robust-rail-system">
    <!-- Left and right rail end-blocks -->
    <rect x="488" y="576" width="18" height="28" rx="4" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="3.2"/>
    <rect x="1774" y="576" width="18" height="28" rx="4" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="3.2"/>
    <!-- Precision twin guide rail -->
    <rect x="506" y="583" width="1268" height="10" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="3"/>
    <line x1="506" y1="588" x2="1774" y2="588" stroke="var(--sk-blue-line)" stroke-width="2"/>
    <line x1="506" y1="598" x2="1774" y2="598" stroke="var(--sk-navy)" stroke-width="2.4"/>

    <!-- Reading head carriage (translated horizontally in scene.js) -->
    <g id="why-robust-head" transform="translate(515 0)">
      <!-- Vertical cursor hairline sweeping across strip -->
      <line id="why-robust-cursor-line" x1="0" y1="604" x2="0" y2="784" stroke="var(--sk-accent)" stroke-width="3"/>
      <!-- Stylus tracking dot + spike-pass highlight ring (ring active in Step 3) -->
      <circle id="why-robust-spike-ring" cx="0" cy="708" r="14" fill="var(--sk-accent-soft)" stroke="var(--sk-accent)" stroke-width="3" opacity="0"/>
      <circle id="why-robust-stylus-dot" cx="0" cy="708" r="6" fill="var(--sk-accent)" stroke="var(--sk-navy)" stroke-width="2.4"/>
      <!-- Lower guide shoe -->
      <rect x="-10" y="782" width="20" height="10" rx="3" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="2.6"/>
      <!-- Main carriage saddle on rail -->
      <rect x="-24" y="572" width="48" height="32" rx="6" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="3.6"/>
      <rect x="-16" y="577" width="32" height="9" rx="3" fill="var(--sk-accent)"/>
      <circle cx="-15" cy="595" r="3.5" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="2"/>
      <circle cx="15" cy="595" r="3.5" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="2"/>
      <!-- Pointer triangle below carriage -->
      <polygon points="-7,604 7,604 0,614" fill="var(--sk-navy)"/>
    </g>
  </g>

  <!-- 11. FIVE CHUNKS BRACKET & LABEL (VISIBLE FROM STEP 2) -->
  <g id="why-robust-chunks-bracket" opacity="0">
    <path d="M515 572 L515 556 L1765 556 L1765 572" stroke="var(--sk-navy)" stroke-width="3.2"/>
    <line x1="765" y1="556" x2="765" y2="566" stroke="var(--sk-blue-line)" stroke-width="2.6"/>
    <line x1="1015" y1="556" x2="1015" y2="566" stroke="var(--sk-blue-line)" stroke-width="2.6"/>
    <line x1="1265" y1="556" x2="1265" y2="566" stroke="var(--sk-blue-line)" stroke-width="2.6"/>
    <line x1="1515" y1="556" x2="1515" y2="566" stroke="var(--sk-blue-line)" stroke-width="2.6"/>
    <!-- White plate for allowed label 'Five chunks' -->
    <rect x="1008" y="532" width="264" height="44" rx="8" fill="var(--sk-card)" stroke="var(--sk-pale-border)" stroke-width="2.2"/>
    <text x="1140" y="566" text-anchor="middle" font-family="inherit" font-size="40" font-weight="650" fill="var(--sk-navy)">Five chunks</text>
  </g>
</svg>
`;
