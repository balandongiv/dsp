const ART = `<svg viewBox="0 236 1920 628" xmlns="http://www.w3.org/2000/svg" stroke-linecap="round" stroke-linejoin="round">
  <defs>
    <clipPath id="why-muscle-magnitudes-screen-clip">
      <rect x="180" y="668" width="416" height="114" rx="4"/>
    </clipPath>
    <clipPath id="why-muscle-magnitudes-palm-clip">
      <path d="M1308 492 L1516 534 Q1528 538 1528 552 L1528 712 Q1528 726 1514 730 L1342 714 Q1306 708 1304 672 L1300 512 Q1300 494 1308 492 Z"/>
    </clipPath>
  </defs>

  <!-- Ground bench line and soft flat shadows -->
  <g id="why-muscle-magnitudes-ground">
    <line x1="72" y1="852" x2="1920" y2="852" stroke="var(--sk-pale-border)" stroke-width="3"/>
    <ellipse cx="363" cy="853" rx="258" ry="8" fill="var(--sk-pale-strong)"/>
    <ellipse id="why-muscle-magnitudes-trays-shadow" cx="792" cy="853" rx="126" ry="7" fill="var(--sk-pale-strong)" opacity="0"/>
    <ellipse cx="1450" cy="853" rx="340" ry="9" fill="var(--sk-pale-strong)"/>
  </g>

  <!-- Schematic tag (top-right, clear of headline and hand) -->
  <g id="why-muscle-magnitudes-label-schematic">
    <rect x="1574" y="252" width="238" height="54" rx="10" fill="var(--sk-card)" stroke="var(--sk-pale-border)" stroke-width="2.5"/>
    <text x="1693" y="293" text-anchor="middle" font-family="inherit" font-size="40" font-weight="650" fill="var(--sk-navy)">Schematic</text>
  </g>

  <!-- EMG signal cable connecting forearm electrodes to recorder -->
  <g id="why-muscle-magnitudes-cable">
    <path id="why-muscle-magnitudes-cable-path" d="M1720 770 C1720 828 1682 848 1620 848 L660 848 C638 848 634 818 618 818" fill="none" stroke="var(--sk-navy)" stroke-width="8"/>
    <path d="M1720 770 C1720 828 1682 848 1620 848 L660 848 C638 848 634 818 618 818" fill="none" stroke="var(--sk-blue-line)" stroke-width="3"/>
    <g id="why-muscle-magnitudes-cable-pulses"></g>
    <rect x="1478" y="841" width="16" height="12" rx="3" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="2.5"/>
    <rect x="1126" y="841" width="16" height="12" rx="3" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="2.5"/>
    <rect x="780" y="841" width="16" height="12" rx="3" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="2.5"/>
  </g>

  <!-- Muscle-signal recorder (left) -->
  <g id="why-muscle-magnitudes-recorder">
    <!-- Feet -->
    <rect x="128" y="844" width="38" height="8" rx="3" fill="var(--sk-blue-deep)" stroke="var(--sk-navy)" stroke-width="2.5"/>
    <rect x="560" y="844" width="38" height="8" rx="3" fill="var(--sk-blue-deep)" stroke="var(--sk-navy)" stroke-width="2.5"/>
    <!-- Main enclosure -->
    <rect x="108" y="652" width="510" height="192" rx="16" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="4.5"/>
    <path d="M124 844 H602 Q618 844 618 828 V798 H108 V828 Q108 844 124 844 Z" fill="var(--sk-pale-strong)"/>
    <rect x="108" y="652" width="510" height="192" rx="16" fill="none" stroke="var(--sk-navy)" stroke-width="4.5"/>
    <!-- Corner screws -->
    <circle cx="122" cy="666" r="4" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2"/>
    <circle cx="604" cy="666" r="4" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2"/>
    <circle cx="122" cy="830" r="4" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2"/>
    <circle cx="604" cy="830" r="4" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2"/>

    <!-- Left control strip -->
    <line x1="168" y1="664" x2="168" y2="832" stroke="var(--sk-pale-border)" stroke-width="2.5"/>
    <circle id="why-muscle-magnitudes-rec-led" cx="138" cy="686" r="7" fill="var(--sk-accent)" stroke="var(--sk-navy)" stroke-width="2.5"/>
    <!-- Rotary dial -->
    <circle cx="138" cy="730" r="17" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="3"/>
    <circle cx="138" cy="730" r="11" fill="var(--sk-pale-strong)" stroke="var(--sk-blue-line)" stroke-width="2"/>
    <line id="why-muscle-magnitudes-rec-dial" x1="138" y1="730" x2="147" y2="721" stroke="var(--sk-navy)" stroke-width="3"/>
    <!-- Toggle & vents -->
    <rect x="128" y="762" width="20" height="12" rx="6" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="2.5"/>
    <circle cx="142" cy="768" r="4" fill="var(--sk-card)"/>
    <line x1="124" y1="794" x2="152" y2="794" stroke="var(--sk-blue-line)" stroke-width="2.5"/>
    <line x1="124" y1="804" x2="152" y2="804" stroke="var(--sk-blue-line)" stroke-width="2.5"/>
    <line x1="124" y1="814" x2="152" y2="814" stroke="var(--sk-blue-line)" stroke-width="2.5"/>

    <!-- Strain-relief connector on right lower edge -->
    <rect x="618" y="809" width="12" height="18" rx="3" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="2.5"/>
    <line x1="624" y1="812" x2="624" y2="824" stroke="var(--sk-pale)" stroke-width="2"/>

    <!-- Signal display screen -->
    <rect x="178" y="666" width="420" height="118" rx="8" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="3.5"/>
    <g clip-path="url(#why-muscle-magnitudes-screen-clip)">
      <!-- Subtle screen grid -->
      <line x1="180" y1="725" x2="596" y2="725" stroke="var(--sk-pale-border)" stroke-width="2"/>
      <line x1="180" y1="696" x2="596" y2="696" stroke="var(--sk-pale-strong)" stroke-width="1.5"/>
      <line x1="180" y1="754" x2="596" y2="754" stroke="var(--sk-pale-strong)" stroke-width="1.5"/>
      <g id="why-muscle-magnitudes-screen-ticks">
        <line x1="230" y1="668" x2="230" y2="782" stroke="var(--sk-pale-strong)" stroke-width="1.5"/>
        <line x1="280" y1="668" x2="280" y2="782" stroke="var(--sk-pale-strong)" stroke-width="1.5"/>
        <line x1="330" y1="668" x2="330" y2="782" stroke="var(--sk-pale-strong)" stroke-width="1.5"/>
        <line x1="380" y1="668" x2="380" y2="782" stroke="var(--sk-pale-strong)" stroke-width="1.5"/>
        <line x1="430" y1="668" x2="430" y2="782" stroke="var(--sk-pale-strong)" stroke-width="1.5"/>
        <line x1="480" y1="668" x2="480" y2="782" stroke="var(--sk-pale-strong)" stroke-width="1.5"/>
        <line x1="530" y1="668" x2="530" y2="782" stroke="var(--sk-pale-strong)" stroke-width="1.5"/>
        <line x1="580" y1="668" x2="580" y2="782" stroke="var(--sk-pale-strong)" stroke-width="1.5"/>
      </g>

      <!-- Highlighted 200 ms window band -->
      <rect id="why-muscle-magnitudes-window-band" x="304" y="668" width="148" height="114" fill="var(--sk-accent-soft)"/>
      <line x1="304" y1="668" x2="304" y2="782" stroke="var(--sk-accent)" stroke-width="2.5" stroke-dasharray="6 5"/>
      <line x1="452" y1="668" x2="452" y2="782" stroke="var(--sk-accent)" stroke-width="2.5" stroke-dasharray="6 5"/>

      <!-- Scrolling unscaled EMG trace -->
      <g id="why-muscle-magnitudes-emg-group">
        <path id="why-muscle-magnitudes-emg-trace" d="M180 725 L192 722 L200 728 L208 721 L216 730 L224 716 L232 736 L240 719 L248 729 L256 723 L264 727 L272 722 L280 729 L288 718 L296 734 L304 714 L310 742 L316 698 L322 756 L328 690 L334 762 L340 684 L346 766 L352 694 L358 754 L364 688 L370 764 L376 692 L382 758 L388 682 L394 768 L400 696 L406 752 L412 690 L418 760 L424 698 L430 748 L436 706 L442 742 L448 714 L454 734 L462 720 L470 730 L478 722 L486 728 L494 723 L502 727 L510 721 L518 730 L526 717 L534 736 L542 708 L550 744 L558 702 L566 750 L574 710 L582 740 L590 718 L598 728" fill="none" stroke="var(--sk-navy)" stroke-width="2.6"/>
        <g id="why-muscle-magnitudes-emg-live"></g>
      </g>

      <!-- Sweeping vertical cursor -->
      <g id="why-muscle-magnitudes-cursor" transform="translate(304 0)">
        <line x1="0" y1="668" x2="0" y2="782" stroke="var(--sk-accent)" stroke-width="3.5"/>
        <polygon points="-7,668 7,668 0,679" fill="var(--sk-accent)"/>
      </g>
    </g>

    <!-- 200 ms method bracket & label -->
    <g id="why-muscle-magnitudes-bracket">
      <path d="M304 786 V796 H452 V786 M378 796 V802" fill="none" stroke="var(--sk-accent)" stroke-width="3.5"/>
      <text x="378" y="836" text-anchor="middle" font-family="inherit" font-size="40" font-weight="650" fill="var(--sk-navy)">200 ms</text>
    </g>
  </g>

  <!-- Two plain trays labelled together 'Inputs' (hidden before step 2) -->
  <g id="why-muscle-magnitudes-inputs-group" opacity="0" visibility="hidden">
    <!-- Feed guide tracks from recorder right side to trays -->
    <rect x="618" y="706" width="12" height="28" rx="3" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="2.5"/>
    <path d="M630 714 C644 714 646 684 662 684" fill="none" stroke="var(--sk-blue-line)" stroke-width="3.5"/>
    <polygon points="658,678 668,684 658,690" fill="var(--sk-blue-line)"/>
    <path d="M630 726 C644 726 646 756 662 756" fill="none" stroke="var(--sk-blue-line)" stroke-width="3.5"/>
    <polygon points="658,750 668,756 658,762" fill="var(--sk-blue-line)"/>

    <!-- Top plain tray -->
    <g id="why-muscle-magnitudes-tray-1">
      <rect x="668" y="654" width="248" height="60" rx="10" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="3.5"/>
      <rect x="678" y="663" width="228" height="42" rx="6" fill="var(--sk-card)" stroke="var(--sk-blue-line)" stroke-width="2.5"/>
      <circle cx="673" cy="684" r="2.5" fill="var(--sk-navy)"/>
      <circle cx="911" cy="684" r="2.5" fill="var(--sk-navy)"/>
      <!-- Strip inside tray 1 -->
      <g id="why-muscle-magnitudes-strip-1">
        <rect x="692" y="670" width="198" height="28" rx="5" fill="var(--sk-accent-soft)" stroke="var(--sk-accent)" stroke-width="2.5"/>
        <path d="M702 684 L710 676 L718 692 L726 674 L734 694 L742 675 L750 693 L758 674 L766 694 L774 676 L782 692 L790 675 L798 693 L806 676 L814 692 L822 675 L830 693 L838 677 L846 691 L854 678 L862 690 L870 679 L880 684" fill="none" stroke="var(--sk-navy)" stroke-width="2.2"/>
      </g>
    </g>

    <!-- Bottom plain tray -->
    <g id="why-muscle-magnitudes-tray-2">
      <rect x="668" y="726" width="248" height="60" rx="10" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="3.5"/>
      <rect x="678" y="735" width="228" height="42" rx="6" fill="var(--sk-card)" stroke="var(--sk-blue-line)" stroke-width="2.5"/>
      <circle cx="673" cy="756" r="2.5" fill="var(--sk-navy)"/>
      <circle cx="911" cy="756" r="2.5" fill="var(--sk-navy)"/>
      <!-- Strip inside tray 2 -->
      <g id="why-muscle-magnitudes-strip-2">
        <rect x="692" y="742" width="198" height="28" rx="5" fill="var(--sk-accent-soft)" stroke="var(--sk-accent)" stroke-width="2.5"/>
        <path d="M702 756 L710 748 L718 764 L726 746 L734 766 L742 747 L750 765 L758 746 L766 766 L774 748 L782 764 L790 747 L798 765 L806 748 L814 764 L822 747 L830 765 L838 749 L846 763 L854 750 L862 762 L870 751 L880 756" fill="none" stroke="var(--sk-navy)" stroke-width="2.2"/>
      </g>
    </g>

    <!-- Flying strips for animated transfer from bracket to trays -->
    <g id="why-muscle-magnitudes-fly-strip-1" opacity="0">
      <rect x="0" y="0" width="110" height="24" rx="5" fill="var(--sk-accent-soft)" stroke="var(--sk-accent)" stroke-width="2.5"/>
      <path d="M8 12 L16 6 L24 18 L32 5 L40 19 L48 6 L56 18 L64 5 L72 19 L80 6 L88 18 L96 8 L102 12" fill="none" stroke="var(--sk-navy)" stroke-width="2"/>
    </g>
    <g id="why-muscle-magnitudes-fly-strip-2" opacity="0">
      <rect x="0" y="0" width="110" height="24" rx="5" fill="var(--sk-accent-soft)" stroke="var(--sk-accent)" stroke-width="2.5"/>
      <path d="M8 12 L16 6 L24 18 L32 5 L40 19 L48 6 L56 18 L64 5 L72 19 L80 6 L88 18 L96 8 L102 12" fill="none" stroke="var(--sk-navy)" stroke-width="2"/>
    </g>

    <!-- Grouping brace & 'Inputs' label -->
    <path d="M922 666 H930 V774 H922" fill="none" stroke="var(--sk-blue-line)" stroke-width="3"/>
    <rect x="716" y="794" width="152" height="46" rx="8" fill="var(--sk-card)" stroke="var(--sk-pale-border)" stroke-width="2"/>
    <text x="792" y="831" text-anchor="middle" font-family="inherit" font-size="40" font-weight="650" fill="var(--sk-navy)">Inputs</text>
  </g>

  <!-- HERO: Prosthetic Hand & Forearm Socket (right half) -->
  <g id="why-muscle-magnitudes-prosthesis">

    <!-- FIVE JOINTED FINGERS (drawn behind palm front rim for clean knuckle overlap) -->
    <!-- Pinky finger -->
    <g id="why-muscle-magnitudes-finger-pinky" data-pivot="1290,648">
      <path d="M1292 635 L1214 633 Q1203 633 1203 646 Q1203 659 1214 659 L1292 661 Z" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="4"/>
      <path d="M1288 648 L1214 648 L1214 659 L1288 661 Z" fill="var(--sk-pale-strong)"/>
      <path d="M1292 635 L1214 633 Q1203 633 1203 646 Q1203 659 1214 659 L1292 661 Z" fill="none" stroke="var(--sk-navy)" stroke-width="4"/>
      <line x1="1272" y1="646" x2="1230" y2="646" stroke="var(--sk-blue-line)" stroke-width="2.5"/>
      <g id="why-muscle-magnitudes-finger-pinky-mid" data-pivot="1214,646">
        <path d="M1214 635 L1152 637 Q1142 638 1142 648 Q1142 658 1152 659 L1214 657 Z" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="4"/>
        <path d="M1210 648 L1152 649 L1152 659 L1210 657 Z" fill="var(--sk-pale-strong)"/>
        <path d="M1214 635 L1152 637 Q1142 638 1142 648 Q1142 658 1152 659 L1214 657 Z" fill="none" stroke="var(--sk-navy)" stroke-width="4"/>
        <g id="why-muscle-magnitudes-finger-pinky-tip" data-pivot="1152,648">
          <path d="M1152 638 L1110 643 Q1098 645 1098 654 Q1098 663 1110 664 L1152 658 Z" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="4"/>
          <path d="M1140 653 L1108 654 Q1098 654 1098 658 Q1098 664 1110 664 L1142 660 Z" fill="var(--sk-blue-deep)" stroke="var(--sk-navy)" stroke-width="2.5"/>
          <line x1="1128" y1="654" x2="1128" y2="661" stroke="var(--sk-pale-border)" stroke-width="2"/>
          <line x1="1116" y1="655" x2="1116" y2="662" stroke="var(--sk-pale-border)" stroke-width="2"/>
          <circle cx="1152" cy="648" r="8" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="3"/>
          <circle cx="1152" cy="648" r="3" fill="var(--sk-blue-band)"/>
        </g>
        <circle cx="1214" cy="646" r="9.5" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="3"/>
        <circle cx="1214" cy="646" r="3.5" fill="var(--sk-blue-band)"/>
      </g>
      <circle cx="1290" cy="648" r="11" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="3.5"/>
      <circle cx="1290" cy="648" r="4" fill="var(--sk-blue-band)"/>
    </g>

    <!-- Ring finger -->
    <g id="why-muscle-magnitudes-finger-ring" data-pivot="1280,596">
      <path d="M1283 581 L1186 564 Q1172 562 1170 576 Q1168 590 1182 592 L1277 611 Z" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="4"/>
      <path d="M1279 597 L1184 580 L1182 592 L1277 611 Z" fill="var(--sk-pale-strong)"/>
      <path d="M1283 581 L1186 564 Q1172 562 1170 576 Q1168 590 1182 592 L1277 611 Z" fill="none" stroke="var(--sk-navy)" stroke-width="4"/>
      <line x1="1260" y1="592" x2="1202" y2="581" stroke="var(--sk-blue-line)" stroke-width="2.5"/>
      <g id="why-muscle-magnitudes-finger-ring-mid" data-pivot="1184,578">
        <path d="M1186 565 L1108 554 Q1095 552 1094 565 Q1093 577 1105 579 L1182 591 Z" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="4"/>
        <path d="M1183 579 L1106 568 L1105 579 L1182 591 Z" fill="var(--sk-pale-strong)"/>
        <path d="M1186 565 L1108 554 Q1095 552 1094 565 Q1093 577 1105 579 L1182 591 Z" fill="none" stroke="var(--sk-navy)" stroke-width="4"/>
        <g id="why-muscle-magnitudes-finger-ring-tip" data-pivot="1106,566">
          <path d="M1107 555 L1054 553 Q1040 553 1040 564 Q1040 575 1054 576 L1105 577 Z" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="4"/>
          <path d="M1094 567 L1052 566 Q1040 566 1040 570 Q1040 576 1054 576 L1094 577 Z" fill="var(--sk-blue-deep)" stroke="var(--sk-navy)" stroke-width="2.5"/>
          <line x1="1080" y1="567" x2="1080" y2="575" stroke="var(--sk-pale-border)" stroke-width="2"/>
          <line x1="1068" y1="567" x2="1068" y2="575" stroke="var(--sk-pale-border)" stroke-width="2"/>
          <line x1="1056" y1="567" x2="1056" y2="574" stroke="var(--sk-pale-border)" stroke-width="2"/>
          <circle cx="1106" cy="566" r="9" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="3"/>
          <circle cx="1106" cy="566" r="3.5" fill="var(--sk-blue-band)"/>
        </g>
        <circle cx="1184" cy="578" r="10.5" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="3"/>
        <circle cx="1184" cy="578" r="4" fill="var(--sk-blue-band)"/>
      </g>
      <circle cx="1280" cy="596" r="12" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="3.5"/>
      <circle cx="1280" cy="596" r="4.5" fill="var(--sk-blue-band)"/>
    </g>

    <!-- Middle finger -->
    <g id="why-muscle-magnitudes-finger-middle" data-pivot="1278,542">
      <path d="M1284 527 L1180 489 Q1165 484 1160 499 Q1155 513 1169 519 L1272 557 Z" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="4"/>
      <path d="M1277 544 L1173 506 L1169 519 L1272 557 Z" fill="var(--sk-pale-strong)"/>
      <path d="M1284 527 L1180 489 Q1165 484 1160 499 Q1155 513 1169 519 L1272 557 Z" fill="none" stroke="var(--sk-navy)" stroke-width="4"/>
      <line x1="1256" y1="534" x2="1194" y2="511" stroke="var(--sk-blue-line)" stroke-width="2.5"/>
      <g id="why-muscle-magnitudes-finger-middle-mid" data-pivot="1174,504">
        <path d="M1178 491 L1092 463 Q1079 459 1075 472 Q1071 485 1084 489 L1170 517 Z" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="4"/>
        <path d="M1173 506 L1087 478 L1084 489 L1170 517 Z" fill="var(--sk-pale-strong)"/>
        <path d="M1178 491 L1092 463 Q1079 459 1075 472 Q1071 485 1084 489 L1170 517 Z" fill="none" stroke="var(--sk-navy)" stroke-width="4"/>
        <g id="why-muscle-magnitudes-finger-middle-tip" data-pivot="1088,476">
          <path d="M1091 464 L1030 449 Q1016 446 1013 458 Q1010 470 1024 473 L1085 488 Z" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="4"/>
          <path d="M1076 476 L1026 464 Q1013 461 1013 465 Q1011 471 1024 473 L1074 486 Z" fill="var(--sk-blue-deep)" stroke="var(--sk-navy)" stroke-width="2.5"/>
          <line x1="1062" y1="473" x2="1060" y2="482" stroke="var(--sk-pale-border)" stroke-width="2"/>
          <line x1="1048" y1="470" x2="1046" y2="478" stroke="var(--sk-pale-border)" stroke-width="2"/>
          <line x1="1034" y1="467" x2="1032" y2="474" stroke="var(--sk-pale-border)" stroke-width="2"/>
          <circle cx="1088" cy="476" r="9.5" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="3"/>
          <circle cx="1088" cy="476" r="3.5" fill="var(--sk-blue-band)"/>
        </g>
        <circle cx="1174" cy="504" r="11" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="3"/>
        <circle cx="1174" cy="504" r="4" fill="var(--sk-blue-band)"/>
      </g>
      <circle cx="1278" cy="542" r="12.5" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="3.5"/>
      <circle cx="1278" cy="542" r="4.5" fill="var(--sk-blue-band)"/>
    </g>

    <!-- Index finger (topmost) -->
    <g id="why-muscle-magnitudes-finger-index" data-pivot="1284,488">
      <path d="M1292 474 L1200 420 Q1187 412 1179 426 Q1171 439 1184 448 L1276 502 Z" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="4"/>
      <path d="M1283 490 L1191 436 L1184 448 L1276 502 Z" fill="var(--sk-pale-strong)"/>
      <path d="M1292 474 L1200 420 Q1187 412 1179 426 Q1171 439 1184 448 L1276 502 Z" fill="none" stroke="var(--sk-navy)" stroke-width="4"/>
      <line x1="1264" y1="476" x2="1210" y2="444" stroke="var(--sk-blue-line)" stroke-width="2.5"/>
      <g id="why-muscle-magnitudes-finger-index-mid" data-pivot="1192,434">
        <path d="M1199 422 L1122 380 Q1110 374 1104 386 Q1098 398 1110 404 L1185 446 Z" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="4"/>
        <path d="M1191 436 L1115 394 L1110 404 L1185 446 Z" fill="var(--sk-pale-strong)"/>
        <path d="M1199 422 L1122 380 Q1110 374 1104 386 Q1098 398 1110 404 L1185 446 Z" fill="none" stroke="var(--sk-navy)" stroke-width="4"/>
        <g id="why-muscle-magnitudes-finger-index-tip" data-pivot="1116,392">
          <path d="M1121 381 L1060 353 Q1048 348 1043 359 Q1038 370 1050 376 L1111 403 Z" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="4"/>
          <path d="M1104 390 L1054 368 Q1043 363 1043 367 Q1041 372 1050 376 L1100 399 Z" fill="var(--sk-blue-deep)" stroke="var(--sk-navy)" stroke-width="2.5"/>
          <line x1="1090" y1="384" x2="1086" y2="393" stroke="var(--sk-pale-border)" stroke-width="2"/>
          <line x1="1077" y1="378" x2="1073" y2="387" stroke="var(--sk-pale-border)" stroke-width="2"/>
          <line x1="1064" y1="372" x2="1060" y2="381" stroke="var(--sk-pale-border)" stroke-width="2"/>
          <circle cx="1116" cy="392" r="9.5" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="3"/>
          <circle cx="1116" cy="392" r="3.5" fill="var(--sk-blue-band)"/>
        </g>
        <circle cx="1192" cy="434" r="11" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="3"/>
        <circle cx="1192" cy="434" r="4" fill="var(--sk-blue-band)"/>
      </g>
      <circle cx="1284" cy="488" r="12.5" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="3.5"/>
      <circle cx="1284" cy="488" r="4.5" fill="var(--sk-blue-band)"/>
    </g>

    <!-- Thumb (lower opposable digit) -->
    <g id="why-muscle-magnitudes-finger-thumb" data-pivot="1350,740">
      <path d="M1344 724 L1256 758 Q1243 763 1248 779 Q1254 794 1268 789 L1356 756 Z" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="4"/>
      <path d="M1351 742 L1263 776 L1268 789 L1356 756 Z" fill="var(--sk-pale-strong)"/>
      <path d="M1344 724 L1256 758 Q1243 763 1248 779 Q1254 794 1268 789 L1356 756 Z" fill="none" stroke="var(--sk-navy)" stroke-width="4"/>
      <line x1="1328" y1="749" x2="1280" y2="767" stroke="var(--sk-blue-line)" stroke-width="2.5"/>
      <g id="why-muscle-magnitudes-finger-thumb-tip" data-pivot="1262,774">
        <path d="M1262 759 L1196 761 Q1182 762 1182 776 Q1182 790 1196 790 L1262 789 Z" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="4"/>
        <!-- Opposable rubber pad on upper face of thumb tip -->
        <path d="M1248 759 L1196 761 Q1182 762 1182 770 L1248 769 Z" fill="var(--sk-blue-deep)" stroke="var(--sk-navy)" stroke-width="2.5"/>
        <line x1="1232" y1="760" x2="1232" y2="769" stroke="var(--sk-pale-border)" stroke-width="2"/>
        <line x1="1218" y1="760" x2="1218" y2="769" stroke="var(--sk-pale-border)" stroke-width="2"/>
        <line x1="1204" y1="761" x2="1204" y2="769" stroke="var(--sk-pale-border)" stroke-width="2"/>
        <circle cx="1262" cy="774" r="11" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="3"/>
        <circle cx="1262" cy="774" r="4" fill="var(--sk-blue-band)"/>
      </g>
      <circle cx="1350" cy="740" r="13" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="3.5"/>
      <circle cx="1350" cy="740" r="4.5" fill="var(--sk-blue-band)"/>
    </g>

    <!-- OPEN-COVER PALM HOUSING -->
    <g id="why-muscle-magnitudes-palm">
      <!-- Outer palm casing silhouette -->
      <path d="M1284 468 L1536 520 Q1548 524 1548 542 L1548 724 Q1548 740 1532 744 L1386 756 Q1344 760 1326 732 L1280 672 Q1268 656 1268 634 L1268 492 Q1268 468 1284 468 Z" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="4.5"/>
      <!-- Lower subtle second tone -->
      <path d="M1274 656 L1326 732 Q1344 760 1386 756 L1532 744 Q1548 740 1548 724 L1548 696 L1274 656 Z" fill="var(--sk-pale-strong)"/>
      <path d="M1284 468 L1536 520 Q1548 524 1548 542 L1548 724 Q1548 740 1532 744 L1386 756 Q1344 760 1326 732 L1280 672 Q1268 656 1268 634 L1268 492 Q1268 468 1284 468 Z" fill="none" stroke="var(--sk-navy)" stroke-width="4.5"/>

      <!-- Recessed open-cover mechanical cavity -->
      <path d="M1308 492 L1516 534 Q1528 538 1528 552 L1528 712 Q1528 726 1514 730 L1342 714 Q1306 708 1304 672 L1300 512 Q1300 494 1308 492 Z" fill="var(--sk-blue-deep)" stroke="var(--sk-navy)" stroke-width="3.5"/>
      <!-- Inner chassis mounting plate -->
      <path d="M1316 504 L1514 544 L1514 714 L1344 700 Q1318 696 1316 668 Z" fill="var(--sk-pale-strong)" stroke="var(--sk-blue-line)" stroke-width="2"/>
      <!-- Cover latch & mounting screws around open rim -->
      <circle cx="1312" cy="482" r="3.5" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2"/>
      <circle cx="1418" cy="504" r="3.5" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2"/>
      <circle cx="1526" cy="526" r="3.5" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2"/>
      <circle cx="1536" cy="628" r="3.5" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2"/>
      <circle cx="1524" cy="735" r="3.5" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2"/>
      <circle cx="1412" cy="742" r="3.5" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2"/>

      <!-- INTERNAL MECHANISM: Motor, Gears, Pulleys, Tendon Cords -->
      <!-- Tendon cords from capstan drum over pulleys to fingers -->
      <g id="why-muscle-magnitudes-tendons">
        <path id="why-muscle-magnitudes-tendon-index" d="M1344 652 L1322 504 L1284 488" fill="none" stroke="var(--sk-accent)" stroke-width="3.5"/>
        <path id="why-muscle-magnitudes-tendon-middle" d="M1342 662 L1318 552 L1278 542" fill="none" stroke="var(--sk-navy)" stroke-width="3"/>
        <path id="why-muscle-magnitudes-tendon-ring" d="M1342 674 L1318 602 L1280 596" fill="none" stroke="var(--sk-navy)" stroke-width="3"/>
        <path id="why-muscle-magnitudes-tendon-pinky" d="M1346 686 L1322 652 L1290 648" fill="none" stroke="var(--sk-navy)" stroke-width="3"/>
        <path id="why-muscle-magnitudes-tendon-thumb" d="M1368 696 L1366 726 L1350 740" fill="none" stroke="var(--sk-accent)" stroke-width="3"/>
        <g id="why-muscle-magnitudes-tendon-markers"></g>
      </g>

      <!-- Guide pulleys -->
      <g id="why-muscle-magnitudes-pulleys">
        <g id="why-muscle-magnitudes-pulley-1">
          <circle cx="1322" cy="508" r="10" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2.5"/>
          <circle cx="1322" cy="508" r="3.5" fill="var(--sk-blue-band)"/>
        </g>
        <g id="why-muscle-magnitudes-pulley-2">
          <circle cx="1318" cy="554" r="10" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2.5"/>
          <circle cx="1318" cy="554" r="3.5" fill="var(--sk-blue-band)"/>
        </g>
        <g id="why-muscle-magnitudes-pulley-3">
          <circle cx="1318" cy="602" r="10" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2.5"/>
          <circle cx="1318" cy="602" r="3.5" fill="var(--sk-blue-band)"/>
        </g>
        <g id="why-muscle-magnitudes-pulley-4">
          <circle cx="1322" cy="652" r="10" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2.5"/>
          <circle cx="1322" cy="652" r="3.5" fill="var(--sk-blue-band)"/>
        </g>
        <g id="why-muscle-magnitudes-pulley-5">
          <circle cx="1366" cy="722" r="9.5" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2.5"/>
          <circle cx="1366" cy="722" r="3.5" fill="var(--sk-blue-band)"/>
        </g>
      </g>

      <!-- Meshed Gear 3: Tendon Capstan Drum Gear (center 1364, 672) -->
      <g id="why-muscle-magnitudes-gear-drum" data-pivot="1364,672">
        <polygon points="1411,672 1403,682 1407,690 1396,696 1397,705 1385,707 1382,715 1370,712 1364,719 1358,712 1346,715 1343,707 1331,705 1332,696 1321,690 1325,682 1317,672 1325,662 1321,654 1332,648 1331,639 1343,637 1346,629 1358,632 1364,625 1370,632 1382,629 1385,637 1397,639 1396,648 1407,654 1403,662" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="3"/>
        <circle cx="1364" cy="672" r="32" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="2.5"/>
        <circle cx="1364" cy="650" r="5" fill="var(--sk-pale-strong)" stroke="var(--sk-blue-line)" stroke-width="2"/>
        <circle cx="1386" cy="672" r="5" fill="var(--sk-pale-strong)" stroke="var(--sk-blue-line)" stroke-width="2"/>
        <circle cx="1364" cy="694" r="5" fill="var(--sk-pale-strong)" stroke="var(--sk-blue-line)" stroke-width="2"/>
        <circle cx="1342" cy="672" r="5" fill="var(--sk-pale-strong)" stroke="var(--sk-blue-line)" stroke-width="2"/>
        <!-- Spool hub & orange rotation index -->
        <circle cx="1364" cy="672" r="14" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="3"/>
        <line x1="1364" y1="672" x2="1364" y2="646" stroke="var(--sk-accent)" stroke-width="3.5"/>
        <circle cx="1364" cy="672" r="5" fill="var(--sk-navy)"/>
      </g>

      <!-- Meshed Gear 2: Intermediate Reduction Gear (center 1368, 594) -->
      <g id="why-muscle-magnitudes-gear-mid" data-pivot="1368,594">
        <polygon points="1407,594 1400,602 1403,610 1393,614 1393,623 1382,623 1378,632 1368,628 1358,632 1354,623 1343,623 1343,614 1333,610 1336,602 1329,594 1336,586 1333,578 1343,574 1343,565 1354,565 1358,556 1368,560 1378,556 1382,565 1393,565 1393,574 1403,578 1400,586" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="3"/>
        <circle cx="1368" cy="594" r="24" fill="var(--sk-card)" stroke="var(--sk-blue-line)" stroke-width="2.5"/>
        <circle cx="1368" cy="579" r="4" fill="var(--sk-pale-strong)" stroke="var(--sk-blue-line)" stroke-width="1.8"/>
        <circle cx="1381" cy="602" r="4" fill="var(--sk-pale-strong)" stroke="var(--sk-blue-line)" stroke-width="1.8"/>
        <circle cx="1355" cy="602" r="4" fill="var(--sk-pale-strong)" stroke="var(--sk-blue-line)" stroke-width="1.8"/>
        <circle cx="1368" cy="594" r="8" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="2.5"/>
      </g>

      <!-- Meshed Gear 1: Motor Drive Pinion (center 1418, 622) -->
      <g id="why-muscle-magnitudes-gear-drive" data-pivot="1418,622">
        <polygon points="1444,622 1437,628 1439,636 1430,638 1427,646 1418,643 1409,646 1406,638 1397,636 1399,628 1392,622 1399,616 1397,608 1406,606 1409,598 1418,601 1427,598 1430,606 1439,608 1437,616" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="3"/>
        <circle cx="1418" cy="622" r="11" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2.5"/>
        <circle cx="1418" cy="622" r="4" fill="var(--sk-navy)"/>
      </g>

      <!-- DC Drive Motor inside palm cavity -->
      <g id="why-muscle-magnitudes-motor">
        <!-- Drive shaft -->
        <rect x="1426" y="617" width="20" height="10" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="2.5"/>
        <!-- Front flange -->
        <rect x="1444" y="592" width="10" height="60" rx="3" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="3"/>
        <!-- Motor cylindrical body -->
        <rect x="1454" y="588" width="56" height="68" rx="6" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="3.5"/>
        <rect x="1454" y="628" width="56" height="28" rx="4" fill="var(--sk-blue-band)"/>
        <rect x="1454" y="588" width="56" height="68" rx="6" fill="none" stroke="var(--sk-navy)" stroke-width="3.5"/>
        <!-- Cooling fins -->
        <line x1="1462" y1="600" x2="1502" y2="600" stroke="var(--sk-pale)" stroke-width="2.5"/>
        <line x1="1462" y1="611" x2="1502" y2="611" stroke="var(--sk-pale)" stroke-width="2.5"/>
        <line x1="1462" y1="622" x2="1502" y2="622" stroke="var(--sk-pale)" stroke-width="2.5"/>
        <line x1="1462" y1="633" x2="1502" y2="633" stroke="var(--sk-pale-border)" stroke-width="2.5"/>
        <line x1="1462" y1="644" x2="1502" y2="644" stroke="var(--sk-pale-border)" stroke-width="2.5"/>
        <!-- End cap & power leads -->
        <rect x="1510" y="598" width="9" height="48" rx="3" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="2.5"/>
        <path d="M1519 612 H1534" fill="none" stroke="var(--sk-accent)" stroke-width="3"/>
        <path d="M1519 632 H1534" fill="none" stroke="var(--sk-navy)" stroke-width="3"/>
      </g>

      <!-- Structural knuckle bridge bar -->
      <rect x="1272" y="476" width="24" height="186" rx="10" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="3.5"/>
      <circle cx="1284" cy="488" r="7" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2.5"/>
      <circle cx="1282" cy="542" r="7" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2.5"/>
      <circle cx="1282" cy="596" r="7" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2.5"/>
      <circle cx="1286" cy="648" r="6.5" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2.5"/>
    </g>

    <!-- WRIST RING WITH BOLTS -->
    <g id="why-muscle-magnitudes-wrist">
      <!-- Outer wrist coupling collar -->
      <rect x="1540" y="528" width="48" height="214" rx="10" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="4.5"/>
      <!-- Inner machined flange bands -->
      <rect x="1548" y="534" width="32" height="202" rx="5" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="3"/>
      <line x1="1548" y1="670" x2="1580" y2="670" stroke="var(--sk-blue-line)" stroke-width="2.5"/>
      <!-- 6 machined hex bolts with center pins -->
      <circle cx="1564" cy="554" r="7.5" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2.5"/>
      <circle cx="1564" cy="554" r="2.5" fill="var(--sk-navy)"/>
      <circle cx="1564" cy="586" r="7.5" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2.5"/>
      <circle cx="1564" cy="586" r="2.5" fill="var(--sk-navy)"/>
      <circle cx="1564" cy="618" r="7.5" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2.5"/>
      <circle cx="1564" cy="618" r="2.5" fill="var(--sk-navy)"/>
      <circle cx="1564" cy="650" r="7.5" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2.5"/>
      <circle cx="1564" cy="650" r="2.5" fill="var(--sk-navy)"/>
      <circle cx="1564" cy="682" r="7.5" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2.5"/>
      <circle cx="1564" cy="682" r="2.5" fill="var(--sk-navy)"/>
      <circle cx="1564" cy="714" r="7.5" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2.5"/>
      <circle cx="1564" cy="714" r="2.5" fill="var(--sk-navy)"/>
    </g>

    <!-- FOREARM SOCKET (entering from right edge x = 1920) -->
    <g id="why-muscle-magnitudes-socket">
      <!-- Main forearm socket shell -->
      <path d="M1924 494 L1604 526 Q1584 528 1584 548 L1584 722 Q1584 742 1604 744 L1924 778 Z" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="4.5"/>
      <!-- Lower flat contour tone -->
      <path d="M1584 686 L1924 708 L1924 778 L1604 744 Q1584 742 1584 722 Z" fill="var(--sk-pale-strong)"/>
      <path d="M1924 494 L1604 526 Q1584 528 1584 548 L1584 722 Q1584 742 1604 744 L1924 778 Z" fill="none" stroke="var(--sk-navy)" stroke-width="4.5"/>

      <!-- Structural panel seams and ventilation slots -->
      <path d="M1616 558 L1916 534" fill="none" stroke="var(--sk-pale-border)" stroke-width="2.5"/>
      <path d="M1616 710 L1916 734" fill="none" stroke="var(--sk-pale-border)" stroke-width="2.5"/>
      <!-- Cooling vents near upper-right forearm -->
      <rect x="1802" y="576" width="76" height="12" rx="6" fill="var(--sk-blue-deep)" stroke="var(--sk-navy)" stroke-width="2.5"/>
      <rect x="1802" y="600" width="76" height="12" rx="6" fill="var(--sk-blue-deep)" stroke="var(--sk-navy)" stroke-width="2.5"/>
      <rect x="1802" y="624" width="76" height="12" rx="6" fill="var(--sk-blue-deep)" stroke="var(--sk-navy)" stroke-width="2.5"/>
      <rect x="1802" y="648" width="76" height="12" rx="6" fill="var(--sk-blue-deep)" stroke="var(--sk-navy)" stroke-width="2.5"/>
      <!-- Fastener rivets -->
      <circle cx="1612" cy="544" r="4" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2"/>
      <circle cx="1612" cy="726" r="4" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2"/>
      <circle cx="1896" cy="518" r="4" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2"/>
      <circle cx="1896" cy="752" r="4" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2"/>
    </g>

    <!-- TWO SURFACE ELECTRODES ON STRAP AT THE SOCKET -->
    <g id="why-muscle-magnitudes-electrodes">
      <!-- Elastic cuff strap wrapped around socket -->
      <path d="M1688 516 L1754 510 L1754 762 L1688 754 Z" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="4"/>
      <line x1="1698" y1="518" x2="1698" y2="752" stroke="var(--sk-pale-border)" stroke-width="2" stroke-dasharray="6 6"/>
      <line x1="1744" y1="514" x2="1744" y2="758" stroke="var(--sk-pale-border)" stroke-width="2" stroke-dasharray="6 6"/>
      <!-- Top strap buckle -->
      <rect x="1696" y="502" width="50" height="20" rx="5" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="3"/>
      <line x1="1721" y1="504" x2="1721" y2="520" stroke="var(--sk-navy)" stroke-width="3"/>

      <!-- Upper surface electrode -->
      <g id="why-muscle-magnitudes-electrode-1">
        <circle cx="1721" cy="596" r="24" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="3.5"/>
        <circle cx="1721" cy="596" r="14" fill="var(--sk-pale-strong)" stroke="var(--sk-blue-line)" stroke-width="2.5"/>
        <circle id="why-muscle-magnitudes-elec-dot-1" cx="1721" cy="596" r="6" fill="var(--sk-accent)" stroke="var(--sk-navy)" stroke-width="2"/>
      </g>

      <!-- Lower surface electrode -->
      <g id="why-muscle-magnitudes-electrode-2">
        <circle cx="1721" cy="686" r="24" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="3.5"/>
        <circle cx="1721" cy="686" r="14" fill="var(--sk-pale-strong)" stroke="var(--sk-blue-line)" stroke-width="2.5"/>
        <circle id="why-muscle-magnitudes-elec-dot-2" cx="1721" cy="686" r="6" fill="var(--sk-accent)" stroke="var(--sk-navy)" stroke-width="2"/>
      </g>

      <!-- Lead wires from both electrodes to Y-junction block -->
      <path d="M1721 620 V662" fill="none" stroke="var(--sk-navy)" stroke-width="4"/>
      <path d="M1721 710 V754" fill="none" stroke="var(--sk-navy)" stroke-width="4.5"/>
      <!-- Y-junction strain-relief block at bottom of strap -->
      <rect x="1707" y="748" width="28" height="24" rx="6" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="3.5"/>
      <circle cx="1721" cy="760" r="4" fill="var(--sk-blue-band)"/>
    </g>

  </g>
</svg>`;
