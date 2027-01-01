const ART = `
<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 236 1920 628" width="1920" height="628">
  <defs>
    <pattern id="relative-peak-definition-tnut-grid" width="56" height="56" patternUnits="userSpaceOnUse">
      <circle cx="14" cy="14" r="2.2" fill="var(--sk-pale-border)"/>
      <circle cx="42" cy="14" r="2.2" fill="var(--sk-pale-border)"/>
      <circle cx="28" cy="42" r="2.2" fill="var(--sk-pale-border)"/>
    </pattern>
    <pattern id="relative-peak-definition-tnut-grid-b" width="56" height="56" patternUnits="userSpaceOnUse">
      <circle cx="14" cy="14" r="2.2" fill="var(--sk-pale-border)"/>
      <circle cx="42" cy="14" r="2.2" fill="var(--sk-pale-border)"/>
      <circle cx="28" cy="42" r="2.2" fill="var(--sk-pale-border)"/>
    </pattern>
  </defs>
  <g transform="translate(96 85) scale(0.9)">

  <!-- Subtle full-width horizon/floor line grounding the whole slide -->
  <line x1="0" y1="660" x2="1920" y2="660" stroke="var(--sk-pale-border)" stroke-width="3" stroke-linecap="round"/>

  <!-- Static climbing wall structure -->
  <g id="relative-peak-definition-wall-structure">
    <!-- Single soft flat ellipse ground shadow under the wall -->
    <ellipse cx="960" cy="677" rx="346" ry="5" fill="var(--sk-pale-border)"/>

    <!-- Floor steel gusset brackets anchoring the side columns -->
    <polygon points="656,612 634,660 656,660" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="3.5" stroke-linejoin="round"/>
    <circle cx="649" cy="650" r="2.5" fill="var(--sk-navy)"/>
    <polygon points="1264,612 1286,660 1264,660" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="3.5" stroke-linejoin="round"/>
    <circle cx="1271" cy="650" r="2.5" fill="var(--sk-navy)"/>

    <!-- Left wall panel (Peak lane) -->
    <rect x="676" y="250" width="236" height="410" fill="var(--sk-pale)"/>
    <rect x="676" y="250" width="236" height="410" fill="url(#relative-peak-definition-tnut-grid)"/>
    <!-- Modular plywood panel seams -->
    <line x1="676" y1="380" x2="912" y2="380" stroke="var(--sk-pale-border)" stroke-width="2.5"/>
    <line x1="676" y1="520" x2="912" y2="520" stroke="var(--sk-pale-border)" stroke-width="2.5"/>
    <line x1="794" y1="250" x2="794" y2="660" stroke="var(--sk-pale-border)" stroke-width="2" stroke-dasharray="10 10"/>

    <!-- Right wall panel (RMS lane, second flat tone) -->
    <rect x="1008" y="250" width="236" height="410" fill="var(--sk-pale-strong)"/>
    <rect x="1008" y="250" width="236" height="410" fill="url(#relative-peak-definition-tnut-grid-b)"/>
    <line x1="1008" y1="380" x2="1244" y2="380" stroke="var(--sk-pale-border)" stroke-width="2.5"/>
    <line x1="1008" y1="520" x2="1244" y2="520" stroke="var(--sk-pale-border)" stroke-width="2.5"/>
    <line x1="1126" y1="250" x2="1126" y2="660" stroke="var(--sk-pale-border)" stroke-width="2" stroke-dasharray="10 10"/>

    <!-- Subtle climbing holds placed away from ropes, segment column, and ruler -->
    <!-- Left panel, climber side -->
    <path d="M694 300 C694 292 712 292 714 300 C715 308 708 313 700 311 C694 309 694 305 694 300 Z" fill="var(--sk-card)" stroke="var(--sk-blue-line)" stroke-width="2.5" stroke-linejoin="round"/>
    <circle cx="704" cy="302" r="2.2" fill="var(--sk-pale-border)"/>
    <path d="M718 352 C719 344 736 344 740 354 C741 362 732 368 722 364 C717 362 717 357 718 352 Z" fill="var(--sk-card)" stroke="var(--sk-blue-line)" stroke-width="2.5" stroke-linejoin="round"/>
    <circle cx="728" cy="355" r="2.2" fill="var(--sk-pale-border)"/>
    <path d="M688 400 C692 394 708 396 710 404 C710 411 698 415 691 411 C686 408 686 403 688 400 Z" fill="var(--sk-card)" stroke="var(--sk-blue-line)" stroke-width="2.5" stroke-linejoin="round"/>
    <circle cx="699" cy="404" r="2.2" fill="var(--sk-pale-border)"/>
    <path d="M722 464 C724 456 742 456 744 466 C744 475 732 478 725 474 C721 471 721 467 722 464 Z" fill="var(--sk-card)" stroke="var(--sk-blue-line)" stroke-width="2.5" stroke-linejoin="round"/>
    <circle cx="733" cy="466" r="2.2" fill="var(--sk-pale-border)"/>
    <path d="M691 522 C694 514 711 516 713 526 C712 534 700 537 693 532 C689 529 689 526 691 522 Z" fill="var(--sk-card)" stroke="var(--sk-blue-line)" stroke-width="2.5" stroke-linejoin="round"/>
    <circle cx="702" cy="525" r="2.2" fill="var(--sk-pale-border)"/>
    <path d="M718 576 C722 569 740 572 742 580 C741 588 728 591 721 587 C717 584 716 580 718 576 Z" fill="var(--sk-card)" stroke="var(--sk-blue-line)" stroke-width="2.5" stroke-linejoin="round"/>
    <circle cx="730" cy="580" r="2.2" fill="var(--sk-pale-border)"/>
    <path d="M690 623 C695 616 712 618 712 627 C711 634 699 637 692 633 C688 630 688 626 690 623 Z" fill="var(--sk-card)" stroke="var(--sk-blue-line)" stroke-width="2.5" stroke-linejoin="round"/>
    <circle cx="701" cy="626" r="2.2" fill="var(--sk-pale-border)"/>
    <!-- Left panel, outer right of segment stack -->
    <path d="M862 356 C866 348 884 350 886 360 C886 368 874 371 866 367 C861 364 860 360 862 356 Z" fill="var(--sk-card)" stroke="var(--sk-pale-border)" stroke-width="2.5" stroke-linejoin="round"/>
    <circle cx="874" cy="360" r="2.2" fill="var(--sk-pale-border)"/>
    <path d="M849 476 C853 469 871 471 873 480 C873 487 861 491 853 487 C848 484 847 480 849 476 Z" fill="var(--sk-card)" stroke="var(--sk-pale-border)" stroke-width="2.5" stroke-linejoin="round"/>
    <circle cx="861" cy="480" r="2.2" fill="var(--sk-pale-border)"/>
    <path d="M868 588 C871 582 889 583 891 592 C890 600 878 603 871 598 C867 595 866 592 868 588 Z" fill="var(--sk-card)" stroke="var(--sk-pale-border)" stroke-width="2.5" stroke-linejoin="round"/>
    <circle cx="879" cy="592" r="2.2" fill="var(--sk-pale-border)"/>

    <!-- Right panel holds -->
    <path d="M1176 340 C1180 332 1198 334 1200 344 C1199 352 1187 355 1179 350 C1175 347 1174 344 1176 340 Z" fill="var(--sk-card)" stroke="var(--sk-blue-line)" stroke-width="2.5" stroke-linejoin="round"/>
    <circle cx="1188" cy="343" r="2.2" fill="var(--sk-pale-border)"/>
    <path d="M1140 408 C1144 401 1162 403 1164 412 C1163 420 1150 423 1143 418 C1138 415 1138 412 1140 408 Z" fill="var(--sk-card)" stroke="var(--sk-blue-line)" stroke-width="2.5" stroke-linejoin="round"/>
    <circle cx="1152" cy="412" r="2.2" fill="var(--sk-pale-border)"/>
    <path d="M1192 462 C1196 455 1214 457 1216 466 C1215 474 1202 477 1195 472 C1190 469 1190 466 1192 462 Z" fill="var(--sk-card)" stroke="var(--sk-blue-line)" stroke-width="2.5" stroke-linejoin="round"/>
    <circle cx="1204" cy="466" r="2.2" fill="var(--sk-pale-border)"/>
    <path d="M1132 518 C1136 511 1153 513 1155 522 C1154 530 1141 533 1135 528 C1130 525 1130 522 1132 518 Z" fill="var(--sk-card)" stroke="var(--sk-blue-line)" stroke-width="2.5" stroke-linejoin="round"/>
    <circle cx="1143" cy="522" r="2.2" fill="var(--sk-pale-border)"/>
    <path d="M1190 568 C1194 561 1212 563 1214 572 C1213 580 1200 583 1193 578 C1188 575 1188 572 1190 568 Z" fill="var(--sk-card)" stroke="var(--sk-blue-line)" stroke-width="2.5" stroke-linejoin="round"/>
    <circle cx="1202" cy="572" r="2.2" fill="var(--sk-pale-border)"/>
    <path d="M1146 620 C1150 613 1168 615 1170 624 C1169 632 1156 635 1149 630 C1144 627 1144 624 1146 620 Z" fill="var(--sk-card)" stroke="var(--sk-blue-line)" stroke-width="2.5" stroke-linejoin="round"/>
    <circle cx="1158" cy="624" r="2.2" fill="var(--sk-pale-border)"/>

    <!-- Left and right structural steel side beams with bolts -->
    <rect x="656" y="250" width="20" height="410" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="4" stroke-linejoin="round"/>
    <circle cx="666" cy="278" r="3" fill="var(--sk-pale-strong)"/>
    <circle cx="666" cy="368" r="3" fill="var(--sk-pale-strong)"/>
    <circle cx="666" cy="458" r="3" fill="var(--sk-pale-strong)"/>
    <circle cx="666" cy="548" r="3" fill="var(--sk-pale-strong)"/>
    <circle cx="666" cy="634" r="3" fill="var(--sk-pale-strong)"/>

    <rect x="1244" y="250" width="20" height="410" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="4" stroke-linejoin="round"/>
    <circle cx="1254" cy="278" r="3" fill="var(--sk-pale-strong)"/>
    <circle cx="1254" cy="368" r="3" fill="var(--sk-pale-strong)"/>
    <circle cx="1254" cy="458" r="3" fill="var(--sk-pale-strong)"/>
    <circle cx="1254" cy="548" r="3" fill="var(--sk-pale-strong)"/>
    <circle cx="1254" cy="634" r="3" fill="var(--sk-pale-strong)"/>

    <!-- Central tall vertical 0–6 ruler rail -->
    <rect x="912" y="250" width="96" height="426" rx="6" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="4" stroke-linejoin="round"/>
    <!-- Zero baseline guide ticks at both ruler shoulders -->
    <line x1="676" y1="660" x2="912" y2="660" stroke="var(--sk-navy)" stroke-width="4"/>
    <line x1="1008" y1="660" x2="1244" y2="660" stroke="var(--sk-navy)" stroke-width="4"/>

    <!-- Top steel coping cap beam -->
    <rect x="644" y="240" width="632" height="12" rx="5" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="4" stroke-linejoin="round"/>
    <circle cx="666" cy="246" r="2.2" fill="var(--sk-pale-strong)"/>
    <circle cx="1254" cy="246" r="2.2" fill="var(--sk-pale-strong)"/>

    <!-- Base apron crash mat left and right of ruler strip -->
    <rect x="632" y="660" width="280" height="16" rx="5" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="4" stroke-linejoin="round"/>
    <rect x="1008" y="660" width="280" height="16" rx="5" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="4" stroke-linejoin="round"/>
    <!-- Small ledge bracket where the RMS-long comparison rope segments rest -->
    <rect x="798" y="652" width="36" height="8" rx="3" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="2.5"/>

    <!-- Ground bolted belay anchor plates and D-rings -->
    <g transform="translate(762, 660)">
      <rect x="-18" y="-12" width="36" height="14" rx="4" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="3"/>
      <circle cx="-11" cy="-5" r="2.2" fill="var(--sk-navy)"/>
      <circle cx="11" cy="-5" r="2.2" fill="var(--sk-navy)"/>
      <circle cx="0" cy="-6" r="6" fill="var(--sk-accent-soft)" stroke="var(--sk-navy)" stroke-width="2.8"/>
    </g>
    <g transform="translate(1092, 660)">
      <rect x="-18" y="-12" width="36" height="14" rx="4" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="3"/>
      <circle cx="-11" cy="-5" r="2.2" fill="var(--sk-navy)"/>
      <circle cx="11" cy="-5" r="2.2" fill="var(--sk-navy)"/>
      <circle cx="0" cy="-6" r="6" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="2.8"/>
    </g>
  </g>

  <!-- Data-driven ruler ticks and labels (0, 2, 4, 6 + minor notches at 1, 3, 5) built in setup -->
  <g id="relative-peak-definition-ruler-ticks"></g>

  <!-- Stacked RMS-long rope segments laid beside the Peak rope, built in setup -->
  <g id="relative-peak-definition-rms-segments"></g>

  <!-- Header plaques bolted neatly to the top of the wall -->
  <g id="relative-peak-definition-header-plaques" transform="translate(0 -75)">
    <rect x="769" y="244" width="118" height="46" rx="10" fill="var(--sk-card)" stroke="var(--sk-accent)" stroke-width="3.5"/>
    <text x="828" y="280" text-anchor="middle" font-family="inherit" font-weight="650" font-size="45" fill="var(--sk-navy)">Peak</text>

    <rect x="899" y="244" width="122" height="46" rx="10" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="3.5"/>
    <text x="960" y="280" text-anchor="middle" font-family="inherit" font-weight="650" font-size="45" fill="var(--sk-navy)">m/s²</text>

    <rect x="1033" y="244" width="118" height="46" rx="10" fill="var(--sk-card)" stroke="var(--sk-blue-mid)" stroke-width="3.5"/>
    <text x="1092" y="280" text-anchor="middle" font-family="inherit" font-weight="650" font-size="45" fill="var(--sk-navy)">RMS</text>
  </g>

  <!-- Moving horizontal tracking guides linking rope tops to the center ruler -->
  <g id="relative-peak-definition-peak-guide" transform="translate(0, 436)">
    <line x1="762" y1="0" x2="900" y2="0" stroke="var(--sk-accent)" stroke-width="3.5" stroke-dasharray="8 7" stroke-linecap="round"/>
    <polygon points="898,-11 915,0 898,11" fill="var(--sk-accent)" stroke="var(--sk-navy)" stroke-width="2.5" stroke-linejoin="round"/>
  </g>
  <g id="relative-peak-definition-rms-guide" transform="translate(0, 604)">
    <line x1="1092" y1="0" x2="1020" y2="0" stroke="var(--sk-blue-mid)" stroke-width="3.5" stroke-dasharray="8 7" stroke-linecap="round"/>
    <polygon points="1022,-11 1005,0 1022,11" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="2.5" stroke-linejoin="round"/>
  </g>

  <!-- True-length vertical ropes down to the ground anchor rings (rest: Peak=4 -> y=436, RMS=1 -> y=604) -->
  <line id="relative-peak-definition-peak-rope-casing" x1="762" y1="436" x2="762" y2="660" stroke="var(--sk-navy)" stroke-width="16" stroke-linecap="round"/>
  <line id="relative-peak-definition-peak-rope" x1="762" y1="436" x2="762" y2="660" stroke="var(--sk-accent)" stroke-width="9" stroke-linecap="round"/>
  <line id="relative-peak-definition-peak-rope-weave" x1="762" y1="436" x2="762" y2="660" stroke="var(--sk-accent-soft)" stroke-width="2.5" stroke-dasharray="6 10" stroke-linecap="round"/>

  <line id="relative-peak-definition-rms-rope-casing" x1="1092" y1="604" x2="1092" y2="660" stroke="var(--sk-navy)" stroke-width="16" stroke-linecap="round"/>
  <line id="relative-peak-definition-rms-rope" x1="1092" y1="604" x2="1092" y2="660" stroke="var(--sk-blue-mid)" stroke-width="9" stroke-linecap="round"/>
  <line id="relative-peak-definition-rms-rope-weave" x1="1092" y1="604" x2="1092" y2="660" stroke="var(--sk-pale-strong)" stroke-width="2.5" stroke-dasharray="6 10" stroke-linecap="round"/>

  <!-- Orange Peak climber; origin (0,0) is exact harness tie-in knot at (762, mapY(peak)) -->
  <g id="relative-peak-definition-peak-climber" transform="translate(762, 436)">
    <!-- Back leg & shoe -->
    <path d="M-36 4 L-50 20 L-46 37" fill="none" stroke="var(--sk-navy)" stroke-width="12" stroke-linecap="round" stroke-linejoin="round"/>
    <path d="M-36 4 L-50 20 L-46 37" fill="none" stroke="var(--sk-blue-band)" stroke-width="6.5" stroke-linecap="round" stroke-linejoin="round"/>
    <path d="M-54 38 C-54 33 -42 33 -37 38 C-37 42 -50 43 -54 38 Z" fill="var(--sk-navy)" stroke="var(--sk-navy)" stroke-width="2" stroke-linejoin="round"/>
    <path d="M-43 35 L-38 38" stroke="var(--sk-accent)" stroke-width="2.5" stroke-linecap="round"/>

    <!-- Front leg & shoe -->
    <path d="M-24 6 L-12 18 L-18 32" fill="none" stroke="var(--sk-navy)" stroke-width="12" stroke-linecap="round" stroke-linejoin="round"/>
    <path d="M-24 6 L-12 18 L-18 32" fill="none" stroke="var(--sk-blue-band)" stroke-width="6.5" stroke-linecap="round" stroke-linejoin="round"/>
    <path d="M-24 33 C-24 28 -12 28 -8 33 C-8 37 -20 38 -24 33 Z" fill="var(--sk-navy)" stroke="var(--sk-navy)" stroke-width="2" stroke-linejoin="round"/>
    <path d="M-13 30 L-9 33" stroke="var(--sk-accent)" stroke-width="2.5" stroke-linecap="round"/>

    <!-- Left arm reaching up to hold -->
    <path d="M-39 -22 L-54 -22 L-56 -38" fill="none" stroke="var(--sk-navy)" stroke-width="10" stroke-linecap="round" stroke-linejoin="round"/>
    <path d="M-39 -22 L-54 -22 L-56 -38" fill="none" stroke="var(--sk-accent)" stroke-width="5" stroke-linecap="round" stroke-linejoin="round"/>
    <circle cx="-56" cy="-39" r="4.5" fill="#f2f6fb" stroke="var(--sk-navy)" stroke-width="2.5"/>

    <!-- Chalk bag behind hip -->
    <rect x="-50" y="0" width="11" height="13" rx="3" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2.5"/>
    <line x1="-50" y1="3" x2="-39" y2="3" stroke="var(--sk-pale-border)" stroke-width="2"/>

    <!-- Torso / orange climbing jersey -->
    <path d="M-40 2 L-38 -25 C-37 -29 -23 -29 -22 -24 L-19 2 Z" fill="var(--sk-accent)" stroke="var(--sk-navy)" stroke-width="3.5" stroke-linejoin="round"/>
    <line x1="-36" y1="-15" x2="-22" y2="-15" stroke="var(--sk-accent-soft)" stroke-width="3" stroke-linecap="round"/>

    <!-- Harness belt & tie-in tether -->
    <rect x="-41" y="-1" width="23" height="7" rx="3" fill="var(--sk-navy)"/>
    <line x1="-20" y1="2" x2="-2" y2="0" stroke="var(--sk-accent)" stroke-width="4" stroke-linecap="round"/>

    <!-- Right arm reaching forward to rope carabiner -->
    <path d="M-21 -21 L-8 -12 L-2 -3" fill="none" stroke="var(--sk-navy)" stroke-width="10" stroke-linecap="round" stroke-linejoin="round"/>
    <path d="M-21 -21 L-8 -12 L-2 -3" fill="none" stroke="var(--sk-accent)" stroke-width="5" stroke-linecap="round" stroke-linejoin="round"/>
    <circle cx="-2" cy="-2" r="4.5" fill="#f2f6fb" stroke="var(--sk-navy)" stroke-width="2.5"/>

    <!-- Head, hair tuft, and orange climbing helmet -->
    <circle cx="-30" cy="-38" r="10.5" fill="#f2f6fb" stroke="var(--sk-navy)" stroke-width="3"/>
    <path d="M-40 -36 C-43 -32 -41 -29 -37 -31" fill="var(--sk-navy)" stroke="var(--sk-navy)" stroke-width="2" stroke-linecap="round"/>
    <circle cx="-25" cy="-38" r="1.8" fill="var(--sk-navy)"/>
    <path d="M-41 -41 C-41 -55 -19 -55 -19 -41 Z" fill="var(--sk-accent)" stroke="var(--sk-navy)" stroke-width="3" stroke-linejoin="round"/>
    <path d="M-36 -43 C-35 -49 -25 -49 -24 -43" fill="none" stroke="var(--sk-accent-soft)" stroke-width="2.5" stroke-linecap="round"/>
    <line x1="-35" y1="-41" x2="-31" y2="-30" stroke="var(--sk-navy)" stroke-width="1.8"/>

    <!-- Carabiner & figure-8 tie-in knot right at exact (0, 0) -->
    <circle cx="0" cy="0" r="8" fill="var(--sk-accent-soft)" stroke="var(--sk-navy)" stroke-width="3"/>
    <circle cx="0" cy="0" r="3" fill="var(--sk-accent)"/>
  </g>

  <!-- Blue RMS climber; origin (0,0) is exact harness tie-in knot at (1092, mapY(rms)) -->
  <g id="relative-peak-definition-rms-climber" transform="translate(1092, 604)">
    <!-- Back leg & shoe -->
    <path d="M36 4 L50 20 L46 37" fill="none" stroke="var(--sk-navy)" stroke-width="12" stroke-linecap="round" stroke-linejoin="round"/>
    <path d="M36 4 L50 20 L46 37" fill="none" stroke="var(--sk-blue-deep)" stroke-width="6.5" stroke-linecap="round" stroke-linejoin="round"/>
    <path d="M54 38 C54 33 42 33 37 38 C37 42 50 43 54 38 Z" fill="var(--sk-navy)" stroke="var(--sk-navy)" stroke-width="2" stroke-linejoin="round"/>
    <path d="M43 35 L38 38" stroke="var(--sk-blue-mid)" stroke-width="2.5" stroke-linecap="round"/>

    <!-- Front leg & shoe -->
    <path d="M24 6 L12 18 L18 32" fill="none" stroke="var(--sk-navy)" stroke-width="12" stroke-linecap="round" stroke-linejoin="round"/>
    <path d="M24 6 L12 18 L18 32" fill="none" stroke="var(--sk-blue-deep)" stroke-width="6.5" stroke-linecap="round" stroke-linejoin="round"/>
    <path d="M24 33 C24 28 12 28 8 33 C8 37 20 38 24 33 Z" fill="var(--sk-navy)" stroke="var(--sk-navy)" stroke-width="2" stroke-linejoin="round"/>
    <path d="M13 30 L9 33" stroke="var(--sk-blue-mid)" stroke-width="2.5" stroke-linecap="round"/>

    <!-- Right arm reaching up to hold -->
    <path d="M39 -22 L54 -22 L56 -38" fill="none" stroke="var(--sk-navy)" stroke-width="10" stroke-linecap="round" stroke-linejoin="round"/>
    <path d="M39 -22 L54 -22 L56 -38" fill="none" stroke="var(--sk-blue-mid)" stroke-width="5" stroke-linecap="round" stroke-linejoin="round"/>
    <circle cx="56" cy="-39" r="4.5" fill="#f2f6fb" stroke="var(--sk-navy)" stroke-width="2.5"/>

    <!-- Chalk bag behind hip -->
    <rect x="39" y="0" width="11" height="13" rx="3" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2.5"/>
    <line x1="39" y1="3" x2="50" y2="3" stroke="var(--sk-pale-border)" stroke-width="2"/>

    <!-- Torso / blue climbing jersey -->
    <path d="M40 2 L38 -25 C37 -29 23 -29 22 -24 L19 2 Z" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="3.5" stroke-linejoin="round"/>
    <line x1="36" y1="-15" x2="22" y2="-15" stroke="var(--sk-pale-strong)" stroke-width="3" stroke-linecap="round"/>

    <!-- Harness belt & tie-in tether -->
    <rect x="18" y="-1" width="23" height="7" rx="3" fill="var(--sk-navy)"/>
    <line x1="20" y1="2" x2="2" y2="0" stroke="var(--sk-blue-mid)" stroke-width="4" stroke-linecap="round"/>

    <!-- Left arm reaching forward to rope carabiner -->
    <path d="M21 -21 L8 -12 L2 -3" fill="none" stroke="var(--sk-navy)" stroke-width="10" stroke-linecap="round" stroke-linejoin="round"/>
    <path d="M21 -21 L8 -12 L2 -3" fill="none" stroke="var(--sk-blue-mid)" stroke-width="5" stroke-linecap="round" stroke-linejoin="round"/>
    <circle cx="2" cy="-2" r="4.5" fill="#f2f6fb" stroke="var(--sk-navy)" stroke-width="2.5"/>

    <!-- Head, ponytail hair, and blue climbing helmet -->
    <path d="M39 -36 C47 -37 50 -31 46 -25 C43 -22 39 -26 38 -32 Z" fill="var(--sk-navy)" stroke="var(--sk-navy)" stroke-width="2" stroke-linejoin="round"/>
    <circle cx="30" cy="-38" r="10.5" fill="#f2f6fb" stroke="var(--sk-navy)" stroke-width="3"/>
    <circle cx="25" cy="-38" r="1.8" fill="var(--sk-navy)"/>
    <path d="M41 -41 C41 -55 19 -55 19 -41 Z" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="3" stroke-linejoin="round"/>
    <path d="M36 -43 C35 -49 25 -49 24 -43" fill="none" stroke="var(--sk-pale-strong)" stroke-width="2.5" stroke-linecap="round"/>
    <line x1="35" y1="-41" x2="31" y2="-30" stroke="var(--sk-navy)" stroke-width="1.8"/>

    <!-- Carabiner & figure-8 tie-in knot right at exact (0, 0) -->
    <circle cx="0" cy="0" r="8" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="3"/>
    <circle cx="0" cy="0" r="3" fill="var(--sk-blue-mid)"/>
  </g>

  <!-- Left fraction: 4 / 1 = 4 -->
  <g id="relative-peak-definition-eq-left">
    <rect id="relative-peak-definition-eq-left-halo" x="226" y="446" width="298" height="204" rx="22" fill="var(--sk-card)" stroke="var(--sk-pale-border)" stroke-width="3" opacity="0"/>
    <rect id="relative-peak-definition-eq-left-num-pill" x="250" y="458" width="72" height="74" rx="16" fill="var(--sk-accent-soft)" stroke="var(--sk-accent)" stroke-width="3.5"/>
    <text id="relative-peak-definition-eq-left-num" x="286" y="520" text-anchor="middle" font-family="inherit" font-weight="650" font-size="68" fill="var(--sk-navy)">4</text>
    <line x1="240" y1="548" x2="332" y2="548" stroke="var(--sk-navy)" stroke-width="6" stroke-linecap="round"/>
    <rect id="relative-peak-definition-eq-left-den-pill" x="250" y="564" width="72" height="74" rx="16" fill="var(--sk-pale-strong)" stroke="var(--sk-blue-mid)" stroke-width="3.5"/>
    <text id="relative-peak-definition-eq-left-den" x="286" y="626" text-anchor="middle" font-family="inherit" font-weight="650" font-size="68" fill="var(--sk-navy)">1</text>
    <text x="370" y="572" text-anchor="middle" font-family="inherit" font-weight="650" font-size="68" fill="var(--sk-navy)">=</text>
    <circle id="relative-peak-definition-eq-left-res-ring" cx="458" cy="548" r="52" fill="var(--sk-card)" stroke="var(--sk-blue-line)" stroke-width="4"/>
    <text id="relative-peak-definition-eq-left-res" x="458" y="578" text-anchor="middle" font-family="inherit" font-weight="650" font-size="84" fill="var(--sk-navy)">4</text>
  </g>

  <!-- Right fraction: 6 / 3 = 2 -->
  <g id="relative-peak-definition-eq-right">
    <rect id="relative-peak-definition-eq-right-halo" x="1282" y="446" width="282" height="204" rx="22" fill="var(--sk-card)" stroke="var(--sk-pale-border)" stroke-width="3" opacity="0"/>
    <rect id="relative-peak-definition-eq-right-num-pill" x="1306" y="458" width="72" height="74" rx="16" fill="var(--sk-accent-soft)" stroke="var(--sk-accent)" stroke-width="3.5"/>
    <text id="relative-peak-definition-eq-right-num" x="1342" y="520" text-anchor="middle" font-family="inherit" font-weight="650" font-size="68" fill="var(--sk-navy)">6</text>
    <line x1="1296" y1="548" x2="1388" y2="548" stroke="var(--sk-navy)" stroke-width="6" stroke-linecap="round"/>
    <rect id="relative-peak-definition-eq-right-den-pill" x="1306" y="564" width="72" height="74" rx="16" fill="var(--sk-pale-strong)" stroke="var(--sk-blue-mid)" stroke-width="3.5"/>
    <text id="relative-peak-definition-eq-right-den" x="1342" y="626" text-anchor="middle" font-family="inherit" font-weight="650" font-size="68" fill="var(--sk-navy)">3</text>
    <text x="1424" y="572" text-anchor="middle" font-family="inherit" font-weight="650" font-size="68" fill="var(--sk-navy)">=</text>
    <circle id="relative-peak-definition-eq-right-res-ring" cx="1500" cy="548" r="50" fill="var(--sk-card)" stroke="var(--sk-blue-line)" stroke-width="4"/>
    <text id="relative-peak-definition-eq-right-res" x="1500" y="578" text-anchor="middle" font-family="inherit" font-weight="650" font-size="84" fill="var(--sk-navy)">2</text>
  </g>

  <!-- Ratio pointer dial (0 to 4; rotates downward from 4 at -60 deg to 2 at -30 deg) -->
  <g id="relative-peak-definition-ratio-dial">
    <!-- Pedestal bolted to ground line y=660 -->
    <polygon points="1592,622 1624,622 1632,660 1584,660" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="4" stroke-linejoin="round"/>
    <circle cx="1595" cy="650" r="2.5" fill="var(--sk-pale-strong)"/>
    <circle cx="1621" cy="650" r="2.5" fill="var(--sk-pale-strong)"/>

    <!-- Quadrant dial face and guide arc -->
    <path d="M1608 622 L1728 622 A120 120 0 0 0 1668 518 Z" fill="var(--sk-pale)" stroke="var(--sk-pale-border)" stroke-width="3" stroke-linejoin="round"/>
    <path d="M1608 622 m88 0 A88 88 0 0 0 1652 546" fill="none" stroke="var(--sk-pale-border)" stroke-width="2" stroke-dasharray="5 6"/>
    <path d="M1728 622 A120 120 0 0 0 1668 518" fill="none" stroke="var(--sk-navy)" stroke-width="5" stroke-linecap="round"/>

    <!-- Dial ticks (0, 2, 4 labeled at 40 px; minor notches at 1 and 3) -->
    <line x1="1716" y1="622" x2="1738" y2="622" stroke="var(--sk-navy)" stroke-width="4" stroke-linecap="round"/>
    <line x1="1716" y1="593" x2="1730" y2="589" stroke="var(--sk-blue-line)" stroke-width="3" stroke-linecap="round"/>
    <line x1="1702" y1="568" x2="1721" y2="557" stroke="var(--sk-navy)" stroke-width="4" stroke-linecap="round"/>
    <line x1="1687" y1="543" x2="1697" y2="533" stroke="var(--sk-blue-line)" stroke-width="3" stroke-linecap="round"/>
    <line x1="1662" y1="529" x2="1673" y2="509" stroke="var(--sk-navy)" stroke-width="4" stroke-linecap="round"/>

    <text x="1768" y="636" text-anchor="middle" font-family="inherit" font-weight="650" font-size="45" fill="var(--sk-navy)">0</text>
    <text x="1750" y="556" text-anchor="middle" font-family="inherit" font-weight="650" font-size="45" fill="var(--sk-navy)">2</text>
    <text x="1688" y="497" text-anchor="middle" font-family="inherit" font-weight="650" font-size="45" fill="var(--sk-navy)">4</text>

    <!-- Downward sweep hint shown during Step 3 -->
    <g id="relative-peak-definition-dial-sweep" opacity="0">
      <path d="M1644 560 A72 72 0 0 1 1670 586" fill="none" stroke="var(--sk-accent)" stroke-width="4" stroke-dasharray="6 5" stroke-linecap="round"/>
      <polygon points="1672,590 1661,583 1672,577" fill="var(--sk-accent)" stroke="var(--sk-accent)" stroke-width="1.5" stroke-linejoin="round"/>
    </g>

    <!-- Moving pointer needle (rest: pointing straight at 4 = -60 deg) -->
    <g id="relative-peak-definition-ratio-pointer" transform="translate(1608, 622) rotate(-60)">
      <polygon points="-22,-6 82,-3 82,3 -22,6" fill="var(--sk-navy)" stroke="var(--sk-navy)" stroke-width="2" stroke-linejoin="round"/>
      <polygon id="relative-peak-definition-ratio-pointer-tip" points="80,-5 116,0 80,5" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="2.5" stroke-linejoin="round"/>
      <circle cx="-22" cy="0" r="8" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="2.5"/>
    </g>

    <!-- Fixed pivot cap bolt drawn above the needle base -->
    <circle cx="1608" cy="622" r="16" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="4"/>
    <circle cx="1608" cy="622" r="6" fill="var(--sk-navy)"/>
  </g>

  <!-- Animated value tokens traveling from the ropes into the fractions, built in setup -->
  <g id="relative-peak-definition-flow-layer"></g>
  </g>
</svg>
`;
