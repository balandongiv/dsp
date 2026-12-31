JavaScript
FILE: scene.svg.js
const ART = `<svg viewBox="0 236 1920 628" width="1920" height="628" xmlns="http://www.w3.org/2000/svg">
  <defs>
    <clipPath id="why-waveform-length-window-clip">
      <rect x="562" y="438" width="376" height="120" rx="4"/>
    </clipPath>
    <clipPath id="why-waveform-length-paper-clip">
      <rect x="1364" y="574" width="358" height="96" rx="2"/>
    </clipPath>
  </defs>

  <!-- 1. Room floor, baseboard, and ground shadows -->
  <g id="why-waveform-length-room-bg">
    <line x1="0" y1="816" x2="1920" y2="816" stroke="var(--sk-pale-border)" stroke-width="2.5"/>
    <line x1="0" y1="826" x2="1920" y2="826" stroke="var(--sk-pale-border)" stroke-width="1.5"/>
    <line x1="0" y1="848" x2="1920" y2="848" stroke="var(--sk-blue-line)" stroke-width="2.5"/>
    <ellipse cx="610" cy="846" rx="580" ry="12" fill="var(--sk-pale-strong)"/>
    <ellipse cx="1565" cy="847" rx="320" ry="11" fill="var(--sk-pale-strong)"/>
  </g>

  <!-- 2. Night window with moon, stars, and drifting cloud -->
  <g id="why-waveform-length-window">
    <rect x="546" y="422" width="408" height="152" rx="10" fill="var(--sk-card)" stroke="var(--sk-blue-line)" stroke-width="4" stroke-linejoin="round"/>
    <rect x="562" y="438" width="376" height="120" rx="4" fill="var(--sk-blue-deep)" stroke="var(--sk-navy)" stroke-width="3"/>
    <g clip-path="url(#why-waveform-length-window-clip)">
      <path d="M562 518 L938 518 L938 558 L562 558 Z" fill="var(--sk-blue-band)"/>
      <g id="why-waveform-length-moon">
        <path d="M848 452 A23 23 0 1 0 874 484 A18 18 0 1 1 848 452 Z" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="2" stroke-linejoin="round"/>
      </g>
      <circle cx="622" cy="462" r="3" fill="var(--sk-pale)"/>
      <circle cx="708" cy="454" r="2.5" fill="var(--sk-pale)"/>
      <circle cx="776" cy="474" r="3" fill="var(--sk-pale)"/>
      <circle cx="654" cy="492" r="2" fill="var(--sk-pale-border)"/>
      <g id="why-waveform-length-cloud">
        <path d="M578 506 C586 494 606 492 618 498 C628 488 652 488 662 500 C674 498 686 504 686 512 L572 512 C572 508 574 506 578 506 Z" fill="var(--sk-pale-border)"/>
        <path d="M792 514 C800 504 818 504 826 510 C836 502 856 504 862 514 L788 514 Z" fill="var(--sk-pale-border)"/>
      </g>
    </g>
    <!-- Window mullions and frame details -->
    <line x1="750" y1="438" x2="750" y2="558" stroke="var(--sk-navy)" stroke-width="4"/>
    <line x1="750" y1="438" x2="750" y2="558" stroke="var(--sk-card)" stroke-width="2"/>
    <line x1="562" y1="498" x2="938" y2="498" stroke="var(--sk-navy)" stroke-width="3"/>
    <rect x="534" y="568" width="432" height="12" rx="4" fill="var(--sk-pale)" stroke="var(--sk-blue-line)" stroke-width="3.5" stroke-linejoin="round"/>
    <!-- Subtle side curtains -->
    <path d="M550 426 L584 426 C576 468 574 514 580 568 L548 568 Z" fill="var(--sk-pale)" stroke="var(--sk-blue-line)" stroke-width="3" stroke-linejoin="round"/>
    <line x1="562" y1="432" x2="560" y2="562" stroke="var(--sk-pale-border)" stroke-width="2"/>
    <path d="M950 426 L916 426 C924 468 926 514 920 568 L952 568 Z" fill="var(--sk-pale)" stroke="var(--sk-blue-line)" stroke-width="3" stroke-linejoin="round"/>
    <line x1="938" y1="432" x2="940" y2="562" stroke="var(--sk-pale-border)" stroke-width="2"/>
  </g>

  <!-- 3. Bed headboard and back frame -->
  <g id="why-waveform-length-bed-frame-back">
    <!-- Left headboard post & finial -->
    <rect x="34" y="484" width="24" height="356" rx="8" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="4" stroke-linejoin="round"/>
    <circle cx="46" cy="482" r="14" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="4"/>
    <rect x="30" y="834" width="32" height="10" rx="4" fill="var(--sk-navy)"/>
    <!-- Headboard top rail & vertical slats -->
    <path d="M58 504 L188 494 L188 520 L58 530 Z" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="4" stroke-linejoin="round"/>
    <rect x="82" y="526" width="16" height="118" rx="4" fill="var(--sk-pale-strong)" stroke="var(--sk-blue-line)" stroke-width="3"/>
    <rect x="116" y="522" width="16" height="122" rx="4" fill="var(--sk-pale-strong)" stroke="var(--sk-blue-line)" stroke-width="3"/>
    <rect x="150" y="518" width="16" height="126" rx="4" fill="var(--sk-pale-strong)" stroke="var(--sk-blue-line)" stroke-width="3"/>
    <!-- Inner headboard post -->
    <rect x="174" y="492" width="20" height="296" rx="6" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="3.5"/>
    <circle cx="184" cy="490" r="10" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="3.5"/>
    <!-- Side bed rail & bolts -->
    <rect x="58" y="726" width="772" height="32" rx="6" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="4" stroke-linejoin="round"/>
    <line x1="64" y1="742" x2="824" y2="742" stroke="var(--sk-pale-border)" stroke-width="2.5"/>
    <circle cx="74" cy="742" r="4" fill="var(--sk-navy)"/>
    <circle cx="808" cy="742" r="4" fill="var(--sk-navy)"/>
    <!-- Mid support leg -->
    <rect x="440" y="758" width="20" height="82" rx="4" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="3.5"/>
    <rect x="436" y="834" width="28" height="9" rx="3" fill="var(--sk-navy)"/>
  </g>

  <!-- 4. Mattress and fitted sheet -->
  <g id="why-waveform-length-mattress">
    <path d="M58 638 L1132 638 C1148 638 1156 648 1156 664 L1156 716 C1156 726 1146 732 1132 732 L58 732 Z" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="4" stroke-linejoin="round"/>
    <path d="M58 696 L1156 696 L1156 716 C1156 726 1146 732 1132 732 L58 732 Z" fill="var(--sk-pale)" stroke="var(--sk-blue-line)" stroke-width="2.5"/>
    <line x1="64" y1="686" x2="1148" y2="686" stroke="var(--sk-pale-border)" stroke-width="2" stroke-dasharray="10 8"/>
    <line x1="210" y1="698" x2="210" y2="728" stroke="var(--sk-pale-border)" stroke-width="2"/>
    <line x1="390" y1="698" x2="390" y2="728" stroke="var(--sk-pale-border)" stroke-width="2"/>
    <line x1="570" y1="698" x2="570" y2="728" stroke="var(--sk-pale-border)" stroke-width="2"/>
    <line x1="750" y1="698" x2="750" y2="728" stroke="var(--sk-pale-border)" stroke-width="2"/>
  </g>

  <!-- 5. Pillows -->
  <g id="why-waveform-length-pillow">
    <!-- Under pillow -->
    <path d="M84 570 C84 544 136 534 218 538 C292 542 356 560 362 590 C366 612 346 638 308 642 L106 642 C88 640 82 612 84 570 Z" fill="var(--sk-pale-strong)" stroke="var(--sk-blue-line)" stroke-width="3.5" stroke-linejoin="round"/>
    <!-- Main pillow -->
    <path d="M104 546 C110 516 172 504 252 512 C320 518 370 544 374 576 C378 606 346 634 294 636 L126 636 C100 634 96 590 104 546 Z" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="4" stroke-linejoin="round"/>
    <!-- Pillow flange seam and head-weight creases -->
    <path d="M122 542 C164 522 254 520 330 540" fill="none" stroke="var(--sk-pale-border)" stroke-width="2.5" stroke-linecap="round"/>
    <path d="M152 604 C178 614 210 618 240 614" fill="none" stroke="var(--sk-pale-border)" stroke-width="2.5" stroke-linecap="round"/>
    <path d="M312 588 C332 596 348 604 358 614" fill="none" stroke="var(--sk-pale-border)" stroke-width="2.5" stroke-linecap="round"/>
  </g>

  <!-- 6. Sleeper back arm -->
  <g id="why-waveform-length-back-arm">
    <path d="M342 560 C358 534 398 524 438 532 L428 566 L346 576 Z" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="3.5" stroke-linejoin="round"/>
  </g>

  <!-- 7. Sleeper head (gently settles with breathing) -->
  <g id="why-waveform-length-sleeper-head">
    <!-- Neck -->
    <path d="M316 572 L374 562 L386 614 L322 618 Z" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="3.5" stroke-linejoin="round"/>
    <!-- Head silhouette -->
    <path d="M196 558 C196 516 232 492 276 496 C318 500 344 532 340 572 C336 606 306 626 268 624 C226 622 196 594 196 558 Z" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="4" stroke-linejoin="round"/>
    <!-- Hair mass & locks -->
    <path d="M194 564 C188 534 202 504 236 492 C266 482 308 490 326 514 C308 508 282 512 262 524 C244 534 236 554 238 576 C224 584 204 580 194 564 Z" fill="var(--sk-navy)" stroke="var(--sk-navy)" stroke-width="3" stroke-linejoin="round"/>
    <path d="M242 504 C264 498 288 500 306 508" fill="none" stroke="var(--sk-blue-line)" stroke-width="2.5" stroke-linecap="round"/>
    <!-- Ear -->
    <path d="M248 564 C236 562 232 576 240 586 C246 594 256 590 258 580" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="3" stroke-linecap="round" stroke-linejoin="round"/>
    <path d="M244 572 C242 576 246 582 250 580" fill="none" stroke="var(--sk-blue-line)" stroke-width="2" stroke-linecap="round"/>
    <!-- Sleeping face features -->
    <path d="M286 554 C294 560 304 560 312 554" fill="none" stroke="var(--sk-navy)" stroke-width="3" stroke-linecap="round"/>
    <path d="M282 542 C292 538 304 538 312 542" fill="none" stroke="var(--sk-navy)" stroke-width="2.5" stroke-linecap="round"/>
    <path d="M318 552 C328 562 332 570 324 576 C318 580 312 578 308 576" fill="none" stroke="var(--sk-navy)" stroke-width="3" stroke-linecap="round" stroke-linejoin="round"/>
    <path d="M294 592 C302 596 312 596 318 591" fill="none" stroke="var(--sk-navy)" stroke-width="2.5" stroke-linecap="round"/>
  </g>

  <!-- 8. Sleeper chest under shirt (MAIN ANIMATED HERO: rises & falls evenly) -->
  <g id="why-waveform-length-sleeper-chest">
    <!-- Upper torso silhouette -->
    <path id="why-waveform-length-chest-shape" d="M342 562 C376 520 456 496 552 500 C642 504 714 532 764 564 L758 672 C682 686 446 686 346 664 Z" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="4.5" stroke-linejoin="round"/>
    <!-- Shirt underside tone along side of ribcage -->
    <path d="M352 628 C448 648 662 648 756 632 L754 670 C678 684 448 684 348 662 Z" fill="var(--sk-pale-strong)"/>
    <!-- Shirt collar & neckline -->
    <path d="M348 560 C366 576 382 596 386 620 C368 622 350 612 342 596 Z" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="3.5" stroke-linejoin="round"/>
    <path d="M378 584 C396 572 414 566 434 564" fill="none" stroke="var(--sk-blue-line)" stroke-width="2.5" stroke-linecap="round"/>
    <!-- Shirt placket & buttons -->
    <path d="M388 594 C458 590 568 590 660 598" fill="none" stroke="var(--sk-pale-border)" stroke-width="2.5" stroke-linecap="round"/>
    <circle cx="424" cy="592" r="4" fill="var(--sk-card)" stroke="var(--sk-blue-line)" stroke-width="2"/>
    <circle cx="476" cy="591" r="4" fill="var(--sk-card)" stroke="var(--sk-blue-line)" stroke-width="2"/>
    <circle cx="596" cy="594" r="4" fill="var(--sk-card)" stroke="var(--sk-blue-line)" stroke-width="2"/>
    <!-- Shirt chest fabric folds -->
    <path d="M412 536 C452 528 492 528 526 534" fill="none" stroke="var(--sk-pale-border)" stroke-width="2.5" stroke-linecap="round"/>
    <path d="M582 534 C622 540 664 550 698 564" fill="none" stroke="var(--sk-pale-border)" stroke-width="2.5" stroke-linecap="round"/>
    <!-- Lower rib hem / tucked edge revealing electrode placement area -->
    <path d="M598 616 C644 612 696 616 742 628 L738 668 C684 676 636 676 594 668 Z" fill="var(--sk-card)" stroke="var(--sk-blue-line)" stroke-width="2.5" stroke-linejoin="round"/>
    <path d="M594 616 C640 610 696 614 744 626" fill="none" stroke="var(--sk-navy)" stroke-width="3" stroke-linecap="round"/>

    <!-- 9. Respiratory belt around chest (stretches as chest rises) -->
    <g id="why-waveform-length-chest-belt">
      <path d="M510 500 C532 500 554 502 574 506 C586 558 584 622 572 678 C550 680 526 680 506 678 C518 622 520 558 510 500 Z" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="3.5" stroke-linejoin="round"/>
      <!-- Ribbed elastic tension marks -->
      <line x1="518" y1="522" x2="572" y2="524" stroke="var(--sk-pale-border)" stroke-width="2"/>
      <line x1="522" y1="544" x2="576" y2="546" stroke="var(--sk-pale-border)" stroke-width="2"/>
      <line x1="524" y1="566" x2="578" y2="568" stroke="var(--sk-pale-border)" stroke-width="2"/>
      <line x1="522" y1="628" x2="576" y2="630" stroke="var(--sk-pale-border)" stroke-width="2"/>
      <line x1="518" y1="652" x2="572" y2="654" stroke="var(--sk-pale-border)" stroke-width="2"/>
      <!-- Belt clasp / strain buckle -->
      <rect x="514" y="578" width="68" height="36" rx="7" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="3.5" stroke-linejoin="round"/>
      <rect x="524" y="586" width="48" height="20" rx="4" fill="var(--sk-pale)" stroke="var(--sk-blue-line)" stroke-width="2"/>
      <line x1="548" y1="586" x2="548" y2="606" stroke="var(--sk-navy)" stroke-width="2.5"/>
      <circle cx="534" cy="596" r="2.5" fill="var(--sk-navy)"/>
      <circle cx="562" cy="596" r="2.5" fill="var(--sk-navy)"/>
    </g>

    <!-- 10. Surface electrode pair at lower ribs (moves with chest) -->
    <g id="why-waveform-length-electrodes">
      <!-- Electrode 1 (left) -->
      <circle cx="640" cy="642" r="18" fill="var(--sk-accent-soft)" stroke="var(--sk-accent)" stroke-width="3.5"/>
      <circle cx="640" cy="642" r="6" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2.5"/>
      <rect x="644" y="638" width="12" height="8" rx="3" fill="var(--sk-accent)" stroke="var(--sk-navy)" stroke-width="2"/>
      <!-- Electrode 2 (right) -->
      <circle cx="694" cy="648" r="18" fill="var(--sk-accent-soft)" stroke="var(--sk-accent)" stroke-width="3.5"/>
      <circle cx="694" cy="648" r="6" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2.5"/>
      <rect x="698" y="644" width="12" height="8" rx="3" fill="var(--sk-accent)" stroke="var(--sk-navy)" stroke-width="2"/>
      <!-- Small paired lead joiner & medical tape strip -->
      <path d="M656 642 C674 642 686 656 718 656" fill="none" stroke="var(--sk-accent)" stroke-width="3" stroke-linecap="round"/>
      <path d="M710 648 L724 654" fill="none" stroke="var(--sk-accent)" stroke-width="3" stroke-linecap="round"/>
      <rect x="714" y="646" width="18" height="16" rx="3" fill="var(--sk-pale-strong)" stroke="var(--sk-blue-line)" stroke-width="2"/>
    </g>
  </g>

  <!-- 11. Sleeper front arm resting comfortably at side -->
  <g id="why-waveform-length-front-arm">
    <!-- Upper sleeve -->
    <path d="M358 602 C384 592 426 600 458 622 L442 666 C402 662 368 648 352 628 Z" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="4" stroke-linejoin="round"/>
    <path d="M446 624 L434 664" fill="none" stroke="var(--sk-blue-line)" stroke-width="3" stroke-linecap="round"/>
    <!-- Forearm & hand resting on mattress -->
    <path d="M446 630 C486 642 532 652 574 656 C590 658 604 668 598 680 C592 690 572 692 552 688 C510 682 464 674 434 664 Z" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="3.5" stroke-linejoin="round"/>
    <!-- Relaxed fingers -->
    <path d="M578 666 L596 668 M576 674 L594 676 M572 682 L588 684" fill="none" stroke="var(--sk-navy)" stroke-width="2.5" stroke-linecap="round"/>
  </g>

  <!-- 12. Folded blanket over lower body and legs -->
  <g id="why-waveform-length-blanket">
    <!-- Main blanket body over slightly turned legs -->
    <path d="M746 562 C822 550 932 558 1034 584 C1094 598 1138 622 1152 654 L1152 726 L712 726 C704 662 716 594 746 562 Z" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="4.5" stroke-linejoin="round"/>
    <!-- Second tone on side overhang -->
    <path d="M716 664 C832 656 998 660 1152 672 L1152 726 L712 726 Z" fill="var(--sk-blue-band)"/>
    <!-- Subtle leg contour & blanket folds -->
    <path d="M812 586 C892 584 978 598 1060 624" fill="none" stroke="var(--sk-navy)" stroke-width="3" stroke-linecap="round"/>
    <path d="M838 628 C916 626 1004 634 1094 652" fill="none" stroke="var(--sk-pale-border)" stroke-width="2.5" stroke-linecap="round"/>
    <path d="M792 676 C806 692 806 710 798 724" fill="none" stroke="var(--sk-navy)" stroke-width="2.5" stroke-linecap="round"/>
    <path d="M968 674 C980 692 982 710 976 724" fill="none" stroke="var(--sk-navy)" stroke-width="2.5" stroke-linecap="round"/>
    <!-- Folded top cuff of blanket -->
    <path d="M736 558 C762 554 790 554 814 560 C796 606 792 664 796 726 L712 726 C706 662 714 596 736 558 Z" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="4" stroke-linejoin="round"/>
    <path d="M754 562 C740 606 736 662 740 722" fill="none" stroke="var(--sk-blue-line)" stroke-width="2.5" stroke-dasharray="8 6"/>
  </g>

  <!-- 13. Foot-end bed frame -->
  <g id="why-waveform-length-bed-frame-front">
    <!-- Left foot-end post -->
    <rect x="818" y="646" width="24" height="194" rx="8" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="4" stroke-linejoin="round"/>
    <circle cx="830" cy="644" r="12" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="4"/>
    <rect x="814" y="834" width="32" height="10" rx="4" fill="var(--sk-navy)"/>
    <!-- Right foot-end post -->
    <rect x="1156" y="646" width="24" height="194" rx="8" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="4" stroke-linejoin="round"/>
    <circle cx="1168" cy="644" r="12" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="4"/>
    <rect x="1152" y="834" width="32" height="10" rx="4" fill="var(--sk-navy)"/>
    <!-- Top and bottom foot-end crossbars -->
    <rect x="842" y="662" width="314" height="22" rx="4" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="4" stroke-linejoin="round"/>
    <rect x="842" y="796" width="314" height="22" rx="4" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="4" stroke-linejoin="round"/>
    <!-- Vertical foot slats behind name board -->
    <rect x="876" y="684" width="16" height="112" fill="var(--sk-pale)" stroke="var(--sk-blue-line)" stroke-width="3"/>
    <rect x="936" y="684" width="16" height="112" fill="var(--sk-pale)" stroke="var(--sk-blue-line)" stroke-width="3"/>
    <rect x="1046" y="684" width="16" height="112" fill="var(--sk-pale)" stroke="var(--sk-blue-line)" stroke-width="3"/>
    <rect x="1106" y="684" width="16" height="112" fill="var(--sk-pale)" stroke="var(--sk-blue-line)" stroke-width="3"/>
    <!-- Frame bolts -->
    <circle cx="830" cy="673" r="3.5" fill="var(--sk-navy)"/>
    <circle cx="1168" cy="673" r="3.5" fill="var(--sk-navy)"/>
    <circle cx="830" cy="807" r="3.5" fill="var(--sk-navy)"/>
    <circle cx="1168" cy="807" r="3.5" fill="var(--sk-navy)"/>
  </g>

  <!-- 14. Bed's name board ("10 sleepers") -->
  <g id="why-waveform-length-name-board">
    <!-- Top hanging clips -->
    <rect x="896" y="712" width="18" height="18" rx="4" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="3"/>
    <rect x="1086" y="712" width="18" height="18" rx="4" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="3"/>
    <!-- White board plate -->
    <rect x="858" y="724" width="284" height="72" rx="10" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="4" stroke-linejoin="round"/>
    <rect x="868" y="732" width="264" height="56" rx="6" fill="none" stroke="var(--sk-pale-border)" stroke-width="2"/>
    <text x="1000" y="774" text-anchor="middle" font-family="inherit" font-weight="650" font-size="40" fill="var(--sk-navy)">10 sleepers</text>
  </g>

  <!-- 15. Electrode cable to bedside recorder (dynamically follows rib movement) -->
  <g id="why-waveform-length-cable">
    <path id="why-waveform-length-cable-outer" d="M730 656 C860 668 970 706 1120 698 C1190 694 1222 652 1252 634" fill="none" stroke="var(--sk-navy)" stroke-width="9" stroke-linecap="round"/>
    <path id="why-waveform-length-cable-inner" d="M730 656 C860 668 970 706 1120 698 C1190 694 1222 652 1252 634" fill="none" stroke="var(--sk-accent)" stroke-width="4" stroke-linecap="round"/>
    <!-- Subtle signal pulse dot travelling along cable in Step 2+ -->
    <circle id="why-waveform-length-cable-pulse" cx="980" cy="698" r="6" fill="var(--sk-accent)" stroke="var(--sk-card)" stroke-width="2.5" opacity="0"/>
  </g>

  <!-- 16. Bedside lamp on right side of trolley -->
  <g id="why-waveform-length-lamp">
    <!-- Lamp clamp on trolley top -->
    <rect x="1836" y="680" width="38" height="22" rx="4" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="3.5" stroke-linejoin="round"/>
    <line x1="1874" y1="692" x2="1888" y2="692" stroke="var(--sk-navy)" stroke-width="3.5" stroke-linecap="round"/>
    <circle cx="1890" cy="692" r="4" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="2.5"/>
    <!-- Lower & upper articulated arms -->
    <line x1="1856" y1="680" x2="1886" y2="578" stroke="var(--sk-navy)" stroke-width="10" stroke-linecap="round"/>
    <line x1="1856" y1="680" x2="1886" y2="578" stroke="var(--sk-pale)" stroke-width="4" stroke-linecap="round"/>
    <line x1="1886" y1="578" x2="1852" y2="500" stroke="var(--sk-navy)" stroke-width="9" stroke-linecap="round"/>
    <line x1="1886" y1="578" x2="1852" y2="500" stroke="var(--sk-pale)" stroke-width="3.5" stroke-linecap="round"/>
    <!-- Elbow hinge -->
    <circle cx="1886" cy="578" r="10" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="3.5"/>
    <circle cx="1886" cy="578" r="3.5" fill="var(--sk-navy)"/>
    <!-- Lamp shade & bulb -->
    <path d="M1840 480 L1868 480 L1874 498 L1834 498 Z" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="3.5" stroke-linejoin="round"/>
    <path d="M1830 498 L1878 498 L1902 536 L1818 536 Z" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="4" stroke-linejoin="round"/>
    <ellipse cx="1860" cy="536" rx="42" ry="7" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="3"/>
    <path d="M1848 536 A12 10 0 0 0 1872 536 Z" fill="var(--sk-card)" stroke="var(--sk-blue-line)" stroke-width="2"/>
  </g>

  <!-- 17. Trolley wheels (casters) -->
  <g id="why-waveform-length-trolley-wheels">
    <!-- Left caster -->
    <rect x="1280" y="814" width="28" height="10" rx="2" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="3"/>
    <path d="M1288 824 L1284 838 L1304 838 L1300 824 Z" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="3" stroke-linejoin="round"/>
    <circle cx="1294" cy="836" r="13" fill="var(--sk-navy)"/>
    <circle cx="1294" cy="836" r="5" fill="var(--sk-pale)"/>
    <!-- Right caster -->
    <rect x="1822" y="814" width="28" height="10" rx="2" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="3"/>
    <path d="M1830 824 L1826 838 L1846 838 L1842 824 Z" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="3" stroke-linejoin="round"/>
    <circle cx="1836" cy="836" r="13" fill="var(--sk-navy)"/>
    <circle cx="1836" cy="836" r="5" fill="var(--sk-pale)"/>
    <!-- Brake tab on right wheel -->
    <path d="M1846 828 L1860 832" fill="none" stroke="var(--sk-navy)" stroke-width="3.5" stroke-linecap="round"/>
  </g>

  <!-- 18. Bedside trolley frame, drawer, and lower shelf -->
  <g id="why-waveform-length-trolley-body">
    <!-- Side tubular legs -->
    <rect x="1260" y="700" width="18" height="116" rx="4" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="3.5"/>
    <rect x="1852" y="700" width="18" height="116" rx="4" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="3.5"/>
    <!-- Trolley cabinet / drawer housing -->
    <rect x="1278" y="704" width="574" height="72" rx="4" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="4" stroke-linejoin="round"/>
    <!-- Front drawer face -->
    <rect x="1294" y="714" width="542" height="52" rx="5" fill="var(--sk-card)" stroke="var(--sk-blue-line)" stroke-width="3" stroke-linejoin="round"/>
    <!-- Drawer handle on left side (clear of tag) -->
    <rect x="1314" y="734" width="46" height="12" rx="6" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="3"/>
    <!-- Drawer lock cylinder on right side -->
    <circle cx="1810" cy="740" r="7" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="2.5"/>
    <line x1="1810" y1="737" x2="1810" y2="743" stroke="var(--sk-navy)" stroke-width="2"/>
    <!-- Lower shelf -->
    <rect x="1278" y="800" width="574" height="14" rx="3" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="3.5" stroke-linejoin="round"/>
    <!-- Spare paper roll on lower shelf (left side) -->
    <rect x="1302" y="782" width="58" height="18" rx="4" fill="var(--sk-card)" stroke="var(--sk-blue-line)" stroke-width="2.5"/>
    <ellipse cx="1302" cy="791" rx="5" ry="9" fill="var(--sk-pale-strong)" stroke="var(--sk-blue-line)" stroke-width="2"/>
    <!-- Top tray surface with lip -->
    <rect x="1244" y="692" width="644" height="16" rx="5" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="4" stroke-linejoin="round"/>
    <!-- Push handle on left of trolley -->
    <path d="M1244 700 L1226 700 C1220 700 1218 706 1218 712 L1218 730" fill="none" stroke="var(--sk-navy)" stroke-width="4.5" stroke-linecap="round" stroke-linejoin="round"/>
  </g>

  <!-- 19. Plain tag on trolley ("R above 0.6") -->
  <g id="why-waveform-length-trolley-tag">
    <!-- Tag string/clip loop -->
    <path d="M1530 708 L1530 732" fill="none" stroke="var(--sk-navy)" stroke-width="3" stroke-linecap="round"/>
    <rect x="1384" y="726" width="292" height="68" rx="10" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="3.5" stroke-linejoin="round"/>
    <circle cx="1402" cy="760" r="5" fill="var(--sk-pale-strong)" stroke="var(--sk-blue-line)" stroke-width="2"/>
    <text x="1538" y="774" text-anchor="middle" font-family="inherit" font-weight="650" font-size="40" fill="var(--sk-navy)">R above 0.6</text>
  </g>

  <!-- 20. Bedside strip-chart recorder chassis & controls -->
  <g id="why-waveform-length-recorder-chassis">
    <!-- Rubber instrument feet -->
    <rect x="1274" y="684" width="24" height="8" rx="2" fill="var(--sk-navy)"/>
    <rect x="1750" y="684" width="24" height="8" rx="2" fill="var(--sk-navy)"/>
    <!-- Main recorder enclosure -->
    <rect x="1252" y="550" width="540" height="136" rx="12" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="4.5" stroke-linejoin="round"/>
    <!-- Left control bezel -->
    <rect x="1262" y="560" width="76" height="116" rx="7" fill="var(--sk-pale-strong)" stroke="var(--sk-blue-line)" stroke-width="2.5"/>
    <!-- Electrode cable input jack -->
    <rect x="1244" y="624" width="14" height="20" rx="3" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="3"/>
    <circle cx="1278" cy="634" r="9" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="3"/>
    <circle cx="1278" cy="634" r="3.5" fill="var(--sk-accent)"/>
    <!-- Two rotary knobs -->
    <circle cx="1312" cy="588" r="14" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="3"/>
    <line x1="1312" y1="588" x2="1320" y2="580" stroke="var(--sk-navy)" stroke-width="3" stroke-linecap="round"/>
    <circle cx="1312" cy="634" r="14" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="3"/>
    <line x1="1312" y1="634" x2="1303" y2="628" stroke="var(--sk-navy)" stroke-width="3" stroke-linecap="round"/>
    <!-- Power switch & indicator lamp -->
    <rect x="1272" y="576" width="14" height="24" rx="4" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2.5"/>
    <rect x="1274" y="578" width="10" height="10" rx="2" fill="var(--sk-blue-mid)"/>
    <circle id="why-waveform-length-status-led" cx="1279" cy="660" r="6" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="2"/>
    <!-- Top vent louvers on right bezel -->
    <line x1="1752" y1="566" x2="1778" y2="566" stroke="var(--sk-blue-line)" stroke-width="3" stroke-linecap="round"/>
    <line x1="1752" y1="576" x2="1778" y2="576" stroke="var(--sk-blue-line)" stroke-width="3" stroke-linecap="round"/>
    <line x1="1752" y1="586" x2="1778" y2="586" stroke="var(--sk-blue-line)" stroke-width="3" stroke-linecap="round"/>
    <line x1="1752" y1="596" x2="1778" y2="596" stroke="var(--sk-blue-line)" stroke-width="3" stroke-linecap="round"/>
  </g>

  <!-- 21. Strip-chart paper deck & feed rollers -->
  <g id="why-waveform-length-recorder-paper">
    <!-- Recessed paper bay -->
    <rect x="1348" y="562" width="390" height="114" rx="7" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="3.5"/>
    <!-- White unscaled paper strip -->
    <rect x="1362" y="572" width="362" height="98" rx="2" fill="var(--sk-card)" stroke="var(--sk-blue-line)" stroke-width="2.5"/>
    <!-- Faint unscaled reference lines (no numbers) -->
    <line x1="1364" y1="620" x2="1722" y2="620" stroke="var(--sk-pale-border)" stroke-width="1.5" stroke-dasharray="6 6"/>
    <line x1="1424" y1="574" x2="1424" y2="668" stroke="var(--sk-pale)" stroke-width="1.5"/>
    <line x1="1484" y1="574" x2="1484" y2="668" stroke="var(--sk-pale)" stroke-width="1.5"/>
    <line x1="1544" y1="574" x2="1544" y2="668" stroke="var(--sk-pale)" stroke-width="1.5"/>
    <line x1="1604" y1="574" x2="1604" y2="668" stroke="var(--sk-pale)" stroke-width="1.5"/>
    <line x1="1664" y1="574" x2="1664" y2="668" stroke="var(--sk-pale)" stroke-width="1.5"/>
    <!-- Left feed roller -->
    <rect x="1352" y="570" width="14" height="102" rx="4" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="3"/>
    <g id="why-waveform-length-roller-left">
      <line x1="1354" y1="588" x2="1364" y2="588" stroke="var(--sk-blue-line)" stroke-width="2"/>
      <line x1="1354" y1="612" x2="1364" y2="612" stroke="var(--sk-blue-line)" stroke-width="2"/>
      <line x1="1354" y1="636" x2="1364" y2="636" stroke="var(--sk-blue-line)" stroke-width="2"/>
      <line x1="1354" y1="658" x2="1364" y2="658" stroke="var(--sk-blue-line)" stroke-width="2"/>
    </g>
    <!-- Right take-up roller / paper exit slot -->
    <rect x="1720" y="570" width="14" height="102" rx="4" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="3"/>
    <g id="why-waveform-length-roller-right">
      <line x1="1722" y1="588" x2="1732" y2="588" stroke="var(--sk-blue-line)" stroke-width="2"/>
      <line x1="1722" y1="612" x2="1732" y2="612" stroke="var(--sk-blue-line)" stroke-width="2"/>
      <line x1="1722" y1="636" x2="1732" y2="636" stroke="var(--sk-blue-line)" stroke-width="2"/>
      <line x1="1722" y1="658" x2="1732" y2="658" stroke="var(--sk-blue-line)" stroke-width="2"/>
    </g>
    <!-- Top pen carriage guide rod -->
    <line x1="1364" y1="567" x2="1722" y2="567" stroke="var(--sk-navy)" stroke-width="3" stroke-linecap="round"/>
  </g>

  <!-- 22. Live unscaled muscle trace & advancing cursor -->
  <g id="why-waveform-length-trace-layer">
    <g clip-path="url(#why-waveform-length-paper-clip)">
      <!-- Main unscaled muscle trace -->
      <path id="why-waveform-length-trace-path" d="M1364 620 L1364 620" fill="none" stroke="var(--sk-navy)" stroke-width="3" stroke-linecap="round" stroke-linejoin="round"/>
    </g>
    <!-- Advancing cursor / mechanical pen carriage -->
    <g id="why-waveform-length-cursor">
      <rect x="-8" y="560" width="16" height="14" rx="3" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="2.5"/>
      <line x1="0" y1="574" x2="0" y2="668" stroke="var(--sk-blue-line)" stroke-width="2" stroke-dasharray="4 4"/>
      <circle id="why-waveform-length-pen-tip" cx="0" cy="620" r="5" fill="var(--sk-navy)" stroke="var(--sk-card)" stroke-width="2"/>
    </g>
  </g>

  <!-- 23. Step 3 ONLY: Waveform-length orange thread along trace & pulled out straight at paper's end -->
  <g id="why-waveform-length-thread-group" opacity="0" visibility="hidden">
    <!-- Subtle window bracket on paper -->
    <path id="why-waveform-length-window-bracket" d="M1368 578 L1368 584 M1368 578 L1490 578 L1490 584" fill="none" stroke="var(--sk-accent)" stroke-width="3" stroke-linecap="round" stroke-linejoin="round"/>
    <!-- Orange thread lying just under the muscle curve -->
    <g clip-path="url(#why-waveform-length-paper-clip)">
      <path id="why-waveform-length-thread-curve" d="M1364 626 L1364 626" fill="none" stroke="var(--sk-accent)" stroke-width="3.5" stroke-linecap="round" stroke-linejoin="round"/>
    </g>
    <!-- Thread exit lead from paper's right end over guide pulley -->
    <path id="why-waveform-length-thread-exit" d="M1722 626 L1764 626" fill="none" stroke="var(--sk-accent)" stroke-width="3.5" stroke-linecap="round"/>
    <!-- Small brass/card guide pulley at paper's end -->
    <circle cx="1764" cy="634" r="10" fill="var(--sk-accent-soft)" stroke="var(--sk-navy)" stroke-width="3"/>
    <circle cx="1764" cy="634" r="3.5" fill="var(--sk-navy)"/>
    <!-- Straightened thread pulled out vertically along the right side -->
    <line id="why-waveform-length-thread-straight" x1="1774" y1="634" x2="1774" y2="660" stroke="var(--sk-accent)" stroke-width="4" stroke-linecap="round"/>
    <!-- Small weighted plumb bob at tip of straightened thread -->
    <g id="why-waveform-length-thread-bob" transform="translate(1774 660)">
      <path d="M-9 0 L9 0 L6 16 L0 22 L-6 16 Z" fill="var(--sk-accent)" stroke="var(--sk-navy)" stroke-width="3" stroke-linejoin="round"/>
      <circle cx="0" cy="7" r="2.5" fill="var(--sk-card)"/>
    </g>
  </g>

  <!-- 24. "Schematic" badge in calm room space -->
  <g id="why-waveform-length-schematic-plate">
    <rect x="112" y="418" width="236" height="50" rx="10" fill="var(--sk-card)" stroke="var(--sk-pale-border)" stroke-width="2.5"/>
    <text x="230" y="456" text-anchor="middle" font-family="inherit" font-weight="650" font-size="40" fill="var(--sk-navy)">Schematic</text>
  </g>
</svg>`;

JavaScript
FILE: scene.js
Scene.register('why-waveform-length', {
  setup(api) {
    const q = (id) => api.slide.querySelector('#why-waveform-length-' + id);

    this.els = {
      chest: q('sleeper-chest'),
      belt: q('chest-belt'),
      head: q('sleeper-head'),
      frontArm: q('front-arm'),
      cloud: q('cloud'),
      cableOuter: q('cable-outer'),
      cableInner: q('cable-inner'),
      cablePulse: q('cable-pulse'),
      tracePath: q('trace-path'),
      cursor: q('cursor'),
      penTip: q('pen-tip'),
      rollerLeft: q('roller-left'),
      rollerRight: q('roller-right'),
      threadGroup: q('thread-group'),
      windowBracket: q('window-bracket'),
      threadCurve: q('thread-curve'),
      threadExit: q('thread-exit'),
      threadStraight: q('thread-straight'),
      threadBob: q('thread-bob'),
      statusLed: q('status-led')
    };

    this.currentStep = 1;
    this.step3Start = 0;

    // Paper geometry constants
    this.paperX0 = 1364;
    this.paperX1 = 1720;
    this.paperW = this.paperX1 - this.paperX0; // 356 px
    this.baselineY = 620;

    // Breathing & sweep timing constants
    this.breathPeriod = 4.2;  // gentle, even breathing (~14 breaths/min)
    this.sweepPeriod = 12.6;  // 3 breaths per full recorder sweep

    // Deterministic high-frequency EMG-like carrier table for smooth, jump-free sampling
    this.sampleCount = 144;
    this.carrier = new Float32Array(this.sampleCount + 1);
    for (let i = 0; i <= this.sampleCount; i++) {
      const u = i / this.sampleCount;
      // Rich sum of incommensurate harmonics to look like real surface muscle activity
      const v =
        0.52 * Math.sin(u * 290.0 + 0.4) +
        0.34 * Math.sin(u * 517.0 + 1.9) +
        0.22 * Math.sin(u * 823.0 + 3.1) -
        0.18 * Math.cos(u * 1193.0 + 0.7);
      this.carrier[i] = v;
    }

    this.step(1, api);
  },

  step(n, api) {
    const prev = this.currentStep;
    this.currentStep = Math.max(1, Math.min(3, n || 1));
    if (this.currentStep === 3 && prev < 3) {
      this.step3Start = api && typeof api.stepStarted === 'number' ? api.stepStarted : 0;
    }
  },

  // Smooth breathing effort curve in [0, 1]: 0 = relaxed exhale, 1 = peak inhale
  breathEffort(t) {
    const phase = (t / this.breathPeriod) * Math.PI * 2;
    // Slightly fuller inhale-exhale shape, smooth everywhere
    const raw = 0.5 - 0.5 * Math.cos(phase);
    return Math.pow(raw, 1.15);
  },

  // Compute y-offset of the unscaled muscle trace at sweep fraction s in [0, 1]
  // given sweep index sweepIdx so each sweep stays continuous with breathing
  traceOffsetAt(s, sweepIdx) {
    const sampleTime = (sweepIdx + s) * this.sweepPeriod;
    const effort = this.breathEffort(sampleTime);
    // Quiet baseline + larger muscle bursts during each breath in
    const amp = 4.2 + 23.5 * effort;
    const idxF = s * this.sampleCount;
    const idx0 = Math.floor(idxF);
    const idx1 = Math.min(this.sampleCount, idx0 + 1);
    const frac = idxF - idx0;
    const c = this.carrier[idx0] * (1 - frac) + this.carrier[idx1] * frac;
    return c * amp;
  },

  // Evaluate cubic Bezier point at u in [0, 1]
  cubicPoint(p0, p1, p2, p3, u) {
    const m = 1 - u;
    const m2 = m * m;
    const u2 = u * u;
    return {
      x: m2 * m * p0.x + 3 * m2 * u * p1.x + 3 * m * u2 * p2.x + u2 * u * p3.x,
      y: m2 * m * p0.y + 3 * m2 * u * p1.y + 3 * m * u2 * p2.y + u2 * u * p3.y
    };
  },

  draw(api, t, dt) {
    const els = this.els;
    if (!els || !els.chest) return;

    const step = this.currentStep;
    const effort = this.breathEffort(t);

    // 1. MAIN MOTION: Sleeper's chest rises & falls evenly; belt stretches; head & arm settle gently
    const chestLift = -14.5 * effort;
    const chestScaleY = 1 + 0.048 * effort;
    const chestPivotX = 550;
    const chestPivotY = 674;
    els.chest.setAttribute(
      'transform',
      'translate(' + chestPivotX + ' ' + chestPivotY + ') ' +
      'scale(1 ' + chestScaleY.toFixed(4) + ') ' +
      'translate(' + (-chestPivotX) + ' ' + (-chestPivotY + chestLift * 0.25).toFixed(2) + ')'
    );

    // Belt stretches horizontally & vertically slightly around the chest
    const beltStretchX = 1 + 0.045 * effort;
    els.belt.setAttribute(
      'transform',
      'translate(546 592) scale(' + beltStretchX.toFixed(4) + ' 1) translate(-546 -592)'
    );

    // Subtle secondary settle of head & resting arm
    const headTilt = -0.8 * effort;
    const headY = -1.8 * effort;
    els.head.setAttribute(
      'transform',
      'translate(275 590) rotate(' + headTilt.toFixed(2) + ') translate(-275 ' + (-590 + headY).toFixed(2) + ')'
    );
    els.frontArm.setAttribute(
      'transform',
      'translate(0 ' + (-3.2 * effort).toFixed(2) + ')'
    );

    // Electrode cable start follows lower ribs gently
    const ribDy = chestLift * 0.42;
    const cabStartY = 656 + ribDy;
    const cabSagY = 706 + ribDy * 0.35 + Math.sin(t * 1.4) * 1.5;
    const cableD =
      'M730 ' + cabStartY.toFixed(1) +
      ' C860 ' + (668 + ribDy * 0.6).toFixed(1) +
      ' 970 ' + cabSagY.toFixed(1) +
      ' 1120 698' +
      ' C1190 694 1222 652 1252 634';
    els.cableOuter.setAttribute('d', cableD);
    els.cableInner.setAttribute('d', cableD);

    // Step 2+: subtle signal pulse glides from electrodes to recorder along the cable
    if (step >= 2) {
      const pulsePhase = (t * 0.65) % 1;
      let pt;
      if (pulsePhase < 0.72) {
        const u = pulsePhase / 0.72;
        pt = this.cubicPoint(
          { x: 730, y: cabStartY },
          { x: 860, y: 668 + ribDy * 0.6 },
          { x: 970, y: cabSagY },
          { x: 1120, y: 698 },
          u
        );
      } else {
        const u = (pulsePhase - 0.72) / 0.28;
        pt = this.cubicPoint(
          { x: 1120, y: 698 },
          { x: 1190, y: 694 },
          { x: 1222, y: 652 },
          { x: 1252, y: 634 },
          u
        );
      }
      els.cablePulse.setAttribute('cx', pt.x.toFixed(1));
      els.cablePulse.setAttribute('cy', pt.y.toFixed(1));
      els.cablePulse.setAttribute('opacity', (0.35 + 0.55 * effort).toFixed(2));
    } else {
      els.cablePulse.setAttribute('opacity', '0');
    }

    // 2. CONSEQUENCE: Unscaled recorder sweeps smoothly right while breathing continues
    const totalSweeps = t / this.sweepPeriod;
    const sweepIdx = Math.floor(totalSweeps);
    const sweepFrac = totalSweeps - sweepIdx; // [0, 1)
    const cursorX = this.paperX0 + sweepFrac * this.paperW;

    // Build unscaled muscle trace up to cursorX
    const maxSamples = Math.max(1, Math.floor(sweepFrac * this.sampleCount));
    let traceD = '';
    let lastX = this.paperX0;
    let lastY = this.baselineY;

    // Also compute the Step-3 window trace & its true geometric arc length (waveform length)
    const winStartFrac = Math.max(0, sweepFrac - 0.36);
    const winStartIdx = Math.floor(winStartFrac * this.sampleCount);
    let threadD = '';
    let threadStarted = false;
    let prevTX = 0;
    let prevTY = 0;
    let accumulatedLen = 0;

    for (let i = 0; i <= maxSamples; i++) {
      const s = i / this.sampleCount;
      const x = this.paperX0 + s * this.paperW;
      const y = this.baselineY + this.traceOffsetAt(s, sweepIdx);
      if (i === 0) {
        traceD = 'M' + x.toFixed(1) + ' ' + y.toFixed(1);
      } else {
        traceD += ' L' + x.toFixed(1) + ' ' + y.toFixed(1);
      }
      lastX = x;
      lastY = y;

      if (i >= winStartIdx) {
        const ty = y + 5.5; // thread lies right under the curve
        if (!threadStarted) {
          threadD = 'M' + x.toFixed(1) + ' ' + ty.toFixed(1);
          threadStarted = true;
        } else {
          threadD += ' L' + x.toFixed(1) + ' ' + ty.toFixed(1);
          const dx = x - prevTX;
          const dy = ty - prevTY;
          accumulatedLen += Math.sqrt(dx * dx + dy * dy);
        }
        prevTX = x;
        prevTY = ty;
      }
    }

    // Add exact fractional endpoint at cursorX so the pen glides smoothly between samples
    const endY = this.baselineY + this.traceOffsetAt(sweepFrac, sweepIdx);
    traceD += ' L' + cursorX.toFixed(1) + ' ' + endY.toFixed(1);
    if (threadStarted) {
      const endTY = endY + 5.5;
      threadD += ' L' + cursorX.toFixed(1) + ' ' + endTY.toFixed(1);
      const dx = cursorX - prevTX;
      const dy = endTY - prevTY;
      accumulatedLen += Math.sqrt(dx * dx + dy * dy);
      prevTX = cursorX;
      prevTY = endTY;
    }

    els.tracePath.setAttribute('d', traceD);
    els.cursor.setAttribute('transform', 'translate(' + cursorX.toFixed(1) + ' 0)');
    els.penTip.setAttribute('cy', endY.toFixed(1));

    // Gently move roller rib markings to show continuous paper feed
    const rollerShift = ((t * 14) % 24) - 12;
    els.rollerLeft.setAttribute('transform', 'translate(0 ' + rollerShift.toFixed(1) + ')');
    els.rollerRight.setAttribute('transform', 'translate(0 ' + rollerShift.toFixed(1) + ')');

    // 3. STEP 3 ONLY: Orange thread along the curve, pulled out straight at the paper's end
    if (step >= 3) {
      const sinceStep3 = Math.max(0, t - this.step3Start);
      const reveal = Math.min(1, sinceStep3 / 0.45);
      els.threadGroup.setAttribute('visibility', 'visible');
      els.threadGroup.setAttribute('opacity', reveal.toFixed(3));

      // Active window bracket above the traced segment
      const winX0 = this.paperX0 + winStartFrac * this.paperW;
      const winX1 = Math.max(winX0 + 8, cursorX);
      els.windowBracket.setAttribute(
        'd',
        'M' + winX0.toFixed(1) + ' 585 L' + winX0.toFixed(1) + ' 579 L' +
        winX1.toFixed(1) + ' 579 L' + winX1.toFixed(1) + ' 585'
      );

      // Thread under the trace inside the window
      els.threadCurve.setAttribute('d', threadD || ('M' + cursorX.toFixed(1) + ' ' + (endY + 5.5).toFixed(1)));

      // Smoothly connect from cursor's thread tail to the right-edge guide pulley
      const tailY = Math.max(582, Math.min(664, endY + 5.5));
      els.threadExit.setAttribute(
        'd',
        'M' + cursorX.toFixed(1) + ' ' + tailY.toFixed(1) +
        ' C' + Math.min(1735, cursorX + 35).toFixed(1) + ' ' + tailY.toFixed(1) +
        ' 1732 624 1764 624'
      );

      // Map accumulated geometric curve length in the window to the pulled-out straight hanging thread
      // Clamped cleanly inside y = 656..776 so the bob never collides with trolley bottom or floor
      const pulledLen = Math.max(22, Math.min(138, 16 + accumulatedLen * 0.24));
      const bobY = 634 + pulledLen;
      els.threadStraight.setAttribute('y2', bobY.toFixed(1));
      els.threadBob.setAttribute('transform', 'translate(1774 ' + bobY.toFixed(1) + ')');
    } else {
      els.threadGroup.setAttribute('opacity', '0');
      els.threadGroup.setAttribute('visibility', 'hidden');
    }

    // 4. QUIET AMBIENT MOTION: Night cloud drifts calmly across the moonlit window
    const cloudOffset = ((t * 4.5) % 420) - 90;
    els.cloud.setAttribute('transform', 'translate(' + cloudOffset.toFixed(1) + ' 0)');
  },

  dispose() {
    this.els = null;
  }
});

JSON
FILE: layout.json
{
  "p1": { "x": 108, "y": 240, "w": 860 },
  "p2": { "x": 1000, "y": 240, "w": 812 },
  "p3": { "x": 1000, "y": 366, "w": 812 }
}
