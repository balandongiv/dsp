JavaScript
FILE: scene.svg.js
const ART = `<svg viewBox="0 236 1920 628" width="1920" height="628" xmlns="http://www.w3.org/2000/svg">
  <defs>
    <clipPath id="why-crossings-windshield-clip">
      <polygon points="852,278 960,278 986,536 742,536"/>
    </clipPath>
    <clipPath id="why-crossings-sidewin-clip">
      <path d="M 164 282 L 548 282 L 580 546 L 164 546 Z"/>
    </clipPath>
    <clipPath id="why-crossings-trace-clip">
      <rect id="why-crossings-trace-clip-rect" x="1142" y="660" width="0" height="126"/>
    </clipPath>
    <clipPath id="why-crossings-plot-clip">
      <rect x="1142" y="664" width="700" height="116" rx="6"/>
    </clipPath>
  </defs>

  <!-- 1. Ground shadow & floor reference -->
  <g id="why-crossings-bg-shadow">
    <ellipse cx="520" cy="852" rx="485" ry="11" fill="var(--sk-pale-strong)"/>
    <line x1="24" y1="850" x2="1028" y2="850" stroke="var(--sk-pale-border)" stroke-width="2.5" stroke-linecap="round"/>
  </g>

  <!-- 2. Cabin exterior glass & animated rain (quiet background noise) -->
  <g id="why-crossings-exterior-rain">
    <!-- Side window glass pane -->
    <path d="M 164 282 L 548 282 L 580 546 L 164 546 Z" fill="var(--sk-pale)"/>
    <!-- Windshield cutaway glass pane -->
    <polygon points="852,278 960,278 986,536 742,536" fill="var(--sk-pale)"/>
    <!-- Subtle window reflection bars (flat, no gradient) -->
    <polygon points="210,282 246,282 198,546 164,546" fill="var(--sk-card)" opacity="0.55"/>
    <polygon points="878,278 906,278 860,536 832,536" fill="var(--sk-card)" opacity="0.55"/>

    <!-- Rain streaks on side window -->
    <g id="why-crossings-rain-side" clip-path="url(#why-crossings-sidewin-clip)" stroke="var(--sk-blue-line)" stroke-linecap="round" opacity="0.55">
      <line id="why-crossings-rs-0" x1="210" y1="290" x2="194" y2="332" stroke-width="2.2"/>
      <line id="why-crossings-rs-1" x1="286" y1="315" x2="270" y2="357" stroke-width="2"/>
      <line id="why-crossings-rs-2" x1="358" y1="286" x2="342" y2="328" stroke-width="2.2"/>
      <line id="why-crossings-rs-3" x1="436" y1="330" x2="420" y2="372" stroke-width="2"/>
      <line id="why-crossings-rs-4" x1="512" y1="298" x2="496" y2="340" stroke-width="2.2"/>
      <line id="why-crossings-rs-5" x1="242" y1="420" x2="226" y2="462" stroke-width="2"/>
      <line id="why-crossings-rs-6" x1="322" y1="448" x2="306" y2="490" stroke-width="2.2"/>
      <line id="why-crossings-rs-7" x1="482" y1="430" x2="466" y2="472" stroke-width="2"/>
      <circle id="why-crossings-rd-0" cx="204" cy="368" r="2.8" fill="var(--sk-blue-line)" stroke="none"/>
      <circle id="why-crossings-rd-1" cx="310" cy="396" r="2.4" fill="var(--sk-blue-line)" stroke="none"/>
      <circle id="why-crossings-rd-2" cx="462" cy="382" r="2.8" fill="var(--sk-blue-line)" stroke="none"/>
      <circle id="why-crossings-rd-3" cx="534" cy="466" r="2.4" fill="var(--sk-blue-line)" stroke="none"/>
    </g>

    <!-- Rain streaks on windshield -->
    <g id="why-crossings-rain-front" clip-path="url(#why-crossings-windshield-clip)" stroke="var(--sk-blue-line)" stroke-linecap="round" opacity="0.6">
      <line id="why-crossings-rf-0" x1="872" y1="290" x2="854" y2="334" stroke-width="2.4"/>
      <line id="why-crossings-rf-1" x1="924" y1="308" x2="906" y2="352" stroke-width="2.2"/>
      <line id="why-crossings-rf-2" x1="836" y1="358" x2="818" y2="402" stroke-width="2.2"/>
      <line id="why-crossings-rf-3" x1="956" y1="364" x2="938" y2="408" stroke-width="2.4"/>
      <line id="why-crossings-rf-4" x1="802" y1="436" x2="784" y2="480" stroke-width="2.2"/>
      <line id="why-crossings-rf-5" x1="888" y1="448" x2="870" y2="492" stroke-width="2.4"/>
      <line id="why-crossings-rf-6" x1="964" y1="462" x2="946" y2="506" stroke-width="2"/>
      <line id="why-crossings-rf-7" x1="766" y1="490" x2="748" y2="534" stroke-width="2.2"/>
      <circle id="why-crossings-rfd-0" cx="892" cy="390" r="3" fill="var(--sk-blue-line)" stroke="none"/>
      <circle id="why-crossings-rfd-1" cx="942" cy="438" r="2.6" fill="var(--sk-blue-line)" stroke="none"/>
      <circle id="why-crossings-rfd-2" cx="826" cy="496" r="2.8" fill="var(--sk-blue-line)" stroke="none"/>
      <circle id="why-crossings-rfd-3" cx="912" cy="512" r="2.5" fill="var(--sk-blue-line)" stroke="none"/>
    </g>
  </g>

  <!-- 3. Car cabin cutaway body shell -->
  <g id="why-crossings-cabin-shell">
    <!-- Interior rear wall & lower cabin cavity -->
    <path d="M 68 266 L 976 266 L 996 544 L 996 838 L 68 838 Z" fill="var(--sk-card)"/>
    <!-- Re-draw window cutouts over interior wall? No, draw cabin frame AROUND windows cleanly -->
    <path d="M 58 250 L 972 250 C 984 250 992 258 994 270 L 998 548 L 998 838 C 998 844 992 848 986 848 L 64 848 C 56 848 52 842 52 834 L 52 260 C 52 254 54 250 58 250 Z M 164 286 L 164 544 L 578 544 L 548 286 Z M 748 536 L 978 536 L 956 286 L 854 286 Z" fill="var(--sk-pale-strong)" fill-rule="evenodd"/>
    <!-- Interior open cabin light backdrop between B-pillar and dash -->
    <polygon points="548,286 854,286 748,536 578,544" fill="var(--sk-card)"/>
    <polygon points="164,544 978,536 978,816 164,816" fill="var(--sk-card)"/>
    <!-- Recessed lower body sill & floor pan -->
    <rect x="64" y="812" width="926" height="32" rx="6" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="4" stroke-linejoin="round"/>
    <line x1="88" y1="828" x2="964" y2="828" stroke="var(--sk-pale-border)" stroke-width="2.5" stroke-dasharray="18 12"/>
    <!-- Roof header structural beam & headliner seam -->
    <path d="M 56 250 L 972 250 C 984 250 992 258 994 270 L 994 284 L 56 284 Z" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="4" stroke-linejoin="round"/>
    <line x1="84" y1="268" x2="846" y2="268" stroke="var(--sk-pale-border)" stroke-width="2.2"/>
    <!-- B-pillar behind driver -->
    <path d="M 58 284 L 164 284 L 164 812 L 58 812 Z" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="4" stroke-linejoin="round"/>
    <line x1="112" y1="306" x2="112" y2="792" stroke="var(--sk-pale-border)" stroke-width="2.5"/>
    <!-- B-pillar mounting bolts & trim clips -->
    <circle cx="86" cy="316" r="4.5" fill="var(--sk-card)" stroke="var(--sk-blue-line)" stroke-width="2"/>
    <circle cx="86" cy="542" r="4.5" fill="var(--sk-card)" stroke="var(--sk-blue-line)" stroke-width="2"/>
    <circle cx="86" cy="776" r="4.5" fill="var(--sk-card)" stroke="var(--sk-blue-line)" stroke-width="2"/>
    <!-- Front A-pillar & firewall cutaway wall -->
    <path d="M 956 284 L 994 284 L 998 548 L 998 812 L 968 812 L 968 548 Z" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="4" stroke-linejoin="round"/>
    <!-- Windshield glass inner frame -->
    <line x1="956" y1="284" x2="978" y2="536" stroke="var(--sk-blue-line)" stroke-width="3"/>
    <!-- Outer cutaway border -->
    <path d="M 58 250 L 972 250 C 984 250 992 258 994 270 L 998 548 L 998 838 C 998 844 992 848 986 848 L 64 848 C 56 848 52 842 52 834 L 52 260 C 52 254 54 250 58 250 Z" fill="none" stroke="var(--sk-navy)" stroke-width="4.5" stroke-linejoin="round"/>
  </g>

  <!-- 4. Window frames, gasket & door sill details -->
  <g id="why-crossings-window-frame">
    <!-- Side window rubber weatherstrip frame -->
    <path d="M 164 284 L 548 284 L 578 544 L 164 544 Z" fill="none" stroke="var(--sk-blue-line)" stroke-width="3.5" stroke-linejoin="round"/>
    <!-- Window beltline trim -->
    <rect x="164" y="544" width="430" height="16" rx="4" fill="var(--sk-pale-strong)" stroke="var(--sk-blue-line)" stroke-width="2.5"/>
    <!-- Interior roof grab handle -->
    <path d="M 412 284 L 412 300 C 412 308 420 312 430 312 L 502 312 C 512 312 520 308 520 300 L 520 284" fill="none" stroke="var(--sk-blue-line)" stroke-width="3" stroke-linecap="round"/>
    <!-- Windshield wiper resting at cowl -->
    <path d="M 974 532 L 916 520 L 892 524" fill="none" stroke="var(--sk-navy)" stroke-width="3.5" stroke-linecap="round" stroke-linejoin="round"/>
    <circle cx="974" cy="532" r="5" fill="var(--sk-navy)"/>
    <!-- Floor mat ribs -->
    <path d="M 556 810 L 792 810 L 806 802 L 568 802 Z" fill="var(--sk-pale)" stroke="var(--sk-blue-line)" stroke-width="2"/>
    <line x1="600" y1="806" x2="626" y2="806" stroke="var(--sk-pale-border)" stroke-width="2"/>
    <line x1="646" y1="806" x2="672" y2="806" stroke="var(--sk-pale-border)" stroke-width="2"/>
    <line x1="692" y1="806" x2="718" y2="806" stroke="var(--sk-pale-border)" stroke-width="2"/>
    <line x1="738" y1="806" x2="764" y2="806" stroke="var(--sk-pale-border)" stroke-width="2"/>
  </g>

  <!-- 5. Dashboard, instrument cluster & foot pedals -->
  <g id="why-crossings-dashboard">
    <!-- Main dashboard body -->
    <path d="M 730 536 L 976 536 L 976 742 L 876 742 L 840 694 L 748 672 L 716 624 L 716 556 C 716 544 722 536 730 536 Z" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="4" stroke-linejoin="round"/>
    <!-- Dashboard top pad (second flat tone) -->
    <path d="M 728 536 L 976 536 L 976 566 L 716 566 L 716 554 C 716 544 721 536 728 536 Z" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="3.5" stroke-linejoin="round"/>
    <!-- Instrument cluster hood & speedometer dial -->
    <path d="M 736 536 C 742 512 768 504 812 506 L 842 536 Z" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="3.5" stroke-linejoin="round"/>
    <circle cx="786" cy="596" r="24" fill="var(--sk-card)" stroke="var(--sk-blue-line)" stroke-width="2.5"/>
    <path d="M 770 606 A 18 18 0 1 1 802 606" fill="none" stroke="var(--sk-pale-border)" stroke-width="2.5" stroke-linecap="round"/>
    <line x1="786" y1="596" x2="797" y2="583" stroke="var(--sk-navy)" stroke-width="2.8" stroke-linecap="round"/>
    <circle cx="786" cy="596" r="3.5" fill="var(--sk-navy)"/>
    <!-- Air vent louvers & climate dials -->
    <rect x="840" y="582" width="58" height="30" rx="5" fill="var(--sk-card)" stroke="var(--sk-blue-line)" stroke-width="2.2"/>
    <line x1="846" y1="591" x2="892" y2="591" stroke="var(--sk-pale-border)" stroke-width="2"/>
    <line x1="846" y1="598" x2="892" y2="598" stroke="var(--sk-pale-border)" stroke-width="2"/>
    <line x1="846" y1="605" x2="892" y2="605" stroke="var(--sk-pale-border)" stroke-width="2"/>
    <circle cx="854" cy="636" r="9" fill="var(--sk-card)" stroke="var(--sk-blue-line)" stroke-width="2.2"/>
    <circle cx="884" cy="636" r="9" fill="var(--sk-card)" stroke="var(--sk-blue-line)" stroke-width="2.2"/>
    <line x1="854" y1="636" x2="854" y2="629" stroke="var(--sk-navy)" stroke-width="2"/>
    <line x1="884" y1="636" x2="889" y2="631" stroke="var(--sk-navy)" stroke-width="2"/>
    <!-- Lower glovebox / fuse panel seam -->
    <rect x="910" y="584" width="52" height="72" rx="6" fill="var(--sk-pale-strong)" stroke="var(--sk-blue-line)" stroke-width="2"/>
    <line x1="924" y1="600" x2="948" y2="600" stroke="var(--sk-blue-line)" stroke-width="2.5" stroke-linecap="round"/>
    <!-- Defroster vent slots on dash top -->
    <line x1="860" y1="548" x2="888" y2="548" stroke="var(--sk-blue-line)" stroke-width="2.2" stroke-linecap="round"/>
    <line x1="902" y1="548" x2="930" y2="548" stroke="var(--sk-blue-line)" stroke-width="2.2" stroke-linecap="round"/>
    <!-- Foot pedals (brake & accelerator) -->
    <path d="M 852 698 L 826 764" fill="none" stroke="var(--sk-navy)" stroke-width="4" stroke-linecap="round"/>
    <rect x="808" y="758" width="24" height="14" rx="4" transform="rotate(-28 820 765)" fill="var(--sk-blue-deep)" stroke="var(--sk-navy)" stroke-width="2.5"/>
    <path d="M 884 712 L 866 782" fill="none" stroke="var(--sk-navy)" stroke-width="4" stroke-linecap="round"/>
    <rect x="850" y="772" width="28" height="12" rx="4" transform="rotate(-52 864 778)" fill="var(--sk-blue-deep)" stroke="var(--sk-navy)" stroke-width="2.5"/>
  </g>

  <!-- 6. Driver seat & rail mechanism -->
  <g id="why-crossings-seat">
    <!-- Floor seat rails & mounting brackets -->
    <rect x="208" y="796" width="268" height="16" rx="4" fill="var(--sk-blue-deep)" stroke="var(--sk-navy)" stroke-width="3"/>
    <circle cx="232" cy="804" r="3.5" fill="var(--sk-card)"/>
    <circle cx="452" cy="804" r="3.5" fill="var(--sk-card)"/>
    <!-- Seat slide adjustment lever -->
    <path d="M 464 802 L 496 792 L 504 796" fill="none" stroke="var(--sk-navy)" stroke-width="3.5" stroke-linecap="round"/>
    <!-- Seat cushion -->
    <path d="M 206 742 L 464 742 C 482 742 492 754 490 772 L 484 792 C 480 800 472 802 460 802 L 214 802 C 202 802 196 794 196 782 L 196 756 C 196 746 200 742 206 742 Z" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="4" stroke-linejoin="round"/>
    <path d="M 216 764 L 466 764" stroke="var(--sk-pale-border)" stroke-width="2.5" stroke-linecap="round"/>
    <!-- Seat backrest -->
    <path d="M 192 430 C 192 414 206 404 222 406 L 266 414 C 280 416 288 428 286 444 L 268 746 C 266 760 256 768 242 768 L 210 768 C 196 768 188 758 188 742 Z" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="4" stroke-linejoin="round"/>
    <!-- Backrest bolster & stitching -->
    <path d="M 214 432 L 208 738" stroke="var(--sk-pale-border)" stroke-width="2.5" stroke-linecap="round"/>
    <path d="M 244 438 L 236 736" stroke="var(--sk-pale-border)" stroke-width="2.2" stroke-dasharray="10 8"/>
    <!-- Recliner hinge dial -->
    <circle cx="242" cy="764" r="16" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="3"/>
    <circle cx="242" cy="764" r="6" fill="var(--sk-blue-line)"/>
    <!-- Headrest twin posts & cushion -->
    <line x1="226" y1="388" x2="224" y2="412" stroke="var(--sk-navy)" stroke-width="5" stroke-linecap="round"/>
    <line x1="252" y1="392" x2="250" y2="414" stroke="var(--sk-navy)" stroke-width="5" stroke-linecap="round"/>
    <path d="M 204 334 C 204 316 218 306 238 306 L 262 308 C 276 310 284 322 282 338 L 276 378 C 274 390 264 396 250 396 L 222 394 C 208 392 202 382 202 368 Z" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="4" stroke-linejoin="round"/>
    <line x1="224" y1="326" x2="220" y2="376" stroke="var(--sk-pale-border)" stroke-width="2.2" stroke-linecap="round"/>
  </g>

  <!-- 7. Seatbelt upper anchor & retractor (behind driver) -->
  <g id="why-crossings-seatbelt-rear">
    <!-- B-pillar D-ring anchor -->
    <rect x="148" y="346" width="24" height="36" rx="6" fill="var(--sk-blue-deep)" stroke="var(--sk-navy)" stroke-width="3"/>
    <circle cx="160" cy="360" r="4.5" fill="var(--sk-card)"/>
    <!-- Vertical webbing into B-pillar -->
    <path d="M 160 382 L 160 726" stroke="var(--sk-blue-deep)" stroke-width="10" stroke-linecap="round"/>
    <path d="M 160 382 L 160 726" stroke="var(--sk-blue-line)" stroke-width="2" stroke-dasharray="8 8"/>
    <!-- Retractor housing -->
    <rect x="142" y="722" width="34" height="44" rx="8" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="3"/>
  </g>

  <!-- 8. Steering column & wheel (animated subtle micro-correction) -->
  <g id="why-crossings-steering">
    <!-- Steering column shaft & rubber boot -->
    <path d="M 738 618 L 656 592 L 664 568 L 746 594 Z" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="3.5" stroke-linejoin="round"/>
    <!-- Turn signal stalk -->
    <path d="M 702 586 L 682 544" stroke="var(--sk-navy)" stroke-width="4" stroke-linecap="round"/>
    <circle cx="680" cy="542" r="4.5" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="2"/>
    <!-- Steering wheel assembly -->
    <g id="why-crossings-wheel-turn">
      <!-- Wheel spokes -->
      <line x1="664" y1="582" x2="624" y2="520" stroke="var(--sk-navy)" stroke-width="7" stroke-linecap="round"/>
      <line x1="664" y1="582" x2="692" y2="664" stroke="var(--sk-navy)" stroke-width="7" stroke-linecap="round"/>
      <!-- Wheel rim (elliptical side-profile cutaway) -->
      <ellipse cx="658" cy="592" rx="30" ry="86" transform="rotate(-18 658 592)" fill="none" stroke="var(--sk-navy)" stroke-width="11"/>
      <ellipse cx="658" cy="592" rx="30" ry="86" transform="rotate(-18 658 592)" fill="none" stroke="var(--sk-blue-mid)" stroke-width="4"/>
      <!-- Center airbag hub -->
      <ellipse cx="662" cy="586" rx="18" ry="28" transform="rotate(-18 662 586)" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="3.5"/>
      <circle cx="662" cy="586" r="6" fill="var(--sk-blue-line)"/>
    </g>
  </g>

  <!-- 9. Driver lower body (legs, trousers, shoes) -->
  <g id="why-crossings-driver-lower">
    <!-- Far leg & shoe on accelerator -->
    <path d="M 332 694 L 548 688 C 584 688 606 704 624 726 L 748 770 L 728 804 L 580 742 L 328 746 Z" fill="var(--sk-blue-deep)" stroke="var(--sk-navy)" stroke-width="4" stroke-linejoin="round"/>
    <!-- Far shoe -->
    <path d="M 734 764 L 788 762 C 804 762 812 774 808 788 L 798 804 L 728 804 Z" fill="var(--sk-navy)" stroke="var(--sk-navy)" stroke-width="3.5" stroke-linejoin="round"/>
    <!-- Near leg & trouser -->
    <path d="M 284 676 L 524 666 C 564 666 588 684 606 710 L 716 786 L 682 810 L 546 734 L 284 744 C 266 744 260 726 264 704 C 268 684 274 676 284 676 Z" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="4" stroke-linejoin="round"/>
    <!-- Trouser knee crease & cuff seam -->
    <path d="M 520 688 C 538 700 546 714 548 726" fill="none" stroke="var(--sk-navy)" stroke-width="2.5" stroke-linecap="round"/>
    <line x1="680" y1="774" x2="704" y2="796" stroke="var(--sk-pale-border)" stroke-width="2.2"/>
    <!-- Near shoe with sole & laces -->
    <path d="M 692 782 L 758 782 C 774 782 784 794 782 806 L 778 812 L 680 812 L 680 792 Z" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="3.5" stroke-linejoin="round"/>
    <path d="M 680 805 L 780 805" stroke="var(--sk-navy)" stroke-width="3.5"/>
    <line x1="726" y1="784" x2="734" y2="793" stroke="var(--sk-blue-line)" stroke-width="2.2" stroke-linecap="round"/>
    <line x1="738" y1="784" x2="746" y2="793" stroke="var(--sk-blue-line)" stroke-width="2.2" stroke-linecap="round"/>
  </g>

  <!-- 10. Driver upper body (torso, arms, head - 480 px high from seat y=790 up to crown y=310) -->
  <g id="why-crossings-driver-upper">
    <!-- Far arm reaching to upper steering wheel -->
    <path d="M 384 514 L 522 544 L 622 528 L 628 558 L 516 580 L 380 554 Z" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="4" stroke-linejoin="round"/>
    <!-- Far hand on upper rim -->
    <path d="M 618 524 C 632 518 648 524 650 538 C 652 550 640 560 624 558 Z" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="3.5" stroke-linejoin="round"/>

    <!-- Torso / jacket (subtle breathing motion) -->
    <g id="why-crossings-driver-torso">
      <path d="M 278 518 C 282 486 306 468 342 468 L 404 472 C 424 476 436 498 438 530 L 434 686 C 434 704 420 714 400 714 L 288 714 C 272 714 264 702 266 684 Z" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="4.2" stroke-linejoin="round"/>
      <!-- Shirt collar & lapel detail -->
      <path d="M 332 468 L 368 502 L 402 472" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="3" stroke-linejoin="round"/>
      <path d="M 368 502 L 372 698" fill="none" stroke="var(--sk-navy)" stroke-width="2.5"/>
      <!-- Jacket pocket & seam -->
      <rect x="382" y="574" width="34" height="10" rx="3" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="2"/>
      <!-- Seatbelt diagonal webbing across driver's chest -->
      <path d="M 164 362 L 316 482 L 420 698 L 402 708 L 298 494 L 154 374 Z" fill="var(--sk-blue-deep)" stroke="var(--sk-navy)" stroke-width="3" stroke-linejoin="round"/>
      <line x1="308" y1="488" x2="411" y2="703" stroke="var(--sk-blue-line)" stroke-width="2" stroke-dasharray="10 8"/>
      <!-- Seatbelt buckle at hip -->
      <rect x="394" y="704" width="30" height="36" rx="6" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="3"/>
      <rect x="401" y="711" width="16" height="10" rx="2" fill="var(--sk-accent)" stroke="var(--sk-navy)" stroke-width="1.8"/>
    </g>

    <!-- Near arm, cuffed sleeve & hand gripping wheel -->
    <g id="why-crossings-driver-arm-near">
      <path d="M 314 514 C 318 494 342 490 362 504 L 468 594 L 614 574 L 620 608 L 462 634 C 446 636 432 632 420 620 L 318 548 C 310 540 310 526 314 514 Z" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="4" stroke-linejoin="round"/>
      <!-- Sleeve crease & cuff -->
      <path d="M 454 596 L 444 622" stroke="var(--sk-navy)" stroke-width="2.5" stroke-linecap="round"/>
      <line x1="598" y1="576" x2="604" y2="610" stroke="var(--sk-navy)" stroke-width="3"/>
      <!-- Near hand wrapped on steering wheel -->
      <path d="M 612 572 L 644 568 C 656 568 662 578 660 590 C 658 602 648 610 634 610 L 616 608 Z" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="3.5" stroke-linejoin="round"/>
      <line x1="636" y1="578" x2="652" y2="578" stroke="var(--sk-blue-line)" stroke-width="2" stroke-linecap="round"/>
      <line x1="636" y1="588" x2="654" y2="588" stroke="var(--sk-blue-line)" stroke-width="2" stroke-linecap="round"/>
      <line x1="636" y1="598" x2="650" y2="598" stroke="var(--sk-blue-line)" stroke-width="2" stroke-linecap="round"/>
    </g>

    <!-- Driver head, neck, hair, face & animated mouth -->
    <g id="why-crossings-driver-head">
      <!-- Neck -->
      <path d="M 338 446 L 388 446 L 392 480 L 336 480 Z" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="3.8" stroke-linejoin="round"/>
      <!-- Head silhouette (crown at y=310 -> 480 px above seat cushion y=790) -->
      <path d="M 342 368 C 342 330 370 310 406 310 C 444 310 462 336 462 372 L 462 390 L 478 412 C 481 416 479 422 472 424 L 462 426 L 460 448 C 458 462 446 470 426 470 L 372 468 C 350 466 342 448 342 426 Z" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="4.2" stroke-linejoin="round"/>
      <!-- Hair mass with layered locks -->
      <path d="M 336 392 C 328 352 346 312 392 308 C 430 304 464 322 468 352 C 452 348 438 350 420 356 C 402 362 388 364 378 378 L 376 404 L 362 404 L 358 432 C 344 424 338 410 336 392 Z" fill="var(--sk-navy)" stroke="var(--sk-navy)" stroke-width="3.5" stroke-linejoin="round"/>
      <path d="M 366 332 C 388 324 416 324 440 334" fill="none" stroke="var(--sk-blue-line)" stroke-width="2.5" stroke-linecap="round"/>
      <!-- Ear -->
      <path d="M 374 398 C 364 398 360 412 366 424 C 370 432 378 432 384 426" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="3" stroke-linecap="round"/>
      <!-- Eye & eyebrow -->
      <path d="M 432 378 C 440 374 448 374 454 378" fill="none" stroke="var(--sk-navy)" stroke-width="3" stroke-linecap="round"/>
      <ellipse cx="443" cy="390" rx="5.5" ry="4" fill="var(--sk-navy)"/>
      <circle cx="445" cy="389" r="1.5" fill="var(--sk-card)"/>
      <!-- Animated mouth opening & closing gently -->
      <g id="why-crossings-driver-mouth">
        <path id="why-crossings-mouth-cavity" d="M 446 436 Q 458 433 464 438 Q 458 446 446 442 Z" fill="var(--sk-navy)"/>
        <path id="why-crossings-mouth-upper" d="M 444 436 Q 456 432 465 437" fill="none" stroke="var(--sk-navy)" stroke-width="3" stroke-linecap="round"/>
        <path id="why-crossings-mouth-lower" d="M 446 442 Q 456 447 464 441" fill="none" stroke="var(--sk-navy)" stroke-width="3" stroke-linecap="round"/>
      </g>
    </g>
  </g>

  <!-- 11. Curved sound fronts from driver's mouth to roof microphone -->
  <g id="why-crossings-sound-fronts" fill="none" stroke-linecap="round">
    <path id="why-crossings-wf-0" d="M 0 0" stroke="var(--sk-blue-mid)" stroke-width="3.8"/>
    <path id="why-crossings-wf-1" d="M 0 0" stroke="var(--sk-blue-mid)" stroke-width="3.8"/>
    <path id="why-crossings-wf-2" d="M 0 0" stroke="var(--sk-blue-mid)" stroke-width="3.8"/>
    <path id="why-crossings-wf-3" d="M 0 0" stroke="var(--sk-blue-mid)" stroke-width="3.8"/>
    <path id="why-crossings-wf-4" d="M 0 0" stroke="var(--sk-blue-mid)" stroke-width="3.8"/>
    <path id="why-crossings-wf-5" d="M 0 0" stroke="var(--sk-blue-mid)" stroke-width="3.8"/>
  </g>

  <!-- 12. Two-capsule microphone in roof console (cutaway section) -->
  <g id="why-crossings-mic-console">
    <!-- Outer roof console bezel mounted in headliner -->
    <path d="M 852 252 L 990 252 C 998 252 1002 258 1002 266 L 1002 326 C 1002 344 988 356 970 356 L 876 356 C 860 356 850 344 850 328 L 850 264 C 850 256 850 252 852 252 Z" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="4" stroke-linejoin="round"/>
    <!-- Cutaway interior cavity -->
    <rect x="862" y="264" width="128" height="80" rx="10" fill="var(--sk-card)" stroke="var(--sk-blue-line)" stroke-width="2.5"/>
    <!-- Mounting bolts on bezel -->
    <circle cx="856" cy="260" r="3" fill="var(--sk-navy)"/>
    <circle cx="995" cy="260" r="3" fill="var(--sk-navy)"/>
    <!-- Acoustic grille slots on bottom face -->
    <line x1="884" y1="356" x2="914" y2="356" stroke="var(--sk-card)" stroke-width="4.5" stroke-dasharray="6 5"/>
    <line x1="938" y1="356" x2="968" y2="356" stroke="var(--sk-card)" stroke-width="4.5" stroke-dasharray="6 5"/>

    <!-- Capsule 1 (left, closer to driver) -->
    <g id="why-crossings-mic-cap1">
      <rect x="880" y="294" width="38" height="46" rx="5" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="3"/>
      <!-- Backplate & spacer -->
      <rect x="886" y="304" width="26" height="8" rx="2" fill="var(--sk-blue-band)"/>
      <!-- Solder terminal -->
      <line x1="899" y1="294" x2="899" y2="278" stroke="var(--sk-navy)" stroke-width="2.5"/>
      <!-- Animated vibrating membrane 1 -->
      <path id="why-crossings-mic-mem1" d="M 885 330 Q 899 330 913 330" fill="none" stroke="var(--sk-accent)" stroke-width="3.8" stroke-linecap="round"/>
    </g>

    <!-- Capsule 2 (right, slightly further from driver) -->
    <g id="why-crossings-mic-cap2">
      <rect x="934" y="294" width="38" height="46" rx="5" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="3"/>
      <!-- Backplate & spacer -->
      <rect x="940" y="304" width="26" height="8" rx="2" fill="var(--sk-blue-band)"/>
      <!-- Solder terminal -->
      <line x1="953" y1="294" x2="953" y2="278" stroke="var(--sk-navy)" stroke-width="2.5"/>
      <!-- Animated vibrating membrane 2 -->
      <path id="why-crossings-mic-mem2" d="M 939 330 Q 953 330 967 330" fill="none" stroke="var(--sk-accent)" stroke-width="3.8" stroke-linecap="round"/>
    </g>

    <!-- Internal combiner PCB & leads joining into output cable -->
    <rect x="890" y="270" width="74" height="12" rx="3" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="2"/>
    <path d="M 964 276 L 986 276 L 986 300 L 1002 300" fill="none" stroke="var(--sk-navy)" stroke-width="3" stroke-linejoin="round"/>
  </g>

  <!-- 13. Spatial cue geometry (angle arc + label) -->
  <g id="why-crossings-spatial-cue">
    <!-- Capsule array normal reference line (straight down from midpoint x=926, y=356) -->
    <line x1="926" y1="356" x2="926" y2="424" stroke="var(--sk-blue-line)" stroke-width="2.5" stroke-dasharray="7 6" stroke-linecap="round"/>
    <!-- Voice arrival direction ray from midpoint toward mouth -->
    <line x1="926" y1="356" x2="808" y2="386" stroke="var(--sk-navy)" stroke-width="2.8" stroke-dasharray="8 6" stroke-linecap="round"/>
    <!-- Angle arc between capsule axis and voice direction -->
    <path id="why-crossings-spatial-arc" d="M 862 372 A 66 66 0 0 0 926 422" fill="none" stroke="var(--sk-accent)" stroke-width="4.5" stroke-linecap="round"/>
    <!-- Small dots at arc ends -->
    <circle cx="862" cy="372" r="4" fill="var(--sk-accent)"/>
    <circle cx="926" cy="422" r="4" fill="var(--sk-accent)"/>
    <!-- Pointer tick from arc to label plate -->
    <line x1="884" y1="408" x2="862" y2="432" stroke="var(--sk-accent)" stroke-width="2.8" stroke-linecap="round"/>
    <!-- White plate + Spatial cue label -->
    <rect x="708" y="432" width="244" height="54" rx="12" fill="var(--sk-card)" stroke="var(--sk-pale-border)" stroke-width="2.5"/>
    <text x="830" y="472" text-anchor="middle" font-family="inherit" font-weight="650" font-size="40" fill="var(--sk-navy)">Spatial cue</text>
  </g>

  <!-- 14. Shielded cable from roof microphone to signal strip -->
  <g id="why-crossings-cable">
    <!-- Rubber strain relief grommet at console exit -->
    <rect x="1000" y="293" width="12" height="14" rx="3" fill="var(--sk-blue-deep)" stroke="var(--sk-navy)" stroke-width="2.2"/>
    <!-- Main cable path (runs cleanly at x=1014, left of p1/p2 at x=1030) -->
    <path d="M 1012 300 C 1014 300 1014 306 1014 316 L 1014 708 C 1014 720 1020 724 1034 724 L 1106 724" fill="none" stroke="var(--sk-navy)" stroke-width="7.5" stroke-linecap="round" stroke-linejoin="round"/>
    <path d="M 1012 300 C 1014 300 1014 306 1014 316 L 1014 708 C 1014 720 1020 724 1034 724 L 1106 724" fill="none" stroke="var(--sk-blue-line)" stroke-width="2.5" stroke-linecap="round" stroke-linejoin="round"/>
    <!-- Cable mounting P-clips -->
    <rect x="1006" y="422" width="16" height="10" rx="3" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="2"/>
    <rect x="1006" y="618" width="16" height="10" rx="3" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="2"/>
    <!-- Coaxial plug entering strip -->
    <rect x="1094" y="712" width="26" height="24" rx="4" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="3"/>
    <line x1="1102" y1="712" x2="1102" y2="736" stroke="var(--sk-blue-line)" stroke-width="2"/>
    <line x1="1110" y1="712" x2="1110" y2="736" stroke="var(--sk-blue-line)" stroke-width="2"/>
  </g>

  <!-- 15. Unscaled signal strip frame -->
  <g id="why-crossings-strip-frame">
    <rect x="1120" y="648" width="740" height="198" rx="16" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="4" stroke-linejoin="round"/>
    <!-- Inner plot window -->
    <rect x="1142" y="664" width="700" height="116" rx="8" fill="var(--sk-pale)" stroke="var(--sk-pale-border)" stroke-width="2.2"/>
    <!-- Centre line (zero line, unscaled) -->
    <line x1="1142" y1="724" x2="1842" y2="724" stroke="var(--sk-blue-line)" stroke-width="2.5" stroke-dasharray="10 7"/>
    <!-- Small centre-line end markers -->
    <line x1="1142" y1="716" x2="1142" y2="732" stroke="var(--sk-navy)" stroke-width="3"/>
    <line x1="1842" y1="716" x2="1842" y2="732" stroke="var(--sk-navy)" stroke-width="3"/>
  </g>

  <!-- 16. Unscaled signal waveform trace -->
  <g id="why-crossings-strip-trace" clip-path="url(#why-crossings-plot-clip)">
    <!-- Base trace -->
    <path id="why-crossings-wave-base" d="M 1152 708 C 1165 708, 1176 714, 1188 724 C 1212.8 750.7, 1231.2 750.7, 1256 724 C 1278.6 684.0, 1295.4 684.0, 1318 724 C 1334.7 780.0, 1347.3 780.0, 1364 724 C 1381.5 660.0, 1394.5 660.0, 1412 724 C 1428.7 782.7, 1441.3 782.7, 1458 724 C 1476.9 662.7, 1491.1 662.7, 1510 724 C 1529.7 772.0, 1544.3 772.0, 1564 724 C 1585.1 673.3, 1600.9 673.3, 1622 724 C 1641.7 764.0, 1656.3 764.0, 1676 724 C 1697.8 692.0, 1714.2 692.0, 1736 724 C 1757.1 753.3, 1772.9 753.3, 1794 724 C 1806 714, 1818 708, 1832 708" fill="none" stroke="var(--sk-blue-line)" stroke-width="3.2" stroke-linecap="round" stroke-linejoin="round" opacity="0.55"/>
    <!-- Scanned active trace (clipped up to cursorX) -->
    <g clip-path="url(#why-crossings-trace-clip)">
      <path id="why-crossings-wave-active" d="M 1152 708 C 1165 708, 1176 714, 1188 724 C 1212.8 750.7, 1231.2 750.7, 1256 724 C 1278.6 684.0, 1295.4 684.0, 1318 724 C 1334.7 780.0, 1347.3 780.0, 1364 724 C 1381.5 660.0, 1394.5 660.0, 1412 724 C 1428.7 782.7, 1441.3 782.7, 1458 724 C 1476.9 662.7, 1491.1 662.7, 1510 724 C 1529.7 772.0, 1544.3 772.0, 1564 724 C 1585.1 673.3, 1600.9 673.3, 1622 724 C 1641.7 764.0, 1656.3 764.0, 1676 724 C 1697.8 692.0, 1714.2 692.0, 1736 724 C 1757.1 753.3, 1772.9 753.3, 1794 724 C 1806 714, 1818 708, 1832 708" fill="none" stroke="var(--sk-navy)" stroke-width="4" stroke-linecap="round" stroke-linejoin="round"/>
    </g>
  </g>

  <!-- 17. Crossing ticks (Step 2 only: hidden in Step 1) -->
  <g id="why-crossings-strip-ticks" opacity="0">
    <g id="why-crossings-tick-0"><line x1="1188" y1="724" x2="1188" y2="766" stroke="var(--sk-accent)" stroke-width="3.5" stroke-linecap="round"/><circle cx="1188" cy="724" r="5" fill="var(--sk-accent)"/><circle id="why-crossings-ring-0" cx="1188" cy="724" r="9" fill="none" stroke="var(--sk-accent)" stroke-width="2.2" opacity="0"/></g>
    <g id="why-crossings-tick-1"><line x1="1256" y1="724" x2="1256" y2="766" stroke="var(--sk-accent)" stroke-width="3.5" stroke-linecap="round"/><circle cx="1256" cy="724" r="5" fill="var(--sk-accent)"/><circle id="why-crossings-ring-1" cx="1256" cy="724" r="9" fill="none" stroke="var(--sk-accent)" stroke-width="2.2" opacity="0"/></g>
    <g id="why-crossings-tick-2"><line x1="1318" y1="724" x2="1318" y2="766" stroke="var(--sk-accent)" stroke-width="3.5" stroke-linecap="round"/><circle cx="1318" cy="724" r="5" fill="var(--sk-accent)"/><circle id="why-crossings-ring-2" cx="1318" cy="724" r="9" fill="none" stroke="var(--sk-accent)" stroke-width="2.2" opacity="0"/></g>
    <g id="why-crossings-tick-3"><line x1="1364" y1="724" x2="1364" y2="766" stroke="var(--sk-accent)" stroke-width="3.5" stroke-linecap="round"/><circle cx="1364" cy="724" r="5" fill="var(--sk-accent)"/><circle id="why-crossings-ring-3" cx="1364" cy="724" r="9" fill="none" stroke="var(--sk-accent)" stroke-width="2.2" opacity="0"/></g>
    <g id="why-crossings-tick-4"><line x1="1412" y1="724" x2="1412" y2="766" stroke="var(--sk-accent)" stroke-width="3.5" stroke-linecap="round"/><circle cx="1412" cy="724" r="5" fill="var(--sk-accent)"/><circle id="why-crossings-ring-4" cx="1412" cy="724" r="9" fill="none" stroke="var(--sk-accent)" stroke-width="2.2" opacity="0"/></g>
    <g id="why-crossings-tick-5"><line x1="1458" y1="724" x2="1458" y2="766" stroke="var(--sk-accent)" stroke-width="3.5" stroke-linecap="round"/><circle cx="1458" cy="724" r="5" fill="var(--sk-accent)"/><circle id="why-crossings-ring-5" cx="1458" cy="724" r="9" fill="none" stroke="var(--sk-accent)" stroke-width="2.2" opacity="0"/></g>
    <g id="why-crossings-tick-6"><line x1="1510" y1="724" x2="1510" y2="766" stroke="var(--sk-accent)" stroke-width="3.5" stroke-linecap="round"/><circle cx="1510" cy="724" r="5" fill="var(--sk-accent)"/><circle id="why-crossings-ring-6" cx="1510" cy="724" r="9" fill="none" stroke="var(--sk-accent)" stroke-width="2.2" opacity="0"/></g>
    <g id="why-crossings-tick-7"><line x1="1564" y1="724" x2="1564" y2="766" stroke="var(--sk-accent)" stroke-width="3.5" stroke-linecap="round"/><circle cx="1564" cy="724" r="5" fill="var(--sk-accent)"/><circle id="why-crossings-ring-7" cx="1564" cy="724" r="9" fill="none" stroke="var(--sk-accent)" stroke-width="2.2" opacity="0"/></g>
    <g id="why-crossings-tick-8"><line x1="1622" y1="724" x2="1622" y2="766" stroke="var(--sk-accent)" stroke-width="3.5" stroke-linecap="round"/><circle cx="1622" cy="724" r="5" fill="var(--sk-accent)"/><circle id="why-crossings-ring-8" cx="1622" cy="724" r="9" fill="none" stroke="var(--sk-accent)" stroke-width="2.2" opacity="0"/></g>
    <g id="why-crossings-tick-9"><line x1="1676" y1="724" x2="1676" y2="766" stroke="var(--sk-accent)" stroke-width="3.5" stroke-linecap="round"/><circle cx="1676" cy="724" r="5" fill="var(--sk-accent)"/><circle id="why-crossings-ring-9" cx="1676" cy="724" r="9" fill="none" stroke="var(--sk-accent)" stroke-width="2.2" opacity="0"/></g>
    <g id="why-crossings-tick-10"><line x1="1736" y1="724" x2="1736" y2="766" stroke="var(--sk-accent)" stroke-width="3.5" stroke-linecap="round"/><circle cx="1736" cy="724" r="5" fill="var(--sk-accent)"/><circle id="why-crossings-ring-10" cx="1736" cy="724" r="9" fill="none" stroke="var(--sk-accent)" stroke-width="2.2" opacity="0"/></g>
    <g id="why-crossings-tick-11"><line x1="1794" y1="724" x2="1794" y2="766" stroke="var(--sk-accent)" stroke-width="3.5" stroke-linecap="round"/><circle cx="1794" cy="724" r="5" fill="var(--sk-accent)"/><circle id="why-crossings-ring-11" cx="1794" cy="724" r="9" fill="none" stroke="var(--sk-accent)" stroke-width="2.2" opacity="0"/></g>
  </g>

  <!-- 18. Reading cursor moving evenly right -->
  <g id="why-crossings-strip-cursor">
    <line id="why-crossings-cursor-line" x1="1152" y1="664" x2="1152" y2="780" stroke="var(--sk-accent)" stroke-width="3"/>
    <polygon id="why-crossings-cursor-top" points="1144,656 1160,656 1152,666" fill="var(--sk-accent)"/>
    <polygon id="why-crossings-cursor-bot" points="1144,788 1160,788 1152,778" fill="var(--sk-accent)"/>
    <circle id="why-crossings-cursor-dot" cx="1152" cy="708" r="6.5" fill="var(--sk-card)" stroke="var(--sk-accent)" stroke-width="3.5"/>
  </g>

  <!-- 19. Crossing cue label (Step 2 only: hidden in Step 1) -->
  <g id="why-crossings-crossing-label" opacity="0">
    <line x1="1676" y1="768" x2="1676" y2="786" stroke="var(--sk-accent)" stroke-width="2.8" stroke-linecap="round"/>
    <rect x="1520" y="786" width="290" height="52" rx="12" fill="var(--sk-card)" stroke="var(--sk-pale-border)" stroke-width="2.5"/>
    <text x="1665" y="825" text-anchor="middle" font-family="inherit" font-weight="650" font-size="40" fill="var(--sk-navy)">Crossing cue</text>
  </g>

  <!-- 20. Schematic label -->
  <g id="why-crossings-schematic-label">
    <rect x="114" y="250" width="224" height="52" rx="12" fill="var(--sk-card)" stroke="var(--sk-pale-border)" stroke-width="2.5"/>
    <text x="226" y="289" text-anchor="middle" font-family="inherit" font-weight="650" font-size="40" fill="var(--sk-navy)">Schematic</text>
  </g>
</svg>`;

JavaScript
FILE: scene.js
Scene.register('why-crossings', (function () {
  var CROSSINGS = [1188, 1256, 1318, 1364, 1412, 1458, 1510, 1564, 1622, 1676, 1736, 1794];
  var ARCH_AMPS = [-20, 30, -42, 48, -44, 46, -36, 38, -30, 24, -22];
  var X_START = 1152;
  var X_END = 1832;
  var Y_CENTER = 724;
  var SWEEP_PERIOD = 7.5;

  // Voice source (driver mouth) to roof microphone midpoint
  var MOUTH_X = 472;
  var MOUTH_Y = 438;
  var MIC_X = 926;
  var MIC_Y = 330;
  var VOICE_DX = MIC_X - MOUTH_X;
  var VOICE_DY = MIC_Y - MOUTH_Y;
  var VOICE_DIST = Math.sqrt(VOICE_DX * VOICE_DX + VOICE_DY * VOICE_DY);
  var VOICE_ANG = Math.atan2(VOICE_DY, VOICE_DX);

  var currentStep = 1;
  var els = null;

  function clamp(v, lo, hi) {
    return v < lo ? lo : v > hi ? hi : v;
  }

  function waveY(x) {
    if (x <= CROSSINGS[0]) {
      var u0 = clamp((x - X_START) / (CROSSINGS[0] - X_START), 0, 1);
      return Y_CENTER - 16 * Math.cos(0.5 * Math.PI * u0);
    }
    if (x >= CROSSINGS[CROSSINGS.length - 1]) {
      var uLast = clamp((x - CROSSINGS[CROSSINGS.length - 1]) / (X_END - CROSSINGS[CROSSINGS.length - 1]), 0, 1);
      return Y_CENTER - 16 * Math.sin(0.5 * Math.PI * uLast);
    }
    for (var i = 0; i < ARCH_AMPS.length; i++) {
      if (x >= CROSSINGS[i] && x <= CROSSINGS[i + 1]) {
        var u = (x - CROSSINGS[i]) / (CROSSINGS[i + 1] - CROSSINGS[i]);
        return Y_CENTER - ARCH_AMPS[i] * Math.sin(Math.PI * u);
      }
    }
    return Y_CENTER;
  }

  function arcPath(cx, cy, r, aStart, aEnd) {
    var x1 = cx + r * Math.cos(aStart);
    var y1 = cy + r * Math.sin(aStart);
    var x2 = cx + r * Math.cos(aEnd);
    var y2 = cy + r * Math.sin(aEnd);
    return 'M ' + x1.toFixed(1) + ' ' + y1.toFixed(1) +
      ' A ' + r.toFixed(1) + ' ' + r.toFixed(1) + ' 0 0 1 ' +
      x2.toFixed(1) + ' ' + y2.toFixed(1);
  }

  return {
    setup: function (api) {
      var root = api.slide;
      function q(id) {
        return root.querySelector('#why-crossings-' + id);
      }

      var wavefronts = [];
      for (var i = 0; i < 6; i++) {
        wavefronts.push(q('wf-' + i));
      }

      var rainSide = [];
      var rainFront = [];
      for (var r = 0; r < 8; r++) {
        rainSide.push({
          el: q('rs-' + r),
          x0: 190 + (r * 49) % 360,
          y0: 276 + (r * 73) % 240,
          speed: 135 + (r % 3) * 28,
          len: 38 + (r % 2) * 8
        });
        rainFront.push({
          el: q('rf-' + r),
          x0: 760 + (r * 37) % 220,
          y0: 274 + (r * 61) % 230,
          speed: 145 + (r % 3) * 24,
          len: 40 + (r % 2) * 8
        });
      }

      var drops = [];
      var dropSeeds = [
        ['rd-0', 204, 290, 240, 14],
        ['rd-1', 310, 296, 236, 11],
        ['rd-2', 462, 292, 242, 16],
        ['rd-3', 534, 300, 232, 12],
        ['rfd-0', 892, 290, 236, 15],
        ['rfd-1', 942, 296, 230, 13],
        ['rfd-2', 826, 304, 224, 17],
        ['rfd-3', 912, 292, 236, 12]
      ];
      for (var d = 0; d < dropSeeds.length; d++) {
        drops.push({
          el: q(dropSeeds[d][0]),
          x: dropSeeds[d][1],
          yMin: dropSeeds[d][2],
          span: dropSeeds[d][3],
          speed: dropSeeds[d][4],
          phase: d * 1.7
        });
      }

      var ticks = [];
      var rings = [];
      for (var k = 0; k < CROSSINGS.length; k++) {
        ticks.push(q('tick-' + k));
        rings.push(q('ring-' + k));
      }

      els = {
        torso: q('driver-torso'),
        armNear: q('driver-arm-near'),
        wheelTurn: q('wheel-turn'),
        mouthCavity: q('mouth-cavity'),
        mouthUpper: q('mouth-upper'),
        mouthLower: q('mouth-lower'),
        wavefronts: wavefronts,
        mem1: q('mic-mem1'),
        mem2: q('mic-mem2'),
        spatialArc: q('spatial-arc'),
        rainSide: rainSide,
        rainFront: rainFront,
        drops: drops,
        traceClipRect: q('trace-clip-rect'),
        cursorLine: q('cursor-line'),
        cursorTop: q('cursor-top'),
        cursorBot: q('cursor-bot'),
        cursorDot: q('cursor-dot'),
        ticksGroup: q('strip-ticks'),
        ticks: ticks,
        rings: rings,
        crossingLabel: q('crossing-label')
      };
    },

    step: function (n) {
      currentStep = n < 1 ? 1 : n;
    },

    draw: function (api, t) {
      if (!els) return;

      // 1. Quiet background motion: rain streaks & sliding droplets
      var i, item, span, prog, x1, y1;
      for (i = 0; i < els.rainSide.length; i++) {
        item = els.rainSide[i];
        span = 310;
        prog = ((t * item.speed + item.y0) % span);
        y1 = 260 + prog;
        x1 = item.x0 - prog * 0.36;
        if (item.el) {
          item.el.setAttribute('x1', x1.toFixed(1));
          item.el.setAttribute('y1', y1.toFixed(1));
          item.el.setAttribute('x2', (x1 - item.len * 0.36).toFixed(1));
          item.el.setAttribute('y2', (y1 + item.len).toFixed(1));
        }
      }
      for (i = 0; i < els.rainFront.length; i++) {
        item = els.rainFront[i];
        span = 300;
        prog = ((t * item.speed + item.y0) % span);
        y1 = 258 + prog;
        x1 = item.x0 - prog * 0.36;
        if (item.el) {
          item.el.setAttribute('x1', x1.toFixed(1));
          item.el.setAttribute('y1', y1.toFixed(1));
          item.el.setAttribute('x2', (x1 - item.len * 0.36).toFixed(1));
          item.el.setAttribute('y2', (y1 + item.len).toFixed(1));
        }
      }
      for (i = 0; i < els.drops.length; i++) {
        item = els.drops[i];
        var dy = ((t * item.speed + item.phase * 31) % item.span);
        if (item.el) {
          item.el.setAttribute('cy', (item.yMin + dy).toFixed(1));
        }
      }

      // 2. Subtle driver breathing & gentle steering micro-motion
      var breath = Math.sin(t * 1.45);
      if (els.torso) {
        els.torso.setAttribute('transform', 'translate(0 ' + (-1.8 * breath).toFixed(2) + ')');
      }
      var steer = Math.sin(t * 0.72) * 1.4 + Math.sin(t * 1.9) * 0.5;
      if (els.wheelTurn) {
        els.wheelTurn.setAttribute('transform', 'rotate(' + steer.toFixed(2) + ' 662 586)');
      }
      if (els.armNear) {
        els.armNear.setAttribute('transform', 'translate(' + (steer * 0.5).toFixed(2) + ' ' + (-1.2 * breath).toFixed(2) + ')');
      }

      // 3. Driver mouth opening and closing gently in natural speech rhythm
      var speech = 0.5 + 0.32 * Math.sin(t * 5.2) + 0.18 * Math.sin(t * 8.7 + 0.9);
      speech = clamp(speech, 0.08, 1);
      var openPx = 2.0 + speech * 7.5;
      var midY = 439;
      if (els.mouthCavity) {
        els.mouthCavity.setAttribute(
          'd',
          'M 446 ' + (midY - openPx * 0.45).toFixed(1) +
          ' Q 457 ' + (midY - openPx * 0.65).toFixed(1) + ' 464 ' + (midY - openPx * 0.15).toFixed(1) +
          ' Q 457 ' + (midY + openPx * 0.85).toFixed(1) + ' 446 ' + (midY + openPx * 0.35).toFixed(1) + ' Z'
        );
      }
      if (els.mouthUpper) {
        els.mouthUpper.setAttribute(
          'd',
          'M 444 ' + (midY - openPx * 0.42).toFixed(1) +
          ' Q 456 ' + (midY - openPx * 0.72).toFixed(1) + ' 465 ' + (midY - openPx * 0.18).toFixed(1)
        );
      }
      if (els.mouthLower) {
        els.mouthLower.setAttribute(
          'd',
          'M 446 ' + (midY + openPx * 0.35).toFixed(1) +
          ' Q 456 ' + (midY + openPx * 0.92).toFixed(1) + ' 464 ' + (midY + openPx * 0.25).toFixed(1)
        );
      }

      // 4. Curved sound fronts propagating from mouth to two-capsule roof microphone
      var wfCount = els.wavefronts.length;
      var wfRate = 0.38; // fronts traverse full path in ~2.63 s
      var arrival1 = 0;
      var arrival2 = 0;

      for (i = 0; i < wfCount; i++) {
        var f = (t * wfRate + i / wfCount) % 1;
        var r = 34 + f * (VOICE_DIST - 10);
        // Half-angle narrows gently as fronts travel cleanly through cabin
        var halfAng = 0.24 - f * 0.09;
        var op;
        if (f < 0.10) {
          op = f / 0.10;
        } else if (f > 0.86) {
          op = (1 - f) / 0.14;
        } else {
          op = 1;
        }
        var el = els.wavefronts[i];
        if (el) {
          el.setAttribute('d', arcPath(MOUTH_X, MOUTH_Y, r, VOICE_ANG - halfAng, VOICE_ANG + halfAng));
          el.setAttribute('opacity', (op * 0.88).toFixed(3));
          // Subtle accent tint right as a front passes the microphone capsules
          var nearMic = f > 0.76 && f < 0.98;
          el.setAttribute('stroke', nearMic ? 'var(--sk-accent)' : 'var(--sk-blue-mid)');
        }
        // Compute arrival phase at capsule 1 (r ~ 444) and capsule 2 (r ~ 496)
        var d1 = Math.abs(f - 0.84);
        var d2 = Math.abs(f - 0.93);
        if (d1 < 0.08) arrival1 = Math.max(arrival1, 1 - d1 / 0.08);
        if (d2 < 0.08) arrival2 = Math.max(arrival2, 1 - d2 / 0.08);
      }

      // 5. Microphone capsule membranes flexing with slight inter-capsule delay
      var flex1 = Math.sin(t * 20) * (1.2 + arrival1 * 5.2);
      var flex2 = Math.sin(t * 20 - 1.15) * (1.2 + arrival2 * 5.2);
      if (els.mem1) {
        els.mem1.setAttribute('d', 'M 885 330 Q 899 ' + (330 - flex1).toFixed(1) + ' 913 330');
      }
      if (els.mem2) {
        els.mem2.setAttribute('d', 'M 939 330 Q 953 ' + (330 - flex2).toFixed(1) + ' 967 330');
      }
      if (els.spatialArc) {
        var arcW = 4.2 + 1.0 * Math.max(arrival1, arrival2);
        els.spatialArc.setAttribute('stroke-width', arcW.toFixed(2));
      }

      // 6. Signal strip reading cursor moving evenly right (continuous across steps)
      var sweepPhase = (t % SWEEP_PERIOD) / SWEEP_PERIOD;
      var cursorX = X_START + sweepPhase * (X_END - X_START);
      var cursorY = waveY(cursorX);

      if (els.traceClipRect) {
        els.traceClipRect.setAttribute('width', Math.max(0, cursorX - 1142).toFixed(1));
      }
      if (els.cursorLine) {
        els.cursorLine.setAttribute('x1', cursorX.toFixed(1));
        els.cursorLine.setAttribute('x2', cursorX.toFixed(1));
      }
      if (els.cursorTop) {
        els.cursorTop.setAttribute(
          'points',
          (cursorX - 8).toFixed(1) + ',656 ' + (cursorX + 8).toFixed(1) + ',656 ' + cursorX.toFixed(1) + ',666'
        );
      }
      if (els.cursorBot) {
        els.cursorBot.setAttribute(
          'points',
          (cursorX - 8).toFixed(1) + ',788 ' + (cursorX + 8).toFixed(1) + ',788 ' + cursorX.toFixed(1) + ',778'
        );
      }
      if (els.cursorDot) {
        els.cursorDot.setAttribute('cx', cursorX.toFixed(1));
        els.cursorDot.setAttribute('cy', cursorY.toFixed(1));
      }

      // 7. Step 2: crossing ticks drop at every true zero crossing & Crossing cue label appears
      if (currentStep < 2) {
        if (els.ticksGroup) els.ticksGroup.setAttribute('opacity', '0');
        if (els.crossingLabel) els.crossingLabel.setAttribute('opacity', '0');
      } else {
        var dtStep = Math.max(0, t - (api.stepStarted || 0));
        var labelOp = clamp(dtStep / 0.35, 0, 1);
        if (els.ticksGroup) els.ticksGroup.setAttribute('opacity', '1');
        if (els.crossingLabel) els.crossingLabel.setAttribute('opacity', labelOp.toFixed(3));

        var hasCompletedSweep = dtStep >= SWEEP_PERIOD;
        for (i = 0; i < CROSSINGS.length; i++) {
          var cx = CROSSINGS[i];
          var tickEl = els.ticks[i];
          var ringEl = els.rings[i];
          var dist = cursorX - cx;

          var tickOp = 0;
          var dropScale = 0;
          var ringOp = 0;
          var ringR = 8;

          if (dist >= 0) {
            // Cursor has passed this crossing in the current sweep
            var dropProg = clamp(dist / 26, 0, 1);
            tickOp = 1;
            dropScale = 0.25 + 0.75 * dropProg;
            if (dist < 42) {
              var pulse = 1 - dist / 42;
              ringOp = pulse * 0.85;
              ringR = 7 + (1 - pulse) * 11;
            }
          } else if (hasCompletedSweep) {
            // Visible from prior sweep, ready to pulse again when cursor arrives
            tickOp = 0.78;
            dropScale = 1;
          }

          if (tickEl) {
            tickEl.setAttribute('opacity', tickOp.toFixed(3));
            tickEl.setAttribute(
              'transform',
              'translate(0 ' + (Y_CENTER * (1 - dropScale)).toFixed(1) + ') scale(1 ' + dropScale.toFixed(3) + ')'
            );
          }
          if (ringEl) {
            ringEl.setAttribute('opacity', ringOp.toFixed(3));
            ringEl.setAttribute('r', ringR.toFixed(1));
          }
        }
      }
    },

    dispose: function () {
      els = null;
    }
  };
})());

JSON