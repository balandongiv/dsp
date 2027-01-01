const ART = `
<svg id="condition-definition-svg" viewBox="0 236 1920 628" xmlns="http://www.w3.org/2000/svg">
  <defs>
    <clipPath id="condition-definition-shaft-clip">
      <rect x="268" y="525" width="16" height="20"/>
      <rect x="324" y="525" width="18" height="20"/>
      <rect x="402" y="525" width="22" height="20"/>
      <rect x="458" y="525" width="21" height="20"/>
    </clipPath>
    <clipPath id="condition-definition-coupling-clip">
      <rect x="286" y="500" width="36" height="70" rx="3"/>
    </clipPath>
    <clipPath id="condition-definition-disc-clip">
      <rect x="430" y="448" width="20" height="174" rx="2"/>
    </clipPath>
    <clipPath id="condition-definition-new-trace-clip">
      <rect x="996" y="414" width="318" height="98" rx="4"/>
    </clipPath>
    <clipPath id="condition-definition-ref1-trace-clip">
      <rect x="1474" y="414" width="318" height="98" rx="4"/>
    </clipPath>
    <clipPath id="condition-definition-ref2-trace-clip">
      <rect x="1474" y="544" width="318" height="98" rx="4"/>
    </clipPath>
    <clipPath id="condition-definition-ref3-trace-clip">
      <rect x="1474" y="674" width="318" height="98" rx="4"/>
    </clipPath>
  </defs>
  <g transform="translate(48 43) scale(0.95)">

  <g id="condition-definition-ground">
    <line x1="1352" y1="840" x2="1920" y2="840" stroke="var(--sk-pale-border)" stroke-width="2.5" stroke-linecap="round"/>
    <ellipse cx="264" cy="662" rx="236" ry="6" fill="var(--sk-pale-strong)"/>
    <ellipse cx="1594" cy="842" rx="220" ry="6" fill="var(--sk-pale-strong)"/>
  </g>

  <g id="condition-definition-bench">
    <rect x="-4" y="632" width="514" height="24" rx="4" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="4" stroke-linejoin="round"/>
    <rect x="-4" y="649" width="512" height="6" fill="var(--sk-pale-strong)"/>
    <line x1="0" y1="632" x2="504" y2="632" stroke="var(--sk-navy)" stroke-width="4" stroke-linecap="round"/>
    <rect x="130" y="624" width="364" height="8" rx="2" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="2.5" stroke-linejoin="round"/>
    <line x1="36" y1="636" x2="36" y2="649" stroke="var(--sk-pale-border)" stroke-width="2"/>
    <line x1="78" y1="636" x2="78" y2="649" stroke="var(--sk-pale-border)" stroke-width="2"/>
    <circle cx="136" cy="642" r="3" fill="var(--sk-blue-line)"/>
    <circle cx="290" cy="642" r="3" fill="var(--sk-blue-line)"/>
    <circle cx="486" cy="642" r="3" fill="var(--sk-blue-line)"/>
  </g>

  <g id="condition-definition-cable-group">
    <path id="condition-definition-cable-outline" d="M 372 442 C 372 394, 392 374, 428 374 L 836 374 C 868 374, 878 394, 878 428 C 878 452, 882 463, 895 463" fill="none" stroke="var(--sk-navy)" stroke-width="5" stroke-linecap="round" stroke-linejoin="round"/>
    <path d="M 372 442 C 372 394, 392 374, 428 374 L 836 374 C 868 374, 878 394, 878 428 C 878 452, 882 463, 895 463" fill="none" stroke="var(--sk-blue-line)" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"/>
    <rect x="610" y="370" width="8" height="8" rx="2" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="2"/>
    <rect x="752" y="370" width="8" height="8" rx="2" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="2"/>
  </g>

  <g id="condition-definition-motor-rig">
    <g id="condition-definition-caliper-bracket">
      <path d="M 456 462 L 474 462 L 474 616 L 486 616 L 486 624 L 444 624 L 444 616 L 456 616 Z" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="3.5" stroke-linejoin="round"/>
      <line x1="464" y1="472" x2="464" y2="612" stroke="var(--sk-pale-border)" stroke-width="2"/>
      <rect x="448" y="611" width="8" height="5" rx="1" fill="var(--sk-blue-line)" stroke="var(--sk-navy)" stroke-width="2"/>
      <rect x="474" y="611" width="8" height="5" rx="1" fill="var(--sk-blue-line)" stroke="var(--sk-navy)" stroke-width="2"/>
      <path d="M 474 456 L 482 456 C 488 456, 488 472, 482 472 L 474 472 Z" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="3" stroke-linejoin="round"/>
      <circle cx="481" cy="464" r="3.2" fill="#f2f6fb" stroke="var(--sk-navy)" stroke-width="2"/>
    </g>

    <g id="condition-definition-motor">
      <path d="M 144 606 L 168 606 L 168 616 L 172 624 L 138 624 L 142 616 Z" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="3.5" stroke-linejoin="round"/>
      <path d="M 212 606 L 236 606 L 236 616 L 242 624 L 208 624 L 212 616 Z" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="3.5" stroke-linejoin="round"/>
      <rect x="143" y="611" width="8" height="5" rx="1" fill="var(--sk-blue-line)" stroke="var(--sk-navy)" stroke-width="2"/>
      <rect x="228" y="611" width="8" height="5" rx="1" fill="var(--sk-blue-line)" stroke="var(--sk-navy)" stroke-width="2"/>

      <rect x="164" y="432" width="50" height="32" rx="3" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="4" stroke-linejoin="round"/>
      <rect x="158" y="422" width="62" height="11" rx="3" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="4" stroke-linejoin="round"/>
      <rect x="151" y="443" width="13" height="10" rx="2" fill="var(--sk-blue-line)" stroke="var(--sk-navy)" stroke-width="2.5"/>
      <path d="M 151 448 C 143 448, 140 454, 140 462" fill="none" stroke="var(--sk-navy)" stroke-width="3" stroke-linecap="round"/>
      <circle cx="172" cy="446" r="2.8" fill="var(--sk-navy)"/>
      <circle cx="206" cy="446" r="2.8" fill="var(--sk-navy)"/>

      <path d="M 136 468 L 122 472 C 111 478, 108 504, 108 535 C 108 566, 111 592, 122 598 L 136 602 Z" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="4" stroke-linejoin="round"/>
      <path d="M 136 535 L 108 535 C 108 566, 111 592, 122 598 L 136 602 Z" fill="var(--sk-pale-strong)" stroke="none"/>
      <path d="M 136 468 L 122 472 C 111 478, 108 504, 108 535 C 108 566, 111 592, 122 598 L 136 602 Z" fill="none" stroke="var(--sk-navy)" stroke-width="4" stroke-linejoin="round"/>
      <line x1="118" y1="496" x2="118" y2="574" stroke="var(--sk-blue-line)" stroke-width="2.5" stroke-linecap="round"/>
      <line x1="126" y1="484" x2="126" y2="586" stroke="var(--sk-blue-line)" stroke-width="2.5" stroke-linecap="round"/>

      <rect x="136" y="462" width="106" height="146" rx="4" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="4.5" stroke-linejoin="round"/>
      <rect x="138" y="544" width="102" height="62" fill="var(--sk-pale-strong)"/>
      <line x1="146" y1="474" x2="232" y2="474" stroke="var(--sk-blue-line)" stroke-width="2.8" stroke-linecap="round"/>
      <line x1="146" y1="487" x2="232" y2="487" stroke="var(--sk-blue-line)" stroke-width="2.8" stroke-linecap="round"/>
      <line x1="146" y1="500" x2="232" y2="500" stroke="var(--sk-blue-line)" stroke-width="2.8" stroke-linecap="round"/>
      <line x1="146" y1="513" x2="232" y2="513" stroke="var(--sk-blue-line)" stroke-width="2.8" stroke-linecap="round"/>
      <line x1="146" y1="557" x2="232" y2="557" stroke="var(--sk-blue-line)" stroke-width="2.8" stroke-linecap="round"/>
      <line x1="146" y1="570" x2="232" y2="570" stroke="var(--sk-blue-line)" stroke-width="2.8" stroke-linecap="round"/>
      <line x1="146" y1="583" x2="232" y2="583" stroke="var(--sk-blue-line)" stroke-width="2.8" stroke-linecap="round"/>
      <line x1="146" y1="596" x2="232" y2="596" stroke="var(--sk-blue-line)" stroke-width="2.8" stroke-linecap="round"/>

      <rect x="136" y="462" width="10" height="146" rx="2" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="3.5"/>
      <rect x="232" y="462" width="10" height="146" rx="2" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="3.5"/>
      <circle cx="141" cy="472" r="2.8" fill="var(--sk-navy)"/>
      <circle cx="141" cy="598" r="2.8" fill="var(--sk-navy)"/>
      <circle cx="237" cy="472" r="2.8" fill="var(--sk-navy)"/>
      <circle cx="237" cy="598" r="2.8" fill="var(--sk-navy)"/>

      <rect x="168" y="520" width="42" height="29" rx="3" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2.5"/>
      <line x1="175" y1="530" x2="203" y2="530" stroke="var(--sk-pale-border)" stroke-width="2.5" stroke-linecap="round"/>
      <line x1="175" y1="539" x2="196" y2="539" stroke="var(--sk-pale-border)" stroke-width="2.5" stroke-linecap="round"/>

      <path d="M 242 472 L 260 478 C 264 480, 266 496, 266 535 C 266 574, 264 590, 260 592 L 242 598 Z" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="4" stroke-linejoin="round"/>
      <rect x="264" y="516" width="11" height="38" rx="2" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="3"/>
      <line x1="252" y1="492" x2="252" y2="578" stroke="var(--sk-pale-border)" stroke-width="2"/>
    </g>

    <g id="condition-definition-shaft">
      <rect x="268" y="523" width="212" height="24" rx="3" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="4" stroke-linejoin="round"/>
      <g clip-path="url(#condition-definition-shaft-clip)">
        <g id="condition-definition-shaft-marks">
          <rect x="268" y="525" width="212" height="3" fill="var(--sk-blue-line)"/>
          <rect x="268" y="535" width="212" height="4" fill="var(--sk-navy)" opacity="0.28"/>
          <rect x="268" y="545" width="212" height="3" fill="var(--sk-blue-line)"/>
        </g>
        <g id="condition-definition-shaft-marks-gen"></g>
      </g>
      <rect x="268" y="523" width="212" height="24" rx="3" fill="none" stroke="var(--sk-navy)" stroke-width="4" stroke-linejoin="round"/>
    </g>

    <g id="condition-definition-coupling">
      <rect x="284" y="498" width="12" height="74" rx="3" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="4" stroke-linejoin="round"/>
      <rect x="296" y="502" width="16" height="66" rx="2" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="3.5" stroke-linejoin="round"/>
      <rect x="312" y="498" width="12" height="74" rx="3" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="4" stroke-linejoin="round"/>
      <g clip-path="url(#condition-definition-coupling-clip)">
        <g id="condition-definition-coupling-marks">
          <rect x="286" y="501" width="8" height="6" rx="1" fill="var(--sk-navy)"/>
          <rect x="298" y="498" width="12" height="8" rx="1" fill="var(--sk-blue-deep)"/>
          <rect x="314" y="501" width="8" height="6" rx="1" fill="var(--sk-navy)"/>
          <rect x="286" y="519" width="8" height="6" rx="1" fill="var(--sk-navy)"/>
          <rect x="298" y="516" width="12" height="8" rx="1" fill="var(--sk-blue-deep)"/>
          <rect x="314" y="519" width="8" height="6" rx="1" fill="var(--sk-navy)"/>
          <rect x="286" y="537" width="8" height="6" rx="1" fill="var(--sk-navy)"/>
          <rect x="298" y="534" width="12" height="8" rx="1" fill="var(--sk-blue-deep)"/>
          <rect x="314" y="537" width="8" height="6" rx="1" fill="var(--sk-navy)"/>
          <rect x="286" y="555" width="8" height="6" rx="1" fill="var(--sk-navy)"/>
          <rect x="298" y="552" width="12" height="8" rx="1" fill="var(--sk-blue-deep)"/>
          <rect x="314" y="555" width="8" height="6" rx="1" fill="var(--sk-navy)"/>
        </g>
        <g id="condition-definition-coupling-marks-gen"></g>
      </g>
      <rect x="284" y="498" width="40" height="74" rx="3" fill="none" stroke="var(--sk-navy)" stroke-width="4" stroke-linejoin="round"/>
    </g>

    <g id="condition-definition-bearing">
      <path d="M 336 624 L 336 614 L 344 614 L 346 535 C 346 496, 356 476, 372 476 C 388 476, 398 496, 398 535 L 400 614 L 408 614 L 408 624 Z" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="4.5" stroke-linejoin="round"/>
      <path d="M 346 535 L 398 535 L 400 614 L 408 614 L 408 624 L 336 624 L 336 614 L 344 614 Z" fill="var(--sk-pale-strong)"/>
      <path d="M 336 624 L 336 614 L 344 614 L 346 535 C 346 496, 356 476, 372 476 C 388 476, 398 496, 398 535 L 400 614 L 408 614 L 408 624 Z" fill="none" stroke="var(--sk-navy)" stroke-width="4.5" stroke-linejoin="round"/>
      <line x1="346" y1="535" x2="398" y2="535" stroke="var(--sk-navy)" stroke-width="2.5"/>
      <rect x="348" y="485" width="8" height="11" rx="2" fill="var(--sk-blue-line)" stroke="var(--sk-navy)" stroke-width="2.2"/>
      <rect x="388" y="485" width="8" height="11" rx="2" fill="var(--sk-blue-line)" stroke="var(--sk-navy)" stroke-width="2.2"/>
      <rect x="340" y="608" width="9" height="6" rx="1" fill="var(--sk-blue-line)" stroke="var(--sk-navy)" stroke-width="2"/>
      <rect x="395" y="608" width="9" height="6" rx="1" fill="var(--sk-blue-line)" stroke="var(--sk-navy)" stroke-width="2"/>
      <circle cx="372" cy="535" r="21" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="3"/>
      <circle cx="372" cy="535" r="12" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="2.5"/>
      <circle cx="372" cy="535" r="5" fill="var(--sk-pale-strong)"/>
      <rect x="388" y="468" width="7" height="10" rx="1.5" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="2"/>

      <g id="condition-definition-sensor">
        <rect x="361" y="469" width="22" height="7" rx="1.5" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="2.5"/>
        <rect x="364" y="452" width="16" height="17" rx="2" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="2.8"/>
        <line x1="364" y1="459" x2="380" y2="459" stroke="var(--sk-navy)" stroke-width="1.8"/>
        <rect x="368" y="441" width="8" height="11" rx="1.5" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="2.2"/>
      </g>
    </g>

    <g id="condition-definition-brake-disc">
      <rect x="421" y="512" width="7" height="46" rx="2" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="3"/>
      <rect x="452" y="512" width="7" height="46" rx="2" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="3"/>
      <rect x="428" y="446" width="24" height="178" rx="3" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="4.5" stroke-linejoin="round"/>
      <g clip-path="url(#condition-definition-disc-clip)">
        <g id="condition-definition-disc-marks">
          <rect x="433" y="434" width="14" height="7" rx="2" fill="var(--sk-navy)" opacity="0.55"/>
          <rect x="433" y="456" width="14" height="7" rx="2" fill="var(--sk-navy)" opacity="0.55"/>
          <rect x="433" y="478" width="14" height="7" rx="2" fill="var(--sk-navy)" opacity="0.55"/>
          <rect x="433" y="500" width="14" height="7" rx="2" fill="var(--sk-navy)" opacity="0.55"/>
          <rect x="433" y="522" width="14" height="7" rx="2" fill="var(--sk-navy)" opacity="0.55"/>
          <rect x="433" y="544" width="14" height="7" rx="2" fill="var(--sk-navy)" opacity="0.55"/>
          <rect x="433" y="566" width="14" height="7" rx="2" fill="var(--sk-navy)" opacity="0.55"/>
          <rect x="433" y="588" width="14" height="7" rx="2" fill="var(--sk-navy)" opacity="0.55"/>
          <rect x="433" y="610" width="14" height="7" rx="2" fill="var(--sk-navy)" opacity="0.55"/>
          <rect x="433" y="632" width="14" height="7" rx="2" fill="var(--sk-navy)" opacity="0.55"/>
        </g>
        <g id="condition-definition-disc-marks-gen"></g>
      </g>
      <rect x="428" y="446" width="24" height="178" rx="3" fill="none" stroke="var(--sk-navy)" stroke-width="4.5" stroke-linejoin="round"/>
      <line x1="428" y1="535" x2="452" y2="535" stroke="var(--sk-blue-line)" stroke-width="2"/>

      <g id="condition-definition-caliper">
        <rect x="421" y="449" width="7" height="36" rx="1.5" fill="var(--sk-blue-deep)" stroke="var(--sk-navy)" stroke-width="2.5"/>
        <rect x="452" y="449" width="7" height="36" rx="1.5" fill="var(--sk-blue-deep)" stroke="var(--sk-navy)" stroke-width="2.5"/>
        <path d="M 412 434 C 412 428, 417 424, 424 424 L 456 424 C 463 424, 468 428, 468 434 L 468 480 C 468 484, 464 486, 459 486 L 456 486 L 456 446 L 424 446 L 424 486 L 421 486 C 416 486, 412 484, 412 480 Z" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="4" stroke-linejoin="round"/>
        <line x1="424" y1="435" x2="456" y2="435" stroke="var(--sk-pale-border)" stroke-width="2.5" stroke-linecap="round"/>
        <circle cx="440" cy="435" r="4" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="2"/>
        <rect x="436" y="416" width="8" height="8" rx="1.5" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="2.5"/>
      </g>
    </g>

    <g id="condition-definition-cw-arrow">
      <path d="M 482 503 C 503 508, 505 556, 486 565" fill="none" stroke="var(--sk-blue-line)" stroke-width="4" stroke-linecap="round"/>
      <polygon points="481,568 492,556 496,568" fill="var(--sk-blue-line)" stroke="var(--sk-blue-line)" stroke-width="2" stroke-linejoin="round"/>
    </g>
  </g>

  <g id="condition-definition-tag-pendulum">
    <path id="condition-definition-tag-string" d="M 481 464 C 504 470, 520 500, 540 518" fill="none" stroke="var(--sk-navy)" stroke-width="3.5" stroke-linecap="round"/>
    <path d="M 481 464 C 498 486, 514 510, 540 524" fill="none" stroke="var(--sk-navy)" stroke-width="2.5" stroke-linecap="round" opacity="0.7"/>
    <circle cx="481" cy="464" r="4" fill="var(--sk-navy)"/>

    <g id="condition-definition-hero-tag">
      <polygon points="524,424 562,392 850,392 858,400 858,644 850,652 562,652 524,620" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="4.5" stroke-linejoin="round"/>
      <polygon points="532,428 566,400 845,400 850,405 850,639 845,644 566,644 532,616" fill="none" stroke="var(--sk-pale-border)" stroke-width="2" stroke-linejoin="round"/>

      <circle cx="546" cy="521" r="13" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="2.5"/>
      <circle cx="546" cy="521" r="7.5" fill="#f2f6fb" stroke="var(--sk-navy)" stroke-width="2.5"/>

      <line x1="576" y1="458" x2="840" y2="458" stroke="var(--sk-pale-border)" stroke-width="2" stroke-linecap="round"/>
      <line x1="576" y1="520" x2="840" y2="520" stroke="var(--sk-pale-border)" stroke-width="2" stroke-linecap="round"/>
      <line x1="576" y1="582" x2="840" y2="582" stroke="var(--sk-pale-border)" stroke-width="2" stroke-linecap="round"/>

      <text x="578" y="442" font-family="inherit" font-weight="650" font-size="43" fill="var(--sk-navy)">Speed</text>
      <g id="condition-definition-tag-speed-icon" transform="translate(814 428)">
        <circle cx="0" cy="0" r="17" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="3"/>
        <line x1="-13" y1="0" x2="-9" y2="0" stroke="var(--sk-navy)" stroke-width="2.5" stroke-linecap="round"/>
        <line x1="0" y1="-13" x2="0" y2="-9" stroke="var(--sk-navy)" stroke-width="2.5" stroke-linecap="round"/>
        <line x1="9" y1="0" x2="13" y2="0" stroke="var(--sk-navy)" stroke-width="2.5" stroke-linecap="round"/>
        <line x1="0" y1="0" x2="9" y2="-9" stroke="var(--sk-navy)" stroke-width="3.5" stroke-linecap="round"/>
        <circle cx="0" cy="0" r="3.2" fill="var(--sk-navy)"/>
      </g>

      <text x="578" y="504" font-family="inherit" font-weight="650" font-size="43" fill="var(--sk-navy)">Load</text>
      <g id="condition-definition-tag-load-icon" transform="translate(814 490)">
        <rect x="-17" y="-14" width="34" height="7" rx="2" fill="var(--sk-card)" stroke="var(--sk-pale-border)" stroke-width="2"/>
        <rect x="-17" y="-3" width="34" height="7" rx="2" fill="var(--sk-navy)" stroke="var(--sk-navy)" stroke-width="1.5"/>
        <rect x="-17" y="8" width="34" height="7" rx="2" fill="var(--sk-navy)" stroke="var(--sk-navy)" stroke-width="1.5"/>
      </g>

      <text x="578" y="566" font-family="inherit" font-weight="650" font-size="43" fill="var(--sk-navy)">Machine</text>
      <g id="condition-definition-tag-machine-icon" transform="translate(814 552)">
        <rect x="-9" y="-14" width="12" height="6" rx="1" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="2.2"/>
        <rect x="-17" y="-8" width="28" height="19" rx="3" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="2.8" stroke-linejoin="round"/>
        <line x1="-12" y1="-2" x2="6" y2="-2" stroke="var(--sk-blue-line)" stroke-width="2" stroke-linecap="round"/>
        <line x1="-12" y1="4" x2="6" y2="4" stroke="var(--sk-blue-line)" stroke-width="2" stroke-linecap="round"/>
        <rect x="11" y="-1" width="9" height="5" rx="1" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="2.2"/>
        <line x1="-12" y1="11" x2="-12" y2="15" stroke="var(--sk-navy)" stroke-width="3" stroke-linecap="round"/>
        <line x1="6" y1="11" x2="6" y2="15" stroke="var(--sk-navy)" stroke-width="3" stroke-linecap="round"/>
      </g>

      <text x="578" y="628" font-family="inherit" font-weight="650" font-size="43" fill="var(--sk-navy)">Baseline</text>
      <g id="condition-definition-tag-baseline-accent" opacity="0">
        <rect x="789" y="594" width="50" height="39" rx="8" fill="var(--sk-accent-soft)" stroke="var(--sk-accent)" stroke-width="3"/>
      </g>
      <g id="condition-definition-tag-baseline-icon" transform="translate(814 614)">
        <line x1="-18" y1="9" x2="18" y2="9" stroke="var(--sk-pale-border)" stroke-width="2.5" stroke-dasharray="4 3" stroke-linecap="round"/>
        <path d="M -18 0 L -8 0 L -4 -11 L 1 9 L 6 -4 L 10 0 L 18 0" fill="none" stroke="var(--sk-navy)" stroke-width="3" stroke-linecap="round" stroke-linejoin="round"/>
      </g>
    </g>
  </g>

  <g id="condition-definition-rack">
    <rect x="1390" y="398" width="410" height="426" fill="var(--sk-pale)" stroke="var(--sk-pale-border)" stroke-width="2"/>
    <rect x="1390" y="408" width="408" height="110" fill="var(--sk-pale-strong)" opacity="0.55"/>
    <rect x="1390" y="538" width="408" height="110" fill="var(--sk-pale-strong)" opacity="0.55"/>
    <rect x="1390" y="668" width="408" height="110" fill="var(--sk-pale-strong)" opacity="0.55"/>

    <rect x="1376" y="398" width="14" height="14" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="3.5" stroke-linejoin="round"/>
    <rect x="1376" y="516" width="14" height="24" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="3.5" stroke-linejoin="round"/>
    <rect x="1376" y="646" width="14" height="24" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="3.5" stroke-linejoin="round"/>
    <rect x="1376" y="776" width="14" height="48" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="3.5" stroke-linejoin="round"/>

    <rect x="1376" y="516" width="432" height="10" rx="2" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="3" stroke-linejoin="round"/>
    <rect x="1376" y="646" width="432" height="10" rx="2" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="3" stroke-linejoin="round"/>
    <rect x="1376" y="776" width="432" height="10" rx="2" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="3" stroke-linejoin="round"/>

    <rect x="1798" y="398" width="14" height="426" rx="2" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="4" stroke-linejoin="round"/>
    <circle cx="1805" cy="463" r="2.8" fill="var(--sk-navy)"/>
    <circle cx="1805" cy="593" r="2.8" fill="var(--sk-navy)"/>
    <circle cx="1805" cy="723" r="2.8" fill="var(--sk-navy)"/>

    <rect x="1376" y="382" width="436" height="16" rx="4" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="4" stroke-linejoin="round"/>
    <line x1="1392" y1="390" x2="1796" y2="390" stroke="var(--sk-pale-border)" stroke-width="2" stroke-linecap="round"/>

    <rect x="1376" y="806" width="436" height="20" rx="3" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="4" stroke-linejoin="round"/>
    <rect x="1398" y="826" width="38" height="14" rx="3" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="3.5" stroke-linejoin="round"/>
    <rect x="1752" y="826" width="38" height="14" rx="3" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="3.5" stroke-linejoin="round"/>
  </g>

  <g id="condition-definition-dock">
    <rect x="906" y="646" width="470" height="10" rx="2" fill="var(--sk-pale-strong)" stroke="var(--sk-pale-border)" stroke-width="2"/>
    <rect id="condition-definition-dock-outline" x="906" y="540" width="412" height="106" rx="10" fill="none" stroke="var(--sk-pale-border)" stroke-width="3" stroke-dasharray="10 8"/>
    <line x1="992" y1="548" x2="992" y2="638" stroke="var(--sk-pale-border)" stroke-width="2" stroke-dasharray="6 6"/>
    <line x1="1006" y1="593" x2="1308" y2="593" stroke="var(--sk-pale-border)" stroke-width="2" stroke-dasharray="6 8"/>
    <g id="condition-definition-slide-guides">
      <polyline points="1364,579 1350,593 1364,607" fill="none" stroke="var(--sk-pale-border)" stroke-width="3.5" stroke-linecap="round" stroke-linejoin="round"/>
      <polyline points="1344,579 1330,593 1344,607" fill="none" stroke="var(--sk-pale-border)" stroke-width="3.5" stroke-linecap="round" stroke-linejoin="round"/>
    </g>
  </g>

  <g id="condition-definition-ref-strip-1">
    <path d="M 1394 410 L 1786 410 Q 1796 410 1796 420 L 1796 506 Q 1796 516 1786 516 L 1394 516 L 1384 506 L 1384 420 Z" fill="var(--sk-card)" stroke="var(--sk-blue-line)" stroke-width="3.5" stroke-linejoin="round"/>
    <path d="M 1394 410 L 1470 410 L 1470 516 L 1394 516 L 1384 506 L 1384 420 Z" fill="var(--sk-pale)" stroke="none"/>
    <line x1="1470" y1="412" x2="1470" y2="514" stroke="var(--sk-blue-line)" stroke-width="2.5"/>
    <circle cx="1398" cy="463" r="4.5" fill="#f2f6fb" stroke="var(--sk-blue-line)" stroke-width="2"/>
    <line x1="1414" y1="447" x2="1460" y2="447" stroke="var(--sk-pale-border)" stroke-width="1.8" stroke-linecap="round"/>
    <line x1="1414" y1="479" x2="1460" y2="479" stroke="var(--sk-pale-border)" stroke-width="1.8" stroke-linecap="round"/>

    <g transform="translate(1437 431)">
      <circle cx="0" cy="0" r="11" fill="var(--sk-card)" stroke="var(--sk-blue-line)" stroke-width="2.5"/>
      <line x1="-8" y1="0" x2="-5" y2="0" stroke="var(--sk-blue-line)" stroke-width="2" stroke-linecap="round"/>
      <line x1="0" y1="-8" x2="0" y2="-5" stroke="var(--sk-blue-line)" stroke-width="2" stroke-linecap="round"/>
      <line x1="5" y1="0" x2="8" y2="0" stroke="var(--sk-blue-line)" stroke-width="2" stroke-linecap="round"/>
      <line x1="0" y1="0" x2="-6" y2="-6" stroke="var(--sk-blue-line)" stroke-width="2.8" stroke-linecap="round"/>
      <circle cx="0" cy="0" r="2.2" fill="var(--sk-blue-line)"/>
    </g>
    <g transform="translate(1437 463)">
      <rect x="-13" y="-9" width="26" height="5" rx="1.5" fill="var(--sk-card)" stroke="var(--sk-pale-border)" stroke-width="1.8"/>
      <rect x="-13" y="-2" width="26" height="5" rx="1.5" fill="var(--sk-navy)"/>
      <rect x="-13" y="5" width="26" height="5" rx="1.5" fill="var(--sk-navy)"/>
    </g>
    <g transform="translate(1437 495)">
      <rect x="-7" y="-10" width="9" height="4" rx="1" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="1.8"/>
      <rect x="-13" y="-6" width="22" height="14" rx="2" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="2.2" stroke-linejoin="round"/>
      <rect x="9" y="-1" width="6" height="4" rx="1" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="1.8"/>
      <line x1="-9" y1="8" x2="-9" y2="11" stroke="var(--sk-navy)" stroke-width="2.2" stroke-linecap="round"/>
      <line x1="5" y1="8" x2="5" y2="11" stroke="var(--sk-navy)" stroke-width="2.2" stroke-linecap="round"/>
    </g>

    <line x1="1474" y1="463" x2="1792" y2="463" stroke="var(--sk-pale-border)" stroke-width="2" stroke-dasharray="6 5"/>
    <g clip-path="url(#condition-definition-ref1-trace-clip)">
      <path id="condition-definition-ref1-trace-path" d="M 1474 463 L 1488 461 L 1502 465 L 1516 461 L 1524 446 L 1530 434 L 1536 490 L 1543 441 L 1550 480 L 1558 450 L 1567 472 L 1577 458 L 1588 466 L 1602 461 L 1616 465 L 1630 462 L 1644 465 L 1658 460 L 1672 464 L 1684 452 L 1690 432 L 1696 492 L 1703 440 L 1711 482 L 1719 449 L 1728 473 L 1738 457 L 1750 467 L 1764 461 L 1778 465 L 1792 463" fill="none" stroke="var(--sk-blue-line)" stroke-width="2.8" stroke-linecap="round" stroke-linejoin="round"/>
      <g id="condition-definition-ref1-trace-dynamic"></g>
    </g>
    <path d="M 1394 410 L 1786 410 Q 1796 410 1796 420 L 1796 506 Q 1796 516 1786 516 L 1394 516 L 1384 506 L 1384 420 Z" fill="none" stroke="var(--sk-blue-line)" stroke-width="3.5" stroke-linejoin="round"/>
  </g>

  <g id="condition-definition-ref-strip-3">
    <path d="M 1394 670 L 1786 670 Q 1796 670 1796 680 L 1796 766 Q 1796 776 1786 776 L 1394 776 L 1384 766 L 1384 680 Z" fill="var(--sk-card)" stroke="var(--sk-blue-line)" stroke-width="3.5" stroke-linejoin="round"/>
    <path d="M 1394 670 L 1470 670 L 1470 776 L 1394 776 L 1384 766 L 1384 680 Z" fill="var(--sk-pale)" stroke="none"/>
    <line x1="1470" y1="672" x2="1470" y2="774" stroke="var(--sk-blue-line)" stroke-width="2.5"/>
    <circle cx="1398" cy="723" r="4.5" fill="#f2f6fb" stroke="var(--sk-blue-line)" stroke-width="2"/>
    <line x1="1414" y1="707" x2="1460" y2="707" stroke="var(--sk-pale-border)" stroke-width="1.8" stroke-linecap="round"/>
    <line x1="1414" y1="739" x2="1460" y2="739" stroke="var(--sk-pale-border)" stroke-width="1.8" stroke-linecap="round"/>

    <g transform="translate(1437 691)">
      <circle cx="0" cy="0" r="11" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2.5"/>
      <line x1="-8" y1="0" x2="-5" y2="0" stroke="var(--sk-navy)" stroke-width="2" stroke-linecap="round"/>
      <line x1="0" y1="-8" x2="0" y2="-5" stroke="var(--sk-navy)" stroke-width="2" stroke-linecap="round"/>
      <line x1="5" y1="0" x2="8" y2="0" stroke="var(--sk-navy)" stroke-width="2" stroke-linecap="round"/>
      <line x1="0" y1="0" x2="6" y2="-6" stroke="var(--sk-navy)" stroke-width="2.8" stroke-linecap="round"/>
      <circle cx="0" cy="0" r="2.2" fill="var(--sk-navy)"/>
    </g>
    <g transform="translate(1437 723)">
      <rect x="-13" y="-9" width="26" height="5" rx="1.5" fill="var(--sk-blue-line)"/>
      <rect x="-13" y="-2" width="26" height="5" rx="1.5" fill="var(--sk-blue-line)"/>
      <rect x="-13" y="5" width="26" height="5" rx="1.5" fill="var(--sk-blue-line)"/>
    </g>
    <g transform="translate(1437 755)">
      <rect x="-3" y="-12" width="6" height="5" rx="1" fill="var(--sk-pale-strong)" stroke="var(--sk-blue-line)" stroke-width="1.8"/>
      <circle cx="0" cy="-1" r="8.5" fill="var(--sk-pale-strong)" stroke="var(--sk-blue-line)" stroke-width="2.2"/>
      <circle cx="0" cy="-1" r="3" fill="var(--sk-card)" stroke="var(--sk-blue-line)" stroke-width="1.8"/>
      <line x1="-11" y1="9" x2="11" y2="9" stroke="var(--sk-blue-line)" stroke-width="2.5" stroke-linecap="round"/>
    </g>

    <line x1="1474" y1="723" x2="1792" y2="723" stroke="var(--sk-pale-border)" stroke-width="2" stroke-dasharray="6 5"/>
    <g clip-path="url(#condition-definition-ref3-trace-clip)">
      <path id="condition-definition-ref3-trace-path" d="M 1474 723 L 1482 695 L 1490 752 L 1498 690 L 1506 755 L 1515 696 L 1524 748 L 1532 688 L 1540 756 L 1548 698 L 1556 750 L 1564 692 L 1572 754 L 1581 694 L 1590 749 L 1598 689 L 1606 758 L 1615 694 L 1624 750 L 1632 691 L 1640 754 L 1649 697 L 1658 748 L 1666 689 L 1674 755 L 1682 694 L 1690 751 L 1699 691 L 1708 756 L 1716 695 L 1724 749 L 1732 690 L 1740 754 L 1749 696 L 1758 750 L 1766 689 L 1774 755 L 1783 696 L 1792 723" fill="none" stroke="var(--sk-blue-line)" stroke-width="2.8" stroke-linecap="round" stroke-linejoin="round"/>
      <g id="condition-definition-ref3-trace-dynamic"></g>
    </g>
    <path d="M 1394 670 L 1786 670 Q 1796 670 1796 680 L 1796 766 Q 1796 776 1786 776 L 1394 776 L 1384 766 L 1384 680 Z" fill="none" stroke="var(--sk-blue-line)" stroke-width="3.5" stroke-linejoin="round"/>
  </g>

  <g id="condition-definition-new-record">
    <rect x="894" y="455" width="12" height="16" rx="2" fill="var(--sk-blue-line)" stroke="var(--sk-navy)" stroke-width="2.5"/>
    <rect x="906" y="410" width="412" height="106" rx="10" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="4" stroke-linejoin="round"/>
    <path d="M 916 410 L 992 410 L 992 516 L 916 516 Q 906 516 906 506 L 906 420 Q 906 410 916 410 Z" fill="var(--sk-pale-strong)"/>
    <line x1="992" y1="412" x2="992" y2="514" stroke="var(--sk-navy)" stroke-width="2.5"/>
    <line x1="934" y1="447" x2="982" y2="447" stroke="var(--sk-pale-border)" stroke-width="1.8" stroke-linecap="round"/>
    <line x1="934" y1="479" x2="982" y2="479" stroke="var(--sk-pale-border)" stroke-width="1.8" stroke-linecap="round"/>

    <g transform="translate(959 431)">
      <circle cx="0" cy="0" r="11" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2.5"/>
      <line x1="-8" y1="0" x2="-5" y2="0" stroke="var(--sk-navy)" stroke-width="2" stroke-linecap="round"/>
      <line x1="0" y1="-8" x2="0" y2="-5" stroke="var(--sk-navy)" stroke-width="2" stroke-linecap="round"/>
      <line x1="5" y1="0" x2="8" y2="0" stroke="var(--sk-navy)" stroke-width="2" stroke-linecap="round"/>
      <line x1="0" y1="0" x2="6" y2="-6" stroke="var(--sk-navy)" stroke-width="2.8" stroke-linecap="round"/>
      <circle cx="0" cy="0" r="2.2" fill="var(--sk-navy)"/>
    </g>
    <g transform="translate(959 463)">
      <rect x="-13" y="-9" width="26" height="5" rx="1.5" fill="var(--sk-card)" stroke="var(--sk-pale-border)" stroke-width="1.8"/>
      <rect x="-13" y="-2" width="26" height="5" rx="1.5" fill="var(--sk-navy)"/>
      <rect x="-13" y="5" width="26" height="5" rx="1.5" fill="var(--sk-navy)"/>
    </g>
    <g transform="translate(959 495)">
      <rect x="-7" y="-10" width="9" height="4" rx="1" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="1.8"/>
      <rect x="-13" y="-6" width="22" height="14" rx="2" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="2.2" stroke-linejoin="round"/>
      <rect x="9" y="-1" width="6" height="4" rx="1" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="1.8"/>
      <line x1="-9" y1="8" x2="-9" y2="11" stroke="var(--sk-navy)" stroke-width="2.2" stroke-linecap="round"/>
      <line x1="5" y1="8" x2="5" y2="11" stroke="var(--sk-navy)" stroke-width="2.2" stroke-linecap="round"/>
    </g>

    <line x1="996" y1="463" x2="1314" y2="463" stroke="var(--sk-pale-border)" stroke-width="2" stroke-dasharray="6 5"/>
    <g clip-path="url(#condition-definition-new-trace-clip)">
      <path id="condition-definition-new-trace-path" d="M 996 463 L 1004 461 L 1012 465 L 1020 462 L 1028 465 L 1034 456 L 1038 440 L 1042 426 L 1046 496 L 1051 438 L 1056 485 L 1062 448 L 1068 474 L 1075 456 L 1082 468 L 1090 460 L 1096 463 L 1104 466 L 1112 460 L 1120 465 L 1128 462 L 1136 466 L 1141 452 L 1145 434 L 1149 498 L 1154 432 L 1159 488 L 1165 446 L 1171 476 L 1178 455 L 1185 469 L 1193 460 L 1201 464 L 1209 461 L 1217 466 L 1225 461 L 1233 465 L 1241 459 L 1246 446 L 1250 430 L 1254 495 L 1259 437 L 1264 484 L 1270 448 L 1276 475 L 1283 456 L 1290 468 L 1298 461 L 1306 465 L 1314 463" fill="none" stroke="var(--sk-blue-mid)" stroke-width="3" stroke-linecap="round" stroke-linejoin="round"/>
      <g id="condition-definition-new-trace-dynamic"></g>
    </g>
    <rect x="906" y="410" width="412" height="106" rx="10" fill="none" stroke="var(--sk-navy)" stroke-width="4" stroke-linejoin="round"/>

    <g id="condition-definition-new-cursor">
      <line x1="1096" y1="414" x2="1096" y2="512" stroke="var(--sk-accent)" stroke-width="4" stroke-linecap="round"/>
      <polygon points="1088,402 1104,402 1096,414" fill="var(--sk-accent)"/>
      <polygon points="1088,524 1104,524 1096,512" fill="var(--sk-accent)"/>
      <circle id="condition-definition-new-cursor-dot" cx="1096" cy="463" r="6" fill="var(--sk-accent)" stroke="var(--sk-card)" stroke-width="2"/>
    </g>
  </g>

  <g id="condition-definition-cursor-sync-link" opacity="0">
    <line x1="1096" y1="516" x2="1096" y2="540" stroke="var(--sk-accent)" stroke-width="3.5" stroke-dasharray="5 5" stroke-linecap="round"/>
  </g>

  <g id="condition-definition-ref-strip-2" transform="translate(0 0)">
    <path d="M 1394 540 L 1786 540 Q 1796 540 1796 550 L 1796 636 Q 1796 646 1786 646 L 1394 646 L 1384 636 L 1384 550 Z" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="4" stroke-linejoin="round"/>
    <path id="condition-definition-ref2-tag-bg" d="M 1394 540 L 1470 540 L 1470 646 L 1394 646 L 1384 636 L 1384 550 Z" fill="var(--sk-pale)"/>
    <line x1="1470" y1="542" x2="1470" y2="644" stroke="var(--sk-navy)" stroke-width="2.5"/>
    <circle cx="1398" cy="593" r="4.5" fill="#f2f6fb" stroke="var(--sk-navy)" stroke-width="2"/>
    <line x1="1414" y1="577" x2="1460" y2="577" stroke="var(--sk-pale-border)" stroke-width="1.8" stroke-linecap="round"/>
    <line x1="1414" y1="609" x2="1460" y2="609" stroke="var(--sk-pale-border)" stroke-width="1.8" stroke-linecap="round"/>

    <g transform="translate(1437 561)">
      <circle cx="0" cy="0" r="11" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2.5"/>
      <line x1="-8" y1="0" x2="-5" y2="0" stroke="var(--sk-navy)" stroke-width="2" stroke-linecap="round"/>
      <line x1="0" y1="-8" x2="0" y2="-5" stroke="var(--sk-navy)" stroke-width="2" stroke-linecap="round"/>
      <line x1="5" y1="0" x2="8" y2="0" stroke="var(--sk-navy)" stroke-width="2" stroke-linecap="round"/>
      <line x1="0" y1="0" x2="6" y2="-6" stroke="var(--sk-navy)" stroke-width="2.8" stroke-linecap="round"/>
      <circle cx="0" cy="0" r="2.2" fill="var(--sk-navy)"/>
    </g>
    <g transform="translate(1437 593)">
      <rect x="-13" y="-9" width="26" height="5" rx="1.5" fill="var(--sk-card)" stroke="var(--sk-pale-border)" stroke-width="1.8"/>
      <rect x="-13" y="-2" width="26" height="5" rx="1.5" fill="var(--sk-navy)"/>
      <rect x="-13" y="5" width="26" height="5" rx="1.5" fill="var(--sk-navy)"/>
    </g>
    <g transform="translate(1437 625)">
      <rect x="-7" y="-10" width="9" height="4" rx="1" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="1.8"/>
      <rect x="-13" y="-6" width="22" height="14" rx="2" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="2.2" stroke-linejoin="round"/>
      <rect x="9" y="-1" width="6" height="4" rx="1" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="1.8"/>
      <line x1="-9" y1="8" x2="-9" y2="11" stroke="var(--sk-navy)" stroke-width="2.2" stroke-linecap="round"/>
      <line x1="5" y1="8" x2="5" y2="11" stroke="var(--sk-navy)" stroke-width="2.2" stroke-linecap="round"/>
    </g>

    <line x1="1474" y1="593" x2="1792" y2="593" stroke="var(--sk-pale-border)" stroke-width="2" stroke-dasharray="6 5"/>
    <g clip-path="url(#condition-definition-ref2-trace-clip)">
      <path id="condition-definition-ref2-trace-path" d="M 1474 593 L 1482 591 L 1490 595 L 1498 592 L 1506 594 L 1512 587 L 1516 575 L 1520 564 L 1524 619 L 1529 573 L 1534 610 L 1540 581 L 1546 602 L 1553 587 L 1560 597 L 1568 590 L 1574 593 L 1582 595 L 1590 591 L 1598 595 L 1606 592 L 1614 595 L 1619 584 L 1623 570 L 1627 620 L 1632 569 L 1637 613 L 1643 580 L 1649 603 L 1656 587 L 1663 598 L 1671 591 L 1679 594 L 1687 591 L 1695 595 L 1703 591 L 1711 595 L 1719 590 L 1724 580 L 1728 567 L 1732 618 L 1737 572 L 1742 609 L 1748 581 L 1754 602 L 1761 587 L 1768 597 L 1776 591 L 1784 595 L 1792 593" fill="none" stroke="var(--sk-blue-mid)" stroke-width="3" stroke-linecap="round" stroke-linejoin="round"/>
      <g id="condition-definition-ref2-trace-dynamic"></g>
    </g>
    <path id="condition-definition-ref2-frame" d="M 1394 540 L 1786 540 Q 1796 540 1796 550 L 1796 636 Q 1796 646 1786 646 L 1394 646 L 1384 636 L 1384 550 Z" fill="none" stroke="var(--sk-navy)" stroke-width="4" stroke-linejoin="round"/>
    <path id="condition-definition-ref2-accent-frame" d="M 1394 540 L 1786 540 Q 1796 540 1796 550 L 1796 636 Q 1796 646 1786 646 L 1394 646 L 1384 636 L 1384 550 Z" fill="none" stroke="var(--sk-accent)" stroke-width="4.5" stroke-linejoin="round" opacity="0"/>

    <g id="condition-definition-ref2-cursor" opacity="0">
      <line x1="1574" y1="544" x2="1574" y2="642" stroke="var(--sk-accent)" stroke-width="4" stroke-linecap="round"/>
      <polygon points="1566,532 1582,532 1574,544" fill="var(--sk-accent)"/>
      <polygon points="1566,654 1582,654 1574,642" fill="var(--sk-accent)"/>
      <circle id="condition-definition-ref2-cursor-dot" cx="1574" cy="593" r="6" fill="var(--sk-accent)" stroke="var(--sk-card)" stroke-width="2"/>
    </g>
  </g>

  <g id="condition-definition-dynamic-layer"></g>
  </g>
</svg>
`;
