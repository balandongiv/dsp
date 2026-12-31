JavaScript
FILE: scene.svg.js
const ART = `<svg viewBox="0 236 1920 628" width="1920" height="628" xmlns="http://www.w3.org/2000/svg">
  <defs>
    <clipPath id="cell-lead-pack-clip">
      <rect x="424" y="578" width="500" height="66" rx="8"/>
    </clipPath>
    <clipPath id="cell-lead-coolant-clip">
      <rect x="434" y="632" width="460" height="10" rx="4"/>
    </clipPath>
    <clipPath id="cell-lead-glass-clip">
      <path d="M402 504 L496 436 L752 436 L904 504 Z"/>
    </clipPath>
  </defs>

  <g id="cell-lead-backdrop">
    <ellipse cx="670" cy="674" rx="520" ry="11" fill="var(--sk-pale-strong)"/>
    <line x1="100" y1="674" x2="1820" y2="674" stroke="var(--sk-pale-border)" stroke-width="2.5" stroke-linecap="round"/>
  </g>

  <g id="cell-lead-road-bed">
    <rect x="112" y="676" width="1696" height="32" rx="10" fill="var(--sk-pale)" stroke="var(--sk-blue-line)" stroke-width="3.5" stroke-linejoin="round"/>
    <rect x="116" y="696" width="1688" height="10" rx="4" fill="var(--sk-pale-strong)"/>
    <line x1="138" y1="692" x2="1782" y2="692" stroke="var(--sk-pale-border)" stroke-width="2.5" stroke-dasharray="14 14" stroke-linecap="round"/>

    <g id="cell-lead-road-ticks" stroke="var(--sk-pale-border)" stroke-width="2" stroke-linecap="round">
      <line x1="160" y1="678" x2="160" y2="686"/>
      <line x1="216" y1="678" x2="216" y2="684"/>
      <line x1="272" y1="678" x2="272" y2="686"/>
      <line x1="328" y1="678" x2="328" y2="684"/>
      <line x1="384" y1="678" x2="384" y2="686"/>
      <line x1="440" y1="678" x2="440" y2="684"/>
      <line x1="496" y1="678" x2="496" y2="686"/>
      <line x1="552" y1="678" x2="552" y2="684"/>
      <line x1="608" y1="678" x2="608" y2="686"/>
      <line x1="664" y1="678" x2="664" y2="684"/>
      <line x1="720" y1="678" x2="720" y2="686"/>
      <line x1="776" y1="678" x2="776" y2="684"/>
      <line x1="888" y1="678" x2="888" y2="684"/>
      <line x1="944" y1="678" x2="944" y2="686"/>
      <line x1="1000" y1="678" x2="1000" y2="684"/>
      <line x1="1056" y1="678" x2="1056" y2="686"/>
      <line x1="1112" y1="678" x2="1112" y2="684"/>
      <line x1="1168" y1="678" x2="1168" y2="686"/>
      <line x1="1224" y1="678" x2="1224" y2="684"/>
      <line x1="1280" y1="678" x2="1280" y2="686"/>
      <line x1="1336" y1="678" x2="1336" y2="684"/>
      <line x1="1392" y1="678" x2="1392" y2="686"/>
      <line x1="1448" y1="678" x2="1448" y2="684"/>
      <line x1="1576" y1="678" x2="1576" y2="684"/>
      <line x1="1632" y1="678" x2="1632" y2="686"/>
      <line x1="1688" y1="678" x2="1688" y2="684"/>
      <line x1="1744" y1="678" x2="1744" y2="686"/>
    </g>

    <g id="cell-lead-road-posts">
      <rect x="108" y="666" width="12" height="46" rx="4" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="3"/>
      <circle cx="114" cy="674" r="2.5" fill="var(--sk-card)"/>
      <circle cx="114" cy="704" r="2.5" fill="var(--sk-card)"/>
      <rect x="1800" y="666" width="12" height="46" rx="4" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="3"/>
      <polygon points="1786,685 1796,692 1786,699" fill="var(--sk-blue-line)"/>
      <circle cx="1806" cy="674" r="2.5" fill="var(--sk-card)"/>
      <circle cx="1806" cy="704" r="2.5" fill="var(--sk-card)"/>
    </g>
  </g>

  <g id="cell-lead-road-interval" opacity="0">
    <rect id="cell-lead-interval-bar" x="832" y="679" width="688" height="26" rx="4" fill="var(--sk-accent-soft)"/>
    <line id="cell-lead-interval-dash" x1="844" y1="692" x2="1508" y2="692" stroke="var(--sk-accent)" stroke-width="3" stroke-dasharray="10 10" stroke-linecap="round"/>
    <g id="cell-lead-dim-group">
      <line x1="832" y1="710" x2="832" y2="732" stroke="var(--sk-navy)" stroke-width="3" stroke-linecap="round"/>
      <line x1="1520" y1="710" x2="1520" y2="732" stroke="var(--sk-navy)" stroke-width="3" stroke-linecap="round"/>
      <line id="cell-lead-dim-line" x1="838" y1="723" x2="1514" y2="723" stroke="var(--sk-navy)" stroke-width="3.5" stroke-linecap="round"/>
      <polygon points="834,723 849,716 849,730" fill="var(--sk-navy)"/>
      <polygon points="1518,723 1503,716 1503,730" fill="var(--sk-navy)"/>
    </g>
  </g>

  <g id="cell-lead-road-context" opacity="0">
    <rect x="132" y="681" width="692" height="22" rx="4" fill="var(--sk-pale-strong)"/>
    <line x1="142" y1="692" x2="820" y2="692" stroke="var(--sk-blue-line)" stroke-width="2.5" stroke-dasharray="8 12" stroke-linecap="round"/>
    <rect id="cell-lead-post-band" x="1526" y="680" width="262" height="24" rx="4" fill="var(--sk-pale-strong)"/>
    <line id="cell-lead-post-line" x1="1536" y1="692" x2="1780" y2="692" stroke="var(--sk-blue-mid)" stroke-width="3.5" stroke-dasharray="12 10" stroke-linecap="round"/>
    <polygon points="1784,692 1770,685 1770,699" fill="var(--sk-blue-mid)"/>
  </g>

  <g id="cell-lead-car-underbody">
    <path d="M276 626 A64 64 0 0 1 404 626 Z" fill="var(--sk-blue-deep)"/>
    <path d="M936 626 A64 64 0 0 1 1064 626 Z" fill="var(--sk-blue-deep)"/>

    <g id="cell-lead-suspension-rear" stroke="var(--sk-blue-line)" stroke-width="3" stroke-linecap="round" stroke-linejoin="round" fill="none">
      <line x1="340" y1="564" x2="340" y2="610" stroke="var(--sk-navy)" stroke-width="4"/>
      <path d="M332 572 L348 578 L332 584 L348 590 L332 596 L348 602"/>
      <line x1="316" y1="616" x2="386" y2="616" stroke="var(--sk-navy)" stroke-width="3.5"/>
    </g>

    <g id="cell-lead-suspension-front" stroke="var(--sk-blue-line)" stroke-width="3" stroke-linecap="round" stroke-linejoin="round" fill="none">
      <line x1="1000" y1="564" x2="1000" y2="610" stroke="var(--sk-navy)" stroke-width="4"/>
      <path d="M992 572 L1008 578 L992 584 L1008 590 L992 596 L1008 602"/>
      <line x1="958" y1="616" x2="1024" y2="616" stroke="var(--sk-navy)" stroke-width="3.5"/>
    </g>

    <path d="M166 610 L272 622 L272 634 L176 626 Z" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="3" stroke-linejoin="round"/>
    <path d="M1066 624 L1176 618 L1168 632 L1066 634 Z" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="3" stroke-linejoin="round"/>
  </g>

  <g id="cell-lead-car-body">
    <path d="M162 586 C162 558 176 528 214 510 L368 498 L484 428 C504 422 536 422 560 422 L752 424 C786 424 812 434 842 454 L938 504 L1128 520 C1162 524 1180 546 1182 576 L1182 612 C1182 620 1174 626 1164 626 L1062 626 A62 62 0 0 0 938 626 L402 626 A62 62 0 0 0 278 626 L186 620 C170 618 162 606 162 586 Z" fill="var(--sk-pale)"/>

    <path d="M168 574 L1178 578 L1182 612 C1182 620 1174 626 1164 626 L1062 626 A62 62 0 0 0 938 626 L402 626 A62 62 0 0 0 278 626 L186 620 C172 618 164 606 164 590 Z" fill="var(--sk-pale-strong)"/>

    <path d="M162 586 C162 558 176 528 214 510 L368 498 L484 428 C504 422 536 422 560 422 L752 424 C786 424 812 434 842 454 L938 504 L1128 520 C1162 524 1180 546 1182 576 L1182 612 C1182 620 1174 626 1164 626 L1062 626 A62 62 0 0 0 938 626 L402 626 A62 62 0 0 0 278 626 L186 620 C170 618 162 606 162 586 Z" fill="none" stroke="var(--sk-navy)" stroke-width="4.5" stroke-linejoin="round"/>

    <path d="M236 536 L938 526 L1132 544" fill="none" stroke="var(--sk-pale-border)" stroke-width="2.5" stroke-linecap="round"/>
    <path d="M430 502 L422 564" fill="none" stroke="var(--sk-blue-line)" stroke-width="2.5" stroke-linecap="round"/>
    <path d="M642 432 L636 566" fill="none" stroke="var(--sk-blue-line)" stroke-width="2.5" stroke-linecap="round"/>
    <path d="M884 504 L880 564" fill="none" stroke="var(--sk-blue-line)" stroke-width="2.5" stroke-linecap="round"/>

    <rect x="486" y="528" width="32" height="7" rx="3.5" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2"/>
    <rect x="688" y="526" width="32" height="7" rx="3.5" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2"/>

    <rect x="256" y="534" width="30" height="24" rx="4" fill="var(--sk-card)" stroke="var(--sk-blue-line)" stroke-width="2"/>
    <circle cx="271" cy="546" r="4" fill="var(--sk-pale-strong)" stroke="var(--sk-blue-line)" stroke-width="1.8"/>

    <g id="cell-lead-side-mirror">
      <path d="M838 508 L850 492 L878 492 C886 492 890 498 890 504 C890 510 884 514 876 514 L848 514 Z" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="3" stroke-linejoin="round"/>
      <line x1="854" y1="504" x2="884" y2="504" stroke="var(--sk-blue-line)" stroke-width="2" stroke-linecap="round"/>
    </g>
  </g>

  <g id="cell-lead-car-greenhouse">
    <path d="M402 504 L496 436 L752 436 L904 504 Z" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="3.5" stroke-linejoin="round"/>
    <g clip-path="url(#cell-lead-glass-clip)">
      <polygon points="480,434 548,434 494,506 426,506" fill="var(--sk-pale)"/>
      <polygon points="710,434 776,434 722,506 656,506" fill="var(--sk-pale)"/>

      <path d="M674 504 L684 468 C686 460 694 456 704 456 L712 456 C718 456 722 462 720 470 L712 504 Z" fill="var(--sk-pale-strong)" stroke="var(--sk-blue-line)" stroke-width="2.2"/>
      <rect x="692" y="446" width="22" height="14" rx="5" fill="var(--sk-pale-strong)" stroke="var(--sk-blue-line)" stroke-width="2.2"/>

      <path d="M510 504 L518 472 C520 464 526 460 534 460 L544 460 C550 460 554 466 552 474 L544 504 Z" fill="var(--sk-pale-strong)" stroke="var(--sk-blue-line)" stroke-width="2.2"/>
      <rect x="524" y="450" width="20" height="13" rx="4" fill="var(--sk-pale-strong)" stroke="var(--sk-blue-line)" stroke-width="2.2"/>

      <line x1="774" y1="472" x2="792" y2="498" stroke="var(--sk-navy)" stroke-width="3.5" stroke-linecap="round"/>
      <ellipse cx="770" cy="482" rx="6" ry="14" transform="rotate(-24 770 482)" fill="none" stroke="var(--sk-navy)" stroke-width="3"/>
      <path d="M798 504 L816 488 L884 494 L898 504 Z" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="2.2"/>
    </g>

    <line x1="642" y1="436" x2="642" y2="504" stroke="var(--sk-navy)" stroke-width="6"/>
    <line x1="484" y1="442" x2="466" y2="504" stroke="var(--sk-navy)" stroke-width="3.5"/>
    <path d="M402 504 L496 436 L752 436 L904 504 Z" fill="none" stroke="var(--sk-navy)" stroke-width="3.5" stroke-linejoin="round"/>
  </g>

  <g id="cell-lead-car-lights">
    <path d="M1116 534 L1170 546 C1176 552 1178 560 1178 566 L1124 562 C1116 560 1112 544 1116 534 Z" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="3" stroke-linejoin="round"/>
    <line x1="1124" y1="546" x2="1170" y2="554" stroke="var(--sk-blue-mid)" stroke-width="3" stroke-linecap="round"/>
    <circle cx="1142" cy="554" r="4.5" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="2"/>

    <path d="M1152 586 L1178 586 L1178 608 L1146 608 Z" fill="var(--sk-blue-deep)" stroke="var(--sk-navy)" stroke-width="2.5" stroke-linejoin="round"/>
    <line x1="1152" y1="593" x2="1176" y2="593" stroke="var(--sk-pale-border)" stroke-width="2"/>
    <line x1="1150" y1="600" x2="1176" y2="600" stroke="var(--sk-pale-border)" stroke-width="2"/>

    <path d="M168 548 L216 544 L212 564 L164 568 Z" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="3" stroke-linejoin="round"/>
    <line x1="172" y1="556" x2="208" y2="553" stroke="var(--sk-card)" stroke-width="2.5" stroke-linecap="round"/>
    <rect x="172" y="592" width="24" height="8" rx="3" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2"/>
  </g>

  <g id="cell-lead-drive-unit">
    <rect x="932" y="544" width="60" height="32" rx="6" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="3"/>
    <line x1="942" y1="552" x2="942" y2="568" stroke="var(--sk-blue-line)" stroke-width="2.2" stroke-linecap="round"/>
    <line x1="952" y1="552" x2="952" y2="568" stroke="var(--sk-blue-line)" stroke-width="2.2" stroke-linecap="round"/>
    <line x1="962" y1="552" x2="962" y2="568" stroke="var(--sk-blue-line)" stroke-width="2.2" stroke-linecap="round"/>
    <line x1="972" y1="552" x2="972" y2="568" stroke="var(--sk-blue-line)" stroke-width="2.2" stroke-linecap="round"/>
    <circle cx="982" cy="560" r="4" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2"/>
    <path d="M916 592 L944 592 C954 592 958 586 958 576" fill="none" stroke="var(--sk-navy)" stroke-width="5" stroke-linecap="round"/>
    <path id="cell-lead-hv-cable" d="M916 592 L944 592 C954 592 958 586 958 576" fill="none" stroke="var(--sk-blue-mid)" stroke-width="2.5" stroke-dasharray="6 6" stroke-linecap="round"/>
  </g>

  <g id="cell-lead-pack-housing">
    <rect x="408" y="568" width="526" height="84" rx="12" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="4" stroke-linejoin="round"/>
    <rect x="414" y="644" width="514" height="8" rx="4" fill="var(--sk-blue-deep)" stroke="var(--sk-navy)" stroke-width="2.5"/>
    <rect x="422" y="576" width="500" height="68" rx="7" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="3"/>

    <g id="cell-lead-pack-bolts" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="1.8">
      <circle cx="424" cy="572" r="2.8"/>
      <circle cx="486" cy="572" r="2.8"/>
      <circle cx="548" cy="572" r="2.8"/>
      <circle cx="610" cy="572" r="2.8"/>
      <circle cx="672" cy="572" r="2.8"/>
      <circle cx="734" cy="572" r="2.8"/>
      <circle cx="796" cy="572" r="2.8"/>
      <circle cx="858" cy="572" r="2.8"/>
      <circle cx="920" cy="572" r="2.8"/>
      <circle cx="424" cy="648" r="2.8"/>
      <circle cx="548" cy="648" r="2.8"/>
      <circle cx="672" cy="648" r="2.8"/>
      <circle cx="796" cy="648" r="2.8"/>
      <circle cx="920" cy="648" r="2.8"/>
    </g>

    <rect x="426" y="582" width="10" height="46" rx="3" fill="var(--sk-pale-strong)" stroke="var(--sk-blue-line)" stroke-width="2"/>
    <line x1="431" y1="588" x2="431" y2="622" stroke="var(--sk-navy)" stroke-width="2" stroke-linecap="round"/>
  </g>

  <g id="cell-lead-coolant-channel">
    <rect x="434" y="632" width="460" height="10" rx="4" fill="var(--sk-pale)" stroke="var(--sk-blue-line)" stroke-width="2"/>
    <g clip-path="url(#cell-lead-coolant-clip)">
      <line id="cell-lead-coolant-flow" x1="400" y1="637" x2="930" y2="637" stroke="var(--sk-blue-mid)" stroke-width="3" stroke-dasharray="12 16" stroke-linecap="round"/>
    </g>
  </g>

  <g id="cell-lead-cells-group" clip-path="url(#cell-lead-pack-clip)">
    <g id="cell-lead-cells-normal" fill="var(--sk-pale)" stroke="var(--sk-blue-line)" stroke-width="2">
      <rect x="442" y="586" width="12" height="42" rx="2.5"/>
      <rect x="458" y="586" width="12" height="42" rx="2.5"/>
      <rect x="474" y="586" width="12" height="42" rx="2.5"/>
      <rect x="490" y="586" width="12" height="42" rx="2.5"/>
      <rect x="506" y="586" width="12" height="42" rx="2.5"/>
      <rect x="522" y="586" width="12" height="42" rx="2.5"/>
      <rect x="538" y="586" width="12" height="42" rx="2.5"/>
      <rect x="554" y="586" width="12" height="42" rx="2.5"/>
      <rect x="570" y="586" width="12" height="42" rx="2.5"/>
      <rect x="586" y="586" width="12" height="42" rx="2.5"/>
      <rect x="602" y="586" width="12" height="42" rx="2.5"/>
      <rect x="618" y="586" width="12" height="42" rx="2.5"/>
      <rect x="634" y="586" width="12" height="42" rx="2.5"/>
      <rect x="650" y="586" width="12" height="42" rx="2.5"/>
      <rect x="666" y="586" width="12" height="42" rx="2.5"/>
      <rect x="682" y="586" width="12" height="42" rx="2.5"/>
      <rect x="698" y="586" width="12" height="42" rx="2.5"/>
      <rect x="714" y="586" width="12" height="42" rx="2.5"/>
      <rect x="730" y="586" width="12" height="42" rx="2.5"/>
      <rect x="746" y="586" width="12" height="42" rx="2.5"/>
      <rect x="762" y="586" width="12" height="42" rx="2.5"/>
      <rect x="778" y="586" width="12" height="42" rx="2.5"/>
      <rect x="794" y="586" width="12" height="42" rx="2.5"/>
      <rect x="810" y="586" width="12" height="42" rx="2.5"/>
      <rect x="842" y="586" width="12" height="42" rx="2.5"/>
      <rect x="858" y="586" width="12" height="42" rx="2.5"/>
      <rect x="874" y="586" width="12" height="42" rx="2.5"/>
    </g>

    <g id="cell-lead-cell-caps" fill="var(--sk-blue-mid)">
      <rect x="445" y="582" width="6" height="4" rx="1"/>
      <rect x="461" y="582" width="6" height="4" rx="1"/>
      <rect x="477" y="582" width="6" height="4" rx="1"/>
      <rect x="493" y="582" width="6" height="4" rx="1"/>
      <rect x="509" y="582" width="6" height="4" rx="1"/>
      <rect x="525" y="582" width="6" height="4" rx="1"/>
      <rect x="541" y="582" width="6" height="4" rx="1"/>
      <rect x="557" y="582" width="6" height="4" rx="1"/>
      <rect x="573" y="582" width="6" height="4" rx="1"/>
      <rect x="589" y="582" width="6" height="4" rx="1"/>
      <rect x="605" y="582" width="6" height="4" rx="1"/>
      <rect x="621" y="582" width="6" height="4" rx="1"/>
      <rect x="637" y="582" width="6" height="4" rx="1"/>
      <rect x="653" y="582" width="6" height="4" rx="1"/>
      <rect x="669" y="582" width="6" height="4" rx="1"/>
      <rect x="685" y="582" width="6" height="4" rx="1"/>
      <rect x="701" y="582" width="6" height="4" rx="1"/>
      <rect x="717" y="582" width="6" height="4" rx="1"/>
      <rect x="733" y="582" width="6" height="4" rx="1"/>
      <rect x="749" y="582" width="6" height="4" rx="1"/>
      <rect x="765" y="582" width="6" height="4" rx="1"/>
      <rect x="781" y="582" width="6" height="4" rx="1"/>
      <rect x="797" y="582" width="6" height="4" rx="1"/>
      <rect x="813" y="582" width="6" height="4" rx="1"/>
      <rect x="845" y="582" width="6" height="4" rx="1"/>
      <rect x="861" y="582" width="6" height="4" rx="1"/>
      <rect x="877" y="582" width="6" height="4" rx="1"/>
    </g>

    <g id="cell-lead-cell25">
      <rect id="cell-lead-cell25-body" x="826" y="585" width="12" height="44" rx="2.5" fill="var(--sk-accent)" stroke="var(--sk-navy)" stroke-width="2.5"/>
      <rect x="829" y="581" width="6" height="4" rx="1" fill="var(--sk-navy)"/>
      <line x1="832" y1="593" x2="832" y2="621" stroke="var(--sk-accent-soft)" stroke-width="2.2" stroke-linecap="round"/>
    </g>

    <line x1="444" y1="581" x2="884" y2="581" stroke="var(--sk-navy)" stroke-width="2.2" stroke-linecap="round"/>
  </g>

  <g id="cell-lead-busbar-bms">
    <rect x="892" y="582" width="24" height="46" rx="4" fill="var(--sk-blue-deep)" stroke="var(--sk-navy)" stroke-width="2.5"/>
    <rect x="896" y="587" width="16" height="16" rx="2" fill="var(--sk-blue-band)"/>
    <circle id="cell-lead-bms-led1" cx="904" cy="611" r="2.5" fill="var(--sk-pale)"/>
    <circle id="cell-lead-bms-led2" cx="904" cy="619" r="2.5" fill="var(--sk-blue-mid)"/>
  </g>

  <g id="cell-lead-wheel-rear" transform="translate(340 622)">
    <circle r="52" fill="var(--sk-navy)"/>
    <circle r="43" fill="none" stroke="var(--sk-blue-band)" stroke-width="2.5"/>
    <circle r="34" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="3"/>
    <circle r="24" fill="var(--sk-pale-strong)" stroke="var(--sk-pale-border)" stroke-width="2"/>
    <path d="M16 -14 A22 22 0 0 1 16 14 L22 10 A16 16 0 0 0 22 -10 Z" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="1.8"/>
    <g stroke="var(--sk-navy)" stroke-width="5" stroke-linecap="round">
      <line x1="0" y1="-10" x2="0" y2="-31"/>
      <line x1="9.5" y1="-3" x2="29.5" y2="-9.5"/>
      <line x1="5.8" y1="8" x2="18.2" y2="25"/>
      <line x1="-5.8" y1="8" x2="-18.2" y2="25"/>
      <line x1="-9.5" y1="-3" x2="-29.5" y2="-9.5"/>
    </g>
    <circle r="11" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="3"/>
    <circle r="4" fill="var(--sk-blue-band)"/>
    <circle cx="0" cy="-7" r="1.5" fill="var(--sk-navy)"/>
    <circle cx="6.6" cy="-2.2" r="1.5" fill="var(--sk-navy)"/>
    <circle cx="4.1" cy="5.7" r="1.5" fill="var(--sk-navy)"/>
    <circle cx="-4.1" cy="5.7" r="1.5" fill="var(--sk-navy)"/>
    <circle cx="-6.6" cy="-2.2" r="1.5" fill="var(--sk-navy)"/>
  </g>

  <g id="cell-lead-wheel-front" transform="translate(1000 622)">
    <circle r="52" fill="var(--sk-navy)"/>
    <circle r="43" fill="none" stroke="var(--sk-blue-band)" stroke-width="2.5"/>
    <circle r="34" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="3"/>
    <circle r="24" fill="var(--sk-pale-strong)" stroke="var(--sk-pale-border)" stroke-width="2"/>
    <path d="M-16 -14 A22 22 0 0 0 -16 14 L-22 10 A16 16 0 0 1 -22 -10 Z" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="1.8"/>
    <g stroke="var(--sk-navy)" stroke-width="5" stroke-linecap="round">
      <line x1="0" y1="-10" x2="0" y2="-31"/>
      <line x1="9.5" y1="-3" x2="29.5" y2="-9.5"/>
      <line x1="5.8" y1="8" x2="18.2" y2="25"/>
      <line x1="-5.8" y1="8" x2="-18.2" y2="25"/>
      <line x1="-9.5" y1="-3" x2="-29.5" y2="-9.5"/>
    </g>
    <circle r="11" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="3"/>
    <circle r="4" fill="var(--sk-blue-band)"/>
    <circle cx="0" cy="-7" r="1.5" fill="var(--sk-navy)"/>
    <circle cx="6.6" cy="-2.2" r="1.5" fill="var(--sk-navy)"/>
    <circle cx="4.1" cy="5.7" r="1.5" fill="var(--sk-navy)"/>
    <circle cx="-4.1" cy="5.7" r="1.5" fill="var(--sk-navy)"/>
    <circle cx="-6.6" cy="-2.2" r="1.5" fill="var(--sk-navy)"/>
  </g>

  <g id="cell-lead-cell25-link">
    <rect id="cell-lead-cell25-pulse" x="822" y="581" width="20" height="52" rx="5" fill="none" stroke="var(--sk-accent)" stroke-width="3" opacity="0"/>
    <line x1="832" y1="636" x2="832" y2="674" stroke="var(--sk-accent)" stroke-width="3.5" stroke-dasharray="6 5" stroke-linecap="round"/>
    <polyline points="832,578 832,554 912,462 968,462" fill="none" stroke="var(--sk-accent)" stroke-width="3.5" stroke-linecap="round" stroke-linejoin="round"/>
    <circle cx="832" cy="578" r="5" fill="var(--sk-accent)" stroke="var(--sk-card)" stroke-width="2"/>
  </g>

  <g id="cell-lead-milestone-1">
    <circle id="cell-lead-m1-ring" cx="832" cy="692" r="14" fill="none" stroke="var(--sk-accent)" stroke-width="3" opacity="0"/>
    <line x1="832" y1="674" x2="832" y2="710" stroke="var(--sk-accent)" stroke-width="4" stroke-linecap="round"/>
    <polygon id="cell-lead-m1-diamond" points="832,679 845,692 832,705 819,692" fill="var(--sk-accent)" stroke="var(--sk-navy)" stroke-width="3" stroke-linejoin="round"/>
    <circle cx="832" cy="692" r="4" fill="var(--sk-card)"/>
  </g>

  <g id="cell-lead-milestone-2">
    <circle id="cell-lead-m2-ring" cx="1520" cy="692" r="14" fill="none" stroke="var(--sk-blue-mid)" stroke-width="3" opacity="0"/>
    <line x1="1520" y1="584" x2="1520" y2="674" stroke="var(--sk-blue-line)" stroke-width="3.5" stroke-dasharray="7 6" stroke-linecap="round"/>
    <circle cx="1520" cy="584" r="5" fill="var(--sk-blue-mid)" stroke="var(--sk-card)" stroke-width="2"/>
    <line x1="1520" y1="674" x2="1520" y2="710" stroke="var(--sk-navy)" stroke-width="4" stroke-linecap="round"/>
    <polygon id="cell-lead-m2-diamond" points="1520,679 1533,692 1520,705 1507,692" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="3" stroke-linejoin="round"/>
    <circle cx="1520" cy="692" r="4" fill="var(--sk-card)"/>
  </g>

  <g id="cell-lead-cursor" transform="translate(180 692)">
    <line x1="0" y1="-34" x2="0" y2="24" stroke="var(--sk-navy)" stroke-width="3" stroke-linecap="round"/>
    <polygon points="-10,-32 10,-32 0,-20" fill="var(--sk-navy)"/>
    <rect x="-22" y="-14" width="44" height="28" rx="8" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="3.5"/>
    <rect x="-14" y="-8" width="28" height="16" rx="4" fill="var(--sk-pale)"/>
    <circle cx="0" cy="0" r="4.5" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="2"/>
    <g id="cell-lead-cursor-w1" transform="translate(-13 15)">
      <circle r="6" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="2.2"/>
      <line x1="-4" y1="0" x2="4" y2="0" stroke="var(--sk-card)" stroke-width="1.8" stroke-linecap="round"/>
    </g>
    <g id="cell-lead-cursor-w2" transform="translate(13 15)">
      <circle r="6" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="2.2"/>
      <line x1="-4" y1="0" x2="4" y2="0" stroke="var(--sk-card)" stroke-width="1.8" stroke-linecap="round"/>
    </g>
  </g>

  <g id="cell-lead-label-cell25">
    <rect x="968" y="434" width="204" height="56" rx="12" fill="var(--sk-card)" stroke="var(--sk-accent)" stroke-width="3.5"/>
    <text x="1070" y="476" text-anchor="middle" font-family="inherit" font-size="42" font-weight="650" fill="var(--sk-navy)">Cell 25</text>
  </g>

  <g id="cell-lead-label-drop">
    <rect x="1305" y="524" width="430" height="58" rx="12" fill="var(--sk-card)" stroke="var(--sk-blue-line)" stroke-width="3.5"/>
    <text x="1520" y="567" text-anchor="middle" font-family="inherit" font-size="42" font-weight="650" fill="var(--sk-navy)">Clear voltage drop</text>
  </g>

  <g id="cell-lead-label-schematic">
    <rect x="1570" y="434" width="240" height="54" rx="12" fill="var(--sk-card)" stroke="var(--sk-pale-border)" stroke-width="2.5"/>
    <text x="1690" y="474" text-anchor="middle" font-family="inherit" font-size="40" font-weight="650" fill="var(--sk-navy)">Schematic</text>
  </g>
</svg>`;

JavaScript
FILE: scene.js
Scene.register('cell-lead', {
  setup(api) {
    const q = (id) => api.slide.querySelector('#' + id);

    this.els = {
      cursor: q('cell-lead-cursor'),
      cursorW1: q('cell-lead-cursor-w1'),
      cursorW2: q('cell-lead-cursor-w2'),
      coolantFlow: q('cell-lead-coolant-flow'),
      hvCable: q('cell-lead-hv-cable'),
      bmsLed1: q('cell-lead-bms-led1'),
      bmsLed2: q('cell-lead-bms-led2'),
      cell25Pulse: q('cell-lead-cell25-pulse'),
      m1Ring: q('cell-lead-m1-ring'),
      m1Diamond: q('cell-lead-m1-diamond'),
      m2Ring: q('cell-lead-m2-ring'),
      m2Diamond: q('cell-lead-m2-diamond'),
      roadInterval: q('cell-lead-road-interval'),
      intervalDash: q('cell-lead-interval-dash'),
      roadContext: q('cell-lead-road-context'),
      postLine: q('cell-lead-post-line'),
    };

    this.currentStep = 1;
    this.trackStart = 148;
    this.trackEnd = 1776;
    this.trackLen = this.trackEnd - this.trackStart;
    this.speed = 180; // constant even display speed in px/s
    this.m1X = 832;
    this.m2X = 1520;
    this.wheelRadius = 6;
  },

  step(n, api) {
    this.currentStep = n;
  },

  draw(api, t, dt) {
    const els = this.els;
    if (!els || !els.cursor) return;

    const step = this.currentStep;
    const sinceStep = Math.max(0, t - (api.stepStarted || 0));

    // 1. Main movement: cursor sweeps left to right at an even display speed
    const dist = (t * this.speed) % this.trackLen;
    const cx = this.trackStart + dist;

    // Smooth opacity fade at track boundaries so loop has no harsh jump
    let cursorAlpha = 1;
    if (dist < 42) {
      cursorAlpha = dist / 42;
    } else if (dist > this.trackLen - 42) {
      cursorAlpha = (this.trackLen - dist) / 42;
    }

    els.cursor.setAttribute('transform', 'translate(' + cx.toFixed(2) + ' 692)');
    els.cursor.setAttribute('opacity', cursorAlpha.toFixed(3));

    // Cursor carriage rollers rotate proportionally to linear travel
    const wheelDeg = ((dist / this.wheelRadius) * (180 / Math.PI)) % 360;
    els.cursorW1.setAttribute('transform', 'translate(-13 15) rotate(' + wheelDeg.toFixed(1) + ')');
    els.cursorW2.setAttribute('transform', 'translate(13 15) rotate(' + wheelDeg.toFixed(1) + ')');

    // 2. Consequence movement: Milestone 1 (Cell 25) and Milestone 2 (Clear voltage drop) react as cursor passes
    const d1 = cx - this.m1X;
    if (d1 >= -18 && d1 <= 165) {
      const u1 = Math.max(0, Math.min(1, (d1 + 18) / 183));
      const ringR1 = 14 + u1 * 22;
      const ringOp1 = Math.sin(u1 * Math.PI) * 0.9;
      els.m1Ring.setAttribute('r', ringR1.toFixed(2));
      els.m1Ring.setAttribute('opacity', ringOp1.toFixed(3));

      const pulseOp = Math.sin(u1 * Math.PI) * 0.95;
      els.cell25Pulse.setAttribute('opacity', pulseOp.toFixed(3));

      const scale1 = 1 + Math.sin(u1 * Math.PI) * 0.14;
      els.m1Diamond.setAttribute(
        'transform',
        'translate(832 692) scale(' + scale1.toFixed(3) + ') translate(-832 -692)'
      );
    } else {
      els.m1Ring.setAttribute('opacity', '0');
      els.cell25Pulse.setAttribute('opacity', '0');
      els.m1Diamond.setAttribute('transform', '');
    }

    const d2 = cx - this.m2X;
    if (d2 >= -18 && d2 <= 165) {
      const u2 = Math.max(0, Math.min(1, (d2 + 18) / 183));
      const ringR2 = 14 + u2 * 22;
      const ringOp2 = Math.sin(u2 * Math.PI) * 0.9;
      els.m2Ring.setAttribute('r', ringR2.toFixed(2));
      els.m2Ring.setAttribute('opacity', ringOp2.toFixed(3));

      const scale2 = 1 + Math.sin(u2 * Math.PI) * 0.14;
      els.m2Diamond.setAttribute(
        'transform',
        'translate(1520 692) scale(' + scale2.toFixed(3) + ') translate(-1520 -692)'
      );
    } else {
      els.m2Ring.setAttribute('opacity', '0');
      els.m2Diamond.setAttribute('transform', '');
    }

    // Step-gated elements: strictly hidden before their step
    if (step >= 2) {
      const intervalOp = step === 2 ? Math.min(1, sinceStep / 0.55) : 1;
      els.roadInterval.setAttribute('opacity', intervalOp.toFixed(3));
      const dashOff = -((t * 28) % 20);
      els.intervalDash.setAttribute('stroke-dashoffset', dashOff.toFixed(2));
    } else {
      els.roadInterval.setAttribute('opacity', '0');
    }

    if (step >= 3) {
      const contextOp = Math.min(1, sinceStep / 0.55);
      els.roadContext.setAttribute('opacity', contextOp.toFixed(3));
      const postOff = -((t * 36) % 22);
      els.postLine.setAttribute('stroke-dashoffset', postOff.toFixed(2));
    } else {
      els.roadContext.setAttribute('opacity', '0');
    }

    // 3. Quiet ambient movements: laminar coolant flow, HV cable pulse, BMS status LEDs
    const coolantOff = -((t * 34) % 28);
    els.coolantFlow.setAttribute('stroke-dashoffset', coolantOff.toFixed(2));

    const hvOff = -((t * 18) % 12);
    els.hvCable.setAttribute('stroke-dashoffset', hvOff.toFixed(2));

    const ledPhase1 = 0.45 + 0.55 * (0.5 + 0.5 * Math.sin(t * 2.1));
    const ledPhase2 = 0.45 + 0.55 * (0.5 + 0.5 * Math.sin(t * 2.1 + 1.9));
    els.bmsLed1.setAttribute('opacity', ledPhase1.toFixed(3));
    els.bmsLed2.setAttribute('opacity', ledPhase2.toFixed(3));
  },

  dispose() {
    this.els = null;
  },
});

JSON
FILE: layout.json
{
  "p1": { "x": 108, "y": 242, "w": 1680 },
  "p2": { "x": 108, "y": 356, "w": 1680 },
  "p3": { "x": 108, "y": 742, "w": 1680 }
}
