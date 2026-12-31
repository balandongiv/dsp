JavaScript
FILE: scene.svg.js
const ART = `<svg id="why-averaging-svg" viewBox="0 236 1920 628" width="1920" height="628" xmlns="http://www.w3.org/2000/svg">
  <defs>
    <clipPath id="why-averaging-field-clip">
      <rect x="0" y="620" width="1920" height="244"/>
    </clipPath>
    <clipPath id="why-averaging-sky-clip">
      <rect x="0" y="236" width="1920" height="384"/>
    </clipPath>
    <g id="why-averaging-fence-unit">
      <rect x="0" y="596" width="10" height="28" rx="2" fill="var(--sk-card)" stroke="var(--sk-blue-line)" stroke-width="2.5"/>
      <polygon points="0,596 5,591 10,596" fill="var(--sk-pale-strong)" stroke="var(--sk-blue-line)" stroke-width="2" stroke-linejoin="round"/>
      <rect x="10" y="601" width="76" height="5" fill="var(--sk-card)" stroke="var(--sk-blue-line)" stroke-width="2"/>
      <rect x="10" y="611" width="76" height="5" fill="var(--sk-pale)" stroke="var(--sk-blue-line)" stroke-width="2"/>
      <circle cx="5" cy="603.5" r="1.4" fill="var(--sk-navy)"/>
      <circle cx="5" cy="613.5" r="1.4" fill="var(--sk-navy)"/>
    </g>
    <g id="why-averaging-sensor-base">
      <ellipse cx="0" cy="4" rx="28" ry="7" fill="var(--sk-pale-strong)"/>
      <rect x="-18" y="-6" width="36" height="10" rx="3" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="3" stroke-linejoin="round"/>
      <circle cx="-11" cy="-1" r="2" fill="var(--sk-navy)"/>
      <circle cx="11" cy="-1" r="2" fill="var(--sk-navy)"/>
      <rect x="-5" y="-66" width="10" height="60" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="3.2" stroke-linejoin="round"/>
      <rect x="1" y="-64" width="3.5" height="56" fill="var(--sk-pale-strong)"/>
      <rect x="5" y="-44" width="16" height="22" rx="3" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="2.8" stroke-linejoin="round"/>
      <line x1="9" y1="-44" x2="9" y2="-22" stroke="var(--sk-blue-line)" stroke-width="2"/>
      <rect x="10" y="-22" width="6" height="5" rx="1" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="2"/>
      <rect x="-15" y="-71" width="30" height="6" rx="2" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="2.8"/>
      <circle cx="-10" cy="-68" r="1.5" fill="var(--sk-navy)"/>
      <circle cx="10" cy="-68" r="1.5" fill="var(--sk-navy)"/>
      <path d="M-20 -71 L20 -71 L16 -77 L-16 -77 Z" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2.8" stroke-linejoin="round"/>
      <rect x="-11" y="-81" width="22" height="4" rx="1.5" fill="var(--sk-blue-deep)"/>
    </g>
    <g id="why-averaging-tuft-a">
      <path d="M0 0 Q-5 -10 -11 -16" fill="none" stroke="var(--sk-blue-line)" stroke-width="2.6" stroke-linecap="round"/>
      <path d="M0 0 Q-1 -12 -3 -20" fill="none" stroke="var(--sk-navy)" stroke-width="2.6" stroke-linecap="round"/>
      <path d="M0 0 Q4 -11 9 -17" fill="none" stroke="var(--sk-blue-line)" stroke-width="2.6" stroke-linecap="round"/>
      <path d="M2 0 Q8 -7 14 -10" fill="none" stroke="var(--sk-pale-border)" stroke-width="2.2" stroke-linecap="round"/>
    </g>
    <g id="why-averaging-tuft-b">
      <path d="M0 0 Q-6 -8 -10 -12" fill="none" stroke="var(--sk-blue-line)" stroke-width="2.4" stroke-linecap="round"/>
      <path d="M0 0 Q1 -10 2 -16" fill="none" stroke="var(--sk-navy)" stroke-width="2.4" stroke-linecap="round"/>
      <path d="M1 0 Q6 -8 10 -13" fill="none" stroke="var(--sk-blue-line)" stroke-width="2.4" stroke-linecap="round"/>
    </g>
  </defs>

  <!-- Sky Background (upper zone y 236-470 stays calm for the two-column sentences) -->
  <g id="why-averaging-sky">
    <rect x="0" y="236" width="1920" height="384" fill="#f2f6fb"/>
    <rect x="0" y="536" width="1920" height="84" fill="var(--sk-pale)"/>
  </g>

  <!-- Sun (placed below p2 in the cloud drift lane so clouds pass directly in front of it) -->
  <g id="why-averaging-sun" transform="translate(1150 496)">
    <g id="why-averaging-sun-rays">
      <line x1="0" y1="-42" x2="0" y2="-56" stroke="var(--sk-accent)" stroke-width="3.6" stroke-linecap="round"/>
      <line x1="21" y1="-36.4" x2="28" y2="-48.5" stroke="var(--sk-accent)" stroke-width="3.6" stroke-linecap="round"/>
      <line x1="36.4" y1="-21" x2="48.5" y2="-28" stroke="var(--sk-accent)" stroke-width="3.6" stroke-linecap="round"/>
      <line x1="42" y1="0" x2="56" y2="0" stroke="var(--sk-accent)" stroke-width="3.6" stroke-linecap="round"/>
      <line x1="36.4" y1="21" x2="48.5" y2="28" stroke="var(--sk-accent)" stroke-width="3.6" stroke-linecap="round"/>
      <line x1="21" y1="36.4" x2="28" y2="48.5" stroke="var(--sk-accent)" stroke-width="3.6" stroke-linecap="round"/>
      <line x1="0" y1="42" x2="0" y2="56" stroke="var(--sk-accent)" stroke-width="3.6" stroke-linecap="round"/>
      <line x1="-21" y1="36.4" x2="-28" y2="48.5" stroke="var(--sk-accent)" stroke-width="3.6" stroke-linecap="round"/>
      <line x1="-36.4" y1="21" x2="-48.5" y2="28" stroke="var(--sk-accent)" stroke-width="3.6" stroke-linecap="round"/>
      <line x1="-42" y1="0" x2="-56" y2="0" stroke="var(--sk-accent)" stroke-width="3.6" stroke-linecap="round"/>
      <line x1="-36.4" y1="-21" x2="-48.5" y2="-28" stroke="var(--sk-accent)" stroke-width="3.6" stroke-linecap="round"/>
      <line x1="-21" y1="-36.4" x2="-28" y2="-48.5" stroke="var(--sk-accent)" stroke-width="3.6" stroke-linecap="round"/>
    </g>
    <circle cx="0" cy="0" r="34" fill="var(--sk-accent-soft)" stroke="var(--sk-accent)" stroke-width="4"/>
    <circle cx="0" cy="0" r="22" fill="var(--sk-accent)"/>
  </g>

  <!-- Distant Hills & Treeline -->
  <g id="why-averaging-hills-back">
    <path d="M0 620 L0 584 Q140 562 290 578 T640 586 T1040 574 T1460 582 T1760 566 L1920 576 L1920 620 Z" fill="var(--sk-pale-strong)" stroke="var(--sk-pale-border)" stroke-width="3" stroke-linejoin="round"/>
    <circle cx="628" cy="582" r="10" fill="var(--sk-pale-strong)" stroke="var(--sk-pale-border)" stroke-width="2.2"/>
    <circle cx="644" cy="584" r="12" fill="var(--sk-pale-strong)" stroke="var(--sk-pale-border)" stroke-width="2.2"/>
    <circle cx="660" cy="585" r="9" fill="var(--sk-pale-strong)" stroke="var(--sk-pale-border)" stroke-width="2.2"/>
    <circle cx="1512" cy="576" r="11" fill="var(--sk-pale-strong)" stroke="var(--sk-pale-border)" stroke-width="2.2"/>
    <circle cx="1528" cy="578" r="13" fill="var(--sk-pale-strong)" stroke="var(--sk-pale-border)" stroke-width="2.2"/>
    <circle cx="1546" cy="580" r="10" fill="var(--sk-pale-strong)" stroke="var(--sk-pale-border)" stroke-width="2.2"/>
  </g>

  <g id="why-averaging-hills-mid">
    <path d="M0 620 L0 598 Q220 582 470 598 T980 604 T1520 592 T1920 598 L1920 620 Z" fill="var(--sk-pale)" stroke="var(--sk-blue-line)" stroke-width="3.2" stroke-linejoin="round"/>
    <path d="M750 620 Q810 602 885 599 L910 599 Q845 604 795 620 Z" fill="var(--sk-card)" stroke="var(--sk-pale-border)" stroke-width="2"/>
    <circle cx="96" cy="596" r="12" fill="var(--sk-pale-strong)" stroke="var(--sk-blue-line)" stroke-width="2.5"/>
    <circle cx="114" cy="592" r="15" fill="var(--sk-pale-strong)" stroke="var(--sk-blue-line)" stroke-width="2.5"/>
    <line x1="114" y1="607" x2="114" y2="619" stroke="var(--sk-navy)" stroke-width="3"/>
    <circle cx="1792" cy="592" r="13" fill="var(--sk-pale-strong)" stroke="var(--sk-blue-line)" stroke-width="2.5"/>
    <circle cx="1810" cy="587" r="16" fill="var(--sk-pale-strong)" stroke="var(--sk-blue-line)" stroke-width="2.5"/>
    <circle cx="1828" cy="594" r="12" fill="var(--sk-pale-strong)" stroke="var(--sk-blue-line)" stroke-width="2.5"/>
    <line x1="1810" y1="603" x2="1810" y2="619" stroke="var(--sk-navy)" stroke-width="3"/>
  </g>

  <!-- Farm Complex on the Left Horizon -->
  <g id="why-averaging-farm-silo">
    <rect x="142" y="556" width="28" height="64" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="3.5" stroke-linejoin="round"/>
    <rect x="159" y="556" width="11" height="64" fill="var(--sk-pale-strong)"/>
    <path d="M142 556 A14 14 0 0 1 170 556 Z" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="3.5" stroke-linejoin="round"/>
    <line x1="142" y1="572" x2="170" y2="572" stroke="var(--sk-blue-line)" stroke-width="2.2"/>
    <line x1="142" y1="588" x2="170" y2="588" stroke="var(--sk-blue-line)" stroke-width="2.2"/>
    <line x1="142" y1="604" x2="170" y2="604" stroke="var(--sk-blue-line)" stroke-width="2.2"/>
    <rect x="151" y="562" width="6" height="8" rx="1" fill="var(--sk-navy)"/>
    <rect x="151" y="577" width="6" height="8" rx="1" fill="var(--sk-navy)"/>
    <rect x="151" y="593" width="6" height="8" rx="1" fill="var(--sk-navy)"/>
  </g>

  <g id="why-averaging-farm-barn">
    <polygon points="170,584 218,554 266,584 266,620 170,620" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="3.8" stroke-linejoin="round"/>
    <polygon points="266,584 304,584 304,620 266,620" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="3.5" stroke-linejoin="round"/>
    <polygon points="164,586 218,550 272,586 266,586 218,556 170,586" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="3.5" stroke-linejoin="round"/>
    <polygon points="218,550 298,550 308,584 266,584" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="3.5" stroke-linejoin="round"/>
    <line x1="218" y1="540" x2="218" y2="550" stroke="var(--sk-navy)" stroke-width="2.6"/>
    <line x1="210" y1="544" x2="226" y2="544" stroke="var(--sk-navy)" stroke-width="2.4" stroke-linecap="round"/>
    <rect x="196" y="590" width="44" height="30" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="3"/>
    <line x1="218" y1="590" x2="218" y2="620" stroke="var(--sk-navy)" stroke-width="2.6"/>
    <line x1="196" y1="590" x2="218" y2="620" stroke="var(--sk-blue-line)" stroke-width="2.2"/>
    <line x1="218" y1="590" x2="196" y2="620" stroke="var(--sk-blue-line)" stroke-width="2.2"/>
    <line x1="218" y1="590" x2="240" y2="620" stroke="var(--sk-blue-line)" stroke-width="2.2"/>
    <line x1="240" y1="590" x2="218" y2="620" stroke="var(--sk-blue-line)" stroke-width="2.2"/>
    <rect x="209" y="566" width="18" height="14" rx="1.5" fill="var(--sk-blue-deep)" stroke="var(--sk-navy)" stroke-width="2.4"/>
    <rect x="278" y="594" width="14" height="12" rx="1" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2.2"/>
    <line x1="285" y1="594" x2="285" y2="606" stroke="var(--sk-navy)" stroke-width="1.8"/>
  </g>

  <g id="why-averaging-farm-house">
    <rect x="316" y="592" width="60" height="28" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="3.5" stroke-linejoin="round"/>
    <rect x="364" y="576" width="8" height="16" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="2.5"/>
    <polygon points="310,592 346,572 382,592" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="3.5" stroke-linejoin="round"/>
    <rect x="325" y="599" width="11" height="11" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="2.2"/>
    <line x1="330.5" y1="599" x2="330.5" y2="610" stroke="var(--sk-navy)" stroke-width="1.6"/>
    <rect x="342" y="601" width="11" height="19" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="2.4"/>
    <rect x="358" y="599" width="11" height="11" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="2.2"/>
    <line x1="363.5" y1="599" x2="363.5" y2="610" stroke="var(--sk-navy)" stroke-width="1.6"/>
  </g>

  <!-- Turning Windmill (lattice tower + tail vane + animated 6-blade rotor) -->
  <g id="why-averaging-windmill">
    <rect x="424" y="614" width="38" height="6" rx="2" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="2.8"/>
    <line x1="431" y1="614" x2="439" y2="534" stroke="var(--sk-navy)" stroke-width="3.6" stroke-linecap="round"/>
    <line x1="455" y1="614" x2="447" y2="534" stroke="var(--sk-navy)" stroke-width="3.6" stroke-linecap="round"/>
    <line x1="433" y1="596" x2="453" y2="596" stroke="var(--sk-blue-line)" stroke-width="2.4"/>
    <line x1="435" y1="576" x2="451" y2="576" stroke="var(--sk-blue-line)" stroke-width="2.4"/>
    <line x1="437" y1="556" x2="449" y2="556" stroke="var(--sk-blue-line)" stroke-width="2.4"/>
    <line x1="431" y1="614" x2="453" y2="596" stroke="var(--sk-blue-line)" stroke-width="2"/>
    <line x1="455" y1="614" x2="433" y2="596" stroke="var(--sk-blue-line)" stroke-width="2"/>
    <line x1="433" y1="596" x2="451" y2="576" stroke="var(--sk-blue-line)" stroke-width="2"/>
    <line x1="453" y1="596" x2="435" y2="576" stroke="var(--sk-blue-line)" stroke-width="2"/>
    <line x1="435" y1="576" x2="449" y2="556" stroke="var(--sk-blue-line)" stroke-width="2"/>
    <line x1="451" y1="576" x2="437" y2="556" stroke="var(--sk-blue-line)" stroke-width="2"/>
    <rect x="435" y="530" width="16" height="6" rx="1.5" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="2.5"/>
    <line x1="443" y1="530" x2="412" y2="530" stroke="var(--sk-navy)" stroke-width="3" stroke-linecap="round"/>
    <polygon points="414,522 396,525 396,535 414,538" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="2.6" stroke-linejoin="round"/>
    <g id="why-averaging-windmill-rotor" transform="translate(443 530)">
      <g transform="rotate(0)">
        <line x1="0" y1="0" x2="0" y2="-40" stroke="var(--sk-navy)" stroke-width="2.6"/>
        <polygon points="0,-10 9,-12 7,-40 0,-40" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2.2" stroke-linejoin="round"/>
      </g>
      <g transform="rotate(60)">
        <line x1="0" y1="0" x2="0" y2="-40" stroke="var(--sk-navy)" stroke-width="2.6"/>
        <polygon points="0,-10 9,-12 7,-40 0,-40" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="2.2" stroke-linejoin="round"/>
      </g>
      <g transform="rotate(120)">
        <line x1="0" y1="0" x2="0" y2="-40" stroke="var(--sk-navy)" stroke-width="2.6"/>
        <polygon points="0,-10 9,-12 7,-40 0,-40" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2.2" stroke-linejoin="round"/>
      </g>
      <g transform="rotate(180)">
        <line x1="0" y1="0" x2="0" y2="-40" stroke="var(--sk-navy)" stroke-width="2.6"/>
        <polygon points="0,-10 9,-12 7,-40 0,-40" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="2.2" stroke-linejoin="round"/>
      </g>
      <g transform="rotate(240)">
        <line x1="0" y1="0" x2="0" y2="-40" stroke="var(--sk-navy)" stroke-width="2.6"/>
        <polygon points="0,-10 9,-12 7,-40 0,-40" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2.2" stroke-linejoin="round"/>
      </g>
      <g transform="rotate(300)">
        <line x1="0" y1="0" x2="0" y2="-40" stroke="var(--sk-navy)" stroke-width="2.6"/>
        <polygon points="0,-10 9,-12 7,-40 0,-40" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="2.2" stroke-linejoin="round"/>
      </g>
      <circle cx="0" cy="0" r="6" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="2.8"/>
      <circle cx="0" cy="0" r="2" fill="var(--sk-card)"/>
    </g>
  </g>

  <!-- Pasture Fence along the Horizon (y = 620) -->
  <g id="why-averaging-fence">
    <use href="#why-averaging-fence-unit" x="14"/>
    <use href="#why-averaging-fence-unit" x="100"/>
    <use href="#why-averaging-fence-unit" x="186"/>
    <use href="#why-averaging-fence-unit" x="272"/>
    <use href="#why-averaging-fence-unit" x="358"/>
    <use href="#why-averaging-fence-unit" x="444"/>
    <use href="#why-averaging-fence-unit" x="530"/>
    <use href="#why-averaging-fence-unit" x="616"/>
    <use href="#why-averaging-fence-unit" x="702"/>
    <use href="#why-averaging-fence-unit" x="788"/>
    <use href="#why-averaging-fence-unit" x="874"/>
    <use href="#why-averaging-fence-unit" x="960"/>
    <use href="#why-averaging-fence-unit" x="1046"/>
    <use href="#why-averaging-fence-unit" x="1132"/>
    <use href="#why-averaging-fence-unit" x="1218"/>
    <use href="#why-averaging-fence-unit" x="1304"/>
    <use href="#why-averaging-fence-unit" x="1390"/>
    <use href="#why-averaging-fence-unit" x="1476"/>
    <use href="#why-averaging-fence-unit" x="1562"/>
    <use href="#why-averaging-fence-unit" x="1648"/>
    <use href="#why-averaging-fence-unit" x="1734"/>
    <use href="#why-averaging-fence-unit" x="1820"/>
  </g>

  <!-- Wide Solar Sensor Field (y = 620 to 864) -->
  <g id="why-averaging-field">
    <rect x="0" y="620" width="1920" height="244" fill="var(--sk-pale)"/>
    <rect x="0" y="654" width="1920" height="32" fill="var(--sk-pale-strong)" opacity="0.5"/>
    <rect x="0" y="728" width="1920" height="40" fill="var(--sk-pale-strong)" opacity="0.45"/>
    <rect x="0" y="814" width="1920" height="50" fill="var(--sk-pale-strong)" opacity="0.5"/>
    <line x1="0" y1="620" x2="1920" y2="620" stroke="var(--sk-navy)" stroke-width="4"/>
    <!-- Buried / surface conduit trunk connecting the six sensor cables -->
    <path d="M180 738 L460 738 L675 704 L880 762 L1095 762 L1275 718" fill="none" stroke="var(--sk-pale-border)" stroke-width="5" stroke-linecap="round" stroke-linejoin="round" stroke-dasharray="10 8"/>
  </g>

  <!-- Ground Cloud Shadows (same horizontal outline & speed as clouds above, clipped to field) -->
  <g id="why-averaging-shadows" clip-path="url(#why-averaging-field-clip)">
    <g id="why-averaging-shadow-1" transform="translate(140 0)">
      <path d="M-42 742 Q-38 712 -22 710 Q-10 708 -10 738 Q-12 764 -28 766 Q-44 766 -42 742 Z" fill="var(--sk-blue-band)" opacity="0.22"/>
      <path d="M6 764 C-2 732 18 688 54 676 C76 646 124 636 164 654 C194 634 248 634 278 660 C318 656 356 676 368 708 C390 720 390 764 374 794 C354 832 308 842 254 836 C212 848 148 846 108 834 C54 840 16 812 6 764 Z" fill="var(--sk-blue-band)" opacity="0.22" stroke="var(--sk-blue-line)" stroke-opacity="0.32" stroke-width="2.5"/>
    </g>
    <g id="why-averaging-shadow-2" transform="translate(870 0)">
      <path d="M6 756 C0 722 22 680 62 670 C88 642 138 636 176 656 C212 640 264 648 292 678 C326 686 340 728 328 770 C314 818 268 838 214 832 C164 844 108 838 68 824 C26 820 12 790 6 756 Z" fill="var(--sk-blue-band)" opacity="0.22" stroke="var(--sk-blue-line)" stroke-opacity="0.32" stroke-width="2.5"/>
      <path d="M352 740 Q356 712 370 712 Q384 712 384 742 Q382 768 368 768 Q350 768 352 740 Z" fill="var(--sk-blue-band)" opacity="0.22"/>
    </g>
    <g id="why-averaging-shadow-3" transform="translate(1590 0)">
      <path d="M-50 746 Q-46 714 -30 712 Q-16 712 -16 742 Q-18 772 -34 772 Q-52 770 -50 746 Z" fill="var(--sk-blue-band)" opacity="0.22"/>
      <path d="M8 768 C2 730 24 682 68 672 C96 640 152 632 196 654 C232 632 294 634 330 664 C376 662 414 688 424 726 C434 764 418 806 382 824 C344 844 282 842 232 836 C174 848 106 844 62 828 C24 820 14 796 8 768 Z" fill="var(--sk-blue-band)" opacity="0.22" stroke="var(--sk-blue-line)" stroke-opacity="0.32" stroke-width="2.5"/>
    </g>
  </g>

  <!-- Swaying Grass Tufts at Varied Field Depths -->
  <g id="why-averaging-grass">
    <g id="why-averaging-grass-0" transform="translate(96 672)"><use href="#why-averaging-tuft-b"/></g>
    <g id="why-averaging-grass-1" transform="translate(168 748)"><use href="#why-averaging-tuft-a"/></g>
    <g id="why-averaging-grass-2" transform="translate(332 664)"><use href="#why-averaging-tuft-b"/></g>
    <g id="why-averaging-grass-3" transform="translate(376 742)"><use href="#why-averaging-tuft-a"/></g>
    <g id="why-averaging-grass-4" transform="translate(568 726)"><use href="#why-averaging-tuft-b"/></g>
    <g id="why-averaging-grass-5" transform="translate(618 832)"><use href="#why-averaging-tuft-a"/></g>
    <g id="why-averaging-grass-6" transform="translate(744 696)"><use href="#why-averaging-tuft-b"/></g>
    <g id="why-averaging-grass-7" transform="translate(778 824)"><use href="#why-averaging-tuft-a"/></g>
    <g id="why-averaging-grass-8" transform="translate(932 684)"><use href="#why-averaging-tuft-b"/></g>
    <g id="why-averaging-grass-9" transform="translate(958 764)"><use href="#why-averaging-tuft-a"/></g>
    <g id="why-averaging-grass-10" transform="translate(1136 746)"><use href="#why-averaging-tuft-b"/></g>
    <g id="why-averaging-grass-11" transform="translate(1168 836)"><use href="#why-averaging-tuft-a"/></g>
    <g id="why-averaging-grass-12" transform="translate(1338 666)"><use href="#why-averaging-tuft-b"/></g>
    <g id="why-averaging-grass-13" transform="translate(1372 758)"><use href="#why-averaging-tuft-a"/></g>
    <g id="why-averaging-grass-14" transform="translate(1498 828)"><use href="#why-averaging-tuft-a"/></g>
    <g id="why-averaging-grass-15" transform="translate(1824 736)"><use href="#why-averaging-tuft-b"/></g>
  </g>

  <!-- Signal Cables from the Six Sensor Posts -->
  <g id="why-averaging-cables">
    <path d="M251 688 C256 710 278 724 298 738" fill="none" stroke="var(--sk-navy)" stroke-width="3" stroke-linecap="round"/>
    <path d="M518 776 C524 798 552 806 574 794" fill="none" stroke="var(--sk-navy)" stroke-width="3.4" stroke-linecap="round"/>
    <path d="M665 662 C672 680 690 692 706 704" fill="none" stroke="var(--sk-navy)" stroke-width="2.8" stroke-linecap="round"/>
    <path d="M847 729 C854 750 874 762 894 762" fill="none" stroke="var(--sk-navy)" stroke-width="3.2" stroke-linecap="round"/>
    <path d="M1044 784 C1052 806 1080 812 1098 796" fill="none" stroke="var(--sk-navy)" stroke-width="3.4" stroke-linecap="round"/>
    <path d="M1226 682 C1234 700 1254 712 1274 718" fill="none" stroke="var(--sk-navy)" stroke-width="3" stroke-linecap="round"/>
  </g>

  <!-- Six Point-Sensor Posts at Different Depths (each with glass dome, shine rays, LED) -->
  <g id="why-averaging-sensor-3" transform="translate(655 676) scale(0.80)">
    <use href="#why-averaging-sensor-base"/>
    <circle id="why-averaging-sensor-3-led" cx="15" cy="-35" r="2.6" fill="var(--sk-blue-line)"/>
    <path id="why-averaging-sensor-3-dome" d="M-13 -81 A13 13 0 0 1 13 -81 Z" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="3"/>
    <path id="why-averaging-sensor-3-glint" d="M-8 -83 A8 8 0 0 1 3 -90" fill="none" stroke="var(--sk-card)" stroke-width="2.5" stroke-linecap="round"/>
    <g id="why-averaging-sensor-3-rays" opacity="0">
      <line x1="0" y1="-100" x2="0" y2="-111" stroke="var(--sk-accent)" stroke-width="3.5" stroke-linecap="round"/>
      <line x1="-11" y1="-97" x2="-17" y2="-106" stroke="var(--sk-accent)" stroke-width="3.5" stroke-linecap="round"/>
      <line x1="11" y1="-97" x2="17" y2="-106" stroke="var(--sk-accent)" stroke-width="3.5" stroke-linecap="round"/>
      <line x1="-18" y1="-88" x2="-27" y2="-93" stroke="var(--sk-accent)" stroke-width="3.2" stroke-linecap="round"/>
      <line x1="18" y1="-88" x2="27" y2="-93" stroke="var(--sk-accent)" stroke-width="3.2" stroke-linecap="round"/>
    </g>
  </g>

  <g id="why-averaging-sensor-6" transform="translate(1215 698) scale(0.84)">
    <use href="#why-averaging-sensor-base"/>
    <circle id="why-averaging-sensor-6-led" cx="15" cy="-35" r="2.6" fill="var(--sk-blue-line)"/>
    <path id="why-averaging-sensor-6-dome" d="M-13 -81 A13 13 0 0 1 13 -81 Z" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="3"/>
    <path id="why-averaging-sensor-6-glint" d="M-8 -83 A8 8 0 0 1 3 -90" fill="none" stroke="var(--sk-card)" stroke-width="2.5" stroke-linecap="round"/>
    <g id="why-averaging-sensor-6-rays" opacity="0">
      <line x1="0" y1="-100" x2="0" y2="-111" stroke="var(--sk-accent)" stroke-width="3.5" stroke-linecap="round"/>
      <line x1="-11" y1="-97" x2="-17" y2="-106" stroke="var(--sk-accent)" stroke-width="3.5" stroke-linecap="round"/>
      <line x1="11" y1="-97" x2="17" y2="-106" stroke="var(--sk-accent)" stroke-width="3.5" stroke-linecap="round"/>
      <line x1="-18" y1="-88" x2="-27" y2="-93" stroke="var(--sk-accent)" stroke-width="3.2" stroke-linecap="round"/>
      <line x1="18" y1="-88" x2="27" y2="-93" stroke="var(--sk-accent)" stroke-width="3.2" stroke-linecap="round"/>
    </g>
  </g>

  <g id="why-averaging-sensor-1" transform="translate(240 706) scale(0.86)">
    <use href="#why-averaging-sensor-base"/>
    <circle id="why-averaging-sensor-1-led" cx="15" cy="-35" r="2.6" fill="var(--sk-blue-line)"/>
    <path id="why-averaging-sensor-1-dome" d="M-13 -81 A13 13 0 0 1 13 -81 Z" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="3"/>
    <path id="why-averaging-sensor-1-glint" d="M-8 -83 A8 8 0 0 1 3 -90" fill="none" stroke="var(--sk-card)" stroke-width="2.5" stroke-linecap="round"/>
    <g id="why-averaging-sensor-1-rays" opacity="0">
      <line x1="0" y1="-100" x2="0" y2="-111" stroke="var(--sk-accent)" stroke-width="3.5" stroke-linecap="round"/>
      <line x1="-11" y1="-97" x2="-17" y2="-106" stroke="var(--sk-accent)" stroke-width="3.5" stroke-linecap="round"/>
      <line x1="11" y1="-97" x2="17" y2="-106" stroke="var(--sk-accent)" stroke-width="3.5" stroke-linecap="round"/>
      <line x1="-18" y1="-88" x2="-27" y2="-93" stroke="var(--sk-accent)" stroke-width="3.2" stroke-linecap="round"/>
      <line x1="18" y1="-88" x2="27" y2="-93" stroke="var(--sk-accent)" stroke-width="3.2" stroke-linecap="round"/>
    </g>
  </g>

  <g id="why-averaging-sensor-4" transform="translate(835 748) scale(0.94)">
    <use href="#why-averaging-sensor-base"/>
    <circle id="why-averaging-sensor-4-led" cx="15" cy="-35" r="2.6" fill="var(--sk-blue-line)"/>
    <path id="why-averaging-sensor-4-dome" d="M-13 -81 A13 13 0 0 1 13 -81 Z" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="3"/>
    <path id="why-averaging-sensor-4-glint" d="M-8 -83 A8 8 0 0 1 3 -90" fill="none" stroke="var(--sk-card)" stroke-width="2.5" stroke-linecap="round"/>
    <g id="why-averaging-sensor-4-rays" opacity="0">
      <line x1="0" y1="-100" x2="0" y2="-111" stroke="var(--sk-accent)" stroke-width="3.5" stroke-linecap="round"/>
      <line x1="-11" y1="-97" x2="-17" y2="-106" stroke="var(--sk-accent)" stroke-width="3.5" stroke-linecap="round"/>
      <line x1="11" y1="-97" x2="17" y2="-106" stroke="var(--sk-accent)" stroke-width="3.5" stroke-linecap="round"/>
      <line x1="-18" y1="-88" x2="-27" y2="-93" stroke="var(--sk-accent)" stroke-width="3.2" stroke-linecap="round"/>
      <line x1="18" y1="-88" x2="27" y2="-93" stroke="var(--sk-accent)" stroke-width="3.2" stroke-linecap="round"/>
    </g>
  </g>

  <g id="why-averaging-sensor-2" transform="translate(505 796) scale(1.02)">
    <use href="#why-averaging-sensor-base"/>
    <circle id="why-averaging-sensor-2-led" cx="15" cy="-35" r="2.6" fill="var(--sk-blue-line)"/>
    <path id="why-averaging-sensor-2-dome" d="M-13 -81 A13 13 0 0 1 13 -81 Z" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="3"/>
    <path id="why-averaging-sensor-2-glint" d="M-8 -83 A8 8 0 0 1 3 -90" fill="none" stroke="var(--sk-card)" stroke-width="2.5" stroke-linecap="round"/>
    <g id="why-averaging-sensor-2-rays" opacity="0">
      <line x1="0" y1="-100" x2="0" y2="-111" stroke="var(--sk-accent)" stroke-width="3.5" stroke-linecap="round"/>
      <line x1="-11" y1="-97" x2="-17" y2="-106" stroke="var(--sk-accent)" stroke-width="3.5" stroke-linecap="round"/>
      <line x1="11" y1="-97" x2="17" y2="-106" stroke="var(--sk-accent)" stroke-width="3.5" stroke-linecap="round"/>
      <line x1="-18" y1="-88" x2="-27" y2="-93" stroke="var(--sk-accent)" stroke-width="3.2" stroke-linecap="round"/>
      <line x1="18" y1="-88" x2="27" y2="-93" stroke="var(--sk-accent)" stroke-width="3.2" stroke-linecap="round"/>
    </g>
  </g>

  <g id="why-averaging-sensor-5" transform="translate(1030 804) scale(1.04)">
    <use href="#why-averaging-sensor-base"/>
    <circle id="why-averaging-sensor-5-led" cx="15" cy="-35" r="2.6" fill="var(--sk-blue-line)"/>
    <path id="why-averaging-sensor-5-dome" d="M-13 -81 A13 13 0 0 1 13 -81 Z" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="3"/>
    <path id="why-averaging-sensor-5-glint" d="M-8 -83 A8 8 0 0 1 3 -90" fill="none" stroke="var(--sk-card)" stroke-width="2.5" stroke-linecap="round"/>
    <g id="why-averaging-sensor-5-rays" opacity="0">
      <line x1="0" y1="-100" x2="0" y2="-111" stroke="var(--sk-accent)" stroke-width="3.5" stroke-linecap="round"/>
      <line x1="-11" y1="-97" x2="-17" y2="-106" stroke="var(--sk-accent)" stroke-width="3.5" stroke-linecap="round"/>
      <line x1="11" y1="-97" x2="17" y2="-106" stroke="var(--sk-accent)" stroke-width="3.5" stroke-linecap="round"/>
      <line x1="-18" y1="-88" x2="-27" y2="-93" stroke="var(--sk-accent)" stroke-width="3.2" stroke-linecap="round"/>
      <line x1="18" y1="-88" x2="27" y2="-93" stroke="var(--sk-accent)" stroke-width="3.2" stroke-linecap="round"/>
    </g>
  </g>

  <!-- Step 2 Only: Moving Cloud-Gap Boundary Guides (invisible before Step 2) -->
  <g id="why-averaging-boundary-guides" opacity="0">
    <g id="why-averaging-boundary-a" transform="translate(522 0)" opacity="0">
      <line x1="0" y1="546" x2="0" y2="836" stroke="var(--sk-accent)" stroke-width="3.5" stroke-dasharray="10 8" stroke-linecap="round"/>
      <polygon points="0,564 -9,550 9,550" fill="var(--sk-accent)"/>
      <polygon points="0,824 -9,838 9,838" fill="var(--sk-accent)"/>
    </g>
    <g id="why-averaging-boundary-b" transform="translate(1254 0)" opacity="0">
      <line x1="0" y1="546" x2="0" y2="836" stroke="var(--sk-accent)" stroke-width="3.5" stroke-dasharray="10 8" stroke-linecap="round"/>
      <polygon points="0,564 -9,550 9,550" fill="var(--sk-accent)"/>
      <polygon points="0,824 -9,838 9,838" fill="var(--sk-accent)"/>
    </g>
    <g id="why-averaging-boundary-c" transform="translate(1900 0)" opacity="0">
      <line x1="0" y1="546" x2="0" y2="836" stroke="var(--sk-accent)" stroke-width="3.5" stroke-dasharray="10 8" stroke-linecap="round"/>
      <polygon points="0,564 -9,550 9,550" fill="var(--sk-accent)"/>
      <polygon points="0,824 -9,838 9,838" fill="var(--sk-accent)"/>
    </g>
  </g>

  <!-- Three Torn Drifting Clouds (pass directly in front of the sun, below p1/p2) -->
  <g id="why-averaging-clouds" clip-path="url(#why-averaging-sky-clip)">
    <g id="why-averaging-cloud-1" transform="translate(140 0)">
      <path d="M-42 534 Q-38 522 -24 522 Q-12 522 -10 532 Q-12 542 -28 542 Q-42 542 -42 534 Z" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="3.5" stroke-linejoin="round"/>
      <path d="M6 538 C-2 524 18 504 54 498 C76 482 124 476 164 486 C194 474 248 474 278 490 C318 488 356 498 368 514 C390 520 390 538 374 546 L22 546 C10 546 10 542 6 538 Z" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="4" stroke-linejoin="round"/>
      <path d="M16 538 L374 538 C378 543 374 546 368 546 L22 546 C15 546 12 542 16 538 Z" fill="var(--sk-pale-strong)"/>
      <path d="M72 520 Q112 510 150 518 M206 512 Q248 504 286 514 M304 524 Q332 520 352 526" fill="none" stroke="var(--sk-pale-border)" stroke-width="2.6" stroke-linecap="round"/>
    </g>

    <g id="why-averaging-cloud-2" transform="translate(870 0)">
      <path d="M6 536 C0 520 22 502 62 496 C88 480 138 476 176 488 C212 478 264 482 292 498 C326 502 340 522 328 540 L20 544 C10 544 10 540 6 536 Z" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="4" stroke-linejoin="round"/>
      <path d="M16 536 L326 534 C328 540 322 544 314 544 L20 544 C14 544 12 540 16 536 Z" fill="var(--sk-pale-strong)"/>
      <path d="M68 518 Q110 508 148 516 M192 514 Q236 506 276 516" fill="none" stroke="var(--sk-pale-border)" stroke-width="2.6" stroke-linecap="round"/>
      <path d="M352 532 Q356 520 370 520 Q384 520 384 532 Q382 542 368 542 Q352 542 352 532 Z" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="3.5" stroke-linejoin="round"/>
    </g>

    <g id="why-averaging-cloud-3" transform="translate(1590 0)">
      <path d="M-50 536 Q-46 522 -30 522 Q-16 522 -16 534 Q-18 544 -34 544 Q-50 544 -50 536 Z" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="3.5" stroke-linejoin="round"/>
      <path d="M8 538 C2 522 24 500 68 494 C96 478 152 474 196 486 C232 474 294 474 330 492 C376 490 414 504 424 522 C432 534 424 546 408 546 L24 546 C12 546 12 542 8 538 Z" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="4" stroke-linejoin="round"/>
      <path d="M18 538 L414 538 C416 543 412 546 406 546 L24 546 C16 546 14 542 18 538 Z" fill="var(--sk-pale-strong)"/>
      <path d="M84 518 Q132 508 178 518 M236 512 Q284 502 328 514 M346 524 Q380 518 404 526" fill="none" stroke="var(--sk-pale-border)" stroke-width="2.6" stroke-linecap="round"/>
    </g>
  </g>

  <!-- Right-Side Post Plaque: 'About 1 s' (Fixed Reported Duration) -->
  <g id="why-averaging-plaque">
    <ellipse cx="1618" cy="776" rx="34" ry="8" fill="var(--sk-pale-strong)"/>
    <rect x="1596" y="766" width="44" height="12" rx="3" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="3.2"/>
    <circle cx="1605" cy="772" r="2.2" fill="var(--sk-navy)"/>
    <circle cx="1631" cy="772" r="2.2" fill="var(--sk-navy)"/>
    <rect x="1608" y="712" width="20" height="54" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="3.8"/>
    <rect x="1620" y="714" width="6" height="50" fill="var(--sk-pale-strong)"/>
    <rect x="1596" y="712" width="44" height="9" rx="2" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="3"/>
    <rect x="1448" y="602" width="340" height="112" rx="14" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="4.5"/>
    <rect x="1460" y="614" width="316" height="88" rx="8" fill="none" stroke="var(--sk-pale-border)" stroke-width="2.5"/>
    <rect id="why-averaging-plaque-accent" x="1442" y="596" width="352" height="124" rx="18" fill="none" stroke="var(--sk-accent)" stroke-width="5" opacity="0"/>
    <circle cx="1472" cy="626" r="3.5" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="2"/>
    <circle cx="1764" cy="626" r="3.5" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="2"/>
    <circle cx="1472" cy="690" r="3.5" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="2"/>
    <circle cx="1764" cy="690" r="3.5" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="2"/>
    <text x="1618" y="678" text-anchor="middle" font-family="inherit" font-size="58" font-weight="650" fill="var(--sk-navy)">About 1 s</text>
  </g>

  <!-- Label: 'Six locations' (on white plate, lower-left of field) -->
  <g id="why-averaging-label-locations">
    <rect x="116" y="786" width="306" height="56" rx="12" fill="var(--sk-card)" stroke="var(--sk-blue-line)" stroke-width="3"/>
    <text x="269" y="828" text-anchor="middle" font-family="inherit" font-size="40" font-weight="650" fill="var(--sk-navy)">Six locations</text>
  </g>

  <!-- Label: 'Schematic' (on white plate, bottom-right corner) -->
  <g id="why-averaging-label-schematic">
    <rect x="1566" y="790" width="240" height="54" rx="12" fill="var(--sk-card)" stroke="var(--sk-pale-border)" stroke-width="3"/>
    <text x="1686" y="831" text-anchor="middle" font-family="inherit" font-size="40" font-weight="650" fill="var(--sk-navy)">Schematic</text>
  </g>
</svg>`;

JavaScript
FILE: scene.js
Scene.register('why-averaging', {
  setup(api) {
    const root = api.slide;
    const q = (id) => root.querySelector('#why-averaging-' + id);

    // Three torn clouds with exact horizontal shadow spans matching their SVG paths
    this.PERIOD = 2500;
    this.SPEED = 84; // steady illustrated wind speed (px/s)
    this.PHASE0 = 640; // opens with lit gap across middle sensors and clouds on either side

    this.clouds = [
      {
        el: q('cloud-1'),
        shadow: q('shadow-1'),
        baseOffset: 0,
        spans: [
          [-42, -10],
          [6, 382],
        ],
        trailingEdge: 382,
      },
      {
        el: q('cloud-2'),
        shadow: q('shadow-2'),
        baseOffset: 730,
        spans: [
          [6, 330],
          [352, 384],
        ],
        trailingEdge: 384,
      },
      {
        el: q('cloud-3'),
        shadow: q('shadow-3'),
        baseOffset: 1450,
        spans: [
          [-50, -16],
          [8, 426],
        ],
        trailingEdge: 426,
      },
    ];

    // Six solar point sensors at their field x-coordinates
    this.sensors = [
      { id: 1, x: 240 },
      { id: 2, x: 505 },
      { id: 3, x: 655 },
      { id: 4, x: 835 },
      { id: 5, x: 1030 },
      { id: 6, x: 1215 },
    ].map((s) => ({
      x: s.x,
      dome: q('sensor-' + s.id + '-dome'),
      rays: q('sensor-' + s.id + '-rays'),
      led: q('sensor-' + s.id + '-led'),
      litState: null,
    }));

    // Step 2 moving-boundary guides (one per cloud trailing / gap leading edge)
    this.boundaryGroup = q('boundary-guides');
    this.boundaries = [
      q('boundary-a'),
      q('boundary-b'),
      q('boundary-c'),
    ];
    this.plaqueAccent = q('plaque-accent');

    // Quiet natural motions: windmill rotor, sun rays, and swaying grass tufts
    this.windmillRotor = q('windmill-rotor');
    this.sunRays = q('sun-rays');

    const grassCoords = [
      [96, 672, 0.0, 1.0],
      [168, 748, 0.6, 1.15],
      [332, 664, 1.2, 0.9],
      [376, 742, 1.7, 1.1],
      [568, 726, 2.3, 0.95],
      [618, 832, 2.9, 1.2],
      [744, 696, 3.4, 0.9],
      [778, 824, 4.0, 1.15],
      [932, 684, 4.5, 0.85],
      [958, 764, 5.1, 1.1],
      [1136, 746, 5.6, 0.95],
      [1168, 836, 0.4, 1.2],
      [1338, 666, 1.1, 0.9],
      [1372, 758, 1.9, 1.1],
      [1498, 828, 2.7, 1.15],
      [1824, 736, 3.8, 0.95],
    ];
    this.grass = grassCoords.map((g, i) => ({
      el: q('grass-' + i),
      x: g[0],
      y: g[1],
      phase: g[2],
      amp: g[3],
    }));

    this.currentStep = 1;
    this.step2Start = 0;
  },

  step(n, api) {
    this.currentStep = n;
    if (n >= 2) {
      this.step2Start = api.stepStarted || 0;
    }
  },

  draw(api, t, dt) {
    const PERIOD = this.PERIOD;
    const shift = this.PHASE0 + t * this.SPEED;
    const cloudXs = new Array(3);

    // 1. Drift clouds and their matching ground shadows at the exact same horizontal position
    for (let i = 0; i < this.clouds.length; i++) {
      const c = this.clouds[i];
      const wrapped = (((c.baseOffset + shift) % PERIOD) + PERIOD) % PERIOD - 500;
      cloudXs[i] = wrapped;
      const tr = 'translate(' + wrapped.toFixed(1) + ' 0)';
      if (c.el) c.el.setAttribute('transform', tr);
      if (c.shadow) c.shadow.setAttribute('transform', tr);
    }

    // 2. Evaluate sunlight vs. shadow at each of the six point sensors
    const edgeSoft = 18; // smooth transition band at torn cloud edge (px)
    for (let i = 0; i < this.sensors.length; i++) {
      const s = this.sensors[i];
      let shadowDepth = 0;

      for (let j = 0; j < this.clouds.length; j++) {
        const cx = cloudXs[j];
        const spans = this.clouds[j].spans;
        for (let k = 0; k < spans.length; k++) {
          const left = cx + spans[k][0];
          const right = cx + spans[k][1];
          if (s.x >= left - edgeSoft && s.x <= right + edgeSoft) {
            const distIn = Math.min(s.x - left, right - s.x);
            const cov = Math.max(0, Math.min(1, (distIn + edgeSoft) / (2 * edgeSoft)));
            if (cov > shadowDepth) shadowDepth = cov;
          }
        }
      }

      const sunLight = 1 - shadowDepth;
      const isLit = sunLight > 0.45;

      if (s.litState !== isLit) {
        s.litState = isLit;
        if (s.dome) {
          s.dome.setAttribute('fill', isLit ? 'var(--sk-accent-soft)' : 'var(--sk-pale-strong)');
          s.dome.setAttribute('stroke', isLit ? 'var(--sk-accent)' : 'var(--sk-navy)');
        }
        if (s.led) {
          s.led.setAttribute('fill', isLit ? 'var(--sk-accent)' : 'var(--sk-blue-line)');
        }
      }

      if (s.rays) {
        const rayOpacity = sunLight > 0.3 ? Math.min(1, (sunLight - 0.3) / 0.55) : 0;
        s.rays.setAttribute('opacity', rayOpacity.toFixed(2));
        if (rayOpacity > 0.01) {
          const pulse = 1 + 0.06 * Math.sin(t * 4.2 + i * 1.1);
          s.rays.setAttribute('transform', 'translate(0 ' + (-86 * (1 - pulse)).toFixed(2) + ') scale(' + pulse.toFixed(3) + ')');
        }
      }
    }

    // 3. Step 2: smoothly reveal moving cloud-gap boundary guides & emphasize the 'About 1 s' plaque
    let step2Alpha = 0;
    if (this.currentStep >= 2) {
      const elapsed = Math.max(0, t - this.step2Start);
      const u = Math.min(1, elapsed / 0.5);
      step2Alpha = u * u * (3 - 2 * u);
    }

    if (this.boundaryGroup) {
      this.boundaryGroup.setAttribute('opacity', step2Alpha.toFixed(3));
    }
    if (this.plaqueAccent) {
      const plaquePulse = step2Alpha * (0.72 + 0.28 * Math.sin(t * 2.6));
      this.plaqueAccent.setAttribute('opacity', plaquePulse.toFixed(3));
    }

    if (step2Alpha > 0.005) {
      for (let i = 0; i < this.clouds.length; i++) {
        const guide = this.boundaries[i];
        if (!guide) continue;
        const edgeX = cloudXs[i] + this.clouds[i].trailingEdge;
        // Fade each moving boundary cleanly in/out across the sensor field [140..1360]
        let fieldVis = 0;
        if (edgeX > 140 && edgeX < 1360) {
          const fadeIn = Math.min(1, (edgeX - 140) / 90);
          const fadeOut = Math.min(1, (1360 - edgeX) / 90);
          fieldVis = Math.min(fadeIn, fadeOut);
        }
        guide.setAttribute('opacity', fieldVis.toFixed(2));
        if (fieldVis > 0.01) {
          guide.setAttribute('transform', 'translate(' + edgeX.toFixed(1) + ' 0)');
        }
      }
    }

    // 4. Quiet continuous natural motions: windmill, sun rays, swaying grass
    if (this.windmillRotor) {
      const angle = (t * 62) % 360;
      this.windmillRotor.setAttribute('transform', 'translate(443 530) rotate(' + angle.toFixed(1) + ')');
    }

    if (this.sunRays) {
      const sunAngle = (t * 6) % 360;
      this.sunRays.setAttribute('transform', 'rotate(' + sunAngle.toFixed(2) + ')');
    }

    for (let i = 0; i < this.grass.length; i++) {
      const g = this.grass[i];
      if (!g.el) continue;
      // Steady rightward breeze bias + gentle multi-harmonic sway
      const sway = (4.5 + 5.0 * Math.sin(t * 2.1 + g.phase) + 1.8 * Math.sin(t * 4.7 + g.phase * 1.7)) * g.amp;
      g.el.setAttribute('transform', 'translate(' + g.x + ' ' + g.y + ') rotate(' + sway.toFixed(2) + ')');
    }
  },

  dispose() {
    this.clouds = null;
    this.sensors = null;
    this.boundaries = null;
    this.grass = null;
  },
});

JSON