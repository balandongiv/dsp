const ART = `<svg id="impulse-definition-svg" xmlns="http://www.w3.org/2000/svg" viewBox="0 236 1920 628" width="1920" height="628">
  <defs>
    <clipPath id="impulse-definition-plot-clip">
      <rect x="234" y="294" width="1192" height="328"/>
    </clipPath>
    <clipPath id="impulse-definition-sea-clip">
      <rect x="0" y="533" width="1920" height="153"/>
    </clipPath>
  </defs>
  <g id="impulse-definition-art" transform="translate(0 30)">

  <!-- Distant coastal horizon & calm sky clouds -->
  <g id="impulse-definition-backdrop">
    <path d="M 0 533 L 0 520 Q 110 508 215 518 Q 315 506 430 523 L 490 533 Z" fill="var(--sk-pale)" stroke="var(--sk-pale-border)" stroke-width="2" stroke-linejoin="round"/>
    <path d="M 1360 533 L 1435 519 Q 1545 505 1660 518 Q 1785 508 1920 521 L 1920 533 Z" fill="var(--sk-pale)" stroke="var(--sk-pale-border)" stroke-width="2" stroke-linejoin="round"/>

    <g id="impulse-definition-cloud-1" transform="translate(382 418)">
      <path d="M -52 12 L 54 12 C 62 12 66 4 58 -2 C 53 -6 46 -5 41 -3 C 38 -15 24 -22 10 -18 C 2 -27 -18 -26 -24 -12 C -34 -16 -46 -9 -47 1 C -56 1 -60 12 -52 12 Z" fill="var(--sk-card)" stroke="var(--sk-pale-border)" stroke-width="2" stroke-linejoin="round"/>
    </g>

    <g id="impulse-definition-cloud-2" transform="translate(1038 364)">
      <path d="M -46 10 L 48 10 C 55 10 58 2 50 -2 C 44 -6 38 -5 33 -2 C 30 -14 16 -19 4 -15 C -5 -24 -22 -21 -26 -10 C -36 -12 -46 -6 -45 2 C -53 2 -53 10 -46 10 Z" fill="var(--sk-card)" stroke="var(--sk-pale-border)" stroke-width="2" stroke-linejoin="round"/>
    </g>

    <g id="impulse-definition-cloud-3" transform="translate(1826 482)">
      <path d="M -38 8 L 40 8 C 46 8 49 1 42 -2 C 36 -5 31 -4 26 -1 C 22 -11 10 -15 0 -11 C -7 -18 -21 -15 -24 -6 C -33 -7 -41 -2 -39 3 C -45 3 -44 8 -38 8 Z" fill="var(--sk-card)" stroke="var(--sk-pale-border)" stroke-width="2" stroke-linejoin="round"/>
    </g>
  </g>

  <!-- Seabed strata & calm ocean backdrop -->
  <g id="impulse-definition-seabed">
    <rect x="0" y="606" width="1920" height="80" fill="var(--sk-pale)"/>
    <path d="M 0 606 L 1424 606 L 1456 626 L 1920 626 L 1920 686 L 0 686 Z" fill="var(--sk-pale)"/>
    <path d="M 1424 606 L 1456 626 L 1920 626" fill="none" stroke="var(--sk-pale-border)" stroke-width="2.5" stroke-linejoin="round"/>

    <!-- Deep ocean floor band holding the pale remember plate -->
    <rect x="0" y="686" width="1920" height="178" fill="var(--sk-blue-band)"/>
    <line x1="0" y1="686" x2="1920" y2="686" stroke="var(--sk-navy)" stroke-width="3"/>
    <path d="M 0 726 Q 320 714 640 728 T 1280 722 T 1920 730" fill="none" stroke="var(--sk-blue-deep)" stroke-width="2.5" opacity="0.65"/>
  </g>

  <!-- Calm sea back fill (MAV = 1.00 level down to zero seabed line) -->
  <g id="impulse-definition-sea-back">
    <rect x="0" y="533" width="1424" height="73" fill="var(--sk-pale-strong)"/>
    <path d="M 1424 533 L 1920 533 L 1920 686 L 1424 686 Z" fill="var(--sk-pale-strong)"/>
    <path d="M 1424 606 L 1456 626 L 1920 626 L 1920 686 L 1424 686 Z" fill="var(--sk-blue-line)" opacity="0.16"/>
    <!-- Subtle calm sea ripples populated by scene.js -->
    <g id="impulse-definition-wave-ripples" clip-path="url(#impulse-definition-sea-clip)"></g>
  </g>

  <!-- Faint horizontal reference guides (y = 2 and y = 3) -->
  <g id="impulse-definition-grid-guides">
    <line x1="232" y1="387" x2="1424" y2="387" stroke="var(--sk-pale-border)" stroke-width="2" stroke-dasharray="6 10" stroke-linecap="round"/>
    <line x1="232" y1="460" x2="1424" y2="460" stroke="var(--sk-pale-border)" stroke-width="2" stroke-dasharray="6 10" stroke-linecap="round"/>
  </g>

  <!-- Return path sits behind the calm blue secondary tower -->
  <g id="impulse-definition-flow-paths">
    <path id="impulse-definition-path-peak" d="M 1424 314 C 1492 314 1498 369 1564 369" fill="none" stroke="var(--sk-accent)" stroke-width="3.5" stroke-dasharray="9 8" stroke-linecap="round"/>
    <path d="M 1552 361 L 1566 369 L 1552 377" fill="none" stroke="var(--sk-accent)" stroke-width="3.5" stroke-linecap="round" stroke-linejoin="round"/>

    <path id="impulse-definition-path-mav" d="M 1424 533 C 1492 533 1498 475 1564 475" fill="none" stroke="var(--sk-blue-mid)" stroke-width="3.5" stroke-dasharray="9 8" stroke-linecap="round"/>
    <path d="M 1552 467 L 1566 475 L 1552 483" fill="none" stroke="var(--sk-blue-mid)" stroke-width="3.5" stroke-linecap="round" stroke-linejoin="round"/>

    <line id="impulse-definition-path-return" x1="1560" y1="422" x2="974" y2="422" stroke="var(--sk-navy)" stroke-width="3.5" stroke-dasharray="10 9" stroke-linecap="round"/>
    <path id="impulse-definition-return-arrow" d="M 984 414 L 970 422 L 984 430" fill="none" stroke="var(--sk-navy)" stroke-width="3.5" stroke-linecap="round" stroke-linejoin="round"/>
  </g>

  <!-- Clipped streaming plot region (x = 234..1426) -->
  <g id="impulse-definition-plot-stream" clip-path="url(#impulse-definition-plot-clip)">
    <!-- Soft flat seabed ground shadows under the two towers -->
    <ellipse id="impulse-definition-shadow-peak" cx="606" cy="606" rx="52" ry="6" fill="var(--sk-pale-border)" opacity="0.72"/>
    <ellipse id="impulse-definition-shadow-second" cx="1198" cy="606" rx="52" ry="6" fill="var(--sk-pale-border)" opacity="0.72"/>

    <!-- Empty group for repeated zero-value seabed markers built from Signals.B -->
    <g id="impulse-definition-zero-stems"></g>

    <!-- Empty group for scrolling wraparound stems/towers built in setup -->
    <g id="impulse-definition-stream-extra"></g>

    <!-- Secondary blue coastal tower (sample 7, |B[6]| = 4) -->
    <g id="impulse-definition-tower-second" transform="translate(1198 0)">
      <!-- Tapered concrete caisson base (y = 528..606) -->
      <polygon points="-32,606 -28,528 28,528 32,606" fill="var(--sk-pale-strong)"/>
      <polygon points="0,528 28,528 32,606 0,606" fill="var(--sk-pale-border)"/>
      <line x1="-29" y1="560" x2="29" y2="560" stroke="var(--sk-blue-line)" stroke-width="2"/>
      <line x1="-30" y1="584" x2="30" y2="584" stroke="var(--sk-blue-line)" stroke-width="2"/>
      <polygon points="-32,606 -28,528 28,528 32,606" fill="none" stroke="var(--sk-navy)" stroke-width="4" stroke-linejoin="round"/>
      <!-- Caisson deck cap above water level -->
      <rect x="-31" y="523" width="62" height="7" rx="3" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="3"/>

      <!-- Main tapered shaft (y = 376..523) -->
      <polygon points="-25,523 -18,376 18,376 25,523" fill="var(--sk-blue-mid)"/>
      <!-- Calm horizontal daymark bands -->
      <polygon points="-23.5,488 -21.8,452 21.8,452 23.5,488" fill="var(--sk-pale-strong)"/>
      <polygon points="-20.5,424 -19.2,396 19.2,396 20.5,424" fill="var(--sk-pale-strong)"/>
      <line x1="-23.5" y1="488" x2="23.5" y2="488" stroke="var(--sk-navy)" stroke-width="2"/>
      <line x1="-21.8" y1="452" x2="21.8" y2="452" stroke="var(--sk-navy)" stroke-width="2"/>
      <line x1="-20.5" y1="424" x2="20.5" y2="424" stroke="var(--sk-navy)" stroke-width="2"/>
      <line x1="-19.2" y1="396" x2="19.2" y2="396" stroke="var(--sk-navy)" stroke-width="2"/>
      <polygon points="-25,523 -18,376 18,376 25,523" fill="none" stroke="var(--sk-navy)" stroke-width="4" stroke-linejoin="round"/>

      <!-- Arched doorway -->
      <path d="M -8 523 L -8 504 A 8 8 0 0 1 8 504 L 8 523 Z" fill="var(--sk-blue-deep)" stroke="var(--sk-navy)" stroke-width="2.5"/>
      <!-- Porthole windows -->
      <circle cx="0" cy="470" r="6" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2.5"/>
      <line x1="-5" y1="470" x2="5" y2="470" stroke="var(--sk-navy)" stroke-width="1.5"/>
      <line x1="0" y1="465" x2="0" y2="475" stroke="var(--sk-navy)" stroke-width="1.5"/>
      <circle cx="0" cy="410" r="5.5" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2.5"/>
      <line x1="-4.5" y1="410" x2="4.5" y2="410" stroke="var(--sk-navy)" stroke-width="1.5"/>

      <!-- Gallery corbel & deck -->
      <polygon points="-18,376 -28,368 28,368 18,376" fill="var(--sk-blue-deep)" stroke="var(--sk-navy)" stroke-width="3" stroke-linejoin="round"/>
      <rect x="-30" y="362" width="60" height="7" rx="2.5" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="3"/>

      <!-- Lantern glass room & dormant Fresnel lens -->
      <rect x="-15" y="330" width="30" height="32" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="3"/>
      <rect x="-7" y="338" width="14" height="17" rx="2" fill="var(--sk-blue-line)" stroke="var(--sk-navy)" stroke-width="2"/>
      <line x1="-7" y1="344" x2="7" y2="344" stroke="var(--sk-pale)" stroke-width="1.5"/>
      <line x1="-7" y1="349" x2="7" y2="349" stroke="var(--sk-pale)" stroke-width="1.5"/>
      <line x1="-6" y1="330" x2="-6" y2="362" stroke="var(--sk-navy)" stroke-width="1.8"/>
      <line x1="6" y1="330" x2="6" y2="362" stroke="var(--sk-navy)" stroke-width="1.8"/>

      <!-- Gallery iron railing -->
      <line x1="-29" y1="354" x2="29" y2="354" stroke="var(--sk-navy)" stroke-width="2.5" stroke-linecap="round"/>
      <line x1="-27" y1="354" x2="-27" y2="362" stroke="var(--sk-navy)" stroke-width="2"/>
      <line x1="-18" y1="354" x2="-18" y2="362" stroke="var(--sk-navy)" stroke-width="2"/>
      <line x1="18" y1="354" x2="18" y2="362" stroke="var(--sk-navy)" stroke-width="2"/>
      <line x1="27" y1="354" x2="27" y2="362" stroke="var(--sk-navy)" stroke-width="2"/>

      <!-- Domed cupola peaking exactly at y = 314 (4.00 m/s²) -->
      <path d="M -18 330 Q -18 314 0 314 Q 18 314 18 330 Z" fill="var(--sk-blue-deep)" stroke="var(--sk-navy)" stroke-width="4" stroke-linejoin="round"/>
      <line x1="-19" y1="330" x2="19" y2="330" stroke="var(--sk-navy)" stroke-width="3.5" stroke-linecap="round"/>
    </g>

    <!-- Hero slim orange lighthouse tower (sample 3, B[2] = 4) -->
    <g id="impulse-definition-tower-peak" transform="translate(606 0)">
      <!-- Gentle flat textbook lighthouse beam (behind glass mullions) -->
      <g id="impulse-definition-beam" opacity="0.72">
        <polygon points="-15,340 -142,324 -142,366 -15,352" fill="var(--sk-accent-soft)"/>
        <polygon points="15,340 140,324 140,366 15,352" fill="var(--sk-accent-soft)"/>
        <line x1="-15" y1="340" x2="-142" y2="324" stroke="var(--sk-accent)" stroke-width="1.5" stroke-dasharray="6 6"/>
        <line x1="15" y1="340" x2="140" y2="324" stroke="var(--sk-accent)" stroke-width="1.5" stroke-dasharray="6 6"/>
      </g>

      <!-- Tapered concrete caisson base (y = 528..606) -->
      <polygon points="-32,606 -28,528 28,528 32,606" fill="var(--sk-pale-strong)"/>
      <polygon points="0,528 28,528 32,606 0,606" fill="var(--sk-pale-border)"/>
      <line x1="-29" y1="560" x2="29" y2="560" stroke="var(--sk-blue-line)" stroke-width="2"/>
      <line x1="-30" y1="584" x2="30" y2="584" stroke="var(--sk-blue-line)" stroke-width="2"/>
      <circle cx="-18" cy="544" r="2.2" fill="var(--sk-navy)"/>
      <circle cx="18" cy="544" r="2.2" fill="var(--sk-navy)"/>
      <circle cx="-20" cy="572" r="2.2" fill="var(--sk-navy)"/>
      <circle cx="20" cy="572" r="2.2" fill="var(--sk-navy)"/>
      <polygon points="-32,606 -28,528 28,528 32,606" fill="none" stroke="var(--sk-navy)" stroke-width="4" stroke-linejoin="round"/>
      <!-- Caisson deck cap right above calm sea level -->
      <rect x="-31" y="523" width="62" height="7" rx="3" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="3"/>

      <!-- Main tapered slim orange tower shaft (y = 376..523) -->
      <polygon points="-25,523 -18,376 18,376 25,523" fill="var(--sk-accent)"/>
      <!-- Soft flat daymark bands -->
      <polygon points="-23.5,488 -21.8,452 21.8,452 23.5,488" fill="var(--sk-accent-soft)"/>
      <polygon points="-20.5,424 -19.2,396 19.2,396 20.5,424" fill="var(--sk-accent-soft)"/>
      <line x1="-23.5" y1="488" x2="23.5" y2="488" stroke="var(--sk-navy)" stroke-width="2"/>
      <line x1="-21.8" y1="452" x2="21.8" y2="452" stroke="var(--sk-navy)" stroke-width="2"/>
      <line x1="-20.5" y1="424" x2="20.5" y2="424" stroke="var(--sk-navy)" stroke-width="2"/>
      <line x1="-19.2" y1="396" x2="19.2" y2="396" stroke="var(--sk-navy)" stroke-width="2"/>
      <polygon points="-25,523 -18,376 18,376 25,523" fill="none" stroke="var(--sk-navy)" stroke-width="4" stroke-linejoin="round"/>

      <!-- Arched lighthouse door -->
      <path d="M -8 523 L -8 504 A 8 8 0 0 1 8 504 L 8 523 Z" fill="var(--sk-navy)" stroke="var(--sk-navy)" stroke-width="2"/>
      <circle cx="4" cy="513" r="1.4" fill="var(--sk-card)"/>

      <!-- Porthole windows -->
      <circle cx="0" cy="470" r="6" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2.5"/>
      <line x1="-5" y1="470" x2="5" y2="470" stroke="var(--sk-navy)" stroke-width="1.5"/>
      <line x1="0" y1="465" x2="0" y2="475" stroke="var(--sk-navy)" stroke-width="1.5"/>
      <circle cx="0" cy="410" r="5.5" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2.5"/>
      <line x1="-4.5" y1="410" x2="4.5" y2="410" stroke="var(--sk-navy)" stroke-width="1.5"/>

      <!-- Gallery corbel & deck -->
      <polygon points="-18,376 -28,368 28,368 18,376" fill="var(--sk-navy)" stroke="var(--sk-navy)" stroke-width="3" stroke-linejoin="round"/>
      <rect x="-30" y="362" width="60" height="7" rx="2.5" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="3"/>

      <!-- Lantern glass room & glowing orange Fresnel lens drum -->
      <rect x="-15" y="330" width="30" height="32" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="3"/>
      <rect x="-8" y="338" width="16" height="17" rx="2" fill="var(--sk-accent)" stroke="var(--sk-navy)" stroke-width="2"/>
      <line x1="-8" y1="344" x2="8" y2="344" stroke="var(--sk-accent-soft)" stroke-width="2"/>
      <line x1="-8" y1="349" x2="8" y2="349" stroke="var(--sk-accent-soft)" stroke-width="2"/>
      <line x1="-6" y1="330" x2="-6" y2="362" stroke="var(--sk-navy)" stroke-width="1.8"/>
      <line x1="6" y1="330" x2="6" y2="362" stroke="var(--sk-navy)" stroke-width="1.8"/>

      <!-- Gallery iron railing -->
      <line x1="-29" y1="354" x2="29" y2="354" stroke="var(--sk-navy)" stroke-width="2.5" stroke-linecap="round"/>
      <line x1="-27" y1="354" x2="-27" y2="362" stroke="var(--sk-navy)" stroke-width="2"/>
      <line x1="-18" y1="354" x2="-18" y2="362" stroke="var(--sk-navy)" stroke-width="2"/>
      <line x1="18" y1="354" x2="18" y2="362" stroke="var(--sk-navy)" stroke-width="2"/>
      <line x1="27" y1="354" x2="27" y2="362" stroke="var(--sk-navy)" stroke-width="2"/>

      <!-- Domed cupola peaking exactly at y = 314 (4.00 m/s²) -->
      <path d="M -18 330 Q -18 314 0 314 Q 18 314 18 330 Z" fill="var(--sk-accent)" stroke="var(--sk-navy)" stroke-width="4" stroke-linejoin="round"/>
      <line x1="-19" y1="330" x2="19" y2="330" stroke="var(--sk-navy)" stroke-width="3.5" stroke-linecap="round"/>
    </g>
  </g>

  <!-- Translucent flat calm sea overlay showing submerged caissons -->
  <g id="impulse-definition-sea-front">
    <rect x="0" y="533" width="1424" height="73" fill="var(--sk-blue-mid)" opacity="0.22"/>
    <line id="impulse-definition-mav-line-left" x1="0" y1="533" x2="232" y2="533" stroke="var(--sk-blue-mid)" stroke-width="3" stroke-linecap="round"/>
    <line id="impulse-definition-mav-line" x1="232" y1="533" x2="1424" y2="533" stroke="var(--sk-blue-mid)" stroke-width="4.5" stroke-linecap="round"/>
    <line id="impulse-definition-mav-line-right" x1="1424" y1="533" x2="1920" y2="533" stroke="var(--sk-blue-mid)" stroke-width="3" stroke-linecap="round"/>
  </g>

  <!-- Plot axes & tick marks -->
  <g id="impulse-definition-y-axis">
    <line x1="232" y1="298" x2="232" y2="606" stroke="var(--sk-navy)" stroke-width="4" stroke-linecap="round"/>
    <text x="246" y="278" font-family="inherit" font-size="40" font-weight="650" fill="var(--sk-navy)">|B|, m/s²</text>

    <!-- Tick 4 (y = 314) -->
    <line x1="218" y1="314" x2="232" y2="314" stroke="var(--sk-navy)" stroke-width="3.5" stroke-linecap="round"/>
    <text x="198" y="328" text-anchor="end" font-family="inherit" font-size="40" font-weight="650" fill="var(--sk-navy)">4</text>

    <!-- Tick 3 (y = 387) -->
    <line x1="218" y1="387" x2="232" y2="387" stroke="var(--sk-navy)" stroke-width="3.5" stroke-linecap="round"/>
    <text x="198" y="401" text-anchor="end" font-family="inherit" font-size="40" font-weight="650" fill="var(--sk-navy)">3</text>

    <!-- Tick 2 (y = 460) -->
    <line x1="218" y1="460" x2="232" y2="460" stroke="var(--sk-navy)" stroke-width="3.5" stroke-linecap="round"/>
    <text x="198" y="474" text-anchor="end" font-family="inherit" font-size="40" font-weight="650" fill="var(--sk-navy)">2</text>

    <!-- Tick 1 (y = 533, calm sea / MAV = 1.00) -->
    <line x1="218" y1="533" x2="232" y2="533" stroke="var(--sk-blue-mid)" stroke-width="3.5" stroke-linecap="round"/>
    <text x="198" y="547" text-anchor="end" font-family="inherit" font-size="40" font-weight="650" fill="var(--sk-navy)">1</text>

    <!-- Tick 0 (y = 606, zero seabed baseline) -->
    <line x1="218" y1="606" x2="232" y2="606" stroke="var(--sk-navy)" stroke-width="3.5" stroke-linecap="round"/>
    <text x="198" y="620" text-anchor="end" font-family="inherit" font-size="40" font-weight="650" fill="var(--sk-navy)">0</text>
  </g>

  <g id="impulse-definition-x-axis">
    <line x1="232" y1="606" x2="1424" y2="606" stroke="var(--sk-navy)" stroke-width="4" stroke-linecap="round"/>
    <!-- Empty group populated by scene.js with scrolling sample ticks 1..8 -->
    <g id="impulse-definition-x-ticks"></g>
  </g>

  <!-- Amber Peak guide line across the entire plot at height 4 -->
  <g id="impulse-definition-peak-guide">
    <line x1="232" y1="314" x2="1424" y2="314" stroke="var(--sk-accent)" stroke-width="4" stroke-dasharray="14 10" stroke-linecap="round"/>
  </g>

  <!-- Allowed labels with snug white plates -->
  <g id="impulse-definition-peak-label">
    <rect x="538" y="242" width="136" height="50" rx="12" fill="var(--sk-card)" stroke="var(--sk-accent)" stroke-width="3"/>
    <text x="606" y="281" text-anchor="middle" font-family="inherit" font-size="40" font-weight="650" fill="var(--sk-navy)">Peak</text>
  </g>

  <g id="impulse-definition-mav-label">
    <rect x="1588" y="558" width="136" height="50" rx="12" fill="var(--sk-card)" stroke="var(--sk-blue-mid)" stroke-width="3"/>
    <text x="1656" y="597" text-anchor="middle" font-family="inherit" font-size="40" font-weight="650" fill="var(--sk-navy)">MAV</text>
  </g>

  <!-- Four stacked layers of water height (MAV = 1.00 each) climbing the hero tower -->
  <g id="impulse-definition-layers">
    <g id="impulse-definition-layer-ticks">
      <line x1="636" y1="533" x2="648" y2="533" stroke="var(--sk-blue-mid)" stroke-width="2.5"/>
      <line x1="629" y1="460" x2="648" y2="460" stroke="var(--sk-blue-line)" stroke-width="2" stroke-dasharray="4 4"/>
      <line x1="626" y1="387" x2="648" y2="387" stroke="var(--sk-blue-line)" stroke-width="2" stroke-dasharray="4 4"/>
    </g>

    <!-- Layer 1: height 0 to 1 (y = 533..606) -->
    <g id="impulse-definition-layer-1">
      <rect x="648" y="533" width="72" height="73" rx="6" fill="var(--sk-pale-strong)" stroke="var(--sk-blue-mid)" stroke-width="3.5"/>
      <path d="M 656 544 Q 670 541 684 544 T 712 544" fill="none" stroke="var(--sk-blue-line)" stroke-width="2" stroke-linecap="round"/>
      <path d="M 656 595 Q 670 592 684 595 T 712 595" fill="none" stroke="var(--sk-pale-border)" stroke-width="2" stroke-linecap="round"/>
      <text x="684" y="584" text-anchor="middle" font-family="inherit" font-size="40" font-weight="650" fill="var(--sk-navy)">1</text>
    </g>

    <!-- Layer 2: height 1 to 2 (y = 460..533) -->
    <g id="impulse-definition-layer-2">
      <rect x="648" y="460" width="72" height="73" rx="6" fill="var(--sk-pale)" stroke="var(--sk-blue-line)" stroke-width="3"/>
      <path d="M 656 471 Q 670 468 684 471 T 712 471" fill="none" stroke="var(--sk-pale-border)" stroke-width="2" stroke-linecap="round"/>
      <path d="M 656 522 Q 670 519 684 522 T 712 522" fill="none" stroke="var(--sk-pale-border)" stroke-width="2" stroke-linecap="round"/>
      <text x="684" y="511" text-anchor="middle" font-family="inherit" font-size="40" font-weight="650" fill="var(--sk-navy)">2</text>
    </g>

    <!-- Layer 3: height 2 to 3 (y = 387..460) -->
    <g id="impulse-definition-layer-3">
      <rect x="648" y="387" width="72" height="73" rx="6" fill="var(--sk-pale)" stroke="var(--sk-blue-line)" stroke-width="3"/>
      <path d="M 656 398 Q 670 395 684 398 T 712 398" fill="none" stroke="var(--sk-pale-border)" stroke-width="2" stroke-linecap="round"/>
      <path d="M 656 449 Q 670 446 684 449 T 712 449" fill="none" stroke="var(--sk-pale-border)" stroke-width="2" stroke-linecap="round"/>
      <text x="684" y="438" text-anchor="middle" font-family="inherit" font-size="40" font-weight="650" fill="var(--sk-navy)">3</text>
    </g>

    <!-- Layer 4: height 3 to 4 (y = 314..387, top reaches exact Peak) -->
    <g id="impulse-definition-layer-4">
      <rect x="648" y="314" width="72" height="73" rx="6" fill="var(--sk-pale-strong)" stroke="var(--sk-accent)" stroke-width="3.5"/>
      <path d="M 656 325 Q 670 322 684 325 T 712 325" fill="none" stroke="var(--sk-blue-line)" stroke-width="2" stroke-linecap="round"/>
      <path d="M 656 376 Q 670 373 684 376 T 712 376" fill="none" stroke="var(--sk-pale-border)" stroke-width="2" stroke-linecap="round"/>
      <text x="684" y="365" text-anchor="middle" font-family="inherit" font-size="40" font-weight="650" fill="var(--sk-navy)">4</text>
    </g>
  </g>

  <!-- Large calculated result plate beside B (4.00) -->
  <g id="impulse-definition-result">
    <rect x="762" y="372" width="200" height="102" rx="18" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="4"/>
    <rect x="774" y="388" width="8" height="70" rx="4" fill="var(--sk-accent)"/>
    <text id="impulse-definition-result-value" x="866" y="448" text-anchor="middle" font-family="inherit" font-size="72" font-weight="650" fill="var(--sk-navy)">–</text>
  </g>

  <!-- Right-side fraction assembly (Peak / MAV = 4.00 / 1.00) -->
  <g id="impulse-definition-fraction">
    <g id="impulse-definition-frac-num-group">
      <rect x="1576" y="334" width="160" height="70" rx="14" fill="var(--sk-card)" stroke="var(--sk-accent)" stroke-width="3.5"/>
      <text id="impulse-definition-frac-num" x="1656" y="389" text-anchor="middle" font-family="inherit" font-size="56" font-weight="650" fill="var(--sk-navy)">–</text>
    </g>

    <line id="impulse-definition-frac-bar" x1="1564" y1="422" x2="1748" y2="422" stroke="var(--sk-navy)" stroke-width="5" stroke-linecap="round"/>

    <g id="impulse-definition-frac-den-group">
      <rect x="1576" y="440" width="160" height="70" rx="14" fill="var(--sk-card)" stroke="var(--sk-blue-mid)" stroke-width="3.5"/>
      <text id="impulse-definition-frac-den" x="1656" y="495" text-anchor="middle" font-family="inherit" font-size="56" font-weight="650" fill="var(--sk-navy)">–</text>
    </g>
  </g>

  <!-- Traveling calculation tokens & empty trail group for scene.js -->
  <g id="impulse-definition-particle-trails"></g>
  <circle id="impulse-definition-token-peak" cx="1424" cy="314" r="9" fill="var(--sk-accent)" stroke="var(--sk-card)" stroke-width="3"/>
  <circle id="impulse-definition-token-mav" cx="1424" cy="533" r="9" fill="var(--sk-blue-mid)" stroke="var(--sk-card)" stroke-width="3"/>
  <circle id="impulse-definition-token-ratio" cx="970" cy="422" r="9" fill="var(--sk-navy)" stroke="var(--sk-card)" stroke-width="3"/>
  </g>
</svg>`;
