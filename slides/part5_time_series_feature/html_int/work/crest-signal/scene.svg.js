const ART = `
<svg viewBox="0 236 1920 628" width="1920" height="628" xmlns="http://www.w3.org/2000/svg">
  <defs>
    <clipPath id="crest-signal-b-clip">
      <rect x="226" y="284" width="604" height="156" rx="10" />
    </clipPath>
    <clipPath id="crest-signal-c-clip">
      <rect x="226" y="578" width="604" height="156" rx="10" />
    </clipPath>
  </defs>

  <g transform="translate(0 42)">
  <!-- Ground shadow under the mirror instrument -->
  <ellipse cx="528" cy="762" rx="340" ry="14" fill="var(--sk-pale-strong)" />

  <!-- SHARED MIDDLE COMPARATOR BAND (full-width precision rail) -->
  <g id="crest-signal-middle-band">
    <rect x="-4" y="446" width="1928" height="126" fill="var(--sk-pale)" stroke="var(--sk-blue-line)" stroke-width="4" />
    <rect x="-4" y="458" width="1928" height="102" fill="var(--sk-pale-strong)" />
    <!-- Precision rail trim lines -->
    <line x1="0" y1="458" x2="1920" y2="458" stroke="var(--sk-pale-border)" stroke-width="2" />
    <line x1="0" y1="560" x2="1920" y2="560" stroke="var(--sk-pale-border)" stroke-width="2" />
    <!-- Structural rivets / bolts along the band -->
    <g fill="var(--sk-card)" stroke="var(--sk-blue-line)" stroke-width="2.5">
      <circle cx="48" cy="482" r="7" />
      <circle cx="48" cy="536" r="7" />
      <circle cx="896" cy="482" r="6" />
      <circle cx="896" cy="536" r="6" />
      <circle cx="1872" cy="482" r="7" />
      <circle cx="1872" cy="536" r="7" />
    </g>
    <!-- Index rail recessed bed under the plots -->
    <rect x="224" y="456" width="608" height="106" rx="10" fill="var(--sk-card)" stroke="var(--sk-pale-border)" stroke-width="2.5" />
    <!-- Mounting brackets joining Plot B (top) and Plot C (bottom) to the shared band -->
    <rect x="248" y="438" width="24" height="14" rx="3" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="2.5" />
    <rect x="784" y="438" width="24" height="14" rx="3" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="2.5" />
    <rect x="248" y="566" width="24" height="14" rx="3" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="2.5" />
    <rect x="784" y="566" width="24" height="14" rx="3" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="2.5" />
  </g>

  <!-- PLOT B (TOP MIRROR BAY): B two impacts -->
  <g id="crest-signal-plot-b">
    <!-- Instrument frame -->
    <rect x="224" y="282" width="608" height="160" rx="14" fill="var(--sk-card)" stroke="var(--sk-blue-line)" stroke-width="4" />
    <!-- Subtle inner top/bottom scale bands -->
    <rect x="228" y="286" width="600" height="36" rx="8" fill="var(--sk-pale)" />
    <rect x="228" y="402" width="600" height="36" rx="8" fill="var(--sk-pale)" />

    <!-- Script-built vertical sample lane guides -->
    <g id="crest-signal-b-lanes"></g>

    <!-- Horizontal scale lines: +4 (290), +2 (326), 0 (362), -2 (398), -4 (434) -->
    <line x1="226" y1="290" x2="830" y2="290" stroke="var(--sk-pale-border)" stroke-width="2" stroke-dasharray="8 6" />
    <line x1="226" y1="326" x2="830" y2="326" stroke="var(--sk-pale-border)" stroke-width="2" stroke-dasharray="6 6" />
    <line x1="226" y1="398" x2="830" y2="398" stroke="var(--sk-pale-border)" stroke-width="2" stroke-dasharray="6 6" />
    <line x1="226" y1="434" x2="830" y2="434" stroke="var(--sk-pale-border)" stroke-width="2" stroke-dasharray="8 6" />
    <!-- Zero line -->
    <line x1="224" y1="362" x2="832" y2="362" stroke="var(--sk-navy)" stroke-width="3" />

    <!-- Active guide overlays inside Plot B (animated opacity/dash) -->
    <g id="crest-signal-b-guides">
      <line id="crest-signal-b-peak-line" x1="226" y1="290" x2="832" y2="290" stroke="var(--sk-accent)" stroke-width="3.5" stroke-dasharray="10 6" opacity="0" />
      <line id="crest-signal-b-rms-line" x1="226" y1="326" x2="832" y2="326" stroke="var(--sk-blue-mid)" stroke-width="3.5" stroke-dasharray="10 6" opacity="0" />
      <!-- Vertical height spans on right edge of Plot B -->
      <path id="crest-signal-b-peak-span" d="M816 362 V290 M810 290 H822" fill="none" stroke="var(--sk-accent)" stroke-width="3" stroke-linecap="round" opacity="0" />
      <path id="crest-signal-b-rms-span" d="M800 362 V326 M794 326 H806" fill="none" stroke="var(--sk-blue-mid)" stroke-width="3" stroke-linecap="round" opacity="0" />
    </g>

    <!-- Clipped streaming stems and dots for Signal B (built in setup) -->
    <g clip-path="url(#crest-signal-b-clip)">
      <g id="crest-signal-b-stems"></g>
    </g>

    <!-- Synchronized pattern cursor for Plot B (rest at sample 1, x=276) -->
    <g id="crest-signal-cursor-b" transform="translate(276 0)">
      <rect x="-18" y="284" width="36" height="156" fill="var(--sk-accent-soft)" opacity="0.55" />
      <line x1="0" y1="284" x2="0" y2="440" stroke="var(--sk-accent)" stroke-width="3" />
      <!-- Mechanical readhead carriage -->
      <path d="M-12 278 H12 L8 290 H-8 Z" fill="var(--sk-accent)" stroke="var(--sk-navy)" stroke-width="2" stroke-linejoin="round" />
      <circle id="crest-signal-cursor-b-dot" cx="0" cy="362" r="9" fill="var(--sk-accent)" stroke="var(--sk-navy)" stroke-width="2.5" />
    </g>

    <!-- Left Y-axis spine and tick marks -->
    <line x1="224" y1="282" x2="224" y2="442" stroke="var(--sk-navy)" stroke-width="4" stroke-linecap="round" />
    <line x1="214" y1="290" x2="224" y2="290" stroke="var(--sk-navy)" stroke-width="3" stroke-linecap="round" />
    <line x1="214" y1="362" x2="224" y2="362" stroke="var(--sk-navy)" stroke-width="3" stroke-linecap="round" />
    <line x1="214" y1="434" x2="224" y2="434" stroke="var(--sk-navy)" stroke-width="3" stroke-linecap="round" />
  </g>

  <!-- PLOT C (BOTTOM MIRROR BAY): C one-sided -->
  <g id="crest-signal-plot-c">
    <!-- Instrument frame -->
    <rect x="224" y="576" width="608" height="160" rx="14" fill="var(--sk-card)" stroke="var(--sk-blue-line)" stroke-width="4" />
    <!-- Subtle inner top/bottom scale bands -->
    <rect x="228" y="580" width="600" height="36" rx="8" fill="var(--sk-pale)" />
    <rect x="228" y="696" width="600" height="36" rx="8" fill="var(--sk-pale)" />

    <!-- Script-built vertical sample lane guides -->
    <g id="crest-signal-c-lanes"></g>

    <!-- Horizontal scale lines: +4 (584), +2 (620), 0 (656), -2 (692), -4 (728) -->
    <line x1="226" y1="584" x2="830" y2="584" stroke="var(--sk-pale-border)" stroke-width="2" stroke-dasharray="8 6" />
    <line x1="226" y1="620" x2="830" y2="620" stroke="var(--sk-pale-border)" stroke-width="2" stroke-dasharray="6 6" />
    <line x1="226" y1="692" x2="830" y2="692" stroke="var(--sk-pale-border)" stroke-width="2" stroke-dasharray="6 6" />
    <line x1="226" y1="728" x2="830" y2="728" stroke="var(--sk-pale-border)" stroke-width="2" stroke-dasharray="8 6" />
    <!-- Zero line -->
    <line x1="224" y1="656" x2="832" y2="656" stroke="var(--sk-navy)" stroke-width="3" />

    <!-- Active guide overlays inside Plot C -->
    <g id="crest-signal-c-guides">
      <line id="crest-signal-c-peak-line" x1="226" y1="584" x2="832" y2="584" stroke="var(--sk-accent)" stroke-width="3.5" stroke-dasharray="10 6" opacity="0" />
      <line id="crest-signal-c-rms-line" x1="226" y1="620" x2="832" y2="620" stroke="var(--sk-blue-mid)" stroke-width="3.5" stroke-dasharray="10 6" opacity="0" />
      <!-- Vertical height spans on right edge of Plot C -->
      <path id="crest-signal-c-peak-span" d="M816 656 V584 M810 584 H822" fill="none" stroke="var(--sk-accent)" stroke-width="3" stroke-linecap="round" opacity="0" />
      <path id="crest-signal-c-rms-span" d="M800 656 V620 M794 620 H806" fill="none" stroke="var(--sk-blue-mid)" stroke-width="3" stroke-linecap="round" opacity="0" />
    </g>

    <!-- Clipped streaming stems and dots for Signal C (built in setup) -->
    <g clip-path="url(#crest-signal-c-clip)">
      <g id="crest-signal-c-stems"></g>
    </g>

    <!-- Synchronized pattern cursor for Plot C (rest at sample 1, x=276) -->
    <g id="crest-signal-cursor-c" transform="translate(276 0)">
      <rect x="-18" y="578" width="36" height="156" fill="var(--sk-accent-soft)" opacity="0.55" />
      <line x1="0" y1="578" x2="0" y2="734" stroke="var(--sk-accent)" stroke-width="3" />
      <!-- Mechanical readhead carriage -->
      <path d="M-12 740 H12 L8 728 H-8 Z" fill="var(--sk-accent)" stroke="var(--sk-navy)" stroke-width="2" stroke-linejoin="round" />
      <circle id="crest-signal-cursor-c-dot" cx="0" cy="656" r="9" fill="var(--sk-accent)" stroke="var(--sk-navy)" stroke-width="2.5" />
    </g>

    <!-- Left Y-axis spine and tick marks -->
    <line x1="224" y1="576" x2="224" y2="736" stroke="var(--sk-navy)" stroke-width="4" stroke-linecap="round" />
    <line x1="214" y1="584" x2="224" y2="584" stroke="var(--sk-navy)" stroke-width="3" stroke-linecap="round" />
    <line x1="214" y1="656" x2="224" y2="656" stroke="var(--sk-navy)" stroke-width="3" stroke-linecap="round" />
    <line x1="214" y1="728" x2="224" y2="728" stroke="var(--sk-navy)" stroke-width="3" stroke-linecap="round" />
  </g>

  <!-- Cursor sync bridge linking B and C across the middle band -->
  <g id="crest-signal-cursor-bridge" transform="translate(276 0)">
    <line x1="0" y1="442" x2="0" y2="458" stroke="var(--sk-accent)" stroke-width="3" />
    <line x1="0" y1="560" x2="0" y2="576" stroke="var(--sk-accent)" stroke-width="3" />
    <rect x="-14" y="458" width="28" height="46" rx="6" fill="var(--sk-accent-soft)" stroke="var(--sk-accent)" stroke-width="2.5" opacity="0.7" />
  </g>

  <!-- Script-built shared sample index ticks and numbers 1..8 -->
  <g id="crest-signal-index-ticks"></g>

  <!-- SIDEWAYS GUIDE CONDUITS: leaving plots at exact +4 and +2 heights into the middle band -->
  <g id="crest-signal-conduits" fill="none" stroke-linecap="round" stroke-linejoin="round">
    <!-- Static track underlays -->
    <path d="M832 290 H864 Q876 290 876 302 V474 Q876 486 888 486 H948" stroke="var(--sk-pale-border)" stroke-width="6" />
    <path d="M832 326 H842 Q854 326 854 338 V528 Q854 540 866 540 H948" stroke="var(--sk-pale-border)" stroke-width="6" />
    <path d="M832 584 H850 Q862 584 862 590 Q862 596 874 596 H1440 Q1450 596 1450 588" stroke="var(--sk-pale-border)" stroke-width="6" />
    <path d="M832 620 H865 Q877 620 877 614 Q877 608 889 608 H1490 Q1500 608 1500 598 V588" stroke="var(--sk-pale-border)" stroke-width="6" />

    <!-- Animated active conduit lines -->
    <path id="crest-signal-pipe-b-peak" d="M832 290 H864 Q876 290 876 302 V474 Q876 486 888 486 H948" stroke="var(--sk-accent)" stroke-width="4" opacity="0" />
    <path id="crest-signal-pipe-b-rms" d="M832 326 H842 Q854 326 854 338 V528 Q854 540 866 540 H948" stroke="var(--sk-blue-mid)" stroke-width="4" opacity="0" />
    <path id="crest-signal-pipe-c-peak" d="M832 584 H850 Q862 584 862 590 Q862 596 874 596 H1440 Q1450 596 1450 588" stroke="var(--sk-accent)" stroke-width="4" opacity="0" />
    <path id="crest-signal-pipe-c-rms" d="M832 620 H865 Q877 620 877 614 Q877 608 889 608 H1490 Q1500 608 1500 598 V588" stroke="var(--sk-blue-mid)" stroke-width="4" opacity="0" />

    <!-- Exit ports bolted onto right walls of Plot B and Plot C -->
    <circle cx="832" cy="290" r="6" fill="var(--sk-accent)" stroke="var(--sk-navy)" stroke-width="2" />
    <circle cx="832" cy="326" r="6" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="2" />
    <circle cx="832" cy="584" r="6" fill="var(--sk-accent)" stroke="var(--sk-navy)" stroke-width="2" />
    <circle cx="832" cy="620" r="6" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="2" />
  </g>

  <!-- Traveling guide value beads (flow from plots to fractions in Step 2) -->
  <g id="crest-signal-flow-beads">
    <circle id="crest-signal-bead-b-peak" cx="832" cy="290" r="9" fill="var(--sk-accent)" stroke="var(--sk-navy)" stroke-width="2.5" opacity="0" />
    <circle id="crest-signal-bead-b-rms" cx="832" cy="326" r="9" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="2.5" opacity="0" />
    <circle id="crest-signal-bead-c-peak" cx="832" cy="584" r="9" fill="var(--sk-accent)" stroke="var(--sk-navy)" stroke-width="2.5" opacity="0" />
    <circle id="crest-signal-bead-c-rms" cx="832" cy="620" r="9" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="2.5" opacity="0" />
  </g>

  <!-- TWIN FRACTION COMPARATOR IN THE SHARED MIDDLE BAND -->
  <g id="crest-signal-comparator">
    <!-- Left fraction readout bay (B) -->
    <rect id="crest-signal-b-bay" x="948" y="423" width="364" height="165" rx="12" fill="var(--sk-card)" stroke="var(--sk-blue-line)" stroke-width="3.5" />
    <circle cx="948" cy="486" r="5" fill="var(--sk-accent)" stroke="var(--sk-navy)" stroke-width="2" />
    <circle cx="948" cy="540" r="5" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="2" />

    <!-- B fraction: numerator / denominator = ratio -->
    <text id="crest-signal-b-num" x="1022" y="478" text-anchor="middle" font-family="inherit" font-weight="650" font-size="44" fill="var(--sk-navy)">–</text>
    <line x1="964" y1="507" x2="1080" y2="507" stroke="var(--sk-navy)" stroke-width="4" stroke-linecap="round" />
    <text id="crest-signal-b-den" x="1022" y="568" text-anchor="middle" font-family="inherit" font-weight="650" font-size="44" fill="var(--sk-navy)">–</text>
    <text x="1125" y="524" text-anchor="middle" font-family="inherit" font-weight="650" font-size="56" fill="var(--sk-navy)">=</text>
    <text id="crest-signal-b-cf" x="1237" y="524" text-anchor="middle" font-family="inherit" font-weight="650" font-size="48" fill="var(--sk-navy)">–</text>

    <!-- Center equality gate -->
    <g id="crest-signal-eq-gate">
      <rect id="crest-signal-eq-pill" x="1326" y="480" width="64" height="58" rx="12" fill="var(--sk-card)" stroke="var(--sk-blue-line)" stroke-width="3.5" />
      <text id="crest-signal-eq-sym" x="1358" y="524" text-anchor="middle" font-family="inherit" font-weight="650" font-size="44" fill="var(--sk-navy)">–</text>
    </g>

    <!-- Right fraction readout bay (C) -->
    <rect id="crest-signal-c-bay" x="1406" y="423" width="364" height="165" rx="12" fill="var(--sk-card)" stroke="var(--sk-blue-line)" stroke-width="3.5" />
    <circle cx="1450" cy="588" r="5" fill="var(--sk-accent)" stroke="var(--sk-navy)" stroke-width="2" />
    <circle cx="1500" cy="588" r="5" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="2" />

    <!-- C fraction: numerator / denominator = ratio -->
    <text id="crest-signal-c-num" x="1480" y="478" text-anchor="middle" font-family="inherit" font-weight="650" font-size="44" fill="var(--sk-navy)">–</text>
    <line x1="1422" y1="507" x2="1538" y2="507" stroke="var(--sk-navy)" stroke-width="4" stroke-linecap="round" />
    <text id="crest-signal-c-den" x="1480" y="568" text-anchor="middle" font-family="inherit" font-weight="650" font-size="44" fill="var(--sk-navy)">–</text>
    <text x="1583" y="524" text-anchor="middle" font-family="inherit" font-weight="650" font-size="56" fill="var(--sk-navy)">=</text>
    <text id="crest-signal-c-cf" x="1695" y="524" text-anchor="middle" font-family="inherit" font-weight="650" font-size="48" fill="var(--sk-navy)">–</text>
  </g>

  <!-- STATIC LABELS AND Y-AXIS TICK NUMBERS (all >= 40 px) -->
  <g id="crest-signal-labels" font-family="inherit" font-weight="650" fill="var(--sk-navy)">
    <!-- Plot titles -->
    <text x="224" y="263" font-size="40">B two impacts</text>
    <text x="224" y="792" font-size="40">C one-sided</text>

    <!-- Shared X-axis label in middle band -->
    <text x="528" y="551" text-anchor="middle" font-size="40">Sample index</text>

    <!-- Shared Y-axis label (rotated, bridging both plots) -->
    <text x="525" y="792" font-size="40">Acceleration m/s²</text>

    <!-- Plot B tick numbers -->
    <text x="204" y="303" text-anchor="end" font-size="40">4</text>
    <text x="204" y="375" text-anchor="end" font-size="40">0</text>
    <text x="204" y="444" text-anchor="end" font-size="40">−4</text>

    <!-- Plot C tick numbers -->
    <text x="204" y="597" text-anchor="end" font-size="40">4</text>
    <text x="204" y="669" text-anchor="end" font-size="40">0</text>
    <text x="204" y="741" text-anchor="end" font-size="40">−4</text>
  </g>
  </g>
</svg>
`;
