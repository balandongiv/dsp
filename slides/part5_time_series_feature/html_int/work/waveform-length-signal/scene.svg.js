const ART = `<svg id="waveform-length-signal-svg" viewBox="0 236 1920 628" width="1920" height="628" xmlns="http://www.w3.org/2000/svg">
  <defs>
    <clipPath id="waveform-length-signal-plot-clip">
      <rect x="244" y="388" width="916" height="364" />
    </clipPath>
  </defs>

  <!-- Subtle plot backdrop -->
  <g id="waveform-length-signal-plot-bg">
    <rect x="244" y="406" width="906" height="333" rx="6" fill="var(--sk-card)" />
    <g id="waveform-length-signal-grid"></g>
  </g>

  <!-- Mechanical Lift Column & Guide Rail (right edge of plot) -->
  <g id="waveform-length-signal-lift-structure">
    <!-- Ground shadow -->
    <ellipse cx="1191" cy="757" rx="48" ry="8" fill="var(--sk-pale-strong)" />

    <!-- Vertical steel guide rail column -->
    <rect x="1175" y="404" width="32" height="338" rx="4" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="4" stroke-linejoin="round" />
    <!-- Inner rail groove -->
    <rect x="1186" y="416" width="10" height="316" rx="2" fill="var(--sk-pale)" stroke="var(--sk-blue-line)" stroke-width="2" />
    <!-- Rail mounting bolts -->
    <circle cx="1181" cy="442" r="2.5" fill="var(--sk-navy)" />
    <circle cx="1201" cy="442" r="2.5" fill="var(--sk-navy)" />
    <circle cx="1181" cy="524" r="2.5" fill="var(--sk-navy)" />
    <circle cx="1201" cy="524" r="2.5" fill="var(--sk-navy)" />
    <circle cx="1181" cy="606" r="2.5" fill="var(--sk-navy)" />
    <circle cx="1201" cy="606" r="2.5" fill="var(--sk-navy)" />
    <circle cx="1181" cy="688" r="2.5" fill="var(--sk-navy)" />
    <circle cx="1201" cy="688" r="2.5" fill="var(--sk-navy)" />

    <!-- Heavy bolted base plate -->
    <path d="M1156 752 L1164 739 L1218 739 L1226 752 Z" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="4" stroke-linejoin="round" />
    <circle cx="1170" cy="746" r="3" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="2" />
    <circle cx="1212" cy="746" r="3" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="2" />

    <!-- Top pulley bracket -->
    <path d="M1168 416 L1168 398 C1168 390 1214 390 1214 398 L1214 416 Z" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="4" stroke-linejoin="round" />

    <!-- Hoist cable (updated in draw) -->
    <line id="waveform-length-signal-cable" x1="1191" y1="404" x2="1191" y2="575" stroke="var(--sk-navy)" stroke-width="3" stroke-linecap="round" />

    <!-- Rotating pulley wheel -->
    <g id="waveform-length-signal-pulley" transform="translate(1191 404)">
      <circle cx="0" cy="0" r="16" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="3.5" />
      <line x1="-13" y1="0" x2="13" y2="0" stroke="var(--sk-blue-line)" stroke-width="2.5" />
      <line x1="0" y1="-13" x2="0" y2="13" stroke="var(--sk-blue-line)" stroke-width="2.5" />
      <circle cx="0" cy="0" r="5" fill="var(--sk-accent)" stroke="var(--sk-navy)" stroke-width="2.5" />
    </g>
  </g>

  <!-- Moving Lift Platform Bar (drawn behind traces so blue S stays unobstructed) -->
  <g id="waveform-length-signal-lift-platform" transform="translate(0 0)">
    <!-- Slim horizontal platform shelf under lifted trace -->
    <rect x="248" y="735" width="914" height="8" rx="3" fill="var(--sk-accent-soft)" stroke="var(--sk-accent)" stroke-width="2.5" stroke-dasharray="10 6" />
    <!-- Lift carriage clamped onto guide rail -->
    <g id="waveform-length-signal-carriage">
      <rect x="1162" y="719" width="58" height="36" rx="7" fill="var(--sk-accent-soft)" stroke="var(--sk-navy)" stroke-width="4" stroke-linejoin="round" />
      <rect x="1170" y="726" width="42" height="10" rx="3" fill="var(--sk-accent)" stroke="var(--sk-navy)" stroke-width="2" />
      <!-- Guide roller wheels -->
      <circle cx="1171" cy="744" r="6" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2.5" />
      <circle cx="1211" cy="744" r="6" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2.5" />
      <circle cx="1171" cy="744" r="2" fill="var(--sk-navy)" />
      <circle cx="1211" cy="744" r="2" fill="var(--sk-navy)" />
      <!-- Cable shackle on top of carriage -->
      <path d="M1184 719 L1184 712 C1184 708 1198 708 1198 712 L1198 719" fill="none" stroke="var(--sk-navy)" stroke-width="3" stroke-linecap="round" />
    </g>
  </g>

  <!-- Axes & Ticks -->
  <g id="waveform-length-signal-axes">
    <!-- Y-axis -->
    <line x1="244" y1="406" x2="244" y2="739" stroke="var(--sk-navy)" stroke-width="4" stroke-linecap="round" />
    <!-- X-axis (zero line) -->
    <line x1="244" y1="739" x2="1150" y2="739" stroke="var(--sk-navy)" stroke-width="4" stroke-linecap="round" />
    <!-- Dynamic ticks & tick numbers populated in setup -->
    <g id="waveform-length-signal-ticks"></g>

    <!-- Allowed Axis Labels (40 px) -->
    <text x="140" y="572" transform="rotate(-90 140 572)" text-anchor="middle" dominant-baseline="central" font-family="inherit" font-size="40" font-weight="650" fill="var(--sk-navy)">Acceleration m/s²</text>
    <text x="710" y="844" text-anchor="middle" font-family="inherit" font-size="40" font-weight="650" fill="var(--sk-navy)">Sample index</text>
  </g>

  <!-- Dashed vertical guides joining paired difference pieces -->
  <g id="waveform-length-signal-pair-guides"></g>

  <!-- Lower Trace: S (blue) -->
  <g id="waveform-length-signal-trace-base"></g>

  <!-- Upper Trace: S + 4 (amber, translates upward with lift) -->
  <g id="waveform-length-signal-trace-lifted" transform="translate(0 0)"></g>

  <!-- Right Side: Horizontal Stacked Bars & Common Finish Line -->
  <g id="waveform-length-signal-bars-area">
    <!-- Bar tracks (empty background rails) -->
    <rect x="1280" y="449" width="259" height="46" rx="8" fill="var(--sk-card)" stroke="var(--sk-pale-border)" stroke-width="2.5" />
    <rect x="1280" y="565" width="259" height="46" rx="8" fill="var(--sk-card)" stroke="var(--sk-pale-border)" stroke-width="2.5" />

    <!-- Starting baseline tick for both bars -->
    <line x1="1280" y1="432" x2="1280" y2="628" stroke="var(--sk-navy)" stroke-width="3.5" stroke-linecap="round" />

    <!-- Filled horizontal bar segments (populated in setup) -->
    <g id="waveform-length-signal-bar-lifted"></g>
    <g id="waveform-length-signal-bar-base"></g>

    <!-- Common vertical finish line at total waveform length = 7 -->
    <line id="waveform-length-signal-finish-line" x1="1539" y1="422" x2="1539" y2="636" stroke="var(--sk-navy)" stroke-width="4" stroke-dasharray="10 8" stroke-linecap="round" />
    <circle id="waveform-length-signal-finish-dot-top" cx="1539" cy="472" r="6" fill="var(--sk-accent)" stroke="var(--sk-navy)" stroke-width="3" />
    <circle id="waveform-length-signal-finish-dot-bot" cx="1539" cy="588" r="6" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="3" />

    <!-- Live calculated totals (68 px) -->
    <text id="waveform-length-signal-total-lifted" x="1574" y="472" text-anchor="start" dominant-baseline="central" font-family="inherit" font-size="68" font-weight="650" fill="var(--sk-navy)">–</text>
    <text id="waveform-length-signal-total-base" x="1574" y="588" text-anchor="start" dominant-baseline="central" font-family="inherit" font-size="68" font-weight="650" fill="var(--sk-navy)">–</text>
  </g>

  <!-- Flying difference pieces travelling from traces into the horizontal bars -->
  <g id="waveform-length-signal-flyers"></g>
</svg>`;
