const ART = `
<svg id="crest-definition-svg" xmlns="http://www.w3.org/2000/svg" viewBox="0 236 1920 628" width="1920" height="628">
  <defs>
    <clipPath id="crest-definition-a-plot-clip">
      <rect x="348" y="316" width="288" height="320"/>
    </clipPath>
    <clipPath id="crest-definition-b-plot-clip">
      <rect x="1110" y="316" width="288" height="320"/>
    </clipPath>
    <pattern id="crest-definition-cut-hatch" width="12" height="12" patternUnits="userSpaceOnUse" patternTransform="rotate(45)">
      <rect width="12" height="12" fill="var(--sk-card)"/>
      <line x1="0" y1="0" x2="0" y2="12" stroke="var(--sk-pale-border)" stroke-width="2.5"/>
    </pattern>
  </defs>
  <g transform="translate(0 28)">

  <!-- Soft flat ground shadow ellipses beneath bench stations -->
  <g id="crest-definition-shadows">
    <ellipse cx="156" cy="672" rx="64" ry="5" fill="var(--sk-pale-border)" opacity="0.32"/>
    <ellipse cx="590" cy="672" rx="260" ry="5" fill="var(--sk-pale-border)" opacity="0.26"/>
    <ellipse cx="1352" cy="672" rx="260" ry="5" fill="var(--sk-pale-border)" opacity="0.26"/>
  </g>

  <!-- Full-width optical metrology bench rail (edges x 0 to 1920) -->
  <g id="crest-definition-bench">
    <rect x="0" y="656" width="1920" height="12" fill="var(--sk-pale)"/>
    <rect x="0" y="662" width="1920" height="6" fill="var(--sk-pale-strong)"/>
    <line x1="0" y1="656" x2="1920" y2="656" stroke="var(--sk-blue-line)" stroke-width="4" stroke-linecap="round"/>
    <line x1="0" y1="668" x2="1920" y2="668" stroke="var(--sk-navy)" stroke-width="3" stroke-linecap="round"/>
    <!-- Bench tie-down T-slot brackets -->
    <rect x="44" y="656" width="22" height="12" rx="2" fill="var(--sk-pale-strong)" stroke="var(--sk-blue-line)" stroke-width="2.2"/>
    <rect x="1068" y="656" width="18" height="12" rx="2" fill="var(--sk-pale-strong)" stroke="var(--sk-blue-line)" stroke-width="2.2"/>
    <rect x="1854" y="656" width="22" height="12" rx="2" fill="var(--sk-pale-strong)" stroke="var(--sk-blue-line)" stroke-width="2.2"/>
    <!-- Recessed mechanical drive link from shaft pedestal A to recorder A -->
    <g id="crest-definition-drive-belt">
      <line x1="204" y1="660" x2="342" y2="660" stroke="var(--sk-navy)" stroke-width="3" stroke-linecap="round"/>
      <line x1="214" y1="664" x2="332" y2="664" stroke="var(--sk-blue-line)" stroke-width="2" stroke-dasharray="10 8" stroke-linecap="round"/>
      <circle cx="204" cy="660" r="3" fill="var(--sk-navy)"/>
      <circle cx="342" cy="660" r="3" fill="var(--sk-navy)"/>
    </g>
  </g>

  <!-- Subtle vertical machined seam separating record A (left half) and record B (right half) -->
  <g id="crest-definition-center-rail">
    <rect x="1072" y="332" width="10" height="324" rx="3" fill="var(--sk-pale-strong)" stroke="var(--sk-pale-border)" stroke-width="2"/>
    <line x1="1077" y1="340" x2="1077" y2="648" stroke="var(--sk-pale-border)" stroke-width="1.8" stroke-dasharray="8 10"/>
    <circle cx="1077" cy="340" r="2.2" fill="var(--sk-blue-line)"/>
    <circle cx="1077" cy="648" r="2.2" fill="var(--sk-blue-line)"/>
  </g>

  <!-- Record A drive shaft and flanged pillow-block bearing (x 108..204, center 156, 476) -->
  <g id="crest-definition-shaft-assembly">
    <!-- Cast pedestal legs and baseplate -->
    <path d="M126 510 L114 640 L198 640 L186 510 Z" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="4" stroke-linejoin="round"/>
    <!-- Right-side flat tone rib separation -->
    <path d="M156 516 L176 516 L190 640 L156 640 Z" fill="var(--sk-pale-strong)"/>
    <!-- Weight-relief gusset slots -->
    <polygon points="131,546 150,546 150,624 123,624" fill="var(--sk-card)" stroke="var(--sk-pale-border)" stroke-width="2.2" stroke-linejoin="round"/>
    <polygon points="162,546 181,546 189,624 162,624" fill="var(--sk-card)" stroke="var(--sk-pale-border)" stroke-width="2.2" stroke-linejoin="round"/>
    <!-- Base flange & hold-down hex bolts -->
    <rect x="108" y="640" width="96" height="16" rx="3" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="4" stroke-linejoin="round"/>
    <rect x="116" y="633" width="12" height="7" rx="1.5" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="2.2"/>
    <rect x="184" y="633" width="12" height="7" rx="1.5" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="2.2"/>
    <line x1="122" y1="633" x2="122" y2="640" stroke="var(--sk-navy)" stroke-width="2"/>
    <line x1="190" y1="633" x2="190" y2="640" stroke="var(--sk-navy)" stroke-width="2"/>
    <!-- Oil cup / lubrication fitting on top of housing -->
    <rect x="152" y="420" width="8" height="10" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="2.5"/>
    <path d="M146 413 L166 413 L164 420 L148 420 Z" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="2.5" stroke-linejoin="round"/>
    <!-- Outer bearing housing flange -->
    <rect x="114" y="434" width="84" height="84" rx="18" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="4.5"/>
    <circle cx="156" cy="476" r="46" fill="var(--sk-pale-strong)" stroke="var(--sk-blue-line)" stroke-width="3"/>
    <circle cx="156" cy="476" r="39" fill="var(--sk-card)" stroke="var(--sk-pale-border)" stroke-width="2.2"/>
    <!-- Four diagonal flange mounting bolts -->
    <circle cx="126" cy="446" r="4.5" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="2.2"/>
    <circle cx="186" cy="446" r="4.5" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="2.2"/>
    <circle cx="126" cy="506" r="4.5" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="2.2"/>
    <circle cx="186" cy="506" r="4.5" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="2.2"/>
    <!-- Eight stationary beat index notches (45 deg steps, 1 turn = 8 beats) -->
    <g id="crest-definition-shaft-ticks" stroke="var(--sk-navy)" stroke-width="2.4" stroke-linecap="round">
      <line x1="118" y1="476" x2="122" y2="476"/>
      <line x1="129.1" y1="449.1" x2="132" y2="452"/>
      <line x1="156" y1="438" x2="156" y2="442"/>
      <line x1="182.9" y1="449.1" x2="180" y2="452"/>
      <line x1="194" y1="476" x2="190" y2="476"/>
      <line x1="182.9" y1="502.9" x2="180" y2="500"/>
      <line x1="156" y1="514" x2="156" y2="510"/>
      <line x1="129.1" y1="502.9" x2="132" y2="500"/>
    </g>
    <!-- Rotating marked shaft end (pivots clockwise around 156, 476; rest = 9 o'clock = 0 m/s2) -->
    <g id="crest-definition-shaft-rotor">
      <circle cx="156" cy="476" r="31" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="4"/>
      <circle cx="156" cy="476" r="22" fill="var(--sk-card)" stroke="var(--sk-pale-border)" stroke-width="2.2"/>
      <!-- Radial clockwise phase mark and keyway pointing left at beat 0 -->
      <path d="M126 476 L133 470 L133 473 L156 473 L156 479 L133 479 L133 482 Z" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="2.4" stroke-linejoin="round"/>
      <!-- Subtle machined counterbalance dimple opposite mark -->
      <circle cx="172" cy="476" r="3.5" fill="var(--sk-pale-strong)" stroke="var(--sk-blue-line)" stroke-width="2"/>
      <!-- Center lathe punch mark -->
      <circle cx="156" cy="476" r="4.5" fill="var(--sk-navy)"/>
    </g>
  </g>

  <!-- Common Y-axis unit and ticks (±4 m/s2; mapY(v) = 476 - v * 36) -->
  <g id="crest-definition-y-axis">
    <text transform="translate(257 469) rotate(-90)" x="0" y="0" text-anchor="middle" font-family="inherit" font-size="40" font-weight="650" fill="var(--sk-navy)">m/s²</text>
    <!-- Tick numbers right-aligned at x=318 -->
    <text x="318" y="346" text-anchor="end" font-family="inherit" font-size="40" font-weight="650" fill="var(--sk-navy)">4</text>
    <text x="318" y="418" text-anchor="end" font-family="inherit" font-size="40" font-weight="650" fill="var(--sk-navy)">2</text>
    <text x="318" y="490" text-anchor="end" font-family="inherit" font-size="40" font-weight="650" fill="var(--sk-navy)">0</text>
    <text x="318" y="562" text-anchor="end" font-family="inherit" font-size="40" font-weight="650" fill="var(--sk-navy)">−2</text>
    <text x="318" y="634" text-anchor="end" font-family="inherit" font-size="40" font-weight="650" fill="var(--sk-navy)">−4</text>
    <!-- Tick marks meeting y-axis at x=342 -->
    <g stroke="var(--sk-navy)" stroke-width="3.5" stroke-linecap="round">
      <line x1="330" y1="332" x2="342" y2="332"/>
      <line x1="330" y1="404" x2="342" y2="404"/>
      <line x1="330" y1="476" x2="342" y2="476"/>
      <line x1="330" y1="548" x2="342" y2="548"/>
      <line x1="330" y1="620" x2="342" y2="620"/>
    </g>
  </g>

  <!-- ==================== HALF A (LEFT, ox = 342) ==================== -->
  <g id="crest-definition-half-a">
    <!-- Recorder window frame, corner screws, grid, and bottom feed rollers -->
    <g id="crest-definition-a-frame">
      <rect x="342" y="316" width="300" height="320" rx="6" fill="var(--sk-card)" stroke="var(--sk-blue-line)" stroke-width="4"/>
      <!-- Bottom strip-feed roller housing -->
      <rect x="342" y="636" width="300" height="20" rx="2" fill="var(--sk-pale)" stroke="var(--sk-blue-line)" stroke-width="3.5" stroke-linejoin="round"/>
      <line x1="388" y1="646" x2="596" y2="646" stroke="var(--sk-pale-border)" stroke-width="2.5" stroke-dasharray="10 8"/>
      <g id="crest-definition-a-roller-l">
        <circle cx="374" cy="646" r="6.5" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="2.4"/>
        <line x1="369" y1="646" x2="379" y2="646" stroke="var(--sk-navy)" stroke-width="2"/>
        <line x1="374" y1="641" x2="374" y2="651" stroke="var(--sk-navy)" stroke-width="2"/>
      </g>
      <g id="crest-definition-a-roller-r">
        <circle cx="610" cy="646" r="6.5" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="2.4"/>
        <line x1="605" y1="646" x2="615" y2="646" stroke="var(--sk-navy)" stroke-width="2"/>
        <line x1="610" y1="641" x2="610" y2="651" stroke="var(--sk-navy)" stroke-width="2"/>
      </g>
      <!-- Corner chassis screws -->
      <circle cx="352" cy="325" r="2.5" fill="var(--sk-pale-border)"/>
      <circle cx="632" cy="325" r="2.5" fill="var(--sk-pale-border)"/>
      <circle cx="352" cy="627" r="2.5" fill="var(--sk-pale-border)"/>
      <circle cx="632" cy="627" r="2.5" fill="var(--sk-pale-border)"/>
      <!-- Dashed scale gridlines inside A (upper lines continue across bar & block stack) -->
      <g stroke="var(--sk-pale-border)" stroke-width="2.2" stroke-dasharray="7 7" stroke-linecap="round">
        <line x1="342" y1="332" x2="836" y2="332"/>
        <line x1="342" y1="404" x2="836" y2="404"/>
        <line x1="342" y1="548" x2="642" y2="548"/>
        <line x1="342" y1="620" x2="642" y2="620"/>
      </g>
      <!-- Heavy left y-axis & shared zero datum line extending under Peak bar & RMS blocks -->
      <line x1="342" y1="316" x2="342" y2="636" stroke="var(--sk-navy)" stroke-width="4.5" stroke-linecap="round"/>
      <line x1="342" y1="476" x2="838" y2="476" stroke="var(--sk-navy)" stroke-width="4.5" stroke-linecap="round"/>
    </g>

    <!-- Empty groups populated in setup by scene.js from Signals.A -->
    <g id="crest-definition-a-sample-ticks"></g>
    <g id="crest-definition-a-stems" clip-path="url(#crest-definition-a-plot-clip)"></g>

    <!-- Reference guide lines for Peak A (2.83) and RMS (2.00) -->
    <line id="crest-definition-a-rms-guide" x1="342" y1="404" x2="836" y2="404" stroke="var(--sk-blue-line)" stroke-width="2.6" stroke-dasharray="9 6" opacity="0.72"/>
    <line id="crest-definition-a-peak-guide" x1="438" y1="374.1" x2="678" y2="374.1" stroke="var(--sk-blue-mid)" stroke-width="2.6" stroke-dasharray="8 6" opacity="0.88"/>
    <line id="crest-definition-a-neg-peak-guide" x1="342" y1="577.9" x2="642" y2="577.9" stroke="var(--sk-pale-border)" stroke-width="2.2" stroke-dasharray="6 8" opacity="0.85"/>

    <!-- Free-standing Peak bar A (height = 2.83 * 36 = 101.9 px, top = 374.1) -->
    <g id="crest-definition-a-peak-bar">
      <rect x="678" y="374.1" width="60" height="101.9" rx="3" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="4" stroke-linejoin="round"/>
      <line x1="690" y1="386" x2="690" y2="464" stroke="var(--sk-blue-band)" stroke-width="3" stroke-linecap="round"/>
      <line x1="686" y1="382" x2="730" y2="382" stroke="var(--sk-pale)" stroke-width="2.2" opacity="0.65" stroke-linecap="round"/>
    </g>

    <!-- Stacked RMS calibration blocks A (each 1 RMS = 2.00 m/s2 = 72 x 72 px) -->
    <g id="crest-definition-a-blocks">
      <!-- Block 1 (full 1.00 RMS: y 404..476) -->
      <g id="crest-definition-a-block-1">
        <rect x="754" y="404" width="72" height="72" rx="3" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="4" stroke-linejoin="round"/>
        <rect x="762" y="412" width="56" height="56" rx="2" fill="var(--sk-pale)" stroke="var(--sk-pale-border)" stroke-width="2.2"/>
        <line x1="754" y1="422" x2="760" y2="422" stroke="var(--sk-blue-line)" stroke-width="2.2"/>
        <line x1="754" y1="440" x2="760" y2="440" stroke="var(--sk-blue-line)" stroke-width="2.2"/>
        <line x1="754" y1="458" x2="760" y2="458" stroke="var(--sk-blue-line)" stroke-width="2.2"/>
        <line x1="820" y1="422" x2="826" y2="422" stroke="var(--sk-blue-line)" stroke-width="2.2"/>
        <line x1="820" y1="440" x2="826" y2="440" stroke="var(--sk-blue-line)" stroke-width="2.2"/>
        <line x1="820" y1="458" x2="826" y2="458" stroke="var(--sk-blue-line)" stroke-width="2.2"/>
      </g>
      <!-- Block 2 (cut block: full 72x72 height y 332..404, used part 0.415 filled y 374.1..404) -->
      <g id="crest-definition-a-block-2">
        <rect id="crest-definition-a-block-2-unused" x="754" y="332" width="72" height="42.1" rx="2" fill="url(#crest-definition-cut-hatch)" stroke="var(--sk-pale-border)" stroke-width="3" stroke-dasharray="8 6" stroke-linejoin="round"/>
        <g id="crest-definition-a-block-2-used">
          <rect x="754" y="374.1" width="72" height="29.9" rx="2" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="4" stroke-linejoin="round"/>
          <rect x="762" y="381" width="56" height="16" rx="1.5" fill="var(--sk-pale)" stroke="var(--sk-pale-border)" stroke-width="2"/>
          <line x1="754" y1="389" x2="760" y2="389" stroke="var(--sk-blue-line)" stroke-width="2.2"/>
          <line x1="820" y1="389" x2="826" y2="389" stroke="var(--sk-blue-line)" stroke-width="2.2"/>
        </g>
        <!-- Crisp horizontal cut caliper mark at y = 374.1 -->
        <g id="crest-definition-a-block-2-cutline" stroke="var(--sk-blue-band)" stroke-width="3.2" stroke-linecap="round">
          <line x1="744" y1="374.1" x2="836" y2="374.1"/>
          <line x1="744" y1="369" x2="744" y2="379"/>
          <line x1="836" y1="369" x2="836" y2="379"/>
        </g>
      </g>
    </g>

    <!-- Staggered Peak and RMS labels with clean brackets and >= 20 px air -->
    <g id="crest-definition-a-labels">
      <path d="M684 482 L684 487 L732 487 L732 482" fill="none" stroke="var(--sk-blue-mid)" stroke-width="2.5" stroke-linecap="round" stroke-linejoin="round"/>
      <text x="708" y="532" text-anchor="middle" font-family="inherit" font-size="40" font-weight="650" fill="var(--sk-navy)">Peak</text>
      <path d="M758 482 L758 487 L822 487 L822 482" fill="none" stroke="var(--sk-blue-line)" stroke-width="2.5" stroke-linecap="round" stroke-linejoin="round"/>
      <line x1="790" y1="487" x2="790" y2="544" stroke="var(--sk-blue-line)" stroke-width="2.2" stroke-linecap="round"/>
      <text x="786" y="594" text-anchor="middle" font-family="inherit" font-size="40" font-weight="650" fill="var(--sk-navy)">RMS</text>
    </g>

    <!-- Fraction A beside its bar (centered at x = 951; bar at y = 404 aligns with +2 / 1 RMS) -->
    <g id="crest-definition-a-fraction">
      <text id="crest-definition-a-num" x="951" y="382" text-anchor="middle" font-family="inherit" font-size="40" opacity="0" font-weight="650" fill="var(--sk-navy)">2.83</text>
      <line id="crest-definition-a-frac-bar" x1="891" y1="404" x2="1011" y2="404" stroke="var(--sk-navy)" stroke-width="4.5" opacity="0" stroke-linecap="round"/>
      <text id="crest-definition-a-den" x="951" y="458" text-anchor="middle" font-family="inherit" font-size="40" opacity="0" font-weight="650" fill="var(--sk-navy)">2.00</text>
      <text id="crest-definition-a-eq" x="904" y="540" text-anchor="end" font-family="inherit" font-size="56" font-weight="650" fill="var(--sk-navy)">=</text>
      <text id="crest-definition-a-res" x="916" y="540" text-anchor="start" font-family="inherit" font-size="56" font-weight="650" fill="var(--sk-navy)">–</text>
      <!-- Hidden unit-cancel overlay for Step 2 animation -->
      <g id="crest-definition-a-cancel-units" opacity="0">
        <text x="996" y="382" text-anchor="middle" font-family="inherit" font-size="40" font-weight="650" fill="var(--sk-blue-line)">m/s²</text>
        <line x1="956" y1="384" x2="1036" y2="352" stroke="var(--sk-accent)" stroke-width="4" stroke-linecap="round"/>
        <text x="996" y="458" text-anchor="middle" font-family="inherit" font-size="40" font-weight="650" fill="var(--sk-blue-line)">m/s²</text>
        <line x1="956" y1="460" x2="1036" y2="428" stroke="var(--sk-accent)" stroke-width="4" stroke-linecap="round"/>
      </g>
    </g>
  </g>

  <!-- ==================== HALF B (RIGHT, ox = 1104) ==================== -->
  <g id="crest-definition-half-b">
    <!-- Recorder window frame, corner screws, grid, and bottom feed rollers -->
    <g id="crest-definition-b-frame">
      <rect x="1104" y="316" width="300" height="320" rx="6" fill="var(--sk-card)" stroke="var(--sk-blue-line)" stroke-width="4"/>
      <!-- Bottom strip-feed roller housing -->
      <rect x="1104" y="636" width="300" height="20" rx="2" fill="var(--sk-pale)" stroke="var(--sk-blue-line)" stroke-width="3.5" stroke-linejoin="round"/>
      <line x1="1150" y1="646" x2="1358" y2="646" stroke="var(--sk-pale-border)" stroke-width="2.5" stroke-dasharray="10 8"/>
      <g id="crest-definition-b-roller-l">
        <circle cx="1136" cy="646" r="6.5" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="2.4"/>
        <line x1="1131" y1="646" x2="1141" y2="646" stroke="var(--sk-navy)" stroke-width="2"/>
        <line x1="1136" y1="641" x2="1136" y2="651" stroke="var(--sk-navy)" stroke-width="2"/>
      </g>
      <g id="crest-definition-b-roller-r">
        <circle cx="1372" cy="646" r="6.5" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="2.4"/>
        <line x1="1367" y1="646" x2="1377" y2="646" stroke="var(--sk-navy)" stroke-width="2"/>
        <line x1="1372" y1="641" x2="1372" y2="651" stroke="var(--sk-navy)" stroke-width="2"/>
      </g>
      <!-- Corner chassis screws -->
      <circle cx="1114" cy="325" r="2.5" fill="var(--sk-pale-border)"/>
      <circle cx="1394" cy="325" r="2.5" fill="var(--sk-pale-border)"/>
      <circle cx="1114" cy="627" r="2.5" fill="var(--sk-pale-border)"/>
      <circle cx="1394" cy="627" r="2.5" fill="var(--sk-pale-border)"/>
      <!-- Dashed scale gridlines inside B (upper lines continue across bar & block stack) -->
      <g stroke="var(--sk-pale-border)" stroke-width="2.2" stroke-dasharray="7 7" stroke-linecap="round">
        <line x1="1104" y1="332" x2="1598" y2="332"/>
        <line x1="1104" y1="404" x2="1598" y2="404"/>
        <line x1="1104" y1="548" x2="1404" y2="548"/>
        <line x1="1104" y1="620" x2="1404" y2="620"/>
      </g>
      <!-- Heavy left axis & shared zero datum line extending under Peak bar & RMS blocks -->
      <line x1="1104" y1="316" x2="1104" y2="636" stroke="var(--sk-navy)" stroke-width="4.5" stroke-linecap="round"/>
      <line x1="1104" y1="476" x2="1600" y2="476" stroke="var(--sk-navy)" stroke-width="4.5" stroke-linecap="round"/>
    </g>

    <!-- Empty groups populated in setup by scene.js from Signals.B -->
    <g id="crest-definition-b-sample-ticks"></g>
    <g id="crest-definition-b-stems" clip-path="url(#crest-definition-b-plot-clip)"></g>

    <!-- Reference guide lines for Peak B (4.00) and RMS (2.00) -->
    <line id="crest-definition-b-rms-guide" x1="1104" y1="404" x2="1598" y2="404" stroke="var(--sk-blue-line)" stroke-width="2.6" stroke-dasharray="9 6" opacity="0.72"/>
    <line id="crest-definition-b-peak-guide" x1="1200" y1="332" x2="1440" y2="332" stroke="var(--sk-accent)" stroke-width="2.8" stroke-dasharray="8 6" opacity="0.9"/>
    <line id="crest-definition-b-neg-peak-guide" x1="1104" y1="620" x2="1404" y2="620" stroke="var(--sk-pale-border)" stroke-width="2.2" stroke-dasharray="6 8" opacity="0.85"/>

    <!-- Free-standing Peak bar B (accent focus; height = 4.00 * 36 = 144 px, top = 332) -->
    <g id="crest-definition-b-peak-bar">
      <rect x="1440" y="332" width="60" height="144" rx="3" fill="var(--sk-accent)" stroke="var(--sk-navy)" stroke-width="4" stroke-linejoin="round"/>
      <line x1="1452" y1="346" x2="1452" y2="462" stroke="var(--sk-accent-soft)" stroke-width="3" opacity="0.5" stroke-linecap="round"/>
      <line x1="1448" y1="341" x2="1492" y2="341" stroke="var(--sk-accent-soft)" stroke-width="2.4" opacity="0.75" stroke-linecap="round"/>
    </g>

    <!-- Stacked RMS calibration blocks B (2 full 72 x 72 px blocks reach 4.00) -->
    <g id="crest-definition-b-blocks">
      <!-- Block 1 (full 1.00 RMS: y 404..476) -->
      <g id="crest-definition-b-block-1">
        <rect x="1516" y="404" width="72" height="72" rx="3" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="4" stroke-linejoin="round"/>
        <rect x="1524" y="412" width="56" height="56" rx="2" fill="var(--sk-pale)" stroke="var(--sk-pale-border)" stroke-width="2.2"/>
        <line x1="1516" y1="422" x2="1522" y2="422" stroke="var(--sk-blue-line)" stroke-width="2.2"/>
        <line x1="1516" y1="440" x2="1522" y2="440" stroke="var(--sk-blue-line)" stroke-width="2.2"/>
        <line x1="1516" y1="458" x2="1522" y2="458" stroke="var(--sk-blue-line)" stroke-width="2.2"/>
        <line x1="1582" y1="422" x2="1588" y2="422" stroke="var(--sk-blue-line)" stroke-width="2.2"/>
        <line x1="1582" y1="440" x2="1588" y2="440" stroke="var(--sk-blue-line)" stroke-width="2.2"/>
        <line x1="1582" y1="458" x2="1588" y2="458" stroke="var(--sk-blue-line)" stroke-width="2.2"/>
      </g>
      <!-- Block 2 (full 2.00 RMS: y 332..404) -->
      <g id="crest-definition-b-block-2">
        <rect x="1516" y="332" width="72" height="72" rx="3" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="4" stroke-linejoin="round"/>
        <rect x="1524" y="340" width="56" height="56" rx="2" fill="var(--sk-pale)" stroke="var(--sk-pale-border)" stroke-width="2.2"/>
        <line x1="1516" y1="350" x2="1522" y2="350" stroke="var(--sk-blue-line)" stroke-width="2.2"/>
        <line x1="1516" y1="368" x2="1522" y2="368" stroke="var(--sk-blue-line)" stroke-width="2.2"/>
        <line x1="1516" y1="386" x2="1522" y2="386" stroke="var(--sk-blue-line)" stroke-width="2.2"/>
        <line x1="1582" y1="350" x2="1588" y2="350" stroke="var(--sk-blue-line)" stroke-width="2.2"/>
        <line x1="1582" y1="368" x2="1588" y2="368" stroke="var(--sk-blue-line)" stroke-width="2.2"/>
        <line x1="1582" y1="386" x2="1588" y2="386" stroke="var(--sk-blue-line)" stroke-width="2.2"/>
      </g>
    </g>

    <!-- Staggered Peak and RMS labels with clean brackets and >= 20 px air -->
    <g id="crest-definition-b-labels">
      <path d="M1446 482 L1446 487 L1494 487 L1494 482" fill="none" stroke="var(--sk-accent)" stroke-width="2.5" stroke-linecap="round" stroke-linejoin="round"/>
      <text x="1470" y="532" text-anchor="middle" font-family="inherit" font-size="40" font-weight="650" fill="var(--sk-navy)">Peak</text>
      <path d="M1520 482 L1520 487 L1584 487 L1584 482" fill="none" stroke="var(--sk-blue-line)" stroke-width="2.5" stroke-linecap="round" stroke-linejoin="round"/>
      <line x1="1552" y1="487" x2="1552" y2="544" stroke="var(--sk-blue-line)" stroke-width="2.2" stroke-linecap="round"/>
      <text x="1548" y="594" text-anchor="middle" font-family="inherit" font-size="40" font-weight="650" fill="var(--sk-navy)">RMS</text>
    </g>

    <!-- Fraction B beside its bar (centered at x = 1713; bar at y = 404 aligns with +2 / 1 RMS) -->
    <g id="crest-definition-b-fraction">
      <text id="crest-definition-b-num" x="1713" y="382" text-anchor="middle" font-family="inherit" font-size="40" opacity="0" font-weight="650" fill="var(--sk-navy)">4.00</text>
      <line id="crest-definition-b-frac-bar" x1="1653" y1="404" x2="1773" y2="404" stroke="var(--sk-navy)" stroke-width="4.5" opacity="0" stroke-linecap="round"/>
      <text id="crest-definition-b-den" x="1713" y="458" text-anchor="middle" font-family="inherit" font-size="40" opacity="0" font-weight="650" fill="var(--sk-navy)">2.00</text>
      <text id="crest-definition-b-eq" x="1666" y="540" text-anchor="end" font-family="inherit" font-size="56" font-weight="650" fill="var(--sk-navy)">=</text>
      <text id="crest-definition-b-res" x="1678" y="540" text-anchor="start" font-family="inherit" font-size="56" font-weight="650" fill="var(--sk-navy)">–</text>
      <!-- Hidden unit-cancel overlay for Step 2 animation -->
      <g id="crest-definition-b-cancel-units" opacity="0">
        <text x="1758" y="382" text-anchor="middle" font-family="inherit" font-size="40" font-weight="650" fill="var(--sk-blue-line)">m/s²</text>
        <line x1="1718" y1="384" x2="1798" y2="352" stroke="var(--sk-accent)" stroke-width="4" stroke-linecap="round"/>
        <text x="1758" y="458" text-anchor="middle" font-family="inherit" font-size="40" font-weight="650" fill="var(--sk-blue-line)">m/s²</text>
        <line x1="1718" y1="460" x2="1798" y2="428" stroke="var(--sk-accent)" stroke-width="4" stroke-linecap="round"/>
      </g>
    </g>
  </g>

  <!-- Empty overlay groups for dynamic guides and traveling values created by scene.js -->
  <g id="crest-definition-guides-dynamic"></g>
  <g id="crest-definition-travelers"></g>
  </g>
</svg>
`;
