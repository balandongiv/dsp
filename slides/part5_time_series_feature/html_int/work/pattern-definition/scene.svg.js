const ART = `
<svg id="pattern-definition-svg" viewBox="0 236 1920 628" width="1920" height="628" xmlns="http://www.w3.org/2000/svg">
  <defs>
    <clipPath id="pattern-definition-healthy-clip">
      <rect x="330" y="372" width="572" height="104" rx="4"/>
    </clipPath>
    <clipPath id="pattern-definition-early-clip">
      <rect x="330" y="508" width="572" height="104" rx="4"/>
    </clipPath>
    <g id="pattern-definition-screw">
      <circle r="6" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="2.2"/>
      <line x1="-3.5" y1="-3.5" x2="3.5" y2="3.5" stroke="var(--sk-navy)" stroke-width="2" stroke-linecap="round"/>
    </g>
    <g id="pattern-definition-fader-cap">
      <rect x="-24" y="-14" width="48" height="28" rx="6" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="3.2" stroke-linejoin="round"/>
      <rect x="-20" y="-10" width="40" height="6" rx="2" fill="var(--sk-blue-band)"/>
      <line x1="-18" y1="0" x2="18" y2="0" stroke="var(--sk-card)" stroke-width="3.5" stroke-linecap="round"/>
      <line x1="-14" y1="7" x2="14" y2="7" stroke="var(--sk-navy)" stroke-width="2" stroke-linecap="round"/>
    </g>
  </defs>

  <!-- Ground shadows -->
  <ellipse cx="162" cy="484" rx="58" ry="6" fill="var(--sk-pale-strong)"/>
  <ellipse cx="162" cy="620" rx="58" ry="6" fill="var(--sk-pale-strong)"/>
  <ellipse cx="1400" cy="854" rx="434" ry="8" fill="var(--sk-pale-strong)"/>

  <g transform="matrix(1 0 0 0.97 0 33)">
  <!-- Signal routing buses from complete trace windows to the mixing desk -->
  <g id="pattern-definition-buses" fill="none" stroke-linecap="round" stroke-linejoin="round">
    <path id="pattern-definition-bus-healthy" d="M 906 424 L 932 424 L 932 486 L 954 486" stroke="var(--sk-blue-line)" stroke-width="4"/>
    <path id="pattern-definition-bus-early" d="M 906 560 L 954 560" stroke="var(--sk-navy)" stroke-width="4"/>
    <circle cx="906" cy="424" r="5" fill="var(--sk-card)" stroke="var(--sk-blue-line)" stroke-width="3"/>
    <circle cx="906" cy="560" r="5" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="3"/>
    <circle cx="954" cy="486" r="5" fill="var(--sk-card)" stroke="var(--sk-blue-line)" stroke-width="3"/>
    <circle cx="954" cy="560" r="5" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="3"/>
  </g>

  <!-- ===================== UPPER: HEALTHY BEARING + TRACE ===================== -->
  <g id="pattern-definition-healthy-unit">
    <!-- Accelerometer sensor and cable -->
    <path d="M 231 424 H 326" fill="none" stroke="var(--sk-blue-line)" stroke-width="3" stroke-linecap="round" stroke-linejoin="round"/>
    <rect x="212" y="414" width="14" height="20" rx="2" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="2.5" stroke-linejoin="round"/>
    <rect x="226" y="418" width="6" height="12" rx="1.5" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="2.2"/>

    <!-- Fixed housing base & mounting lugs -->
    <path d="M 114 470 L 210 470 L 216 480 L 108 480 Z" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="3.5" stroke-linejoin="round"/>
    <rect x="116" y="464" width="12" height="6" rx="1.5" fill="var(--sk-blue-line)" stroke="var(--sk-navy)" stroke-width="2"/>
    <rect x="196" y="464" width="12" height="6" rx="1.5" fill="var(--sk-blue-line)" stroke="var(--sk-navy)" stroke-width="2"/>

    <!-- Fixed outer race -->
    <circle cx="162" cy="424" r="52" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="4.2"/>
    <circle cx="162" cy="424" r="41" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2.8"/>

    <!-- Rotating cage and 8 steel balls (0.42x shaft speed) -->
    <g id="pattern-definition-healthy-cage" transform="translate(162 424)">
      <circle r="31.5" fill="none" stroke="var(--sk-blue-line)" stroke-width="3" stroke-dasharray="10 14.7"/>
      <g fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2.4">
        <circle cx="31.5" cy="0" r="7.2"/>
        <circle cx="22.27" cy="22.27" r="7.2"/>
        <circle cx="0" cy="31.5" r="7.2"/>
        <circle cx="-22.27" cy="22.27" r="7.2"/>
        <circle cx="-31.5" cy="0" r="7.2"/>
        <circle cx="-22.27" cy="-22.27" r="7.2"/>
        <circle cx="0" cy="-31.5" r="7.2"/>
        <circle cx="22.27" cy="-22.27" r="7.2"/>
      </g>
      <g fill="var(--sk-pale-strong)">
        <circle cx="29.5" cy="-2" r="2.3"/>
        <circle cx="20.27" cy="20.27" r="2.3"/>
        <circle cx="-2" cy="29.5" r="2.3"/>
        <circle cx="-24.27" cy="20.27" r="2.3"/>
        <circle cx="-33.5" cy="-2" r="2.3"/>
        <circle cx="-24.27" cy="-24.27" r="2.3"/>
        <circle cx="-2" cy="-33.5" r="2.3"/>
        <circle cx="20.27" cy="-24.27" r="2.3"/>
      </g>
      <g fill="var(--sk-blue-line)" stroke="var(--sk-navy)" stroke-width="1.5">
        <circle cx="29.1" cy="12.05" r="2.2"/>
        <circle cx="12.05" cy="29.1" r="2.2"/>
        <circle cx="-12.05" cy="29.1" r="2.2"/>
        <circle cx="-29.1" cy="12.05" r="2.2"/>
        <circle cx="-29.1" cy="-12.05" r="2.2"/>
        <circle cx="-12.05" cy="-29.1" r="2.2"/>
        <circle cx="12.05" cy="-29.1" r="2.2"/>
        <circle cx="29.1" cy="-12.05" r="2.2"/>
      </g>
    </g>

    <!-- Rotating inner race and shaft with keyway (clockwise 1 rev / 2 s) -->
    <g id="pattern-definition-healthy-shaft" transform="translate(162 424)">
      <circle r="22.5" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="3"/>
      <circle r="14" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="2.8"/>
      <rect x="-3.5" y="-17.5" width="7" height="7" rx="1" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2.2"/>
      <circle r="3" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="2"/>
    </g>

    <!-- Healthy running trace recorder -->
    <rect x="326" y="368" width="580" height="112" rx="10" fill="var(--sk-card)" stroke="var(--sk-blue-line)" stroke-width="3.8"/>
    <g id="pattern-definition-healthy-grid" stroke="var(--sk-pale-strong)" stroke-width="2">
      <line x1="471" y1="370" x2="471" y2="478"/>
      <line x1="616" y1="370" x2="616" y2="478"/>
      <line x1="761" y1="370" x2="761" y2="478"/>
    </g>
    <line x1="326" y1="424" x2="906" y2="424" stroke="var(--sk-pale-border)" stroke-width="2.5"/>
    <!-- Ticks -->
    <line x1="316" y1="376" x2="326" y2="376" stroke="var(--sk-navy)" stroke-width="3" stroke-linecap="round"/>
    <line x1="318" y1="424" x2="326" y2="424" stroke="var(--sk-navy)" stroke-width="3" stroke-linecap="round"/>
    <line x1="316" y1="472" x2="326" y2="472" stroke="var(--sk-navy)" stroke-width="3" stroke-linecap="round"/>
    <text x="300" y="390" text-anchor="end" font-family="inherit" font-size="42" font-weight="650" fill="var(--sk-navy)">18</text>
    <text x="300" y="486" text-anchor="end" font-family="inherit" font-size="42" font-weight="650" fill="var(--sk-navy)">−18</text>

    <!-- Clipped healthy waveform path -->
    <g clip-path="url(#pattern-definition-healthy-clip)">
      <path id="pattern-definition-healthy-trace" d="" fill="none" stroke="var(--sk-blue-band)" stroke-width="2.4" stroke-linejoin="round" stroke-linecap="round"/>
    </g>
    <!-- Window completion highlight frame -->
    <rect id="pattern-definition-healthy-window" x="326" y="368" width="580" height="112" rx="10" fill="none" stroke="var(--sk-blue-mid)" stroke-width="4.5" opacity="0"/>
  </g>

  <!-- ===================== LOWER: EARLY FAULT BEARING + TRACE ===================== -->
  <g id="pattern-definition-early-unit">
    <!-- Accelerometer sensor and cable -->
    <path d="M 231 560 H 326" fill="none" stroke="var(--sk-navy)" stroke-width="3" stroke-linecap="round" stroke-linejoin="round"/>
    <rect x="212" y="550" width="14" height="20" rx="2" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="2.5" stroke-linejoin="round"/>
    <rect x="226" y="554" width="6" height="12" rx="1.5" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="2.2"/>

    <!-- Fixed housing base & mounting lugs -->
    <path d="M 114 606 L 210 606 L 216 616 L 108 616 Z" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="3.5" stroke-linejoin="round"/>
    <rect x="116" y="600" width="12" height="6" rx="1.5" fill="var(--sk-blue-line)" stroke="var(--sk-navy)" stroke-width="2"/>
    <rect x="196" y="600" width="12" height="6" rx="1.5" fill="var(--sk-blue-line)" stroke="var(--sk-navy)" stroke-width="2"/>

    <!-- Fixed outer race with fixed notch at 6 o'clock -->
    <circle cx="162" cy="560" r="52" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="4.2"/>
    <circle cx="162" cy="560" r="41" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2.8"/>
    <!-- Fixed 6 o'clock outer-race notch -->
    <polygon id="pattern-definition-early-notch" points="154,600 162,610 170,600" fill="var(--sk-accent-soft)" stroke="var(--sk-accent)" stroke-width="3" stroke-linejoin="round"/>

    <!-- Notch pass impact ripple (animated in scene.js) -->
    <g id="pattern-definition-notch-flash" transform="translate(162 601)" opacity="0">
      <path d="M -14 -4 A 15 15 0 0 1 14 -4" fill="none" stroke="var(--sk-accent)" stroke-width="3.5" stroke-linecap="round"/>
      <path d="M -22 -8 A 24 24 0 0 1 22 -8" fill="none" stroke="var(--sk-accent)" stroke-width="2.5" stroke-linecap="round"/>
    </g>

    <!-- Rotating cage and 8 steel balls (0.42x shaft speed) -->
    <g id="pattern-definition-early-cage" transform="translate(162 560)">
      <circle r="31.5" fill="none" stroke="var(--sk-blue-line)" stroke-width="3" stroke-dasharray="10 14.7"/>
      <g fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2.4">
        <circle cx="31.5" cy="0" r="7.2"/>
        <circle cx="22.27" cy="22.27" r="7.2"/>
        <circle cx="0" cy="31.5" r="7.2"/>
        <circle cx="-22.27" cy="22.27" r="7.2"/>
        <circle cx="-31.5" cy="0" r="7.2"/>
        <circle cx="-22.27" cy="-22.27" r="7.2"/>
        <circle cx="0" cy="-31.5" r="7.2"/>
        <circle cx="22.27" cy="-22.27" r="7.2"/>
      </g>
      <g fill="var(--sk-pale-strong)">
        <circle cx="29.5" cy="-2" r="2.3"/>
        <circle cx="20.27" cy="20.27" r="2.3"/>
        <circle cx="-2" cy="29.5" r="2.3"/>
        <circle cx="-24.27" cy="20.27" r="2.3"/>
        <circle cx="-33.5" cy="-2" r="2.3"/>
        <circle cx="-24.27" cy="-24.27" r="2.3"/>
        <circle cx="-2" cy="-33.5" r="2.3"/>
        <circle cx="20.27" cy="-24.27" r="2.3"/>
      </g>
      <g fill="var(--sk-blue-line)" stroke="var(--sk-navy)" stroke-width="1.5">
        <circle cx="29.1" cy="12.05" r="2.2"/>
        <circle cx="12.05" cy="29.1" r="2.2"/>
        <circle cx="-12.05" cy="29.1" r="2.2"/>
        <circle cx="-29.1" cy="12.05" r="2.2"/>
        <circle cx="-29.1" cy="-12.05" r="2.2"/>
        <circle cx="-12.05" cy="-29.1" r="2.2"/>
        <circle cx="12.05" cy="-29.1" r="2.2"/>
        <circle cx="29.1" cy="-12.05" r="2.2"/>
      </g>
    </g>

    <!-- Rotating inner race and shaft with keyway (clockwise 1 rev / 2 s) -->
    <g id="pattern-definition-early-shaft" transform="translate(162 560)">
      <circle r="22.5" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="3"/>
      <circle r="14" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="2.8"/>
      <rect x="-3.5" y="-17.5" width="7" height="7" rx="1" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2.2"/>
      <circle r="3" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="2"/>
    </g>

    <!-- Early fault running trace recorder -->
    <rect x="326" y="504" width="580" height="112" rx="10" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="3.8"/>
    <g id="pattern-definition-early-grid" stroke="var(--sk-pale-strong)" stroke-width="2">
      <line x1="471" y1="506" x2="471" y2="614"/>
      <line x1="616" y1="506" x2="616" y2="614"/>
      <line x1="761" y1="506" x2="761" y2="614"/>
    </g>
    <line x1="326" y1="560" x2="906" y2="560" stroke="var(--sk-pale-border)" stroke-width="2.5"/>
    <!-- Ticks -->
    <line x1="316" y1="512" x2="326" y2="512" stroke="var(--sk-navy)" stroke-width="3" stroke-linecap="round"/>
    <line x1="318" y1="560" x2="326" y2="560" stroke="var(--sk-navy)" stroke-width="3" stroke-linecap="round"/>
    <line x1="316" y1="608" x2="326" y2="608" stroke="var(--sk-navy)" stroke-width="3" stroke-linecap="round"/>
    <text x="300" y="526" text-anchor="end" font-family="inherit" font-size="42" font-weight="650" fill="var(--sk-navy)">18</text>
    <text x="300" y="622" text-anchor="end" font-family="inherit" font-size="42" font-weight="650" fill="var(--sk-navy)">−18</text>

    <!-- Clipped early waveform path -->
    <g clip-path="url(#pattern-definition-early-clip)">
      <rect id="pattern-definition-early-burst-bg" x="780" y="508" width="122" height="104" fill="var(--sk-accent-soft)" opacity="0"/>
      <path id="pattern-definition-early-trace" d="" fill="none" stroke="var(--sk-navy)" stroke-width="2.4" stroke-linejoin="round" stroke-linecap="round"/>
      <path id="pattern-definition-early-burst-trace" d="" fill="none" stroke="var(--sk-accent)" stroke-width="2.8" stroke-linejoin="round" stroke-linecap="round" opacity="0"/>
    </g>
    <!-- Window completion highlight frame -->
    <rect id="pattern-definition-early-window" x="326" y="504" width="580" height="112" rx="10" fill="none" stroke="var(--sk-accent)" stroke-width="4.5" opacity="0"/>
  </g>

  <!-- ===================== RIGHT: MIXING DESK WITH THREE TALL SLIDERS ===================== -->
  <g id="pattern-definition-desk">
    <!-- Main desk chassis -->
    <rect x="954" y="416" width="892" height="434" rx="18" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="4.5" stroke-linejoin="round"/>
    <!-- Top rail face (second flat tone) -->
    <path d="M 956 434 A 16 16 0 0 1 972 418 L 1828 418 A 16 16 0 0 1 1844 434 L 1844 444 L 956 444 Z" fill="var(--sk-pale-strong)"/>
    <line x1="956" y1="444" x2="1844" y2="444" stroke="var(--sk-navy)" stroke-width="3"/>

    <!-- Desk corner screws -->
    <use href="#pattern-definition-screw" x="978" y="431"/>
    <use href="#pattern-definition-screw" x="1822" y="431"/>
    <use href="#pattern-definition-screw" x="978" y="834"/>
    <use href="#pattern-definition-screw" x="1822" y="834"/>

    <!-- Channel status lamps on top rail -->
    <circle id="pattern-definition-led-rms" cx="1086" cy="431" r="6" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2.2"/>
    <circle id="pattern-definition-led-k" cx="1320" cy="431" r="6" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2.2"/>
    <circle id="pattern-definition-led-cf" cx="1554" cy="431" r="6" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2.2"/>

    <!-- Recessed fader bay -->
    <rect x="974" y="446" width="852" height="328" rx="10" fill="var(--sk-card)" stroke="var(--sk-pale-border)" stroke-width="2.5"/>

    <!-- Horizontal scale grid lines (3, 2, 0) -->
    <g stroke="var(--sk-pale-strong)" stroke-width="2.5">
      <line x1="1030" y1="456" x2="1814" y2="456"/>
      <line x1="1030" y1="556" x2="1814" y2="556"/>
    </g>
    <!-- Zero line -->
    <line x1="1030" y1="756" x2="1814" y2="756" stroke="var(--sk-navy)" stroke-width="3" stroke-linecap="round"/>

    <!-- Vertical scale axis (0 to 3, 100 px per unit) -->
    <line x1="1030" y1="456" x2="1030" y2="756" stroke="var(--sk-navy)" stroke-width="3.2" stroke-linecap="round"/>
    <g stroke="var(--sk-navy)" stroke-width="3" stroke-linecap="round">
      <line x1="1020" y1="456" x2="1030" y2="456"/>
      <line x1="1020" y1="556" x2="1030" y2="556"/>
      <line x1="1020" y1="656" x2="1030" y2="656"/>
      <line x1="1020" y1="756" x2="1030" y2="756"/>
    </g>
    <!-- Scale tick numbers (40 px) -->
    <text x="1012" y="470" text-anchor="end" font-family="inherit" font-size="42" font-weight="650" fill="var(--sk-navy)">3</text>
    <text x="1012" y="570" text-anchor="end" font-family="inherit" font-size="42" font-weight="650" fill="var(--sk-navy)">2</text>
    <text x="1012" y="670" text-anchor="end" font-family="inherit" font-size="42" font-weight="650" fill="var(--sk-navy)">1</text>
    <text x="1012" y="770" text-anchor="end" font-family="inherit" font-size="42" font-weight="650" fill="var(--sk-navy)">0</text>

    <!-- Empty group for repeated fader track minor ticks built in setup -->
    <g id="pattern-definition-desk-ticks"></g>

    <!-- Common Healthy = 1 reference line -->
    <line id="pattern-definition-healthy-line" x1="1030" y1="656" x2="1814" y2="656" stroke="var(--sk-blue-line)" stroke-width="3.2" stroke-dasharray="10 8"/>
    <line x1="1708" y1="656" x2="1708" y2="668" stroke="var(--sk-blue-line)" stroke-width="2.8" stroke-linecap="round"/>
    <rect x="1600" y="668" width="212" height="46" rx="8" fill="var(--sk-card)" stroke="var(--sk-pale-border)" stroke-width="2"/>
    <text x="1706" y="704" text-anchor="middle" font-family="inherit" font-size="42" font-weight="650" fill="var(--sk-navy)">Healthy = 1</text>

    <!-- ===== Channel 1: RMS (track x = 1086) ===== -->
    <g id="pattern-definition-ch-rms">
      <rect x="1079" y="456" width="14" height="300" rx="7" fill="var(--sk-pale)" stroke="var(--sk-pale-border)" stroke-width="2"/>
      <rect id="pattern-definition-bar-rms" x="1070" y="656" width="32" height="100" rx="4" fill="var(--sk-pale-strong)" stroke="var(--sk-blue-line)" stroke-width="3"/>
      <g id="pattern-definition-knob-rms" transform="translate(1086 656)">
        <use href="#pattern-definition-fader-cap"/>
      </g>
      <g id="pattern-definition-readout-rms">
        <text id="pattern-definition-val-rms" x="1132" y="502" font-family="inherit" font-size="56" font-weight="650" fill="var(--sk-navy)">–</text>
        <text id="pattern-definition-num-rms" x="1132" y="557" font-family="inherit" font-size="42" font-weight="650" fill="var(--sk-navy)"></text>
        <line id="pattern-definition-divline-rms" x1="1132" y1="577" x2="1238" y2="577" stroke="var(--sk-navy)" stroke-width="3" stroke-linecap="round" opacity="0"/>
        <text id="pattern-definition-den-rms" x="1132" y="627" font-family="inherit" font-size="42" font-weight="650" fill="var(--sk-blue-band)"></text>
      </g>
    </g>

    <!-- ===== Channel 2: K (track x = 1320) ===== -->
    <g id="pattern-definition-ch-k">
      <rect x="1313" y="456" width="14" height="300" rx="7" fill="var(--sk-pale)" stroke="var(--sk-pale-border)" stroke-width="2"/>
      <rect id="pattern-definition-bar-k" x="1304" y="656" width="32" height="100" rx="4" fill="var(--sk-pale-strong)" stroke="var(--sk-blue-line)" stroke-width="3"/>
      <g id="pattern-definition-knob-k" transform="translate(1320 656)">
        <use href="#pattern-definition-fader-cap"/>
      </g>
      <g id="pattern-definition-readout-k">
        <text id="pattern-definition-val-k" x="1366" y="502" font-family="inherit" font-size="56" font-weight="650" fill="var(--sk-navy)">–</text>
        <text id="pattern-definition-num-k" x="1366" y="557" font-family="inherit" font-size="42" font-weight="650" fill="var(--sk-navy)"></text>
        <line id="pattern-definition-divline-k" x1="1366" y1="577" x2="1472" y2="577" stroke="var(--sk-navy)" stroke-width="3" stroke-linecap="round" opacity="0"/>
        <text id="pattern-definition-den-k" x="1366" y="627" font-family="inherit" font-size="42" font-weight="650" fill="var(--sk-blue-band)"></text>
      </g>
    </g>

    <!-- ===== Channel 3: Crest factor (track x = 1554) ===== -->
    <g id="pattern-definition-ch-cf">
      <rect x="1547" y="456" width="14" height="300" rx="7" fill="var(--sk-pale)" stroke="var(--sk-pale-border)" stroke-width="2"/>
      <rect id="pattern-definition-bar-cf" x="1538" y="656" width="32" height="100" rx="4" fill="var(--sk-pale-strong)" stroke="var(--sk-blue-line)" stroke-width="3"/>
      <g id="pattern-definition-knob-cf" transform="translate(1554 656)">
        <use href="#pattern-definition-fader-cap"/>
      </g>
      <g id="pattern-definition-readout-cf">
        <text id="pattern-definition-val-cf" x="1600" y="502" font-family="inherit" font-size="56" font-weight="650" fill="var(--sk-navy)">–</text>
        <text id="pattern-definition-num-cf" x="1600" y="557" font-family="inherit" font-size="42" font-weight="650" fill="var(--sk-navy)"></text>
        <line id="pattern-definition-divline-cf" x1="1600" y1="577" x2="1706" y2="577" stroke="var(--sk-navy)" stroke-width="3" stroke-linecap="round" opacity="0"/>
        <text id="pattern-definition-den-cf" x="1600" y="627" font-family="inherit" font-size="42" font-weight="650" fill="var(--sk-blue-band)"></text>
      </g>
    </g>

    <!-- Bottom bolster channel labels (40 px) -->
    <text x="1120" y="826" text-anchor="middle" font-family="inherit" font-size="42" font-weight="650" fill="var(--sk-navy)">RMS</text>
    <text x="1340" y="826" text-anchor="middle" font-family="inherit" font-size="42" font-weight="650" fill="var(--sk-navy)">K</text>
    <text x="1674" y="826" text-anchor="middle" font-family="inherit" font-size="42" font-weight="650" fill="var(--sk-navy)">Crest factor</text>
  </g>

  <!-- Empty overlay group for traveling feature packets built in setup -->
  <g id="pattern-definition-travel-layer"></g>
  </g>
</svg>
`;
