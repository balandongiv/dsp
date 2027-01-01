const ART = `<svg id="on-device-rule-svg" viewBox="0 236 1920 628" width="1920" height="628" xmlns="http://www.w3.org/2000/svg">
  <defs>
    <clipPath id="on-device-rule-scope-clip">
      <rect x="209" y="304" width="515" height="340" rx="4"/>
    </clipPath>
    <clipPath id="on-device-rule-gauge-clip">
      <rect x="858" y="292" width="40" height="200" rx="6"/>
    </clipPath>
  </defs>
  <g transform="translate(0 25)">

  <!-- Soft flat ground shadows -->
  <ellipse cx="458" cy="668" rx="284" ry="8" fill="var(--sk-pale-strong)"/>
  <ellipse cx="1008" cy="648" rx="190" ry="7" fill="var(--sk-pale-strong)"/>

  <!-- Left input conduit reaching slide edge (between 0 and -20 ticks) -->
  <g id="on-device-rule-input-conduit" transform="translate(20 0)">
    <rect x="-30" y="556" width="208" height="20" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="4" stroke-linejoin="round"/>
    <line x1="-26" y1="566" x2="174" y2="566" stroke="var(--sk-blue-line)" stroke-width="2.5"/>
    <rect x="52" y="550" width="14" height="32" rx="3" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="3"/>
    <rect x="156" y="548" width="18" height="36" rx="3" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="3.5"/>
    <circle cx="165" cy="556" r="2.5" fill="var(--sk-card)"/>
    <circle cx="165" cy="576" r="2.5" fill="var(--sk-card)"/>
  </g>

  <!-- Railway track bed & sleepers (repeated sleepers built in setup) -->
  <g id="on-device-rule-track-bed">
    <!-- Incoming + Routine straight track bed -->
    <rect x="734" y="614" width="1192" height="16" fill="var(--sk-pale-strong)"/>
    <!-- Review diverging track bed -->
    <path d="M 1140 622 C 1260 622, 1340 512, 1460 512 L 1926 512" fill="none" stroke="var(--sk-pale-strong)" stroke-width="16" stroke-linecap="butt"/>
  </g>

  <!-- Empty group for sleepers built in scene.js setup() -->
  <g id="on-device-rule-sleepers"></g>

  <!-- Highlight overlay along Review branch (animated in scene.js) -->
  <path id="on-device-rule-review-highlight" d="M 1140 622 C 1260 622, 1340 512, 1460 512 L 1926 512" fill="none" stroke="var(--sk-accent-soft)" stroke-width="22" stroke-linecap="round" opacity="0"/>

  <!-- Static steel rails: incoming, Routine (lower), Review (upper) -->
  <g id="on-device-rule-rails" fill="none" stroke="var(--sk-navy)" stroke-width="4.5" stroke-linecap="round" stroke-linejoin="round">
    <!-- Incoming rails to switch point -->
    <line x1="734" y1="614" x2="1140" y2="614"/>
    <line x1="734" y1="630" x2="1140" y2="630"/>
    <!-- Lower branch (Routine) rails -->
    <line x1="1218" y1="614" x2="1926" y2="614"/>
    <line x1="1140" y1="630" x2="1926" y2="630"/>
    <!-- Upper branch (Review) rails -->
    <path d="M 1212 602 C 1296 584, 1362 504, 1460 504 L 1926 504"/>
    <path d="M 1220 618 C 1304 600, 1368 520, 1460 520 L 1926 520"/>
    <!-- Switch stock rail guide -->
    <path d="M 1140 614 C 1170 614, 1192 608, 1212 602" stroke="var(--sk-blue-line)" stroke-width="2.5" stroke-dasharray="6 6"/>
  </g>

  <!-- Switch frog plate & bolts -->
  <g id="on-device-rule-switch-base">
    <rect x="1126" y="604" width="32" height="36" rx="5" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="3.5"/>
    <circle cx="1140" cy="614" r="4" fill="var(--sk-navy)"/>
    <circle cx="1140" cy="630" r="4" fill="var(--sk-navy)"/>
    <rect x="1202" y="608" width="22" height="28" rx="4" fill="var(--sk-pale-strong)" stroke="var(--sk-blue-line)" stroke-width="2.5"/>
  </g>

  <!-- Vertical throw-rod connecting lever platform to switch tie-bar (behind wagon) -->
  <g id="on-device-rule-throw-rod">
    <line x1="1075" y1="514" x2="1075" y2="622" stroke="var(--sk-blue-band)" stroke-width="5" stroke-linecap="round"/>
    <line x1="1075" y1="622" x2="1140" y2="622" stroke="var(--sk-blue-band)" stroke-width="5" stroke-linecap="round"/>
    <circle cx="1075" cy="622" r="6" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="3"/>
    <circle cx="1140" cy="622" r="5" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="3"/>
  </g>

  <!-- Moving switch blades (pivoted at 1140, 622; rest = straight to Routine) -->
  <g id="on-device-rule-switch-blades" transform="translate(1140 622) rotate(0)">
    <polygon id="on-device-rule-blade-top" points="0,-10 78,-10 78,-5 0,-5" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="3" stroke-linejoin="round"/>
    <polygon id="on-device-rule-blade-bot" points="0,5 78,5 78,10 0,10" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="3" stroke-linejoin="round"/>
    <!-- Tie bar linking both blades -->
    <rect x="52" y="-13" width="10" height="26" rx="2" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="2.5"/>
    <circle cx="0" cy="-7.5" r="4.5" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2.5"/>
    <circle cx="0" cy="7.5" r="4.5" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2.5"/>
  </g>

  <!-- Raised steel signal-and-switch platform (y 494..514, clears passing wagon at y 544) -->
  <g id="on-device-rule-platform">
    <!-- Support stanchions behind track -->
    <rect x="848" y="514" width="12" height="100" fill="var(--sk-pale-strong)" stroke="var(--sk-blue-line)" stroke-width="3"/>
    <rect x="896" y="514" width="12" height="100" fill="var(--sk-pale-strong)" stroke="var(--sk-blue-line)" stroke-width="3"/>
    <line x1="860" y1="536" x2="896" y2="572" stroke="var(--sk-blue-line)" stroke-width="2.5"/>
    <line x1="896" y1="536" x2="860" y2="572" stroke="var(--sk-blue-line)" stroke-width="2.5"/>
    <!-- Horizontal beam supporting gauge and switch lever -->
    <rect x="836" y="494" width="286" height="20" rx="5" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="4"/>
    <rect x="840" y="504" width="278" height="8" fill="var(--sk-pale-strong)"/>
    <circle cx="850" cy="504" r="3" fill="var(--sk-navy)"/>
    <circle cx="906" cy="504" r="3" fill="var(--sk-navy)"/>
    <circle cx="1044" cy="504" r="3" fill="var(--sk-navy)"/>
    <circle cx="1108" cy="504" r="3" fill="var(--sk-navy)"/>
  </g>

  <!-- Mechanical linkage rod connecting gauge to lever -->
  <g id="on-device-rule-linkage-rod" transform="translate(0 0)">
    <line x1="908" y1="474" x2="1052" y2="474" stroke="var(--sk-navy)" stroke-width="4" stroke-linecap="round"/>
    <circle cx="914" cy="474" r="5" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="2.5"/>
    <circle cx="1048" cy="474" r="5" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="2.5"/>
  </g>

  <!-- Threshold Gauge beside the switch (scale 0..4 m/s² -> y 492..292) -->
  <g id="on-device-rule-gauge">
    <!-- Gauge outer steel housing -->
    <rect x="846" y="280" width="64" height="218" rx="12" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="4.5"/>
    <!-- Top cap with bolts -->
    <rect x="840" y="274" width="76" height="14" rx="5" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="3.5"/>
    <!-- Glass tube background -->
    <rect x="858" y="292" width="40" height="200" rx="6" fill="var(--sk-card)" stroke="var(--sk-blue-line)" stroke-width="2.5"/>

    <!-- Rising RMS column inside clipPath (rest height = 0 at y = 492) -->
    <g clip-path="url(#on-device-rule-gauge-clip)">
      <rect id="on-device-rule-gauge-fill" x="858" y="492" width="40" height="0" fill="var(--sk-blue-mid)"/>
      <rect id="on-device-rule-gauge-fill-over" x="858" y="392" width="40" height="0" fill="var(--sk-accent)"/>
    </g>

    <!-- Fine graduations built in scene.js setup() -->
    <g id="on-device-rule-gauge-graduations"></g>

    <!-- Major ticks on left of gauge: 4 (y=292), 2 (y=392), 0 (y=492) -->
    <g stroke="var(--sk-navy)" stroke-width="3.5" stroke-linecap="round">
      <line x1="836" y1="292" x2="852" y2="292"/>
      <line x1="836" y1="392" x2="852" y2="392"/>
      <line x1="836" y1="492" x2="852" y2="492"/>
    </g>
    <g font-family="inherit" font-weight="650" font-size="40" fill="var(--sk-navy)" text-anchor="end">
      <text x="824" y="306">4</text>
      <text x="824" y="406">2</text>
      <text x="807" y="506">0</text>
    </g>

    <!-- Threshold mark at 2 m/s² (y = 392) -->
    <g id="on-device-rule-gauge-threshold">
      <line x1="850" y1="392" x2="914" y2="392" stroke="var(--sk-accent)" stroke-width="4.5" stroke-linecap="round"/>
      <polygon points="914,392 934,381 934,403" fill="var(--sk-accent)" stroke="var(--sk-navy)" stroke-width="3" stroke-linejoin="round"/>
    </g>

    <!-- Moving column-top pointer (rest at y = 492) -->
    <g id="on-device-rule-gauge-pointer" transform="translate(0 0)">
      <line x1="856" y1="492" x2="900" y2="492" stroke="var(--sk-navy)" stroke-width="3.5" stroke-linecap="round"/>
    </g>
  </g>

  <!-- Switch lever box & pivoting lever arm (pivot at 1075, 492; clears p2 at y=414) -->
  <g id="on-device-rule-lever-group">
    <!-- Quadrant notched arc -->
    <path d="M 1038 494 A 37 37 0 0 1 1112 494 Z" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="4" stroke-linejoin="round"/>
    <path d="M 1048 494 A 27 27 0 0 1 1102 494" fill="none" stroke="var(--sk-blue-line)" stroke-width="2.5"/>
    <!-- Notch stops -->
    <circle cx="1052" cy="472" r="3.5" fill="var(--sk-navy)"/>
    <circle cx="1098" cy="472" r="3.5" fill="var(--sk-accent)"/>

    <!-- Pivoting lever arm (rest = -28 deg for Routine; active = +28 deg for Review) -->
    <g id="on-device-rule-lever-arm" transform="translate(1075 492) rotate(-28)">
      <line x1="0" y1="0" x2="0" y2="-48" stroke="var(--sk-navy)" stroke-width="7" stroke-linecap="round"/>
      <line x1="0" y1="-6" x2="0" y2="-44" stroke="var(--sk-pale)" stroke-width="2.5" stroke-linecap="round"/>
      <!-- Counterweight handle grip -->
      <circle id="on-device-rule-lever-knob" cx="0" cy="-50" r="10" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="3.5"/>
    </g>

    <!-- Pivot hub cover -->
    <rect x="1058" y="484" width="34" height="14" rx="5" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="3.5"/>
    <circle cx="1075" cy="491" r="4" fill="var(--sk-card)"/>
  </g>

  <!-- Running Early-Fault Scope Housing (left: plot x 184..724, y 304..644, height 340 px) -->
  <g id="on-device-rule-scope">
    <!-- Scope label with unit -->
    <text x="184" y="278" font-family="inherit" font-weight="650" font-size="40" fill="var(--sk-navy)">Feature input (m/s²)</text>

    <!-- Outer industrial housing -->
    <rect x="196" y="294" width="542" height="362" rx="14" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="4.5"/>
    <!-- Lower housing bevel band -->
    <rect x="200" y="644" width="534" height="10" rx="4" fill="var(--sk-pale-strong)"/>
    <!-- Housing mounting feet -->
    <rect x="222" y="656" width="44" height="12" rx="4" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="3.5"/>
    <rect x="662" y="656" width="44" height="12" rx="4" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="3.5"/>
    <!-- Corner bolts -->
    
    <circle cx="728" cy="304" r="3" fill="var(--sk-blue-line)"/>
    
    <circle cx="728" cy="646" r="3" fill="var(--sk-blue-line)"/>

    <!-- Plot screen background -->
    <rect x="209" y="304" width="515" height="340" rx="4" fill="var(--sk-card)" stroke="var(--sk-blue-line)" stroke-width="2.5"/>

    <!-- Subtle horizontal grid lines at +20, 0, -20 -->
    <line x1="209" y1="389" x2="724" y2="389" stroke="var(--sk-pale)" stroke-width="2"/>
    <line x1="209" y1="559" x2="724" y2="559" stroke="var(--sk-pale)" stroke-width="2"/>
    <!-- Visible zero line (y = 474) -->
    <line x1="209" y1="474" x2="724" y2="474" stroke="var(--sk-pale-border)" stroke-width="3"/>

    <!-- Complete-frame highlight window inside scope (animated in scene.js) -->
    <rect id="on-device-rule-frame-window" x="504" y="306" width="218" height="336" fill="var(--sk-pale)" opacity="0.55"/>
    <line id="on-device-rule-frame-edge-l" x1="504" y1="304" x2="504" y2="644" stroke="var(--sk-blue-line)" stroke-width="3" stroke-dasharray="8 6"/>
    <line id="on-device-rule-frame-edge-r" x1="722" y1="304" x2="722" y2="644" stroke="var(--sk-blue-line)" stroke-width="3"/>

    <!-- ±RMS horizontal guides inside the captured frame (positioned from calculated RMS in scene.js) -->
    <line id="on-device-rule-rms-guide-pos" x1="504" y1="474" x2="722" y2="474" stroke="var(--sk-accent)" stroke-width="3" stroke-dasharray="7 5" opacity="0"/>
    <line id="on-device-rule-rms-guide-neg" x1="504" y1="474" x2="722" y2="474" stroke="var(--sk-accent)" stroke-width="3" stroke-dasharray="7 5" opacity="0"/>

    <!-- Running waveform trace (path built from Signals.early in scene.js) -->
    <g clip-path="url(#on-device-rule-scope-clip)">
      <path id="on-device-rule-trace" d="" fill="none" stroke="var(--sk-blue-deep)" stroke-width="2.5" stroke-linejoin="round" stroke-linecap="round"/>
    </g>

    <!-- Y-axis line & ticks (20, 0, -20) -->
    <line x1="209" y1="304" x2="209" y2="644" stroke="var(--sk-navy)" stroke-width="3.5" stroke-linecap="round"/>
    <g stroke="var(--sk-navy)" stroke-width="3.5" stroke-linecap="round">
      <line x1="200" y1="304" x2="209" y2="304"/>
      <line x1="200" y1="474" x2="209" y2="474"/>
      <line x1="200" y1="644" x2="209" y2="644"/>
    </g>
    <g font-family="inherit" font-weight="650" font-size="40" fill="var(--sk-navy)" text-anchor="end">
      <text x="184" y="318">20</text>
      <text x="184" y="488">0</text>
      <text x="184" y="658">−20</text>
    </g>

    <!-- Output chute / wagon dispatch portal on lower-right wall of scope -->
    <g id="on-device-rule-chute">
      <rect x="724" y="534" width="24" height="106" rx="4" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="4"/>
      <rect id="on-device-rule-chute-door" x="730" y="544" width="12" height="86" rx="2" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="2.5"/>
    </g>
  </g>

  <!-- Visual transfer pulse moving from scope frame to wagon/gauge (animated in scene.js) -->
  <circle id="on-device-rule-rms-transfer" cx="722" cy="474" r="9" fill="var(--sk-accent)" stroke="var(--sk-navy)" stroke-width="3" opacity="0"/>

  <!-- Railway Wagon carrying the calculated RMS (anchor 0,0 = rail contact midpoint; rest at chute exit) -->
  <g id="on-device-rule-wagon" transform="translate(830 622)">
    <!-- Rear and front spring buffers -->
    <line x1="-78" y1="-17" x2="-68" y2="-17" stroke="var(--sk-navy)" stroke-width="4" stroke-linecap="round"/>
    <line x1="-78" y1="-23" x2="-78" y2="-11" stroke="var(--sk-navy)" stroke-width="4" stroke-linecap="round"/>
    <line x1="68" y1="-17" x2="78" y2="-17" stroke="var(--sk-navy)" stroke-width="4" stroke-linecap="round"/>
    <line x1="78" y1="-23" x2="78" y2="-11" stroke="var(--sk-navy)" stroke-width="4" stroke-linecap="round"/>

    <!-- Wagon hopper body (flat 2D with two flat tones and ribs) -->
    <path d="M -68 -20 L -72 -74 L 72 -74 L 68 -20 Z" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="4" stroke-linejoin="round"/>
    <path d="M -68 -20 L -70 -34 L 70 -34 L 68 -20 Z" fill="var(--sk-pale-strong)"/>
    <!-- Top rim flange -->
    <rect x="-75" y="-78" width="150" height="7" rx="3" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="3.5"/>
    <!-- Vertical reinforcing ribs -->
    <line x1="-64" y1="-71" x2="-62" y2="-22" stroke="var(--sk-blue-line)" stroke-width="2.5"/>
    <line x1="64" y1="-71" x2="62" y2="-22" stroke="var(--sk-blue-line)" stroke-width="2.5"/>

    <!-- Accent beacon on top-right edge (highlighted when active) -->
    <rect id="on-device-rule-wagon-accent" x="-72" y="-78" width="144" height="7" rx="3" fill="var(--sk-accent)" stroke="var(--sk-navy)" stroke-width="3" opacity="0"/>

    <!-- Crisp white number plate for calculated RMS -->
    <rect x="-58" y="-68" width="116" height="44" rx="6" fill="var(--sk-card)" stroke="var(--sk-blue-line)" stroke-width="2.5"/>
    <text id="on-device-rule-wagon-val" x="0" y="-28" font-family="inherit" font-weight="650" font-size="56" fill="var(--sk-navy)" text-anchor="middle">–</text>

    <!-- Steel undercarriage chassis -->
    <rect x="-70" y="-22" width="140" height="10" rx="3" fill="var(--sk-blue-deep)" stroke="var(--sk-navy)" stroke-width="3.5"/>

    <!-- Left wheel (rotates in scene.js) -->
    <g id="on-device-rule-wheel-l" transform="translate(-42 -10)">
      <circle cx="0" cy="0" r="10" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="3.5"/>
      <line x1="-7" y1="0" x2="7" y2="0" stroke="var(--sk-blue-line)" stroke-width="2.5"/>
      <line x1="0" y1="-7" x2="0" y2="7" stroke="var(--sk-blue-line)" stroke-width="2.5"/>
      <circle cx="0" cy="0" r="3" fill="var(--sk-navy)"/>
    </g>

    <!-- Right wheel (rotates in scene.js) -->
    <g id="on-device-rule-wheel-r" transform="translate(42 -10)">
      <circle cx="0" cy="0" r="10" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="3.5"/>
      <line x1="-7" y1="0" x2="7" y2="0" stroke="var(--sk-blue-line)" stroke-width="2.5"/>
      <line x1="0" y1="-7" x2="0" y2="7" stroke="var(--sk-blue-line)" stroke-width="2.5"/>
      <circle cx="0" cy="0" r="3" fill="var(--sk-navy)"/>
    </g>
  </g>

  <!-- Trackside label plates: Review (upper) and Routine (lower) -->
  <g id="on-device-rule-review-plate">
    <rect x="1648" y="442" width="164" height="48" rx="10" fill="var(--sk-card)" stroke="var(--sk-blue-line)" stroke-width="3"/>
    <text x="1730" y="479" font-family="inherit" font-weight="650" font-size="40" fill="var(--sk-navy)" text-anchor="middle">Review</text>
  </g>

  <g id="on-device-rule-routine-plate">
    <rect x="1648" y="550" width="164" height="48" rx="10" fill="var(--sk-card)" stroke="var(--sk-pale-border)" stroke-width="3"/>
    <text x="1730" y="587" font-family="inherit" font-weight="650" font-size="40" fill="var(--sk-navy)" text-anchor="middle">Routine</text>
  </g>
  </g>
</svg>`;
