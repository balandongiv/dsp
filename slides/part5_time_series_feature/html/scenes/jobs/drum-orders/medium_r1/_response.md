JavaScript
FILE: scene.svg.js
const ART = `<svg id="drum-orders-svg" viewBox="0 236 1920 628" width="1920" height="628" xmlns="http://www.w3.org/2000/svg">
  <defs>
    <clipPath id="drum-orders-left-cord-clip">
      <rect x="200" y="430" width="510" height="92" />
    </clipPath>
    <clipPath id="drum-orders-right-cord-clip">
      <rect x="1210" y="430" width="510" height="92" />
    </clipPath>
    <g id="drum-orders-gear-big-shape">
      <path d="M-8,-66 L8,-66 L12,-56 L22,-53 L31,-60 L44,-50 L40,-39 L48,-31 L59,-35 L66,-22 L56,-12 L56,0 L66,10 L59,23 L48,20 L40,28 L44,39 L31,49 L22,42 L12,45 L8,56 L-8,56 L-12,45 L-22,42 L-31,49 L-44,39 L-40,28 L-48,20 L-59,23 L-66,10 L-56,0 L-56,-12 L-66,-22 L-59,-35 L-48,-31 L-40,-39 L-44,-50 L-31,-60 L-22,-53 L-12,-56 Z" transform="translate(0,5)" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="4" stroke-linejoin="round" />
      <circle cx="0" cy="0" r="46" fill="var(--sk-pale)" stroke="var(--sk-blue-line)" stroke-width="3" />
      <path d="M-6,-42 L6,-42 L10,-14 L-10,-14 Z M-6,42 L6,42 L10,14 L-10,14 Z M-42,-6 L-42,6 L-14,10 L-14,-10 Z M42,-6 L42,6 L14,10 L14,-10 Z" fill="var(--sk-pale-strong)" stroke="var(--sk-blue-line)" stroke-width="2.5" stroke-linejoin="round" />
      <circle cx="0" cy="0" r="16" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="3.5" />
      <circle cx="0" cy="0" r="6" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2.5" />
    </g>
    <g id="drum-orders-gear-small-shape">
      <path d="M-6,-40 L6,-40 L9,-31 L18,-28 L25,-34 L34,-25 L28,-18 L31,-9 L40,-6 L40,6 L31,9 L28,18 L34,25 L25,34 L18,28 L9,31 L6,40 L-6,40 L-9,31 L-18,28 L-25,34 L-34,25 L-28,18 L-31,9 L-40,6 L-40,-6 L-31,-9 L-28,-18 L-34,-25 L-25,-34 L-18,-28 L-9,-31 Z" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="3.5" stroke-linejoin="round" />
      <circle cx="0" cy="0" r="24" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="2.5" />
      <circle cx="0" cy="0" r="9" fill="var(--sk-navy)" />
      <circle cx="0" cy="0" r="3.5" fill="var(--sk-card)" />
    </g>
    <g id="drum-orders-pulley-shape">
      <circle cx="0" cy="0" r="14" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="3" />
      <line x1="-10" y1="0" x2="10" y2="0" stroke="var(--sk-blue-line)" stroke-width="2.5" stroke-linecap="round" />
      <line x1="0" y1="-10" x2="0" y2="10" stroke="var(--sk-blue-line)" stroke-width="2.5" stroke-linecap="round" />
      <circle cx="0" cy="0" r="4.5" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2.5" />
    </g>
    <g id="drum-orders-flywheel-shape">
      <circle cx="0" cy="0" r="22" fill="none" stroke="var(--sk-navy)" stroke-width="5" />
      <circle cx="0" cy="0" r="17" fill="none" stroke="var(--sk-pale-strong)" stroke-width="2" />
      <line x1="-18" y1="0" x2="18" y2="0" stroke="var(--sk-blue-line)" stroke-width="3" stroke-linecap="round" />
      <line x1="0" y1="-18" x2="0" y2="18" stroke="var(--sk-blue-line)" stroke-width="3" stroke-linecap="round" />
      <circle cx="0" cy="0" r="5" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2.5" />
    </g>
    <g id="drum-orders-footlight-shape">
      <rect x="-26" y="6" width="52" height="10" rx="4" fill="var(--sk-blue-deep)" stroke="var(--sk-navy)" stroke-width="3" />
      <path d="M-20,6 C-20,-12 20,-12 20,6 Z" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="3" stroke-linejoin="round" />
      <path d="M-12,4 C-12,-4 12,-4 12,4 Z" fill="var(--sk-accent-soft)" stroke="var(--sk-accent)" stroke-width="2" />
    </g>
  </defs>

  <!-- STAGE BACKDROP & FLOOR -->
  <g id="drum-orders-stage-floor">
    <rect x="0" y="814" width="1920" height="32" fill="var(--sk-pale-strong)" />
    <rect x="0" y="846" width="1920" height="18" fill="var(--sk-blue-band)" />
    <line x1="0" y1="814" x2="1920" y2="814" stroke="var(--sk-navy)" stroke-width="4" />
    <line x1="0" y1="846" x2="1920" y2="846" stroke="var(--sk-navy)" stroke-width="4" />
    <line x1="160" y1="814" x2="120" y2="846" stroke="var(--sk-pale-border)" stroke-width="2.5" />
    <line x1="360" y1="814" x2="330" y2="846" stroke="var(--sk-pale-border)" stroke-width="2.5" />
    <line x1="560" y1="814" x2="540" y2="846" stroke="var(--sk-pale-border)" stroke-width="2.5" />
    <line x1="760" y1="814" x2="750" y2="846" stroke="var(--sk-pale-border)" stroke-width="2.5" />
    <line x1="960" y1="814" x2="960" y2="846" stroke="var(--sk-pale-border)" stroke-width="2.5" />
    <line x1="1160" y1="814" x2="1170" y2="846" stroke="var(--sk-pale-border)" stroke-width="2.5" />
    <line x1="1360" y1="814" x2="1380" y2="846" stroke="var(--sk-pale-border)" stroke-width="2.5" />
    <line x1="1560" y1="814" x2="1590" y2="846" stroke="var(--sk-pale-border)" stroke-width="2.5" />
    <line x1="1760" y1="814" x2="1800" y2="846" stroke="var(--sk-pale-border)" stroke-width="2.5" />
    <line x1="960" y1="450" x2="960" y2="812" stroke="var(--sk-pale-border)" stroke-width="2.5" stroke-dasharray="10 10" />
  </g>

  <!-- GROUND SHADOWS -->
  <g id="drum-orders-shadows">
    <ellipse cx="310" cy="826" rx="145" ry="10" fill="var(--sk-pale-border)" opacity="0.55" />
    <ellipse cx="610" cy="826" rx="102" ry="9" fill="var(--sk-pale-border)" opacity="0.55" />
    <ellipse cx="1310" cy="826" rx="102" ry="9" fill="var(--sk-pale-border)" opacity="0.55" />
    <ellipse cx="1610" cy="826" rx="145" ry="10" fill="var(--sk-pale-border)" opacity="0.55" />
  </g>

  <!-- LEFT PENNANT CORD & PULLEYS -->
  <g id="drum-orders-left-cord-frame">
    <line x1="194" y1="444" x2="194" y2="564" stroke="var(--sk-blue-line)" stroke-width="4" stroke-linecap="round" />
    <rect x="184" y="556" width="20" height="10" rx="3" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="3" />
    <line x1="720" y1="444" x2="720" y2="526" stroke="var(--sk-blue-line)" stroke-width="4" stroke-linecap="round" />
    <line x1="194" y1="436" x2="720" y2="436" stroke="var(--sk-pale-border)" stroke-width="2.5" />
    <line x1="194" y1="448" x2="720" y2="448" stroke="var(--sk-navy)" stroke-width="3.5" />
    <g id="drum-orders-left-pulley-a" transform="translate(194,444)">
      <use href="#drum-orders-pulley-shape" />
    </g>
    <g id="drum-orders-left-pulley-b" transform="translate(720,444)">
      <use href="#drum-orders-pulley-shape" />
    </g>
  </g>
  <g id="drum-orders-left-pennants" clip-path="url(#drum-orders-left-cord-clip)"></g>
  <g id="drum-orders-left-brackets" opacity="0" clip-path="url(#drum-orders-left-cord-clip)"></g>

  <!-- RIGHT PENNANT CORD & PULLEYS -->
  <g id="drum-orders-right-cord-frame">
    <line x1="1200" y1="444" x2="1200" y2="526" stroke="var(--sk-blue-line)" stroke-width="4" stroke-linecap="round" />
    <line x1="1726" y1="444" x2="1726" y2="564" stroke="var(--sk-blue-line)" stroke-width="4" stroke-linecap="round" />
    <rect x="1716" y="556" width="20" height="10" rx="3" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="3" />
    <line x1="1200" y1="436" x2="1726" y2="436" stroke="var(--sk-pale-border)" stroke-width="2.5" />
    <line x1="1200" y1="448" x2="1726" y2="448" stroke="var(--sk-navy)" stroke-width="3.5" />
    <g id="drum-orders-right-pulley-a" transform="translate(1200,444)">
      <use href="#drum-orders-pulley-shape" />
    </g>
    <g id="drum-orders-right-pulley-b" transform="translate(1726,444)">
      <use href="#drum-orders-pulley-shape" />
    </g>
  </g>
  <g id="drum-orders-right-pennants" clip-path="url(#drum-orders-right-cord-clip)"></g>
  <g id="drum-orders-right-brackets" opacity="0" clip-path="url(#drum-orders-right-cord-clip)"></g>

  <!-- LEFT WIND-UP MACHINE -->
  <g id="drum-orders-left-machine">
    <!-- Wind-up Key -->
    <g id="drum-orders-left-key" transform="translate(186,698)">
      <rect x="-28" y="-6" width="32" height="12" rx="3" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="3.5" />
      <rect x="-12" y="-12" width="10" height="24" rx="3" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="3" />
      <g id="drum-orders-left-key-bow">
        <path d="M-28,-6 C-56,-42 -70,-28 -70,0 C-70,28 -56,42 -28,6 Z" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="4" stroke-linejoin="round" />
        <ellipse cx="-50" cy="-12" rx="9" ry="7" fill="#f2f6fb" stroke="var(--sk-blue-line)" stroke-width="2.5" />
        <ellipse cx="-50" cy="12" rx="9" ry="7" fill="#f2f6fb" stroke="var(--sk-blue-line)" stroke-width="2.5" />
      </g>
    </g>

    <!-- Baseplate & Feet -->
    <rect x="174" y="802" width="276" height="18" rx="6" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="4" />
    <rect x="188" y="820" width="38" height="8" rx="3" fill="var(--sk-navy)" />
    <rect x="398" y="820" width="38" height="8" rx="3" fill="var(--sk-navy)" />
    <circle cx="196" cy="811" r="3.5" fill="var(--sk-card)" />
    <circle cx="428" cy="811" r="3.5" fill="var(--sk-card)" />

    <!-- Chassis Backplate & Side Pillars -->
    <rect x="188" y="564" width="244" height="238" rx="14" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="4.5" />
    <rect x="320" y="568" width="108" height="230" rx="10" fill="var(--sk-pale-strong)" />
    <rect x="188" y="564" width="244" height="238" rx="14" fill="none" stroke="var(--sk-navy)" stroke-width="4.5" />
    <rect x="202" y="578" width="216" height="210" rx="8" fill="none" stroke="var(--sk-pale-border)" stroke-width="2.5" />

    <!-- Corner Rivets & Top Oil Cup -->
    <circle cx="212" cy="588" r="4" fill="var(--sk-blue-line)" stroke="var(--sk-navy)" stroke-width="2" />
    <circle cx="408" cy="588" r="4" fill="var(--sk-blue-line)" stroke="var(--sk-navy)" stroke-width="2" />
    <circle cx="212" cy="778" r="4" fill="var(--sk-blue-line)" stroke="var(--sk-navy)" stroke-width="2" />
    <circle cx="408" cy="778" r="4" fill="var(--sk-blue-line)" stroke="var(--sk-navy)" stroke-width="2" />
    <path d="M236,564 L236,548 L252,548 L252,564" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="3.5" stroke-linejoin="round" />
    <ellipse cx="244" cy="548" rx="11" ry="4" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="3" />

    <!-- Mainspring Coil Window -->
    <rect x="208" y="750" width="94" height="20" rx="5" fill="var(--sk-card)" stroke="var(--sk-blue-line)" stroke-width="2.5" />
    <path d="M218,754 L224,766 L230,754 L236,766 L242,754 L248,766 L254,754 L260,766 L266,754 L272,766 L278,754 L284,766 L290,754" fill="none" stroke="var(--sk-navy)" stroke-width="2.5" stroke-linecap="round" stroke-linejoin="round" />

    <!-- Governor Flywheel -->
    <g id="drum-orders-left-flywheel" transform="translate(248,608)">
      <use href="#drum-orders-flywheel-shape" />
    </g>

    <!-- Big Mainspring Gear -->
    <g id="drum-orders-left-gear-big" transform="translate(278,698)">
      <use href="#drum-orders-gear-big-shape" />
    </g>

    <!-- Secondary Drive Gear -->
    <g id="drum-orders-left-gear-small" transform="translate(372,648)">
      <use href="#drum-orders-gear-small-shape" />
    </g>

    <!-- Fixed 3-Step Cam & Shaft -->
    <g id="drum-orders-left-cam-assembly" transform="translate(372,586)">
      <path d="M0,-24 A24,24 0 0,1 21,-12 L14,0 A16,16 0 0,1 0,16 L0,28 A28,28 0 0,1 -28,0 A20,20 0 0,1 0,-24 Z" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="3.5" stroke-linejoin="round" />
      <circle cx="0" cy="0" r="8" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="3" />
    </g>

    <!-- Linkage Pushrod from Cam to Stick -->
    <line id="drum-orders-left-pushrod" x1="398" y1="596" x2="438" y2="692" stroke="var(--sk-navy)" stroke-width="5" stroke-linecap="round" />
    <circle id="drum-orders-left-cam-roller" cx="398" cy="596" r="7" fill="var(--sk-accent-soft)" stroke="var(--sk-navy)" stroke-width="3" />

    <!-- Stick Pivot Stanchion -->
    <path d="M416,802 L426,684 L450,684 L460,802 Z" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="4" stroke-linejoin="round" />
    <line x1="438" y1="712" x2="438" y2="790" stroke="var(--sk-pale-border)" stroke-width="3" stroke-linecap="round" />

    <!-- Left Drumstick (rotates around 438, 692) -->
    <g id="drum-orders-left-stick" transform="translate(438,692) rotate(-14.8)">
      <rect x="-26" y="-8" width="44" height="16" rx="6" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="3.5" />
      <path d="M16,-7 L160,-3.5 L160,3.5 L16,7 Z" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="3.5" stroke-linejoin="round" />
      <line x1="26" y1="0" x2="152" y2="0" stroke="var(--sk-pale-border)" stroke-width="2" stroke-linecap="round" />
      <ellipse cx="168" cy="0" rx="11" ry="8" fill="var(--sk-accent)" stroke="var(--sk-navy)" stroke-width="3.5" />
      <circle cx="0" cy="0" r="8" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="3.5" />
    </g>
  </g>

  <!-- LEFT DRUM & TRIPOD STAND -->
  <g id="drum-orders-left-drum-unit">
    <!-- Tripod Stand -->
    <g id="drum-orders-left-stand">
      <line x1="610" y1="766" x2="610" y2="814" stroke="var(--sk-navy)" stroke-width="8" stroke-linecap="round" />
      <line x1="610" y1="766" x2="610" y2="814" stroke="var(--sk-pale-strong)" stroke-width="3" stroke-linecap="round" />
      <path d="M558,766 L584,782 L636,782 L662,766" fill="none" stroke="var(--sk-navy)" stroke-width="4.5" stroke-linecap="round" stroke-linejoin="round" />
      <rect x="598" y="778" width="24" height="14" rx="4" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="3" />
      <line x1="622" y1="785" x2="634" y2="785" stroke="var(--sk-navy)" stroke-width="4" stroke-linecap="round" />
      <line x1="610" y1="794" x2="538" y2="824" stroke="var(--sk-navy)" stroke-width="6" stroke-linecap="round" />
      <line x1="610" y1="794" x2="682" y2="824" stroke="var(--sk-navy)" stroke-width="6" stroke-linecap="round" />
      <line x1="572" y1="810" x2="610" y2="812" stroke="var(--sk-blue-line)" stroke-width="3" />
      <line x1="648" y1="810" x2="610" y2="812" stroke="var(--sk-blue-line)" stroke-width="3" />
      <rect x="528" y="818" width="18" height="10" rx="4" fill="var(--sk-navy)" />
      <rect x="674" y="818" width="18" height="10" rx="4" fill="var(--sk-navy)" />
      <rect x="602" y="814" width="16" height="10" rx="4" fill="var(--sk-navy)" />
    </g>

    <!-- Drum Shell & Hardware -->
    <g id="drum-orders-left-drum">
      <rect x="520" y="698" width="180" height="66" rx="4" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="4.5" />
      <rect x="614" y="700" width="84" height="62" fill="var(--sk-pale-strong)" />
      <rect x="520" y="698" width="180" height="66" rx="4" fill="none" stroke="var(--sk-navy)" stroke-width="4.5" />
      <line x1="522" y1="731" x2="698" y2="731" stroke="var(--sk-pale-border)" stroke-width="2.5" />
      <!-- Top & Bottom Rims -->
      <rect x="514" y="690" width="192" height="12" rx="5" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="3.5" />
      <rect x="514" y="758" width="192" height="11" rx="5" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="3.5" />
      <!-- Batter Head -->
      <rect id="drum-orders-left-head" x="524" y="685" width="172" height="7" rx="3" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="3" />
      <!-- 5 Tension Rods & Lugs -->
      <line x1="538" y1="686" x2="538" y2="771" stroke="var(--sk-navy)" stroke-width="3" stroke-linecap="round" />
      <rect x="533" y="720" width="10" height="22" rx="3" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2.5" />
      <line x1="574" y1="686" x2="574" y2="771" stroke="var(--sk-navy)" stroke-width="3" stroke-linecap="round" />
      <rect x="569" y="720" width="10" height="22" rx="3" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2.5" />
      <line x1="610" y1="686" x2="610" y2="771" stroke="var(--sk-navy)" stroke-width="3" stroke-linecap="round" />
      <rect x="605" y="720" width="10" height="22" rx="3" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2.5" />
      <line x1="646" y1="686" x2="646" y2="771" stroke="var(--sk-navy)" stroke-width="3" stroke-linecap="round" />
      <rect x="641" y="720" width="10" height="22" rx="3" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2.5" />
      <line x1="682" y1="686" x2="682" y2="771" stroke="var(--sk-navy)" stroke-width="3" stroke-linecap="round" />
      <rect x="677" y="720" width="10" height="22" rx="3" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2.5" />
      <!-- Air Vent Grommet & Snare Throw-off -->
      <circle cx="628" cy="718" r="5" fill="var(--sk-blue-deep)" stroke="var(--sk-navy)" stroke-width="2" />
      <rect x="506" y="712" width="12" height="28" rx="3" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="3" />
      <line x1="506" y1="718" x2="498" y2="704" stroke="var(--sk-navy)" stroke-width="3.5" stroke-linecap="round" />
    </g>

    <!-- Impact Ripple Rings -->
    <g id="drum-orders-left-ripples">
      <path id="drum-orders-left-ripple-1" d="M582,682 Q610,664 638,682" fill="none" stroke="var(--sk-accent)" stroke-width="4" stroke-linecap="round" opacity="0" />
      <path id="drum-orders-left-ripple-2" d="M566,678 Q610,652 654,678" fill="none" stroke="var(--sk-accent)" stroke-width="3" stroke-linecap="round" opacity="0" />
    </g>
  </g>

  <!-- LEFT HEIGHT SCALE & LABELS -->
  <g id="drum-orders-left-scale">
    <line x1="720" y1="526" x2="720" y2="814" stroke="var(--sk-blue-line)" stroke-width="4" stroke-linecap="round" />
    <rect x="706" y="806" width="28" height="10" rx="4" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="3" />
    <!-- Reference Lines -->
    <line x1="520" y1="536" x2="720" y2="536" stroke="var(--sk-blue-line)" stroke-width="2.5" stroke-dasharray="8 7" />
    <line x1="564" y1="592" x2="720" y2="592" stroke="var(--sk-blue-line)" stroke-width="2.5" stroke-dasharray="8 7" />
    <line x1="594" y1="648" x2="720" y2="648" stroke="var(--sk-blue-line)" stroke-width="2.5" stroke-dasharray="8 7" />
    <!-- Indicator Nodes -->
    <circle id="drum-orders-left-dot-3" cx="720" cy="536" r="8" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="3.5" />
    <circle id="drum-orders-left-dot-2" cx="720" cy="592" r="8" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="3.5" />
    <circle id="drum-orders-left-dot-1" cx="720" cy="648" r="8" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="3.5" />
    <!-- Label Plates & Text (40 px) -->
    <rect x="734" y="514" width="160" height="44" rx="10" fill="var(--sk-card)" stroke="var(--sk-pale-border)" stroke-width="2.5" />
    <text x="814" y="549" text-anchor="middle" font-family="inherit" font-weight="650" font-size="40" fill="var(--sk-navy)">Loud</text>
    <rect x="734" y="570" width="160" height="44" rx="10" fill="var(--sk-card)" stroke="var(--sk-pale-border)" stroke-width="2.5" />
    <text x="814" y="605" text-anchor="middle" font-family="inherit" font-weight="650" font-size="40" fill="var(--sk-navy)">Medium</text>
    <rect x="734" y="626" width="160" height="44" rx="10" fill="var(--sk-card)" stroke="var(--sk-pale-border)" stroke-width="2.5" />
    <text x="814" y="661" text-anchor="middle" font-family="inherit" font-weight="650" font-size="40" fill="var(--sk-navy)">Soft</text>
  </g>

  <!-- RIGHT HEIGHT SCALE & LABELS -->
  <g id="drum-orders-right-scale">
    <line x1="1200" y1="526" x2="1200" y2="814" stroke="var(--sk-blue-line)" stroke-width="4" stroke-linecap="round" />
    <rect x="1186" y="806" width="28" height="10" rx="4" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="3" />
    <!-- Reference Lines -->
    <line x1="1200" y1="536" x2="1400" y2="536" stroke="var(--sk-blue-line)" stroke-width="2.5" stroke-dasharray="8 7" />
    <line x1="1200" y1="592" x2="1356" y2="592" stroke="var(--sk-blue-line)" stroke-width="2.5" stroke-dasharray="8 7" />
    <line x1="1200" y1="648" x2="1326" y2="648" stroke="var(--sk-blue-line)" stroke-width="2.5" stroke-dasharray="8 7" />
    <!-- Indicator Nodes -->
    <circle id="drum-orders-right-dot-3" cx="1200" cy="536" r="8" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="3.5" />
    <circle id="drum-orders-right-dot-2" cx="1200" cy="592" r="8" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="3.5" />
    <circle id="drum-orders-right-dot-1" cx="1200" cy="648" r="8" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="3.5" />
    <!-- Label Plates & Text (40 px) -->
    <rect x="1026" y="514" width="160" height="44" rx="10" fill="var(--sk-card)" stroke="var(--sk-pale-border)" stroke-width="2.5" />
    <text x="1106" y="549" text-anchor="middle" font-family="inherit" font-weight="650" font-size="40" fill="var(--sk-navy)">Loud</text>
    <rect x="1026" y="570" width="160" height="44" rx="10" fill="var(--sk-card)" stroke="var(--sk-pale-border)" stroke-width="2.5" />
    <text x="1106" y="605" text-anchor="middle" font-family="inherit" font-weight="650" font-size="40" fill="var(--sk-navy)">Medium</text>
    <rect x="1026" y="626" width="160" height="44" rx="10" fill="var(--sk-card)" stroke="var(--sk-pale-border)" stroke-width="2.5" />
    <text x="1106" y="661" text-anchor="middle" font-family="inherit" font-weight="650" font-size="40" fill="var(--sk-navy)">Soft</text>
  </g>

  <!-- RIGHT DRUM & TRIPOD STAND -->
  <g id="drum-orders-right-drum-unit">
    <!-- Tripod Stand -->
    <g id="drum-orders-right-stand">
      <line x1="1310" y1="766" x2="1310" y2="814" stroke="var(--sk-navy)" stroke-width="8" stroke-linecap="round" />
      <line x1="1310" y1="766" x2="1310" y2="814" stroke="var(--sk-pale-strong)" stroke-width="3" stroke-linecap="round" />
      <path d="M1258,766 L1284,782 L1336,782 L1362,766" fill="none" stroke="var(--sk-navy)" stroke-width="4.5" stroke-linecap="round" stroke-linejoin="round" />
      <rect x="1298" y="778" width="24" height="14" rx="4" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="3" />
      <line x1="1286" y1="785" x2="1298" y2="785" stroke="var(--sk-navy)" stroke-width="4" stroke-linecap="round" />
      <line x1="1310" y1="794" x2="1238" y2="824" stroke="var(--sk-navy)" stroke-width="6" stroke-linecap="round" />
      <line x1="1310" y1="794" x2="1382" y2="824" stroke="var(--sk-navy)" stroke-width="6" stroke-linecap="round" />
      <line x1="1272" y1="810" x2="1310" y2="812" stroke="var(--sk-blue-line)" stroke-width="3" />
      <line x1="1348" y1="810" x2="1310" y2="812" stroke="var(--sk-blue-line)" stroke-width="3" />
      <rect x="1228" y="818" width="18" height="10" rx="4" fill="var(--sk-navy)" />
      <rect x="1374" y="818" width="18" height="10" rx="4" fill="var(--sk-navy)" />
      <rect x="1302" y="814" width="16" height="10" rx="4" fill="var(--sk-navy)" />
    </g>

    <!-- Drum Shell & Hardware -->
    <g id="drum-orders-right-drum">
      <rect x="1220" y="698" width="180" height="66" rx="4" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="4.5" />
      <rect x="1222" y="700" width="84" height="62" fill="var(--sk-pale-strong)" />
      <rect x="1220" y="698" width="180" height="66" rx="4" fill="none" stroke="var(--sk-navy)" stroke-width="4.5" />
      <line x1="1222" y1="731" x2="1398" y2="731" stroke="var(--sk-pale-border)" stroke-width="2.5" />
      <!-- Top & Bottom Rims -->
      <rect x="1214" y="690" width="192" height="12" rx="5" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="3.5" />
      <rect x="1214" y="758" width="192" height="11" rx="5" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="3.5" />
      <!-- Batter Head -->
      <rect id="drum-orders-right-head" x="1224" y="685" width="172" height="7" rx="3" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="3" />
      <!-- 5 Tension Rods & Lugs -->
      <line x1="1238" y1="686" x2="1238" y2="771" stroke="var(--sk-navy)" stroke-width="3" stroke-linecap="round" />
      <rect x="1233" y="720" width="10" height="22" rx="3" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2.5" />
      <line x1="1274" y1="686" x2="1274" y2="771" stroke="var(--sk-navy)" stroke-width="3" stroke-linecap="round" />
      <rect x="1269" y="720" width="10" height="22" rx="3" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2.5" />
      <line x1="1310" y1="686" x2="1310" y2="771" stroke="var(--sk-navy)" stroke-width="3" stroke-linecap="round" />
      <rect x="1305" y="720" width="10" height="22" rx="3" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2.5" />
      <line x1="1346" y1="686" x2="1346" y2="771" stroke="var(--sk-navy)" stroke-width="3" stroke-linecap="round" />
      <rect x="1341" y="720" width="10" height="22" rx="3" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2.5" />
      <line x1="1382" y1="686" x2="1382" y2="771" stroke="var(--sk-navy)" stroke-width="3" stroke-linecap="round" />
      <rect x="1377" y="720" width="10" height="22" rx="3" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2.5" />
      <!-- Air Vent Grommet & Snare Throw-off -->
      <circle cx="1292" cy="718" r="5" fill="var(--sk-blue-deep)" stroke="var(--sk-navy)" stroke-width="2" />
      <rect x="1402" y="712" width="12" height="28" rx="3" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="3" />
      <line x1="1414" y1="718" x2="1422" y2="704" stroke="var(--sk-navy)" stroke-width="3.5" stroke-linecap="round" />
    </g>

    <!-- Impact Ripple Rings -->
    <g id="drum-orders-right-ripples">
      <path id="drum-orders-right-ripple-1" d="M1282,682 Q1310,664 1338,682" fill="none" stroke="var(--sk-accent)" stroke-width="4" stroke-linecap="round" opacity="0" />
      <path id="drum-orders-right-ripple-2" d="M1266,678 Q1310,652 1354,678" fill="none" stroke="var(--sk-accent)" stroke-width="3" stroke-linecap="round" opacity="0" />
    </g>
  </g>

  <!-- RIGHT WIND-UP MACHINE (VARIABLE ORDER) -->
  <g id="drum-orders-right-machine">
    <!-- Wind-up Key -->
    <g id="drum-orders-right-key" transform="translate(1734,698)">
      <rect x="-4" y="-6" width="32" height="12" rx="3" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="3.5" />
      <rect x="2" y="-12" width="10" height="24" rx="3" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="3" />
      <g id="drum-orders-right-key-bow">
        <path d="M28,-6 C56,-42 70,-28 70,0 C70,28 56,42 28,6 Z" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="4" stroke-linejoin="round" />
        <ellipse cx="50" cy="-12" rx="9" ry="7" fill="#f2f6fb" stroke="var(--sk-blue-line)" stroke-width="2.5" />
        <ellipse cx="50" cy="12" rx="9" ry="7" fill="#f2f6fb" stroke="var(--sk-blue-line)" stroke-width="2.5" />
      </g>
    </g>

    <!-- Baseplate & Feet -->
    <rect x="1470" y="802" width="276" height="18" rx="6" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="4" />
    <rect x="1484" y="820" width="38" height="8" rx="3" fill="var(--sk-navy)" />
    <rect x="1694" y="820" width="38" height="8" rx="3" fill="var(--sk-navy)" />
    <circle cx="1492" cy="811" r="3.5" fill="var(--sk-card)" />
    <circle cx="1724" cy="811" r="3.5" fill="var(--sk-card)" />

    <!-- Chassis Backplate & Side Pillars -->
    <rect x="1488" y="564" width="244" height="238" rx="14" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="4.5" />
    <rect x="1492" y="568" width="108" height="230" rx="10" fill="var(--sk-pale-strong)" />
    <rect x="1488" y="564" width="244" height="238" rx="14" fill="none" stroke="var(--sk-navy)" stroke-width="4.5" />
    <rect x="1502" y="578" width="216" height="210" rx="8" fill="none" stroke="var(--sk-pale-border)" stroke-width="2.5" />

    <!-- Corner Rivets & Top Selector Guide -->
    <circle cx="1512" cy="588" r="4" fill="var(--sk-blue-line)" stroke="var(--sk-navy)" stroke-width="2" />
    <circle cx="1708" cy="588" r="4" fill="var(--sk-blue-line)" stroke="var(--sk-navy)" stroke-width="2" />
    <circle cx="1512" cy="778" r="4" fill="var(--sk-blue-line)" stroke="var(--sk-navy)" stroke-width="2" />
    <circle cx="1708" cy="778" r="4" fill="var(--sk-blue-line)" stroke="var(--sk-navy)" stroke-width="2" />
    <!-- Variable Selector Track on Top -->
    <rect x="1526" y="546" width="84" height="18" rx="5" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="3.5" />
    <line x1="1538" y1="555" x2="1598" y2="555" stroke="var(--sk-pale-border)" stroke-width="3" stroke-linecap="round" />
    <rect id="drum-orders-right-selector" x="1548" y="541" width="18" height="26" rx="4" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="3" />

    <!-- Mainspring Coil Window -->
    <rect x="1618" y="750" width="94" height="20" rx="5" fill="var(--sk-card)" stroke="var(--sk-blue-line)" stroke-width="2.5" />
    <path d="M1628,754 L1634,766 L1640,754 L1646,766 L1652,754 L1658,766 L1664,754 L1670,766 L1676,754 L1682,766 L1688,754 L1694,766 L1700,754" fill="none" stroke="var(--sk-navy)" stroke-width="2.5" stroke-linecap="round" stroke-linejoin="round" />

    <!-- Governor Flywheel -->
    <g id="drum-orders-right-flywheel" transform="translate(1672,608)">
      <use href="#drum-orders-flywheel-shape" />
    </g>

    <!-- Big Mainspring Gear -->
    <g id="drum-orders-right-gear-big" transform="translate(1642,698)">
      <use href="#drum-orders-gear-big-shape" />
    </g>

    <!-- Secondary Drive Gear -->
    <g id="drum-orders-right-gear-small" transform="translate(1548,648)">
      <use href="#drum-orders-gear-small-shape" />
    </g>

    <!-- Variable Multi-Lobe Cam Assembly -->
    <g id="drum-orders-right-cam-assembly" transform="translate(1548,586)">
      <path d="M0,-26 L16,-16 L24,0 L12,18 L-10,24 L-26,8 L-20,-14 Z" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="3.5" stroke-linejoin="round" />
      <circle cx="0" cy="0" r="8" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="3" />
    </g>

    <!-- Linkage Pushrod from Cam to Stick -->
    <line id="drum-orders-right-pushrod" x1="1522" y1="596" x2="1482" y2="692" stroke="var(--sk-navy)" stroke-width="5" stroke-linecap="round" />
    <circle id="drum-orders-right-cam-roller" cx="1522" cy="596" r="7" fill="var(--sk-accent-soft)" stroke="var(--sk-navy)" stroke-width="3" />

    <!-- Stick Pivot Stanchion -->
    <path d="M1460,802 L1470,684 L1494,684 L1504,802 Z" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="4" stroke-linejoin="round" />
    <line x1="1482" y1="712" x2="1482" y2="790" stroke="var(--sk-pale-border)" stroke-width="3" stroke-linecap="round" />

    <!-- Right Drumstick (rotates around 1482, 692) -->
    <g id="drum-orders-right-stick" transform="translate(1482,692) rotate(14.8)">
      <rect x="-18" y="-8" width="44" height="16" rx="6" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="3.5" />
      <path d="M-16,-7 L-160,-3.5 L-160,3.5 L-16,7 Z" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="3.5" stroke-linejoin="round" />
      <line x1="-26" y1="0" x2="-152" y2="0" stroke="var(--sk-pale-border)" stroke-width="2" stroke-linecap="round" />
      <ellipse cx="-168" cy="0" rx="11" ry="8" fill="var(--sk-accent)" stroke="var(--sk-navy)" stroke-width="3.5" />
      <circle cx="0" cy="0" r="8" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="3.5" />
    </g>
  </g>

  <!-- STAGE FOOTLIGHTS -->
  <g id="drum-orders-footlights">
    <g id="drum-orders-footlight-1" transform="translate(260,842)"><use href="#drum-orders-footlight-shape" /></g>
    <g id="drum-orders-footlight-2" transform="translate(560,842)"><use href="#drum-orders-footlight-shape" /></g>
    <g id="drum-orders-footlight-3" transform="translate(860,842)"><use href="#drum-orders-footlight-shape" /></g>
    <g id="drum-orders-footlight-4" transform="translate(1060,842)"><use href="#drum-orders-footlight-shape" /></g>
    <g id="drum-orders-footlight-5" transform="translate(1360,842)"><use href="#drum-orders-footlight-shape" /></g>
    <g id="drum-orders-footlight-6" transform="translate(1660,842)"><use href="#drum-orders-footlight-shape" /></g>
  </g>

  <!-- LEFT STAGE CURTAIN & WING LAMP -->
  <g id="drum-orders-left-curtain">
    <path d="M0,236 L94,236 C86,380 76,470 52,542 C72,624 84,728 88,846 L0,846 Z" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="4.5" stroke-linejoin="round" />
    <path d="M26,236 C24,390 22,476 16,542 C24,630 28,730 30,846" fill="none" stroke="var(--sk-blue-deep)" stroke-width="4" />
    <path d="M58,236 C54,386 48,476 34,542 C48,628 56,730 58,846" fill="none" stroke="var(--sk-navy)" stroke-width="3.5" />
    <!-- Tie-back Cord & Tassel -->
    <path d="M0,536 Q32,548 56,538" fill="none" stroke="var(--sk-pale-strong)" stroke-width="5" stroke-linecap="round" />
    <circle cx="58" cy="542" r="6" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="2.5" />
    <path d="M55,548 L52,572 L64,572 L61,548 Z" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="2.5" stroke-linejoin="round" />
    <!-- Wing Stage Lamp -->
    <g id="drum-orders-left-lamp" transform="translate(56,336)">
      <line x1="-56" y1="-16" x2="0" y2="-16" stroke="var(--sk-navy)" stroke-width="5" />
      <path d="M-24,-16 L-24,8 L0,8" fill="none" stroke="var(--sk-navy)" stroke-width="3.5" stroke-linejoin="round" />
      <g transform="rotate(24)">
        <rect x="-18" y="-14" width="34" height="28" rx="6" fill="var(--sk-blue-deep)" stroke="var(--sk-navy)" stroke-width="3.5" />
        <line x1="-10" y1="-8" x2="-10" y2="8" stroke="var(--sk-pale-border)" stroke-width="2.5" stroke-linecap="round" />
        <line x1="-2" y1="-8" x2="-2" y2="8" stroke="var(--sk-pale-border)" stroke-width="2.5" stroke-linecap="round" />
        <polygon points="16,-14 30,-22 30,22 16,14" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="3.5" stroke-linejoin="round" />
        <ellipse id="drum-orders-left-lamp-lens" cx="28" cy="0" rx="4" ry="14" fill="var(--sk-accent-soft)" stroke="var(--sk-accent)" stroke-width="2.5" />
      </g>
    </g>
  </g>

  <!-- RIGHT STAGE CURTAIN & WING LAMP -->
  <g id="drum-orders-right-curtain">
    <path d="M1920,236 L1826,236 C1834,380 1844,470 1868,542 C1848,624 1836,728 1832,846 L1920,846 Z" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="4.5" stroke-linejoin="round" />
    <path d="M1894,236 C1896,390 1898,476 1904,542 C1896,630 1892,730 1890,846" fill="none" stroke="var(--sk-blue-deep)" stroke-width="4" />
    <path d="M1862,236 C1866,386 1872,476 1886,542 C1872,628 1864,730 1862,846" fill="none" stroke="var(--sk-navy)" stroke-width="3.5" />
    <!-- Tie-back Cord & Tassel -->
    <path d="M1920,536 Q1888,548 1864,538" fill="none" stroke="var(--sk-pale-strong)" stroke-width="5" stroke-linecap="round" />
    <circle cx="1862" cy="542" r="6" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="2.5" />
    <path d="M1859,548 L1856,572 L1868,572 L1865,548 Z" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="2.5" stroke-linejoin="round" />
    <!-- Wing Stage Lamp -->
    <g id="drum-orders-right-lamp" transform="translate(1864,336)">
      <line x1="56" y1="-16" x2="0" y2="-16" stroke="var(--sk-navy)" stroke-width="5" />
      <path d="M24,-16 L24,8 L0,8" fill="none" stroke="var(--sk-navy)" stroke-width="3.5" stroke-linejoin="round" />
      <g transform="rotate(-24)">
        <rect x="-16" y="-14" width="34" height="28" rx="6" fill="var(--sk-blue-deep)" stroke="var(--sk-navy)" stroke-width="3.5" />
        <line x1="10" y1="-8" x2="10" y2="8" stroke="var(--sk-pale-border)" stroke-width="2.5" stroke-linecap="round" />
        <line x1="2" y1="-8" x2="2" y2="8" stroke="var(--sk-pale-border)" stroke-width="2.5" stroke-linecap="round" />
        <polygon points="-16,-14 -30,-22 -30,22 -16,14" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="3.5" stroke-linejoin="round" />
        <ellipse id="drum-orders-right-lamp-lens" cx="-28" cy="0" rx="4" ry="14" fill="var(--sk-accent-soft)" stroke="var(--sk-accent)" stroke-width="2.5" />
      </g>
    </g>
  </g>
</svg>`;

JavaScript
FILE: scene.js
Scene.register('drum-orders', {
  setup(api) {
    const NS = 'http://www.w3.org/2000/svg';
    const q = (id) => api.slide.querySelector('#drum-orders-' + id);
    const el = (tag, attrs) => {
      const node = document.createElementNS(NS, tag);
      for (const k in attrs) node.setAttribute(k, attrs[k]);
      return node;
    };

    this.stepNum = 1;
    this.BEAT = 1.05;
    this.HIT_PHASE = 0.80;
    this.SLOT_W = 76;
    this.PENNANT_H = { 1: 22, 2: 42, 3: 62 };
    this.ANGLES = { 1: 14.8, 2: 35.5, 3: 65.0 };
    this.RIGHT_PERMS = [
      [2, 3, 1],
      [3, 1, 2],
      [1, 3, 2],
      [3, 2, 1],
      [2, 1, 3],
    ];

    this.nodes = {
      leftStick: q('left-stick'),
      rightStick: q('right-stick'),
      leftGearBig: q('left-gear-big'),
      rightGearBig: q('right-gear-big'),
      leftGearSmall: q('left-gear-small'),
      rightGearSmall: q('right-gear-small'),
      leftFlywheel: q('left-flywheel'),
      rightFlywheel: q('right-flywheel'),
      leftKeyBow: q('left-key-bow'),
      rightKeyBow: q('right-key-bow'),
      leftCam: q('left-cam-assembly'),
      rightCam: q('right-cam-assembly'),
      leftPushrod: q('left-pushrod'),
      rightPushrod: q('right-pushrod'),
      leftCamRoller: q('left-cam-roller'),
      rightCamRoller: q('right-cam-roller'),
      rightSelector: q('right-selector'),
      leftHead: q('left-head'),
      rightHead: q('right-head'),
      leftRipple1: q('left-ripple-1'),
      leftRipple2: q('left-ripple-2'),
      rightRipple1: q('right-ripple-1'),
      rightRipple2: q('right-ripple-2'),
      leftPulleyA: q('left-pulley-a'),
      leftPulleyB: q('left-pulley-b'),
      rightPulleyA: q('right-pulley-a'),
      rightPulleyB: q('right-pulley-b'),
      leftDots: [null, q('left-dot-1'), q('left-dot-2'), q('left-dot-3')],
      rightDots: [null, q('right-dot-1'), q('right-dot-2'), q('right-dot-3')],
      leftBracketsGroup: q('left-brackets'),
      rightBracketsGroup: q('right-brackets'),
      leftLampLens: q('left-lamp-lens'),
      rightLampLens: q('right-lamp-lens'),
      leftCurtain: q('left-curtain'),
      rightCurtain: q('right-curtain'),
    };

    const buildPennants = (container) => {
      container.innerHTML = '';
      const slots = [];
      for (let i = 0; i < 8; i++) {
        const g = el('g', {});
        const clip = el('rect', {
          x: '-4', y: '-3', width: '8', height: '7', rx: '2',
          fill: 'var(--sk-navy)',
        });
        const flag = el('polygon', {
          points: '-15,3 15,3 0,42',
          fill: 'var(--sk-blue-mid)',
          stroke: 'var(--sk-navy)',
          'stroke-width': '3',
          'stroke-linejoin': 'round',
        });
        const stripe = el('line', {
          x1: '-7', y1: '10', x2: '7', y2: '10',
          stroke: 'var(--sk-pale)',
          'stroke-width': '2.5',
          'stroke-linecap': 'round',
        });
        const bead = el('circle', {
          cx: '38', cy: '0', r: '5',
          fill: 'var(--sk-card)',
          stroke: 'var(--sk-navy)',
          'stroke-width': '2.5',
          opacity: '0',
        });
        g.appendChild(flag);
        g.appendChild(stripe);
        g.appendChild(clip);
        g.appendChild(bead);
        container.appendChild(g);
        slots.push({ g, flag, stripe, bead });
      }
      return slots;
    };

    const buildBrackets = (container) => {
      container.innerHTML = '';
      const brackets = [];
      for (let i = 0; i < 3; i++) {
        const path = el('path', {
          d: 'M-96,512 L-96,518 L96,518 L96,512',
          fill: 'none',
          stroke: 'var(--sk-blue-line)',
          'stroke-width': '3.5',
          'stroke-linecap': 'round',
          'stroke-linejoin': 'round',
        });
        container.appendChild(path);
        brackets.push(path);
      }
      return brackets;
    };

    this.leftPennants = buildPennants(q('left-pennants'));
    this.rightPennants = buildPennants(q('right-pennants'));
    this.leftBrackets = buildBrackets(this.nodes.leftBracketsGroup);
    this.rightBrackets = buildBrackets(this.nodes.rightBracketsGroup);
  },

  step(n, api) {
    this.stepNum = n;
  },

  leftStrength(idx) {
    const m = ((idx % 3) + 3) % 3;
    return m + 1;
  },

  rightStrength(idx) {
    const g = Math.floor(idx / 3);
    const m = ((idx % 3) + 3) % 3;
    const p = ((g % this.RIGHT_PERMS.length) + this.RIGHT_PERMS.length) % this.RIGHT_PERMS.length;
    return this.RIGHT_PERMS[p][m];
  },

  stickProfile(phase) {
    if (phase < 0.56) {
      const u = phase / 0.56;
      return 0.5 - 0.5 * Math.cos(Math.PI * u);
    }
    if (phase < 0.70) {
      const u = (phase - 0.56) / 0.14;
      return 1 - 0.02 * Math.sin(Math.PI * u);
    }
    if (phase < 0.80) {
      const u = (phase - 0.70) / 0.10;
      return 1 - u * u;
    }
    if (phase < 0.94) {
      const u = (phase - 0.80) / 0.14;
      return 0.18 * Math.sin(Math.PI * u) * (1 - 0.45 * u);
    }
    return 0;
  },

  draw(api, t, dt) {
    const n = this.nodes;
    const BEAT = this.BEAT;
    const HIT = this.HIT_PHASE;
    const OFFSET = 60;

    const beatFloat = t / BEAT;
    const beatIdx = Math.floor(beatFloat) + OFFSET;
    const phase = beatFloat - Math.floor(beatFloat);

    const lStr = this.leftStrength(beatIdx);
    const rStr = this.rightStrength(beatIdx);
    const prof = this.stickProfile(phase);

    const lAngle = -this.ANGLES[lStr] * prof;
    const rAngle = this.ANGLES[rStr] * prof;

    n.leftStick.setAttribute('transform', 'translate(438,692) rotate(' + lAngle.toFixed(2) + ')');
    n.rightStick.setAttribute('transform', 'translate(1482,692) rotate(' + rAngle.toFixed(2) + ')');

    // Continuous clockwork gears, flywheels, and wind-up keys
    const bigDeg = (t * 24) % 360;
    const smallDeg = (-t * 40) % 360;
    const flyDeg = (t * 145) % 360;
    const keyScale = Math.cos(t * 0.55);

    n.leftGearBig.setAttribute('transform', 'translate(278,698) rotate(' + bigDeg.toFixed(1) + ')');
    n.rightGearBig.setAttribute('transform', 'translate(1642,698) rotate(' + (-bigDeg).toFixed(1) + ')');
    n.leftGearSmall.setAttribute('transform', 'translate(372,648) rotate(' + smallDeg.toFixed(1) + ')');
    n.rightGearSmall.setAttribute('transform', 'translate(1548,648) rotate(' + (-smallDeg).toFixed(1) + ')');
    n.leftFlywheel.setAttribute('transform', 'translate(248,608) rotate(' + flyDeg.toFixed(1) + ')');
    n.rightFlywheel.setAttribute('transform', 'translate(1672,608) rotate(' + (-flyDeg).toFixed(1) + ')');

    const ksy = (0.35 + 0.65 * Math.abs(keyScale)).toFixed(3);
    n.leftKeyBow.setAttribute('transform', 'scale(1,' + ksy + ')');
    n.rightKeyBow.setAttribute('transform', 'scale(1,' + ksy + ')');

    // Cam shafts & pushrods coupled to stick lift
    const camDegL = ((beatFloat * 120) % 360).toFixed(1);
    const camDegR = ((-beatFloat * 120 - (rStr - 1) * 40) % 360).toFixed(1);
    n.leftCam.setAttribute('transform', 'translate(372,586) rotate(' + camDegL + ')');
    n.rightCam.setAttribute('transform', 'translate(1548,586) rotate(' + camDegR + ')');

    const lLiftY = 602 - prof * (8 + lStr * 6);
    const rLiftY = 602 - prof * (8 + rStr * 6);
    n.leftCamRoller.setAttribute('cy', lLiftY.toFixed(1));
    n.leftPushrod.setAttribute('y1', lLiftY.toFixed(1));
    n.rightCamRoller.setAttribute('cy', rLiftY.toFixed(1));
    n.rightPushrod.setAttribute('y1', rLiftY.toFixed(1));

    // Right machine variable selector slide shifts per group of 3
    const rightGroup = Math.floor(beatIdx / 3);
    const selSlot = ((rightGroup % 5) + 5) % 5;
    const selX = 1532 + selSlot * 14;
    n.rightSelector.setAttribute('x', selX.toFixed(1));
    n.rightSelector.setAttribute(
      'fill',
      this.stepNum >= 2 ? 'var(--sk-accent)' : 'var(--sk-blue-mid)'
    );

    // Height scale indicator dots
    const dotOn = phase >= 0.38 && phase <= 0.94;
    for (let s = 1; s <= 3; s++) {
      const lActive = dotOn && lStr === s;
      const rActive = dotOn && rStr === s;
      n.leftDots[s].setAttribute('fill', lActive ? 'var(--sk-accent)' : 'var(--sk-card)');
      n.leftDots[s].setAttribute('r', lActive ? '10' : '8');
      n.rightDots[s].setAttribute('fill', rActive ? 'var(--sk-accent)' : 'var(--sk-card)');
      n.rightDots[s].setAttribute('r', rActive ? '10' : '8');
    }

    // Drum impact flex & ripples right after HIT_PHASE
    const sinceHit = phase >= HIT ? (phase - HIT) : (phase + 1 - HIT);
    const lastHitIdx = phase >= HIT ? beatIdx : beatIdx - 1;
    const lastL = this.leftStrength(lastHitIdx);
    const lastR = this.rightStrength(lastHitIdx);

    const headDipL = sinceHit < 0.14 ? Math.sin((sinceHit / 0.14) * Math.PI) * (1.2 + lastL * 1.1) : 0;
    const headDipR = sinceHit < 0.14 ? Math.sin((sinceHit / 0.14) * Math.PI) * (1.2 + lastR * 1.1) : 0;
    n.leftHead.setAttribute('y', (685 + headDipL).toFixed(1));
    n.rightHead.setAttribute('y', (685 + headDipR).toFixed(1));

    const setRipples = (r1, r2, cx, str) => {
      if (sinceHit < 0.34) {
        const u = sinceHit / 0.34;
        const op1 = Math.max(0, 1 - u * 1.15);
        const op2 = Math.max(0, 1 - Math.max(0, u - 0.12) * 1.25);
        const span1 = (24 + str * 14) * (0.55 + 0.75 * u);
        const lift1 = (10 + str * 9) * (0.4 + 0.9 * u);
        const span2 = (36 + str * 18) * (0.5 + 0.85 * u);
        const lift2 = (16 + str * 13) * (0.35 + 1.0 * u);
        r1.setAttribute('d', 'M' + (cx - span1).toFixed(1) + ',682 Q' + cx + ',' + (682 - lift1).toFixed(1) + ' ' + (cx + span1).toFixed(1) + ',682');
        r1.setAttribute('opacity', op1.toFixed(2));
        r2.setAttribute('d', 'M' + (cx - span2).toFixed(1) + ',679 Q' + cx + ',' + (679 - lift2).toFixed(1) + ' ' + (cx + span2).toFixed(1) + ',679');
        r2.setAttribute('opacity', (op2 * 0.75).toFixed(2));
      } else {
        r1.setAttribute('opacity', '0');
        r2.setAttribute('opacity', '0');
      }
    };
    setRipples(n.leftRipple1, n.leftRipple2, 610, lastL);
    setRipples(n.rightRipple1, n.rightRipple2, 1310, lastR);

    // Pennant cords: advance smoothly by one slot right after each strike
    const cordFloat = (t - HIT * BEAT) / BEAT;
    const completedIdx = Math.floor(cordFloat) + OFFSET;
    const cordPhase = cordFloat - Math.floor(cordFloat);
    const shiftFrac = cordPhase < 0.36 ? 1 - Math.pow(1 - cordPhase / 0.36, 3) : 1;

    // Pulleys turn smoothly with the cord advance
    const pulleyDeg = (completedIdx + shiftFrac) * 95;
    n.leftPulleyA.setAttribute('transform', 'translate(194,444) rotate(' + (-pulleyDeg).toFixed(1) + ')');
    n.leftPulleyB.setAttribute('transform', 'translate(720,444) rotate(' + (-pulleyDeg).toFixed(1) + ')');
    n.rightPulleyA.setAttribute('transform', 'translate(1200,444) rotate(' + pulleyDeg.toFixed(1) + ')');
    n.rightPulleyB.setAttribute('transform', 'translate(1726,444) rotate(' + pulleyDeg.toFixed(1) + ')');

    const updateCord = (slots, dir, originX, strengthFn) => {
      for (let k = 0; k < slots.length; k++) {
        const strokeIdx = completedIdx - k;
        const s = strengthFn.call(this, strokeIdx);
        const h = this.PENNANT_H[s];
        const posSlots = k + shiftFrac - 1;
        const x = originX + dir * posSlots * this.SLOT_W;
        const sway =
          Math.sin(t * 2.1 + k * 0.9) * 2.2 +
          (cordPhase < 0.55 ? dir * Math.sin((cordPhase / 0.55) * Math.PI * 2) * (1 - cordPhase / 0.55) * 9 : 0);

        const slot = slots[k];
        slot.g.setAttribute('transform', 'translate(' + x.toFixed(1) + ',448) rotate(' + sway.toFixed(1) + ')');
        slot.flag.setAttribute('points', '-15,3 15,3 0,' + h);
        slot.stripe.setAttribute('y1', (h * 0.34).toFixed(1));
        slot.stripe.setAttribute('y2', (h * 0.34).toFixed(1));
        const halfW = 15 * (1 - 0.34) - 2;
        slot.stripe.setAttribute('x1', (-halfW).toFixed(1));
        slot.stripe.setAttribute('x2', halfW.toFixed(1));

        const isNewest = k === 0;
        slot.flag.setAttribute(
          'fill',
          isNewest ? 'var(--sk-accent)' : s === 3 ? 'var(--sk-blue-band)' : s === 2 ? 'var(--sk-blue-mid)' : 'var(--sk-pale-strong)'
        );
        slot.stripe.setAttribute('stroke', isNewest ? 'var(--sk-accent-soft)' : s === 1 ? 'var(--sk-blue-line)' : 'var(--sk-pale)');

        // Group-of-3 separator bead between groups
        const isGroupStart = ((strokeIdx % 3) + 3) % 3 === 0;
        slot.bead.setAttribute('cx', (dir * (this.SLOT_W * 0.5)).toFixed(1));
        slot.bead.setAttribute('opacity', isGroupStart ? '1' : '0');
      }
    };

    updateCord(this.leftPennants, -1, 666, this.leftStrength);
    updateCord(this.rightPennants, 1, 1254, this.rightStrength);

    // Step 2: reveal 3-beat group brackets beneath the pennant cords
    const step2Alpha =
      this.stepNum >= 2 ? Math.min(1, Math.max(0, (t - (api.stepStarted || 0)) / 0.55)) : 0;
    n.leftBracketsGroup.setAttribute('opacity', step2Alpha.toFixed(2));
    n.rightBracketsGroup.setAttribute('opacity', step2Alpha.toFixed(2));

    if (step2Alpha > 0) {
      const updateBrackets = (brackets, dir, originX, strokeColor) => {
        const curGroup = Math.floor(completedIdx / 3);
        for (let b = 0; b < brackets.length; b++) {
          const gIdx = curGroup - b;
          const centerIdx = gIdx * 3 + 1;
          const kCenter = completedIdx - centerIdx;
          const cx = originX + dir * (kCenter + shiftFrac - 1) * this.SLOT_W;
          const halfSpan = this.SLOT_W * 1.15;
          brackets[b].setAttribute(
            'd',
            'M' + (cx - halfSpan).toFixed(1) + ',512 L' + (cx - halfSpan).toFixed(1) + ',519 L' + (cx + halfSpan).toFixed(1) + ',519 L' + (cx + halfSpan).toFixed(1) + ',512'
          );
          brackets[b].setAttribute('stroke', b === 0 ? strokeColor : 'var(--sk-blue-line)');
        }
      };
      updateBrackets(this.leftBrackets, -1, 666, 'var(--sk-blue-mid)');
      updateBrackets(this.rightBrackets, 1, 1254, 'var(--sk-accent)');
    }

    // Quiet ambient motion: subtle stage lamp breathing & curtain sway
    const lampPulse = (0.78 + 0.22 * Math.sin(t * 1.4)).toFixed(2);
    n.leftLampLens.setAttribute('opacity', lampPulse);
    n.rightLampLens.setAttribute('opacity', lampPulse);

    const curtainSway = (Math.sin(t * 0.65) * 1.6).toFixed(2);
    n.leftCurtain.setAttribute('transform', 'translate(' + curtainSway + ',0)');
    n.rightCurtain.setAttribute('transform', 'translate(' + (-curtainSway) + ',0)');
  },

  dispose() {},
});

JSON