JavaScript
FILE: scene.svg.js
const ART = `
<svg id="stencil-repeat-svg" viewBox="0 236 1920 628" width="1920" height="628" xmlns="http://www.w3.org/2000/svg">
  <defs>
    <!-- Fixed printed motifs -->
    <polygon id="stencil-repeat-fixed-star"
      points="0,-29 7.4,-10.2 27.6,-9 12,3.9 17,23.5 0,12.6 -17,23.5 -12,3.9 -27.6,-9 -7.4,-10.2"
      fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="3.5" stroke-linejoin="round"/>
    <g id="stencil-repeat-fixed-circle">
      <circle cx="0" cy="0" r="24" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="3.5"/>
      <circle cx="0" cy="0" r="10" fill="var(--sk-blue-mid)" stroke="none"/>
    </g>

    <!-- Stencil outline geometries -->
    <polygon id="stencil-repeat-outline-star"
      points="0,-32 8.2,-11.3 30.4,-9.9 13.3,4.3 18.8,25.9 0,14 -18.8,25.9 -13.3,4.3 -30.4,-9.9 -8.2,-11.3"/>
    <circle id="stencil-repeat-outline-circle" cx="0" cy="0" r="27"/>

    <!-- Mini motifs for hanging drying-rack prints -->
    <polygon id="stencil-repeat-mini-star"
      points="0,-7 1.8,-2.5 6.6,-2.2 2.9,0.9 4.1,5.6 0,3 -4.1,5.6 -2.9,0.9 -6.6,-2.2 -1.8,-2.5"
      fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="1.4" stroke-linejoin="round"/>
    <circle id="stencil-repeat-mini-circle" cx="0" cy="0" r="5.5"
      fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="1.4"/>

    <!-- Reusable flanged rail wheel -->
    <g id="stencil-repeat-wheel-unit">
      <circle cx="0" cy="0" r="14" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="3.5"/>
      <circle cx="0" cy="0" r="9.5" fill="var(--sk-card)" stroke="var(--sk-blue-line)" stroke-width="2"/>
      <line x1="-9" y1="0" x2="9" y2="0" stroke="var(--sk-navy)" stroke-width="2.2" stroke-linecap="round"/>
      <line x1="0" y1="-9" x2="0" y2="9" stroke="var(--sk-navy)" stroke-width="2.2" stroke-linecap="round"/>
      <circle cx="0" cy="0" r="3.2" fill="var(--sk-navy)"/>
    </g>

    <!-- Reusable rail mounting bracket -->
    <g id="stencil-repeat-rail-bracket">
      <rect x="-10" y="-9" width="20" height="18" rx="3" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="2.5"/>
      <circle cx="0" cy="0" r="2.6" fill="var(--sk-navy)"/>
    </g>

    <!-- Clip path for gauge fill -->
    <clipPath id="stencil-repeat-gauge-clip">
      <rect x="614" y="791" width="612" height="14" rx="7"/>
    </clipPath>
  </defs>

  <!-- 1. Calm Workshop Wall Backdrop -->
  <g id="stencil-repeat-wall-backdrop">
    <line x1="0" y1="492" x2="1920" y2="492" stroke="var(--sk-pale-border)" stroke-width="2.5"/>
    <line x1="0" y1="498" x2="1920" y2="498" stroke="var(--sk-pale-strong)" stroke-width="6"/>
    <!-- Subtle vertical wall paneling lines outside text zones -->
    <line x1="348" y1="380" x2="348" y2="492" stroke="var(--sk-pale-border)" stroke-width="2" stroke-dasharray="6 8"/>
    <line x1="590" y1="420" x2="590" y2="492" stroke="var(--sk-pale-border)" stroke-width="2" stroke-dasharray="6 8"/>
    <line x1="980" y1="390" x2="980" y2="492" stroke="var(--sk-pale-border)" stroke-width="2" stroke-dasharray="6 8"/>
    <line x1="1560" y1="448" x2="1560" y2="492" stroke="var(--sk-pale-border)" stroke-width="2" stroke-dasharray="6 8"/>
  </g>

  <!-- 2. Drying Rack with Hanging Prints (Left back bench, below p1) -->
  <g id="stencil-repeat-drying-rack">
    <!-- Rack frame posts & feet -->
    <rect x="34" y="497" width="34" height="8" rx="3" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="2.5"/>
    <rect x="292" y="497" width="34" height="8" rx="3" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="2.5"/>
    <rect x="46" y="388" width="10" height="110" rx="4" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="3"/>
    <rect x="304" y="388" width="10" height="110" rx="4" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="3"/>
    <!-- Diagonal corner braces -->
    <line x1="56" y1="418" x2="78" y2="398" stroke="var(--sk-navy)" stroke-width="3" stroke-linecap="round"/>
    <line x1="304" y1="418" x2="282" y2="398" stroke="var(--sk-navy)" stroke-width="3" stroke-linecap="round"/>
    <!-- Horizontal drying rod -->
    <rect x="28" y="390" width="304" height="10" rx="5" fill="var(--sk-blue-line)" stroke="var(--sk-navy)" stroke-width="3"/>
    <circle cx="51" cy="395" r="2.8" fill="var(--sk-card)"/>
    <circle cx="309" cy="395" r="2.8" fill="var(--sk-card)"/>

    <!-- Hanging Print 0 -->
    <g id="stencil-repeat-dry-print-0" transform="translate(88, 400)">
      <rect x="-5" y="-6" width="10" height="16" rx="2" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="2"/>
      <line x1="-4" y1="2" x2="4" y2="2" stroke="var(--sk-navy)" stroke-width="2"/>
      <rect x="-24" y="8" width="48" height="72" rx="3" fill="var(--sk-card)" stroke="var(--sk-blue-line)" stroke-width="2.5"/>
      <rect x="-24" y="68" width="48" height="12" rx="2" fill="var(--sk-pale)"/>
      <use href="#stencil-repeat-mini-star" x="0" y="25"/>
      <use href="#stencil-repeat-mini-circle" x="0" y="45"/>
      <use href="#stencil-repeat-mini-star" x="0" y="65"/>
    </g>

    <!-- Hanging Print 1 -->
    <g id="stencil-repeat-dry-print-1" transform="translate(148, 400)">
      <rect x="-5" y="-6" width="10" height="16" rx="2" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="2"/>
      <line x1="-4" y1="2" x2="4" y2="2" stroke="var(--sk-navy)" stroke-width="2"/>
      <rect x="-24" y="8" width="48" height="72" rx="3" fill="var(--sk-card)" stroke="var(--sk-blue-line)" stroke-width="2.5"/>
      <rect x="-24" y="68" width="48" height="12" rx="2" fill="var(--sk-pale)"/>
      <use href="#stencil-repeat-mini-circle" x="0" y="25"/>
      <use href="#stencil-repeat-mini-star" x="0" y="45"/>
      <use href="#stencil-repeat-mini-circle" x="0" y="65"/>
    </g>

    <!-- Hanging Print 2 -->
    <g id="stencil-repeat-dry-print-2" transform="translate(208, 400)">
      <rect x="-5" y="-6" width="10" height="16" rx="2" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="2"/>
      <line x1="-4" y1="2" x2="4" y2="2" stroke="var(--sk-navy)" stroke-width="2"/>
      <rect x="-24" y="8" width="48" height="72" rx="3" fill="var(--sk-card)" stroke="var(--sk-blue-line)" stroke-width="2.5"/>
      <rect x="-24" y="68" width="48" height="12" rx="2" fill="var(--sk-pale)"/>
      <use href="#stencil-repeat-mini-star" x="0" y="25"/>
      <use href="#stencil-repeat-mini-circle" x="0" y="45"/>
      <use href="#stencil-repeat-mini-star" x="0" y="65"/>
    </g>

    <!-- Hanging Print 3 -->
    <g id="stencil-repeat-dry-print-3" transform="translate(268, 400)">
      <rect x="-5" y="-6" width="10" height="16" rx="2" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="2"/>
      <line x1="-4" y1="2" x2="4" y2="2" stroke="var(--sk-navy)" stroke-width="2"/>
      <rect x="-24" y="8" width="48" height="72" rx="3" fill="var(--sk-card)" stroke="var(--sk-blue-line)" stroke-width="2.5"/>
      <rect x="-24" y="68" width="48" height="12" rx="2" fill="var(--sk-pale)"/>
      <use href="#stencil-repeat-mini-circle" x="0" y="25"/>
      <use href="#stencil-repeat-mini-star" x="0" y="45"/>
      <use href="#stencil-repeat-mini-circle" x="0" y="65"/>
    </g>
  </g>

  <!-- 3. Screen-Printing Paint Pots on Metal Tray (Left-center back bench) -->
  <g id="stencil-repeat-paint-pots">
    <!-- Metal drip tray -->
    <path d="M362 496 L574 496 L568 506 L368 506 Z" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="3" stroke-linejoin="round"/>

    <!-- Pot 1: Tall closed navy ink jar -->
    <g id="stencil-repeat-pot-1">
      <rect x="378" y="432" width="54" height="64" rx="5" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="3.5"/>
      <rect x="414" y="434" width="16" height="60" rx="2" fill="var(--sk-pale)"/>
      <rect x="380" y="450" width="50" height="28" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="2"/>
      <use href="#stencil-repeat-mini-star" x="405" y="464"/>
      <!-- Ribbed screw lid -->
      <rect x="374" y="418" width="62" height="14" rx="4" fill="var(--sk-blue-deep)" stroke="var(--sk-navy)" stroke-width="3"/>
      <line x1="386" y1="420" x2="386" y2="430" stroke="var(--sk-pale-border)" stroke-width="2"/>
      <line x1="398" y1="420" x2="398" y2="430" stroke="var(--sk-pale-border)" stroke-width="2"/>
      <line x1="410" y1="420" x2="410" y2="430" stroke="var(--sk-pale-border)" stroke-width="2"/>
      <line x1="422" y1="420" x2="422" y2="430" stroke="var(--sk-pale-border)" stroke-width="2"/>
    </g>

    <!-- Pot 2: Open ink tub with wooden stir stick & live meniscus -->
    <g id="stencil-repeat-pot-2">
      <!-- Stir stick behind front rim -->
      <g id="stencil-repeat-stir-stick" transform="translate(476, 444)">
        <rect x="-4" y="-34" width="8" height="44" rx="3" transform="rotate(18)" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="2.5"/>
        <rect x="-3" y="-6" width="6" height="16" rx="2" transform="rotate(18)" fill="var(--sk-blue-mid)"/>
      </g>
      <rect x="444" y="446" width="58" height="50" rx="5" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="3.5"/>
      <rect x="484" y="448" width="16" height="46" rx="2" fill="var(--sk-pale)"/>
      <rect x="446" y="464" width="54" height="18" fill="var(--sk-pale-strong)" stroke="var(--sk-blue-line)" stroke-width="2"/>
      <use href="#stencil-repeat-mini-circle" x="473" y="473"/>
      <!-- Open ink rim -->
      <rect x="440" y="441" width="66" height="9" rx="4" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="3"/>
      <line id="stencil-repeat-ink-ripple" x1="454" y1="445" x2="486" y2="445" stroke="var(--sk-pale)" stroke-width="2.2" stroke-linecap="round"/>
    </g>

    <!-- Pot 3: Small closed medium-blue ink jar -->
    <g id="stencil-repeat-pot-3">
      <rect x="514" y="454" width="46" height="42" rx="5" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="3.5"/>
      <rect x="544" y="456" width="14" height="38" rx="2" fill="var(--sk-pale)"/>
      <rect x="516" y="467" width="42" height="16" fill="var(--sk-blue-line)" stroke="var(--sk-navy)" stroke-width="2"/>
      <rect x="510" y="443" width="54" height="11" rx="3" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="3"/>
      <line x1="522" y1="445" x2="522" y2="452" stroke="var(--sk-pale-border)" stroke-width="2"/>
      <line x1="537" y1="445" x2="537" y2="452" stroke="var(--sk-pale-border)" stroke-width="2"/>
      <line x1="552" y1="445" x2="552" y2="452" stroke="var(--sk-pale-border)" stroke-width="2"/>
    </g>
  </g>

  <!-- 4. Squeegee Resting on Cradle Station (Far right back bench, below Remember) -->
  <g id="stencil-repeat-squeegee-station">
    <!-- Drip tray -->
    <path d="M1612 496 L1876 496 L1868 506 L1620 506 Z" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="3" stroke-linejoin="round"/>
    <!-- Left and right cradle brackets -->
    <path d="M1652 496 L1652 478 L1668 478 L1668 496 Z" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="2.5"/>
    <path d="M1820 496 L1820 478 L1836 478 L1836 496 Z" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="2.5"/>
    <!-- Rubber squeegee blade -->
    <polygon points="1634,484 1854,484 1848,494 1640,494" fill="var(--sk-blue-deep)" stroke="var(--sk-navy)" stroke-width="2.8" stroke-linejoin="round"/>
    <!-- Metal clamp bar with rivets -->
    <rect x="1630" y="472" width="228" height="13" rx="3" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="3"/>
    <circle cx="1652" cy="478.5" r="2.5" fill="var(--sk-navy)"/>
    <circle cx="1698" cy="478.5" r="2.5" fill="var(--sk-navy)"/>
    <circle cx="1744" cy="478.5" r="2.5" fill="var(--sk-navy)"/>
    <circle cx="1790" cy="478.5" r="2.5" fill="var(--sk-navy)"/>
    <circle cx="1836" cy="478.5" r="2.5" fill="var(--sk-navy)"/>
    <!-- Ergonomic wooden/composite handle -->
    <path d="M1638 472 L1646 454 C1648 450 1656 448 1666 448 L1822 448 C1832 448 1840 450 1842 454 L1850 472 Z"
      fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="3.5" stroke-linejoin="round"/>
    <line x1="1660" y1="458" x2="1828" y2="458" stroke="var(--sk-pale-border)" stroke-width="2.5" stroke-linecap="round"/>
    <!-- Small spare spatula beside squeegee -->
    <rect x="1576" y="482" width="24" height="14" rx="3" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2.5"/>
    <rect x="1583" y="464" width="10" height="20" rx="4" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="2.5"/>
  </g>

  <!-- 5. Heavy Workshop Table Legs & Ground Shadows -->
  <g id="stencil-repeat-table-legs">
    <!-- Soft flat ground shadows -->
    <ellipse cx="106" cy="856" rx="64" ry="7" fill="var(--sk-pale-strong)"/>
    <ellipse cx="1814" cy="856" rx="64" ry="7" fill="var(--sk-pale-strong)"/>
    <!-- Lower horizontal stretcher beam behind gauge -->
    <rect x="128" y="806" width="1664" height="14" fill="var(--sk-pale)" stroke="var(--sk-pale-border)" stroke-width="2.5"/>
    <!-- Left leg assembly -->
    <rect x="78" y="766" width="44" height="90" rx="4" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="4"/>
    <rect x="108" y="768" width="12" height="86" fill="var(--sk-pale-border)"/>
    <rect x="68" y="846" width="64" height="12" rx="4" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="3.5"/>
    <!-- Left gusset bracket -->
    <polygon points="122,768 158,768 122,800" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="3" stroke-linejoin="round"/>
    <circle cx="131" cy="777" r="2.8" fill="var(--sk-navy)"/>
    <!-- Right leg assembly -->
    <rect x="1798" y="766" width="44" height="90" rx="4" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="4"/>
    <rect x="1828" y="768" width="12" height="86" fill="var(--sk-pale-border)"/>
    <rect x="1788" y="846" width="64" height="12" rx="4" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="3.5"/>
    <!-- Right gusset bracket -->
    <polygon points="1798,768 1762,768 1798,800" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="3" stroke-linejoin="round"/>
    <circle cx="1789" cy="777" r="2.8" fill="var(--sk-navy)"/>
  </g>

  <!-- 6. Long Printing Table (Edge to Edge) -->
  <g id="stencil-repeat-table-body">
    <!-- Back lip -->
    <rect x="-4" y="505" width="1928" height="13" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="4"/>
    <!-- Main flat tabletop work surface -->
    <rect x="-4" y="518" width="1928" height="214" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="4"/>
    <!-- Subtle bench seam lines -->
    <line x1="0" y1="564" x2="1920" y2="564" stroke="var(--sk-pale-border)" stroke-width="1.8"/>
    <line x1="0" y1="692" x2="1920" y2="692" stroke="var(--sk-pale-border)" stroke-width="1.8"/>
    <!-- Front steel apron edge -->
    <rect x="-4" y="732" width="1928" height="36" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="4"/>
    <line x1="0" y1="744" x2="1920" y2="744" stroke="var(--sk-pale-border)" stroke-width="2"/>
    <!-- Apron structural bolts -->
    <circle cx="100" cy="754" r="3.5" fill="var(--sk-navy)"/>
    <circle cx="320" cy="754" r="3.5" fill="var(--sk-navy)"/>
    <circle cx="540" cy="754" r="3.5" fill="var(--sk-navy)"/>
    <circle cx="1380" cy="754" r="3.5" fill="var(--sk-navy)"/>
    <circle cx="1600" cy="754" r="3.5" fill="var(--sk-navy)"/>
    <circle cx="1820" cy="754" r="3.5" fill="var(--sk-navy)"/>
  </g>

  <!-- 7. Two Parallel Steel Guide Rails -->
  <g id="stencil-repeat-rails">
    <!-- Upper rail brackets -->
    <use href="#stencil-repeat-rail-bracket" x="90" y="538"/>
    <use href="#stencil-repeat-rail-bracket" x="450" y="538"/>
    <use href="#stencil-repeat-rail-bracket" x="810" y="538"/>
    <use href="#stencil-repeat-rail-bracket" x="1170" y="538"/>
    <use href="#stencil-repeat-rail-bracket" x="1530" y="538"/>
    <use href="#stencil-repeat-rail-bracket" x="1830" y="538"/>
    <!-- Upper steel rail bar -->
    <rect x="-4" y="532" width="1928" height="12" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="3.5"/>
    <line x1="0" y1="538" x2="1920" y2="538" stroke="var(--sk-blue-line)" stroke-width="2"/>

    <!-- Lower rail brackets -->
    <use href="#stencil-repeat-rail-bracket" x="90" y="718"/>
    <use href="#stencil-repeat-rail-bracket" x="450" y="718"/>
    <use href="#stencil-repeat-rail-bracket" x="810" y="718"/>
    <use href="#stencil-repeat-rail-bracket" x="1170" y="718"/>
    <use href="#stencil-repeat-rail-bracket" x="1530" y="718"/>
    <use href="#stencil-repeat-rail-bracket" x="1830" y="718"/>
    <!-- Lower steel rail bar -->
    <rect x="-4" y="712" width="1928" height="12" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="3.5"/>
    <line x1="0" y1="718" x2="1920" y2="718" stroke="var(--sk-blue-line)" stroke-width="2"/>

    <!-- Rubber rail end stops -->
    <rect x="28" y="528" width="14" height="20" rx="3" fill="var(--sk-blue-deep)" stroke="var(--sk-navy)" stroke-width="3"/>
    <rect x="28" y="708" width="14" height="20" rx="3" fill="var(--sk-blue-deep)" stroke="var(--sk-navy)" stroke-width="3"/>
    <rect x="1878" y="528" width="14" height="20" rx="3" fill="var(--sk-blue-deep)" stroke="var(--sk-navy)" stroke-width="3"/>
    <rect x="1878" y="708" width="14" height="20" rx="3" fill="var(--sk-blue-deep)" stroke="var(--sk-navy)" stroke-width="3"/>
  </g>

  <!-- 8. Fixed Paper Strip with Alternating Printed Stars & Circles -->
  <g id="stencil-repeat-fixed-strip">
    <!-- Flat paper sheet lying on bench -->
    <rect x="134" y="578" width="948" height="100" rx="4" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="3.5"/>
    <!-- Subtle inner border / registration edge -->
    <line x1="150" y1="588" x2="1066" y2="588" stroke="var(--sk-pale-border)" stroke-width="1.8"/>
    <line x1="150" y1="668" x2="1066" y2="668" stroke="var(--sk-pale-border)" stroke-width="1.8"/>
    <!-- Hold-down metal clamps fixing paper to bench -->
    <rect x="122" y="586" width="24" height="16" rx="3" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="2.8"/>
    <circle cx="131" cy="594" r="2.6" fill="var(--sk-card)"/>
    <rect x="122" y="654" width="24" height="16" rx="3" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="2.8"/>
    <circle cx="131" cy="662" r="2.6" fill="var(--sk-card)"/>
    <rect x="1070" y="586" width="24" height="16" rx="3" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="2.8"/>
    <circle cx="1085" cy="594" r="2.6" fill="var(--sk-card)"/>
    <rect x="1070" y="654" width="24" height="16" rx="3" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="2.8"/>
    <circle cx="1085" cy="662" r="2.6" fill="var(--sk-card)"/>

    <!-- 9 Fixed Printed Motifs (spacing S = 100 px, x = 220..1020, y = 628) -->
    <g id="stencil-repeat-fixed-motifs">
      <use href="#stencil-repeat-fixed-star" x="220" y="628"/>
      <use href="#stencil-repeat-fixed-circle" x="320" y="628"/>
      <use href="#stencil-repeat-fixed-star" x="420" y="628"/>
      <use href="#stencil-repeat-fixed-circle" x="520" y="628"/>
      <use href="#stencil-repeat-fixed-star" x="620" y="628"/>
      <use href="#stencil-repeat-fixed-circle" x="720" y="628"/>
      <use href="#stencil-repeat-fixed-star" x="820" y="628"/>
      <use href="#stencil-repeat-fixed-circle" x="920" y="628"/>
      <use href="#stencil-repeat-fixed-star" x="1020" y="628"/>
    </g>
  </g>

  <!-- 9. Spacing Gauge Under Table Edge (No Numbers!) -->
  <g id="stencil-repeat-spacing-gauge">
    <!-- Gauge mounting brackets -->
    <rect x="576" y="768" width="16" height="16" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="2.8"/>
    <rect x="1248" y="768" width="16" height="16" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="2.8"/>
    <!-- Main machined gauge housing -->
    <rect x="568" y="780" width="704" height="52" rx="10" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="3.5"/>
    <circle cx="582" cy="806" r="3" fill="var(--sk-navy)"/>
    <circle cx="1258" cy="806" r="3" fill="var(--sk-navy)"/>
    <!-- Recessed track slot -->
    <rect x="614" y="791" width="612" height="14" rx="7" fill="var(--sk-pale)" stroke="var(--sk-blue-line)" stroke-width="2.5"/>
    <!-- Active travelled ribbon inside track -->
    <g clip-path="url(#stencil-repeat-gauge-clip)">
      <rect id="stencil-repeat-gauge-fill" x="614" y="791" width="6" height="14" fill="var(--sk-blue-mid)"/>
    </g>

    <!-- Notches 0 to 6 (x = 620 + i*100; notches 3..6 hidden until Step 2!) -->
    <g id="stencil-repeat-gauge-notches">
      <!-- Notch 0 (origin) -->
      <g id="stencil-repeat-notch-0" transform="translate(620, 805)">
        <line x1="0" y1="-16" x2="0" y2="16" stroke="var(--sk-navy)" stroke-width="3.5" stroke-linecap="round"/>
        <circle cx="0" cy="18" r="4" fill="var(--sk-navy)"/>
      </g>
      <!-- Notch 1 (odd - mismatch) -->
      <g id="stencil-repeat-notch-1" transform="translate(720, 805)">
        <line class="notch-tick" x1="0" y1="-8" x2="0" y2="12" stroke="var(--sk-blue-line)" stroke-width="3" stroke-linecap="round"/>
      </g>
      <!-- Notch 2 (even - 1st repeat alignment) -->
      <g id="stencil-repeat-notch-2" transform="translate(820, 805)">
        <line class="notch-tick" x1="0" y1="-16" x2="0" y2="15" stroke="var(--sk-navy)" stroke-width="3.5" stroke-linecap="round"/>
        <polygon class="notch-gem" points="0,12 6,18 0,24 -6,18" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="2.2" stroke-linejoin="round"/>
      </g>
      <!-- Notch 3 (Step 2 only, odd) -->
      <g id="stencil-repeat-notch-3" transform="translate(920, 805)" opacity="0">
        <line class="notch-tick" x1="0" y1="-8" x2="0" y2="12" stroke="var(--sk-blue-line)" stroke-width="3" stroke-linecap="round"/>
      </g>
      <!-- Notch 4 (Step 2 only, even - 2nd repeat) -->
      <g id="stencil-repeat-notch-4" transform="translate(1020, 805)" opacity="0">
        <line class="notch-tick" x1="0" y1="-16" x2="0" y2="15" stroke="var(--sk-navy)" stroke-width="3.5" stroke-linecap="round"/>
        <polygon class="notch-gem" points="0,12 6,18 0,24 -6,18" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="2.2" stroke-linejoin="round"/>
      </g>
      <!-- Notch 5 (Step 2 only, odd) -->
      <g id="stencil-repeat-notch-5" transform="translate(1120, 805)" opacity="0">
        <line class="notch-tick" x1="0" y1="-8" x2="0" y2="12" stroke="var(--sk-blue-line)" stroke-width="3" stroke-linecap="round"/>
      </g>
      <!-- Notch 6 (Step 2 only, even - 3rd repeat) -->
      <g id="stencil-repeat-notch-6" transform="translate(1220, 805)" opacity="0">
        <line class="notch-tick" x1="0" y1="-16" x2="0" y2="15" stroke="var(--sk-navy)" stroke-width="3.5" stroke-linecap="round"/>
        <polygon class="notch-gem" points="0,12 6,18 0,24 -6,18" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="2.2" stroke-linejoin="round"/>
      </g>
    </g>

    <!-- Sliding Vernier Pointer Carriage (moves with stencil dx) -->
    <g id="stencil-repeat-gauge-pointer" transform="translate(0, 0)">
      <!-- Vertical mechanical link bar from stencil frame down to gauge -->
      <rect x="615" y="712" width="10" height="72" rx="3" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="3"/>
      <circle cx="620" cy="750" r="2.6" fill="var(--sk-navy)"/>
      <!-- Pointer indicator head -->
      <polygon id="stencil-repeat-pointer-head" points="620,796 609,779 631,779" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="3" stroke-linejoin="round"/>
    </g>
  </g>

  <!-- 10. Hero Moving Stencil Assembly (Steel Frame, Wheels, Transparent Film, Outlines, Hand) -->
  <g id="stencil-repeat-moving-assembly" transform="translate(0, 0)">
    <!-- 4 Flanged Steel Wheels & Fork Brackets -->
    <g id="stencil-repeat-wheels">
      <!-- Top-left wheel -->
      <g id="stencil-repeat-wheel-tl" transform="translate(232, 538)">
        <use href="#stencil-repeat-wheel-unit"/>
      </g>
      <rect x="225" y="538" width="14" height="14" rx="2" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="2.5"/>
      <!-- Top-right wheel -->
      <g id="stencil-repeat-wheel-tr" transform="translate(1008, 538)">
        <use href="#stencil-repeat-wheel-unit"/>
      </g>
      <rect x="1001" y="538" width="14" height="14" rx="2" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="2.5"/>
      <!-- Bottom-left wheel -->
      <g id="stencil-repeat-wheel-bl" transform="translate(232, 718)">
        <use href="#stencil-repeat-wheel-unit"/>
      </g>
      <rect x="225" y="704" width="14" height="14" rx="2" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="2.5"/>
      <!-- Bottom-right wheel -->
      <g id="stencil-repeat-wheel-br" transform="translate(1008, 718)">
        <use href="#stencil-repeat-wheel-unit"/>
      </g>
      <rect x="1001" y="704" width="14" height="14" rx="2" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="2.5"/>
    </g>

    <!-- Transparent Stencil Film -->
    <g id="stencil-repeat-film-sheet">
      <rect x="166" y="564" width="908" height="128" fill="var(--sk-card)" fill-opacity="0.34" stroke="var(--sk-blue-line)" stroke-width="2"/>
      <!-- Subtle film corner registration ticks -->
      <path d="M178 584 L178 574 L188 574 M1062 584 L1062 574 L1052 574 M178 672 L178 682 L188 682 M1062 672 L1062 682 L1052 682"
        fill="none" stroke="var(--sk-blue-line)" stroke-width="2" stroke-linecap="round"/>
    </g>

    <!-- 9 Transparent Stencil Motifs (Outlines + Flat Amber Alignment Halos) -->
    <g id="stencil-repeat-stencil-motifs">
      <!-- Motif 0: Star -->
      <g id="stencil-repeat-sm-0" transform="translate(220, 628)">
        <use class="sm-halo" href="#stencil-repeat-outline-star" fill="none" stroke="var(--sk-accent-soft)" stroke-width="14" stroke-linejoin="round" opacity="0"/>
        <use class="sm-stroke" href="#stencil-repeat-outline-star" fill="none" stroke="var(--sk-navy)" stroke-width="4.8" stroke-linejoin="round"/>
      </g>
      <!-- Motif 1: Circle -->
      <g id="stencil-repeat-sm-1" transform="translate(320, 628)">
        <use class="sm-halo" href="#stencil-repeat-outline-circle" fill="none" stroke="var(--sk-accent-soft)" stroke-width="14" opacity="0"/>
        <use class="sm-stroke" href="#stencil-repeat-outline-circle" fill="none" stroke="var(--sk-navy)" stroke-width="4.8"/>
      </g>
      <!-- Motif 2: Star -->
      <g id="stencil-repeat-sm-2" transform="translate(420, 628)">
        <use class="sm-halo" href="#stencil-repeat-outline-star" fill="none" stroke="var(--sk-accent-soft)" stroke-width="14" stroke-linejoin="round" opacity="0"/>
        <use class="sm-stroke" href="#stencil-repeat-outline-star" fill="none" stroke="var(--sk-navy)" stroke-width="4.8" stroke-linejoin="round"/>
      </g>
      <!-- Motif 3: Circle -->
      <g id="stencil-repeat-sm-3" transform="translate(520, 628)">
        <use class="sm-halo" href="#stencil-repeat-outline-circle" fill="none" stroke="var(--sk-accent-soft)" stroke-width="14" opacity="0"/>
        <use class="sm-stroke" href="#stencil-repeat-outline-circle" fill="none" stroke="var(--sk-navy)" stroke-width="4.8"/>
      </g>
      <!-- Motif 4: Star -->
      <g id="stencil-repeat-sm-4" transform="translate(620, 628)">
        <use class="sm-halo" href="#stencil-repeat-outline-star" fill="none" stroke="var(--sk-accent-soft)" stroke-width="14" stroke-linejoin="round" opacity="0"/>
        <use class="sm-stroke" href="#stencil-repeat-outline-star" fill="none" stroke="var(--sk-navy)" stroke-width="4.8" stroke-linejoin="round"/>
      </g>
      <!-- Motif 5: Circle -->
      <g id="stencil-repeat-sm-5" transform="translate(720, 628)">
        <use class="sm-halo" href="#stencil-repeat-outline-circle" fill="none" stroke="var(--sk-accent-soft)" stroke-width="14" opacity="0"/>
        <use class="sm-stroke" href="#stencil-repeat-outline-circle" fill="none" stroke="var(--sk-navy)" stroke-width="4.8"/>
      </g>
      <!-- Motif 6: Star -->
      <g id="stencil-repeat-sm-6" transform="translate(820, 628)">
        <use class="sm-halo" href="#stencil-repeat-outline-star" fill="none" stroke="var(--sk-accent-soft)" stroke-width="14" stroke-linejoin="round" opacity="0"/>
        <use class="sm-stroke" href="#stencil-repeat-outline-star" fill="none" stroke="var(--sk-navy)" stroke-width="4.8" stroke-linejoin="round"/>
      </g>
      <!-- Motif 7: Circle -->
      <g id="stencil-repeat-sm-7" transform="translate(920, 628)">
        <use class="sm-halo" href="#stencil-repeat-outline-circle" fill="none" stroke="var(--sk-accent-soft)" stroke-width="14" opacity="0"/>
        <use class="sm-stroke" href="#stencil-repeat-outline-circle" fill="none" stroke="var(--sk-navy)" stroke-width="4.8"/>
      </g>
      <!-- Motif 8: Star -->
      <g id="stencil-repeat-sm-8" transform="translate(1020, 628)">
        <use class="sm-halo" href="#stencil-repeat-outline-star" fill="none" stroke="var(--sk-accent-soft)" stroke-width="14" stroke-linejoin="round" opacity="0"/>
        <use class="sm-stroke" href="#stencil-repeat-outline-star" fill="none" stroke="var(--sk-navy)" stroke-width="4.8" stroke-linejoin="round"/>
      </g>
    </g>

    <!-- Steel Frame with Handles, Corner Gussets & Film Clips -->
    <g id="stencil-repeat-steel-frame">
      <!-- Left & right steel push handles -->
      <path d="M150 594 L126 594 C120 594 118 598 118 604 L118 652 C118 658 120 662 126 662 L150 662"
        fill="none" stroke="var(--sk-navy)" stroke-width="11" stroke-linecap="round" stroke-linejoin="round"/>
      <path d="M150 594 L126 594 C120 594 118 598 118 604 L118 652 C118 658 120 662 126 662 L150 662"
        fill="none" stroke="var(--sk-pale-strong)" stroke-width="4.5" stroke-linecap="round" stroke-linejoin="round"/>
      <path d="M1090 594 L1114 594 C1120 594 1122 598 1122 604 L1122 652 C1122 658 1120 662 1114 662 L1090 662"
        fill="none" stroke="var(--sk-navy)" stroke-width="11" stroke-linecap="round" stroke-linejoin="round"/>
      <path d="M1090 594 L1114 594 C1120 594 1122 598 1122 604 L1122 652 C1122 658 1120 662 1114 662 L1090 662"
        fill="none" stroke="var(--sk-pale-strong)" stroke-width="4.5" stroke-linecap="round" stroke-linejoin="round"/>

      <!-- Outer steel frame hollow perimeter -->
      <path d="M148 546 L1092 546 L1092 710 L148 710 Z M166 564 L166 692 L1074 692 L1074 564 Z"
        fill="var(--sk-pale-strong)" fill-rule="evenodd" stroke="var(--sk-navy)" stroke-width="4" stroke-linejoin="round"/>
      <!-- Inner highlight bevel line on frame -->
      <rect x="155" y="553" width="930" height="150" fill="none" stroke="var(--sk-card)" stroke-width="2"/>

      <!-- 4 Bolted corner gusset plates -->
      <rect x="148" y="546" width="24" height="24" rx="2" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="2.5"/>
      <circle cx="157" cy="555" r="2.4" fill="var(--sk-card)"/>
      <rect x="1068" y="546" width="24" height="24" rx="2" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="2.5"/>
      <circle cx="1083" cy="555" r="2.4" fill="var(--sk-card)"/>
      <rect x="148" y="686" width="24" height="24" rx="2" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="2.5"/>
      <circle cx="157" cy="701" r="2.4" fill="var(--sk-card)"/>
      <rect x="1068" y="686" width="24" height="24" rx="2" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="2.5"/>
      <circle cx="1083" cy="701" r="2.4" fill="var(--sk-card)"/>

      <!-- 6 Spring-steel film tension clips -->
      <rect x="364" y="554" width="22" height="16" rx="3" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="2.5"/>
      <rect x="609" y="554" width="22" height="16" rx="3" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="2.5"/>
      <rect x="854" y="554" width="22" height="16" rx="3" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="2.5"/>
      <rect x="364" y="686" width="22" height="16" rx="3" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="2.5"/>
      <rect x="609" y="686" width="22" height="16" rx="3" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="2.5"/>
      <rect x="854" y="686" width="22" height="16" rx="3" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="2.5"/>
    </g>

    <!-- Printmaker's Hand Gripping the Right Frame Handle -->
    <g id="stencil-repeat-hand-group" transform="translate(1118, 628)">
      <!-- Rolled workshop shirt sleeve & cuff -->
      <path d="M40 -10 L76 -4 C80 4 80 26 74 34 L36 28 Z"
        fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="3.5" stroke-linejoin="round"/>
      <path d="M36 -11 L48 -9 L44 30 L32 28 Z"
        fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="3" stroke-linejoin="round"/>
      <circle cx="41" cy="18" r="2.2" fill="var(--sk-navy)"/>
      <!-- Wrist & back of hand -->
      <path d="M34 -6 C22 -14 10 -16 0 -14 C-6 -12 -10 -4 -10 6 C-10 18 -4 26 8 27 C18 28 26 24 33 22 Z"
        fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="3.5" stroke-linejoin="round"/>
      <!-- Curled fingers gripping handle bar -->
      <rect x="-12" y="-12" width="18" height="10" rx="5" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="3"/>
      <rect x="-13" y="-2" width="19" height="10" rx="5" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="3"/>
      <rect x="-12" y="8" width="18" height="10" rx="5" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="3"/>
      <rect x="-9" y="18" width="15" height="9" rx="4.5" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="3"/>
      <!-- Thumb resting on upper grip -->
      <path d="M6 -14 C0 -24 -10 -22 -10 -14 C-10 -9 -2 -8 6 -10 Z"
        fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="3" stroke-linejoin="round"/>
    </g>
  </g>

  <!-- 11. Labels (Allowed: Fixed strip, Moving stencil; >= 40 px on white plates) -->
  <g id="stencil-repeat-labels">
    <!-- Fixed strip label (bottom-left, clear of gauge & moving parts) -->
    <g id="stencil-repeat-label-fixed">
      <polyline points="200,778 200,746 138,746 138,676" fill="none" stroke="var(--sk-navy)" stroke-width="2.8" stroke-linecap="round" stroke-linejoin="round"/>
      <circle cx="138" cy="676" r="4.5" fill="var(--sk-navy)"/>
      <rect x="140" y="778" width="260" height="56" rx="10" fill="var(--sk-card)" stroke="var(--sk-pale-border)" stroke-width="2.5"/>
      <text x="270" y="819" text-anchor="middle" font-family="inherit" font-size="40" font-weight="650" fill="var(--sk-navy)">Fixed strip</text>
    </g>

    <!-- Moving stencil label (above upper rail, clear of p1 & Remember) -->
    <g id="stencil-repeat-label-moving">
      <line x1="780" y1="498" x2="780" y2="546" stroke="var(--sk-navy)" stroke-width="2.8" stroke-linecap="round"/>
      <circle cx="780" cy="546" r="4.5" fill="var(--sk-navy)"/>
      <rect x="610" y="442" width="340" height="56" rx="10" fill="var(--sk-card)" stroke="var(--sk-pale-border)" stroke-width="2.5"/>
      <text x="780" y="483" text-anchor="middle" font-family="inherit" font-size="40" font-weight="650" fill="var(--sk-navy)">Moving stencil</text>
    </g>
  </g>
</svg>
`;

JavaScript
FILE: scene.js
Scene.register('stencil-repeat', {
  setup(api) {
    const root = api.slide;
    const q = (sel) => root.querySelector(sel);

    this.SPACING = 100;       // 100 px per motif spacing
    this.WHEEL_R = 14;        // wheel radius in px
    this.NUM_MOTIFS = 9;      // 9 alternating motifs (0..8)
    this.currentStep = 1;
    this.step2EntryU = 2;     // smooth hand-off spacing when entering step 2
    this.lastU = 0;

    // Hero moving assembly & wheels
    this.movingAssembly = q('#stencil-repeat-moving-assembly');
    this.wheels = [
      { el: q('#stencil-repeat-wheel-tl'), x: 232, y: 538 },
      { el: q('#stencil-repeat-wheel-tr'), x: 1008, y: 538 },
      { el: q('#stencil-repeat-wheel-bl'), x: 232, y: 718 },
      { el: q('#stencil-repeat-wheel-br'), x: 1008, y: 718 },
    ];
    this.handGroup = q('#stencil-repeat-hand-group');

    // Stencil motifs (outlines + flat amber halos)
    this.stencilMotifs = [];
    for (let i = 0; i < this.NUM_MOTIFS; i++) {
      const g = q('#stencil-repeat-sm-' + i);
      this.stencilMotifs.push({
        el: g,
        halo: g ? g.querySelector('.sm-halo') : null,
        stroke: g ? g.querySelector('.sm-stroke') : null,
        lastState: '',
      });
    }

    // Spacing gauge elements
    this.gaugePointer = q('#stencil-repeat-gauge-pointer');
    this.pointerHead = q('#stencil-repeat-pointer-head');
    this.gaugeFill = q('#stencil-repeat-gauge-fill');
    this.notches = [];
    for (let i = 0; i <= 6; i++) {
      const g = q('#stencil-repeat-notch-' + i);
      this.notches.push({
        el: g,
        tick: g ? g.querySelector('.notch-tick') : null,
        gem: g ? g.querySelector('.notch-gem') : null,
        lastVis: -1,
        lastLit: -1,
      });
    }

    // Quiet workshop motion: drying rack prints & ink ripple
    this.dryPrints = [
      { el: q('#stencil-repeat-dry-print-0'), x: 88, y: 400, amp: 2.6, freq: 1.15, phase: 0.0 },
      { el: q('#stencil-repeat-dry-print-1'), x: 148, y: 400, amp: 2.1, freq: 1.02, phase: 1.3 },
      { el: q('#stencil-repeat-dry-print-2'), x: 208, y: 400, amp: 2.8, freq: 1.24, phase: 2.5 },
      { el: q('#stencil-repeat-dry-print-3'), x: 268, y: 400, amp: 2.2, freq: 0.96, phase: 3.9 },
    ];
    this.inkRipple = q('#stencil-repeat-ink-ripple');
    this.stirStick = q('#stencil-repeat-stir-stick');

    this.lastPointerLit = -1;
  },

  // Smooth cubic ease-in-out
  easeInOut(s) {
    if (s <= 0) return 0;
    if (s >= 1) return 1;
    return s < 0.5 ? 4 * s * s * s : 1 - Math.pow(-2 * s + 2, 3) / 2;
  },

  // Evaluate a piecewise beat timeline: array of { dur, from, to }
  evalTimeline(tau, segments) {
    let acc = 0;
    for (let i = 0; i < segments.length; i++) {
      const seg = segments[i];
      if (tau <= acc + seg.dur || i === segments.length - 1) {
        const local = Math.max(0, Math.min(1, (tau - acc) / seg.dur));
        const u = seg.from + (seg.to - seg.from) * this.easeInOut(local);
        const moving = seg.from !== seg.to && local > 0.02 && local < 0.98;
        const vel = seg.from === seg.to ? 0 : (seg.to - seg.from) * 6 * local * (1 - local) / seg.dur;
        return { u, moving, vel };
      }
      acc += seg.dur;
    }
    return { u: 0, moving: false, vel: 0 };
  },

  // Compute stencil spacing u in [0, 6] as pure function of (step, t, stepStarted)
  computeMotion(step, t, stepStarted) {
    const tau = Math.max(0, t - stepStarted);

    if (step === 1) {
      // Step 1: 0 -> 1 (mismatch halt) -> 2 (alignment halt), then gentle reset loop
      const cycle = 8.4;
      const cTau = tau % cycle;
      const segs = [
        { dur: 0.45, from: 0, to: 0 }, // brief rest at origin
        { dur: 0.85, from: 0, to: 1 }, // beat 1: slide to mismatch
        { dur: 1.05, from: 1, to: 1 }, // halt at odd spacing (star over circle)
        { dur: 0.85, from: 1, to: 2 }, // beat 2: slide to 1st alignment
        { dur: 3.40, from: 2, to: 2 }, // generous halt at even alignment (amber)
        { dur: 1.30, from: 2, to: 0 }, // smooth return to origin
        { dur: 0.50, from: 0, to: 0 }, // settle before next cycle
      ];
      return this.evalTimeline(cTau, segs);
    }

    // Step 2: starts seamlessly from step2EntryU (normally 2), marches 2->3->4->5->6,
    // then loops cleanly 0->1->2->3->4->5->6 forever.
    const startU = this.step2EntryU;
    const introSegs = [
      { dur: 0.40, from: startU, to: 2 }, // settle/blend onto spacing 2
      { dur: 0.85, from: 2, to: 3 },      // beat 3: mismatch
      { dur: 0.95, from: 3, to: 3 },      // halt at 3
      { dur: 0.85, from: 3, to: 4 },      // beat 4: 2nd repeat alignment
      { dur: 1.65, from: 4, to: 4 },      // halt at 4 (amber)
      { dur: 0.85, from: 4, to: 5 },      // beat 5: mismatch
      { dur: 0.95, from: 5, to: 5 },      // halt at 5
      { dur: 0.85, from: 5, to: 6 },      // beat 6: 3rd repeat alignment
      { dur: 2.00, from: 6, to: 6 },      // halt at 6 (amber)
      { dur: 1.75, from: 6, to: 0 },      // smooth return to start
    ];
    let introTotal = 0;
    for (let i = 0; i < introSegs.length; i++) introTotal += introSegs[i].dur;

    if (tau < introTotal) {
      return this.evalTimeline(tau, introSegs);
    }

    const loopSegs = [
      { dur: 0.55, from: 0, to: 0 },
      { dur: 0.85, from: 0, to: 1 },
      { dur: 0.90, from: 1, to: 1 },
      { dur: 0.85, from: 1, to: 2 },
      { dur: 1.50, from: 2, to: 2 },
      { dur: 0.85, from: 2, to: 3 },
      { dur: 0.90, from: 3, to: 3 },
      { dur: 0.85, from: 3, to: 4 },
      { dur: 1.50, from: 4, to: 4 },
      { dur: 0.85, from: 4, to: 5 },
      { dur: 0.90, from: 5, to: 5 },
      { dur: 0.85, from: 5, to: 6 },
      { dur: 1.90, from: 6, to: 6 },
      { dur: 1.75, from: 6, to: 0 },
    ];
    let loopTotal = 0;
    for (let i = 0; i < loopSegs.length; i++) loopTotal += loopSegs[i].dur;
    const lTau = (tau - introTotal) % loopTotal;
    return this.evalTimeline(lTau, loopSegs);
  },

  step(n, api) {
    const prev = this.currentStep;
    this.currentStep = n;
    if (n === 2) {
      // If advancing smoothly from Step 1, continue from current position;
      // if jumping directly to Step 2, start right at spacing 2.
      this.step2EntryU = (prev === 1 && this.lastU > 0.05) ? this.lastU : 2;
    } else {
      this.step2EntryU = 2;
    }
  },

  draw(api, t, dt) {
    const step = this.currentStep;
    const stepStarted = (api && typeof api.stepStarted === 'number') ? api.stepStarted : 0;

    // 1. Main movement: stencil sliding on rails
    const motion = this.computeMotion(step, t, stepStarted);
    const u = motion.u;
    this.lastU = u;
    const dx = u * this.SPACING;

    if (this.movingAssembly) {
      this.movingAssembly.setAttribute('transform', 'translate(' + dx.toFixed(2) + ', 0)');
    }

    // 2. Consequence: 4 flanged wheels rolling accurately on rails
    const wheelDeg = (dx / this.WHEEL_R) * (180 / Math.PI);
    for (let i = 0; i < this.wheels.length; i++) {
      const w = this.wheels[i];
      if (w.el) {
        w.el.setAttribute('transform', 'translate(' + w.x + ', ' + w.y + ') rotate(' + wheelDeg.toFixed(1) + ')');
      }
    }

    // 3. Hand natural push posture + subtle breathing
    if (this.handGroup) {
      const breatheY = Math.sin(t * 2.1) * 1.4;
      const pushLean = Math.max(-4, Math.min(4, motion.vel * 2.4));
      this.handGroup.setAttribute(
        'transform',
        'translate(1118, ' + (628 + breatheY).toFixed(2) + ') rotate(' + pushLean.toFixed(2) + ')'
      );
    }

    // 4. Alignment detection: even shifted spacings (2, 4, 6) light up amber
    const nearest = Math.round(u);
    const distToNearest = Math.abs(u - nearest);
    const isEvenRepeat = (nearest === 2 || nearest === 4 || nearest === 6) && distToNearest < 0.08;
    const alignStrength = isEvenRepeat ? (1 - distToNearest / 0.08) : 0;

    // Update stencil motif outlines (only overlapping pairs light up amber)
    for (let i = 0; i < this.stencilMotifs.length; i++) {
      const m = this.stencilMotifs[i];
      if (!m.stroke || !m.halo) continue;

      const fixedIdx = i + nearest;
      const overlaps = (fixedIdx >= 0 && fixedIdx < this.NUM_MOTIFS);
      const isLit = isEvenRepeat && overlaps;
      const isOverhang = (i + u > this.NUM_MOTIFS - 0.35);

      const stateKey = isLit ? 'lit' : (isOverhang ? 'over' : 'norm');
      if (m.lastState !== stateKey) {
        m.lastState = stateKey;
        if (isLit) {
          m.stroke.setAttribute('stroke', 'var(--sk-accent)');
          m.stroke.setAttribute('stroke-width', '5.8');
        } else if (isOverhang) {
          m.stroke.setAttribute('stroke', 'var(--sk-blue-line)');
          m.stroke.setAttribute('stroke-width', '4.2');
        } else {
          m.stroke.setAttribute('stroke', 'var(--sk-navy)');
          m.stroke.setAttribute('stroke-width', '4.8');
        }
      }

      // Smooth flat halo opacity pulse when aligned
      const haloOp = isLit ? (0.85 + 0.15 * Math.sin(t * 5.0)) * alignStrength : 0;
      m.halo.setAttribute('opacity', haloOp.toFixed(2));
    }

    // 5. Consequence: Spacing gauge under table edge (no numbers)
    if (this.gaugePointer) {
      this.gaugePointer.setAttribute('transform', 'translate(' + dx.toFixed(2) + ', 0)');
    }
    if (this.gaugeFill) {
      const fillW = Math.max(6, dx + 6);
      this.gaugeFill.setAttribute('width', fillW.toFixed(2));
      this.gaugeFill.setAttribute('fill', isEvenRepeat ? 'var(--sk-accent)' : 'var(--sk-blue-mid)');
    }
    const pointerLit = isEvenRepeat ? 1 : 0;
    if (this.pointerHead && this.lastPointerLit !== pointerLit) {
      this.lastPointerLit = pointerLit;
      this.pointerHead.setAttribute('fill', pointerLit ? 'var(--sk-accent)' : 'var(--sk-blue-mid)');
    }

    // Step-gated notches (notches 3..6 are hidden before Step 2)
    for (let i = 0; i <= 6; i++) {
      const n = this.notches[i];
      if (!n.el) continue;

      const visible = (i <= 2 || step >= 2) ? 1 : 0;
      if (n.lastVis !== visible) {
        n.lastVis = visible;
        n.el.setAttribute('opacity', visible ? '1' : '0');
      }

      if (i > 0 && visible) {
        const isEvenNotch = (i % 2 === 0);
        const reached = (u >= i - 0.08);
        const activeMatch = isEvenNotch && isEvenRepeat && nearest === i;
        const litState = activeMatch ? 2 : (reached && isEvenNotch ? 1 : 0);

        if (n.lastLit !== litState) {
          n.lastLit = litState;
          if (n.tick) {
            n.tick.setAttribute('stroke', litState === 2 ? 'var(--sk-accent)' : (isEvenNotch ? 'var(--sk-navy)' : 'var(--sk-blue-line)'));
          }
          if (n.gem) {
            if (litState === 2) {
              n.gem.setAttribute('fill', 'var(--sk-accent)');
              n.gem.setAttribute('stroke', 'var(--sk-navy)');
            } else if (litState === 1) {
              n.gem.setAttribute('fill', 'var(--sk-accent-soft)');
              n.gem.setAttribute('stroke', 'var(--sk-accent)');
            } else {
              n.gem.setAttribute('fill', 'var(--sk-pale-strong)');
              n.gem.setAttribute('stroke', 'var(--sk-navy)');
            }
          }
        }
      }
    }

    // 6. Quiet background workshop motion: hanging drying prints & ink pot meniscus
    for (let i = 0; i < this.dryPrints.length; i++) {
      const dp = this.dryPrints[i];
      if (dp.el) {
        const sway = Math.sin(t * dp.freq + dp.phase) * dp.amp;
        dp.el.setAttribute('transform', 'translate(' + dp.x + ', ' + dp.y + ') rotate(' + sway.toFixed(2) + ')');
      }
    }
    if (this.inkRipple) {
      const rx = Math.sin(t * 1.8) * 3.5;
      this.inkRipple.setAttribute('x1', (454 + rx).toFixed(1));
      this.inkRipple.setAttribute('x2', (484 + rx).toFixed(1));
    }
    if (this.stirStick) {
      const wob = Math.sin(t * 1.4 + 0.8) * 1.2;
      this.stirStick.setAttribute('transform', 'translate(476, 444) rotate(' + wob.toFixed(2) + ')');
    }
  },

  dispose() {
    this.movingAssembly = null;
    this.wheels = null;
    this.handGroup = null;
    this.stencilMotifs = null;
    this.gaugePointer = null;
    this.pointerHead = null;
    this.gaugeFill = null;
    this.notches = null;
    this.dryPrints = null;
    this.inkRipple = null;
    this.stirStick = null;
  },
});

JSON