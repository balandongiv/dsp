JavaScript
FILE: scene.svg.js
const ART = `<svg id="why-tkeo-svg" viewBox="0 236 1920 628" width="1920" height="628" xmlns="http://www.w3.org/2000/svg">
  <defs>
    <clipPath id="why-tkeo-belt-clip">
      <rect x="1102" y="772" width="516" height="22" rx="4"/>
    </clipPath>
    <clipPath id="why-tkeo-paper-clip">
      <rect x="748" y="680" width="276" height="150" rx="6"/>
    </clipPath>
  </defs>

  <!-- 1. Gait-laboratory architectural background (calm room on left, lab context on right) -->
  <g id="why-tkeo-lab-bg">
    <rect x="1080" y="250" width="760" height="592" rx="14" fill="var(--sk-pale)" opacity="0.45"/>
    <line x1="1080" y1="360" x2="1840" y2="360" stroke="var(--sk-pale-border)" stroke-width="2" stroke-dasharray="10 10"/>
    <line x1="1080" y1="515" x2="1840" y2="515" stroke="var(--sk-pale-border)" stroke-width="2" stroke-dasharray="10 10"/>
    <line x1="1080" y1="670" x2="1840" y2="670" stroke="var(--sk-pale-border)" stroke-width="2" stroke-dasharray="10 10"/>
    <line x1="1200" y1="250" x2="1200" y2="842" stroke="var(--sk-pale-border)" stroke-width="2"/>
    <line x1="1360" y1="250" x2="1360" y2="842" stroke="var(--sk-pale-border)" stroke-width="2"/>
    <line x1="1520" y1="250" x2="1520" y2="842" stroke="var(--sk-pale-border)" stroke-width="2"/>
    <line x1="1680" y1="250" x2="1680" y2="842" stroke="var(--sk-pale-border)" stroke-width="2"/>
    <!-- Wall height calibration scale on right wall -->
    <g id="why-tkeo-wall-scale" stroke="var(--sk-pale-border)" stroke-width="2.5" stroke-linecap="round">
      <line x1="1816" y1="310" x2="1816" y2="820"/>
      <line x1="1802" y1="360" x2="1816" y2="360"/>
      <line x1="1808" y1="412" x2="1816" y2="412"/>
      <line x1="1808" y1="464" x2="1816" y2="464"/>
      <line x1="1802" y1="515" x2="1816" y2="515"/>
      <line x1="1808" y1="567" x2="1816" y2="567"/>
      <line x1="1808" y1="618" x2="1816" y2="618"/>
      <line x1="1802" y1="670" x2="1816" y2="670"/>
      <line x1="1808" y1="722" x2="1816" y2="722"/>
      <line x1="1808" y1="774" x2="1816" y2="774"/>
    </g>
    <!-- Wall baseboard -->
    <rect x="1080" y="822" width="760" height="20" fill="var(--sk-pale-strong)" stroke="var(--sk-pale-border)" stroke-width="2"/>
  </g>

  <!-- 2. Gait-laboratory walkway floor & calibration marks -->
  <g id="why-tkeo-floor">
    <ellipse cx="1365" cy="846" rx="310" ry="11" fill="var(--sk-pale-strong)"/>
    <ellipse cx="1768" cy="846" rx="88" ry="8" fill="var(--sk-pale-strong)"/>
    <line x1="650" y1="842" x2="1880" y2="842" stroke="var(--sk-navy)" stroke-width="4" stroke-linecap="round"/>
    <!-- Walkway force-plate seams & floor calibration marks -->
    <g id="why-tkeo-floor-marks" stroke="var(--sk-blue-line)" stroke-width="3" stroke-linecap="round">
      <line x1="1080" y1="842" x2="1080" y2="856"/>
      <line x1="1140" y1="842" x2="1140" y2="851"/>
      <line x1="1200" y1="842" x2="1200" y2="856"/>
      <line x1="1260" y1="842" x2="1260" y2="851"/>
      <line x1="1320" y1="842" x2="1320" y2="856"/>
      <line x1="1380" y1="842" x2="1380" y2="851"/>
      <line x1="1440" y1="842" x2="1440" y2="856"/>
      <line x1="1500" y1="842" x2="1500" y2="851"/>
      <line x1="1560" y1="842" x2="1560" y2="856"/>
      <line x1="1620" y1="842" x2="1620" y2="851"/>
      <line x1="1680" y1="842" x2="1680" y2="856"/>
      <line x1="1740" y1="842" x2="1740" y2="851"/>
      <line x1="1800" y1="842" x2="1800" y2="856"/>
    </g>
    <!-- Floor cable junction box -->
    <g id="why-tkeo-floor-junction">
      <rect x="1814" y="824" width="38" height="18" rx="4" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="3"/>
      <circle cx="1824" cy="833" r="2.5" fill="var(--sk-navy)"/>
      <circle cx="1842" cy="833" r="2.5" fill="var(--sk-navy)"/>
    </g>
  </g>

  <!-- 3. Treadmill base frame, feet & motor housing -->
  <g id="why-tkeo-treadmill-rear">
    <!-- Leveling feet resting on floor y=842 -->
    <rect x="1096" y="826" width="32" height="16" rx="4" fill="var(--sk-blue-deep)" stroke="var(--sk-navy)" stroke-width="3"/>
    <rect x="1348" y="826" width="32" height="16" rx="4" fill="var(--sk-blue-deep)" stroke="var(--sk-navy)" stroke-width="3"/>
    <rect x="1592" y="826" width="36" height="16" rx="4" fill="var(--sk-blue-deep)" stroke="var(--sk-navy)" stroke-width="3"/>
    <!-- Lower steel chassis -->
    <rect x="1084" y="808" width="560" height="22" rx="6" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="4"/>
    <!-- Front motor housing -->
    <path d="M1592 764 L1656 764 Q1670 764 1670 778 L1670 818 Q1670 828 1658 828 L1592 828 Z" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="4" stroke-linejoin="round"/>
    <line x1="1636" y1="778" x2="1658" y2="778" stroke="var(--sk-blue-line)" stroke-width="3" stroke-linecap="round"/>
    <line x1="1636" y1="788" x2="1658" y2="788" stroke="var(--sk-blue-line)" stroke-width="3" stroke-linecap="round"/>
    <line x1="1636" y1="798" x2="1658" y2="798" stroke="var(--sk-blue-line)" stroke-width="3" stroke-linecap="round"/>
    <!-- Power cord from motor housing to floor -->
    <path d="M1670 816 Q1692 818 1696 838 Q1700 842 1814 838" fill="none" stroke="var(--sk-navy)" stroke-width="3" stroke-linecap="round"/>
  </g>

  <!-- 4. Treadmill front upright stanchion, handrail & control console -->
  <g id="why-tkeo-treadmill-console">
    <!-- Main slanted post -->
    <path d="M1616 768 L1638 518 L1656 518 L1636 768 Z" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="4" stroke-linejoin="round"/>
    <!-- Side safety handrail -->
    <path d="M1634 560 L1564 560 Q1546 560 1546 578 L1546 610" fill="none" stroke="var(--sk-navy)" stroke-width="10" stroke-linecap="round" stroke-linejoin="round"/>
    <path d="M1634 560 L1564 560 Q1546 560 1546 578 L1546 610" fill="none" stroke="var(--sk-pale)" stroke-width="4" stroke-linecap="round" stroke-linejoin="round"/>
    <!-- Foam hand grip -->
    <rect x="1552" y="553" width="46" height="14" rx="7" fill="var(--sk-blue-deep)" stroke="var(--sk-navy)" stroke-width="3"/>
    <!-- Console head -->
    <path d="M1592 486 L1666 498 Q1676 500 1674 510 L1668 538 Q1666 546 1656 545 L1586 534 Q1578 532 1580 522 L1584 494 Q1586 485 1592 486 Z" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="4" stroke-linejoin="round"/>
    <!-- Display screen & buttons (no extra text) -->
    <polygon points="1596,496 1656,505 1652,526 1592,517" fill="var(--sk-pale)" stroke="var(--sk-blue-line)" stroke-width="2.5" stroke-linejoin="round"/>
    <line x1="1604" y1="507" x2="1644" y2="513" stroke="var(--sk-blue-mid)" stroke-width="3" stroke-linecap="round"/>
    <circle cx="1600" cy="528" r="4" fill="var(--sk-blue-line)"/>
    <circle cx="1614" cy="530" r="4" fill="var(--sk-blue-line)"/>
    <circle cx="1646" cy="535" r="5" fill="var(--sk-accent)"/>
    <!-- Mounting bracket bolts -->
    <circle cx="1626" cy="744" r="3" fill="var(--sk-navy)"/>
    <circle cx="1628" cy="726" r="3" fill="var(--sk-navy)"/>
  </g>

  <!-- 5. Treadmill belt deck & moving cleats -->
  <g id="why-tkeo-treadmill-belt">
    <!-- Belt upper & lower loop -->
    <rect x="1080" y="772" width="554" height="44" rx="22" fill="var(--sk-blue-deep)" stroke="var(--sk-navy)" stroke-width="4"/>
    <!-- Belt top running surface -->
    <rect x="1102" y="772" width="516" height="14" fill="var(--sk-blue-band)"/>
    <!-- Moving belt cleats (populated/animated in scene.js) -->
    <g id="why-tkeo-belt-cleats" clip-path="url(#why-tkeo-belt-clip)"></g>
    <!-- Deck side cover plate between rollers -->
    <rect x="1116" y="786" width="484" height="24" rx="4" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="3.5"/>
    <line x1="1132" y1="798" x2="1584" y2="798" stroke="var(--sk-blue-line)" stroke-width="2.5" stroke-linecap="round"/>
    <circle cx="1134" cy="798" r="3.5" fill="var(--sk-navy)"/>
    <circle cx="1280" cy="798" r="3.5" fill="var(--sk-navy)"/>
    <circle cx="1436" cy="798" r="3.5" fill="var(--sk-navy)"/>
    <circle cx="1582" cy="798" r="3.5" fill="var(--sk-navy)"/>
  </g>

  <!-- 6. Treadmill front and rear rotating rollers -->
  <g id="why-tkeo-treadmill-rollers">
    <!-- Rear roller at (1102, 794), r=20 -->
    <g id="why-tkeo-roller-rear" transform="translate(1102 794)">
      <circle cx="0" cy="0" r="19" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="4"/>
      <circle cx="0" cy="0" r="12" fill="var(--sk-card)" stroke="var(--sk-blue-line)" stroke-width="2.5"/>
      <line x1="-12" y1="0" x2="12" y2="0" stroke="var(--sk-blue-line)" stroke-width="2.5"/>
      <line x1="0" y1="-12" x2="0" y2="12" stroke="var(--sk-blue-line)" stroke-width="2.5"/>
      <circle cx="0" cy="0" r="5" fill="var(--sk-navy)"/>
    </g>
    <!-- Front roller at (1612, 794), r=20 -->
    <g id="why-tkeo-roller-front" transform="translate(1612 794)">
      <circle cx="0" cy="0" r="19" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="4"/>
      <circle cx="0" cy="0" r="12" fill="var(--sk-card)" stroke="var(--sk-blue-line)" stroke-width="2.5"/>
      <line x1="-12" y1="0" x2="12" y2="0" stroke="var(--sk-blue-line)" stroke-width="2.5"/>
      <line x1="0" y1="-12" x2="0" y2="12" stroke="var(--sk-blue-line)" stroke-width="2.5"/>
      <circle cx="0" cy="0" r="5" fill="var(--sk-navy)"/>
    </g>
  </g>

  <!-- 7. Walker (520 px high, head top ~256, feet on belt y=774) -->
  <g id="why-tkeo-walker">

    <!-- 7a. Far arm (behind torso) -->
    <g id="why-tkeo-arm-far" transform="translate(1358 368)">
      <!-- Upper arm -->
      <path d="M-12 0 L14 0 L12 86 L-12 86 Z" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="4" stroke-linejoin="round"/>
      <!-- T-shirt sleeve -->
      <path d="M-16 -6 L18 -6 L16 32 L-16 32 Z" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="4" stroke-linejoin="round"/>
      <!-- Forearm & hand -->
      <g id="why-tkeo-forearm-far" transform="translate(0 84)">
        <path d="M-10 0 L10 0 L8 78 L-8 78 Z" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="4" stroke-linejoin="round"/>
        <path d="M-8 76 Q-12 96 0 100 Q12 100 13 84 L8 76 Z" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="3.5" stroke-linejoin="round"/>
      </g>
    </g>

    <!-- 7b. Far leg (behind near leg, second flat tone, no muscle overlay) -->
    <g id="why-tkeo-leg-far">
      <g id="why-tkeo-thigh-far" transform="translate(1355 516)">
        <path d="M-24 -6 L24 -6 L18 124 L-18 124 Z" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="4" stroke-linejoin="round"/>
        <!-- Shorts far leg cuff -->
        <path d="M-27 -10 L27 -10 L25 40 L-25 40 Z" fill="var(--sk-blue-deep)" stroke="var(--sk-navy)" stroke-width="4" stroke-linejoin="round"/>
      </g>
      <g id="why-tkeo-shin-far" transform="translate(1355 642)">
        <path d="M-17 -4 C-22 36 -16 78 -11 118 L11 118 C14 78 18 32 16 -4 Z" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="4" stroke-linejoin="round"/>
        <!-- Sock -->
        <path d="M-12 94 L12 94 L12 122 L-12 122 Z" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="3"/>
      </g>
      <g id="why-tkeo-foot-far" transform="translate(1355 764)">
        <path d="M-18 -14 L10 -14 L38 2 Q46 6 44 12 L-22 12 Q-26 6 -22 -4 Z" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="4" stroke-linejoin="round"/>
        <path d="M-22 6 L44 6 L44 12 L-22 12 Z" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="3"/>
      </g>
    </g>

    <!-- 7c. Torso, athletic t-shirt, shorts & head -->
    <g id="why-tkeo-upper-body" transform="translate(1350 516)">
      <!-- Torso & athletic t-shirt -->
      <g id="why-tkeo-torso">
        <!-- Neck -->
        <path d="M-10 -196 L12 -196 L16 -168 L-14 -168 Z" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="4" stroke-linejoin="round"/>
        <!-- Shirt main body -->
        <path d="M-30 -168 Q0 -178 30 -164 L36 -26 L-34 -26 Z" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="4.5" stroke-linejoin="round"/>
        <!-- Shirt flat side tone panel -->
        <path d="M-30 -168 L-6 -168 L-10 -26 L-34 -26 Z" fill="var(--sk-blue-band)"/>
        <!-- Re-stroke shirt outline cleanly over side panel -->
        <path d="M-30 -168 Q0 -178 30 -164 L36 -26 L-34 -26 Z" fill="none" stroke="var(--sk-navy)" stroke-width="4.5" stroke-linejoin="round"/>
        <!-- Collar & hem detail -->
        <path d="M-15 -170 Q2 -158 18 -168" fill="none" stroke="var(--sk-card)" stroke-width="3.5" stroke-linecap="round"/>
        <line x1="-32" y1="-34" x2="34" y2="-34" stroke="var(--sk-pale-border)" stroke-width="2.5" stroke-linecap="round"/>
        <!-- Athletic shorts pelvis & waistband -->
        <path d="M-34 -28 L36 -28 L34 18 L-34 18 Z" fill="var(--sk-blue-deep)" stroke="var(--sk-navy)" stroke-width="4.5" stroke-linejoin="round"/>
        <rect x="-34" y="-30" width="70" height="14" rx="4" fill="var(--sk-navy)"/>
        <line x1="-22" y1="-23" x2="24" y2="-23" stroke="var(--sk-pale-border)" stroke-width="2.5" stroke-linecap="round"/>
      </g>

      <!-- Head (profile facing right, top at y ~ -260 -> world y = 256) -->
      <g id="why-tkeo-head" transform="translate(2 -224)">
        <!-- Head silhouette with nose & chin -->
        <path d="M-24 -12 C-24 -34 22 -36 26 -10 L32 2 L26 6 L26 16 Q26 26 14 28 L-8 28 Q-24 26 -24 6 Z" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="4" stroke-linejoin="round"/>
        <!-- Hair volume -->
        <path d="M-26 -4 C-30 -28 -10 -40 12 -36 C24 -34 30 -24 28 -14 C16 -18 4 -16 -6 -10 C-14 -4 -14 8 -20 12 C-26 8 -26 2 -26 -4 Z" fill="var(--sk-navy)" stroke="var(--sk-navy)" stroke-width="3" stroke-linejoin="round"/>
        <!-- Hair strand highlight -->
        <path d="M-12 -26 Q6 -30 18 -22" fill="none" stroke="var(--sk-blue-line)" stroke-width="2.5" stroke-linecap="round"/>
        <!-- Ear -->
        <path d="M-10 -2 Q-18 0 -16 10 Q-14 16 -8 14" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="3" stroke-linecap="round"/>
        <!-- Eye & eyebrow -->
        <line x1="12" y1="-10" x2="22" y2="-9" stroke="var(--sk-navy)" stroke-width="3" stroke-linecap="round"/>
        <circle cx="17" cy="-3" r="3" fill="var(--sk-navy)"/>
        <!-- Natural calm mouth -->
        <path d="M18 14 Q23 15 26 13" fill="none" stroke="var(--sk-navy)" stroke-width="2.5" stroke-linecap="round"/>
      </g>

      <!-- EMG Telemetry belt-pack clipped to shorts waistband -->
      <g id="why-tkeo-telemetry" transform="translate(-32 -28)">
        <rect x="-16" y="-8" width="24" height="32" rx="5" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="3.5"/>
        <rect x="-12" y="-2" width="16" height="10" rx="2" fill="var(--sk-pale-strong)" stroke="var(--sk-blue-line)" stroke-width="2"/>
        <circle id="why-tkeo-telemetry-led" cx="-4" cy="16" r="3.5" fill="var(--sk-accent)"/>
        <!-- Antenna nub -->
        <line x1="-10" y1="-8" x2="-10" y2="-22" stroke="var(--sk-navy)" stroke-width="3" stroke-linecap="round"/>
        <circle cx="-10" cy="-23" r="3" fill="var(--sk-navy)"/>
      </g>
    </g>

    <!-- 7d. Near leg (hero instrumented leg with visible thigh & calf muscles) -->
    <g id="why-tkeo-leg-near">
      <!-- Near thigh -->
      <g id="why-tkeo-thigh-near" transform="translate(1350 516)">
        <!-- Thigh silhouette -->
        <path d="M-26 -4 C-28 40 -24 84 -18 126 L18 126 C24 84 28 40 26 -4 Z" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="4.5" stroke-linejoin="round"/>
        <!-- Visible Quadriceps muscle belly (anterior/right side of thigh) -->
        <g id="why-tkeo-muscle-quad" transform="translate(10 68)">
          <path id="why-tkeo-muscle-quad-fill" d="M-8 -44 C10 -34 15 -8 12 24 C10 38 2 48 -4 48 C-10 46 -13 28 -12 0 C-11 -22 -12 -36 -8 -44 Z" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="3" stroke-linejoin="round"/>
          <!-- Muscle fiber striations -->
          <path d="M-2 -34 C4 -12 4 14 -1 38" fill="none" stroke="var(--sk-card)" stroke-width="2" stroke-linecap="round" opacity="0.75"/>
          <path d="M4 -24 C8 -4 8 14 3 32" fill="none" stroke="var(--sk-card)" stroke-width="1.8" stroke-linecap="round" opacity="0.65"/>
        </g>
        <!-- Visible Hamstring muscle belly (posterior/left side of thigh) -->
        <g id="why-tkeo-muscle-ham" transform="translate(-12 68)">
          <path id="why-tkeo-muscle-ham-fill" d="M4 -40 C-10 -28 -13 -4 -10 24 C-8 38 -2 44 4 44 C8 40 10 20 10 -4 C10 -24 8 -36 4 -40 Z" fill="var(--sk-pale-strong)" stroke="var(--sk-blue-line)" stroke-width="2.5" stroke-linejoin="round"/>
          <path d="M-2 -28 C-5 -6 -4 14 0 34" fill="none" stroke="var(--sk-blue-line)" stroke-width="1.8" stroke-linecap="round" opacity="0.65"/>
        </g>
        <!-- Patella / knee tendon line -->
        <path d="M12 116 Q18 124 14 132" fill="none" stroke="var(--sk-blue-line)" stroke-width="2.5" stroke-linecap="round"/>
        <!-- Shorts near leg opening (short athletic cut exposing full thigh muscle) -->
        <path d="M-30 -10 L30 -10 L28 32 L-28 32 Z" fill="var(--sk-blue-deep)" stroke="var(--sk-navy)" stroke-width="4.5" stroke-linejoin="round"/>
        <line x1="-26" y1="24" x2="26" y2="24" stroke="var(--sk-blue-line)" stroke-width="2.5"/>
        <!-- Bipolar surface EMG electrode pair on thigh -->
        <g id="why-tkeo-electrode-thigh" transform="translate(10 66)">
          <rect x="-11" y="-14" width="22" height="28" rx="7" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="3"/>
          <circle cx="0" cy="-6" r="4" fill="var(--sk-accent)" stroke="var(--sk-navy)" stroke-width="2"/>
          <circle cx="0" cy="6" r="4" fill="var(--sk-accent)" stroke="var(--sk-navy)" stroke-width="2"/>
        </g>
      </g>

      <!-- Near shin & calf -->
      <g id="why-tkeo-shin-near" transform="translate(1350 642)">
        <!-- Lower leg silhouette -->
        <path d="M-18 -4 C-26 30 -24 68 -13 118 L12 118 C16 74 20 34 17 -4 Z" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="4.5" stroke-linejoin="round"/>
        <!-- Visible Gastrocnemius calf muscle belly (posterior/left side) -->
        <g id="why-tkeo-muscle-calf" transform="translate(-10 44)">
          <path id="why-tkeo-muscle-calf-fill" d="M6 -34 C-10 -24 -16 0 -10 26 C-6 40 -2 54 1 62 C5 54 8 34 10 10 C11 -12 10 -26 6 -34 Z" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="3" stroke-linejoin="round"/>
          <!-- Calf fiber striations -->
          <path d="M0 -24 C-6 -4 -5 16 0 38" fill="none" stroke="var(--sk-card)" stroke-width="2" stroke-linecap="round" opacity="0.75"/>
          <path d="M4 -16 C0 0 0 18 3 34" fill="none" stroke="var(--sk-card)" stroke-width="1.8" stroke-linecap="round" opacity="0.65"/>
        </g>
        <!-- Tibialis anterior muscle (anterior/right side) -->
        <g id="why-tkeo-muscle-tib" transform="translate(8 46)">
          <path id="why-tkeo-muscle-tib-fill" d="M-3 -30 C6 -20 8 4 5 28 C3 38 -1 44 -4 42 C-6 34 -6 8 -5 -16 Z" fill="var(--sk-pale-strong)" stroke="var(--sk-blue-line)" stroke-width="2.5" stroke-linejoin="round"/>
        </g>
        <!-- Sock with athletic stripes -->
        <path d="M-13 92 L13 92 L13 122 L-13 122 Z" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="3.5" stroke-linejoin="round"/>
        <line x1="-12" y1="99" x2="12" y2="99" stroke="var(--sk-blue-mid)" stroke-width="3"/>
        <line x1="-12" y1="105" x2="12" y2="105" stroke="var(--sk-blue-mid)" stroke-width="2"/>
        <!-- Bipolar surface EMG electrode pair on calf -->
        <g id="why-tkeo-electrode-calf" transform="translate(-11 40)">
          <rect x="-10" y="-13" width="20" height="26" rx="7" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="3"/>
          <circle cx="0" cy="-5" r="3.8" fill="var(--sk-accent)" stroke="var(--sk-navy)" stroke-width="2"/>
          <circle cx="0" cy="5" r="3.8" fill="var(--sk-accent)" stroke="var(--sk-navy)" stroke-width="2"/>
        </g>
      </g>

      <!-- Near running shoe -->
      <g id="why-tkeo-foot-near" transform="translate(1350 764)">
        <!-- Upper shoe body -->
        <path d="M-18 -14 L12 -14 L24 -4 L42 2 Q50 5 48 12 L-22 12 Q-26 4 -22 -6 Z" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="4" stroke-linejoin="round"/>
        <!-- Heel counter -->
        <path d="M-22 -6 L-8 -6 L-6 8 L-22 8 Z" fill="var(--sk-blue-deep)"/>
        <!-- Midsole & outsole -->
        <path d="M-23 5 L48 5 L48 12 L-23 12 Z" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="3.5" stroke-linejoin="round"/>
        <line x1="-22" y1="12" x2="47" y2="12" stroke="var(--sk-navy)" stroke-width="4" stroke-linecap="round"/>
        <!-- Laces -->
        <line x1="12" y1="-10" x2="18" y2="-6" stroke="var(--sk-card)" stroke-width="3" stroke-linecap="round"/>
        <line x1="17" y1="-6" x2="23" y2="-2" stroke="var(--sk-card)" stroke-width="3" stroke-linecap="round"/>
        <line x1="23" y1="-2" x2="29" y2="1" stroke="var(--sk-card)" stroke-width="3" stroke-linecap="round"/>
      </g>
    </g>

    <!-- 7e. Dynamic EMG electrode cables (updated in scene.js) -->
    <g id="why-tkeo-cables" fill="none" stroke-linecap="round">
      <path id="why-tkeo-cable-thigh" d="M1360 582 Q1315 560 1310 510" stroke="var(--sk-navy)" stroke-width="3.5"/>
      <path id="why-tkeo-cable-calf" d="M1339 682 Q1285 620 1308 512" stroke="var(--sk-navy)" stroke-width="3.5"/>
    </g>

    <!-- 7f. Step-3 local-change onset pulse indicators at electrodes (hidden before Step 3) -->
    <g id="why-tkeo-step3-onset" visibility="hidden" opacity="0">
      <g id="why-tkeo-pulse-quad" transform="translate(1360 582)">
        <circle id="why-tkeo-pulse-quad-r1" cx="0" cy="0" r="22" fill="none" stroke="var(--sk-accent)" stroke-width="4"/>
        <circle id="why-tkeo-pulse-quad-r2" cx="0" cy="0" r="34" fill="none" stroke="var(--sk-accent)" stroke-width="2.5" stroke-dasharray="6 5"/>
      </g>
      <g id="why-tkeo-pulse-calf" transform="translate(1339 682)">
        <circle id="why-tkeo-pulse-calf-r1" cx="0" cy="0" r="20" fill="none" stroke="var(--sk-accent)" stroke-width="4"/>
        <circle id="why-tkeo-pulse-calf-r2" cx="0" cy="0" r="32" fill="none" stroke="var(--sk-accent)" stroke-width="2.5" stroke-dasharray="6 5"/>
      </g>
    </g>

    <!-- 7g. Near arm (in front of torso) -->
    <g id="why-tkeo-arm-near" transform="translate(1346 368)">
      <!-- Upper arm -->
      <path d="M-13 0 L13 0 L11 88 L-11 88 Z" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="4" stroke-linejoin="round"/>
      <!-- Near t-shirt sleeve -->
      <path d="M-18 -8 Q0 -14 18 -6 L17 34 L-17 34 Z" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="4.5" stroke-linejoin="round"/>
      <line x1="-16" y1="26" x2="16" y2="26" stroke="var(--sk-pale-border)" stroke-width="2.5"/>
      <!-- Forearm & hand -->
      <g id="why-tkeo-forearm-near" transform="translate(0 86)">
        <path d="M-10 0 L10 0 L8 80 L-8 80 Z" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="4" stroke-linejoin="round"/>
        <path d="M-8 78 Q-11 98 1 102 Q13 102 14 86 L9 78 Z" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="3.5" stroke-linejoin="round"/>
        <!-- Thumb detail -->
        <path d="M10 82 Q16 86 13 94" fill="none" stroke="var(--sk-navy)" stroke-width="2.5" stroke-linecap="round"/>
      </g>
    </g>
  </g>

  <!-- 8. Motion-capture gait-lab camera on a 3-legged tripod -->
  <g id="why-tkeo-camera-tripod">
    <!-- Tripod legs resting on floor y=842 -->
    <line x1="1768" y1="598" x2="1706" y2="840" stroke="var(--sk-navy)" stroke-width="8" stroke-linecap="round"/>
    <line x1="1768" y1="598" x2="1706" y2="840" stroke="var(--sk-pale-strong)" stroke-width="3" stroke-linecap="round"/>
    <line x1="1768" y1="598" x2="1830" y2="840" stroke="var(--sk-navy)" stroke-width="8" stroke-linecap="round"/>
    <line x1="1768" y1="598" x2="1830" y2="840" stroke="var(--sk-pale-strong)" stroke-width="3" stroke-linecap="round"/>
    <line x1="1768" y1="598" x2="1768" y2="840" stroke="var(--sk-navy)" stroke-width="7" stroke-linecap="round"/>
    <!-- Center spreader struts -->
    <line x1="1768" y1="710" x2="1736" y2="730" stroke="var(--sk-navy)" stroke-width="4" stroke-linecap="round"/>
    <line x1="1768" y1="710" x2="1800" y2="730" stroke="var(--sk-navy)" stroke-width="4" stroke-linecap="round"/>
    <!-- Telescoping leg lock clamps -->
    <rect x="1718" y="742" width="16" height="10" rx="3" fill="var(--sk-blue-deep)" stroke="var(--sk-navy)" stroke-width="2.5" transform="rotate(14 1726 747)"/>
    <rect x="1802" y="742" width="16" height="10" rx="3" fill="var(--sk-blue-deep)" stroke="var(--sk-navy)" stroke-width="2.5" transform="rotate(-14 1810 747)"/>
    <!-- Rubber tripod feet -->
    <rect x="1698" y="834" width="16" height="8" rx="3" fill="var(--sk-navy)"/>
    <rect x="1760" y="834" width="16" height="8" rx="3" fill="var(--sk-navy)"/>
    <rect x="1822" y="834" width="16" height="8" rx="3" fill="var(--sk-navy)"/>
    <!-- Center column & collar -->
    <rect x="1758" y="556" width="20" height="50" rx="4" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="4"/>
    <rect x="1750" y="586" width="36" height="18" rx="5" fill="var(--sk-blue-deep)" stroke="var(--sk-navy)" stroke-width="3.5"/>
    <!-- Camera data cable trailing down tripod to floor junction box -->
    <path d="M1806 530 Q1836 550 1824 650 Q1814 736 1832 824" fill="none" stroke="var(--sk-navy)" stroke-width="3" stroke-linecap="round"/>
  </g>

  <g id="why-tkeo-camera-head" transform="translate(1768 530)">
    <!-- Pan/tilt head & locking handle -->
    <rect x="-20" y="12" width="40" height="16" rx="4" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="3.5"/>
    <line x1="16" y1="20" x2="54" y2="34" stroke="var(--sk-navy)" stroke-width="5" stroke-linecap="round"/>
    <circle cx="56" cy="35" r="5" fill="var(--sk-blue-deep)" stroke="var(--sk-navy)" stroke-width="2.5"/>
    <!-- Optical gait camera body (aimed left toward walker's leg) -->
    <g transform="rotate(-8)">
      <rect x="-32" y="-26" width="70" height="44" rx="8" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="4"/>
      <rect x="-26" y="-18" width="58" height="28" rx="4" fill="var(--sk-pale)"/>
      <!-- Cooling fins -->
      <line x1="8" y1="-14" x2="26" y2="-14" stroke="var(--sk-blue-line)" stroke-width="3" stroke-linecap="round"/>
      <line x1="8" y1="-6" x2="26" y2="-6" stroke="var(--sk-blue-line)" stroke-width="3" stroke-linecap="round"/>
      <line x1="8" y1="2" x2="26" y2="2" stroke="var(--sk-blue-line)" stroke-width="3" stroke-linecap="round"/>
      <!-- Recording LED -->
      <circle id="why-tkeo-camera-led" cx="-16" cy="-10" r="4.5" fill="var(--sk-accent)"/>
      <!-- Lens barrel & focus ring -->
      <rect x="-56" y="-19" width="24" height="30" rx="4" fill="var(--sk-blue-deep)" stroke="var(--sk-navy)" stroke-width="4"/>
      <rect x="-66" y="-23" width="12" height="38" rx="4" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="4"/>
      <line x1="-46" y1="-16" x2="-46" y2="8" stroke="var(--sk-pale-border)" stroke-width="2.5"/>
      <line x1="-40" y1="-16" x2="-40" y2="8" stroke="var(--sk-pale-border)" stroke-width="2.5"/>
      <!-- Subtle optical sightlines toward instrumented leg -->
      <line id="why-tkeo-camera-ray-top" x1="-74" y1="-14" x2="-156" y2="-36" stroke="var(--sk-pale-border)" stroke-width="2.5" stroke-dasharray="7 7" stroke-linecap="round"/>
      <line id="why-tkeo-camera-ray-bot" x1="-74" y1="6" x2="-156" y2="28" stroke="var(--sk-pale-border)" stroke-width="2.5" stroke-dasharray="7 7" stroke-linecap="round"/>
    </g>
  </g>

  <!-- 9. Top-right 'Schematic' label on white plate -->
  <g id="why-tkeo-schematic-badge">
    <rect x="1588" y="246" width="224" height="52" rx="10" fill="var(--sk-card)" stroke="var(--sk-pale-border)" stroke-width="2.5"/>
    <text x="1700" y="286" text-anchor="middle" font-family="inherit" font-size="40" font-weight="650" fill="var(--sk-navy)">Schematic</text>
  </g>

  <!-- 10. Fixed Study Bars (Left below: x 108-620, y 610-848; lengths true to 124 and 55 -> 3.8 px/ms) -->
  <g id="why-tkeo-bars">
    <!-- Subtle clean plot backing -->
    <rect x="108" y="610" width="512" height="238" rx="14" fill="var(--sk-card)" stroke="var(--sk-pale-border)" stroke-width="2.5"/>
    <!-- Vertical zero reference line at x=124 -->
    <line x1="124" y1="624" x2="124" y2="836" stroke="var(--sk-navy)" stroke-width="4.5" stroke-linecap="round"/>
    <!-- Subtle grid lines at 50 ms (314) and 100 ms (504) -->
    <line x1="314" y1="624" x2="314" y2="836" stroke="var(--sk-pale)" stroke-width="2.5"/>
    <line x1="504" y1="624" x2="504" y2="836" stroke="var(--sk-pale)" stroke-width="2.5"/>

    <!-- Bar 1: Without 124 ms (124 * 3.8 = 471.2 px -> x=124 to 595.2) -->
    <text x="136" y="658" font-family="inherit" font-size="40" font-weight="650" fill="var(--sk-navy)">Without 124 ms</text>
    <rect x="124" y="670" width="471.2" height="44" rx="8" fill="var(--sk-pale-strong)" stroke="var(--sk-blue-line)" stroke-width="4"/>
    <rect x="124" y="670" width="16" height="44" rx="3" fill="var(--sk-blue-mid)"/>

    <!-- Bar 2: With 55 ms (55 * 3.8 = 209.0 px -> x=124 to 333.0) -->
    <text x="136" y="772" font-family="inherit" font-size="40" font-weight="650" fill="var(--sk-navy)">With 55 ms</text>
    <rect x="124" y="784" width="209" height="44" rx="8" fill="var(--sk-accent-soft)" stroke="var(--sk-accent)" stroke-width="4"/>
    <rect x="124" y="784" width="16" height="44" rx="3" fill="var(--sk-accent)"/>
  </g>

  <!-- 11. Step 2: Visual reference (eye + hand-placed mark on a paper trace; hidden before Step 2) -->
  <g id="why-tkeo-visual-ref" visibility="hidden" opacity="0">
    <!-- White plate for 'Visual reference' label -->
    <rect x="652" y="610" width="376" height="52" rx="10" fill="var(--sk-card)" stroke="var(--sk-accent)" stroke-width="3"/>
    <text x="840" y="650" text-anchor="middle" font-family="inherit" font-size="40" font-weight="650" fill="var(--sk-navy)">Visual reference</text>

    <!-- Detailed flat-2D Eye looking at the hand-placed onset mark -->
    <g id="why-tkeo-eye" transform="translate(694 746)">
      <!-- Eyebrow -->
      <path d="M-28 -26 Q0 -38 28 -24" fill="none" stroke="var(--sk-navy)" stroke-width="4" stroke-linecap="round"/>
      <!-- Sclera / eye opening -->
      <path id="why-tkeo-eye-white" d="M-34 0 Q0 -26 34 0 Q0 26 -34 0 Z" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="4" stroke-linejoin="round"/>
      <!-- Iris & pupil (gently focuses on mark) -->
      <g id="why-tkeo-eye-pupil" transform="translate(6 0)">
        <circle cx="0" cy="0" r="12" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="2.5"/>
        <circle cx="0" cy="0" r="5.5" fill="var(--sk-navy)"/>
        <circle cx="-3" cy="-3" r="2.2" fill="var(--sk-card)"/>
      </g>
      <!-- Upper lid crease -->
      <path d="M-34 0 Q0 -26 34 0" fill="none" stroke="var(--sk-navy)" stroke-width="4.5" stroke-linecap="round"/>
    </g>

    <!-- Dashed gaze sightline from eye to hand-placed onset mark -->
    <line x1="732" y1="746" x2="844" y2="746" stroke="var(--sk-accent)" stroke-width="3" stroke-dasharray="6 6" stroke-linecap="round"/>

    <!-- Paper chart-recorder trace sheet -->
    <g id="why-tkeo-paper-trace">
      <rect x="748" y="678" width="280" height="156" rx="8" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="4"/>
      <!-- Paper grid & baseline -->
      <g stroke="var(--sk-pale)" stroke-width="2">
        <line x1="748" y1="716" x2="1028" y2="716"/>
        <line x1="748" y1="756" x2="1028" y2="756"/>
        <line x1="748" y1="796" x2="1028" y2="796"/>
        <line x1="796" y1="678" x2="796" y2="834"/>
        <line x1="848" y1="678" x2="848" y2="834"/>
        <line x1="900" y1="678" x2="900" y2="834"/>
        <line x1="952" y1="678" x2="952" y2="834"/>
        <line x1="1004" y1="678" x2="1004" y2="834"/>
      </g>
      <!-- Chart paper sprocket holes along top and bottom margins -->
      <g fill="var(--sk-pale-strong)" stroke="var(--sk-pale-border)" stroke-width="1.5">
        <circle cx="772" cy="690" r="3.5"/>
        <circle cx="812" cy="690" r="3.5"/>
        <circle cx="852" cy="690" r="3.5"/>
        <circle cx="892" cy="690" r="3.5"/>
        <circle cx="932" cy="690" r="3.5"/>
        <circle cx="972" cy="690" r="3.5"/>
        <circle cx="1012" cy="690" r="3.5"/>
        <circle cx="772" cy="822" r="3.5"/>
        <circle cx="812" cy="822" r="3.5"/>
        <circle cx="852" cy="822" r="3.5"/>
        <circle cx="892" cy="822" r="3.5"/>
        <circle cx="932" cy="822" r="3.5"/>
        <circle cx="972" cy="822" r="3.5"/>
        <circle cx="1012" cy="822" r="3.5"/>
      </g>
      <!-- EMG waveform on paper: calm baseline -> sudden muscle burst -> calm return -->
      <path d="M756 756 L768 754 L776 758 L786 755 L794 757 L804 753 L814 759 L824 754 L834 758 L844 755 L850 752 L856 730 L862 782 L868 712 L875 798 L882 706 L890 802 L898 714 L906 794 L914 720 L922 788 L930 728 L938 776 L946 742 L954 766 L962 752 L972 758 L984 754 L996 757 L1018 756" fill="none" stroke="var(--sk-blue-line)" stroke-width="3" stroke-linecap="round" stroke-linejoin="round" clip-path="url(#why-tkeo-paper-clip)"/>
      <!-- Hand-placed vertical onset reference mark -->
      <g id="why-tkeo-hand-mark">
        <line x1="850" y1="704" x2="850" y2="808" stroke="var(--sk-accent)" stroke-width="4" stroke-linecap="round"/>
        <circle cx="850" cy="754" r="13" fill="none" stroke="var(--sk-accent)" stroke-width="3.5"/>
        <!-- Small hand-drawn tick & pencil tip resting at the mark -->
        <g id="why-tkeo-pencil" transform="translate(850 704) rotate(28)">
          <polygon points="0,0 -6,-14 6,-14" fill="var(--sk-accent-soft)" stroke="var(--sk-navy)" stroke-width="2.5" stroke-linejoin="round"/>
          <polygon points="0,0 -2.5,-6 2.5,-6" fill="var(--sk-accent)"/>
          <rect x="-6" y="-44" width="12" height="30" rx="2" fill="var(--sk-accent)" stroke="var(--sk-navy)" stroke-width="2.5"/>
          <rect x="-6" y="-52" width="12" height="8" rx="2" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="2.5"/>
        </g>
      </g>
      <!-- Step-3 live local-change burst cursor on trace (hidden until Step 3) -->
      <g id="why-tkeo-trace-cursor" visibility="hidden" opacity="0">
        <rect x="844" y="704" width="12" height="104" rx="4" fill="var(--sk-accent)" opacity="0.22"/>
        <circle id="why-tkeo-trace-dot" cx="850" cy="754" r="6" fill="var(--sk-accent)" stroke="var(--sk-navy)" stroke-width="2.5"/>
      </g>
    </g>
  </g>
</svg>`;

JavaScript
FILE: scene.js
Scene.register('why-tkeo', {
  setup(api) {
    const svg = api.slide.querySelector('#why-tkeo-svg');
    const q = (id) => api.slide.querySelector('#why-tkeo-' + id);

    this.stepNum = 1;
    this.el = {
      svg,
      beltCleats: q('belt-cleats'),
      rollerRear: q('roller-rear'),
      rollerFront: q('roller-front'),
      walker: q('walker'),
      upperBody: q('upper-body'),
      head: q('head'),
      torso: q('torso'),
      telemetryLed: q('telemetry-led'),
      armFar: q('arm-far'),
      forearmFar: q('forearm-far'),
      armNear: q('arm-near'),
      forearmNear: q('forearm-near'),
      thighFar: q('thigh-far'),
      shinFar: q('shin-far'),
      footFar: q('foot-far'),
      thighNear: q('thigh-near'),
      shinNear: q('shin-near'),
      footNear: q('foot-near'),
      muscleQuad: q('muscle-quad'),
      muscleQuadFill: q('muscle-quad-fill'),
      muscleHam: q('muscle-ham'),
      muscleHamFill: q('muscle-ham-fill'),
      muscleCalf: q('muscle-calf'),
      muscleCalfFill: q('muscle-calf-fill'),
      muscleTib: q('muscle-tib'),
      muscleTibFill: q('muscle-tib-fill'),
      cableThigh: q('cable-thigh'),
      cableCalf: q('cable-calf'),
      cameraLed: q('camera-led'),
      cameraRayTop: q('camera-ray-top'),
      cameraRayBot: q('camera-ray-bot'),
      visualRef: q('visual-ref'),
      eyeWhite: q('eye-white'),
      eyePupil: q('eye-pupil'),
      pencil: q('pencil'),
      step3Onset: q('step3-onset'),
      pulseQuad: q('pulse-quad'),
      pulseQuadR1: q('pulse-quad-r1'),
      pulseQuadR2: q('pulse-quad-r2'),
      pulseCalf: q('pulse-calf'),
      pulseCalfR1: q('pulse-calf-r1'),
      pulseCalfR2: q('pulse-calf-r2'),
      traceCursor: q('trace-cursor'),
      traceDot: q('trace-dot'),
    };

    // Build treadmill belt cleats once in setup()
    this.cleatCount = 16;
    this.cleatSpacing = 36;
    this.cleats = [];
    const ns = 'http://www.w3.org/2000/svg';
    if (this.el.beltCleats) {
      this.el.beltCleats.textContent = '';
      for (let i = 0; i < this.cleatCount; i++) {
        const rect = document.createElementNS(ns, 'rect');
        rect.setAttribute('y', '774');
        rect.setAttribute('width', '14');
        rect.setAttribute('height', '6');
        rect.setAttribute('rx', '2');
        rect.setAttribute('fill', 'var(--sk-pale-border)');
        this.el.beltCleats.appendChild(rect);
        this.cleats.push(rect);
      }
    }

    // Biomechanical constants (slide pixels)
    this.STRIDE_PERIOD = 1.42; // seconds per full gait cycle
    this.STANCE_FRAC = 0.58;   // 58% stance, 42% swing
    this.STRIDE_HALF = 102;    // half-stride foot travel on belt (+/-102 px)
    this.HIP_X = 1350;
    this.HIP_Y_BASE = 516;
    this.BELT_Y = 774;
    this.L_THIGH = 126;
    this.L_SHIN = 122;
    this.ANKLE_H = 12;         // ankle height above sole
    this.ROLLER_R = 19;

    // Linear belt speed matching planted foot velocity exactly (px/s)
    this.BELT_SPEED = (2 * this.STRIDE_HALF) / (this.STANCE_FRAC * this.STRIDE_PERIOD);
  },

  step(n, api) {
    this.stepNum = n;
  },

  // Smooth hermite interpolation
  smoothstep(x) {
    const c = Math.max(0, Math.min(1, x));
    return c * c * (3 - 2 * c);
  },

  // Asymmetric physiological burst envelope (sharp onset, smooth decay)
  burstEnvelope(phase, onset, peak, end) {
    let d = (phase - onset + 1) % 1;
    const rise = (peak - onset + 1) % 1;
    const total = (end - onset + 1) % 1;
    if (d > total) return 0;
    if (d < rise) {
      return this.smoothstep(d / rise);
    }
    return 1 - this.smoothstep((d - rise) / (total - rise));
  },

  // Compute ankle position, foot pitch, and 2-bone IK for a leg at gait phase u in [0,1)
  solveLeg(u, hipX, hipY) {
    const S = this.STANCE_FRAC;
    const H = this.STRIDE_HALF;
    let fx, fy, footAngle;

    if (u < S) {
      // Stance phase: foot planted and moving backward with belt at constant speed
      const p = u / S; // 0 = heel strike, 1 = toe off
      fx = hipX + H * (1 - 2 * p);
      // Slight heel-strike & toe-off vertical arch so heel/toe rolls cleanly on belt
      let lift = 0;
      if (p < 0.14) {
        const k = 1 - p / 0.14;
        footAngle = -18 * k;
        lift = 4 * k;
      } else if (p > 0.72) {
        const k = (p - 0.72) / 0.28;
        footAngle = 26 * k;
        lift = 10 * k * k;
      } else {
        footAngle = 0;
      }
      fy = this.BELT_Y - this.ANKLE_H - lift;
    } else {
      // Swing phase: smooth forward carry with knee clearance
      const p = (u - S) / (1 - S);
      const ease = 0.5 - 0.5 * Math.cos(Math.PI * p);
      fx = hipX + H * (-1 + 2 * ease);
      const arc = Math.sin(Math.PI * p);
      fy = this.BELT_Y - this.ANKLE_H - 42 * arc;
      // Dorsiflex during swing, prepare for heel strike
      footAngle = 26 * (1 - p) * (1 - p) - 18 * p * p;
    }

    // 2-bone analytical IK (knee bends forward -> +x direction)
    const dx = fx - hipX;
    const dy = fy - hipY;
    const maxReach = this.L_THIGH + this.L_SHIN - 2;
    const dist = Math.min(maxReach, Math.max(40, Math.hypot(dx, dy)));
    const baseAngle = Math.atan2(dy, dx);

    const cosA = (this.L_THIGH * this.L_THIGH + dist * dist - this.L_SHIN * this.L_SHIN) / (2 * this.L_THIGH * dist);
    const angleA = Math.acos(Math.max(-1, Math.min(1, cosA)));

    // Knee bends forward (+x), so thigh angle is less than baseAngle (rotated CCW toward +x)
    const thighRad = baseAngle - angleA;
    const kx = hipX + this.L_THIGH * Math.cos(thighRad);
    const ky = hipY + this.L_THIGH * Math.sin(thighRad);
    const shinRad = Math.atan2(fy - ky, fx - kx);

    // SVG leg parts are drawn pointing straight down (+y = pi/2), so convert to degrees relative to +y
    const thighDeg = (thighRad - Math.PI / 2) * (180 / Math.PI);
    const shinDeg = (shinRad - Math.PI / 2) * (180 / Math.PI);

    return { kx, ky, fx, fy, thighDeg, shinDeg, thighRad, shinRad, footAngle };
  },

  // Transform a local point on a rotated segment into SVG world coordinates
  localToWorld(ox, oy, deg, lx, ly) {
    const r = deg * (Math.PI / 180);
    const c = Math.cos(r);
    const s = Math.sin(r);
    return {
      x: ox + lx * c - ly * s,
      y: oy + lx * s + ly * c,
    };
  },

  draw(api, t, dt) {
    const el = this.el;
    if (!el || !el.walker) return;

    const T = this.STRIDE_PERIOD;
    const uNear = ((t / T) % 1 + 1) % 1;
    const uFar = (uNear + 0.5) % 1;

    // 1. Treadmill belt cleats & rotating rollers (exact match to planted foot speed)
    const totalSpan = this.cleatCount * this.cleatSpacing;
    const beltShift = (t * this.BELT_SPEED) % totalSpan;
    for (let i = 0; i < this.cleatCount; i++) {
      let x = 1100 + ((i * this.cleatSpacing - beltShift) % totalSpan + totalSpan) % totalSpan;
      el.beltCleats && this.cleats[i].setAttribute('x', x.toFixed(1));
    }
    const rollerDeg = -((t * this.BELT_SPEED) / this.ROLLER_R) * (180 / Math.PI);
    el.rollerRear.setAttribute('transform', `translate(1102 794) rotate(${rollerDeg.toFixed(1)})`);
    el.rollerFront.setAttribute('transform', `translate(1612 794) rotate(${rollerDeg.toFixed(1)})`);

    // 2. Walker vertical center-of-mass bobbing (double gait frequency) & quiet breathing
    const hipBob = -7 * Math.cos(4 * Math.PI * uNear);
    const hipX = this.HIP_X;
    const hipY = this.HIP_Y_BASE + hipBob;

    // Quiet independent breathing rhythm (~3.9 s period)
    const breath = Math.sin((2 * Math.PI * t) / 3.9);
    const torsoTilt = 4.5 + 1.4 * Math.sin(4 * Math.PI * uNear);
    const breathScaleX = 1 + 0.014 * breath;
    const breathScaleY = 1 + 0.008 * breath;

    el.upperBody.setAttribute(
      'transform',
      `translate(${hipX.toFixed(1)} ${hipY.toFixed(1)}) rotate(${torsoTilt.toFixed(2)})`
    );
    el.torso.setAttribute('transform', `scale(${breathScaleX.toFixed(4)} ${breathScaleY.toFixed(4)})`);

    // Head stabilizes against torso tilt
    const headCounter = -torsoTilt * 0.65 + 1.2 * Math.sin(2 * Math.PI * uNear);
    el.head.setAttribute('transform', `translate(2 -224) rotate(${headCounter.toFixed(2)})`);

    // 3. Solve Near & Far Legs via exact 2-bone IK
    const near = this.solveLeg(uNear, hipX, hipY);
    const far = this.solveLeg(uFar, hipX + 5, hipY);

    el.thighNear.setAttribute(
      'transform',
      `translate(${hipX.toFixed(1)} ${hipY.toFixed(1)}) rotate(${near.thighDeg.toFixed(2)})`
    );
    el.shinNear.setAttribute(
      'transform',
      `translate(${near.kx.toFixed(1)} ${near.ky.toFixed(1)}) rotate(${near.shinDeg.toFixed(2)})`
    );
    el.footNear.setAttribute(
      'transform',
      `translate(${near.fx.toFixed(1)} ${near.fy.toFixed(1)}) rotate(${near.footAngle.toFixed(2)})`
    );

    el.thighFar.setAttribute(
      'transform',
      `translate(${(hipX + 5).toFixed(1)} ${hipY.toFixed(1)}) rotate(${far.thighDeg.toFixed(2)})`
    );
    el.shinFar.setAttribute(
      'transform',
      `translate(${far.kx.toFixed(1)} ${far.ky.toFixed(1)}) rotate(${far.shinDeg.toFixed(2)})`
    );
    el.footFar.setAttribute(
      'transform',
      `translate(${far.fx.toFixed(1)} ${far.fy.toFixed(1)}) rotate(${far.footAngle.toFixed(2)})`
    );

    // 4. Natural opposing arm swing
    const shoulderOffsetY = -148;
    const armPhase = Math.sin(2 * Math.PI * (uNear + 0.08));
    const nearArmDeg = 24 * armPhase;
    const nearForearmDeg = -22 - 16 * Math.max(0, -armPhase);
    const farArmDeg = -24 * armPhase;
    const farForearmDeg = -22 - 16 * Math.max(0, armPhase);

    const shNearX = hipX - 4 + torsoTilt * 1.4;
    const shNearY = hipY + shoulderOffsetY;
    const shFarX = hipX + 8 + torsoTilt * 1.4;
    const shFarY = hipY + shoulderOffsetY;

    el.armNear.setAttribute(
      'transform',
      `translate(${shNearX.toFixed(1)} ${shNearY.toFixed(1)}) rotate(${nearArmDeg.toFixed(2)})`
    );
    el.forearmNear.setAttribute('transform', `translate(0 86) rotate(${nearForearmDeg.toFixed(2)})`);

    el.armFar.setAttribute(
      'transform',
      `translate(${shFarX.toFixed(1)} ${shFarY.toFixed(1)}) rotate(${farArmDeg.toFixed(2)})`
    );
    el.forearmFar.setAttribute('transform', `translate(0 84) rotate(${farForearmDeg.toFixed(2)})`);

    // 5. Muscle contraction cycle (muscles swell & darken in turn and fade again)
    // Quadriceps fires sharply at heel strike / loading response (u ~ 0.94..0.22)
    const quadAct = this.burstEnvelope(uNear, 0.94, 0.03, 0.24);
    // Calf (gastrocnemius) fires sharply at mid-to-late stance push-off (u ~ 0.26..0.54)
    const calfAct = this.burstEnvelope(uNear, 0.26, 0.36, 0.56);
    // Hamstring & tibialis subtle supporting contractions
    const hamAct = this.burstEnvelope(uNear, 0.76, 0.86, 0.98);
    const tibAct = this.burstEnvelope(uNear, 0.58, 0.70, 0.90);

    // Quad bulge & color shift to accent orange when active
    const quadSX = 1 + 0.22 * quadAct;
    const quadSY = 1 + 0.05 * quadAct;
    el.muscleQuad.setAttribute('transform', `translate(10 68) scale(${quadSX.toFixed(3)} ${quadSY.toFixed(3)})`);
    el.muscleQuadFill.setAttribute('fill', quadAct > 0.35 ? 'var(--sk-accent)' : 'var(--sk-blue-mid)');
    el.muscleQuadFill.setAttribute('opacity', (0.62 + 0.38 * quadAct).toFixed(2));

    // Calf bulge & color shift to accent orange when active
    const calfSX = 1 + 0.24 * calfAct;
    const calfSY = 1 + 0.05 * calfAct;
    el.muscleCalf.setAttribute('transform', `translate(-10 44) scale(${calfSX.toFixed(3)} ${calfSY.toFixed(3)})`);
    el.muscleCalfFill.setAttribute('fill', calfAct > 0.35 ? 'var(--sk-accent)' : 'var(--sk-blue-mid)');
    el.muscleCalfFill.setAttribute('opacity', (0.62 + 0.38 * calfAct).toFixed(2));

    // Hamstring & tibialis subtle tone change
    el.muscleHam.setAttribute('transform', `translate(-12 68) scale(${(1 + 0.1 * hamAct).toFixed(3)} 1)`);
    el.muscleHamFill.setAttribute('fill', hamAct > 0.4 ? 'var(--sk-blue-band)' : 'var(--sk-pale-strong)');
    el.muscleTib.setAttribute('transform', `translate(8 46) scale(${(1 + 0.1 * tibAct).toFixed(3)} 1)`);
    el.muscleTibFill.setAttribute('fill', tibAct > 0.4 ? 'var(--sk-blue-mid)' : 'var(--sk-pale-strong)');

    // 6. Dynamic EMG cables from thigh & calf electrodes to waist telemetry pack
    const packPt = this.localToWorld(hipX, hipY, torsoTilt, -38, -14);
    const thighElec = this.localToWorld(hipX, hipY, near.thighDeg, 10, 66);
    const calfElec = this.localToWorld(near.kx, near.ky, near.shinDeg, -11, 40);

    const sway = 8 * Math.sin(2 * Math.PI * uNear);
    const cThighX = (packPt.x + thighElec.x) * 0.5 - 26 + sway * 0.5;
    const cThighY = (packPt.y + thighElec.y) * 0.5 + 16;
    el.cableThigh.setAttribute(
      'd',
      `M${thighElec.x.toFixed(1)} ${thighElec.y.toFixed(1)} Q${cThighX.toFixed(1)} ${cThighY.toFixed(1)} ${packPt.x.toFixed(1)} ${packPt.y.toFixed(1)}`
    );

    const cCalfX = (packPt.x + calfElec.x) * 0.5 - 42 + sway;
    const cCalfY = (packPt.y + calfElec.y) * 0.5 + 24;
    el.cableCalf.setAttribute(
      'd',
      `M${calfElec.x.toFixed(1)} ${calfElec.y.toFixed(1)} Q${cCalfX.toFixed(1)} ${cCalfY.toFixed(1)} ${packPt.x.toFixed(1)} ${packPt.y.toFixed(1)}`
    );

    // 7. Quiet independent hardware LEDs (camera & telemetry pack)
    const camPulse = 0.45 + 0.55 * (0.5 + 0.5 * Math.sin((2 * Math.PI * t) / 2.1));
    el.cameraLed.setAttribute('opacity', camPulse.toFixed(2));
    const telPulse = 0.4 + 0.6 * (0.5 + 0.5 * Math.sin((2 * Math.PI * t) / 1.65));
    el.telemetryLed.setAttribute('opacity', telPulse.toFixed(2));

    // 8. Step 2: Visual reference (eye + hand-placed mark on paper trace)
    // Strictly hidden before Step 2
    const stepStarted = typeof api.stepStarted === 'number' ? api.stepStarted : 0;
    const elapsed = Math.max(0, t - stepStarted);

    if (this.stepNum < 2) {
      el.visualRef.setAttribute('visibility', 'hidden');
      el.visualRef.setAttribute('opacity', '0');
    } else {
      const refAlpha = this.stepNum === 2 ? this.smoothstep(elapsed / 0.5) : 1;
      el.visualRef.setAttribute('visibility', 'visible');
      el.visualRef.setAttribute('opacity', refAlpha.toFixed(3));

      // Subtle natural eye blink every ~4.6 s & gentle focus micro-motion toward mark
      const blinkCycle = (t % 4.6) / 4.6;
      const blinkSY = blinkCycle > 0.95 ? 0.15 + 0.85 * Math.abs((blinkCycle - 0.975) / 0.025) : 1;
      el.eyeWhite.setAttribute('transform', `scale(1 ${blinkSY.toFixed(3)})`);
      const lookX = 6 + 1.5 * Math.sin(t * 1.4);
      el.eyePupil.setAttribute('transform', `translate(${lookX.toFixed(2)} 0) scale(1 ${blinkSY.toFixed(3)})`);

      // Subtle pencil settle on Step 2 entry
      const pencilLift = this.stepNum === 2 ? (1 - refAlpha) * 14 : 0;
      el.pencil.setAttribute('transform', `translate(850 ${(704 - pencilLift).toFixed(1)}) rotate(28)`);
    }

    // 9. Step 3: Local-change onset pulses on active muscles + synchronized trace marker
    // Strictly hidden before Step 3
    if (this.stepNum < 3) {
      el.step3Onset.setAttribute('visibility', 'hidden');
      el.step3Onset.setAttribute('opacity', '0');
      el.traceCursor.setAttribute('visibility', 'hidden');
      el.traceCursor.setAttribute('opacity', '0');
    } else {
      const s3Alpha = this.smoothstep(elapsed / 0.45);
      el.step3Onset.setAttribute('visibility', 'visible');
      el.step3Onset.setAttribute('opacity', s3Alpha.toFixed(3));

      // Position & pulse quad onset ring right at thigh electrode
      el.pulseQuad.setAttribute('transform', `translate(${thighElec.x.toFixed(1)} ${thighElec.y.toFixed(1)})`);
      el.pulseQuad.setAttribute('opacity', (quadAct * 0.95).toFixed(3));
      el.pulseQuadR1.setAttribute('r', (18 + 14 * quadAct).toFixed(1));
      el.pulseQuadR2.setAttribute('r', (28 + 20 * quadAct).toFixed(1));

      // Position & pulse calf onset ring right at calf electrode
      el.pulseCalf.setAttribute('transform', `translate(${calfElec.x.toFixed(1)} ${calfElec.y.toFixed(1)})`);
      el.pulseCalf.setAttribute('opacity', (calfAct * 0.95).toFixed(3));
      el.pulseCalfR1.setAttribute('r', (16 + 14 * calfAct).toFixed(1));
      el.pulseCalfR2.setAttribute('r', (26 + 18 * calfAct).toFixed(1));

      // Synchronized trace onset pulse highlighting the rapid local change at burst start
      const burstPulse = Math.max(quadAct, calfAct);
      el.traceCursor.setAttribute('visibility', 'visible');
      el.traceCursor.setAttribute('opacity', (s3Alpha * (0.35 + 0.65 * burstPulse)).toFixed(3));
      el.traceDot.setAttribute('r', (5.5 + 3.5 * burstPulse).toFixed(1));
    }
  },

  dispose() {
    this.el = null;
    this.cleats = null;
  },
});

JSON
FILE: layout.json
{
  "p1": { "x": 108, "y": 246, "w": 920 },
  "p2": { "x": 108, "y": 420, "w": 980 },
  "p3": { "x": 108, "y": 488, "w": 920 }
}
