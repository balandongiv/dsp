JavaScript
FILE: scene.svg.js
const ART = `<svg id="why-preprocessing-svg" viewBox="0 236 1920 628" width="1920" height="628" xmlns="http://www.w3.org/2000/svg">
  <defs>
    <clipPath id="why-preprocessing-clip-scene">
      <rect x="0" y="236" width="1920" height="628"/>
    </clipPath>
    <clipPath id="why-preprocessing-clip-hip-inset">
      <circle cx="812" cy="560" r="62"/>
    </clipPath>
    <clipPath id="why-preprocessing-clip-wrist-inset">
      <circle cx="1228" cy="475" r="66"/>
    </clipPath>
  </defs>

  <g clip-path="url(#why-preprocessing-clip-scene)">
    <!-- Layer 1: Sky & Distant Park Horizon -->
    <g id="why-preprocessing-sky">
      <rect x="0" y="236" width="1920" height="524" fill="#f2f6fb"/>
      <path d="M0 645 Q280 612 560 638 T1120 632 T1680 618 T1920 634 V760 H0 Z" fill="var(--sk-pale)" stroke="var(--sk-pale-border)" stroke-width="2.5"/>
      <path d="M0 692 Q340 668 680 688 T1360 676 T1920 686 V760 H0 Z" fill="var(--sk-pale-strong)" stroke="var(--sk-pale-border)" stroke-width="2.5"/>
    </g>

    <!-- Quiet motion: slow drifting flat clouds -->
    <g id="why-preprocessing-clouds">
      <g id="why-preprocessing-cloud-1" transform="translate(260 286)">
        <path d="M-56 14 H58 C72 14 78 2 68 -8 C62 -14 52 -13 46 -11 C40 -26 20 -34 2 -28 C-10 -24 -16 -16 -20 -10 C-32 -14 -46 -8 -48 4 C-56 4 -62 14 -56 14 Z" fill="var(--sk-card)" stroke="var(--sk-pale-border)" stroke-width="2.5" stroke-linejoin="round"/>
      </g>
      <g id="why-preprocessing-cloud-2" transform="translate(940 272)">
        <path d="M-68 16 H70 C84 16 90 2 78 -8 C70 -14 58 -12 52 -10 C44 -28 22 -38 0 -30 C-14 -25 -22 -14 -26 -8 C-40 -14 -56 -6 -58 6 C-68 6 -74 16 -68 16 Z" fill="var(--sk-card)" stroke="var(--sk-pale-border)" stroke-width="2.5" stroke-linejoin="round"/>
      </g>
      <g id="why-preprocessing-cloud-3" transform="translate(1580 294)">
        <path d="M-48 12 H50 C62 12 66 2 58 -6 C52 -12 44 -11 38 -9 C32 -22 14 -28 0 -22 C-10 -18 -16 -10 -20 -6 C-30 -10 -40 -4 -42 4 C-48 4 -54 12 -48 12 Z" fill="var(--sk-card)" stroke="var(--sk-pale-border)" stroke-width="2.5" stroke-linejoin="round"/>
      </g>
    </g>

    <!-- Far parallax trees -->
    <g id="why-preprocessing-far-trees">
      <g id="why-preprocessing-far-tree-1" transform="translate(180 688)">
        <rect x="-7" y="-56" width="14" height="58" rx="3" fill="var(--sk-pale-border)"/>
        <path d="M-44 -48 C-54 -72 -38 -102 -12 -106 C-2 -122 24 -120 34 -102 C56 -96 60 -66 42 -48 Z" fill="var(--sk-pale-strong)" stroke="var(--sk-pale-border)" stroke-width="2.5" stroke-linejoin="round"/>
      </g>
      <g id="why-preprocessing-far-tree-2" transform="translate(640 684)">
        <rect x="-8" y="-66" width="16" height="68" rx="3" fill="var(--sk-pale-border)"/>
        <path d="M-52 -56 C-62 -86 -42 -118 -14 -122 C2 -140 34 -136 42 -114 C64 -106 66 -74 48 -56 Z" fill="var(--sk-pale-strong)" stroke="var(--sk-pale-border)" stroke-width="2.5" stroke-linejoin="round"/>
      </g>
      <g id="why-preprocessing-far-tree-3" transform="translate(1190 682)">
        <rect x="-7" y="-54" width="14" height="56" rx="3" fill="var(--sk-pale-border)"/>
        <path d="M-46 -46 C-54 -72 -36 -98 -10 -102 C4 -118 30 -114 38 -96 C56 -88 58 -62 40 -46 Z" fill="var(--sk-pale-strong)" stroke="var(--sk-pale-border)" stroke-width="2.5" stroke-linejoin="round"/>
      </g>
      <g id="why-preprocessing-far-tree-4" transform="translate(1720 686)">
        <rect x="-8" y="-62" width="16" height="64" rx="3" fill="var(--sk-pale-border)"/>
        <path d="M-48 -54 C-58 -80 -40 -112 -12 -116 C2 -134 32 -130 40 -108 C60 -100 62 -70 44 -54 Z" fill="var(--sk-pale-strong)" stroke="var(--sk-pale-border)" stroke-width="2.5" stroke-linejoin="round"/>
      </g>
    </g>

    <!-- Park fence rail (tiled posts populated in setup) -->
    <g id="why-preprocessing-park-fence">
      <line x1="0" y1="718" x2="1920" y2="718" stroke="var(--sk-pale-border)" stroke-width="3.5"/>
      <line x1="0" y1="742" x2="1920" y2="742" stroke="var(--sk-pale-border)" stroke-width="3"/>
      <g id="why-preprocessing-fence-posts"></g>
    </g>

    <!-- Layer 2: Midground Park Scenery (glides past at walking speed) -->
    <g id="why-preprocessing-tree-a" transform="translate(460 752)">
      <ellipse cx="4" cy="4" rx="74" ry="11" fill="var(--sk-pale-strong)"/>
      <path d="M-16 0 L-12 -148 L12 -148 L18 0 Z" fill="var(--sk-pale-strong)" stroke="var(--sk-blue-line)" stroke-width="4" stroke-linejoin="round"/>
      <path d="M-10 -112 L-38 -154 M10 -124 L36 -160 M-4 -24 L-4 -88 M5 -46 L5 -114" fill="none" stroke="var(--sk-blue-line)" stroke-width="2.5" stroke-linecap="round"/>
      <path d="M-86 -142 C-112 -174 -96 -232 -54 -244 C-44 -288 10 -306 48 -282 C88 -284 114 -244 98 -204 C118 -176 98 -134 62 -136 C42 -124 -38 -124 -64 -136 Z" fill="var(--sk-pale)" stroke="var(--sk-blue-line)" stroke-width="4" stroke-linejoin="round"/>
      <path d="M12 -286 C52 -284 96 -252 94 -206 C112 -180 94 -138 60 -138 C36 -130 6 -132 -8 -144 C26 -166 44 -226 12 -286 Z" fill="var(--sk-pale-strong)"/>
      <path d="M-54 -198 C-40 -212 -18 -212 -6 -196 M18 -226 C34 -238 56 -234 66 -218 M-26 -156 C-12 -166 10 -164 22 -152" fill="none" stroke="var(--sk-pale-border)" stroke-width="2.5" stroke-linecap="round"/>
      <path d="M-30 2 L-24 -10 L-18 2 M20 2 L25 -12 L31 2" fill="none" stroke="var(--sk-blue-line)" stroke-width="2.5" stroke-linecap="round" stroke-linejoin="round"/>
    </g>

    <g id="why-preprocessing-tree-b" transform="translate(1540 752)">
      <ellipse cx="0" cy="4" rx="68" ry="10" fill="var(--sk-pale-strong)"/>
      <path d="M-14 0 L-10 -164 L10 -164 L15 0 Z" fill="var(--sk-pale-strong)" stroke="var(--sk-blue-line)" stroke-width="4" stroke-linejoin="round"/>
      <path d="M-8 -124 L-32 -166 M8 -134 L34 -172 M-2 -30 L-2 -96" fill="none" stroke="var(--sk-blue-line)" stroke-width="2.5" stroke-linecap="round"/>
      <path d="M-74 -158 C-98 -194 -82 -254 -40 -268 C-26 -310 26 -314 52 -278 C88 -270 102 -224 84 -188 C94 -160 72 -136 42 -140 C16 -130 -44 -134 -74 -158 Z" fill="var(--sk-pale)" stroke="var(--sk-blue-line)" stroke-width="4" stroke-linejoin="round"/>
      <path d="M20 -296 C54 -286 92 -246 82 -192 C90 -164 70 -140 42 -142 C18 -136 0 -140 -6 -152 C28 -176 42 -236 20 -296 Z" fill="var(--sk-pale-strong)"/>
      <path d="M-44 -216 C-28 -228 -8 -226 4 -212 M22 -244 C36 -254 54 -248 62 -232" fill="none" stroke="var(--sk-pale-border)" stroke-width="2.5" stroke-linecap="round"/>
      <path d="M-26 2 L-21 -9 L-16 2 M16 2 L22 -11 L27 2" fill="none" stroke="var(--sk-blue-line)" stroke-width="2.5" stroke-linecap="round" stroke-linejoin="round"/>
    </g>

    <!-- Classic Park Bench -->
    <g id="why-preprocessing-bench" transform="translate(880 752)">
      <ellipse cx="0" cy="4" rx="108" ry="9" fill="var(--sk-pale-strong)"/>
      <!-- Cast-iron legs and armrests -->
      <path d="M-82 0 L-76 -46 L-82 -102 M82 0 L76 -46 L82 -102" fill="none" stroke="var(--sk-navy)" stroke-width="4.5" stroke-linecap="round" stroke-linejoin="round"/>
      <path d="M-94 -58 C-94 -70 -76 -70 -76 -58 V-46 H-90 M94 -58 C94 -70 76 -70 76 -58 V-46 H90" fill="none" stroke="var(--sk-navy)" stroke-width="3.5" stroke-linecap="round"/>
      <line x1="-74" y1="-22" x2="74" y2="-22" stroke="var(--sk-blue-line)" stroke-width="3"/>
      <!-- Backrest wooden slats -->
      <rect x="-98" y="-102" width="196" height="14" rx="4" fill="var(--sk-pale)" stroke="var(--sk-blue-line)" stroke-width="3.5"/>
      <rect x="-98" y="-82" width="196" height="14" rx="4" fill="var(--sk-pale)" stroke="var(--sk-blue-line)" stroke-width="3.5"/>
      <!-- Seat wooden slats -->
      <rect x="-102" y="-50" width="204" height="15" rx="4" fill="var(--sk-pale-strong)" stroke="var(--sk-blue-line)" stroke-width="3.5"/>
      <!-- Bolts on slats -->
      <circle cx="-78" cy="-95" r="2.5" fill="var(--sk-navy)"/>
      <circle cx="78" cy="-95" r="2.5" fill="var(--sk-navy)"/>
      <circle cx="-78" cy="-75" r="2.5" fill="var(--sk-navy)"/>
      <circle cx="78" cy="-75" r="2.5" fill="var(--sk-navy)"/>
      <circle cx="-78" cy="-42" r="2.5" fill="var(--sk-navy)"/>
      <circle cx="78" cy="-42" r="2.5" fill="var(--sk-navy)"/>
      <!-- Base feet -->
      <rect x="-89" y="-4" width="14" height="6" rx="2" fill="var(--sk-navy)"/>
      <rect x="75" y="-4" width="14" height="6" rx="2" fill="var(--sk-navy)"/>
    </g>

    <!-- Park Lamp Post A -->
    <g id="why-preprocessing-lamp-a" transform="translate(1220 752)">
      <ellipse cx="0" cy="4" rx="28" ry="6" fill="var(--sk-pale-strong)"/>
      <path d="M-16 0 L-12 -36 H12 L16 0 Z" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="3.5" stroke-linejoin="round"/>
      <rect x="-5" y="-282" width="10" height="248" rx="3" fill="var(--sk-blue-line)" stroke="var(--sk-navy)" stroke-width="3.5"/>
      <rect x="-10" y="-240" width="20" height="7" rx="3" fill="var(--sk-navy)"/>
      <rect x="-11" y="-42" width="22" height="8" rx="3" fill="var(--sk-navy)"/>
      <!-- Lantern housing -->
      <polygon points="-14,-282 14,-282 22,-324 -22,-324" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="3.5" stroke-linejoin="round"/>
      <line x1="-6" y1="-282" x2="-9" y2="-324" stroke="var(--sk-pale-border)" stroke-width="2.5"/>
      <line x1="6" y1="-282" x2="9" y2="-324" stroke="var(--sk-pale-border)" stroke-width="2.5"/>
      <circle cx="0" cy="-304" r="6" fill="var(--sk-pale)" stroke="var(--sk-blue-line)" stroke-width="2"/>
      <polygon points="-26,-324 26,-324 14,-338 -14,-338" fill="var(--sk-navy)" stroke="var(--sk-navy)" stroke-width="2.5" stroke-linejoin="round"/>
      <circle cx="0" cy="-344" r="5" fill="var(--sk-navy)"/>
    </g>

    <!-- Park Lamp Post B -->
    <g id="why-preprocessing-lamp-b" transform="translate(180 752)">
      <ellipse cx="0" cy="4" rx="28" ry="6" fill="var(--sk-pale-strong)"/>
      <path d="M-16 0 L-12 -36 H12 L16 0 Z" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="3.5" stroke-linejoin="round"/>
      <rect x="-5" y="-282" width="10" height="248" rx="3" fill="var(--sk-blue-line)" stroke="var(--sk-navy)" stroke-width="3.5"/>
      <rect x="-10" y="-240" width="20" height="7" rx="3" fill="var(--sk-navy)"/>
      <rect x="-11" y="-42" width="22" height="8" rx="3" fill="var(--sk-navy)"/>
      <polygon points="-14,-282 14,-282 22,-324 -22,-324" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="3.5" stroke-linejoin="round"/>
      <line x1="-6" y1="-282" x2="-9" y2="-324" stroke="var(--sk-pale-border)" stroke-width="2.5"/>
      <line x1="6" y1="-282" x2="9" y2="-324" stroke="var(--sk-pale-border)" stroke-width="2.5"/>
      <circle cx="0" cy="-304" r="6" fill="var(--sk-pale)" stroke="var(--sk-blue-line)" stroke-width="2"/>
      <polygon points="-26,-324 26,-324 14,-338 -14,-338" fill="var(--sk-navy)" stroke="var(--sk-navy)" stroke-width="2.5" stroke-linejoin="round"/>
      <circle cx="0" cy="-344" r="5" fill="var(--sk-navy)"/>
    </g>

    <!-- Park Shrubs -->
    <g id="why-preprocessing-shrub-a" transform="translate(655 752)">
      <path d="M-54 0 C-58 -24 -40 -42 -18 -38 C-8 -56 22 -56 30 -36 C48 -38 60 -20 52 0 Z" fill="var(--sk-pale-strong)" stroke="var(--sk-blue-line)" stroke-width="3.5" stroke-linejoin="round"/>
      <path d="M-28 -16 C-18 -24 -4 -24 4 -14 M16 -22 C26 -28 36 -24 40 -14" fill="none" stroke="var(--sk-pale-border)" stroke-width="2.5" stroke-linecap="round"/>
    </g>

    <g id="why-preprocessing-shrub-b" transform="translate(1740 752)">
      <path d="M-46 0 C-50 -20 -34 -36 -14 -32 C-4 -48 20 -46 28 -30 C44 -32 52 -16 46 0 Z" fill="var(--sk-pale-strong)" stroke="var(--sk-blue-line)" stroke-width="3.5" stroke-linejoin="round"/>
      <path d="M-22 -14 C-14 -20 -2 -20 6 -12 M14 -18 C22 -24 32 -20 36 -12" fill="none" stroke="var(--sk-pale-border)" stroke-width="2.5" stroke-linecap="round"/>
    </g>

    <!-- Layer 3: Park Path Surface -->
    <g id="why-preprocessing-path">
      <!-- Upper curbstone -->
      <rect x="0" y="748" width="1920" height="14" fill="var(--sk-pale-strong)" stroke="var(--sk-blue-line)" stroke-width="3"/>
      <!-- Main paved walkway -->
      <rect x="0" y="762" width="1920" height="82" fill="var(--sk-pale)"/>
      <line x1="0" y1="844" x2="1920" y2="844" stroke="var(--sk-blue-line)" stroke-width="3.5"/>
      <!-- Bottom verge -->
      <rect x="0" y="844" width="1920" height="20" fill="var(--sk-pale-strong)"/>
      <!-- Gliding paving seams populated in setup -->
      <g id="why-preprocessing-path-marks"></g>
    </g>

    <!-- Layer 4: Hero Walker (500 px high: head top y=315, shoe soles y=815, centered at x=1005) -->
    <g id="why-preprocessing-walker-shadow">
      <ellipse id="why-preprocessing-shadow-ellipse" cx="1005" cy="818" rx="84" ry="12" fill="var(--sk-pale-strong)"/>
    </g>

    <!-- Walker root positioned at hip pivot (1005, 558) -->
    <g id="why-preprocessing-walker-root" transform="translate(1005 558)">
      <!-- Far-side Back Arm (pivot at shoulder (2, -134)) -->
      <g id="why-preprocessing-back-arm" transform="translate(2 -134)">
        <path d="M-15 -8 C-16 26 -14 62 -11 86 L12 86 C15 62 17 26 14 -8 C10 -18 -11 -18 -15 -8 Z" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="4" stroke-linejoin="round"/>
        <line x1="0" y1="10" x2="0" y2="74" stroke="var(--sk-navy)" stroke-width="2" opacity="0.45"/>
        <!-- Back Forearm (pivot at elbow (0, 84)) -->
        <g id="why-preprocessing-back-forearm" transform="translate(0 84)">
          <path d="M-11 -4 L-9 72 L9 72 L11 -4 Z" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="4" stroke-linejoin="round"/>
          <rect x="-11" y="64" width="22" height="10" rx="3" fill="var(--sk-blue-deep)" stroke="var(--sk-navy)" stroke-width="2.5"/>
          <!-- Back Hand -->
          <path d="M-8 74 L-10 92 C-10 102 2 104 9 98 C13 94 12 82 9 74 Z" fill="#f2f6fb" stroke="var(--sk-navy)" stroke-width="3.5" stroke-linejoin="round"/>
        </g>
      </g>

      <!-- Far-side Back Leg (pivot at hip (-2, 0)) -->
      <g id="why-preprocessing-back-leg" transform="translate(-2 0)">
        <path d="M-22 -8 L-18 118 L18 118 L24 -8 Z" fill="var(--sk-blue-deep)" stroke="var(--sk-navy)" stroke-width="4" stroke-linejoin="round"/>
        <!-- Back Shin (pivot at knee (0, 114)) -->
        <g id="why-preprocessing-back-shin" transform="translate(0 114)">
          <path d="M-17 -4 L-12 114 L14 114 L18 -4 Z" fill="var(--sk-blue-deep)" stroke="var(--sk-navy)" stroke-width="4" stroke-linejoin="round"/>
          <rect x="-14" y="102" width="30" height="12" rx="3" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="2.5"/>
          <!-- Back Shoe (pivot at ankle (0, 114)) -->
          <g id="why-preprocessing-back-shoe" transform="translate(0 114)">
            <path d="M-18 2 L14 2 L36 12 C48 16 52 24 46 28 L-20 28 C-24 24 -24 8 -18 2 Z" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="4" stroke-linejoin="round"/>
            <path d="M-20 22 H48 C48 27 44 29 38 29 H-18 C-21 29 -22 25 -20 22 Z" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="3" stroke-linejoin="round"/>
            <line x1="12" y1="8" x2="20" y2="12" stroke="var(--sk-card)" stroke-width="2.5" stroke-linecap="round"/>
            <line x1="20" y1="12" x2="28" y2="16" stroke="var(--sk-card)" stroke-width="2.5" stroke-linecap="round"/>
          </g>
        </g>
      </g>

      <!-- Torso & Pelvis (rocks with hipRockDeg) -->
      <g id="why-preprocessing-torso">
        <!-- Jacket / Sweater main silhouette -->
        <path d="M-36 -144 C-34 -160 -16 -166 8 -166 C28 -166 40 -154 42 -136 L44 -8 C44 6 32 14 14 14 L-24 14 C-38 14 -44 4 -42 -12 Z" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="4.5" stroke-linejoin="round"/>
        <!-- Two-tone back panel on jacket -->
        <path d="M-36 -144 C-34 -158 -22 -164 -8 -165 L-12 14 L-24 14 C-38 14 -44 4 -42 -12 Z" fill="var(--sk-blue-band)"/>
        <!-- Shirt collar & lapel -->
        <path d="M-12 -166 L10 -150 L26 -164" fill="none" stroke="var(--sk-card)" stroke-width="5" stroke-linecap="round" stroke-linejoin="round"/>
        <path d="M-14 -166 L10 -148 L28 -164" fill="none" stroke="var(--sk-navy)" stroke-width="3.5" stroke-linecap="round" stroke-linejoin="round"/>
        <!-- Front placket & buttons -->
        <line x1="28" y1="-152" x2="32" y2="-10" stroke="var(--sk-navy)" stroke-width="2.5"/>
        <circle cx="24" cy="-122" r="3" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2"/>
        <circle cx="25" cy="-88" r="3" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2"/>
        <circle cx="26" cy="-54" r="3" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2"/>
        <!-- Chest pocket -->
        <rect x="-2" y="-114" width="22" height="24" rx="3" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="2.5"/>
        <line x1="-2" y1="-106" x2="20" y2="-106" stroke="var(--sk-navy)" stroke-width="2.5"/>
        <!-- Waist belt -->
        <rect x="-41" y="-16" width="84" height="16" rx="4" fill="var(--sk-navy)"/>
        <rect x="24" y="-14" width="12" height="12" rx="2" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2"/>

        <!-- Hip Sensor clipped onto belt at (-20, -8) -->
        <g id="why-preprocessing-hip-sensor" transform="translate(-20 -8)">
          <rect x="-15" y="-13" width="30" height="24" rx="5" fill="var(--sk-accent-soft)" stroke="var(--sk-accent)" stroke-width="3.5"/>
          <rect x="-9" y="-7" width="18" height="12" rx="2" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2"/>
          <circle cx="0" cy="-1" r="2.8" fill="var(--sk-accent)"/>
          <line x1="-15" y1="-1" x2="-19" y2="-1" stroke="var(--sk-navy)" stroke-width="3" stroke-linecap="round"/>
        </g>

        <!-- Head & Neck (attached at top of torso (4, -166)) -->
        <g id="why-preprocessing-head" transform="translate(4 -166)">
          <!-- Neck -->
          <path d="M-14 6 L-12 -22 L12 -22 L14 6 Z" fill="#f2f6fb" stroke="var(--sk-navy)" stroke-width="4" stroke-linejoin="round"/>
          <!-- Head profile facing right -->
          <path d="M-24 -52 C-24 -76 -4 -84 14 -78 C28 -73 33 -58 32 -44 L38 -34 L31 -30 C31 -20 26 -14 14 -14 C-4 -14 -24 -26 -24 -52 Z" fill="#f2f6fb" stroke="var(--sk-navy)" stroke-width="4" stroke-linejoin="round"/>
          <!-- Hair -->
          <path d="M-26 -46 C-30 -66 -18 -84 4 -86 C20 -87 34 -76 34 -62 C22 -64 12 -62 4 -54 C-4 -46 -4 -36 -10 -34 C-14 -40 -22 -42 -26 -46 Z" fill="var(--sk-navy)" stroke="var(--sk-navy)" stroke-width="3" stroke-linejoin="round"/>
          <path d="M-14 -74 C-2 -80 14 -78 24 -70" fill="none" stroke="var(--sk-blue-line)" stroke-width="2.5" stroke-linecap="round"/>
          <!-- Ear -->
          <path d="M-10 -46 C-16 -46 -17 -34 -10 -33" fill="#f2f6fb" stroke="var(--sk-navy)" stroke-width="3" stroke-linecap="round"/>
          <!-- Face features: brow, eye, mouth -->
          <path d="M16 -54 L26 -54" stroke="var(--sk-navy)" stroke-width="2.5" stroke-linecap="round"/>
          <circle cx="21" cy="-46" r="3" fill="var(--sk-navy)"/>
          <path d="M22 -24 C26 -23 29 -24 31 -26" fill="none" stroke="var(--sk-navy)" stroke-width="2.5" stroke-linecap="round"/>
        </g>
      </g>

      <!-- Near-side Front Leg (pivot at hip (2, 0)) -->
      <g id="why-preprocessing-front-leg" transform="translate(2 0)">
        <path d="M-24 -8 L-20 118 L20 118 L26 -8 Z" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="4.5" stroke-linejoin="round"/>
        <!-- Trouser pocket & crease -->
        <path d="M8 6 C14 14 16 26 14 38" fill="none" stroke="var(--sk-navy)" stroke-width="2.5" stroke-linecap="round"/>
        <line x1="-2" y1="16" x2="-2" y2="104" stroke="var(--sk-blue-deep)" stroke-width="2.5" stroke-linecap="round"/>
        <!-- Front Shin (pivot at knee (0, 114)) -->
        <g id="why-preprocessing-front-shin" transform="translate(0 114)">
          <path d="M-18 -4 L-13 114 L15 114 L19 -4 Z" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="4.5" stroke-linejoin="round"/>
          <line x1="0" y1="12" x2="1" y2="96" stroke="var(--sk-blue-deep)" stroke-width="2.5" stroke-linecap="round"/>
          <rect x="-15" y="102" width="32" height="12" rx="3" fill="var(--sk-blue-deep)" stroke="var(--sk-navy)" stroke-width="2.5"/>
          <!-- Front Shoe (pivot at ankle (0, 114)) -->
          <g id="why-preprocessing-front-shoe" transform="translate(0 114)">
            <path d="M-19 2 L15 2 L38 12 C50 16 54 24 48 28 L-21 28 C-25 24 -25 8 -19 2 Z" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="4" stroke-linejoin="round"/>
            <path d="M-21 21 H50 C50 27 46 29 40 29 H-19 C-22 29 -23 25 -21 21 Z" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="3" stroke-linejoin="round"/>
            <path d="M-18 14 C-10 14 -6 18 -6 21" fill="none" stroke="var(--sk-navy)" stroke-width="2.5"/>
            <line x1="12" y1="8" x2="20" y2="12" stroke="var(--sk-card)" stroke-width="2.8" stroke-linecap="round"/>
            <line x1="19" y1="11" x2="27" y2="15" stroke="var(--sk-card)" stroke-width="2.8" stroke-linecap="round"/>
            <line x1="26" y1="14" x2="34" y2="18" stroke="var(--sk-card)" stroke-width="2.8" stroke-linecap="round"/>
          </g>
        </g>
      </g>

      <!-- Near-side Front Arm (pivot at shoulder (-2, -134)) -->
      <g id="why-preprocessing-front-arm" transform="translate(-2 -134)">
        <path d="M-17 -8 C-18 28 -15 64 -12 88 L13 88 C16 64 18 28 15 -8 C11 -20 -13 -20 -17 -8 Z" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="4.5" stroke-linejoin="round"/>
        <path d="M-14 -4 C-4 -10 8 -10 14 -4" fill="none" stroke="var(--sk-navy)" stroke-width="2.5" stroke-linecap="round"/>
        <line x1="-2" y1="14" x2="-2" y2="74" stroke="var(--sk-blue-band)" stroke-width="2.5" stroke-linecap="round"/>
        <!-- Front Forearm (pivot at elbow (0, 86)) -->
        <g id="why-preprocessing-front-forearm" transform="translate(0 86)">
          <path d="M-12 -4 L-10 74 L10 74 L12 -4 Z" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="4.5" stroke-linejoin="round"/>
          <!-- Sleeve cuff & button -->
          <rect x="-12" y="54" width="24" height="12" rx="3" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="2.5"/>
          <circle cx="-5" cy="60" r="2.2" fill="var(--sk-card)"/>
          <!-- Natural Hand -->
          <path d="M-9 74 L-11 94 C-11 104 3 106 10 99 C15 94 14 82 10 74 Z" fill="#f2f6fb" stroke="var(--sk-navy)" stroke-width="3.5" stroke-linejoin="round"/>
          <path d="M2 86 C5 90 4 95 0 97" fill="none" stroke="var(--sk-navy)" stroke-width="2.2" stroke-linecap="round"/>
          <!-- Wrist Sensor strapped onto wrist at (0, 68) -->
          <g id="why-preprocessing-wrist-sensor" transform="translate(0 68)">
            <rect x="-13" y="-6" width="26" height="12" rx="3" fill="var(--sk-navy)"/>
            <rect x="-10" y="-10" width="20" height="20" rx="4" fill="var(--sk-accent-soft)" stroke="var(--sk-accent)" stroke-width="3.5"/>
            <rect x="-5" y="-5" width="10" height="10" rx="2" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="1.8"/>
            <circle cx="0" cy="0" r="2.2" fill="var(--sk-accent)"/>
          </g>
        </g>
      </g>
    </g>

    <!-- Layer 5: Enlarged Round Sensor Insets -->
    <!-- Hip Sensor Round Inset at (812, 560), radius 64 -->
    <g id="why-preprocessing-hip-callout">
      <line id="why-preprocessing-hip-leader" x1="985" y1="550" x2="876" y2="560" stroke="var(--sk-navy)" stroke-width="3" stroke-dasharray="6 5" stroke-linecap="round"/>
      <circle id="why-preprocessing-hip-anchor" cx="985" cy="550" r="6" fill="var(--sk-accent)" stroke="var(--sk-card)" stroke-width="2.5"/>
      <!-- Outer white circle & rim -->
      <circle cx="812" cy="560" r="64" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="4.5"/>
      <circle cx="812" cy="560" r="56" fill="none" stroke="var(--sk-pale-border)" stroke-width="2" stroke-dasharray="3 6"/>
      <!-- Clipped interior -->
      <g clip-path="url(#why-preprocessing-clip-hip-inset)">
        <!-- Dynamic orange angle wedge between sensor axis and vertical plumb -->
        <path id="why-preprocessing-hip-angle-arc" d="" fill="var(--sk-accent-soft)" stroke="var(--sk-accent)" stroke-width="2.5"/>
        <!-- Enlarged Hip Sensor Box (turns exactly with hip) -->
        <g id="why-preprocessing-hip-inset-box" transform="translate(812 560)">
          <!-- Belt clip lugs -->
          <rect x="-38" y="-12" width="10" height="24" rx="3" fill="var(--sk-navy)"/>
          <rect x="28" y="-12" width="10" height="24" rx="3" fill="var(--sk-navy)"/>
          <!-- Sensor housing -->
          <rect x="-31" y="-23" width="62" height="46" rx="8" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="3.5"/>
          <rect x="-24" y="-16" width="48" height="32" rx="4" fill="var(--sk-card)" stroke="var(--sk-blue-line)" stroke-width="2"/>
          <!-- Corner screws -->
          <circle cx="-25" cy="-17" r="2.2" fill="var(--sk-navy)"/>
          <circle cx="25" cy="-17" r="2.2" fill="var(--sk-navy)"/>
          <circle cx="-25" cy="17" r="2.2" fill="var(--sk-navy)"/>
          <circle cx="25" cy="17" r="2.2" fill="var(--sk-navy)"/>
          <!-- Box local downward reference axis -->
          <line x1="0" y1="0" x2="0" y2="48" stroke="var(--sk-blue-line)" stroke-width="2.5" stroke-dasharray="4 4"/>
          <polygon points="-5,21 5,21 0,29" fill="var(--sk-blue-line)"/>
        </g>
        <!-- Gravity Plumb Bob (ALWAYS points straight down!) -->
        <g id="why-preprocessing-hip-inset-plumb" transform="translate(812 560)">
          <line x1="0" y1="0" x2="0" y2="34" stroke="var(--sk-accent)" stroke-width="3.5" stroke-linecap="round"/>
          <polygon points="-9,31 9,31 0,49" fill="var(--sk-accent)" stroke="var(--sk-navy)" stroke-width="2.5" stroke-linejoin="round"/>
          <circle cx="0" cy="0" r="5" fill="var(--sk-navy)" stroke="var(--sk-card)" stroke-width="2"/>
        </g>
      </g>
    </g>

    <!-- Wrist Sensor Round Inset at (1228, 475), radius 68 -->
    <g id="why-preprocessing-wrist-callout">
      <!-- Subtle emphasis ring activated in step 3 -->
      <circle id="why-preprocessing-wrist-step3-ring" cx="1228" cy="475" r="76" fill="none" stroke="var(--sk-accent)" stroke-width="4" opacity="0"/>
      <line id="why-preprocessing-wrist-leader" x1="1030" y1="560" x2="1164" y2="495" stroke="var(--sk-navy)" stroke-width="3" stroke-dasharray="6 5" stroke-linecap="round"/>
      <circle id="why-preprocessing-wrist-anchor" cx="1030" cy="560" r="6" fill="var(--sk-accent)" stroke="var(--sk-card)" stroke-width="2.5"/>
      <!-- Outer white circle & rim -->
      <circle cx="1228" cy="475" r="68" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="4.5"/>
      <circle cx="1228" cy="475" r="60" fill="none" stroke="var(--sk-pale-border)" stroke-width="2" stroke-dasharray="3 6"/>
      <!-- Clipped interior -->
      <g clip-path="url(#why-preprocessing-clip-wrist-inset)">
        <!-- Dynamic orange angle wedge between sensor axis and vertical plumb -->
        <path id="why-preprocessing-wrist-angle-arc" d="" fill="var(--sk-accent-soft)" stroke="var(--sk-accent)" stroke-width="2.5"/>
        <!-- Enlarged Wrist Sensor Box (turns exactly with wrist/forearm) -->
        <g id="why-preprocessing-wrist-inset-box" transform="translate(1228 475)">
          <!-- Watch strap stubs -->
          <rect x="-15" y="-42" width="30" height="16" rx="4" fill="var(--sk-navy)"/>
          <rect x="-15" y="26" width="30" height="16" rx="4" fill="var(--sk-navy)"/>
          <line x1="-10" y1="-35" x2="10" y2="-35" stroke="var(--sk-blue-line)" stroke-width="2"/>
          <line x1="-10" y1="35" x2="10" y2="35" stroke="var(--sk-blue-line)" stroke-width="2"/>
          <!-- Sensor housing -->
          <rect x="-29" y="-27" width="58" height="54" rx="9" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="3.5"/>
          <rect x="-21" y="-19" width="42" height="38" rx="5" fill="var(--sk-card)" stroke="var(--sk-blue-line)" stroke-width="2"/>
          <!-- Corner screws -->
          <circle cx="-23" cy="-21" r="2.2" fill="var(--sk-navy)"/>
          <circle cx="23" cy="-21" r="2.2" fill="var(--sk-navy)"/>
          <circle cx="-23" cy="21" r="2.2" fill="var(--sk-navy)"/>
          <circle cx="23" cy="21" r="2.2" fill="var(--sk-navy)"/>
          <!-- Box local downward reference axis -->
          <line x1="0" y1="0" x2="0" y2="52" stroke="var(--sk-blue-line)" stroke-width="2.5" stroke-dasharray="4 4"/>
          <polygon points="-5,25 5,25 0,33" fill="var(--sk-blue-line)"/>
        </g>
        <!-- Gravity Plumb Bob (ALWAYS points straight down!) -->
        <g id="why-preprocessing-wrist-inset-plumb" transform="translate(1228 475)">
          <line x1="0" y1="0" x2="0" y2="36" stroke="var(--sk-accent)" stroke-width="3.5" stroke-linecap="round"/>
          <polygon points="-9,33 9,33 0,52" fill="var(--sk-accent)" stroke="var(--sk-navy)" stroke-width="2.5" stroke-linejoin="round"/>
          <circle cx="0" cy="0" r="5" fill="var(--sk-navy)" stroke="var(--sk-card)" stroke-width="2"/>
        </g>
      </g>
    </g>

    <!-- Layer 6: Fixed Upright 0-40% Report Ruler (appears with step 2; 8 px per 1%: 0%=800, 26%=592, 30%=560, 36%=512, 40%=480) -->
    <g id="why-preprocessing-ruler" visibility="hidden" opacity="0">
      <!-- Clean card backing for ruler & labels -->
      <rect x="1346" y="446" width="466" height="390" rx="16" fill="var(--sk-card)" stroke="var(--sk-pale-border)" stroke-width="3"/>

      <!-- Upright 0-40% Ruler Spine (x=1438..1470, y=480..800) -->
      <rect x="1438" y="480" width="32" height="320" rx="4" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="3.5"/>
      <!-- Ruler tick marks populated in setup (every 2% & major every 10%) -->
      <g id="why-preprocessing-ruler-ticks"></g>

      <!-- Scale endpoints 40% and 0% -->
      <text x="1426" y="494" text-anchor="end" font-family="inherit" font-weight="650" font-size="40" fill="var(--sk-navy)">40%</text>
      <text x="1426" y="814" text-anchor="end" font-family="inherit" font-weight="650" font-size="40" fill="var(--sk-navy)">0%</text>

      <!-- Band 30-36% ('Removed gravity'): y=512 to y=560 (exact true height!) -->
      <rect id="why-preprocessing-band-removed" x="1438" y="512" width="32" height="48" fill="var(--sk-accent)" stroke="var(--sk-navy)" stroke-width="3"/>
      <line x1="1470" y1="536" x2="1488" y2="536" stroke="var(--sk-accent)" stroke-width="4" stroke-linecap="round"/>
      <polygon points="1472,536 1482,529 1482,543" fill="var(--sk-accent)"/>

      <!-- Callout plate for 30-36% Removed gravity -->
      <rect x="1488" y="462" width="316" height="108" rx="10" fill="var(--sk-accent-soft)" stroke="var(--sk-accent)" stroke-width="2.5"/>
      <text x="1500" y="514" font-family="inherit" font-weight="650" font-size="56" fill="var(--sk-navy)">30–36%</text>
      <text x="1500" y="558" font-family="inherit" font-weight="650" font-size="40" fill="var(--sk-navy)">Removed gravity</text>

      <!-- Mark 26% ('Kept gravity'): y=592 (exact true height!) -->
      <line x1="1434" y1="592" x2="1474" y2="592" stroke="var(--sk-navy)" stroke-width="5.5" stroke-linecap="round"/>
      <circle cx="1454" cy="592" r="5" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="3"/>
      <path d="M1474 592 H1481 V656 H1488" fill="none" stroke="var(--sk-navy)" stroke-width="3.5" stroke-linecap="round" stroke-linejoin="round"/>

      <!-- Callout plate for 26% Kept gravity -->
      <rect x="1488" y="604" width="268" height="108" rx="10" fill="var(--sk-pale)" stroke="var(--sk-blue-line)" stroke-width="2.5"/>
      <text x="1500" y="656" font-family="inherit" font-weight="650" font-size="56" fill="var(--sk-navy)">26%</text>
      <text x="1500" y="700" font-family="inherit" font-weight="650" font-size="40" fill="var(--sk-navy)">Kept gravity</text>
    </g>

    <!-- Layer 7: Schematic Label Plate -->
    <g id="why-preprocessing-schematic-badge">
      <rect x="108" y="788" width="232" height="56" rx="10" fill="var(--sk-card)" stroke="var(--sk-pale-border)" stroke-width="2.5"/>
      <text x="224" y="830" text-anchor="middle" font-family="inherit" font-weight="650" font-size="40" fill="var(--sk-navy)">Schematic</text>
    </g>
  </g>
</svg>`;

JavaScript
FILE: scene.js
Scene.register('why-preprocessing', (function () {
  var NS = 'http://www.w3.org/2000/svg';
  var DEG = Math.PI / 180;

  // Walker base coordinates & segment lengths (matching scene.svg.js)
  var WALKER_X = 1005;
  var WALKER_Y = 558;
  var SHOULDER_X = -2;
  var SHOULDER_Y = -134;
  var UPPER_ARM_LEN = 86;
  var WRIST_OFFSET_Y = 68;
  var HIP_SENSOR_X = -20;
  var HIP_SENSOR_Y = -8;

  // Inset centers & radii
  var HIP_INSET_X = 812;
  var HIP_INSET_Y = 560;
  var HIP_INSET_R = 64;
  var WRIST_INSET_X = 1228;
  var WRIST_INSET_Y = 475;
  var WRIST_INSET_R = 68;

  // Repeating world cycle width for seamless park glide
  var LOOP_W = 2400;
  var WALK_SPEED = 152; // px/sec ground contact speed

  var state = {
    step: 1,
    stepStarted: 0,
    els: null,
    midProps: null,
    farTrees: null,
    clouds: null,
    fencePosts: null,
    pathMarks: null
  };

  function el(tag, attrs) {
    var node = document.createElementNS(NS, tag);
    for (var k in attrs) {
      if (Object.prototype.hasOwnProperty.call(attrs, k)) {
        node.setAttribute(k, attrs[k]);
      }
    }
    return node;
  }

  function clamp(v, lo, hi) {
    return v < lo ? lo : v > hi ? hi : v;
  }

  function easeOutCubic(u) {
    var inv = 1 - clamp(u, 0, 1);
    return 1 - inv * inv * inv;
  }

  function wrapX(baseX, offset, span, margin) {
    var total = span + margin * 2;
    var x = ((baseX - offset + margin) % total + total) % total - margin;
    return x;
  }

  // Build an SVG sector path from straight-down (0 deg) to sensorAngleDeg around (cx, cy)
  function buildAngleWedge(cx, cy, r, angleDeg) {
    if (Math.abs(angleDeg) < 1.2) {
      return '';
    }
    // Straight down is (cx, cy + r)
    // In SVG rotation by angleDeg, vector (0, r) rotates to (-r * sin(a), r * cos(a))
    var rad = angleDeg * DEG;
    var ex = cx - r * Math.sin(rad);
    var ey = cy + r * Math.cos(rad);
    var sweep = angleDeg > 0 ? 1 : 0;
    return (
      'M ' + cx.toFixed(1) + ' ' + cy.toFixed(1) +
      ' L ' + cx.toFixed(1) + ' ' + (cy + r).toFixed(1) +
      ' A ' + r + ' ' + r + ' 0 0 ' + sweep + ' ' +
      ex.toFixed(1) + ' ' + ey.toFixed(1) + ' Z'
    );
  }

  // Compute leader line endpoint on the inset circle boundary facing (tx, ty)
  function circleEdgePoint(cx, cy, r, tx, ty) {
    var dx = tx - cx;
    var dy = ty - cy;
    var dist = Math.hypot(dx, dy) || 1;
    return {
      x: cx + (dx / dist) * r,
      y: cy + (dy / dist) * r
    };
  }

  return {
    setup: function (api) {
      var s = api.slide;
      function q(id) {
        return s.querySelector('#why-preprocessing-' + id);
      }

      state.step = 1;
      state.stepStarted = 0;

      state.els = {
        walkerRoot: q('walker-root'),
        shadowEllipse: q('shadow-ellipse'),
        torso: q('torso'),
        head: q('head'),
        frontLeg: q('front-leg'),
        frontShin: q('front-shin'),
        frontShoe: q('front-shoe'),
        backLeg: q('back-leg'),
        backShin: q('back-shin'),
        backShoe: q('back-shoe'),
        frontArm: q('front-arm'),
        frontForearm: q('front-forearm'),
        backArm: q('back-arm'),
        backForearm: q('back-forearm'),
        hipLeader: q('hip-leader'),
        hipAnchor: q('hip-anchor'),
        hipInsetBox: q('hip-inset-box'),
        hipAngleArc: q('hip-angle-arc'),
        wristLeader: q('wrist-leader'),
        wristAnchor: q('wrist-anchor'),
        wristInsetBox: q('wrist-inset-box'),
        wristAngleArc: q('wrist-angle-arc'),
        wristStep3Ring: q('wrist-step3-ring'),
        ruler: q('ruler')
      };

      // Midground park props gliding at walking speed
      state.midProps = [
        { node: q('tree-a'), baseX: 460, y: 752, swayAmp: 1.4, swayFreq: 0.9 },
        { node: q('tree-b'), baseX: 1620, y: 752, swayAmp: 1.2, swayFreq: 0.78 },
        { node: q('bench'), baseX: 880, y: 752, swayAmp: 0, swayFreq: 0 },
        { node: q('lamp-a'), baseX: 1240, y: 752, swayAmp: 0, swayFreq: 0 },
        { node: q('lamp-b'), baseX: 180, y: 752, swayAmp: 0, swayFreq: 0 },
        { node: q('shrub-a'), baseX: 655, y: 752, swayAmp: 0.8, swayFreq: 1.1 },
        { node: q('shrub-b'), baseX: 1960, y: 752, swayAmp: 0.8, swayFreq: 1.0 }
      ];

      // Far parallax trees
      state.farTrees = [
        { node: q('far-tree-1'), baseX: 180, y: 688 },
        { node: q('far-tree-2'), baseX: 740, y: 684 },
        { node: q('far-tree-3'), baseX: 1310, y: 682 },
        { node: q('far-tree-4'), baseX: 1880, y: 686 }
      ];

      // Slow drifting clouds
      state.clouds = [
        { node: q('cloud-1'), baseX: 260, y: 286, speed: 12 },
        { node: q('cloud-2'), baseX: 940, y: 272, speed: 9 },
        { node: q('cloud-3'), baseX: 1580, y: 294, speed: 14 }
      ];

      // Build repeating park fence posts once
      var fenceGroup = q('fence-posts');
      state.fencePosts = [];
      if (fenceGroup) {
        fenceGroup.textContent = '';
        var postSpacing = 120;
        var postCount = Math.ceil(2160 / postSpacing);
        for (var i = 0; i < postCount; i++) {
          var post = el('g', {});
          post.appendChild(el('rect', {
            x: '-4', y: '708', width: '8', height: '42', rx: '2',
            fill: 'var(--sk-pale-strong)', stroke: 'var(--sk-pale-border)', 'stroke-width': '2'
          }));
          post.appendChild(el('rect', {
            x: '-6', y: '704', width: '12', height: '5', rx: '2',
            fill: 'var(--sk-pale-border)'
          }));
          fenceGroup.appendChild(post);
          state.fencePosts.push({ node: post, baseX: i * postSpacing });
        }
      }

      // Build repeating path paving stone seams once
      var pathGroup = q('path-marks');
      state.pathMarks = [];
      if (pathGroup) {
        pathGroup.textContent = '';
        var seamSpacing = 160;
        var seamCount = Math.ceil(2240 / seamSpacing);
        for (var j = 0; j < seamCount; j++) {
          var seam = el('g', {});
          seam.appendChild(el('line', {
            x1: '0', y1: '762', x2: '-14', y2: '844',
            stroke: 'var(--sk-pale-border)', 'stroke-width': '2.2'
          }));
          seam.appendChild(el('line', {
            x1: '36', y1: '798', x2: '72', y2: '798',
            stroke: 'var(--sk-pale-border)', 'stroke-width': '2', 'stroke-linecap': 'round'
          }));
          if (j % 2 === 0) {
            seam.appendChild(el('circle', {
              cx: '98', cy: '822', r: '2.5',
              fill: 'var(--sk-pale-border)'
            }));
          }
          pathGroup.appendChild(seam);
          state.pathMarks.push({ node: seam, baseX: j * seamSpacing });
        }
      }

      // Build crisp 0-40% ruler ticks once (8 px per 1%, 0%=800, 40%=480)
      var ticksGroup = q('ruler-ticks');
      if (ticksGroup) {
        ticksGroup.textContent = '';
        for (var pct = 0; pct <= 40; pct += 2) {
          var y = 800 - pct * 8;
          var isMajor = pct % 10 === 0;
          var x1 = isMajor ? 1438 : 1438;
          var x2 = isMajor ? 1456 : 1448;
          ticksGroup.appendChild(el('line', {
            x1: String(x1),
            y1: String(y),
            x2: String(x2),
            y2: String(y),
            stroke: isMajor ? 'var(--sk-navy)' : 'var(--sk-blue-line)',
            'stroke-width': isMajor ? '2.8' : '1.8',
            'stroke-linecap': 'round'
          }));
        }
      }
    },

    step: function (n, api) {
      state.step = n;
      state.stepStarted = (api && typeof api.stepStarted === 'number') ? api.stepStarted : 0;
    },

    draw: function (api, t) {
      var els = state.els;
      if (!els) return;

      // 1. Quiet motion: slow drifting clouds
      for (var c = 0; c < state.clouds.length; c++) {
        var cl = state.clouds[c];
        if (!cl.node) continue;
        var cx = wrapX(cl.baseX, t * cl.speed, 1920, 120);
        cl.node.setAttribute('transform', 'translate(' + cx.toFixed(1) + ' ' + cl.y + ')');
      }

      // 2. Consequence: park parallax & ground-matched path glide
      var groundDist = t * WALK_SPEED;
      var farDist = t * (WALK_SPEED * 0.34);

      for (var f = 0; f < state.farTrees.length; f++) {
        var ft = state.farTrees[f];
        if (!ft.node) continue;
        var fx = wrapX(ft.baseX, farDist, 2100, 120);
        ft.node.setAttribute('transform', 'translate(' + fx.toFixed(1) + ' ' + ft.y + ')');
      }

      var fenceSpan = state.fencePosts.length * 120;
      for (var fp = 0; fp < state.fencePosts.length; fp++) {
        var post = state.fencePosts[fp];
        var px = ((post.baseX - groundDist * 0.82) % fenceSpan + fenceSpan) % fenceSpan - 60;
        post.node.setAttribute('transform', 'translate(' + px.toFixed(1) + ' 0)');
      }

      for (var m = 0; m < state.midProps.length; m++) {
        var prop = state.midProps[m];
        if (!prop.node) continue;
        var mx = wrapX(prop.baseX, groundDist * 0.88, LOOP_W, 180);
        if (prop.swayAmp > 0) {
          var sway = Math.sin(t * prop.swayFreq + m * 1.7) * prop.swayAmp;
          prop.node.setAttribute(
            'transform',
            'translate(' + mx.toFixed(1) + ' ' + prop.y + ') rotate(' + sway.toFixed(2) + ')'
          );
        } else {
          prop.node.setAttribute('transform', 'translate(' + mx.toFixed(1) + ' ' + prop.y + ')');
        }
      }

      var seamSpan = state.pathMarks.length * 160;
      for (var pm = 0; pm < state.pathMarks.length; pm++) {
        var mark = state.pathMarks[pm];
        var sx = ((mark.baseX - groundDist) % seamSpan + seamSpan) % seamSpan - 80;
        mark.node.setAttribute('transform', 'translate(' + sx.toFixed(1) + ' 0)');
      }

      // 3. Main movement: natural bipedal stride + exact limb-coupled sensors
      var omega = 2 * Math.PI * 0.82; // 0.82 full strides/sec
      var phase = t * omega;
      var phaseBack = phase + Math.PI;

      // Vertical walking bob (double frequency)
      var bobY = -Math.abs(Math.sin(phase)) * 9 + 4;
      var rootY = WALKER_Y + bobY;

      // Hip/pelvis rock in the sagittal/coronal stride cycle (+/- 11 deg)
      var hipRockDeg = Math.sin(phase) * 11.0;
      var headNodDeg = -hipRockDeg * 0.45 + Math.sin(phase * 2) * 1.2;

      // Legs (negative angle = forward/right in SVG)
      var fThigh = -Math.sin(phase) * 24 - 2;
      var fSwing = Math.max(0, Math.cos(phase - 0.35));
      var fKnee = 5 + fSwing * 38;
      var fAnkle = -fThigh * 0.42 - fKnee * 0.42 + Math.sin(phase - 0.6) * 8;

      var bThigh = -Math.sin(phaseBack) * 24 - 2;
      var bSwing = Math.max(0, Math.cos(phaseBack - 0.35));
      var bKnee = 5 + bSwing * 38;
      var bAnkle = -bThigh * 0.42 - bKnee * 0.42 + Math.sin(phaseBack - 0.6) * 8;

      // Arms swing in opposite phase to same-side leg
      // Front upper arm swings from -26 deg (forward) to +30 deg (back)
      var fUpperArm = Math.sin(phase) * 28 + 2;
      // Front elbow bends forward (negative angle in SVG): -44 deg forward, -14 deg back
      var fForearmRel = -29 + Math.sin(phase) * 15;
      var fWristTotalDeg = fUpperArm + fForearmRel;

      var bUpperArm = Math.sin(phaseBack) * 28 + 2;
      var bForearmRel = -29 + Math.sin(phaseBack) * 15;

      // Apply walker transforms
      els.walkerRoot.setAttribute('transform', 'translate(' + WALKER_X + ' ' + rootY.toFixed(1) + ')');
      var shadowRx = 78 + Math.abs(Math.sin(phase)) * 18;
      els.shadowEllipse.setAttribute('rx', shadowRx.toFixed(1));

      els.torso.setAttribute('transform', 'rotate(' + hipRockDeg.toFixed(2) + ')');
      els.head.setAttribute('transform', 'translate(4 -166) rotate(' + headNodDeg.toFixed(2) + ')');

      els.frontLeg.setAttribute('transform', 'translate(2 0) rotate(' + fThigh.toFixed(2) + ')');
      els.frontShin.setAttribute('transform', 'translate(0 114) rotate(' + fKnee.toFixed(2) + ')');
      els.frontShoe.setAttribute('transform', 'translate(0 114) rotate(' + fAnkle.toFixed(2) + ')');

      els.backLeg.setAttribute('transform', 'translate(-2 0) rotate(' + bThigh.toFixed(2) + ')');
      els.backShin.setAttribute('transform', 'translate(0 114) rotate(' + bKnee.toFixed(2) + ')');
      els.backShoe.setAttribute('transform', 'translate(0 114) rotate(' + bAnkle.toFixed(2) + ')');

      els.frontArm.setAttribute('transform', 'translate(' + SHOULDER_X + ' ' + SHOULDER_Y + ') rotate(' + fUpperArm.toFixed(2) + ')');
      els.frontForearm.setAttribute('transform', 'translate(0 ' + UPPER_ARM_LEN + ') rotate(' + fForearmRel.toFixed(2) + ')');

      els.backArm.setAttribute('transform', 'translate(2 -134) rotate(' + bUpperArm.toFixed(2) + ')');
      els.backForearm.setAttribute('transform', 'translate(0 84) rotate(' + bForearmRel.toFixed(2) + ')');

      // 4. Exact forward kinematics for Hip & Wrist sensor world positions -> live leader lines
      var hipRad = hipRockDeg * DEG;
      var hipWorldX = WALKER_X + (HIP_SENSOR_X * Math.cos(hipRad) - HIP_SENSOR_Y * Math.sin(hipRad));
      var hipWorldY = rootY + (HIP_SENSOR_X * Math.sin(hipRad) + HIP_SENSOR_Y * Math.cos(hipRad));

      var hipEdge = circleEdgePoint(HIP_INSET_X, HIP_INSET_Y, HIP_INSET_R, hipWorldX, hipWorldY);
      els.hipLeader.setAttribute('x1', hipWorldX.toFixed(1));
      els.hipLeader.setAttribute('y1', hipWorldY.toFixed(1));
      els.hipLeader.setAttribute('x2', hipEdge.x.toFixed(1));
      els.hipLeader.setAttribute('y2', hipEdge.y.toFixed(1));
      els.hipAnchor.setAttribute('cx', hipWorldX.toFixed(1));
      els.hipAnchor.setAttribute('cy', hipWorldY.toFixed(1));

      var uaRad = fUpperArm * DEG;
      var elbowX = WALKER_X + SHOULDER_X - UPPER_ARM_LEN * Math.sin(uaRad);
      var elbowY = rootY + SHOULDER_Y + UPPER_ARM_LEN * Math.cos(uaRad);
      var faRad = fWristTotalDeg * DEG;
      var wristWorldX = elbowX - WRIST_OFFSET_Y * Math.sin(faRad);
      var wristWorldY = elbowY + WRIST_OFFSET_Y * Math.cos(faRad);

      var wristEdge = circleEdgePoint(WRIST_INSET_X, WRIST_INSET_Y, WRIST_INSET_R, wristWorldX, wristWorldY);
      els.wristLeader.setAttribute('x1', wristWorldX.toFixed(1));
      els.wristLeader.setAttribute('y1', wristWorldY.toFixed(1));
      els.wristLeader.setAttribute('x2', wristEdge.x.toFixed(1));
      els.wristLeader.setAttribute('y2', wristEdge.y.toFixed(1));
      els.wristAnchor.setAttribute('cx', wristWorldX.toFixed(1));
      els.wristAnchor.setAttribute('cy', wristWorldY.toFixed(1));

      // 5. Enlarged Inset Boxes turn 1:1 with their limbs while Plumbs stay straight down
      els.hipInsetBox.setAttribute(
        'transform',
        'translate(' + HIP_INSET_X + ' ' + HIP_INSET_Y + ') rotate(' + hipRockDeg.toFixed(2) + ')'
      );
      els.hipAngleArc.setAttribute('d', buildAngleWedge(HIP_INSET_X, HIP_INSET_Y, 44, hipRockDeg));

      els.wristInsetBox.setAttribute(
        'transform',
        'translate(' + WRIST_INSET_X + ' ' + WRIST_INSET_Y + ') rotate(' + fWristTotalDeg.toFixed(2) + ')'
      );
      els.wristAngleArc.setAttribute('d', buildAngleWedge(WRIST_INSET_X, WRIST_INSET_Y, 48, fWristTotalDeg));

      // 6. Step-driven state (pure function of t and step)
      var elapsed = Math.max(0, t - state.stepStarted);

      if (state.step < 2) {
        // Step 1: ruler strictly invisible
        els.ruler.setAttribute('visibility', 'hidden');
        els.ruler.setAttribute('opacity', '0');
        els.wristStep3Ring.setAttribute('opacity', '0');
      } else if (state.step === 2) {
        // Step 2: ruler smoothly reveals at true 0-40% heights
        var u2 = easeOutCubic(elapsed / 0.55);
        var slideY = (1 - u2) * 16;
        els.ruler.setAttribute('visibility', 'visible');
        els.ruler.setAttribute('opacity', u2.toFixed(3));
        els.ruler.setAttribute('transform', 'translate(0 ' + slideY.toFixed(1) + ')');
        els.wristStep3Ring.setAttribute('opacity', '0');
      } else {
        // Step 3: ruler stays steady; wrist inset subtly pulses to focus attention on reference angle
        els.ruler.setAttribute('visibility', 'visible');
        els.ruler.setAttribute('opacity', '1');
        els.ruler.setAttribute('transform', 'translate(0 0)');
        var u3 = easeOutCubic(elapsed / 0.45);
        var pulse = 0.45 + 0.45 * Math.sin(phase * 1.0);
        var ringR = 74 + 4 * Math.sin(phase * 1.0);
        els.wristStep3Ring.setAttribute('opacity', (u3 * pulse).toFixed(3));
        els.wristStep3Ring.setAttribute('r', ringR.toFixed(1));
      }
    },

    dispose: function () {
      state.els = null;
      state.midProps = null;
      state.farTrees = null;
      state.clouds = null;
      state.fencePosts = null;
      state.pathMarks = null;
    }
  };
})());

JSON