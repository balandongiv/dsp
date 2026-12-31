JavaScript
FILE: scene.svg.js
const ART = `<svg id="why-slide-svg" viewBox="0 236 1920 628" width="1920" height="628" xmlns="http://www.w3.org/2000/svg">
  <defs>
    <clipPath id="why-slide-strip-clip">
      <rect id="why-slide-strip-clip-rect" x="0" y="758" width="1140" height="96"/>
    </clipPath>
    <clipPath id="why-slide-path-clip">
      <rect x="0" y="730" width="1920" height="134"/>
    </clipPath>
    <g id="why-slide-foot-l">
      <path d="M-22 -4 C-22 -11 -11 -13 -4 -11 C-2 -10 -2 -2 -4 0 C-11 2 -22 1 -22 -4 Z" fill="var(--sk-pale-strong)" stroke="var(--sk-pale-border)" stroke-width="2" stroke-linejoin="round"/>
      <path d="M2 -12 C12 -14 25 -11 27 -4 C28 2 18 5 7 3 C3 2 1 -1 2 -12 Z" fill="var(--sk-pale-strong)" stroke="var(--sk-pale-border)" stroke-width="2" stroke-linejoin="round"/>
      <line x1="9" y1="-9" x2="9" y2="1" stroke="var(--sk-pale-border)" stroke-width="1.8" stroke-linecap="round"/>
      <line x1="16" y1="-9" x2="16" y2="1" stroke="var(--sk-pale-border)" stroke-width="1.8" stroke-linecap="round"/>
    </g>
    <g id="why-slide-foot-r">
      <path d="M-22 4 C-22 11 -11 13 -4 11 C-2 10 -2 2 -4 0 C-11 -2 -22 -1 -22 4 Z" fill="var(--sk-pale-strong)" stroke="var(--sk-pale-border)" stroke-width="2" stroke-linejoin="round"/>
      <path d="M2 12 C12 14 25 11 27 4 C28 -2 18 -5 7 -3 C3 -2 1 1 2 12 Z" fill="var(--sk-pale-strong)" stroke="var(--sk-pale-border)" stroke-width="2" stroke-linejoin="round"/>
      <line x1="9" y1="9" x2="9" y2="-1" stroke="var(--sk-pale-border)" stroke-width="1.8" stroke-linecap="round"/>
      <line x1="16" y1="9" x2="16" y2="-1" stroke="var(--sk-pale-border)" stroke-width="1.8" stroke-linecap="round"/>
    </g>
  </defs>

  <!-- Distant calm campus/park horizon (low, keeping sky y 236-420 completely open) -->
  <g id="why-slide-horizon">
    <path d="M0 734 L0 698 Q180 668 380 694 T780 688 T1220 696 T1620 678 T1920 696 L1920 734 Z" fill="var(--sk-pale)"/>
    <path d="M0 734 L0 714 Q260 694 520 712 T1060 708 T1560 714 T1920 704 L1920 734 Z" fill="var(--sk-pale-strong)"/>
    <path d="M128 706 L128 666 L196 666 L196 706" fill="var(--sk-pale)" stroke="var(--sk-pale-border)" stroke-width="2.5" stroke-linejoin="round"/>
    <rect x="142" y="678" width="16" height="14" rx="2" fill="var(--sk-card)" stroke="var(--sk-pale-border)" stroke-width="2"/>
    <rect x="168" y="678" width="16" height="14" rx="2" fill="var(--sk-card)" stroke="var(--sk-pale-border)" stroke-width="2"/>
    <path d="M1688 708 L1688 662 L1776 662 L1776 708" fill="var(--sk-pale)" stroke="var(--sk-pale-border)" stroke-width="2.5" stroke-linejoin="round"/>
    <rect x="1704" y="674" width="18" height="14" rx="2" fill="var(--sk-card)" stroke="var(--sk-pale-border)" stroke-width="2"/>
    <rect x="1736" y="674" width="18" height="14" rx="2" fill="var(--sk-card)" stroke="var(--sk-pale-border)" stroke-width="2"/>
    <circle cx="88" cy="692" r="22" fill="var(--sk-pale-strong)" stroke="var(--sk-pale-border)" stroke-width="2.5"/>
    <line x1="88" y1="698" x2="88" y2="730" stroke="var(--sk-pale-border)" stroke-width="3" stroke-linecap="round"/>
    <circle cx="1828" cy="690" r="24" fill="var(--sk-pale-strong)" stroke="var(--sk-pale-border)" stroke-width="2.5"/>
    <line x1="1828" y1="696" x2="1828" y2="730" stroke="var(--sk-pale-border)" stroke-width="3" stroke-linecap="round"/>
    <line x1="0" y1="734" x2="1920" y2="734" stroke="var(--sk-pale-border)" stroke-width="2.5"/>
  </g>

  <!-- Full-width walking path on the ground -->
  <g id="why-slide-path-base">
    <rect x="0" y="734" width="1920" height="130" fill="var(--sk-pale)"/>
    <rect x="0" y="734" width="1920" height="18" fill="var(--sk-pale-strong)"/>
    <line x1="0" y1="734" x2="1920" y2="734" stroke="var(--sk-blue-line)" stroke-width="3.5"/>
    <line x1="0" y1="752" x2="1920" y2="752" stroke="var(--sk-pale-border)" stroke-width="2.5"/>
    <rect x="0" y="846" width="1920" height="18" fill="var(--sk-pale-strong)"/>
    <line x1="0" y1="846" x2="1920" y2="846" stroke="var(--sk-blue-line)" stroke-width="3"/>
  </g>

  <!-- Scrolling paving seams (populated in setup) -->
  <g id="why-slide-path-scroll" clip-path="url(#why-slide-path-clip)"></g>

  <!-- Recording strip embedded in the path behind the walker -->
  <g id="why-slide-strip-layer" clip-path="url(#why-slide-strip-clip)">
    <g id="why-slide-strip-bg">
      <rect x="0" y="766" width="1920" height="72" fill="var(--sk-card)"/>
      <line x1="0" y1="766" x2="1920" y2="766" stroke="var(--sk-blue-line)" stroke-width="3"/>
      <line x1="0" y1="838" x2="1920" y2="838" stroke="var(--sk-blue-line)" stroke-width="3"/>
      <line x1="0" y1="802" x2="1920" y2="802" stroke="var(--sk-pale-border)" stroke-width="2" stroke-dasharray="10 8"/>
      <line x1="0" y1="784" x2="1920" y2="784" stroke="var(--sk-pale)" stroke-width="1.8"/>
      <line x1="0" y1="820" x2="1920" y2="820" stroke="var(--sk-pale)" stroke-width="1.8"/>
    </g>

    <!-- Scrolling unscaled ticks along top and bottom strip rails (populated in setup) -->
    <g id="why-slide-strip-ticks"></g>

    <!-- Footprints along the recording strip (populated in setup) -->
    <g id="why-slide-footprints"></g>

    <!-- Periodic walking waveform trace (populated & scrolled in setup/draw) -->
    <g id="why-slide-waveform-group">
      <path id="why-slide-waveform-shadow" d="" fill="none" stroke="var(--sk-pale-strong)" stroke-width="8" stroke-linecap="round" stroke-linejoin="round"/>
      <path id="why-slide-waveform" d="" fill="none" stroke="var(--sk-blue-mid)" stroke-width="4.2" stroke-linecap="round" stroke-linejoin="round"/>
    </g>

    <!-- Sporadic activity event highlight on strip (hidden in Step 1, shown in Step 2 & 3) -->
    <g id="why-slide-sporadic-blip" opacity="0">
      <rect x="462" y="768" width="166" height="68" fill="var(--sk-accent-soft)" opacity="0.72"/>
      <line x1="462" y1="766" x2="462" y2="838" stroke="var(--sk-accent)" stroke-width="2.5" stroke-dasharray="6 5"/>
      <line x1="628" y1="766" x2="628" y2="838" stroke="var(--sk-accent)" stroke-width="2.5" stroke-dasharray="6 5"/>
      <path id="why-slide-sporadic-wave" d="M466 802 C486 802 496 774 514 774 C530 774 538 830 554 830 C570 830 582 778 598 784 C610 788 616 802 624 802" fill="none" stroke="var(--sk-accent)" stroke-width="4.5" stroke-linecap="round" stroke-linejoin="round"/>
      <circle id="why-slide-sporadic-dot" cx="554" cy="830" r="6" fill="var(--sk-accent)" stroke="var(--sk-card)" stroke-width="2"/>
    </g>
  </g>

  <!-- Schematic label on white plate (left side of strip) -->
  <g id="why-slide-schematic-label">
    <line x1="226" y1="744" x2="226" y2="768" stroke="var(--sk-blue-line)" stroke-width="3" stroke-linecap="round"/>
    <circle cx="226" cy="768" r="4.5" fill="var(--sk-blue-line)"/>
    <rect x="112" y="688" width="228" height="58" rx="12" fill="var(--sk-card)" stroke="var(--sk-pale-border)" stroke-width="3"/>
    <text x="226" y="731" text-anchor="middle" font-family="inherit" font-size="40" font-weight="650" fill="var(--sk-navy)">Schematic</text>
  </g>

  <!-- Second person performing rare movement: bending to pick up a bag (hidden in Step 1) -->
  <g id="why-slide-sporadic-group" opacity="0">
    <!-- Ground shadow -->
    <ellipse id="why-slide-p2-shadow" cx="534" cy="842" rx="88" ry="10" fill="var(--sk-pale-strong)"/>

    <!-- Legs (grounded stance at x=496) -->
    <g id="why-slide-p2-legs" transform="translate(496 842)">
      <!-- Back leg -->
      <path d="M-24 -168 L-36 -84 L-44 -18 L-16 -18 L-6 -82 L6 -164 Z" fill="var(--sk-blue-deep)" stroke="var(--sk-navy)" stroke-width="4" stroke-linejoin="round"/>
      <line x1="-34" y1="-84" x2="-10" y2="-84" stroke="var(--sk-navy)" stroke-width="2.5" stroke-linecap="round"/>
      <path d="M-46 -18 L-14 -18 L-4 -6 L-48 -6 Z" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="3.5" stroke-linejoin="round"/>
      <path d="M-48 -8 L-2 -8 L-2 0 L-48 0 Z" fill="var(--sk-navy)"/>
      <!-- Front leg -->
      <path d="M-6 -168 L14 -86 L12 -18 L40 -18 L42 -88 L26 -166 Z" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="4" stroke-linejoin="round"/>
      <path d="M2 -152 L16 -134" fill="none" stroke="var(--sk-navy)" stroke-width="2.5" stroke-linecap="round"/>
      <line x1="14" y1="-86" x2="39" y2="-86" stroke="var(--sk-navy)" stroke-width="2.5" stroke-linecap="round"/>
      <rect x="11" y="-26" width="30" height="8" rx="2" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="2.5"/>
      <!-- Front sneaker -->
      <path d="M10 -18 L42 -18 L60 -8 C64 -5 64 0 58 0 L8 0 Z" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="3.5" stroke-linejoin="round"/>
      <path d="M8 -6 L62 -6 L60 0 L8 0 Z" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="2.5" stroke-linejoin="round"/>
      <line x1="36" y1="-16" x2="43" y2="-11" stroke="var(--sk-navy)" stroke-width="2.2" stroke-linecap="round"/>
      <line x1="42" y1="-14" x2="49" y2="-9" stroke="var(--sk-navy)" stroke-width="2.2" stroke-linecap="round"/>
    </g>

    <!-- Upper body pivoted at hip (496, 678) so person bends forward cleanly -->
    <g id="why-slide-p2-upper" transform="translate(496 678)">
      <!-- Back arm -->
      <g id="why-slide-p2-arm-back" transform="translate(-8 -116)">
        <path d="M-12 0 L-24 58 L-6 104 L10 98 L-4 56 L10 4 Z" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="3.5" stroke-linejoin="round"/>
        <circle cx="4" cy="106" r="10" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="3"/>
      </g>

      <!-- Torso (light sweater with collar and hem) -->
      <path d="M-24 -6 L-28 -126 C-28 -142 26 -144 30 -124 L32 -4 C20 6 -12 6 -24 -6 Z" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="4.2" stroke-linejoin="round"/>
      <path d="M-24 -18 L32 -16 L32 -4 C20 5 -12 5 -24 -6 Z" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="3" stroke-linejoin="round"/>
      <path d="M-12 -136 C-4 -126 14 -126 20 -136" fill="none" stroke="var(--sk-navy)" stroke-width="3" stroke-linecap="round"/>
      <line x1="4" y1="-124" x2="6" y2="-20" stroke="var(--sk-pale-border)" stroke-width="2.5" stroke-linecap="round"/>
      <rect x="10" y="-88" width="16" height="18" rx="3" fill="var(--sk-card)" stroke="var(--sk-blue-line)" stroke-width="2.2"/>

      <!-- Head & neck -->
      <g id="why-slide-p2-head" transform="translate(4 -142)">
        <rect x="-10" y="-16" width="20" height="22" rx="6" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="3.5"/>
        <!-- Hair bun at back -->
        <circle cx="-30" cy="-48" r="14" fill="var(--sk-navy)"/>
        <path d="M-22 -56 C-18 -50 -18 -42 -22 -36" fill="none" stroke="var(--sk-accent)" stroke-width="3.5" stroke-linecap="round"/>
        <!-- Face profile -->
        <path d="M-20 -46 C-20 -70 22 -72 26 -46 L30 -36 L24 -32 C24 -20 14 -12 0 -12 C-12 -12 -20 -24 -20 -46 Z" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="4" stroke-linejoin="round"/>
        <!-- Hair crown -->
        <path d="M-22 -44 C-24 -72 18 -78 26 -54 C14 -56 2 -52 -6 -40 C-10 -34 -16 -34 -22 -44 Z" fill="var(--sk-navy)"/>
        <path d="M-8 -58 C2 -64 14 -62 20 -54" fill="none" stroke="var(--sk-blue-line)" stroke-width="2" stroke-linecap="round"/>
        <!-- Eye, brow, ear, mouth -->
        <circle cx="14" cy="-44" r="3" fill="var(--sk-navy)"/>
        <path d="M9 -51 L19 -50" stroke="var(--sk-navy)" stroke-width="2.5" stroke-linecap="round"/>
        <path d="M-6 -40 C-12 -40 -12 -30 -6 -30" fill="none" stroke="var(--sk-navy)" stroke-width="2.5" stroke-linecap="round"/>
        <path d="M14 -24 C18 -23 22 -24 24 -26" fill="none" stroke="var(--sk-navy)" stroke-width="2.5" stroke-linecap="round"/>
      </g>

      <!-- Front reaching arm (pivoted at shoulder) -->
      <g id="why-slide-p2-arm-front" transform="translate(8 -114)">
        <path d="M-12 -6 C-12 -16 14 -16 16 -4 L24 62 L18 124 L0 124 L2 62 Z" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="4" stroke-linejoin="round"/>
        <line x1="2" y1="60" x2="22" y2="58" stroke="var(--sk-navy)" stroke-width="2.5" stroke-linecap="round"/>
        <rect x="-1" y="112" width="21" height="12" rx="3" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2.5"/>
        <!-- Hand gripping -->
        <path d="M0 124 L18 124 L22 140 C22 147 4 149 0 142 Z" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="3.2" stroke-linejoin="round"/>
        <line x1="8" y1="136" x2="18" y2="136" stroke="var(--sk-navy)" stroke-width="2" stroke-linecap="round"/>
      </g>
    </g>

    <!-- The Bag being picked up -->
    <g id="why-slide-bag" transform="translate(596 806)">
      <!-- Handle arch -->
      <path d="M-18 -26 C-18 -50 18 -50 18 -26" fill="none" stroke="var(--sk-navy)" stroke-width="5" stroke-linecap="round"/>
      <path d="M-14 -26 C-14 -44 14 -44 14 -26" fill="none" stroke="var(--sk-blue-line)" stroke-width="2.2" stroke-linecap="round"/>
      <!-- Bag main body & side gusset -->
      <rect x="-36" y="-26" width="72" height="58" rx="10" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="4"/>
      <path d="M18 -26 L26 -26 C32 -26 36 -22 36 -16 L36 22 C36 28 32 32 26 32 L18 32 Z" fill="var(--sk-blue-deep)" stroke="var(--sk-navy)" stroke-width="3"/>
      <!-- Top flap -->
      <path d="M-36 -16 C-36 -24 -30 -26 -24 -26 L24 -26 C30 -26 36 -24 36 -16 L36 -2 C12 6 -12 6 -36 -2 Z" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="3.5" stroke-linejoin="round"/>
      <!-- Two buckle straps -->
      <rect x="-20" y="-14" width="10" height="32" rx="3" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="2.5"/>
      <rect x="10" y="-14" width="10" height="32" rx="3" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="2.5"/>
      <rect x="-21" y="2" width="12" height="8" rx="2" fill="var(--sk-accent)" stroke="var(--sk-navy)" stroke-width="2"/>
      <rect x="9" y="2" width="12" height="8" rx="2" fill="var(--sk-accent)" stroke="var(--sk-navy)" stroke-width="2"/>
      <!-- Bottom corner guards -->
      <path d="M-36 18 L-24 32 L-32 32 C-34 32 -36 30 -36 26 Z" fill="var(--sk-navy)"/>
      <path d="M36 18 L24 32 L32 32 C34 32 36 30 36 26 Z" fill="var(--sk-navy)"/>
    </g>

    <!-- Subtle orange motion arcs showing the rare lift -->
    <g id="why-slide-p2-arc" opacity="0">
      <path d="M644 794 C652 778 652 760 644 744" fill="none" stroke="var(--sk-accent)" stroke-width="3" stroke-linecap="round" stroke-dasharray="7 6"/>
      <path d="M640 752 L644 742 L652 749" fill="none" stroke="var(--sk-accent)" stroke-width="3" stroke-linecap="round" stroke-linejoin="round"/>
    </g>
  </g>

  <!-- Gliding "1-2 s" sliding window frame + cursor + label plate -->
  <g id="why-slide-window-group" transform="translate(1140 0)">
    <!-- Soft translucent orange frame spanning 1.5-2 strides behind the walker (-424 to -34 = 390 px wide) -->
    <rect x="-424" y="660" width="390" height="186" rx="14" fill="var(--sk-accent-soft)" opacity="0.46"/>
    <rect x="-424" y="660" width="390" height="186" rx="14" fill="none" stroke="var(--sk-accent)" stroke-width="4" stroke-linejoin="round"/>

    <!-- Reinforced corner brackets -->
    <path d="M-424 688 L-424 670 C-424 664 -420 660 -414 660 L-394 660" fill="none" stroke="var(--sk-accent)" stroke-width="6" stroke-linecap="round"/>
    <path d="M-64 660 L-44 660 C-38 660 -34 664 -34 670 L-34 688" fill="none" stroke="var(--sk-accent)" stroke-width="6" stroke-linecap="round"/>
    <path d="M-424 818 L-424 836 C-424 842 -420 846 -414 846 L-394 846" fill="none" stroke="var(--sk-accent)" stroke-width="6" stroke-linecap="round"/>
    <path d="M-64 846 L-44 846 C-38 846 -34 842 -34 836 L-34 818" fill="none" stroke="var(--sk-accent)" stroke-width="6" stroke-linecap="round"/>

    <!-- Span caliper ticks inside top and bottom frame rails -->
    <line x1="-326" y1="660" x2="-326" y2="672" stroke="var(--sk-accent)" stroke-width="3" stroke-linecap="round"/>
    <line x1="-229" y1="660" x2="-229" y2="676" stroke="var(--sk-accent)" stroke-width="3.5" stroke-linecap="round"/>
    <line x1="-132" y1="660" x2="-132" y2="672" stroke="var(--sk-accent)" stroke-width="3" stroke-linecap="round"/>
    <line x1="-326" y1="834" x2="-326" y2="846" stroke="var(--sk-accent)" stroke-width="3" stroke-linecap="round"/>
    <line x1="-229" y1="830" x2="-229" y2="846" stroke="var(--sk-accent)" stroke-width="3.5" stroke-linecap="round"/>
    <line x1="-132" y1="834" x2="-132" y2="846" stroke="var(--sk-accent)" stroke-width="3" stroke-linecap="round"/>

    <!-- Advancing cursor line inside/at leading edge of window -->
    <g id="why-slide-cursor" transform="translate(-34 0)">
      <line x1="0" y1="652" x2="0" y2="850" stroke="var(--sk-accent)" stroke-width="4.5" stroke-linecap="round"/>
      <polygon points="0,644 10,658 -10,658" fill="var(--sk-accent)" stroke="var(--sk-card)" stroke-width="2" stroke-linejoin="round"/>
      <polygon points="0,854 10,840 -10,840" fill="var(--sk-accent)" stroke="var(--sk-card)" stroke-width="2" stroke-linejoin="round"/>
      <circle id="why-slide-cursor-bead" cx="0" cy="802" r="8" fill="var(--sk-accent)" stroke="var(--sk-card)" stroke-width="3"/>
    </g>

    <!-- Stem and white label plate for "1-2 s" and "Tested balance" -->
    <line x1="-242" y1="616" x2="-242" y2="660" stroke="var(--sk-accent)" stroke-width="3.5" stroke-linecap="round"/>
    <circle cx="-242" cy="660" r="5" fill="var(--sk-accent)"/>
    <g id="why-slide-window-plate">
      <rect x="-404" y="494" width="324" height="122" rx="14" fill="var(--sk-card)" stroke="var(--sk-accent)" stroke-width="3.5"/>
      <circle cx="-388" cy="510" r="3.5" fill="var(--sk-pale-border)"/>
      <circle cx="-96" cy="510" r="3.5" fill="var(--sk-pale-border)"/>
      <text x="-242" y="554" text-anchor="middle" font-family="inherit" font-size="56" font-weight="650" fill="var(--sk-navy)">1–2 s</text>
      <line x1="-374" y1="566" x2="-110" y2="566" stroke="var(--sk-pale-border)" stroke-width="2"/>
      <text x="-242" y="604" text-anchor="middle" font-family="inherit" font-size="40" font-weight="650" fill="var(--sk-navy)">Tested balance</text>
    </g>
  </g>

  <!-- Hero Walking Wearer (420 px tall: y 424 to 844) -->
  <g id="why-slide-walker-group" transform="translate(1140 844)">
    <!-- Soft flat ground shadow -->
    <ellipse id="why-slide-walker-shadow" cx="0" cy="0" rx="74" ry="10" fill="var(--sk-pale-strong)"/>

    <!-- Telemetry link from wrist sensor down to recording strip cursor -->
    <line id="why-slide-telemetry-line" x1="22" y1="-210" x2="-34" y2="-42" stroke="var(--sk-accent)" stroke-width="2.5" stroke-dasharray="6 6" opacity="0.72"/>

    <!-- Back Arm (pivoted at shoulder) -->
    <g id="why-slide-walker-arm-back" transform="translate(2 -316)">
      <path d="M-12 -6 C-12 -18 14 -18 16 -4 L18 58 L-8 60 Z" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="4" stroke-linejoin="round"/>
      <g id="why-slide-walker-forearm-back" transform="translate(4 58)">
        <path d="M-11 -4 L12 -4 L14 52 L-6 52 Z" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="3.8" stroke-linejoin="round"/>
        <rect x="-7" y="42" width="22" height="10" rx="3" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2.5"/>
        <path d="M-5 52 L13 52 L16 68 C16 76 -4 78 -7 70 Z" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="3.5" stroke-linejoin="round"/>
        <line x1="2" y1="64" x2="12" y2="64" stroke="var(--sk-navy)" stroke-width="2" stroke-linecap="round"/>
      </g>
    </g>

    <!-- Back Leg (pivoted at hip: y = -194) -->
    <g id="why-slide-walker-leg-back" transform="translate(-4 -194)">
      <path d="M-18 -8 C-18 -20 18 -20 20 -6 L18 92 L-16 92 Z" fill="var(--sk-blue-deep)" stroke="var(--sk-navy)" stroke-width="4.2" stroke-linejoin="round"/>
      <line x1="-14" y1="86" x2="16" y2="86" stroke="var(--sk-navy)" stroke-width="2.5" stroke-linecap="round"/>
      <!-- Back Shin + Sneaker (pivoted at knee: y = 90) -->
      <g id="why-slide-walker-shin-back" transform="translate(0 90)">
        <path d="M-15 -6 L16 -6 L13 84 L-15 84 Z" fill="var(--sk-blue-deep)" stroke="var(--sk-navy)" stroke-width="4.2" stroke-linejoin="round"/>
        <rect x="-16" y="74" width="30" height="10" rx="2" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="2.5"/>
        <rect x="-13" y="84" width="24" height="10" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="2.5"/>
        <!-- Back Sneaker -->
        <path d="M-16 90 L14 90 L38 100 C43 102 42 108 36 108 L-18 108 Z" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="3.8" stroke-linejoin="round"/>
        <path d="M-18 101 L40 101 L38 108 L-18 108 Z" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2.5" stroke-linejoin="round"/>
        <line x1="12" y1="92" x2="20" y2="97" stroke="var(--sk-navy)" stroke-width="2.2" stroke-linecap="round"/>
        <line x1="18" y1="94" x2="26" y2="99" stroke="var(--sk-navy)" stroke-width="2.2" stroke-linecap="round"/>
      </g>
    </g>

    <!-- Torso + Head container (bobs subtly with gait) -->
    <g id="why-slide-walker-body" transform="translate(0 -194)">
      <!-- Torso jacket -->
      <path d="M-28 2 L-32 -128 C-32 -146 28 -148 34 -126 L32 2 C18 10 -14 10 -28 2 Z" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="4.5" stroke-linejoin="round"/>
      <!-- Inner shirt collar V -->
      <polygon points="-8,-138 18,-138 8,-108" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="3" stroke-linejoin="round"/>
      <!-- Jacket lapel & button placket -->
      <path d="M-10 -138 L8 -108 L8 4" fill="none" stroke="var(--sk-navy)" stroke-width="3" stroke-linecap="round"/>
      <path d="M18 -138 L8 -108" fill="none" stroke="var(--sk-navy)" stroke-width="3" stroke-linecap="round"/>
      <circle cx="15" cy="-84" r="3.2" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="1.8"/>
      <circle cx="15" cy="-54" r="3.2" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="1.8"/>
      <circle cx="15" cy="-24" r="3.2" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="1.8"/>
      <!-- Chest pocket & flap -->
      <rect x="-22" y="-92" width="20" height="22" rx="3" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="2.5"/>
      <line x1="-22" y1="-85" x2="-2" y2="-85" stroke="var(--sk-navy)" stroke-width="2.2"/>
      <!-- Belt & buckle at waist -->
      <rect x="-29" y="-8" width="61" height="12" rx="3" fill="var(--sk-navy)"/>
      <rect x="6" y="-9" width="14" height="14" rx="2" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2.5"/>
      <line x1="13" y1="-7" x2="13" y2="3" stroke="var(--sk-navy)" stroke-width="2"/>

      <!-- Head & Neck (top of hair at y = -226 -> 844 - 194 - 226 = 424 px!) -->
      <g id="why-slide-walker-head" transform="translate(4 -144)">
        <!-- Neck -->
        <rect x="-11" y="-18" width="22" height="24" rx="6" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="3.8"/>
        <path d="M-11 -4 C-4 2 6 2 11 -4" fill="none" stroke="var(--sk-pale-border)" stroke-width="2.5" stroke-linecap="round"/>
        <!-- Face profile (facing right) -->
        <path d="M-24 -50 C-24 -78 24 -80 28 -50 L34 -39 L26 -35 C26 -21 16 -12 0 -12 C-14 -12 -24 -26 -24 -50 Z" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="4.2" stroke-linejoin="round"/>
        <!-- Layered hair silhouette -->
        <path d="M-26 -46 C-30 -78 14 -88 30 -62 C34 -56 26 -50 18 -54 C8 -58 -4 -54 -10 -42 C-14 -34 -22 -34 -26 -46 Z" fill="var(--sk-navy)"/>
        <path d="M-14 -68 C0 -74 14 -72 22 -62" fill="none" stroke="var(--sk-blue-line)" stroke-width="2.2" stroke-linecap="round"/>
        <path d="M-18 -58 C-10 -62 -2 -60 6 -56" fill="none" stroke="var(--sk-blue-line)" stroke-width="2" stroke-linecap="round"/>
        <!-- Ear -->
        <path d="M-8 -44 C-15 -44 -15 -31 -8 -31" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2.8" stroke-linecap="round"/>
        <path d="M-10 -40 C-12 -39 -12 -36 -10 -35" fill="none" stroke="var(--sk-navy)" stroke-width="2" stroke-linecap="round"/>
        <!-- Eye, brow, friendly mouth -->
        <circle cx="15" cy="-46" r="3.4" fill="var(--sk-navy)"/>
        <path d="M9 -54 L21 -53" stroke="var(--sk-navy)" stroke-width="2.8" stroke-linecap="round"/>
        <path d="M14 -25 C19 -24 23 -25 26 -28" fill="none" stroke="var(--sk-navy)" stroke-width="2.8" stroke-linecap="round"/>
      </g>
    </g>

    <!-- Front Leg (pivoted at hip: y = -194) -->
    <g id="why-slide-walker-leg-front" transform="translate(4 -194)">
      <path d="M-20 -8 C-20 -20 18 -20 20 -6 L18 92 L-16 92 Z" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="4.2" stroke-linejoin="round"/>
      <!-- Pocket seam & vertical trouser crease -->
      <path d="M-12 -4 L4 18" fill="none" stroke="var(--sk-navy)" stroke-width="2.5" stroke-linecap="round"/>
      <line x1="2" y1="8" x2="2" y2="84" stroke="var(--sk-blue-line)" stroke-width="2" stroke-linecap="round"/>
      <line x1="-14" y1="86" x2="16" y2="86" stroke="var(--sk-navy)" stroke-width="2.5" stroke-linecap="round"/>
      <!-- Front Shin + Detailed Sneaker (pivoted at knee: y = 90) -->
      <g id="why-slide-walker-shin-front" transform="translate(0 90)">
        <path d="M-15 -6 L16 -6 L14 84 L-15 84 Z" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="4.2" stroke-linejoin="round"/>
        <rect x="-16" y="74" width="31" height="10" rx="2" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="2.5"/>
        <rect x="-13" y="84" width="24" height="10" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2.5"/>
        <!-- Front Sneaker -->
        <path d="M-17 90 L14 90 L40 100 C46 102 45 108 38 108 L-19 108 Z" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="4" stroke-linejoin="round"/>
        <path d="M-19 101 L42 101 L40 108 L-19 108 Z" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="2.5" stroke-linejoin="round"/>
        <path d="M-17 90 L-6 90 L-10 101 L-19 101 Z" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="2.5" stroke-linejoin="round"/>
        <line x1="10" y1="91" x2="18" y2="96" stroke="var(--sk-navy)" stroke-width="2.2" stroke-linecap="round"/>
        <line x1="16" y1="93" x2="24" y2="98" stroke="var(--sk-navy)" stroke-width="2.2" stroke-linecap="round"/>
        <line x1="22" y1="96" x2="30" y2="100" stroke="var(--sk-navy)" stroke-width="2.2" stroke-linecap="round"/>
      </g>
    </g>

    <!-- Front Arm + Wrist Sensor (HERO ACCENT) pivoted at shoulder -->
    <g id="why-slide-walker-arm-front" transform="translate(-4 -316)">
      <!-- Upper sleeve -->
      <path d="M-16 -6 C-16 -20 14 -20 16 -4 L16 60 L-12 60 Z" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="4.2" stroke-linejoin="round"/>
      <line x1="2" y1="-4" x2="2" y2="54" stroke="var(--sk-blue-line)" stroke-width="2" stroke-linecap="round"/>
      <!-- Forearm + Wrist Sensor + Hand (pivoted at elbow: y = 58) -->
      <g id="why-slide-walker-forearm-front" transform="translate(2 58)">
        <path d="M-12 -4 L13 -4 L14 48 L-8 48 Z" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="4" stroke-linejoin="round"/>
        <!-- Rolled sleeve cuff + button -->
        <rect x="-10" y="34" width="26" height="12" rx="3" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2.8"/>
        <circle cx="8" cy="40" r="2.2" fill="var(--sk-navy)"/>
        <!-- Bare wrist -->
        <rect x="-7" y="46" width="19" height="18" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="3"/>
        <!-- Hand with thumb & fingers -->
        <path d="M-7 62 L12 62 L17 77 C18 85 -2 88 -7 80 L-12 72 C-14 68 -10 64 -7 62 Z" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="3.5" stroke-linejoin="round"/>
        <line x1="-1" y1="74" x2="10" y2="74" stroke="var(--sk-navy)" stroke-width="2" stroke-linecap="round"/>
        <line x1="0" y1="80" x2="9" y2="80" stroke="var(--sk-navy)" stroke-width="2" stroke-linecap="round"/>

        <!-- Wearable Wrist Sensor (Hero Accent!) -->
        <g id="why-slide-wrist-sensor" transform="translate(3 54)">
          <!-- Strap around wrist -->
          <rect x="-12" y="-6" width="24" height="12" rx="4" fill="var(--sk-navy)"/>
          <!-- Sensor module casing -->
          <rect x="-8" y="-11" width="18" height="22" rx="5" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="3"/>
          <rect x="-4" y="-7" width="10" height="14" rx="2.5" fill="var(--sk-accent-soft)" stroke="var(--sk-accent)" stroke-width="2.2"/>
          <circle id="why-slide-sensor-led" cx="1" cy="0" r="3.2" fill="var(--sk-accent)"/>
          <!-- Animated signal pulse arcs -->
          <path id="why-slide-sensor-pulse-1" d="M14 -10 C22 -5 22 5 14 10" fill="none" stroke="var(--sk-accent)" stroke-width="3" stroke-linecap="round"/>
          <path id="why-slide-sensor-pulse-2" d="M21 -16 C32 -8 32 8 21 16" fill="none" stroke="var(--sk-accent)" stroke-width="2.5" stroke-linecap="round"/>
        </g>
      </g>
    </g>
  </g>
</svg>`;

JavaScript
FILE: scene.js
Scene.register('why-slide', {
  setup(api) {
    const svgNS = 'http://www.w3.org/2000/svg';
    const root = api.slide;
    const q = (id) => root.querySelector('#why-slide-' + id);

    this.el = {
      stripClipRect: q('strip-clip-rect'),
      pathScroll: q('path-scroll'),
      stripTicks: q('strip-ticks'),
      footprints: q('footprints'),
      waveform: q('waveform'),
      waveformShadow: q('waveform-shadow'),
      sporadicBlip: q('sporadic-blip'),
      sporadicDot: q('sporadic-dot'),
      sporadicGroup: q('sporadic-group'),
      p2Shadow: q('p2-shadow'),
      p2Upper: q('p2-upper'),
      p2Head: q('p2-head'),
      p2ArmFront: q('p2-arm-front'),
      p2ArmBack: q('p2-arm-back'),
      p2Arc: q('p2-arc'),
      bag: q('bag'),
      windowGroup: q('window-group'),
      cursor: q('cursor'),
      cursorBead: q('cursor-bead'),
      walkerGroup: q('walker-group'),
      walkerShadow: q('walker-shadow'),
      walkerBody: q('walker-body'),
      walkerHead: q('walker-head'),
      walkerLegBack: q('walker-leg-back'),
      walkerShinBack: q('walker-shin-back'),
      walkerLegFront: q('walker-leg-front'),
      walkerShinFront: q('walker-shin-front'),
      walkerArmBack: q('walker-arm-back'),
      walkerForearmBack: q('walker-forearm-back'),
      walkerArmFront: q('walker-arm-front'),
      walkerForearmFront: q('walker-forearm-front'),
      sensorPulse1: q('sensor-pulse-1'),
      sensorPulse2: q('sensor-pulse-2'),
      telemetryLine: q('telemetry-line'),
    };

    // Motion constants: 1 full gait cycle = 2 strides = 240 px in 1.9 s (~126.3 px/s)
    this.GAIT_PERIOD = 1.9;
    this.CYCLE_PX = 240;
    this.WALK_SPEED = this.CYCLE_PX / this.GAIT_PERIOD;

    // Build scrolling paving stone seams (period = 240 px)
    if (this.el.pathScroll) {
      this.el.pathScroll.innerHTML = '';
      for (let x = -240; x <= 2160; x += 120) {
        const line = document.createElementNS(svgNS, 'line');
        line.setAttribute('x1', String(x));
        line.setAttribute('y1', '735');
        line.setAttribute('x2', String(x));
        line.setAttribute('y2', '752');
        line.setAttribute('stroke', 'var(--sk-pale-border)');
        line.setAttribute('stroke-width', '2.2');
        this.el.pathScroll.appendChild(line);

        const joint = document.createElementNS(svgNS, 'line');
        joint.setAttribute('x1', String(x + 60));
        joint.setAttribute('y1', '846');
        joint.setAttribute('x2', String(x + 60));
        joint.setAttribute('y2', '864');
        joint.setAttribute('stroke', 'var(--sk-pale-border)');
        joint.setAttribute('stroke-width', '2.2');
        this.el.pathScroll.appendChild(joint);
      }
    }

    // Build scrolling unscaled tick marks on the recording strip (period = 240 px)
    if (this.el.stripTicks) {
      this.el.stripTicks.innerHTML = '';
      for (let x = -240; x <= 2160; x += 30) {
        const major = (x % 120 === 0);
        const h = major ? 9 : 5;
        const tTop = document.createElementNS(svgNS, 'line');
        tTop.setAttribute('x1', String(x));
        tTop.setAttribute('y1', '766');
        tTop.setAttribute('x2', String(x));
        tTop.setAttribute('y2', String(766 + h));
        tTop.setAttribute('stroke', major ? 'var(--sk-blue-line)' : 'var(--sk-pale-border)');
        tTop.setAttribute('stroke-width', major ? '2.2' : '1.6');
        this.el.stripTicks.appendChild(tTop);

        const tBot = document.createElementNS(svgNS, 'line');
        tBot.setAttribute('x1', String(x));
        tBot.setAttribute('y1', '838');
        tBot.setAttribute('x2', String(x));
        tBot.setAttribute('y2', String(838 - h));
        tBot.setAttribute('stroke', major ? 'var(--sk-blue-line)' : 'var(--sk-pale-border)');
        tBot.setAttribute('stroke-width', major ? '2.2' : '1.6');
        this.el.stripTicks.appendChild(tBot);
      }
    }

    // Build alternating left/right shoe footprints along the recording strip (period = 240 px)
    if (this.el.footprints) {
      this.el.footprints.innerHTML = '';
      for (let x = -240; x <= 2160; x += 240) {
        const useL = document.createElementNS(svgNS, 'use');
        useL.setAttribute('href', '#why-slide-foot-l');
        useL.setAttribute('x', String(x + 40));
        useL.setAttribute('y', '792');
        this.el.footprints.appendChild(useL);

        const useR = document.createElementNS(svgNS, 'use');
        useR.setAttribute('href', '#why-slide-foot-r');
        useR.setAttribute('x', String(x + 160));
        useR.setAttribute('y', '814');
        this.el.footprints.appendChild(useR);
      }
    }

    // Pre-build smooth periodic gait waveform path (period = 240 px, spans -240 to 2160)
    // Each 120 px stride has a clean heel-strike peak + stance dip + push-off crest
    if (this.el.waveform && this.el.waveformShadow) {
      const pts = [];
      for (let x = -240; x <= 2160; x += 6) {
        const y = this._waveY(x);
        pts.push((x === -240 ? 'M' : 'L') + x + ' ' + y.toFixed(1));
      }
      const d = pts.join(' ');
      this.el.waveform.setAttribute('d', d);
      this.el.waveformShadow.setAttribute('d', d);
    }

    this.currentStep = 1;
    this.prevStep = 1;
    this.step(1, api);
  },

  _waveY(worldX) {
    // Periodic walking-gait signal aligned with stride spacing (120 px per step, 240 px per full cycle)
    const phase = (worldX / 120) * Math.PI * 2;
    const primary = -18 * Math.sin(phase) - 8 * Math.sin(2 * phase + 0.55);
    const asymmetry = 2.5 * Math.cos(phase * 0.5);
    return 802 + primary + asymmetry;
  },

  _smoothstep(u) {
    const c = u < 0 ? 0 : (u > 1 ? 1 : u);
    return c * c * (3 - 2 * c);
  },

  step(n, api) {
    this.prevStep = this.currentStep || 1;
    this.currentStep = n;
  },

  draw(api, t, dt) {
    const el = this.el;
    if (!el || !el.walkerGroup) return;

    const step = this.currentStep || 1;
    const tStep = Math.max(0, t - (api.stepStarted || 0));
    const trans = this._smoothstep(tStep / 0.95);

    // 1. Walker screen X position per step (smoothly advances across the slide without jumping)
    const step1X = 760 + 380 * this._smoothstep(t / 3.8);
    const targetX = step === 1 ? step1X : (step === 2 ? 1330 : 1530);
    const fromX = this.prevStep === 1 ? Math.min(1140, step1X) : (this.prevStep === 2 ? 1330 : 1530);
    const walkerX = step === 1 ? step1X : (fromX + (targetX - fromX) * trans);

    // 2. Total ground distance walked so feet never slip on the path
    const totalWalked = t * this.WALK_SPEED;
    const groundScroll = totalWalked - (walkerX - 760);
    const modScroll = ((groundScroll % this.CYCLE_PX) + this.CYCLE_PX) % this.CYCLE_PX;

    // Scroll paving seams, strip ticks, footprints, and periodic gait waveform together
    const scrollTransform = 'translate(' + (-modScroll).toFixed(2) + ' 0)';
    if (el.pathScroll) el.pathScroll.setAttribute('transform', scrollTransform);
    if (el.stripTicks) el.stripTicks.setAttribute('transform', scrollTransform);
    if (el.footprints) el.footprints.setAttribute('transform', scrollTransform);
    if (el.waveform) el.waveform.setAttribute('transform', scrollTransform);
    if (el.waveformShadow) el.waveformShadow.setAttribute('transform', scrollTransform);

    // 3. Sliding window frame & advancing cursor
    if (el.windowGroup) {
      el.windowGroup.setAttribute('transform', 'translate(' + walkerX.toFixed(2) + ' 0)');
    }

    // In Step 3, the cursor sweeps gently across the leading span of the 1-2 s frame
    let cursorLocalX = -34;
    if (step === 3) {
      const sweep = 0.5 - 0.5 * Math.cos(tStep * 1.15);
      cursorLocalX = -34 - 220 * (0.15 * trans * sweep);
    }
    if (el.cursor) {
      el.cursor.setAttribute('transform', 'translate(' + cursorLocalX.toFixed(2) + ' 0)');
    }

    // Place the orange cursor bead right on the waveform at the cursor's X position
    const cursorScreenX = walkerX + cursorLocalX;
    const cursorWaveY = this._waveY(cursorScreenX + modScroll);
    if (el.cursorBead) {
      el.cursorBead.setAttribute('cy', cursorWaveY.toFixed(1));
    }

    // Clip recording strip so it unrolls cleanly right up to the leading cursor / walker
    if (el.stripClipRect) {
      const clipW = Math.max(0, walkerX - 24);
      el.stripClipRect.setAttribute('width', clipW.toFixed(1));
    }

    // 4. Articulated Walking Cycle (continuous, natural phase)
    const omega = (Math.PI * 2) / this.GAIT_PERIOD;
    const phi = t * omega;
    const phiBack = phi + Math.PI;

    // Subtle vertical body bob (2 peaks per full gait cycle) + quiet breathing
    const bob = -7 * Math.abs(Math.sin(phi)) + 1.4 * Math.sin(t * 2.1);
    const lean = 4.5 + 1.2 * Math.sin(phi * 2);

    // Front leg hip & knee angles
    const hipF = 24 * Math.sin(phi);
    const kneeF = 6 + 34 * Math.max(0, -Math.cos(phi + 0.35));

    // Back leg hip & knee angles (180 deg out of phase)
    const hipB = 24 * Math.sin(phiBack);
    const kneeB = 6 + 34 * Math.max(0, -Math.cos(phiBack + 0.35));

    // Counter-swinging arms (opposite to legs)
    const armF = -22 * Math.sin(phi) + 4;
    const forearmF = -24 - 14 * Math.max(0, -Math.sin(phi));
    const armB = -22 * Math.sin(phiBack) + 2;
    const forearmB = -18 - 12 * Math.max(0, -Math.sin(phiBack));

    // Apply walker transforms
    el.walkerGroup.setAttribute('transform', 'translate(' + walkerX.toFixed(2) + ' 844)');
    el.walkerBody.setAttribute('transform', 'translate(0 ' + (-194 + bob).toFixed(2) + ') rotate(' + lean.toFixed(2) + ')');
    el.walkerHead.setAttribute('transform', 'translate(4 -144) rotate(' + (-lean * 0.65 + 1.2 * Math.sin(phi * 2 - 0.6)).toFixed(2) + ')');

    el.walkerLegFront.setAttribute('transform', 'translate(4 ' + (-194 + bob * 0.6).toFixed(2) + ') rotate(' + hipF.toFixed(2) + ')');
    el.walkerShinFront.setAttribute('transform', 'translate(0 90) rotate(' + kneeF.toFixed(2) + ')');

    el.walkerLegBack.setAttribute('transform', 'translate(-4 ' + (-194 + bob * 0.6).toFixed(2) + ') rotate(' + hipB.toFixed(2) + ')');
    el.walkerShinBack.setAttribute('transform', 'translate(0 90) rotate(' + kneeB.toFixed(2) + ')');

    el.walkerArmFront.setAttribute('transform', 'translate(-4 ' + (-316 + bob).toFixed(2) + ') rotate(' + armF.toFixed(2) + ')');
    el.walkerForearmFront.setAttribute('transform', 'translate(2 58) rotate(' + forearmF.toFixed(2) + ')');

    el.walkerArmBack.setAttribute('transform', 'translate(2 ' + (-316 + bob).toFixed(2) + ') rotate(' + armB.toFixed(2) + ')');
    el.walkerForearmBack.setAttribute('transform', 'translate(4 58) rotate(' + forearmB.toFixed(2) + ')');

    if (el.walkerShadow) {
      const rx = 68 + 10 * Math.abs(Math.sin(phi));
      el.walkerShadow.setAttribute('rx', rx.toFixed(1));
    }

    // 5. Quiet continuous wrist-sensor signal pulse + dynamic telemetry link
    const p1 = (t * 0.9) % 1;
    const p2 = ((t * 0.9) + 0.45) % 1;
    if (el.sensorPulse1) {
      el.sensorPulse1.setAttribute('opacity', (Math.sin(p1 * Math.PI) * 0.95).toFixed(2));
    }
    if (el.sensorPulse2) {
      el.sensorPulse2.setAttribute('opacity', (Math.sin(p2 * Math.PI) * 0.75).toFixed(2));
    }
    if (el.telemetryLine) {
      // Approximate wrist position in walker local coords
      const radA = (armF * Math.PI) / 180;
      const radF = ((armF + forearmF) * Math.PI) / 180;
      const wristX = -4 - 58 * Math.sin(radA) - 52 * Math.sin(radF);
      const wristY = -316 + bob + 58 * Math.cos(radA) + 52 * Math.cos(radF);
      el.telemetryLine.setAttribute('x1', wristX.toFixed(1));
      el.telemetryLine.setAttribute('y1', wristY.toFixed(1));
      el.telemetryLine.setAttribute('x2', cursorLocalX.toFixed(1));
      el.telemetryLine.setAttribute('y2', (cursorWaveY - 844).toFixed(1));
    }

    // 6. Step 2 & 3 only: Second person rare bend-and-pick-up-bag movement (strictly hidden in Step 1!)
    const showSporadic = step >= 2;
    const spOpacity = !showSporadic ? 0 : (this.prevStep === 1 ? trans : 1);

    if (el.sporadicGroup) {
      el.sporadicGroup.setAttribute('opacity', spOpacity.toFixed(3));
    }
    if (el.sporadicBlip) {
      el.sporadicBlip.setAttribute('opacity', spOpacity.toFixed(3));
    }

    if (showSporadic && el.p2Upper && el.bag) {
      // Independent slow sporadic cycle (5.2 s): stand calm -> bend down -> grab & lift bag -> hold -> set down
      const cyc = (t % 5.2) / 5.2;
      let bend = 0;      // 0 = upright, 1 = bent down to bag
      let lift = 0;      // 0 = bag on ground, 1 = bag lifted

      if (cyc < 0.24) {
        bend = this._smoothstep(cyc / 0.24);
      } else if (cyc < 0.34) {
        bend = 1;
      } else if (cyc < 0.62) {
        const u = this._smoothstep((cyc - 0.34) / 0.28);
        bend = 1 - u * 0.85;
        lift = u;
      } else if (cyc < 0.74) {
        bend = 0.15;
        lift = 1;
      } else if (cyc < 0.90) {
        const u = this._smoothstep((cyc - 0.74) / 0.16);
        bend = 0.15 + u * 0.85;
        lift = 1 - u;
      } else {
        const u = this._smoothstep((cyc - 0.90) / 0.10);
        bend = 1 - u;
        lift = 0;
      }

      const breathe = 1.2 * Math.sin(t * 1.9);
      const torsoAngle = bend * 52;
      const headAngle = -bend * 22 + breathe * 0.5;
      const reachAngle = -bend * 34 - lift * 14;
      const backArmAngle = bend * 18;

      el.p2Upper.setAttribute('transform', 'translate(496 ' + (678 + breathe).toFixed(2) + ') rotate(' + torsoAngle.toFixed(2) + ')');
      el.p2Head.setAttribute('transform', 'translate(4 -142) rotate(' + headAngle.toFixed(2) + ')');
      el.p2ArmFront.setAttribute('transform', 'translate(8 -114) rotate(' + reachAngle.toFixed(2) + ')');
      el.p2ArmBack.setAttribute('transform', 'translate(-8 -116) rotate(' + backArmAngle.toFixed(2) + ')');

      // Bag follows the lifting hand smoothly
      const bagX = 596 - lift * 38;
      const bagY = 806 - lift * 52;
      const bagRot = -lift * 6;
      el.bag.setAttribute('transform', 'translate(' + bagX.toFixed(1) + ' ' + bagY.toFixed(1) + ') rotate(' + bagRot.toFixed(1) + ')');

      if (el.p2Arc) {
        const arcVis = (lift > 0.08 && lift < 0.95) ? Math.sin(lift * Math.PI) * 0.9 : 0;
        el.p2Arc.setAttribute('opacity', arcVis.toFixed(2));
      }
      if (el.sporadicDot) {
        const r = 5.5 + 2.2 * Math.max(bend, lift);
        el.sporadicDot.setAttribute('r', r.toFixed(1));
      }
    }
  },

  dispose() {},
});

JSON
FILE: layout.json
{
  "p1": { "x": 108, "y": 238, "w": 672 },
  "p2": { "x": 804, "y": 250, "w": 424 },
  "p3": { "x": 1252, "y": 238, "w": 560 }
}
