const ART = `
<svg id="clipping-definition-svg" xmlns="http://www.w3.org/2000/svg" viewBox="0 236 1920 628" width="1920" height="628">
  <!-- Coordinate map: yZero=494, ppu=16 px/(m/s²); +10=334, +9=350, +6=398, +2=462, -6=590, -8=622, -10=654.
       Input rest x: stem-0(-8)=354, stem-1(2)=474, stem-2(9)=594. Output bay target x: 1394, 1514, 1634.
       Press jaws: x=676..1244, upper face y=398, lower face y=590. Belt track: x=294..1776, y=487..501. -->
  <defs>
    <clipPath id="clipping-definition-belt-clip">
      <rect x="294" y="487" width="1482" height="14"/>
    </clipPath>
    <clipPath id="clipping-definition-upper-jaw-clip">
      <path d="M684 318 H1236 Q1244 318 1244 326 V398 H684 L676 390 V326 Q676 318 684 318 Z"/>
    </clipPath>
    <clipPath id="clipping-definition-lower-jaw-clip">
      <path d="M684 590 H1244 V662 Q1244 670 1236 670 H684 Q676 670 676 662 V598 L684 590 Z"/>
    </clipPath>
    <g id="clipping-definition-hex-bolt">
      <circle cx="0" cy="0" r="21" fill="var(--sk-pale)" stroke="var(--sk-blue-line)" stroke-width="2.5"/>
      <polygon points="14,0 7,12.1 -7,12.1 -14,0 -7,-12.1 7,-12.1" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="3" stroke-linejoin="round"/>
      <circle cx="0" cy="0" r="6" fill="var(--sk-pale-strong)" stroke="var(--sk-blue-line)" stroke-width="2"/>
      <line x1="-4" y1="-3" x2="4" y2="3" stroke="var(--sk-navy)" stroke-width="2" stroke-linecap="round"/>
    </g>
  </defs>

  <g id="clipping-definition-art" transform="translate(0 40)">
  <!-- Soft flat ground shadow under press -->
  <ellipse id="clipping-definition-press-shadow" cx="960" cy="677.5" rx="250" ry="3.5" fill="var(--sk-pale-strong)" opacity="0.8"/>

  <!-- Horizontal ±10 and ±6 rail reference lines across input and output bays -->
  <g id="clipping-definition-rail-guides">
    <line id="clipping-definition-guide-p10" x1="268" y1="334" x2="1784" y2="334" stroke="var(--sk-pale-border)" stroke-width="2.5" stroke-dasharray="10 10"/>
    <line id="clipping-definition-guide-p6" x1="268" y1="398" x2="1784" y2="398" stroke="var(--sk-blue-line)" stroke-width="3" stroke-dasharray="12 8"/>
    <line id="clipping-definition-guide-m6" x1="268" y1="590" x2="1784" y2="590" stroke="var(--sk-blue-line)" stroke-width="3" stroke-dasharray="12 8"/>
    <line id="clipping-definition-guide-m10" x1="268" y1="654" x2="1784" y2="654" stroke="var(--sk-pale-border)" stroke-width="2.5" stroke-dasharray="10 10"/>
  </g>

  <!-- Press backing frame and vertical tie columns behind belt plane -->
  <g id="clipping-definition-press-back">
    <rect x="708" y="398" width="504" height="192" fill="var(--sk-pale)" opacity="0.72"/>
    <line x1="708" y1="398" x2="708" y2="590" stroke="var(--sk-pale-border)" stroke-width="2"/>
    <line x1="1212" y1="398" x2="1212" y2="590" stroke="var(--sk-pale-border)" stroke-width="2"/>
    <!-- Left tie column aligned with x=728 bolts -->
    <rect x="716" y="398" width="24" height="192" fill="var(--sk-pale-strong)" stroke="var(--sk-pale-border)" stroke-width="2.5"/>
    <rect x="718" y="398" width="6" height="192" fill="var(--sk-pale)"/>
    <rect x="710" y="398" width="36" height="10" rx="2" fill="var(--sk-pale-strong)" stroke="var(--sk-blue-line)" stroke-width="2"/>
    <rect x="710" y="580" width="36" height="10" rx="2" fill="var(--sk-pale-strong)" stroke="var(--sk-blue-line)" stroke-width="2"/>
    <!-- Right tie column aligned with x=1192 bolts -->
    <rect x="1180" y="398" width="24" height="192" fill="var(--sk-pale-strong)" stroke="var(--sk-pale-border)" stroke-width="2.5"/>
    <rect x="1182" y="398" width="6" height="192" fill="var(--sk-pale)"/>
    <rect x="1174" y="398" width="36" height="10" rx="2" fill="var(--sk-pale-strong)" stroke="var(--sk-blue-line)" stroke-width="2"/>
    <rect x="1174" y="580" width="36" height="10" rx="2" fill="var(--sk-pale-strong)" stroke="var(--sk-blue-line)" stroke-width="2"/>
  </g>

  <!-- Conveyor belt mechanism at y = 0 (y = 494) -->
  <g id="clipping-definition-conveyor">
    <!-- Small right-end drive motor cap -->
    <g id="clipping-definition-motor-cap">
      <path d="M1776 481 H1800 Q1808 481 1808 489 V499 Q1808 507 1800 507 H1776 Z" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="2.5" stroke-linejoin="round"/>
      <line x1="1793" y1="487" x2="1804" y2="487" stroke="var(--sk-pale)" stroke-width="2" stroke-linecap="round"/>
      <line x1="1793" y1="494" x2="1804" y2="494" stroke="var(--sk-pale)" stroke-width="2" stroke-linecap="round"/>
      <line x1="1793" y1="501" x2="1804" y2="501" stroke="var(--sk-pale)" stroke-width="2" stroke-linecap="round"/>
    </g>

    <!-- Belt horizontal track -->
    <rect id="clipping-definition-belt-track" x="294" y="487" width="1482" height="14" fill="var(--sk-pale-strong)" stroke="var(--sk-blue-line)" stroke-width="2.5"/>
    <g clip-path="url(#clipping-definition-belt-clip)">
      <!-- Populated in setup with scrolling belt tread teeth -->
      <g id="clipping-definition-belt-treads"></g>
    </g>

    <!-- Visible zero axis centerline -->
    <line id="clipping-definition-zero-line" x1="268" y1="494" x2="1776" y2="494" stroke="var(--sk-navy)" stroke-width="2.5"/>

    <!-- Left idler pulley -->
    <g id="clipping-definition-left-pulley" transform="translate(294 494)">
      <circle cx="0" cy="0" r="14" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="3"/>
      <g id="clipping-definition-left-pulley-rotor">
        <line x1="-9" y1="0" x2="9" y2="0" stroke="var(--sk-blue-line)" stroke-width="2.5" stroke-linecap="round"/>
        <line x1="0" y1="-9" x2="0" y2="9" stroke="var(--sk-blue-line)" stroke-width="2.5" stroke-linecap="round"/>
        <circle cx="0" cy="0" r="4.5" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2.5"/>
      </g>
    </g>

    <!-- Right drive pulley -->
    <g id="clipping-definition-right-pulley" transform="translate(1776 494)">
      <circle cx="0" cy="0" r="16" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="3.5"/>
      <g id="clipping-definition-right-pulley-rotor">
        <line x1="-11" y1="0" x2="11" y2="0" stroke="var(--sk-blue-line)" stroke-width="2.5" stroke-linecap="round"/>
        <line x1="0" y1="-11" x2="0" y2="11" stroke="var(--sk-blue-line)" stroke-width="2.5" stroke-linecap="round"/>
        <circle cx="0" cy="0" r="5" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2.5"/>
      </g>
    </g>
  </g>

  <!-- Vertical ±10 m/s² axis (ticks built by setup) -->
  <g id="clipping-definition-y-axis">
    <line id="clipping-definition-y-axis-line" x1="268" y1="322" x2="268" y2="666" stroke="var(--sk-navy)" stroke-width="4" stroke-linecap="round"/>
    <!-- Populated in setup with +10, +6, 0, -6, -10 ticks and 40 px labels -->
    <g id="clipping-definition-y-ticks"></g>
    <text id="clipping-definition-axis-unit" x="136" y="508" text-anchor="middle" font-family="inherit" font-size="40" font-weight="650" fill="var(--sk-navy)" transform="rotate(-90 136 494)">m/s²</text>
  </g>

  <!-- Empty groups populated in setup for output slot alignment ticks and Step 3 extra comparison stems -->
  <g id="clipping-definition-output-ticks"></g>
  <g id="clipping-definition-extra-stems"></g>

  <g id="clipping-definition-ghost-traces"></g>
  <!-- Three riding stems drawn in their rest positions on the belt (local origin y = 494) -->
  <g id="clipping-definition-stems">
    <!-- Stem 0: input −8 m/s² (clamps to −6 at lower rail) -->
    <g id="clipping-definition-stem-0" transform="translate(354 494)">
      <line id="clipping-definition-stem-0-ghost-line" x1="0" y1="96" x2="0" y2="128" stroke="var(--sk-accent)" stroke-width="4" stroke-dasharray="6 6" opacity="0"/>
      <circle id="clipping-definition-stem-0-ghost-tip" cx="0" cy="128" r="9" fill="none" stroke="var(--sk-accent)" stroke-width="3" stroke-dasharray="5 4" opacity="0"/>
      <rect id="clipping-definition-stem-0-shaft" x="-5" y="0" width="10" height="128" rx="4" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="2.5"/>
      <g id="clipping-definition-stem-0-carriage">
        <rect x="-11" y="-9" width="22" height="18" rx="4" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="3"/>
        <circle cx="0" cy="0" r="3" fill="var(--sk-navy)"/>
      </g>
      <circle id="clipping-definition-stem-0-tip" cx="0" cy="128" r="10" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="3.5"/>
      <circle id="clipping-definition-stem-0-tip-core" cx="0" cy="128" r="3.5" fill="var(--sk-card)"/>
      <g id="clipping-definition-stem-0-label" transform="translate(22 138)">
        <rect id="clipping-definition-stem-0-label-plate" x="0" y="-28" width="68" height="46" rx="8" fill="var(--sk-card)" stroke="var(--sk-pale-border)" stroke-width="2"/>
        <text id="clipping-definition-stem-0-label-text" x="34" y="9" text-anchor="middle" font-family="inherit" font-size="40" font-weight="650" fill="var(--sk-navy)">−8</text>
      </g>
    </g>

    <!-- Stem 1: input 2 m/s² (passes unchanged inside ±6) -->
    <g id="clipping-definition-stem-1" transform="translate(474 494)">
      <line id="clipping-definition-stem-1-ghost-line" x1="0" y1="-32" x2="0" y2="-32" stroke="var(--sk-accent)" stroke-width="4" stroke-dasharray="6 6" opacity="0"/>
      <circle id="clipping-definition-stem-1-ghost-tip" cx="0" cy="-32" r="9" fill="none" stroke="var(--sk-accent)" stroke-width="3" stroke-dasharray="5 4" opacity="0"/>
      <rect id="clipping-definition-stem-1-shaft" x="-5" y="-32" width="10" height="32" rx="4" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="2.5"/>
      <g id="clipping-definition-stem-1-carriage">
        <rect x="-11" y="-9" width="22" height="18" rx="4" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="3"/>
        <circle cx="0" cy="0" r="3" fill="var(--sk-navy)"/>
      </g>
      <circle id="clipping-definition-stem-1-tip" cx="0" cy="-32" r="10" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="3.5"/>
      <circle id="clipping-definition-stem-1-tip-core" cx="0" cy="-32" r="3.5" fill="var(--sk-card)"/>
      <g id="clipping-definition-stem-1-label" transform="translate(20 -34)">
        <rect id="clipping-definition-stem-1-label-plate" x="0" y="-29" width="44" height="46" rx="8" fill="var(--sk-card)" stroke="var(--sk-pale-border)" stroke-width="2"/>
        <text id="clipping-definition-stem-1-label-text" x="22" y="8" text-anchor="middle" font-family="inherit" font-size="40" font-weight="650" fill="var(--sk-navy)">2</text>
      </g>
    </g>

    <!-- Stem 2: input 9 m/s² (clamps to 6 at upper rail) -->
    <g id="clipping-definition-stem-2" transform="translate(594 494)">
      <line id="clipping-definition-stem-2-ghost-line" x1="0" y1="-96" x2="0" y2="-144" stroke="var(--sk-accent)" stroke-width="4" stroke-dasharray="6 6" opacity="0"/>
      <circle id="clipping-definition-stem-2-ghost-tip" cx="0" cy="-144" r="9" fill="none" stroke="var(--sk-accent)" stroke-width="3" stroke-dasharray="5 4" opacity="0"/>
      <rect id="clipping-definition-stem-2-shaft" x="-5" y="-144" width="10" height="144" rx="4" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="2.5"/>
      <g id="clipping-definition-stem-2-carriage">
        <rect x="-11" y="-9" width="22" height="18" rx="4" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="3"/>
        <circle cx="0" cy="0" r="3" fill="var(--sk-navy)"/>
      </g>
      <circle id="clipping-definition-stem-2-tip" cx="0" cy="-144" r="10" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="3.5"/>
      <circle id="clipping-definition-stem-2-tip-core" cx="0" cy="-144" r="3.5" fill="var(--sk-card)"/>
      <g id="clipping-definition-stem-2-label" transform="translate(-69 -142)">
        <rect id="clipping-definition-stem-2-label-plate" x="0" y="-29" width="44" height="46" rx="8" fill="var(--sk-card)" stroke="var(--sk-pale-border)" stroke-width="2"/>
        <text id="clipping-definition-stem-2-label-text" x="22" y="8" text-anchor="middle" font-family="inherit" font-size="40" font-weight="650" fill="var(--sk-navy)">9</text>
      </g>
    </g>
  </g>

  <!-- Upper solid steel press jaw (clamping face at exact y = 398, +6 m/s²) -->
  <g id="clipping-definition-upper-jaw">
    <path d="M684 318 H1236 Q1244 318 1244 326 V398 H684 L676 390 V326 Q676 318 684 318 Z" fill="var(--sk-pale-strong)"/>
    <g clip-path="url(#clipping-definition-upper-jaw-clip)">
      <rect x="676" y="318" width="568" height="10" fill="var(--sk-pale)"/>
      <line x1="676" y1="328" x2="1244" y2="328" stroke="var(--sk-pale-border)" stroke-width="2"/>
      <line x1="762" y1="328" x2="762" y2="386" stroke="var(--sk-pale-border)" stroke-width="2"/>
      <line x1="1158" y1="328" x2="1158" y2="386" stroke="var(--sk-pale-border)" stroke-width="2"/>
    </g>
    <!-- Hardened clamping shoe insert -->
    <path id="clipping-definition-upper-jaw-shoe" d="M676 386 H1244 V398 H684 L676 390 Z" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="3" stroke-linejoin="round"/>
    <!-- Shoe seam joints -->
    <line x1="762" y1="386" x2="762" y2="398" stroke="var(--sk-navy)" stroke-width="2"/>
    <line x1="862" y1="386" x2="862" y2="398" stroke="var(--sk-navy)" stroke-width="2"/>
    <line x1="960" y1="386" x2="960" y2="398" stroke="var(--sk-navy)" stroke-width="2"/>
    <line x1="1058" y1="386" x2="1058" y2="398" stroke="var(--sk-navy)" stroke-width="2"/>
    <line x1="1158" y1="386" x2="1158" y2="398" stroke="var(--sk-navy)" stroke-width="2"/>
    <!-- Active clamping highlight (orange only during upper-rail clamp) -->
    <path id="clipping-definition-upper-clamp-active" d="M676 386 H1244 V398 H684 L676 390 Z" fill="var(--sk-accent)" stroke="var(--sk-navy)" stroke-width="3" stroke-linejoin="round" opacity="0"/>
    <!-- Outer steel outline -->
    <path d="M684 318 H1236 Q1244 318 1244 326 V398 H684 L676 390 V326 Q676 318 684 318 Z" fill="none" stroke="var(--sk-navy)" stroke-width="4.5" stroke-linejoin="round"/>
    <!-- Flange hex bolts and alignment pins -->
    <use href="#clipping-definition-hex-bolt" x="728" y="352"/>
    <use href="#clipping-definition-hex-bolt" x="1192" y="352"/>
    <circle cx="690" cy="332" r="4.5" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2"/>
    <circle cx="690" cy="372" r="4.5" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2"/>
    <circle cx="1230" cy="332" r="4.5" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2"/>
    <circle cx="1230" cy="372" r="4.5" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2"/>
    <!-- Riveted white nameplate -->
    <rect id="clipping-definition-upper-label-plate" x="776" y="324" width="368" height="56" rx="10" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2.5"/>
    <circle cx="791" cy="352" r="3.5" fill="var(--sk-pale-strong)" stroke="var(--sk-blue-line)" stroke-width="1.5"/>
    <circle cx="1129" cy="352" r="3.5" fill="var(--sk-pale-strong)" stroke="var(--sk-blue-line)" stroke-width="1.5"/>
    <text id="clipping-definition-upper-label" x="960" y="363" text-anchor="middle" font-family="inherit" font-size="40" font-weight="650" fill="var(--sk-navy)">Upper rail +6</text>
  </g>

  <!-- Lower solid steel press jaw (clamping face at exact y = 590, −6 m/s²) -->
  <g id="clipping-definition-lower-jaw">
    <path d="M684 590 H1244 V662 Q1244 670 1236 670 H684 Q676 670 676 662 V598 L684 590 Z" fill="var(--sk-pale-strong)"/>
    <g clip-path="url(#clipping-definition-lower-jaw-clip)">
      <rect x="676" y="660" width="568" height="10" fill="var(--sk-pale)"/>
      <line x1="676" y1="660" x2="1244" y2="660" stroke="var(--sk-pale-border)" stroke-width="2"/>
      <line x1="762" y1="602" x2="762" y2="660" stroke="var(--sk-pale-border)" stroke-width="2"/>
      <line x1="1158" y1="602" x2="1158" y2="660" stroke="var(--sk-pale-border)" stroke-width="2"/>
    </g>
    <!-- Hardened clamping shoe insert -->
    <path id="clipping-definition-lower-jaw-shoe" d="M676 598 L684 590 H1244 V602 H676 Z" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="3" stroke-linejoin="round"/>
    <!-- Shoe seam joints -->
    <line x1="762" y1="590" x2="762" y2="602" stroke="var(--sk-navy)" stroke-width="2"/>
    <line x1="862" y1="590" x2="862" y2="602" stroke="var(--sk-navy)" stroke-width="2"/>
    <line x1="960" y1="590" x2="960" y2="602" stroke="var(--sk-navy)" stroke-width="2"/>
    <line x1="1058" y1="590" x2="1058" y2="602" stroke="var(--sk-navy)" stroke-width="2"/>
    <line x1="1158" y1="590" x2="1158" y2="602" stroke="var(--sk-navy)" stroke-width="2"/>
    <!-- Active clamping highlight (orange only during lower-rail clamp) -->
    <path id="clipping-definition-lower-clamp-active" d="M676 598 L684 590 H1244 V602 H676 Z" fill="var(--sk-accent)" stroke="var(--sk-navy)" stroke-width="3" stroke-linejoin="round" opacity="0"/>
    <!-- Outer steel outline -->
    <path d="M684 590 H1244 V662 Q1244 670 1236 670 H684 Q676 670 676 662 V598 L684 590 Z" fill="none" stroke="var(--sk-navy)" stroke-width="4.5" stroke-linejoin="round"/>
    <!-- Flange hex bolts and alignment pins -->
    <use href="#clipping-definition-hex-bolt" x="728" y="636"/>
    <use href="#clipping-definition-hex-bolt" x="1192" y="636"/>
    <circle cx="690" cy="616" r="4.5" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2"/>
    <circle cx="690" cy="656" r="4.5" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2"/>
    <circle cx="1230" cy="616" r="4.5" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2"/>
    <circle cx="1230" cy="656" r="4.5" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2"/>
    <!-- Riveted white nameplate -->
    <rect id="clipping-definition-lower-label-plate" x="776" y="608" width="368" height="56" rx="10" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2.5"/>
    <circle cx="791" cy="636" r="3.5" fill="var(--sk-pale-strong)" stroke="var(--sk-blue-line)" stroke-width="1.5"/>
    <circle cx="1129" cy="636" r="3.5" fill="var(--sk-pale-strong)" stroke="var(--sk-blue-line)" stroke-width="1.5"/>
    <text id="clipping-definition-lower-label" x="960" y="650" text-anchor="middle" font-family="inherit" font-size="40" font-weight="650" fill="var(--sk-navy)">Lower rail −6</text>
  </g>

  <!-- Empty group for dynamic ghost/retraction guides drawn in setup/draw -->

  <!-- Empty group for dynamic output value callouts if rendered separately in setup -->
  <g id="clipping-definition-output-labels"></g>
  </g>
</svg>
`;
