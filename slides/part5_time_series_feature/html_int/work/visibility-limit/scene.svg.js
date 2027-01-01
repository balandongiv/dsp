const ART = `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 170 1920 694" width="1920" height="694" style="height: calc(694 * var(--u) / 19.2)">
  <defs>
    <clipPath id="visibility-limit-trace-clip">
      <rect x="42" y="384" width="1818" height="114"/>
    </clipPath>
    <clipPath id="visibility-limit-summary-clip">
      <rect x="42" y="518" width="1818" height="88"/>
    </clipPath>
    <clipPath id="visibility-limit-roller-clip">
      <rect x="6" y="384" width="36" height="114"/>
    </clipPath>
  </defs>
  <g transform="translate(0 -11)">

  <!-- Chart paper strip and Summary level trough -->
  <g id="visibility-limit-lanes">
    <rect x="42" y="384" width="1822" height="114" fill="var(--sk-card)"/>
    <line x1="42" y1="384" x2="1864" y2="384" stroke="var(--sk-pale-border)" stroke-width="3"/>
    <line x1="42" y1="498" x2="1864" y2="498" stroke="var(--sk-pale-border)" stroke-width="3"/>

    <rect x="42" y="518" width="1822" height="86" fill="var(--sk-pale)"/>
    <line x1="42" y1="518" x2="1864" y2="518" stroke="var(--sk-pale-border)" stroke-width="2.5"/>
  </g>

  <!-- Active window wash behind traces and guides -->
  <rect id="visibility-limit-window-wash" x="905" y="280" width="110" height="324" fill="var(--sk-pale-strong)" opacity="0.62"/>

  <!-- Empty groups for scrolling paper gridlines and feed perforations built in setup -->
  <g clip-path="url(#visibility-limit-trace-clip)">
    <g id="visibility-limit-grid-lines"></g>
    <g id="visibility-limit-paper-holes"></g>
  </g>

  <!-- Zero baselines -->
  <line id="visibility-limit-raw-baseline" x1="42" y1="486" x2="1860" y2="486" stroke="var(--sk-blue-line)" stroke-width="3" stroke-linecap="round"/>
  <line id="visibility-limit-summary-baseline" x1="42" y1="604" x2="1860" y2="604" stroke="var(--sk-navy)" stroke-width="4.5" stroke-linecap="round"/>

  <!-- Vertical window projection guides from shutter inner edges -->
  <g id="visibility-limit-guide-left" transform="translate(905 0)">
    <line x1="0" y1="362" x2="0" y2="604" stroke="var(--sk-blue-line)" stroke-width="3" stroke-dasharray="10 8" stroke-linecap="round"/>
  </g>
  <g id="visibility-limit-guide-right" transform="translate(1015 0)">
    <line x1="0" y1="362" x2="0" y2="604" stroke="var(--sk-blue-line)" stroke-width="3" stroke-dasharray="10 8" stroke-linecap="round"/>
  </g>

  <!-- Running Raw trace (clipped between take-up drum and stylus nib) -->
  <g id="visibility-limit-trace-layer" clip-path="url(#visibility-limit-trace-clip)">
    <g id="visibility-limit-replay-trail"></g>
    <path id="visibility-limit-trace-path" d="M42 486 L905 486 L910 481.8 L915 470.1 L920 453 L925 433.8 L930 416.2 L935 403.5 L940.75 398 L979.25 398 L985 403.5 L990 416.2 L995 433.8 L1000 453 L1005 470.1 L1010 481.8 L1015 486 L1860 486" fill="none" stroke="var(--sk-navy)" stroke-width="4.5" stroke-linejoin="round" stroke-linecap="round"/>
    <g id="visibility-limit-pulse-group" transform="translate(960 0)">
      <path id="visibility-limit-pulse-fill" d="M-55 486 L-50 481.8 L-45 470.1 L-40 453 L-35 433.8 L-30 416.2 L-25 403.5 L-19.25 398 L19.25 398 L25 403.5 L30 416.2 L35 433.8 L40 453 L45 470.1 L50 481.8 L55 486 Z" fill="var(--sk-accent-soft)"/>
      <path id="visibility-limit-pulse-stroke" d="M-55 486 L-50 481.8 L-45 470.1 L-40 453 L-35 433.8 L-30 416.2 L-25 403.5 L-19.25 398 L19.25 398 L25 403.5 L30 416.2 L35 433.8 L40 453 L45 470.1 L50 481.8 L55 486" fill="none" stroke="var(--sk-accent)" stroke-width="5" stroke-linejoin="round" stroke-linecap="round"/>
    </g>
  </g>

  <!-- Summary level bar matching active window width (exact Tukey mean = 0.675 * 88 = 59.4 px) -->
  <g id="visibility-limit-summary-layer" clip-path="url(#visibility-limit-summary-clip)">
    <g id="visibility-limit-summary-ticks"></g>
    <rect id="visibility-limit-summary-bar" x="905" y="544.6" width="110" height="59.4" rx="4" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="4" stroke-linejoin="round"/>
    <line id="visibility-limit-summary-cap" x1="899" y1="544.6" x2="1021" y2="544.6" stroke="var(--sk-navy)" stroke-width="5.5" stroke-linecap="round"/>
  </g>

  <!-- Raw replay cursor retracing pulse duration -->
  <g id="visibility-limit-replay-cursor" transform="translate(960 0)">
    <line id="visibility-limit-cursor-line" x1="0" y1="398" x2="0" y2="486" stroke="var(--sk-accent)" stroke-width="3" stroke-dasharray="6 5" stroke-linecap="round"/>
    <polygon points="-7,486 7,486 0,476" fill="var(--sk-accent)" stroke="var(--sk-navy)" stroke-width="2" stroke-linejoin="round"/>
    <circle id="visibility-limit-cursor-dot" cx="0" cy="398" r="8" fill="var(--sk-accent)" stroke="var(--sk-card)" stroke-width="3"/>
  </g>

  <!-- Overhead mounting rail, wall brackets, center datum pin and bumper end-stops -->
  <g id="visibility-limit-rail">
    <!-- Wall mounting brackets -->
    <g id="visibility-limit-rail-brackets">
      <g transform="translate(140 0)">
        <rect x="-13" y="242" width="26" height="40" rx="4" fill="var(--sk-pale)" stroke="var(--sk-blue-line)" stroke-width="2.5"/>
        <circle cx="0" cy="249" r="2.8" fill="var(--sk-navy)"/>
        <circle cx="0" cy="275" r="2.8" fill="var(--sk-navy)"/>
      </g>
      <g transform="translate(440 0)">
        <rect x="-13" y="242" width="26" height="40" rx="4" fill="var(--sk-pale)" stroke="var(--sk-blue-line)" stroke-width="2.5"/>
        <circle cx="0" cy="249" r="2.8" fill="var(--sk-navy)"/>
        <circle cx="0" cy="275" r="2.8" fill="var(--sk-navy)"/>
      </g>
      <g transform="translate(740 0)">
        <rect x="-13" y="242" width="26" height="40" rx="4" fill="var(--sk-pale)" stroke="var(--sk-blue-line)" stroke-width="2.5"/>
        <circle cx="0" cy="249" r="2.8" fill="var(--sk-navy)"/>
        <circle cx="0" cy="275" r="2.8" fill="var(--sk-navy)"/>
      </g>
      <g transform="translate(1180 0)">
        <rect x="-13" y="242" width="26" height="40" rx="4" fill="var(--sk-pale)" stroke="var(--sk-blue-line)" stroke-width="2.5"/>
        <circle cx="0" cy="249" r="2.8" fill="var(--sk-navy)"/>
        <circle cx="0" cy="275" r="2.8" fill="var(--sk-navy)"/>
      </g>
      <g transform="translate(1480 0)">
        <rect x="-13" y="242" width="26" height="40" rx="4" fill="var(--sk-pale)" stroke="var(--sk-blue-line)" stroke-width="2.5"/>
        <circle cx="0" cy="249" r="2.8" fill="var(--sk-navy)"/>
        <circle cx="0" cy="275" r="2.8" fill="var(--sk-navy)"/>
      </g>
      <g transform="translate(1780 0)">
        <rect x="-13" y="242" width="26" height="40" rx="4" fill="var(--sk-pale)" stroke="var(--sk-blue-line)" stroke-width="2.5"/>
        <circle cx="0" cy="249" r="2.8" fill="var(--sk-navy)"/>
        <circle cx="0" cy="275" r="2.8" fill="var(--sk-navy)"/>
      </g>
    </g>

    <!-- Main steel track beam and roller channel -->
    <rect x="-6" y="255" width="1932" height="18" rx="3" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="4"/>
    <rect x="64" y="261" width="1792" height="6" fill="var(--sk-pale-border)"/>
    <g id="visibility-limit-rail-ticks"></g>

    <!-- Center window reference pin -->
    <polygon points="952,243 968,243 960,255" fill="var(--sk-navy)"/>

    <!-- Left bumper end-stop -->
    <rect x="24" y="247" width="32" height="34" rx="5" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="4"/>
    <rect x="56" y="253" width="10" height="22" rx="3" fill="var(--sk-blue-deep)" stroke="var(--sk-navy)" stroke-width="3"/>
    <circle cx="40" cy="256" r="2.8" fill="var(--sk-card)"/>
    <circle cx="40" cy="272" r="2.8" fill="var(--sk-card)"/>

    <!-- Right bumper end-stop -->
    <rect x="1864" y="247" width="32" height="34" rx="5" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="4"/>
    <rect x="1854" y="253" width="10" height="22" rx="3" fill="var(--sk-blue-deep)" stroke="var(--sk-navy)" stroke-width="3"/>
    <circle cx="1880" cy="256" r="2.8" fill="var(--sk-card)"/>
    <circle cx="1880" cy="272" r="2.8" fill="var(--sk-card)"/>
  </g>

  <!-- Left sliding shutter (local x=0 is inner measurement edge) -->
  <g id="visibility-limit-shutter-left" transform="translate(905 0)">
    <!-- Overhead roller trolleys -->
    <g>
      <path d="M-233 264 L-215 264 L-210 282 L-238 282 Z" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="3" stroke-linejoin="round"/>
      <circle cx="-224" cy="264" r="11" fill="var(--sk-blue-deep)" stroke="var(--sk-navy)" stroke-width="3.5"/>
      <circle cx="-224" cy="264" r="4.5" fill="var(--sk-card)"/>
      <circle cx="-231" cy="278" r="2" fill="var(--sk-navy)"/>
      <circle cx="-217" cy="278" r="2" fill="var(--sk-navy)"/>
    </g>
    <g>
      <path d="M-75 264 L-57 264 L-52 282 L-80 282 Z" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="3" stroke-linejoin="round"/>
      <circle cx="-66" cy="264" r="11" fill="var(--sk-blue-deep)" stroke="var(--sk-navy)" stroke-width="3.5"/>
      <circle cx="-66" cy="264" r="4.5" fill="var(--sk-card)"/>
      <circle cx="-73" cy="278" r="2" fill="var(--sk-navy)"/>
      <circle cx="-59" cy="278" r="2" fill="var(--sk-navy)"/>
    </g>

    <!-- Shutter frame body -->
    <rect x="-290" y="280" width="290" height="74" rx="6" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="4.5" stroke-linejoin="round"/>
    <!-- Inner measurement jaw stile and pointer flange -->
    <path d="M-18 280 L-4 280 Q0 280 0 286 L0 362 L-16 354 L-18 354 Z" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="3.5" stroke-linejoin="round"/>

    <!-- Louvered recessed panels -->
    <rect x="-264" y="292" width="106" height="50" rx="3" fill="var(--sk-pale-strong)" stroke="var(--sk-blue-line)" stroke-width="2.5"/>
    <line x1="-259" y1="302" x2="-163" y2="302" stroke="var(--sk-blue-line)" stroke-width="2.5" stroke-linecap="round"/>
    <line x1="-259" y1="312" x2="-163" y2="312" stroke="var(--sk-blue-line)" stroke-width="2.5" stroke-linecap="round"/>
    <line x1="-259" y1="322" x2="-163" y2="322" stroke="var(--sk-blue-line)" stroke-width="2.5" stroke-linecap="round"/>
    <line x1="-259" y1="332" x2="-163" y2="332" stroke="var(--sk-blue-line)" stroke-width="2.5" stroke-linecap="round"/>

    <rect x="-148" y="292" width="106" height="50" rx="3" fill="var(--sk-pale-strong)" stroke="var(--sk-blue-line)" stroke-width="2.5"/>
    <line x1="-143" y1="302" x2="-47" y2="302" stroke="var(--sk-blue-line)" stroke-width="2.5" stroke-linecap="round"/>
    <line x1="-143" y1="312" x2="-47" y2="312" stroke="var(--sk-blue-line)" stroke-width="2.5" stroke-linecap="round"/>
    <line x1="-143" y1="322" x2="-47" y2="322" stroke="var(--sk-blue-line)" stroke-width="2.5" stroke-linecap="round"/>
    <line x1="-143" y1="332" x2="-47" y2="332" stroke="var(--sk-blue-line)" stroke-width="2.5" stroke-linecap="round"/>

    <!-- Vertical grip handle -->
    <rect x="-32" y="302" width="8" height="30" rx="3" fill="var(--sk-blue-deep)" stroke="var(--sk-navy)" stroke-width="2"/>
    <circle cx="-28" cy="306" r="1.8" fill="var(--sk-card)"/>
    <circle cx="-28" cy="328" r="1.8" fill="var(--sk-card)"/>

    <!-- Corner reinforcement plates and rivets -->
    <path d="M-288 296 L-288 282 L-274 282" fill="none" stroke="var(--sk-blue-band)" stroke-width="3.5" stroke-linecap="round" stroke-linejoin="round"/>
    <path d="M-288 338 L-288 352 L-274 352" fill="none" stroke="var(--sk-blue-band)" stroke-width="3.5" stroke-linecap="round" stroke-linejoin="round"/>
    <circle cx="-279" cy="291" r="2.3" fill="var(--sk-navy)"/>
    <circle cx="-279" cy="343" r="2.3" fill="var(--sk-navy)"/>
  </g>

  <!-- Right sliding shutter (local x=0 is inner measurement edge) -->
  <g id="visibility-limit-shutter-right" transform="translate(1015 0)">
    <!-- Overhead roller trolleys -->
    <g>
      <path d="M57 264 L75 264 L80 282 L52 282 Z" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="3" stroke-linejoin="round"/>
      <circle cx="66" cy="264" r="11" fill="var(--sk-blue-deep)" stroke="var(--sk-navy)" stroke-width="3.5"/>
      <circle cx="66" cy="264" r="4.5" fill="var(--sk-card)"/>
      <circle cx="59" cy="278" r="2" fill="var(--sk-navy)"/>
      <circle cx="73" cy="278" r="2" fill="var(--sk-navy)"/>
    </g>
    <g>
      <path d="M215 264 L233 264 L238 282 L210 282 Z" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="3" stroke-linejoin="round"/>
      <circle cx="224" cy="264" r="11" fill="var(--sk-blue-deep)" stroke="var(--sk-navy)" stroke-width="3.5"/>
      <circle cx="224" cy="264" r="4.5" fill="var(--sk-card)"/>
      <circle cx="217" cy="278" r="2" fill="var(--sk-navy)"/>
      <circle cx="231" cy="278" r="2" fill="var(--sk-navy)"/>
    </g>

    <!-- Shutter frame body -->
    <rect x="0" y="280" width="290" height="74" rx="6" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="4.5" stroke-linejoin="round"/>
    <!-- Inner measurement jaw stile and pointer flange -->
    <path d="M18 280 L4 280 Q0 280 0 286 L0 362 L16 354 L18 354 Z" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="3.5" stroke-linejoin="round"/>

    <!-- Louvered recessed panels -->
    <rect x="42" y="292" width="106" height="50" rx="3" fill="var(--sk-pale-strong)" stroke="var(--sk-blue-line)" stroke-width="2.5"/>
    <line x1="47" y1="302" x2="143" y2="302" stroke="var(--sk-blue-line)" stroke-width="2.5" stroke-linecap="round"/>
    <line x1="47" y1="312" x2="143" y2="312" stroke="var(--sk-blue-line)" stroke-width="2.5" stroke-linecap="round"/>
    <line x1="47" y1="322" x2="143" y2="322" stroke="var(--sk-blue-line)" stroke-width="2.5" stroke-linecap="round"/>
    <line x1="47" y1="332" x2="143" y2="332" stroke="var(--sk-blue-line)" stroke-width="2.5" stroke-linecap="round"/>

    <rect x="158" y="292" width="106" height="50" rx="3" fill="var(--sk-pale-strong)" stroke="var(--sk-blue-line)" stroke-width="2.5"/>
    <line x1="163" y1="302" x2="259" y2="302" stroke="var(--sk-blue-line)" stroke-width="2.5" stroke-linecap="round"/>
    <line x1="163" y1="312" x2="259" y2="312" stroke="var(--sk-blue-line)" stroke-width="2.5" stroke-linecap="round"/>
    <line x1="163" y1="322" x2="259" y2="322" stroke="var(--sk-blue-line)" stroke-width="2.5" stroke-linecap="round"/>
    <line x1="163" y1="332" x2="259" y2="332" stroke="var(--sk-blue-line)" stroke-width="2.5" stroke-linecap="round"/>

    <!-- Vertical grip handle -->
    <rect x="24" y="302" width="8" height="30" rx="3" fill="var(--sk-blue-deep)" stroke="var(--sk-navy)" stroke-width="2"/>
    <circle cx="28" cy="306" r="1.8" fill="var(--sk-card)"/>
    <circle cx="28" cy="328" r="1.8" fill="var(--sk-card)"/>

    <!-- Corner reinforcement plates and rivets -->
    <path d="M288 296 L288 282 L274 282" fill="none" stroke="var(--sk-blue-band)" stroke-width="3.5" stroke-linecap="round" stroke-linejoin="round"/>
    <path d="M288 338 L288 352 L274 352" fill="none" stroke="var(--sk-blue-band)" stroke-width="3.5" stroke-linecap="round" stroke-linejoin="round"/>
    <circle cx="279" cy="291" r="2.3" fill="var(--sk-navy)"/>
    <circle cx="279" cy="343" r="2.3" fill="var(--sk-navy)"/>
  </g>

  <!-- Vernier caliper holding Event duration at the pulse (lifts by translate(0 -76) to compare against shutters) -->
  <g id="visibility-limit-caliper" transform="translate(0 0)">
    <!-- Main graduated scale beam -->
    <rect x="885" y="376" width="190" height="18" rx="3" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="3.5" stroke-linejoin="round"/>
    <g id="visibility-limit-caliper-ticks"></g>
    <rect x="1072" y="374" width="6" height="22" rx="2" fill="var(--sk-blue-deep)" stroke="var(--sk-navy)" stroke-width="2.5"/>

    <!-- Fixed left jaw (inner knife-edge flush at x=905) -->
    <g id="visibility-limit-caliper-jaw-left">
      <path d="M885 376 L905 376 L905 486 L899 472 L891 440 L885 400 Z" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="3.5" stroke-linejoin="round"/>
      <line x1="905" y1="395" x2="905" y2="484" stroke="var(--sk-accent)" stroke-width="3.5" stroke-linecap="round"/>
    </g>

    <!-- Sliding right jaw and vernier carriage (inner knife-edge flush at x=1015) -->
    <g id="visibility-limit-caliper-jaw-right">
      <path d="M1015 376 L1035 376 L1035 400 L1029 440 L1021 472 L1015 486 Z" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="3.5" stroke-linejoin="round"/>
      <rect x="1015" y="371" width="32" height="28" rx="4" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="3"/>
      <rect x="1025" y="365" width="12" height="6" rx="2" fill="var(--sk-blue-deep)" stroke="var(--sk-navy)" stroke-width="2"/>
      <line x1="1015" y1="395" x2="1015" y2="484" stroke="var(--sk-accent)" stroke-width="3.5" stroke-linecap="round"/>
    </g>
  </g>

  <!-- Left paper take-up drum / roller -->
  <g id="visibility-limit-takeup-roller">
    <ellipse cx="24" cy="516" rx="26" ry="5" fill="var(--sk-pale-strong)"/>
    <rect x="6" y="384" width="36" height="114" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="4"/>
    <rect x="13" y="386" width="8" height="110" fill="var(--sk-pale)"/>
    <g clip-path="url(#visibility-limit-roller-clip)">
      <g id="visibility-limit-roller-bands">
        <line x1="6" y1="406" x2="42" y2="406" stroke="var(--sk-pale-border)" stroke-width="2.5"/>
        <line x1="6" y1="430" x2="42" y2="430" stroke="var(--sk-pale-border)" stroke-width="2.5"/>
        <line x1="6" y1="454" x2="42" y2="454" stroke="var(--sk-pale-border)" stroke-width="2.5"/>
        <line x1="6" y1="478" x2="42" y2="478" stroke="var(--sk-pale-border)" stroke-width="2.5"/>
      </g>
    </g>
    <rect x="0" y="374" width="48" height="12" rx="4" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="3.5"/>
    <rect x="0" y="496" width="48" height="12" rx="4" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="3.5"/>
    <rect x="19" y="366" width="10" height="8" rx="2" fill="var(--sk-blue-deep)" stroke="var(--sk-navy)" stroke-width="2.5"/>
    <rect x="19" y="508" width="10" height="8" rx="2" fill="var(--sk-blue-deep)" stroke="var(--sk-navy)" stroke-width="2.5"/>
  </g>

  <!-- Right chart recorder write-head housing and vertical sliding pen carriage -->
  <g id="visibility-limit-recorder-head">
    <rect x="1880" y="372" width="44" height="138" rx="6" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="4"/>
    <rect x="1880" y="380" width="16" height="122" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="2.5"/>
    <line x1="1902" y1="406" x2="1914" y2="406" stroke="var(--sk-card)" stroke-width="3" stroke-linecap="round"/>
    <line x1="1902" y1="418" x2="1914" y2="418" stroke="var(--sk-card)" stroke-width="3" stroke-linecap="round"/>
    <line x1="1902" y1="430" x2="1914" y2="430" stroke="var(--sk-card)" stroke-width="3" stroke-linecap="round"/>
    <circle cx="1908" cy="388" r="3" fill="var(--sk-card)"/>
    <circle cx="1908" cy="494" r="3" fill="var(--sk-card)"/>

    <!-- Twin vertical guide rods -->
    <line x1="1868" y1="384" x2="1868" y2="498" stroke="var(--sk-navy)" stroke-width="3.5" stroke-linecap="round"/>
    <line x1="1876" y1="384" x2="1876" y2="498" stroke="var(--sk-blue-line)" stroke-width="2.5" stroke-linecap="round"/>
    <rect x="1862" y="376" width="20" height="10" rx="3" fill="var(--sk-blue-deep)" stroke="var(--sk-navy)" stroke-width="2.5"/>
    <rect x="1862" y="496" width="20" height="10" rx="3" fill="var(--sk-blue-deep)" stroke="var(--sk-navy)" stroke-width="2.5"/>

    <!-- Sliding pen carriage (local y=0 corresponds to baseline y=486; shift dy = y - 486) -->
    <g id="visibility-limit-pen-carriage" transform="translate(0 0)">
      <rect x="1863" y="478" width="18" height="16" rx="3" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="3"/>
      <polygon points="1863,481 1863,491 1854,486" fill="var(--sk-navy)"/>
      <circle cx="1854" cy="486" r="3.5" fill="var(--sk-accent)"/>
    </g>
  </g>

  </g>
  <!-- Labels with crisp white backing plates (all 40 px, weight 650, only allowed labels) -->
  <g id="visibility-limit-label-raw" transform="translate(0 -7)">
    <rect x="108" y="183" width="256" height="50" rx="10" fill="var(--sk-card)" stroke="var(--sk-pale-border)" stroke-width="2.5"/>
    <text x="236" y="222" text-anchor="middle" font-family="inherit" font-size="40" font-weight="650" fill="var(--sk-navy)">Raw trace</text>
  </g>

  <g id="visibility-limit-label-event" transform="translate(0 -7)">
    <rect x="508" y="183" width="356" height="50" rx="10" fill="var(--sk-card)" stroke="var(--sk-pale-border)" stroke-width="2.5"/>
    <text x="686" y="222" text-anchor="middle" font-family="inherit" font-size="40" font-weight="650" fill="var(--sk-navy)">Event duration</text>
  </g>

  <g id="visibility-limit-label-summary" transform="translate(0 1)">
    <rect x="108" y="516" width="248" height="56" rx="10" fill="var(--sk-card)" stroke="var(--sk-pale-border)" stroke-width="2.5"/>
    <text x="232" y="556" text-anchor="middle" font-family="inherit" font-size="40" font-weight="650" fill="var(--sk-navy)">Summary</text>
  </g>
</svg>`;
