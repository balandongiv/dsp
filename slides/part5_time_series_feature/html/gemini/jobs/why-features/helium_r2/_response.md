FILE: scene.svg.js
const ART = `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 236 1920 640" id="why-features-svg">
  <defs>
    <!-- Active paper strip clip (between rollers) -->
    <clipPath id="why-features-clip-paper">
      <rect x="44" y="622" width="1832" height="162"/>
    </clipPath>
    <!-- Active waveform zone left of live stylus -->
    <clipPath id="why-features-clip-wave">
      <rect x="44" y="672" width="1670" height="108"/>
    </clipPath>
    <!-- Trailing bracket window clip -->
    <clipPath id="why-features-clip-bracket">
      <rect x="1414" y="674" width="266" height="102"/>
    </clipPath>
    <!-- Step 3 retracing cursor dynamic clip -->
    <clipPath id="why-features-clip-retrace">
      <rect id="why-features-retrace-clip-rect" x="380" y="674" width="0" height="102"/>
    </clipPath>
    <!-- Keep machine ground shadows flush above y=620 -->
    <clipPath id="why-features-clip-above-rail">
      <rect x="0" y="420" width="1920" height="200"/>
    </clipPath>
    <!-- Keep gearbox sight glass contents inside window -->
    <clipPath id="why-features-clip-gearbox">
      <rect x="918" y="464" width="60" height="58" rx="6"/>
    </clipPath>
  </defs>

  <!-- Subtle flat ground shadows strictly above the ground line -->
  <g clip-path="url(#why-features-clip-above-rail)">
    <ellipse cx="320" cy="620" rx="185" ry="9" fill="var(--sk-pale-strong)"/>
    <ellipse cx="786" cy="620" rx="224" ry="9" fill="var(--sk-pale-strong)"/>
  </g>

  <!-- =========================================================
       FULL-WIDTH CHART RECORDER STRIP (x 0-1920, y 620-860)
       ========================================================= -->
  <g id="why-features-recorder">
    <!-- Main graph paper background -->
    <rect x="42" y="620" width="1836" height="164" fill="var(--sk-card)"/>

    <!-- Scrolling vertical gridlines (translated smoothly in draw) -->
    <g clip-path="url(#why-features-clip-paper)">
      <g id="why-features-grid"></g>
    </g>

    <!-- Static horizontal chart reference lines -->
    <line x1="42" y1="684" x2="1878" y2="684" stroke="var(--sk-pale-strong)" stroke-width="2"/>
    <line x1="42" y1="726" x2="1878" y2="726" stroke="var(--sk-pale-border)" stroke-width="2.2" stroke-dasharray="10 8"/>
    <line x1="42" y1="768" x2="1878" y2="768" stroke="var(--sk-pale-strong)" stroke-width="2"/>

    <!-- Lower calm recorder frame apron (holds p3 with plate:true) -->
    <rect x="42" y="784" width="1836" height="74" fill="var(--sk-pale)"/>
    <line x1="42" y1="784" x2="1878" y2="784" stroke="var(--sk-blue-line)" stroke-width="3"/>
    <!-- Decorative corner rivets on lower apron far clear of p3 -->
    <circle cx="66" cy="806" r="4" fill="var(--sk-card)" stroke="var(--sk-blue-line)" stroke-width="2"/>
    <circle cx="66" cy="838" r="4" fill="var(--sk-card)" stroke="var(--sk-blue-line)" stroke-width="2"/>
    <circle cx="1854" cy="806" r="4" fill="var(--sk-card)" stroke="var(--sk-blue-line)" stroke-width="2"/>
    <circle cx="1854" cy="838" r="4" fill="var(--sk-card)" stroke="var(--sk-blue-line)" stroke-width="2"/>

    <!-- Bottom solid frame rail at y=858 -->
    <rect x="-2" y="856" width="1924" height="10" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="4" stroke-linejoin="round"/>

    <!-- Step 3 past comparison interval backdrop & dashed bounds -->
    <g id="why-features-retrace-group" opacity="0">
      <rect x="380" y="674" width="740" height="102" rx="6" fill="var(--sk-pale)" opacity="0.55"/>
      <line x1="380" y1="674" x2="380" y2="776" stroke="var(--sk-blue-line)" stroke-width="2.5" stroke-dasharray="7 6" stroke-linecap="round"/>
      <line x1="1120" y1="674" x2="1120" y2="776" stroke="var(--sk-blue-line)" stroke-width="2.5" stroke-dasharray="7 6" stroke-linecap="round"/>
      <!-- Animated retraced ribbon and orange waveform clipped from x=380 to cursor -->
      <g clip-path="url(#why-features-clip-retrace)">
        <path id="why-features-retrace-fill" d="" fill="var(--sk-accent-soft)" opacity="0.82"/>
        <path id="why-features-retrace-wave" d="" fill="none" stroke="var(--sk-accent)" stroke-width="4.5" stroke-linecap="round" stroke-linejoin="round"/>
      </g>
    </g>

    <!-- Trailing bracket soft background highlight -->
    <rect x="1414" y="674" width="266" height="102" rx="6" fill="var(--sk-accent-soft)" opacity="0.62"/>

    <!-- Main recorded waveform path (moves right-to-left out of stylus x=1712) -->
    <g clip-path="url(#why-features-clip-wave)">
      <path id="why-features-wave-main" d="" fill="none" stroke="var(--sk-blue-band)" stroke-width="4" stroke-linecap="round" stroke-linejoin="round"/>
      <!-- Active orange segment inside trailing bracket -->
      <g clip-path="url(#why-features-clip-bracket)">
        <path id="why-features-wave-active" d="" fill="none" stroke="var(--sk-accent)" stroke-width="4.8" stroke-linecap="round" stroke-linejoin="round"/>
      </g>
    </g>

    <!-- Sample dots inside trailing bracket & fading exit trail (built in setup) -->
    <g id="why-features-dots-exit"></g>
    <g id="why-features-dots-bracket"></g>

    <!-- Step 2 subtle pulse indicator along bracket left exit jaw -->
    <line id="why-features-exit-jaw-glow" x1="1414" y1="674" x2="1414" y2="776" stroke="var(--sk-accent)" stroke-width="9" stroke-linecap="round" opacity="0"/>

    <!-- Trailing open-top orange bracket on strip -->
    <g id="why-features-bracket">
      <path d="M 1414 674 L 1414 776 L 1680 776 L 1680 674" fill="none" stroke="var(--sk-accent)" stroke-width="5" stroke-linecap="round" stroke-linejoin="round"/>
      <!-- Subtle top jaw ticks marking mouth width -->
      <line x1="1406" y1="674" x2="1428" y2="674" stroke="var(--sk-accent)" stroke-width="5" stroke-linecap="round"/>
      <line x1="1666" y1="674" x2="1688" y2="674" stroke="var(--sk-accent)" stroke-width="5" stroke-linecap="round"/>
    </g>

    <!-- Step 3 sweeping cursor line & wave rider dot -->
    <g id="why-features-cursor-wrap" opacity="0">
      <g id="why-features-cursor-x" transform="translate(380, 0)">
        <line x1="0" y1="674" x2="0" y2="776" stroke="var(--sk-accent)" stroke-width="3.5" stroke-linecap="round"/>
        <polygon points="-9,664 9,664 0,676" fill="var(--sk-accent)" stroke="var(--sk-navy)" stroke-width="2" stroke-linejoin="round"/>
        <circle id="why-features-cursor-dot" cx="0" cy="726" r="8.5" fill="var(--sk-accent)" stroke="var(--sk-card)" stroke-width="3"/>
      </g>
    </g>

    <!-- Top ground line / recorder bezel rail at y=620 -->
    <line x1="-2" y1="620" x2="1922" y2="620" stroke="var(--sk-navy)" stroke-width="5" stroke-linecap="round"/>

    <!-- Left take-up roller assembly (full-bleed edge x=0) -->
    <g id="why-features-roller-left">
      <rect x="-4" y="614" width="48" height="252" rx="6" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="4.5" stroke-linejoin="round"/>
      <line x1="34" y1="618" x2="34" y2="862" stroke="var(--sk-blue-line)" stroke-width="2.5"/>
      <!-- Tension guide pin -->
      <circle cx="44" cy="642" r="6" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2.5"/>
      <circle cx="44" cy="766" r="6" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2.5"/>
      <!-- Rotating spool drum -->
      <g id="why-features-drum-left" transform="translate(18, 704)">
        <circle cx="0" cy="0" r="18" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="3"/>
        <line x1="-12" y1="0" x2="12" y2="0" stroke="var(--sk-card)" stroke-width="2.5" stroke-linecap="round"/>
        <line x1="0" y1="-12" x2="0" y2="12" stroke="var(--sk-card)" stroke-width="2.5" stroke-linecap="round"/>
        <circle cx="0" cy="0" r="5" fill="var(--sk-navy)"/>
      </g>
      <circle cx="18" cy="822" r="8" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2.5"/>
      <circle cx="18" cy="822" r="3" fill="var(--sk-blue-line)"/>
    </g>

    <!-- Right supply roller assembly (full-bleed edge x=1920) -->
    <g id="why-features-roller-right">
      <rect x="1876" y="614" width="48" height="252" rx="6" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="4.5" stroke-linejoin="round"/>
      <line x1="1886" y1="618" x2="1886" y2="862" stroke="var(--sk-blue-line)" stroke-width="2.5"/>
      <!-- Tension guide pin -->
      <circle cx="1876" cy="642" r="6" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2.5"/>
      <circle cx="1876" cy="766" r="6" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2.5"/>
      <!-- Rotating spool drum -->
      <g id="why-features-drum-right" transform="translate(1902, 704)">
        <circle cx="0" cy="0" r="18" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="3"/>
        <line x1="-12" y1="0" x2="12" y2="0" stroke="var(--sk-card)" stroke-width="2.5" stroke-linecap="round"/>
        <line x1="0" y1="-12" x2="0" y2="12" stroke="var(--sk-card)" stroke-width="2.5" stroke-linecap="round"/>
        <circle cx="0" cy="0" r="5" fill="var(--sk-navy)"/>
      </g>
      <circle cx="1902" cy="822" r="8" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2.5"/>
      <circle cx="1902" cy="822" r="3" fill="var(--sk-blue-line)"/>
    </g>

    <!-- Record label plate on upper calm margin (clear of waveform and p3) -->
    <g id="why-features-label-record">
      <rect x="112" y="628" width="168" height="46" rx="8" fill="var(--sk-card)" stroke="var(--sk-pale-border)" stroke-width="2.5"/>
      <text x="196" y="662" text-anchor="middle" font-family="inherit" font-size="36" font-weight="650" fill="var(--sk-navy)">Record</text>
    </g>
  </g>

  <!-- =========================================================
       STATION 1A (LEFT): HYDRO-TURBINE IN CUTAWAY VIEW
       ========================================================= -->
  <g id="why-features-turbine">
    <!-- Left intake pipe extending cleanly past x=0 -->
    <rect x="-4" y="482" width="234" height="64" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="4.5" stroke-linejoin="round"/>
    <!-- Draft tube housing down to ground rail y=620 -->
    <rect x="238" y="566" width="80" height="54" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="4.5" stroke-linejoin="round"/>
    <rect x="228" y="608" width="100" height="12" rx="2" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="3.5" stroke-linejoin="round"/>

    <!-- Cast-iron A-frame turbine support legs -->
    <path d="M 206 566 L 234 566 L 226 620 L 188 620 Z" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="4" stroke-linejoin="round"/>
    <path d="M 322 566 L 350 566 L 368 620 L 330 620 Z" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="4" stroke-linejoin="round"/>
    <rect x="182" y="610" width="52" height="10" rx="2" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="2.5"/>
    <rect x="322" y="610" width="52" height="10" rx="2" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="2.5"/>

    <!-- Outer spiral/volute casing circle -->
    <circle cx="278" cy="524" r="76" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="4.5"/>

    <!-- Cutaway continuous water cavity (flat pale fill) -->
    <rect x="-4" y="494" width="250" height="40" fill="var(--sk-pale)"/>
    <rect x="250" y="556" width="56" height="58" fill="var(--sk-pale)"/>
    <circle cx="278" cy="524" r="59" fill="var(--sk-pale)" stroke="var(--sk-blue-line)" stroke-width="2.5"/>
    <!-- Inner pipe edge lines -->
    <line x1="-4" y1="494" x2="222" y2="494" stroke="var(--sk-blue-line)" stroke-width="2.5"/>
    <line x1="-4" y1="534" x2="222" y2="534" stroke="var(--sk-blue-line)" stroke-width="2.5"/>

    <!-- Animated water flow streaks inside intake and draft tube -->
    <path id="why-features-water-in" d="M -8 504 L 222 504 M -8 514 L 218 514 M -8 524 L 222 524" fill="none" stroke="var(--sk-blue-line)" stroke-width="2.8" stroke-dasharray="18 18" stroke-linecap="round"/>
    <path id="why-features-water-out" d="M 264 574 L 264 612 M 278 574 L 278 612 M 292 574 L 292 612" fill="none" stroke="var(--sk-blue-line)" stroke-width="2.8" stroke-dasharray="12 12" stroke-linecap="round"/>

    <!-- Bolted pipe flanges on intake duct -->
    <g>
      <rect x="64" y="472" width="16" height="84" rx="4" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="3.5" stroke-linejoin="round"/>
      <circle cx="72" cy="482" r="2.8" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="1.8"/>
      <circle cx="72" cy="546" r="2.8" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="1.8"/>
      <rect x="158" y="472" width="16" height="84" rx="4" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="3.5" stroke-linejoin="round"/>
      <circle cx="166" cy="482" r="2.8" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="1.8"/>
      <circle cx="166" cy="546" r="2.8" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="1.8"/>
    </g>

    <!-- Casing ring flange bolts (populated in setup) -->
    <g id="why-features-turbine-bolts"></g>

    <!-- Revolving 6-blade hydro runner wheel (populated/rotated in setup/draw) -->
    <g id="why-features-turbine-runner" transform="translate(278, 524)"></g>

    <!-- Horizontal drive shaft & bolted coupling to generator -->
    <rect x="348" y="516" width="42" height="16" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="3.5"/>
    <rect x="364" y="508" width="10" height="32" rx="2" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="2.5"/>
    <line x1="364" y1="518" x2="374" y2="518" stroke="var(--sk-card)" stroke-width="2"/>
    <line x1="364" y1="530" x2="374" y2="530" stroke="var(--sk-card)" stroke-width="2"/>

    <!-- Generator unit beside turbine -->
    <g id="why-features-generator">
      <!-- Generator feet on y=620 -->
      <path d="M 398 566 L 414 566 L 410 620 L 386 620 Z" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="3.5" stroke-linejoin="round"/>
      <path d="M 456 566 L 472 566 L 484 620 L 460 620 Z" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="3.5" stroke-linejoin="round"/>
      <rect x="380" y="610" width="110" height="10" rx="2" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="2.5"/>
      <!-- Main ribbed stator housing -->
      <rect x="386" y="482" width="100" height="86" rx="14" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="4.5"/>
      <rect x="386" y="482" width="22" height="86" rx="10" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="3"/>
      <rect x="466" y="482" width="20" height="86" rx="8" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="3"/>
      <!-- Cooling fins -->
      <g stroke="var(--sk-blue-line)" stroke-width="2.6" stroke-linecap="round">
        <line x1="414" y1="496" x2="460" y2="496"/>
        <line x1="414" y1="507" x2="460" y2="507"/>
        <line x1="414" y1="518" x2="460" y2="518"/>
        <line x1="414" y1="529" x2="460" y2="529"/>
        <line x1="414" y1="540" x2="460" y2="540"/>
        <line x1="414" y1="551" x2="460" y2="551"/>
      </g>
      <!-- Top terminal / sensor pickup box -->
      <rect x="406" y="454" width="52" height="28" rx="5" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="3.5"/>
      <circle cx="416" cy="462" r="2.2" fill="var(--sk-navy)"/>
      <circle cx="448" cy="462" r="2.2" fill="var(--sk-navy)"/>
      <!-- Sensor cable gland + Step 1 accent pulse ring -->
      <circle id="why-features-pulse-turbine" cx="458" cy="468" r="14" fill="var(--sk-accent-soft)" opacity="0.8"/>
      <circle cx="458" cy="468" r="7" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="2.5"/>
    </g>
  </g>

  <!-- =========================================================
       STATION 1B (MIDDLE): FACTORY MACHINE (MOTOR + BELT + FLYWHEEL + GEARBOX)
       ========================================================= -->
  <g id="why-features-factory">
    <!-- Cast base plinth resting flush at y=620 -->
    <rect x="574" y="594" width="424" height="26" rx="5" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="4.5" stroke-linejoin="round"/>
    <g fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2">
      <circle cx="592" cy="607" r="3.5"/>
      <circle cx="718" cy="607" r="3.5"/>
      <circle cx="842" cy="607" r="3.5"/>
      <circle cx="978" cy="607" r="3.5"/>
    </g>

    <!-- Electric drive motor (left) -->
    <g id="why-features-motor">
      <path d="M 604 568 L 622 568 L 618 594 L 594 594 Z" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="3.5" stroke-linejoin="round"/>
      <path d="M 664 568 L 682 568 L 690 594 L 668 594 Z" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="3.5" stroke-linejoin="round"/>
      <rect x="590" y="498" width="102" height="76" rx="12" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="4.5"/>
      <!-- Left fan grille bell -->
      <path d="M 608 498 L 602 498 A 12 12 0 0 0 590 510 L 590 562 A 12 12 0 0 0 602 574 L 608 574 Z" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="3"/>
      <g stroke="var(--sk-blue-line)" stroke-width="2.2" stroke-linecap="round">
        <line x1="596" y1="514" x2="603" y2="514"/>
        <line x1="596" y1="525" x2="603" y2="525"/>
        <line x1="596" y1="536" x2="603" y2="536"/>
        <line x1="596" y1="547" x2="603" y2="547"/>
        <line x1="596" y1="558" x2="603" y2="558"/>
      </g>
      <!-- Motor cooling fins -->
      <g stroke="var(--sk-blue-line)" stroke-width="2.5" stroke-linecap="round">
        <line x1="616" y1="512" x2="682" y2="512"/>
        <line x1="616" y1="524" x2="682" y2="524"/>
        <line x1="616" y1="536" x2="682" y2="536"/>
        <line x1="616" y1="548" x2="682" y2="548"/>
        <line x1="616" y1="560" x2="682" y2="560"/>
      </g>
      <!-- Motor top junction cap -->
      <rect x="624" y="476" width="38" height="22" rx="4" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="3"/>
      <!-- Output shaft stub -->
      <rect x="692" y="530" width="18" height="12" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="2.5"/>
    </g>

    <!-- Heavy A-frame pedestal supporting flywheel -->
    <path d="M 800 594 L 826 514 L 858 514 L 884 594 Z" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="4" stroke-linejoin="round"/>
    <path d="M 822 586 L 842 544 L 862 586 Z" fill="var(--sk-pale)" stroke="var(--sk-blue-line)" stroke-width="2.2" stroke-linejoin="round"/>

    <!-- Continuous exact tangent drive belt (motor r=20 to inner flywheel pulley r=32) -->
    <path d="M 705.0 516.6 L 833.9 483.0 A 32 32 0 1 1 844.4 545.9 L 711.5 555.9 A 20 20 0 0 1 705.0 516.6 Z" fill="none" stroke="var(--sk-navy)" stroke-width="8" stroke-linejoin="round"/>
    <path id="why-features-belt-tread" d="M 705.0 516.6 L 833.9 483.0 A 32 32 0 1 1 844.4 545.9 L 711.5 555.9 A 20 20 0 0 1 705.0 516.6 Z" fill="none" stroke="var(--sk-pale-strong)" stroke-width="2.6" stroke-dasharray="10 10" stroke-linecap="round"/>

    <!-- Rotating small motor drive pulley -->
    <g id="why-features-pulley" transform="translate(710, 536)">
      <circle cx="0" cy="0" r="20" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="3.5"/>
      <circle cx="0" cy="0" r="12" fill="var(--sk-pale)" stroke="var(--sk-blue-line)" stroke-width="2"/>
      <line x1="-11" y1="0" x2="11" y2="0" stroke="var(--sk-navy)" stroke-width="2.8" stroke-linecap="round"/>
      <line x1="0" y1="-11" x2="0" y2="11" stroke="var(--sk-navy)" stroke-width="2.8" stroke-linecap="round"/>
      <circle cx="0" cy="0" r="4.5" fill="var(--sk-navy)"/>
    </g>

    <!-- Rotating large spoked flywheel (populated with 5 spokes in setup) -->
    <g id="why-features-flywheel" transform="translate(842, 514)"></g>

    <!-- Right-side gearbox & reciprocating plunger housing -->
    <g id="why-features-gearbox">
      <rect x="904" y="448" width="88" height="146" rx="10" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="4.5" stroke-linejoin="round"/>
      <!-- Corner bolts -->
      <circle cx="914" cy="458" r="2.3" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="1.6"/>
      <circle cx="982" cy="458" r="2.3" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="1.6"/>
      <circle cx="914" cy="584" r="2.3" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="1.6"/>
      <circle cx="982" cy="584" r="2.3" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="1.6"/>

      <!-- Cutaway sight glass showing meshing spur gears -->
      <rect x="918" y="464" width="60" height="58" rx="6" fill="var(--sk-card)" stroke="var(--sk-blue-line)" stroke-width="2.8"/>
      <g clip-path="url(#why-features-clip-gearbox)">
        <g id="why-features-gear-1" transform="translate(938, 501)"></g>
        <g id="why-features-gear-2" transform="translate(959, 483)"></g>
      </g>

      <!-- Lower reciprocating plunger guide slot -->
      <rect x="932" y="532" width="32" height="52" rx="5" fill="var(--sk-pale)" stroke="var(--sk-blue-line)" stroke-width="2.5"/>
      <g id="why-features-plunger" transform="translate(0, 0)">
        <rect x="943" y="532" width="10" height="26" fill="var(--sk-navy)"/>
        <rect x="936" y="556" width="24" height="14" rx="3" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="2.5"/>
        <circle cx="948" cy="563" r="2.5" fill="var(--sk-card)"/>
      </g>

      <!-- Side sensor gland + Step 2 accent pulse ring -->
      <circle id="why-features-pulse-factory" cx="992" cy="492" r="14" fill="var(--sk-accent-soft)" opacity="0"/>
      <circle cx="992" cy="492" r="7" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="2.5"/>
    </g>
  </g>

  <!-- =========================================================
       CABLES & COMBINER BOX (machines -> stylus at x=1712)
       ========================================================= -->
  <g id="why-features-cables">
    <!-- Turbine sensor cable base + animated signal dashes -->
    <path d="M 465 468 C 512 468, 506 594, 548 604 L 1054 604" fill="none" stroke="var(--sk-navy)" stroke-width="6.5" stroke-linecap="round" stroke-linejoin="round"/>
    <path id="why-features-cable-t-pulse" d="M 465 468 C 512 468, 506 594, 548 604 L 1054 604" fill="none" stroke="var(--sk-pale-strong)" stroke-width="2.5" stroke-dasharray="10 28" stroke-linecap="round"/>

    <!-- Factory sensor cable base + animated signal dashes -->
    <path d="M 999 492 C 1030 492, 1022 586, 1054 586" fill="none" stroke="var(--sk-navy)" stroke-width="6.5" stroke-linecap="round" stroke-linejoin="round"/>
    <path id="why-features-cable-f-pulse" d="M 999 492 C 1030 492, 1022 586, 1054 586" fill="none" stroke="var(--sk-pale-strong)" stroke-width="2.5" stroke-dasharray="10 28" stroke-linecap="round"/>

    <!-- Trunk signal cable to live stylus carriage -->
    <path d="M 1116 604 L 1696 604" fill="none" stroke="var(--sk-navy)" stroke-width="7" stroke-linecap="round"/>
    <path id="why-features-cable-main-pulse" d="M 1116 604 L 1696 604" fill="none" stroke="var(--sk-pale-strong)" stroke-width="2.6" stroke-dasharray="12 28" stroke-linecap="round"/>

    <!-- Cable saddle clips along rail -->
    <g fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="2">
      <rect x="650" y="596" width="10" height="16" rx="2"/>
      <rect x="780" y="596" width="10" height="16" rx="2"/>
      <rect x="910" y="596" width="10" height="16" rx="2"/>
      <rect x="1210" y="596" width="10" height="16" rx="2"/>
      <rect x="1330" y="596" width="10" height="16" rx="2"/>
    </g>

    <!-- Combiner / junction terminal box -->
    <rect x="1054" y="572" width="62" height="48" rx="6" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="4" stroke-linejoin="round"/>
    <circle cx="1064" cy="582" r="2.2" fill="var(--sk-navy)"/>
    <circle cx="1106" cy="582" r="2.2" fill="var(--sk-navy)"/>
    <circle cx="1085" cy="596" r="8" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="2.5"/>
    <circle cx="1085" cy="596" r="3" fill="var(--sk-card)"/>
  </g>

  <!-- Schematic label plate in open sky bay between machines and plate -->
  <g id="why-features-label-schematic">
    <rect x="1036" y="436" width="236" height="46" rx="8" fill="var(--sk-card)" stroke="var(--sk-pale-border)" stroke-width="2.5"/>
    <text x="1154" y="470" text-anchor="middle" font-family="inherit" font-size="36" font-weight="650" fill="var(--sk-navy)">Schematic</text>
  </g>

  <!-- =========================================================
       FUNNEL (bracket x 1414-1680 up to plate y=566)
       ========================================================= -->
  <g id="why-features-funnel">
    <polygon points="1414,674 1680,674 1656,566 1446,566" fill="var(--sk-accent-soft)" opacity="0.54"/>
    <line x1="1414" y1="674" x2="1446" y2="566" stroke="var(--sk-accent)" stroke-width="3.5" stroke-dasharray="10 8" stroke-linecap="round"/>
    <line x1="1680" y1="674" x2="1656" y2="566" stroke="var(--sk-accent)" stroke-width="3.5" stroke-dasharray="10 8" stroke-linecap="round"/>
    <!-- Rising sample beads converging toward center (populated in setup) -->
    <g id="why-features-funnel-beads"></g>
  </g>

  <!-- =========================================================
       LIVE STYLUS PEN CARRIAGE (x=1712, clear right of bracket)
       ========================================================= -->
  <g id="why-features-stylus-assembly">
    <!-- Guide rail slot down into chart strip -->
    <line x1="1712" y1="620" x2="1712" y2="776" stroke="var(--sk-pale-border)" stroke-width="4" stroke-linecap="round"/>
    <!-- Upper carriage head seated on ground line -->
    <rect x="1696" y="590" width="32" height="32" rx="6" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="3.5" stroke-linejoin="round"/>
    <circle cx="1712" cy="606" r="5" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2"/>
    <!-- Animated sliding stylus nib -->
    <g id="why-features-stylus-nib" transform="translate(1712, 726)">
      <rect x="-11" y="-12" width="22" height="24" rx="5" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="3"/>
      <circle cx="0" cy="0" r="6" fill="var(--sk-accent)" stroke="var(--sk-card)" stroke-width="2.2"/>
    </g>
  </g>

  <!-- =========================================================
       STATION 2 (RIGHT): "ONE NUMBER" PLATE
       ========================================================= -->
  <g id="why-features-plate">
    <!-- Flat offset shadow -->
    <rect x="1314" y="400" width="496" height="172" rx="18" fill="var(--sk-pale-strong)"/>
    <!-- Main white card plate -->
    <rect x="1310" y="394" width="496" height="172" rx="18" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="4.5" stroke-linejoin="round"/>
    <!-- Decorative corner rivets -->
    <circle cx="1332" cy="414" r="3.5" fill="var(--sk-pale)" stroke="var(--sk-pale-border)" stroke-width="2"/>
    <circle cx="1784" cy="414" r="3.5" fill="var(--sk-pale)" stroke="var(--sk-pale-border)" stroke-width="2"/>
    <circle cx="1332" cy="546" r="3.5" fill="var(--sk-pale)" stroke="var(--sk-pale-border)" stroke-width="2"/>
    <circle cx="1784" cy="546" r="3.5" fill="var(--sk-pale)" stroke="var(--sk-pale-border)" stroke-width="2"/>
    <!-- Funnel entry flange collar along bottom edge -->
    <rect x="1446" y="556" width="210" height="12" rx="4" fill="var(--sk-accent-soft)" stroke="var(--sk-accent)" stroke-width="3"/>

    <!-- Allowed label -->
    <text x="1558" y="447" text-anchor="middle" font-family="inherit" font-size="40" font-weight="650" fill="var(--sk-navy)">One number</text>

    <!-- Rolling plain bar readout (no invented value or numbers) -->
    <rect x="1358" y="478" width="400" height="50" rx="10" fill="var(--sk-pale)" stroke="var(--sk-pale-border)" stroke-width="2.5"/>
    <!-- Faint unlabelled guide lines -->
    <g stroke="var(--sk-pale-strong)" stroke-width="2">
      <line x1="1458" y1="484" x2="1458" y2="522"/>
      <line x1="1558" y1="484" x2="1558" y2="522"/>
      <line x1="1658" y1="484" x2="1658" y2="522"/>
    </g>
    <rect id="why-features-bar" x="1364" y="484" width="210" height="38" rx="6" fill="var(--sk-accent)"/>
  </g>
</svg>`;

FILE: scene.js
Scene.register('why-features', (function () {
  'use strict';

  var NS = 'http://www.w3.org/2000/svg';

  // Physical constants matching scene.svg.js geometry
  var X_PEN = 1712;
  var X_WAVE_START = 44;
  var Y_CENTER = 726;
  var Y_AMP = 42;
  var V_STRIP = 70; // px/s leftward
  var GRID_PITCH = 56;
  var BRACKET_LEFT = 1414;
  var BRACKET_RIGHT = 1680;
  var EXIT_END = 1210;
  var SAMPLE_PITCH = 34;
  var BAR_MAX_W = 388;
  var RETRACE_LEFT = 380;
  var RETRACE_RIGHT = 1120;
  var RETRACE_PERIOD = 4.4;

  // Step state (pure derivation for pause, jump, and rewind)
  var currentStep = 1;
  var prevStep = 1;

  // Cached element references
  var el = {};
  var bracketDots = [];
  var exitDots = [];
  var funnelBeads = [];

  function makeEl(tag, attrs) {
    var node = document.createElementNS(NS, tag);
    if (attrs) {
      var keys = Object.keys(attrs);
      for (var i = 0; i < keys.length; i++) {
        node.setAttribute(keys[i], attrs[keys[i]]);
      }
    }
    return node;
  }

  function clearNode(node) {
    while (node && node.firstChild) {
      node.removeChild(node.firstChild);
    }
  }

  function clamp(v, lo, hi) {
    return v < lo ? lo : (v > hi ? hi : v);
  }

  function smoothstep(u) {
    var c = clamp(u, 0, 1);
    return c * c * (3 - 2 * c);
  }

  // Deterministic composite waveform driven by turbine + factory drive frequencies
  function sampleSignal(ts) {
    var w1 = 0.40 * Math.sin(2 * Math.PI * 0.62 * ts);
    var w2 = 0.22 * Math.sin(2 * Math.PI * 0.23 * ts - 0.7);
    var phase1 = ((ts * 0.295) % 1 + 1) % 1;
    var bump = 0.48 * Math.exp(-Math.pow((phase1 - 0.30) / 0.085, 2));
    var phase2 = ((ts * 0.1475) % 1 + 1) % 1;
    var tap = -0.34 * Math.exp(-Math.pow((phase2 - 0.72) / 0.070, 2));
    return clamp(w1 + w2 + bump + tap, -0.95, 0.95);
  }

  function waveY(x, t) {
    var ts = t - (X_PEN - x) / V_STRIP;
    return Y_CENTER - sampleSignal(ts) * Y_AMP;
  }

  function buildGearPath(numTeeth, rRoot, rOuter) {
    var pts = [];
    var step = (Math.PI * 2) / numTeeth;
    for (var i = 0; i < numTeeth; i++) {
      var a0 = i * step;
      var a1 = a0 + step * 0.18;
      var a2 = a0 + step * 0.30;
      var a3 = a0 + step * 0.56;
      var a4 = a0 + step * 0.68;
      pts.push(
        (i === 0 ? 'M ' : 'L ') + (Math.cos(a0) * rRoot).toFixed(2) + ' ' + (Math.sin(a0) * rRoot).toFixed(2),
        'L ' + (Math.cos(a1) * rRoot).toFixed(2) + ' ' + (Math.sin(a1) * rRoot).toFixed(2),
        'L ' + (Math.cos(a2) * rOuter).toFixed(2) + ' ' + (Math.sin(a2) * rOuter).toFixed(2),
        'L ' + (Math.cos(a3) * rOuter).toFixed(2) + ' ' + (Math.sin(a3) * rOuter).toFixed(2),
        'L ' + (Math.cos(a4) * rRoot).toFixed(2) + ' ' + (Math.sin(a4) * rRoot).toFixed(2)
      );
    }
    pts.push('Z');
    return pts.join(' ');
  }

  function buildStaticDetails() {
    var i, a, g;

    // 1. Scrolling vertical chart gridlines (covers x 0..1960 with margin for wrap)
    clearNode(el.grid);
    for (var gx = 0; gx <= 1960; gx += GRID_PITCH) {
      el.grid.appendChild(makeEl('line', {
        x1: gx,
        y1: 622,
        x2: gx,
        y2: 784,
        stroke: 'var(--sk-pale-strong)',
        'stroke-width': 2
      }));
    }

    // 2. Turbine casing flange bolts (10 bolts around r=68)
    clearNode(el.turbineBolts);
    for (i = 0; i < 10; i++) {
      a = (i / 10) * Math.PI * 2;
      el.turbineBolts.appendChild(makeEl('circle', {
        cx: (278 + Math.cos(a) * 68).toFixed(1),
        cy: (524 + Math.sin(a) * 68).toFixed(1),
        r: 3.3,
        fill: 'var(--sk-card)',
        stroke: 'var(--sk-navy)',
        'stroke-width': 1.8
      }));
    }

    // 3. Hydro-turbine 6 curved runner blades + hub
    clearNode(el.turbineRunner);
    for (i = 0; i < 6; i++) {
      g = makeEl('g', { transform: 'rotate(' + (i * 60) + ')' });
      g.appendChild(makeEl('path', {
        d: 'M -6 -16 C -16 -30, -8 -48, 8 -52 C 14 -53, 18 -47, 13 -42 C 5 -35, 4 -24, 8 -14 Z',
        fill: 'var(--sk-blue-mid)',
        stroke: 'var(--sk-navy)',
        'stroke-width': 3,
        'stroke-linejoin': 'round'
      }));
      el.turbineRunner.appendChild(g);
    }
    el.turbineRunner.appendChild(makeEl('circle', {
      cx: 0, cy: 0, r: 21,
      fill: 'var(--sk-blue-band)',
      stroke: 'var(--sk-navy)',
      'stroke-width': 3.5
    }));
    el.turbineRunner.appendChild(makeEl('circle', {
      cx: 0, cy: 0, r: 10,
      fill: 'var(--sk-pale)',
      stroke: 'var(--sk-navy)',
      'stroke-width': 2.2
    }));
    el.turbineRunner.appendChild(makeEl('circle', {
      cx: 0, cy: 0, r: 4.2,
      fill: 'var(--sk-card)',
      stroke: 'var(--sk-navy)',
      'stroke-width': 1.8
    }));

    // 4. Factory 5-spoke flywheel (rim outer r=64, inner r=49, concentric hub)
    clearNode(el.flywheel);
    for (i = 0; i < 5; i++) {
      g = makeEl('g', { transform: 'rotate(' + (i * 72) + ')' });
      g.appendChild(makeEl('path', {
        d: 'M -7 -12 L -4.5 -51 L 4.5 -51 L 7 -12 Z',
        fill: 'var(--sk-blue-mid)',
        stroke: 'var(--sk-navy)',
        'stroke-width': 3,
        'stroke-linejoin': 'round'
      }));
      el.flywheel.appendChild(g);
    }
    // Outer cast rim annulus using evenodd
    el.flywheel.appendChild(makeEl('path', {
      d: 'M 0 -64 A 64 64 0 1 0 0 64 A 64 64 0 1 0 0 -64 Z M 0 -49 A 49 49 0 1 1 0 49 A 49 49 0 1 1 0 -49 Z',
      fill: 'var(--sk-blue-band)',
      'fill-rule': 'evenodd',
      stroke: 'var(--sk-navy)',
      'stroke-width': 4,
      'stroke-linejoin': 'round'
    }));
    el.flywheel.appendChild(makeEl('circle', {
      cx: 0, cy: 0, r: 16,
      fill: 'var(--sk-pale-strong)',
      stroke: 'var(--sk-navy)',
      'stroke-width': 3.5
    }));
    el.flywheel.appendChild(makeEl('circle', {
      cx: 0, cy: 0, r: 6,
      fill: 'var(--sk-card)',
      stroke: 'var(--sk-navy)',
      'stroke-width': 2.2
    }));

    // 5. Meshing spur gears inside gearbox window (10 teeth & 8 teeth)
    clearNode(el.gear1);
    el.gear1.appendChild(makeEl('path', {
      d: buildGearPath(10, 13.0, 17.2),
      fill: 'var(--sk-blue-mid)',
      stroke: 'var(--sk-navy)',
      'stroke-width': 2.2,
      'stroke-linejoin': 'round'
    }));
    el.gear1.appendChild(makeEl('circle', {
      cx: 0, cy: 0, r: 5.0,
      fill: 'var(--sk-card)',
      stroke: 'var(--sk-navy)',
      'stroke-width': 2
    }));

    clearNode(el.gear2);
    el.gear2.appendChild(makeEl('path', {
      d: buildGearPath(8, 10.0, 14.2),
      fill: 'var(--sk-blue-band)',
      stroke: 'var(--sk-navy)',
      'stroke-width': 2.2,
      'stroke-linejoin': 'round'
    }));
    el.gear2.appendChild(makeEl('circle', {
      cx: 0, cy: 0, r: 4.0,
      fill: 'var(--sk-card)',
      stroke: 'var(--sk-navy)',
      'stroke-width': 2
    }));

    // 6. Pre-allocate sample dot pools (zero creation in draw)
    clearNode(el.dotsBracket);
    bracketDots = [];
    for (i = 0; i < 9; i++) {
      var bd = makeEl('circle', {
        cx: 1500, cy: Y_CENTER, r: 5.8,
        fill: 'var(--sk-accent)',
        stroke: 'var(--sk-card)',
        'stroke-width': 2,
        opacity: 0
      });
      el.dotsBracket.appendChild(bd);
      bracketDots.push(bd);
    }

    clearNode(el.dotsExit);
    exitDots = [];
    for (i = 0; i < 7; i++) {
      var ed = makeEl('circle', {
        cx: 1380, cy: Y_CENTER, r: 5.4,
        fill: 'var(--sk-pale-border)',
        stroke: 'var(--sk-blue-line)',
        'stroke-width': 1.8,
        opacity: 0
      });
      el.dotsExit.appendChild(ed);
      exitDots.push(ed);
    }

    // 7. Pre-allocate 10 funnel sample beads converging up into "One number"
    clearNode(el.funnelBeads);
    funnelBeads = [];
    for (i = 0; i < 10; i++) {
      var fb = makeEl('circle', {
        cx: 1550, cy: 620, r: 5.2,
        fill: 'var(--sk-accent)',
        stroke: 'var(--sk-card)',
        'stroke-width': 1.5,
        opacity: 0
      });
      el.funnelBeads.appendChild(fb);
      funnelBeads.push({
        node: fb,
        phaseOffset: i / 10,
        lane: ((i * 7) % 10) / 9 - 0.5 // spread evenly [-0.5, +0.5] across bracket mouth
      });
    }
  }

  return {
    setup: function (api) {
      var root = api.slide;
      el = {
        grid: root.querySelector('#why-features-grid'),
        turbineBolts: root.querySelector('#why-features-turbine-bolts'),
        turbineRunner: root.querySelector('#why-features-turbine-runner'),
        waterIn: root.querySelector('#why-features-water-in'),
        waterOut: root.querySelector('#why-features-water-out'),
        pulseTurbine: root.querySelector('#why-features-pulse-turbine'),
        pulseFactory: root.querySelector('#why-features-pulse-factory'),
        pulley: root.querySelector('#why-features-pulley'),
        flywheel: root.querySelector('#why-features-flywheel'),
        beltTread: root.querySelector('#why-features-belt-tread'),
        gear1: root.querySelector('#why-features-gear-1'),
        gear2: root.querySelector('#why-features-gear-2'),
        plunger: root.querySelector('#why-features-plunger'),
        cableT: root.querySelector('#why-features-cable-t-pulse'),
        cableF: root.querySelector('#why-features-cable-f-pulse'),
        cableMain: root.querySelector('#why-features-cable-main-pulse'),
        drumLeft: root.querySelector('#why-features-drum-left'),
        drumRight: root.querySelector('#why-features-drum-right'),
        stylusNib: root.querySelector('#why-features-stylus-nib'),
        waveMain: root.querySelector('#why-features-wave-main'),
        waveActive: root.querySelector('#why-features-wave-active'),
        dotsBracket: root.querySelector('#why-features-dots-bracket'),
        dotsExit: root.querySelector('#why-features-dots-exit'),
        exitJawGlow: root.querySelector('#why-features-exit-jaw-glow'),
        funnelBeads: root.querySelector('#why-features-funnel-beads'),
        bar: root.querySelector('#why-features-bar'),
        retraceGroup: root.querySelector('#why-features-retrace-group'),
        retraceClipRect: root.querySelector('#why-features-retrace-clip-rect'),
        retraceFill: root.querySelector('#why-features-retrace-fill'),
        retraceWave: root.querySelector('#why-features-retrace-wave'),
        cursorWrap: root.querySelector('#why-features-cursor-wrap'),
        cursorX: root.querySelector('#why-features-cursor-x'),
        cursorDot: root.querySelector('#why-features-cursor-dot')
      };

      currentStep = 1;
      prevStep = 1;
      buildStaticDetails();
    },

    step: function (n, api) {
      var target = clamp(parseInt(n, 10) || 1, 1, 3);
      if (target !== currentStep) {
        prevStep = currentStep;
        currentStep = target;
      }
    },

    draw: function (api, t, dt) {
      var tStart = (api && typeof api.stepStarted === 'number') ? api.stepStarted : 0;
      var u = smoothstep((t - tStart) / 0.55);

      // Step blend weights (smooth forward/back/jump)
      var prevS2 = prevStep >= 2 ? 1 : 0;
      var currS2 = currentStep >= 2 ? 1 : 0;
      var s2 = prevS2 + (currS2 - prevS2) * u;

      var prevS3 = prevStep >= 3 ? 1 : 0;
      var currS3 = currentStep >= 3 ? 1 : 0;
      var s3 = prevS3 + (currS3 - prevS3) * u;

      var s1Focus = 1 - s2 * 0.6;

      // 1. Hydro-turbine runner & water flow
      var turbDeg = (t * 111.6) % 360;
      el.turbineRunner.setAttribute('transform', 'translate(278, 524) rotate(' + turbDeg.toFixed(2) + ')');
      el.waterIn.setAttribute('stroke-dashoffset', (-(t * 58) % 36).toFixed(2));
      el.waterOut.setAttribute('stroke-dashoffset', (-(t * 52) % 24).toFixed(2));

      // 2. Factory machine flywheel, belt, motor pulley, meshing gears, plunger
      var fwRevPerSec = 0.295;
      var fwDeg = (t * fwRevPerSec * 360) % 360;
      var pulleyDeg = (t * fwRevPerSec * (32 / 20) * 360) % 360;
      el.flywheel.setAttribute('transform', 'translate(842, 514) rotate(' + fwDeg.toFixed(2) + ')');
      el.pulley.setAttribute('transform', 'translate(710, 536) rotate(' + pulleyDeg.toFixed(2) + ')');
      // Belt speed = 0.295 * 2pi * 32 ≈ 59.3 px/s clockwise
      el.beltTread.setAttribute('stroke-dashoffset', (-(t * 59.3) % 20).toFixed(2));

      // Meshing gears: line-of-centers angle phi = atan2(-18, 21) = -40.60 deg
      var gearBase = t * 145;
      var g1Deg = -40.60 + gearBase;
      var g2Deg = (-40.60 + 180 + 22.5) - gearBase * (10 / 8);
      el.gear1.setAttribute('transform', 'translate(938, 501) rotate(' + g1Deg.toFixed(2) + ')');
      el.gear2.setAttribute('transform', 'translate(959, 483) rotate(' + g2Deg.toFixed(2) + ')');

      // Reciprocating plunger locked to factory cam phase
      var plungerY = Math.sin(2 * Math.PI * fwRevPerSec * t) * 9.5;
      el.plunger.setAttribute('transform', 'translate(0, ' + plungerY.toFixed(2) + ')');

      // 3. Signal cable traveling dashes
      el.cableT.setAttribute('stroke-dashoffset', (-(t * 68) % 38).toFixed(2));
      el.cableF.setAttribute('stroke-dashoffset', (-(t * 68) % 38).toFixed(2));
      el.cableMain.setAttribute('stroke-dashoffset', (-(t * 82) % 40).toFixed(2));

      // Subtle sensor pickup rings highlighting active narrative focus
      var breathe = 0.55 + 0.35 * Math.sin(t * 3.8);
      el.pulseTurbine.setAttribute('opacity', (s1Focus * breathe).toFixed(2));
      el.pulseFactory.setAttribute('opacity', (s2 * (1 - s3 * 0.45) * breathe).toFixed(2));

      // 4. Chart paper strip scroll & roller drums
      var gridShift = -((t * V_STRIP) % GRID_PITCH);
      el.grid.setAttribute('transform', 'translate(' + gridShift.toFixed(2) + ', 0)');
      var drumDeg = -((t * V_STRIP / 40) * (180 / Math.PI)) % 360;
      el.drumLeft.setAttribute('transform', 'translate(18, 704) rotate(' + drumDeg.toFixed(2) + ')');
      el.drumRight.setAttribute('transform', 'translate(1902, 704) rotate(' + drumDeg.toFixed(2) + ')');

      // 5. Build continuous waveform path (x=44 to x=1712)
      var dParts = [];
      var x, y;
      for (x = X_WAVE_START; x <= X_PEN; x += 12) {
        y = waveY(x, t);
        dParts.push((x === X_WAVE_START ? 'M ' : 'L ') + x + ' ' + y.toFixed(1));
      }
      var yPen = waveY(X_PEN, t);
      if (x - 12 < X_PEN) {
        dParts.push('L ' + X_PEN + ' ' + yPen.toFixed(1));
      }
      var waveD = dParts.join(' ');
      el.waveMain.setAttribute('d', waveD);
      el.waveActive.setAttribute('d', waveD);

      // Stylus nib tracks live sample at X_PEN
      el.stylusNib.setAttribute('transform', 'translate(' + X_PEN + ', ' + yPen.toFixed(2) + ')');

      // 6. Trailing bracket sample dots + Step 2 exiting trail dots (zero pop at jaw)
      var off = ((t * V_STRIP) % SAMPLE_PITCH + SAMPLE_PITCH) % SAMPLE_PITCH;
      var bi = 0;
      var ei = 0;
      for (var m = 0; m < 16; m++) {
        var sx = X_PEN - off - m * SAMPLE_PITCH;
        if (sx >= BRACKET_LEFT && sx <= BRACKET_RIGHT) {
          if (bi < bracketDots.length) {
            bracketDots[bi].setAttribute('cx', sx.toFixed(1));
            bracketDots[bi].setAttribute('cy', waveY(sx, t).toFixed(1));
            bracketDots[bi].setAttribute('opacity', '1');
            bi++;
          }
        } else if (sx < BRACKET_LEFT && sx >= EXIT_END) {
          if (ei < exitDots.length) {
            var fade = clamp((sx - EXIT_END) / (BRACKET_LEFT - EXIT_END), 0, 1);
            exitDots[ei].setAttribute('cx', sx.toFixed(1));
            exitDots[ei].setAttribute('cy', waveY(sx, t).toFixed(1));
            exitDots[ei].setAttribute('opacity', (fade * s2 * 0.92).toFixed(2));
            ei++;
          }
        }
      }
      while (bi < bracketDots.length) {
        bracketDots[bi].setAttribute('opacity', '0');
        bi++;
      }
      while (ei < exitDots.length) {
        exitDots[ei].setAttribute('opacity', '0');
        ei++;
      }

      // Left jaw shimmer as samples clear in Step 2
      var jawPulse = (0.14 + 0.24 * (0.5 + 0.5 * Math.sin(t * 4.2))) * s2;
      el.exitJawGlow.setAttribute('opacity', jawPulse.toFixed(2));

      // 7. Funnel rising sample beads converging horizontally into single throat
      for (var j = 0; j < funnelBeads.length; j++) {
        var item = funnelBeads[j];
        var prog = ((t * 0.58 + item.phaseOffset) % 1 + 1) % 1;
        var fy = 670 - prog * 102;
        var spreadBottom = 236;
        // Converge tightly toward center to show loss of time ordering
        var spreadTop = 94 * (1 - 0.58 * s2);
        var halfSpread = spreadBottom + (spreadTop - spreadBottom) * prog;
        var fx = 1548 + item.lane * halfSpread;
        var fo = Math.sin(Math.PI * prog) * 0.92;
        item.node.setAttribute('cx', fx.toFixed(1));
        item.node.setAttribute('cy', fy.toFixed(1));
        item.node.setAttribute('opacity', fo.toFixed(2));
      }

      // 8. Compute live RMS of samples inside trailing bracket for rolling plain bar
      var sumSq = 0;
      var nSamples = 18;
      for (var k = 0; k < nSamples; k++) {
        var bx = BRACKET_LEFT + (k / (nSamples - 1)) * (BRACKET_RIGHT - BRACKET_LEFT);
        var bts = t - (X_PEN - bx) / V_STRIP;
        var val = sampleSignal(bts);
        sumSq += val * val;
      }
      var rms = Math.sqrt(sumSq / nSamples);
      var barNorm = clamp((rms - 0.14) / 0.54, 0.20, 0.92);
      el.bar.setAttribute('width', (barNorm * BAR_MAX_W).toFixed(1));

      // 9. Step 3 retracing cursor over past interval [380, 1120]
      el.retraceGroup.setAttribute('opacity', s3.toFixed(2));
      el.cursorWrap.setAttribute('opacity', s3.toFixed(2));
      if (s3 > 0.01) {
        var rPhase = ((t / RETRACE_PERIOD) % 1 + 1) % 1;
        var cx = RETRACE_LEFT + rPhase * (RETRACE_RIGHT - RETRACE_LEFT);
        var scanFade = 1;
        if (rPhase < 0.06) {
          scanFade = rPhase / 0.06;
        } else if (rPhase > 0.92) {
          scanFade = (1 - rPhase) / 0.08;
        }
        el.retraceClipRect.setAttribute('width', Math.max(0, cx - RETRACE_LEFT).toFixed(1));
        el.cursorX.setAttribute('transform', 'translate(' + cx.toFixed(1) + ', 0)');
        el.cursorDot.setAttribute('cy', waveY(cx, t).toFixed(1));
        el.cursorWrap.setAttribute('opacity', (s3 * scanFade).toFixed(2));

        // Build closed ribbon fill path strictly inside [RETRACE_LEFT, RETRACE_RIGHT]
        var rTop = [];
        for (var rx = RETRACE_LEFT; rx <= RETRACE_RIGHT; rx += 14) {
          rTop.push((rx === RETRACE_LEFT ? 'M ' : 'L ') + rx + ' ' + waveY(rx, t).toFixed(1));
        }
        rTop.push('L ' + RETRACE_RIGHT + ' ' + waveY(RETRACE_RIGHT, t).toFixed(1));
        rTop.push('L ' + RETRACE_RIGHT + ' ' + Y_CENTER + ' L ' + RETRACE_LEFT + ' ' + Y_CENTER + ' Z');
        el.retraceFill.setAttribute('d', rTop.join(' '));
        el.retraceWave.setAttribute('d', waveD);
      }
    },

    dispose: function () {
      el = {};
      bracketDots = [];
      exitDots = [];
      funnelBeads = [];
    }
  };
})());

FILE: layout.json
{
  "p1": { "x": 108, "y": 248, "w": 1080 },
  "p2": { "x": 1296, "y": 258, "w": 516 },
  "p3": { "x": 120, "y": 792, "w": 1680, "plate": true }
}
