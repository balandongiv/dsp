JavaScript
FILE: scene.svg.js
const ART = `<svg id="why-step-summary-svg" viewBox="0 236 1920 628" width="1920" height="628" xmlns="http://www.w3.org/2000/svg">
  <defs>
    <clipPath id="why-step-summary-wafer-clip">
      <circle cx="0" cy="-46" r="40"/>
    </clipPath>
    <clipPath id="why-step-summary-conveyor-clip">
      <rect x="398" y="572" width="782" height="148"/>
    </clipPath>
    <clipPath id="why-step-summary-strip-clip">
      <rect x="422" y="748" width="734" height="94" rx="8"/>
    </clipPath>
  </defs>

  <!-- 1. Clean-room architectural background (edge to edge, calm top for text) -->
  <g id="why-step-summary-backdrop">
    <rect x="0" y="486" width="1920" height="238" fill="var(--sk-pale)"/>
    <rect x="0" y="724" width="1920" height="140" fill="var(--sk-pale-strong)"/>
    <!-- Subtle clean-room wall panel seams -->
    <g id="why-step-summary-wall-seams" stroke="var(--sk-pale-border)" stroke-width="2" fill="none">
      <line x1="96" y1="498" x2="96" y2="724"/>
      <line x1="388" y1="498" x2="388" y2="724"/>
      <line x1="1184" y1="498" x2="1184" y2="724"/>
      <line x1="1844" y1="498" x2="1844" y2="724"/>
      <line x1="0" y1="610" x2="1920" y2="610"/>
    </g>
    <!-- Left clean-room HEPA wall grille -->
    <g id="why-step-summary-hepa-left">
      <rect x="16" y="528" width="64" height="156" rx="6" fill="var(--sk-card)" stroke="var(--sk-pale-border)" stroke-width="2.5"/>
      <line x1="26" y1="546" x2="70" y2="546" stroke="var(--sk-pale-border)" stroke-width="2.5" stroke-linecap="round"/>
      <line x1="26" y1="564" x2="70" y2="564" stroke="var(--sk-pale-border)" stroke-width="2.5" stroke-linecap="round"/>
      <line x1="26" y1="582" x2="70" y2="582" stroke="var(--sk-pale-border)" stroke-width="2.5" stroke-linecap="round"/>
      <line x1="26" y1="600" x2="70" y2="600" stroke="var(--sk-pale-border)" stroke-width="2.5" stroke-linecap="round"/>
      <line x1="26" y1="618" x2="70" y2="618" stroke="var(--sk-pale-border)" stroke-width="2.5" stroke-linecap="round"/>
      <line x1="26" y1="636" x2="70" y2="636" stroke="var(--sk-pale-border)" stroke-width="2.5" stroke-linecap="round"/>
      <line x1="26" y1="654" x2="70" y2="654" stroke="var(--sk-pale-border)" stroke-width="2.5" stroke-linecap="round"/>
      <line x1="26" y1="670" x2="70" y2="670" stroke="var(--sk-pale-border)" stroke-width="2.5" stroke-linecap="round"/>
    </g>
    <!-- Right clean-room HEPA wall grille -->
    <g id="why-step-summary-hepa-right">
      <rect x="1856" y="528" width="50" height="156" rx="6" fill="var(--sk-card)" stroke="var(--sk-pale-border)" stroke-width="2.5"/>
      <line x1="1866" y1="548" x2="1896" y2="548" stroke="var(--sk-pale-border)" stroke-width="2.5" stroke-linecap="round"/>
      <line x1="1866" y1="572" x2="1896" y2="572" stroke="var(--sk-pale-border)" stroke-width="2.5" stroke-linecap="round"/>
      <line x1="1866" y1="596" x2="1896" y2="596" stroke="var(--sk-pale-border)" stroke-width="2.5" stroke-linecap="round"/>
      <line x1="1866" y1="620" x2="1896" y2="620" stroke="var(--sk-pale-border)" stroke-width="2.5" stroke-linecap="round"/>
      <line x1="1866" y1="644" x2="1896" y2="644" stroke="var(--sk-pale-border)" stroke-width="2.5" stroke-linecap="round"/>
      <line x1="1866" y1="668" x2="1896" y2="668" stroke="var(--sk-pale-border)" stroke-width="2.5" stroke-linecap="round"/>
    </g>
    <!-- Raised clean-room floor line & tiles -->
    <line x1="0" y1="724" x2="1920" y2="724" stroke="var(--sk-blue-line)" stroke-width="4"/>
    <line x1="0" y1="738" x2="396" y2="738" stroke="var(--sk-pale-border)" stroke-width="2"/>
    <line x1="1180" y1="738" x2="1920" y2="738" stroke="var(--sk-pale-border)" stroke-width="2"/>
    <!-- Ground shadows -->
    <ellipse cx="182" cy="726" rx="56" ry="6" fill="var(--sk-pale-border)"/>
    <ellipse cx="308" cy="726" rx="64" ry="6" fill="var(--sk-pale-border)"/>
    <ellipse cx="790" cy="726" rx="398" ry="7" fill="var(--sk-pale-border)"/>
    <ellipse cx="1506" cy="726" rx="310" ry="7" fill="var(--sk-pale-border)"/>
  </g>

  <!-- 2. Overhead I-beam rail (edge to edge) -->
  <g id="why-step-summary-overhead-rail">
    <!-- Far-side ceiling mounting hangers outside text zone -->
    <rect x="28" y="236" width="14" height="250" fill="var(--sk-pale-strong)" stroke="var(--sk-blue-line)" stroke-width="3"/>
    <rect x="1878" y="236" width="14" height="250" fill="var(--sk-pale-strong)" stroke="var(--sk-blue-line)" stroke-width="3"/>
    <rect x="20" y="472" width="30" height="14" rx="3" fill="var(--sk-blue-line)" stroke="var(--sk-navy)" stroke-width="2.5"/>
    <rect x="1870" y="472" width="30" height="14" rx="3" fill="var(--sk-blue-line)" stroke="var(--sk-navy)" stroke-width="2.5"/>
    <!-- Main rail beam -->
    <rect x="0" y="484" width="1920" height="14" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="3.5"/>
    <line x1="0" y1="491" x2="1920" y2="491" stroke="var(--sk-blue-line)" stroke-width="2"/>
  </g>

  <!-- 3. Overhead FOUP wafer box on trolley ('114,774 wafers') -->
  <g id="why-step-summary-foup-carrier">
    <!-- Motorized trolley riding on overhead rail -->
    <rect x="242" y="478" width="96" height="22" rx="5" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="3"/>
    <circle cx="262" cy="490" r="6" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2.5"/>
    <circle cx="318" cy="490" r="6" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2.5"/>
    <line x1="274" y1="500" x2="274" y2="508" stroke="var(--sk-navy)" stroke-width="4"/>
    <line x1="306" y1="500" x2="306" y2="508" stroke="var(--sk-navy)" stroke-width="4"/>
    <!-- Hanging FOUP box -->
    <g id="why-step-summary-foup-box">
      <rect x="108" y="506" width="366" height="58" rx="8" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="4"/>
      <!-- Left side face showing stacked wafers inside cassette window -->
      <rect x="116" y="514" width="38" height="42" rx="4" fill="var(--sk-pale-strong)" stroke="var(--sk-blue-line)" stroke-width="2.5"/>
      <line x1="121" y1="521" x2="149" y2="521" stroke="var(--sk-navy)" stroke-width="2.5"/>
      <line x1="121" y1="528" x2="149" y2="528" stroke="var(--sk-blue-mid)" stroke-width="2.5"/>
      <line x1="121" y1="535" x2="149" y2="535" stroke="var(--sk-navy)" stroke-width="2.5"/>
      <line x1="121" y1="542" x2="149" y2="542" stroke="var(--sk-blue-mid)" stroke-width="2.5"/>
      <line x1="121" y1="549" x2="149" y2="549" stroke="var(--sk-navy)" stroke-width="2.5"/>
      <!-- Side grip flange & corner bolts -->
      <rect x="102" y="524" width="6" height="22" rx="2" fill="var(--sk-blue-line)" stroke="var(--sk-navy)" stroke-width="2.5"/>
      <rect x="474" y="524" width="6" height="22" rx="2" fill="var(--sk-blue-line)" stroke="var(--sk-navy)" stroke-width="2.5"/>
      <!-- White label plate & text -->
      <rect x="160" y="512" width="306" height="46" rx="4" fill="var(--sk-card)"/>
      <text x="313" y="548" text-anchor="middle" font-family="inherit" font-weight="650" font-size="40" fill="var(--sk-navy)">114,774 wafers</text>
    </g>
  </g>

  <!-- 4. Clean-room utility pipes descending to the three stations -->
  <g id="why-step-summary-utility-pipes" stroke="var(--sk-navy)" stroke-width="3" stroke-linejoin="round">
    <!-- Station 1 chemical supply pipe -->
    <path d="M533 498 V568" fill="none" stroke="var(--sk-blue-line)" stroke-width="8"/>
    <path d="M533 498 V568" fill="none" stroke="var(--sk-navy)" stroke-width="3"/>
    <rect x="521" y="522" width="24" height="14" rx="3" fill="var(--sk-card)"/>
    <line x1="514" y1="529" x2="552" y2="529" stroke="var(--sk-navy)" stroke-width="3"/>
    <circle cx="552" cy="529" r="5" fill="var(--sk-blue-mid)"/>
    <!-- Station 2 RF conduit -->
    <path d="M789 498 V556" fill="none" stroke="var(--sk-blue-mid)" stroke-width="8"/>
    <path d="M789 498 V556" fill="none" stroke="var(--sk-navy)" stroke-width="3"/>
    <rect x="777" y="524" width="24" height="12" rx="2" fill="var(--sk-pale-strong)"/>
    <!-- Station 3 exhaust & sensor conduit -->
    <path d="M1045 498 V568" fill="none" stroke="var(--sk-blue-line)" stroke-width="8"/>
    <path d="M1045 498 V568" fill="none" stroke="var(--sk-navy)" stroke-width="3"/>
    <rect x="1033" y="522" width="24" height="14" rx="3" fill="var(--sk-card)"/>
  </g>

  <!-- 5. Clean-room operator (person in bunny suit watching control panel) -->
  <g id="why-step-summary-operator">
    <!-- Legs & clean-room boots -->
    <g id="why-step-summary-operator-legs">
      <path d="M164 668 L160 712 L176 712 L180 668 Z" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="3.5" stroke-linejoin="round"/>
      <path d="M186 668 L192 712 L208 712 L202 668 Z" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="3.5" stroke-linejoin="round"/>
      <!-- Boots -->
      <path d="M156 710 H182 C186 710 188 722 184 722 H154 C152 722 152 710 156 710 Z" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="3" stroke-linejoin="round"/>
      <path d="M190 710 H218 C222 710 224 722 220 722 H188 C186 722 186 710 190 710 Z" fill="var(--sk-blue-deep)" stroke="var(--sk-navy)" stroke-width="3" stroke-linejoin="round"/>
      <line x1="164" y1="690" x2="177" y2="690" stroke="var(--sk-pale-border)" stroke-width="2"/>
      <line x1="190" y1="690" x2="204" y2="690" stroke="var(--sk-pale-border)" stroke-width="2"/>
    </g>
    <!-- Upper body (animated subtle breathing) -->
    <g id="why-step-summary-operator-upper">
      <!-- Bunny suit torso -->
      <path d="M158 616 C158 606 208 606 210 618 L206 670 H160 Z" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="3.5" stroke-linejoin="round"/>
      <!-- Suit zip seam & ID badge -->
      <line x1="188" y1="612" x2="186" y2="668" stroke="var(--sk-blue-line)" stroke-width="2.5"/>
      <rect x="192" y="626" width="11" height="14" rx="2" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="2"/>
      <!-- Back arm -->
      <path d="M162 620 L148 648 L162 658" fill="none" stroke="var(--sk-navy)" stroke-width="11" stroke-linecap="round" stroke-linejoin="round"/>
      <path d="M162 620 L148 648 L162 658" fill="none" stroke="var(--sk-pale-strong)" stroke-width="5.5" stroke-linecap="round" stroke-linejoin="round"/>
      <!-- Front arm reaching toward control panel -->
      <g id="why-step-summary-operator-arm">
        <path d="M204 622 L226 640 L246 636" fill="none" stroke="var(--sk-navy)" stroke-width="12" stroke-linecap="round" stroke-linejoin="round"/>
        <path d="M204 622 L226 640 L246 636" fill="none" stroke="var(--sk-card)" stroke-width="6.5" stroke-linecap="round" stroke-linejoin="round"/>
        <!-- Blue nitrile glove -->
        <circle cx="249" cy="636" r="6" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="2.5"/>
      </g>
      <!-- Neck collar ring -->
      <rect x="171" y="606" width="26" height="8" rx="4" fill="var(--sk-blue-line)" stroke="var(--sk-navy)" stroke-width="2.5"/>
      <!-- Head & clean-room hood -->
      <g id="why-step-summary-operator-head">
        <circle cx="185" cy="591" r="19" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="3.5"/>
        <!-- Visor opening & face inside -->
        <path d="M182 580 H198 C203 580 205 586 205 592 C205 598 202 602 197 602 H182 Z" fill="#f2f6fb" stroke="var(--sk-blue-line)" stroke-width="2.5" stroke-linejoin="round"/>
        <!-- Hair & eyes -->
        <path d="M182 580 C188 577 196 578 200 583 H182 Z" fill="var(--sk-navy)"/>
        <circle cx="195" cy="590" r="2.2" fill="var(--sk-navy)"/>
        <path d="M198 596 Q195 598 192 597" fill="none" stroke="var(--sk-navy)" stroke-width="2" stroke-linecap="round"/>
      </g>
    </g>
  </g>

  <!-- 6. Control panel console -->
  <g id="why-step-summary-control-panel">
    <!-- Main floor cabinet -->
    <path d="M254 588 H358 V724 H254 Z" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="4" stroke-linejoin="round"/>
    <rect x="250" y="714" width="112" height="10" rx="2" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="3"/>
    <!-- Recessed monitor screen -->
    <rect x="266" y="598" width="80" height="44" rx="5" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="3"/>
    <path d="M273 628 L286 616 L298 622 L314 609 L328 618 L340 612" fill="none" stroke="var(--sk-blue-mid)" stroke-width="2.5" stroke-linecap="round" stroke-linejoin="round"/>
    <line x1="273" y1="635" x2="339" y2="635" stroke="var(--sk-pale-border)" stroke-width="2"/>
    <!-- Status LEDs (animated gently) -->
    <circle id="why-step-summary-led-1" cx="276" cy="654" r="5" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="2"/>
    <circle id="why-step-summary-led-2" cx="294" cy="654" r="5" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="2"/>
    <circle id="why-step-summary-led-3" cx="312" cy="654" r="5" fill="var(--sk-blue-line)" stroke="var(--sk-navy)" stroke-width="2"/>
    <!-- Emergency stop & rotary dial -->
    <circle cx="336" cy="654" r="6" fill="var(--sk-accent-soft)" stroke="var(--sk-navy)" stroke-width="2"/>
    <rect x="268" y="668" width="34" height="14" rx="3" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2"/>
    <circle cx="322" cy="675" r="8" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2.5"/>
    <line x1="322" y1="675" x2="327" y2="670" stroke="var(--sk-navy)" stroke-width="2.5" stroke-linecap="round"/>
    <!-- Lower cabinet louvers -->
    <line x1="270" y1="692" x2="342" y2="692" stroke="var(--sk-blue-line)" stroke-width="2.5" stroke-linecap="round"/>
    <line x1="270" y1="700" x2="342" y2="700" stroke="var(--sk-blue-line)" stroke-width="2.5" stroke-linecap="round"/>
    <line x1="270" y1="708" x2="342" y2="708" stroke="var(--sk-blue-line)" stroke-width="2.5" stroke-linecap="round"/>
    <!-- Armored cable connecting console to process line -->
    <path d="M358 698 H402" fill="none" stroke="var(--sk-navy)" stroke-width="6"/>
    <path d="M358 698 H402" fill="none" stroke="var(--sk-blue-line)" stroke-width="2.5"/>
  </g>

  <!-- 7. Conveyor frame & process line base (behind stations and carrier) -->
  <g id="why-step-summary-conveyor-base">
    <!-- Support legs -->
    <rect x="424" y="708" width="16" height="16" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="3"/>
    <rect x="653" y="708" width="16" height="16" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="3"/>
    <rect x="909" y="708" width="16" height="16" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="3"/>
    <rect x="1138" y="708" width="16" height="16" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="3"/>
    <!-- Main horizontal track beam -->
    <rect x="394" y="694" width="790" height="18" rx="4" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="3.5"/>
    <line x1="402" y1="703" x2="1176" y2="703" stroke="var(--sk-blue-line)" stroke-width="2.5"/>
    <!-- Data conduit connecting process line right end to comparison panel -->
    <path d="M1184 686 H1206" fill="none" stroke="var(--sk-navy)" stroke-width="6"/>
    <path d="M1184 686 H1206" fill="none" stroke="var(--sk-blue-mid)" stroke-width="2.5"/>
  </g>

  <!-- 8. Station 1 BACK (Chamber with Spray Head - cutaway back wall) -->
  <g id="why-step-summary-station-1-back">
    <rect x="420" y="568" width="226" height="128" rx="8" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="4"/>
    <rect x="430" y="578" width="206" height="114" rx="4" fill="var(--sk-pale)" stroke="var(--sk-pale-border)" stroke-width="2"/>
    <!-- Top bolted flange -->
    <rect x="414" y="562" width="238" height="12" rx="3" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="3"/>
    <circle cx="426" cy="568" r="2.5" fill="var(--sk-navy)"/>
    <circle cx="640" cy="568" r="2.5" fill="var(--sk-navy)"/>
    <!-- Spray head manifold inside upper chamber -->
    <rect x="522" y="568" width="22" height="16" fill="var(--sk-blue-line)" stroke="var(--sk-navy)" stroke-width="2.5"/>
    <path d="M472 584 H594 L604 598 H462 Z" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="3" stroke-linejoin="round"/>
    <!-- Spray nozzle orifices -->
    <circle cx="478" cy="598" r="2.5" fill="var(--sk-navy)"/>
    <circle cx="496" cy="598" r="2.5" fill="var(--sk-navy)"/>
    <circle cx="514" cy="598" r="2.5" fill="var(--sk-navy)"/>
    <circle cx="533" cy="598" r="2.5" fill="var(--sk-navy)"/>
    <circle cx="552" cy="598" r="2.5" fill="var(--sk-navy)"/>
    <circle cx="570" cy="598" r="2.5" fill="var(--sk-navy)"/>
    <circle cx="588" cy="598" r="2.5" fill="var(--sk-navy)"/>
    <!-- Animated spray droplets container (populated/animated in JS) -->
    <g id="why-step-summary-spray-drops"></g>
    <!-- Side pressure dial -->
    <circle cx="448" cy="588" r="9" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2.5"/>
    <line x1="448" y1="588" x2="453" y2="583" stroke="var(--sk-navy)" stroke-width="2" stroke-linecap="round"/>
  </g>

  <!-- 9. Station 2 BACK (Chamber with Induction Coil - cutaway back wall) -->
  <g id="why-step-summary-station-2-back">
    <rect x="676" y="568" width="226" height="128" rx="8" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="4"/>
    <rect x="686" y="578" width="206" height="114" rx="4" fill="var(--sk-pale)" stroke="var(--sk-pale-border)" stroke-width="2"/>
    <!-- Side cooling fins -->
    <line x1="668" y1="584" x2="676" y2="584" stroke="var(--sk-navy)" stroke-width="3"/>
    <line x1="668" y1="596" x2="676" y2="596" stroke="var(--sk-navy)" stroke-width="3"/>
    <line x1="668" y1="608" x2="676" y2="608" stroke="var(--sk-navy)" stroke-width="3"/>
    <line x1="902" y1="584" x2="910" y2="584" stroke="var(--sk-navy)" stroke-width="3"/>
    <line x1="902" y1="596" x2="910" y2="596" stroke="var(--sk-navy)" stroke-width="3"/>
    <line x1="902" y1="608" x2="910" y2="608" stroke="var(--sk-navy)" stroke-width="3"/>
    <!-- Top RF matching box -->
    <rect x="748" y="552" width="82" height="20" rx="4" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="3"/>
    <rect x="760" y="557" width="14" height="10" rx="2" fill="var(--sk-card)"/>
    <circle cx="814" cy="562" r="3.5" fill="var(--sk-pale)"/>
    <!-- Multi-turn induction coil inside upper chamber -->
    <g id="why-step-summary-coil-turns">
      <line x1="726" y1="572" x2="726" y2="586" stroke="var(--sk-navy)" stroke-width="4"/>
      <line x1="852" y1="572" x2="852" y2="586" stroke="var(--sk-navy)" stroke-width="4"/>
      <rect x="716" y="582" width="20" height="14" rx="7" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="3"/>
      <rect x="744" y="582" width="20" height="14" rx="7" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="3"/>
      <rect x="772" y="582" width="20" height="14" rx="7" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="3"/>
      <rect x="800" y="582" width="20" height="14" rx="7" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="3"/>
      <rect x="828" y="582" width="20" height="14" rx="7" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="3"/>
      <line x1="712" y1="589" x2="866" y2="589" stroke="var(--sk-navy)" stroke-width="2.5"/>
    </g>
    <!-- Pulsing field arcs beneath coil -->
    <g id="why-step-summary-coil-field" fill="none" stroke="var(--sk-blue-line)" stroke-width="2.5" stroke-linecap="round">
      <path d="M736 604 Q789 616 842 604"/>
      <path d="M752 614 Q789 624 826 614"/>
    </g>
  </g>

  <!-- 10. Station 3 BACK (Chamber with Vacuum Pump - cutaway back wall) -->
  <g id="why-step-summary-station-3-back">
    <rect x="932" y="568" width="226" height="128" rx="8" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="4"/>
    <rect x="942" y="578" width="154" height="114" rx="4" fill="var(--sk-pale)" stroke="var(--sk-pale-border)" stroke-width="2"/>
    <!-- Top flange -->
    <rect x="926" y="562" width="238" height="12" rx="3" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="3"/>
    <!-- Internal exhaust baffle plate -->
    <path d="M962 586 H1072 L1060 598 H974 Z" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="3" stroke-linejoin="round"/>
    <!-- Foreline pipe to vacuum pump -->
    <path d="M1086 602 H1124 V630" fill="none" stroke="var(--sk-navy)" stroke-width="10" stroke-linejoin="round"/>
    <path d="M1086 602 H1124 V630" fill="none" stroke="var(--sk-pale-strong)" stroke-width="4.5" stroke-linejoin="round"/>
    <!-- Cutaway vacuum pump housing on right side of Station 3 -->
    <circle cx="1124" cy="656" r="26" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="3.5"/>
    <circle cx="1124" cy="656" r="18" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2.5"/>
    <!-- Spinning 4-blade vacuum pump rotor -->
    <g id="why-step-summary-pump-rotor" transform="translate(1124 656)">
      <path d="M-3 -15 L3 -15 L5 0 L-5 0 Z" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="2"/>
      <path d="M-3 15 L3 15 L5 0 L-5 0 Z" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="2"/>
      <path d="M-15 -3 L-15 3 L0 5 L0 -5 Z" fill="var(--sk-blue-line)" stroke="var(--sk-navy)" stroke-width="2"/>
      <path d="M15 -3 L15 3 L0 5 L0 -5 Z" fill="var(--sk-blue-line)" stroke="var(--sk-navy)" stroke-width="2"/>
      <circle cx="0" cy="0" r="5" fill="var(--sk-navy)"/>
    </g>
    <!-- Vacuum pressure gauge with animated needle -->
    <circle cx="1124" cy="590" r="10" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2.5"/>
    <line id="why-step-summary-pump-needle" x1="1124" y1="590" x2="1129" y2="584" stroke="var(--sk-navy)" stroke-width="2" stroke-linecap="round"/>
  </g>

  <!-- 11. HERO: Large Wafer (with die grid & notch) riding on Carrier -->
  <g id="why-step-summary-carrier-viewport" clip-path="url(#why-step-summary-conveyor-clip)">
    <g id="why-step-summary-carrier" transform="translate(480 688)">
      <!-- Carrier sled body -->
      <rect x="-52" y="-6" width="104" height="16" rx="4" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="3.5"/>
      <rect x="-38" y="-12" width="76" height="8" rx="2" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="2.5"/>
      <!-- Cradle clamp arms holding the wafer -->
      <path d="M-36 -10 L-44 -28 L-38 -32 L-30 -10 Z" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="2.5" stroke-linejoin="round"/>
      <path d="M36 -10 L44 -28 L38 -32 L30 -10 Z" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="2.5" stroke-linejoin="round"/>
      <!-- Rotating carrier rollers -->
      <g id="why-step-summary-wheel-l" transform="translate(-32 10)">
        <circle cx="0" cy="0" r="8" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="3"/>
        <line x1="-5" y1="0" x2="5" y2="0" stroke="var(--sk-navy)" stroke-width="2"/>
        <line x1="0" y1="-5" x2="0" y2="5" stroke="var(--sk-navy)" stroke-width="2"/>
      </g>
      <g id="why-step-summary-wheel-r" transform="translate(32 10)">
        <circle cx="0" cy="0" r="8" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="3"/>
        <line x1="-5" y1="0" x2="5" y2="0" stroke="var(--sk-navy)" stroke-width="2"/>
        <line x1="0" y1="-5" x2="0" y2="5" stroke="var(--sk-navy)" stroke-width="2"/>
      </g>
      <!-- Silicon Wafer disc (with die grid and bottom notch) -->
      <circle cx="0" cy="-46" r="41" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="4"/>
      <g id="why-step-summary-wafer-grid" clip-path="url(#why-step-summary-wafer-clip)" stroke="var(--sk-blue-line)" stroke-width="1.8">
        <line x1="-30" y1="-88" x2="-30" y2="-4"/>
        <line x1="-18" y1="-88" x2="-18" y2="-4"/>
        <line x1="-6" y1="-88" x2="-6" y2="-4"/>
        <line x1="6" y1="-88" x2="6" y2="-4"/>
        <line x1="18" y1="-88" x2="18" y2="-4"/>
        <line x1="30" y1="-88" x2="30" y2="-4"/>
        <line x1="-42" y1="-76" x2="42" y2="-76"/>
        <line x1="-42" y1="-64" x2="42" y2="-64"/>
        <line x1="-42" y1="-52" x2="42" y2="-52"/>
        <line x1="-42" y1="-40" x2="42" y2="-40"/>
        <line x1="-42" y1="-28" x2="42" y2="-28"/>
        <line x1="-42" y1="-16" x2="42" y2="-16"/>
      </g>
      <!-- Crisp wafer outer rim & bottom alignment notch -->
      <circle cx="0" cy="-46" r="41" fill="none" stroke="var(--sk-navy)" stroke-width="4"/>
      <polygon points="-6,-4 0,-13 6,-4" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2.5" stroke-linejoin="round"/>
    </g>
  </g>

  <!-- 12. Load-lock entry & exit bezels framing the conveyor -->
  <g id="why-step-summary-load-locks">
    <rect x="386" y="608" width="16" height="90" rx="4" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="3.5"/>
    <rect x="1176" y="608" width="16" height="90" rx="4" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="3.5"/>
    <circle cx="394" cy="622" r="3" fill="var(--sk-card)"/>
    <circle cx="394" cy="684" r="3" fill="var(--sk-card)"/>
    <circle cx="1184" cy="622" r="3" fill="var(--sk-card)"/>
    <circle cx="1184" cy="684" r="3" fill="var(--sk-card)"/>
  </g>

  <!-- 13. Unscaled Trace Strip under the process line -->
  <g id="why-step-summary-trace-strip">
    <!-- Connecting brackets from conveyor to trace strip -->
    <rect x="444" y="712" width="10" height="36" fill="var(--sk-pale-border)" stroke="var(--sk-navy)" stroke-width="2.5"/>
    <rect x="1124" y="712" width="10" height="36" fill="var(--sk-pale-border)" stroke="var(--sk-navy)" stroke-width="2.5"/>
    <!-- Strip housing -->
    <rect x="420" y="746" width="738" height="98" rx="10" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="4"/>
    <!-- Phase highlight spans (invisible until Step 3!) -->
    <g id="why-step-summary-phase-highlights" clip-path="url(#why-step-summary-strip-clip)">
      <rect id="why-step-summary-phase-1" x="420" y="746" width="241" height="98" fill="var(--sk-accent-soft)" opacity="0"/>
      <rect id="why-step-summary-phase-2" x="661" y="746" width="256" height="98" fill="var(--sk-accent-soft)" opacity="0"/>
      <rect id="why-step-summary-phase-3" x="917" y="746" width="241" height="98" fill="var(--sk-accent-soft)" opacity="0"/>
      <rect id="why-step-summary-phase-bar" x="420" y="746" width="241" height="8" fill="var(--sk-accent)" opacity="0"/>
    </g>
    <!-- Unscaled baseline reference -->
    <line x1="432" y1="824" x2="1146" y2="824" stroke="var(--sk-pale-border)" stroke-width="2"/>
    <!-- Dashed station-boundary dividers extending from station gaps -->
    <line x1="661" y1="712" x2="661" y2="844" stroke="var(--sk-blue-line)" stroke-width="3" stroke-dasharray="8 7"/>
    <line x1="917" y1="712" x2="917" y2="844" stroke="var(--sk-blue-line)" stroke-width="3" stroke-dasharray="8 7"/>
    <!-- Unscaled schematic trace waveform -->
    <path id="why-step-summary-trace-curve" d="M432 822 L500 788 L661 776 L725 790 L789 776 L853 762 L917 776 L1020 812 L1146 821" fill="none" stroke="var(--sk-navy)" stroke-width="4" stroke-linecap="round" stroke-linejoin="round"/>
    <!-- Sweeping trace cursor (syncs with wafer carrier) -->
    <g id="why-step-summary-cursor" transform="translate(480 0)">
      <line x1="0" y1="744" x2="0" y2="846" stroke="var(--sk-accent)" stroke-width="4" stroke-linecap="round"/>
      <polygon points="-8,742 8,742 0,754" fill="var(--sk-accent)"/>
      <circle id="why-step-summary-cursor-dot" cx="0" cy="795" r="7.5" fill="var(--sk-accent)" stroke="var(--sk-card)" stroke-width="2.5"/>
    </g>
  </g>

  <!-- 14. Right Comparison Board: Three Fixed Blocks in a Row ('Existing', 'Whole trace', 'Combined') -->
  <g id="why-step-summary-comparison-board">
    <!-- Data conduit from trace strip to comparison board -->
    <path d="M1158 795 H1184 V700 H1206" fill="none" stroke="var(--sk-navy)" stroke-width="4" stroke-linejoin="round"/>
    <!-- Floor-standing mounting rail -->
    <rect x="1226" y="714" width="14" height="10" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="2.5"/>
    <rect x="1772" y="714" width="14" height="10" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="2.5"/>

    <!-- Block 1: Existing -->
    <g id="why-step-summary-block-existing">
      <rect x="1200" y="576" width="196" height="140" rx="12" fill="var(--sk-card)" stroke="var(--sk-blue-line)" stroke-width="4"/>
      <rect x="1200" y="576" width="196" height="18" rx="6" fill="var(--sk-pale-strong)" stroke="var(--sk-blue-line)" stroke-width="3"/>
      <!-- Schematic discrete-metrics motif (no values/heights) -->
      <line x1="1234" y1="622" x2="1362" y2="622" stroke="var(--sk-pale-border)" stroke-width="2.5"/>
      <circle cx="1256" cy="622" r="6" fill="var(--sk-blue-line)"/>
      <circle cx="1298" cy="622" r="6" fill="var(--sk-blue-line)"/>
      <circle cx="1340" cy="622" r="6" fill="var(--sk-blue-line)"/>
      <text x="1298" y="690" text-anchor="middle" font-family="inherit" font-weight="650" font-size="40" fill="var(--sk-navy)">Existing</text>
    </g>

    <!-- Block 2: Whole trace -->
    <g id="why-step-summary-block-whole">
      <rect x="1408" y="576" width="196" height="140" rx="12" fill="var(--sk-card)" stroke="var(--sk-blue-line)" stroke-width="4"/>
      <rect x="1408" y="576" width="196" height="18" rx="6" fill="var(--sk-pale-strong)" stroke="var(--sk-blue-line)" stroke-width="3"/>
      <!-- Schematic continuous-trace motif -->
      <path d="M1440 626 Q1462 606 1484 618 T1528 616 T1572 624" fill="none" stroke="var(--sk-blue-mid)" stroke-width="3.5" stroke-linecap="round"/>
      <text x="1506" y="660" text-anchor="middle" font-family="inherit" font-weight="650" font-size="40" fill="var(--sk-navy)">Whole</text>
      <text x="1506" y="702" text-anchor="middle" font-family="inherit" font-weight="650" font-size="40" fill="var(--sk-navy)">trace</text>
    </g>

    <!-- Block 3: Combined (base neutral state + Step 2 orange highlight layer) -->
    <g id="why-step-summary-block-combined">
      <!-- Base neutral block -->
      <rect x="1616" y="576" width="196" height="140" rx="12" fill="var(--sk-card)" stroke="var(--sk-blue-line)" stroke-width="4"/>
      <rect x="1616" y="576" width="196" height="18" rx="6" fill="var(--sk-pale-strong)" stroke="var(--sk-blue-line)" stroke-width="3"/>
      <!-- Step 2+ highlight layer (completely invisible in Step 1) -->
      <g id="why-step-summary-combined-hl" opacity="0">
        <rect x="1616" y="576" width="196" height="140" rx="12" fill="var(--sk-accent-soft)" stroke="var(--sk-accent)" stroke-width="5"/>
        <rect x="1616" y="576" width="196" height="20" rx="6" fill="var(--sk-accent)"/>
        <circle cx="1792" cy="586" r="4" fill="var(--sk-card)"/>
      </g>
      <!-- Schematic combined motif (discrete points + continuous trace) -->
      <path d="M1648 626 Q1670 606 1692 618 T1736 616 T1780 624" fill="none" stroke="var(--sk-navy)" stroke-width="3.5" stroke-linecap="round"/>
      <circle cx="1670" cy="614" r="5" fill="var(--sk-blue-mid)" stroke="var(--sk-card)" stroke-width="1.5"/>
      <circle cx="1714" cy="618" r="5" fill="var(--sk-blue-mid)" stroke="var(--sk-card)" stroke-width="1.5"/>
      <circle cx="1758" cy="619" r="5" fill="var(--sk-blue-mid)" stroke="var(--sk-card)" stroke-width="1.5"/>
      <text x="1714" y="690" text-anchor="middle" font-family="inherit" font-weight="650" font-size="40" fill="var(--sk-navy)">Combined</text>
    </g>
  </g>

  <!-- 15. 'Schematic' caption plate -->
  <g id="why-step-summary-schematic-label">
    <rect x="1576" y="786" width="236" height="56" rx="10" fill="var(--sk-card)" stroke="var(--sk-pale-border)" stroke-width="2.5"/>
    <text x="1694" y="828" text-anchor="middle" font-family="inherit" font-weight="650" font-size="40" fill="var(--sk-navy)">Schematic</text>
  </g>
</svg>`;

JavaScript
FILE: scene.js
Scene.register('why-step-summary', {
  setup(api) {
    const svgNS = 'http://www.w3.org/2000/svg';
    const root = api.slide;
    const q = (id) => root.querySelector('#why-step-summary-' + id);

    this.stepNum = 1;
    this.el = {
      foupCarrier: q('foup-carrier'),
      foupBox: q('foup-box'),
      opUpper: q('operator-upper'),
      opHead: q('operator-head'),
      opArm: q('operator-arm'),
      led1: q('led-1'),
      led2: q('led-2'),
      led3: q('led-3'),
      sprayGroup: q('spray-drops'),
      coilField: q('coil-field'),
      pumpRotor: q('pump-rotor'),
      pumpNeedle: q('pump-needle'),
      carrier: q('carrier'),
      wheelL: q('wheel-l'),
      wheelR: q('wheel-r'),
      traceCurve: q('trace-curve'),
      cursor: q('cursor'),
      cursorDot: q('cursor-dot'),
      phase1: q('phase-1'),
      phase2: q('phase-2'),
      phase3: q('phase-3'),
      phaseBar: q('phase-bar'),
      combinedHl: q('combined-hl'),
    };

    // Unscaled schematic trace function spanning x in [432, 1146]
    // Three distinct phase behaviours aligned to Stations 1, 2, 3
    this.traceY = (x) => {
      if (x <= 661) {
        const u = Math.max(0, (x - 432) / 229);
        return 822 - 46 * (1 - Math.exp(-3.2 * u)) + 5 * Math.sin(u * Math.PI * 5);
      }
      if (x <= 917) {
        const u = (x - 661) / 256;
        return 776 + 14 * Math.sin(u * Math.PI * 2) - 5.5 * Math.sin(u * Math.PI * 6);
      }
      const u = Math.min(1, (x - 917) / 229);
      return 776 + 46 * (1 - Math.exp(-3.5 * u)) + 3.5 * Math.sin(u * Math.PI * 3) * (1 - u);
    };

    // Build smooth schematic trace path matching traceY(x) exactly
    if (this.el.traceCurve) {
      let d = '';
      for (let x = 432; x <= 1146; x += 4) {
        const y = this.traceY(x);
        d += (x === 432 ? 'M' : 'L') + x + ' ' + y.toFixed(1) + ' ';
      }
      d += 'L1146 ' + this.traceY(1146).toFixed(1);
      this.el.traceCurve.setAttribute('d', d);
    }

    // Build spray droplets in Station 1 (7 nozzle streams, 2 drops each = 14 shapes)
    this.drops = [];
    if (this.el.sprayGroup) {
      while (this.el.sprayGroup.firstChild) {
        this.el.sprayGroup.removeChild(this.el.sprayGroup.firstChild);
      }
      const nozzles = [478, 496, 514, 533, 552, 570, 588];
      for (let i = 0; i < nozzles.length; i++) {
        for (let j = 0; j < 2; j++) {
          const line = document.createElementNS(svgNS, 'line');
          line.setAttribute('x1', String(nozzles[i]));
          line.setAttribute('x2', String(nozzles[i]));
          line.setAttribute('y1', '604');
          line.setAttribute('y2', '612');
          line.setAttribute('stroke', 'var(--sk-blue-line)');
          line.setAttribute('stroke-width', '2.5');
          line.setAttribute('stroke-linecap', 'round');
          this.el.sprayGroup.appendChild(line);
          this.drops.push({
            node: line,
            phase: (i * 0.17 + j * 0.5) % 1,
          });
        }
      }
    }
  },

  step(n, api) {
    this.stepNum = n;
  },

  draw(api, t, dt) {
    const el = this.el;
    if (!el) return;

    const easeOut = (v) => {
      const c = Math.max(0, Math.min(1, v));
      return 1 - Math.pow(1 - c, 3);
    };

    const stepElapsed = Math.max(0, t - (api.stepStarted || 0));

    // 1. Main movement: wafer carrier advancing left to right at constant speed
    const cycleDur = 10.5;
    const xStart = 350;
    const xEnd = 1230;
    const travelDist = xEnd - xStart;
    const u = ((t % cycleDur) + cycleDur) % cycleDur / cycleDur;
    const carrierX = xStart + u * travelDist;

    if (el.carrier) {
      el.carrier.setAttribute('transform', 'translate(' + carrierX.toFixed(2) + ' 688)');
    }
    const wheelDeg = ((carrierX - xStart) / 8) * (180 / Math.PI);
    if (el.wheelL) {
      el.wheelL.setAttribute('transform', 'translate(-32 10) rotate(' + wheelDeg.toFixed(1) + ')');
    }
    if (el.wheelR) {
      el.wheelR.setAttribute('transform', 'translate(32 10) rotate(' + wheelDeg.toFixed(1) + ')');
    }

    // 2. Consequence: unscaled trace cursor sweeps in lockstep with carrier
    const cursorX = Math.max(432, Math.min(1146, carrierX));
    const cursorY = this.traceY(cursorX);
    let cursorOpacity = 1;
    if (carrierX < 432) {
      cursorOpacity = Math.max(0, (carrierX - 398) / 34);
    } else if (carrierX > 1146) {
      cursorOpacity = Math.max(0, (1180 - carrierX) / 34);
    }
    if (el.cursor) {
      el.cursor.setAttribute('transform', 'translate(' + cursorX.toFixed(2) + ' 0)');
      el.cursor.setAttribute('opacity', cursorOpacity.toFixed(3));
    }
    if (el.cursorDot) {
      el.cursorDot.setAttribute('cy', cursorY.toFixed(2));
    }

    // 3. Station 1 spray droplets falling continuously
    for (let i = 0; i < this.drops.length; i++) {
      const d = this.drops[i];
      const p = (t * 1.15 + d.phase) % 1;
      const y1 = 602 + p * 66;
      const y2 = y1 + 8;
      const op = p < 0.12 ? p / 0.12 : (p > 0.85 ? (1 - p) / 0.15 : 0.85);
      d.node.setAttribute('y1', y1.toFixed(1));
      d.node.setAttribute('y2', y2.toFixed(1));
      d.node.setAttribute('opacity', op.toFixed(2));
    }

    // 4. Station 2 induction coil field gentle pulse
    if (el.coilField) {
      const coilOp = 0.35 + 0.55 * (0.5 + 0.5 * Math.sin(t * 5.2));
      el.coilField.setAttribute('opacity', coilOp.toFixed(2));
    }

    // 5. Station 3 vacuum pump rotor & pressure needle
    if (el.pumpRotor) {
      const rotorDeg = (t * 150) % 360;
      el.pumpRotor.setAttribute('transform', 'translate(1124 656) rotate(' + rotorDeg.toFixed(1) + ')');
    }
    if (el.pumpNeedle) {
      const ang = -0.8 + 0.16 * Math.sin(t * 3.1) + 0.08 * Math.sin(t * 7.4);
      const nx = 1124 + Math.cos(ang) * 7;
      const ny = 590 + Math.sin(ang) * 7;
      el.pumpNeedle.setAttribute('x2', nx.toFixed(1));
      el.pumpNeedle.setAttribute('y2', ny.toFixed(1));
    }

    // 6. Quiet movement: overhead FOUP wafer box slow rail drift & micro-sway
    const foupShift = Math.sin(t * 0.42) * 14;
    const foupTilt = Math.cos(t * 0.42) * 0.45;
    if (el.foupCarrier) {
      el.foupCarrier.setAttribute('transform', 'translate(' + foupShift.toFixed(2) + ' 0)');
    }
    if (el.foupBox) {
      el.foupBox.setAttribute('transform', 'rotate(' + foupTilt.toFixed(2) + ' 290 506)');
    }

    // 7. Quiet movement: clean-room operator breathing & console LEDs
    const breathY = Math.sin(t * 1.55) * 1.4;
    const headTilt = Math.sin(t * 0.65) * 2.2;
    const armShift = Math.sin(t * 0.9) * 1.8;
    if (el.opUpper) {
      el.opUpper.setAttribute('transform', 'translate(0 ' + breathY.toFixed(2) + ')');
    }
    if (el.opHead) {
      el.opHead.setAttribute('transform', 'rotate(' + headTilt.toFixed(2) + ' 185 606)');
    }
    if (el.opArm) {
      el.opArm.setAttribute('transform', 'translate(0 ' + armShift.toFixed(2) + ')');
    }
    if (el.led1) {
      el.led1.setAttribute('opacity', (0.55 + 0.45 * Math.sin(t * 2.1)).toFixed(2));
    }
    if (el.led2) {
      el.led2.setAttribute('opacity', (0.45 + 0.55 * Math.sin(t * 1.4 + 1.5)).toFixed(2));
    }
    if (el.led3) {
      el.led3.setAttribute('opacity', (0.6 + 0.4 * Math.sin(t * 2.8 + 3.0)).toFixed(2));
    }

    // 8. Step 2+: highlight 'Combined' block (completely hidden in Step 1)
    if (el.combinedHl) {
      let hlOp = 0;
      if (this.stepNum === 2) {
        hlOp = easeOut(stepElapsed / 0.45);
      } else if (this.stepNum >= 3) {
        hlOp = 1;
      }
      el.combinedHl.setAttribute('opacity', hlOp.toFixed(3));
    }

    // 9. Step 3: phase-span highlight follows cursor across the three station sections
    if (el.phase1 && el.phase2 && el.phase3 && el.phaseBar) {
      if (this.stepNum < 3) {
        el.phase1.setAttribute('opacity', '0');
        el.phase2.setAttribute('opacity', '0');
        el.phase3.setAttribute('opacity', '0');
        el.phaseBar.setAttribute('opacity', '0');
      } else {
        const pFade = easeOut(stepElapsed / 0.45) * cursorOpacity;
        const in1 = cursorX < 661;
        const in2 = cursorX >= 661 && cursorX < 917;
        const in3 = cursorX >= 917;
        el.phase1.setAttribute('opacity', (in1 ? pFade : 0).toFixed(3));
        el.phase2.setAttribute('opacity', (in2 ? pFade : 0).toFixed(3));
        el.phase3.setAttribute('opacity', (in3 ? pFade : 0).toFixed(3));
        if (in1) {
          el.phaseBar.setAttribute('x', '420');
          el.phaseBar.setAttribute('width', '241');
        } else if (in2) {
          el.phaseBar.setAttribute('x', '661');
          el.phaseBar.setAttribute('width', '256');
        } else {
          el.phaseBar.setAttribute('x', '917');
          el.phaseBar.setAttribute('width', '241');
        }
        el.phaseBar.setAttribute('opacity', pFade.toFixed(3));
      }
    }
  },

  dispose() {
    this.el = null;
    this.drops = null;
  },
});

JSON