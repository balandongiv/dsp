JavaScript
FILE: scene.svg.js
const ART = `
<svg id="why-order-blind-svg" viewBox="0 236 1920 628" width="1920" height="628" xmlns="http://www.w3.org/2000/svg">
  <defs>
    <!-- Clip regions for conveyor belts and bin interiors -->
    <clipPath id="why-order-blind-clip-upper-belt">
      <rect x="86" y="486" width="1256" height="52"/>
    </clipPath>
    <clipPath id="why-order-blind-clip-lower-belt">
      <rect x="346" y="636" width="996" height="52"/>
    </clipPath>
    <clipPath id="why-order-blind-clip-upper-cleats">
      <rect x="92" y="525" width="1244" height="14"/>
    </clipPath>
    <clipPath id="why-order-blind-clip-lower-cleats">
      <rect x="352" y="675" width="984" height="14"/>
    </clipPath>
    <clipPath id="why-order-blind-clip-bin-1">
      <rect x="1464" y="582" width="106" height="224"/>
    </clipPath>
    <clipPath id="why-order-blind-clip-bin-2">
      <rect x="1590" y="582" width="106" height="224"/>
    </clipPath>
    <clipPath id="why-order-blind-clip-bin-3">
      <rect x="1716" y="582" width="106" height="224"/>
    </clipPath>

    <!-- Reusable textbook heart emblem (original - blue) -->
    <g id="why-order-blind-heart-orig">
      <path d="M0 -6.5 C-3 -10.5 -10 -9.5 -10 -3 C-10 3.5 -3.5 7.5 0 11 C3.5 7.5 10 3.5 10 -3 C10 -9.5 3 -10.5 0 -6.5 Z" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="2.4" stroke-linejoin="round"/>
      <path d="M-4.5 -3.5 C-4.5 -5.5 -2.5 -6 -1.5 -4.5" fill="none" stroke="var(--sk-card)" stroke-width="1.8" stroke-linecap="round"/>
    </g>

    <!-- Reusable textbook heart emblem (shuffled copy - orange accent) -->
    <g id="why-order-blind-heart-shuf">
      <path d="M0 -6.5 C-3 -10.5 -10 -9.5 -10 -3 C-10 3.5 -3.5 7.5 0 11 C3.5 7.5 10 3.5 10 -3 C10 -9.5 3 -10.5 0 -6.5 Z" fill="var(--sk-accent)" stroke="var(--sk-navy)" stroke-width="2.4" stroke-linejoin="round"/>
      <path d="M-4.5 -3.5 C-4.5 -5.5 -2.5 -6 -1.5 -4.5" fill="none" stroke="var(--sk-card)" stroke-width="1.8" stroke-linecap="round"/>
    </g>

    <!-- Reusable conveyor roller -->
    <g id="why-order-blind-roller">
      <circle cx="0" cy="0" r="11" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="3"/>
      <line x1="-7" y1="0" x2="7" y2="0" stroke="var(--sk-blue-line)" stroke-width="2.2" stroke-linecap="round"/>
      <line x1="0" y1="-7" x2="0" y2="7" stroke="var(--sk-blue-line)" stroke-width="2.2" stroke-linecap="round"/>
      <circle cx="0" cy="0" r="3.4" fill="var(--sk-navy)"/>
    </g>

    <!-- Reusable structural hex bolt -->
    <g id="why-order-blind-bolt">
      <circle cx="0" cy="0" r="4" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="2"/>
      <circle cx="0" cy="0" r="1.2" fill="var(--sk-navy)"/>
    </g>
  </defs>

  <!-- 1. POSTAL SORTING HALL BACKGROUND & FLOOR -->
  <g id="why-order-blind-hall-bg">
    <!-- Subtle architectural hall dado wall below the calm sentence zone -->
    <rect x="0" y="516" width="1920" height="326" fill="var(--sk-pale)" opacity="0.55"/>
    <line x1="0" y1="516" x2="1920" y2="516" stroke="var(--sk-pale-border)" stroke-width="2.5"/>
    <line x1="0" y1="524" x2="1920" y2="524" stroke="var(--sk-pale-border)" stroke-width="1.5"/>

    <!-- Subtle vertical architectural bay pilasters -->
    <rect x="260" y="516" width="24" height="326" fill="var(--sk-pale-strong)" opacity="0.65"/>
    <rect x="612" y="516" width="24" height="326" fill="var(--sk-pale-strong)" opacity="0.65"/>
    <rect x="920" y="516" width="24" height="326" fill="var(--sk-pale-strong)" opacity="0.65"/>
    <rect x="1238" y="516" width="24" height="326" fill="var(--sk-pale-strong)" opacity="0.65"/>
    <rect x="1862" y="516" width="32" height="326" fill="var(--sk-pale-strong)" opacity="0.75"/>

    <!-- Far-right wall vent grille (outside text area) -->
    <rect x="1852" y="548" width="52" height="84" rx="5" fill="var(--sk-card)" stroke="var(--sk-pale-border)" stroke-width="2.5"/>
    <line x1="1862" y1="564" x2="1894" y2="564" stroke="var(--sk-pale-border)" stroke-width="2.5" stroke-linecap="round"/>
    <line x1="1862" y1="578" x2="1894" y2="578" stroke="var(--sk-pale-border)" stroke-width="2.5" stroke-linecap="round"/>
    <line x1="1862" y1="592" x2="1894" y2="592" stroke="var(--sk-pale-border)" stroke-width="2.5" stroke-linecap="round"/>
    <line x1="1862" y1="606" x2="1894" y2="606" stroke="var(--sk-pale-border)" stroke-width="2.5" stroke-linecap="round"/>
    <line x1="1862" y1="620" x2="1894" y2="620" stroke="var(--sk-pale-border)" stroke-width="2.5" stroke-linecap="round"/>

    <!-- Hall floor slab -->
    <rect x="0" y="842" width="1920" height="22" fill="var(--sk-pale-strong)"/>
    <line x1="0" y1="842" x2="1920" y2="842" stroke="var(--sk-navy)" stroke-width="4"/>
    <line x1="210" y1="842" x2="196" y2="864" stroke="var(--sk-pale-border)" stroke-width="2"/>
    <line x1="590" y1="842" x2="582" y2="864" stroke="var(--sk-pale-border)" stroke-width="2"/>
    <line x1="970" y1="842" x2="970" y2="864" stroke="var(--sk-pale-border)" stroke-width="2"/>
    <line x1="1350" y1="842" x2="1358" y2="864" stroke="var(--sk-pale-border)" stroke-width="2"/>
    <line x1="1730" y1="842" x2="1744" y2="864" stroke="var(--sk-pale-border)" stroke-width="2"/>

    <!-- Soft flat ground shadow ellipses under machine assemblies -->
    <ellipse cx="220" cy="844" rx="138" ry="8" fill="var(--sk-pale-border)" opacity="0.55"/>
    <ellipse cx="755" cy="844" rx="340" ry="9" fill="var(--sk-pale-border)" opacity="0.55"/>
    <ellipse cx="1635" cy="844" rx="235" ry="9" fill="var(--sk-pale-border)" opacity="0.55"/>
  </g>

  <!-- 2. STRUCTURAL CONVEYOR STANCHIONS & SUPPORT LEGS -->
  <g id="why-order-blind-stanchions">
    <!-- Left stanchion (x 195) -->
    <rect x="184" y="558" width="18" height="284" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="4" stroke-linejoin="round"/>
    <rect x="166" y="828" width="54" height="14" rx="3" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="3.5"/>
    <use href="#why-order-blind-bolt" x="193" y="574"/>
    <use href="#why-order-blind-bolt" x="193" y="814"/>

    <!-- Center-left stanchion (x 370) supporting both upper & lower belts -->
    <rect x="364" y="558" width="16" height="284" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="3.5" stroke-linejoin="round"/>
    <rect x="348" y="828" width="48" height="14" rx="3" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="3.5"/>

    <!-- Mid-right stanchion (x 1185) supporting both upper & lower belts -->
    <rect x="1178" y="558" width="18" height="284" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="4" stroke-linejoin="round"/>
    <polygon points="1196,708 1244,708 1196,756" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="3" stroke-linejoin="round"/>
    <rect x="1160" y="828" width="54" height="14" rx="3" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="3.5"/>
    <use href="#why-order-blind-bolt" x="1187" y="576"/>
    <use href="#why-order-blind-bolt" x="1187" y="724"/>

    <!-- Diagonal cross brace under lower belt -->
    <line x1="380" y1="712" x2="476" y2="828" stroke="var(--sk-blue-line)" stroke-width="5" stroke-linecap="round"/>
    <line x1="1032" y1="828" x2="1178" y2="712" stroke="var(--sk-blue-line)" stroke-width="5" stroke-linecap="round"/>
  </g>

  <!-- 3. LEFT FEED-IN PORTAL (Recorded Beat Strip Intake) -->
  <g id="why-order-blind-feed-portal">
    <!-- Wall intake housing reaching left edge x=0 -->
    <rect x="-4" y="468" width="96" height="374" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="4.5" stroke-linejoin="round"/>
    <rect x="64" y="468" width="28" height="374" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="3.5"/>
    <!-- Dark pass-through slot for upper belt -->
    <rect x="14" y="484" width="76" height="62" rx="6" fill="var(--sk-blue-deep)" stroke="var(--sk-navy)" stroke-width="4"/>
    <!-- Rubber curtain strips inside intake -->
    <line x1="76" y1="486" x2="76" y2="544" stroke="var(--sk-blue-line)" stroke-width="3"/>
    <line x1="66" y1="486" x2="66" y2="544" stroke="var(--sk-blue-line)" stroke-width="2.5"/>
    <line x1="56" y1="486" x2="56" y2="544" stroke="var(--sk-blue-line)" stroke-width="2.5"/>

    <!-- Control panel box on intake housing -->
    <rect x="12" y="592" width="44" height="106" rx="5" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="3"/>
    <rect x="20" y="604" width="28" height="18" rx="3" fill="var(--sk-pale-strong)" stroke="var(--sk-blue-line)" stroke-width="2"/>
    <circle cx="26" cy="642" r="5" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="2"/>
    <circle cx="42" cy="642" r="5" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="2"/>
    <line x1="20" y1="664" x2="48" y2="664" stroke="var(--sk-pale-border)" stroke-width="2.5" stroke-linecap="round"/>
    <line x1="20" y1="676" x2="48" y2="676" stroke="var(--sk-pale-border)" stroke-width="2.5" stroke-linecap="round"/>
    <line x1="20" y1="688" x2="48" y2="688" stroke="var(--sk-pale-border)" stroke-width="2.5" stroke-linecap="round"/>

    <!-- Conduit pipe running from portal to upper motor -->
    <path d="M92 642 H122 V616 H144" fill="none" stroke="var(--sk-blue-line)" stroke-width="4" stroke-linejoin="round"/>
    <circle cx="122" cy="642" r="4.5" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="2.5"/>

    <!-- Status dome lamp on top of feed portal -->
    <rect x="24" y="458" width="32" height="10" rx="2" fill="var(--sk-navy)"/>
    <path id="why-order-blind-feed-lamp" d="M29 458 A11 11 0 0 1 51 458 Z" fill="var(--sk-accent)" stroke="var(--sk-navy)" stroke-width="3"/>

    <!-- Structural bolts on flange -->
    <use href="#why-order-blind-bolt" x="78" y="478"/>
    <use href="#why-order-blind-bolt" x="78" y="562"/>
    <use href="#why-order-blind-bolt" x="78" y="720"/>
    <use href="#why-order-blind-bolt" x="78" y="820"/>
  </g>

  <!-- 4. UPPER DRIVE MOTOR & BELT PULLEY -->
  <g id="why-order-blind-upper-motor">
    <!-- Mounting bracket -->
    <rect x="136" y="558" width="112" height="12" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="3"/>
    <!-- Ribbed electric motor casing -->
    <rect x="142" y="572" width="76" height="48" rx="8" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="4"/>
    <line x1="154" y1="582" x2="206" y2="582" stroke="var(--sk-pale)" stroke-width="2.5" stroke-linecap="round"/>
    <line x1="154" y1="592" x2="206" y2="592" stroke="var(--sk-pale)" stroke-width="2.5" stroke-linecap="round"/>
    <line x1="154" y1="602" x2="206" y2="602" stroke="var(--sk-pale)" stroke-width="2.5" stroke-linecap="round"/>
    <line x1="154" y1="612" x2="206" y2="612" stroke="var(--sk-pale)" stroke-width="2.5" stroke-linecap="round"/>
    <!-- V-belt loop from motor pulley up to upper conveyor drive roller -->
    <path d="M225 584 L225 542 M243 584 L243 542" stroke="var(--sk-navy)" stroke-width="3.5"/>
    <g id="why-order-blind-motor-pulley-1" transform="translate(234 596)">
      <circle cx="0" cy="0" r="14" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="3.5"/>
      <line x1="-10" y1="0" x2="10" y2="0" stroke="var(--sk-blue-line)" stroke-width="2.5"/>
      <line x1="0" y1="-10" x2="0" y2="10" stroke="var(--sk-blue-line)" stroke-width="2.5"/>
      <circle cx="0" cy="0" r="4" fill="var(--sk-navy)"/>
    </g>
  </g>

  <!-- 5. LOWER DRIVE MOTOR & BELT PULLEY -->
  <g id="why-order-blind-lower-motor">
    <rect x="386" y="708" width="96" height="10" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="3"/>
    <rect x="392" y="720" width="68" height="44" rx="7" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="4"/>
    <line x1="402" y1="730" x2="450" y2="730" stroke="var(--sk-pale)" stroke-width="2.2" stroke-linecap="round"/>
    <line x1="402" y1="740" x2="450" y2="740" stroke="var(--sk-pale)" stroke-width="2.2" stroke-linecap="round"/>
    <line x1="402" y1="750" x2="450" y2="750" stroke="var(--sk-pale)" stroke-width="2.2" stroke-linecap="round"/>
    <path d="M466 734 L466 692 M482 734 L482 692" stroke="var(--sk-navy)" stroke-width="3.5"/>
    <g id="why-order-blind-motor-pulley-2" transform="translate(474 742)">
      <circle cx="0" cy="0" r="13" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="3.5"/>
      <line x1="-9" y1="0" x2="9" y2="0" stroke="var(--sk-blue-line)" stroke-width="2.5"/>
      <line x1="0" y1="-9" x2="0" y2="9" stroke="var(--sk-blue-line)" stroke-width="2.5"/>
      <circle cx="0" cy="0" r="4" fill="var(--sk-navy)"/>
    </g>
  </g>

  <!-- 6. UPPER CONVEYOR ASSEMBLY (Original Recorded Strip) -->
  <g id="why-order-blind-upper-conveyor">
    <!-- Top belt track dark bed -->
    <rect x="92" y="524" width="1248" height="14" rx="4" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="3.5"/>
    <!-- Animated belt cleats (populated in JS) -->
    <g id="why-order-blind-upper-cleats" clip-path="url(#why-order-blind-clip-upper-cleats)"></g>
    <!-- Heavy C-channel steel side rail -->
    <rect x="92" y="534" width="1248" height="24" rx="5" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="4"/>
    <line x1="100" y1="546" x2="1332" y2="546" stroke="var(--sk-pale-border)" stroke-width="2.5"/>
    <!-- Back guide lip -->
    <line x1="92" y1="523" x2="1338" y2="523" stroke="var(--sk-navy)" stroke-width="3"/>
    <!-- Rotating rollers container (populated in JS) -->
    <g id="why-order-blind-upper-rollers"></g>
  </g>

  <!-- 7. UPPER HEARTBEAT INTERVAL BARS (Dynamic, clipped to upper belt) -->
  <g id="why-order-blind-upper-bars" clip-path="url(#why-order-blind-clip-upper-belt)"></g>

  <!-- 8. LOWER CONVEYOR ASSEMBLY (Reordered Strip) -->
  <g id="why-order-blind-lower-conveyor">
    <!-- Left tensioning handwheel & screw -->
    <rect x="318" y="688" width="28" height="10" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="3"/>
    <rect x="306" y="676" width="12" height="34" rx="4" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="3.5"/>
    <!-- Rounded left return drum housing -->
    <rect x="342" y="674" width="998" height="14" rx="6" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="3.5"/>
    <!-- Animated lower belt cleats (populated in JS) -->
    <g id="why-order-blind-lower-cleats" clip-path="url(#why-order-blind-clip-lower-cleats)"></g>
    <!-- Lower C-channel steel rail -->
    <rect x="342" y="684" width="998" height="24" rx="5" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="4"/>
    <line x1="354" y1="696" x2="1332" y2="696" stroke="var(--sk-pale-border)" stroke-width="2.5"/>
    <!-- Left end-cap bumper -->
    <path d="M342 674 A17 17 0 0 0 342 708 Z" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="4" stroke-linejoin="round"/>
    <!-- Rotating lower rollers container (populated in JS) -->
    <g id="why-order-blind-lower-rollers"></g>
  </g>

  <!-- 9. LOWER HEARTBEAT INTERVAL BARS (Hidden in Step 1, revealed in Step 2+) -->
  <g id="why-order-blind-lower-bars" clip-path="url(#why-order-blind-clip-lower-belt)" opacity="0"></g>

  <!-- 10. STEP 3 SEQUENCE-ORDER COMPARISON MARKERS (Hidden until Step 3) -->
  <g id="why-order-blind-order-markers" opacity="0">
    <!-- Upper belt transition markers (smooth, clustered lengths) -->
    <g id="why-order-blind-order-upper" clip-path="url(#why-order-blind-clip-upper-belt)"></g>
    <!-- Lower belt transition markers (jagged, alternating lengths) -->
    <g id="why-order-blind-order-lower" clip-path="url(#why-order-blind-clip-lower-belt)"></g>
  </g>

  <!-- 11. OVERHEAD TRANSFER GANTRY FRAME (Middle Shuffle Mechanism) -->
  <g id="why-order-blind-gantry-frame">
    <!-- Left gantry tower column -->
    <rect x="478" y="470" width="22" height="372" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="4" stroke-linejoin="round"/>
    <rect x="462" y="828" width="54" height="14" rx="3" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="3.5"/>
    <!-- Right gantry tower column -->
    <rect x="1008" y="470" width="22" height="372" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="4" stroke-linejoin="round"/>
    <rect x="992" y="828" width="54" height="14" rx="3" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="3.5"/>

    <!-- Diagonal steel gussets at top corners -->
    <polygon points="500,486 534,486 500,516" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="3.5" stroke-linejoin="round"/>
    <polygon points="1008,486 974,486 1008,516" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="3.5" stroke-linejoin="round"/>

    <!-- Horizontal overhead I-beam bridge rail (y 468-486, clear of top sentences) -->
    <rect x="468" y="468" width="572" height="18" rx="4" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="4"/>
    <line x1="476" y1="477" x2="1032" y2="477" stroke="var(--sk-blue-line)" stroke-width="3"/>

    <!-- End-stop rubber bumpers on rail -->
    <rect x="502" y="464" width="10" height="24" rx="2" fill="var(--sk-blue-deep)" stroke="var(--sk-navy)" stroke-width="2.5"/>
    <rect x="996" y="464" width="10" height="24" rx="2" fill="var(--sk-blue-deep)" stroke="var(--sk-navy)" stroke-width="2.5"/>

    <!-- Structural bolts on gantry corners -->
    <use href="#why-order-blind-bolt" x="489" y="477"/>
    <use href="#why-order-blind-bolt" x="1019" y="477"/>
    <use href="#why-order-blind-bolt" x="489" y="616"/>
    <use href="#why-order-blind-bolt" x="1019" y="616"/>
    <use href="#why-order-blind-bolt" x="489" y="810"/>
    <use href="#why-order-blind-bolt" x="1019" y="810"/>

    <!-- Flexible sagging power cable festoon (updated dynamically in JS) -->
    <path id="why-order-blind-festoon-cable" d="M500 488 Q620 518 740 488" fill="none" stroke="var(--sk-navy)" stroke-width="3" stroke-linecap="round"/>
  </g>

  <!-- 12. MOVING CRANE TROLLEY, TELESCOPIC MAST & ORANGE GRIPPER -->
  <g id="why-order-blind-crane-trolley" transform="translate(750 477)">
    <!-- Upper trolley carriage riding on rail -->
    <rect x="-34" y="-13" width="68" height="26" rx="5" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="3.5"/>
    <rect x="-22" y="-7" width="44" height="14" rx="3" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="2.5"/>
    <!-- Guide wheels -->
    <circle cx="-22" cy="11" r="6" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="2.5"/>
    <circle cx="22" cy="11" r="6" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="2.5"/>
    <!-- Outer pneumatic mast cylinder -->
    <rect x="-11" y="13" width="22" height="26" rx="3" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="3.5"/>
    <!-- Telescoping inner piston rod (height animated in JS) -->
    <rect id="why-order-blind-crane-rod" x="-5" y="38" width="10" height="40" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="3"/>
    <!-- Gripper head assembly (Y translated in JS) -->
    <g id="why-order-blind-crane-head" transform="translate(0 78)">
      <!-- Actuator wrist housing (orange accent: key focal action) -->
      <rect x="-22" y="-8" width="44" height="18" rx="5" fill="var(--sk-accent)" stroke="var(--sk-navy)" stroke-width="3.5"/>
      <circle cx="0" cy="1" r="4" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2"/>
      <!-- Left articulated pincer jaw -->
      <g id="why-order-blind-jaw-left" transform="translate(-14 8)">
        <path d="M0 0 L-16 14 L-10 30 L-2 28 L-7 15 L6 4 Z" fill="var(--sk-accent)" stroke="var(--sk-navy)" stroke-width="3" stroke-linejoin="round"/>
      </g>
      <!-- Right articulated pincer jaw -->
      <g id="why-order-blind-jaw-right" transform="translate(14 8)">
        <path d="M0 0 L16 14 L10 30 L2 28 L7 15 L-6 4 Z" fill="var(--sk-accent)" stroke="var(--sk-navy)" stroke-width="3" stroke-linejoin="round"/>
      </g>
    </g>
  </g>

  <!-- 13. COPIED BAR CARRIED BY CRANE (Arcs & exchanges position) -->
  <g id="why-order-blind-crane-payload" opacity="0">
    <rect id="why-order-blind-payload-body" x="-49" y="-12" width="98" height="24" rx="6" fill="var(--sk-accent-soft)" stroke="var(--sk-accent)" stroke-width="3.5"/>
    <line id="why-order-blind-payload-groove" x1="-30" y1="0" x2="30" y2="0" stroke="var(--sk-accent)" stroke-width="2.2" stroke-linecap="round"/>
    <use id="why-order-blind-payload-heart-l" href="#why-order-blind-heart-shuf" x="-49" y="0"/>
    <use id="why-order-blind-payload-heart-r" href="#why-order-blind-heart-shuf" x="49" y="0"/>
  </g>

  <!-- 14. DUAL-INTAKE SORTING DIVERTER MANIFOLD (Connects Both Belts to Bins) -->
  <g id="why-order-blind-diverter">
    <!-- Main manifold cabinet behind chutes -->
    <path d="M1332 496 L1446 538 L1446 764 L1332 728 Z" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="4.5" stroke-linejoin="round"/>
    <!-- Curved sorting distribution pipes feeding into the 3 bins -->
    <path d="M1416 558 C1472 544 1492 550 1516 574" fill="none" stroke="var(--sk-blue-line)" stroke-width="10" stroke-linecap="round"/>
    <path d="M1416 558 C1472 544 1492 550 1516 574" fill="none" stroke="var(--sk-pale)" stroke-width="4" stroke-linecap="round"/>

    <path d="M1416 618 C1510 562 1585 554 1642 574" fill="none" stroke="var(--sk-blue-line)" stroke-width="10" stroke-linecap="round"/>
    <path d="M1416 618 C1510 562 1585 554 1642 574" fill="none" stroke="var(--sk-pale)" stroke-width="4" stroke-linecap="round"/>

    <path d="M1416 680 C1548 606 1678 558 1768 574" fill="none" stroke="var(--sk-blue-line)" stroke-width="10" stroke-linecap="round"/>
    <path d="M1416 680 C1548 606 1678 558 1768 574" fill="none" stroke="var(--sk-pale)" stroke-width="4" stroke-linecap="round"/>

    <!-- Upper belt intake funnel & length-gauge window -->
    <rect x="1328" y="492" width="32" height="58" rx="4" fill="var(--sk-blue-deep)" stroke="var(--sk-navy)" stroke-width="4"/>
    <rect x="1364" y="514" width="54" height="36" rx="5" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="3"/>
    <!-- Pivoting upper diverter vane (animated in JS) -->
    <g id="why-order-blind-vane-upper" transform="translate(1374 532)">
      <line x1="0" y1="0" x2="34" y2="0" stroke="var(--sk-blue-mid)" stroke-width="4.5" stroke-linecap="round"/>
      <circle cx="0" cy="0" r="5" fill="var(--sk-navy)"/>
    </g>

    <!-- Lower belt intake funnel & length-gauge window -->
    <rect x="1328" y="642" width="32" height="58" rx="4" fill="var(--sk-blue-deep)" stroke="var(--sk-navy)" stroke-width="4"/>
    <rect x="1364" y="662" width="54" height="36" rx="5" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="3"/>
    <!-- Pivoting lower diverter vane (animated in JS) -->
    <g id="why-order-blind-vane-lower" transform="translate(1374 680)">
      <line x1="0" y1="0" x2="34" y2="0" stroke="var(--sk-accent)" stroke-width="4.5" stroke-linecap="round"/>
      <circle cx="0" cy="0" r="5" fill="var(--sk-navy)"/>
    </g>

    <!-- Inspection plate & rivets on diverter -->
    <rect x="1364" y="576" width="54" height="62" rx="4" fill="var(--sk-pale)" stroke="var(--sk-blue-line)" stroke-width="2.5"/>
    <line x1="1374" y1="592" x2="1408" y2="592" stroke="var(--sk-pale-border)" stroke-width="2.5" stroke-linecap="round"/>
    <line x1="1374" y1="606" x2="1408" y2="606" stroke="var(--sk-pale-border)" stroke-width="2.5" stroke-linecap="round"/>
    <line x1="1374" y1="620" x2="1408" y2="620" stroke="var(--sk-pale-border)" stroke-width="2.5" stroke-linecap="round"/>
    <use href="#why-order-blind-bolt" x="1348" y="566"/>
    <use href="#why-order-blind-bolt" x="1348" y="714"/>
    <use href="#why-order-blind-bolt" x="1432" y="554"/>
    <use href="#why-order-blind-bolt" x="1432" y="746"/>

    <!-- Diverter support leg to floor -->
    <rect x="1352" y="734" width="18" height="108" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="4"/>
    <rect x="1338" y="828" width="46" height="14" rx="3" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="3.5"/>
  </g>

  <!-- 15. HISTOGRAM SORTING BIN CABINET (3 Length Bins) -->
  <g id="why-order-blind-bin-cabinet">
    <!-- Main outer steel cabinet housing -->
    <rect x="1444" y="566" width="396" height="276" rx="10" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="4.5" stroke-linejoin="round"/>
    <!-- Cabinet top cap trim -->
    <rect x="1438" y="562" width="408" height="16" rx="5" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="4"/>
    <!-- Cabinet plinth base -->
    <rect x="1444" y="810" width="396" height="32" rx="4" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="4"/>

    <!-- Transparent bin window bays (Short, Medium, Long) -->
    <rect x="1462" y="582" width="110" height="224" rx="6" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="3.5"/>
    <rect x="1588" y="582" width="110" height="224" rx="6" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="3.5"/>
    <rect x="1714" y="582" width="110" height="224" rx="6" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="3.5"/>

    <!-- Subtle horizontal height gridlines inside bins (no numbers) -->
    <line x1="1466" y1="770" x2="1568" y2="770" stroke="var(--sk-pale-border)" stroke-width="1.5"/>
    <line x1="1466" y1="734" x2="1568" y2="734" stroke="var(--sk-pale-border)" stroke-width="1.5"/>
    <line x1="1466" y1="698" x2="1568" y2="698" stroke="var(--sk-pale-border)" stroke-width="1.5"/>
    <line x1="1466" y1="662" x2="1568" y2="662" stroke="var(--sk-pale-border)" stroke-width="1.5"/>
    <line x1="1466" y1="626" x2="1568" y2="626" stroke="var(--sk-pale-border)" stroke-width="1.5"/>

    <line x1="1592" y1="770" x2="1694" y2="770" stroke="var(--sk-pale-border)" stroke-width="1.5"/>
    <line x1="1592" y1="734" x2="1694" y2="734" stroke="var(--sk-pale-border)" stroke-width="1.5"/>
    <line x1="1592" y1="698" x2="1694" y2="698" stroke="var(--sk-pale-border)" stroke-width="1.5"/>
    <line x1="1592" y1="662" x2="1694" y2="662" stroke="var(--sk-pale-border)" stroke-width="1.5"/>
    <line x1="1592" y1="626" x2="1694" y2="626" stroke="var(--sk-pale-border)" stroke-width="1.5"/>

    <line x1="1718" y1="770" x2="1820" y2="770" stroke="var(--sk-pale-border)" stroke-width="1.5"/>
    <line x1="1718" y1="734" x2="1820" y2="734" stroke="var(--sk-pale-border)" stroke-width="1.5"/>
    <line x1="1718" y1="698" x2="1820" y2="698" stroke="var(--sk-pale-border)" stroke-width="1.5"/>
    <line x1="1718" y1="662" x2="1820" y2="662" stroke="var(--sk-pale-border)" stroke-width="1.5"/>
    <line x1="1718" y1="626" x2="1820" y2="626" stroke="var(--sk-pale-border)" stroke-width="1.5"/>

    <!-- Center vertical partition inside each bin (left = original, right = shuffled) -->
    <line x1="1517" y1="584" x2="1517" y2="804" stroke="var(--sk-pale-border)" stroke-width="2" stroke-dasharray="5 4"/>
    <line x1="1643" y1="584" x2="1643" y2="804" stroke="var(--sk-pale-border)" stroke-width="2" stroke-dasharray="5 4"/>
    <line x1="1769" y1="584" x2="1769" y2="804" stroke="var(--sk-pale-border)" stroke-width="2" stroke-dasharray="5 4"/>

    <!-- Length-key icon plaques on the cabinet plinth (Short, Medium, Long) -->
    <!-- Bin 1 key: Short bar -->
    <rect x="1499" y="821" width="36" height="10" rx="3" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="2.2"/>
    <circle cx="1499" cy="826" r="4" fill="var(--sk-navy)"/>
    <circle cx="1535" cy="826" r="4" fill="var(--sk-navy)"/>

    <!-- Bin 2 key: Medium bar -->
    <rect x="1613" y="821" width="60" height="10" rx="3" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="2.2"/>
    <circle cx="1613" cy="826" r="4" fill="var(--sk-navy)"/>
    <circle cx="1673" cy="826" r="4" fill="var(--sk-navy)"/>

    <!-- Bin 3 key: Long bar -->
    <rect x="1726" y="821" width="86" height="10" rx="3" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="2.2"/>
    <circle cx="1726" cy="826" r="4" fill="var(--sk-navy)"/>
    <circle cx="1812" cy="826" r="4" fill="var(--sk-navy)"/>

    <!-- Corner bolts on bin cabinet -->
    <use href="#why-order-blind-bolt" x="1454" y="826"/>
    <use href="#why-order-blind-bolt" x="1830" y="826"/>
  </g>

  <!-- 16. ORIGINAL STACKS IN BINS (Left half of each bin: counts 3, 4, 2) -->
  <g id="why-order-blind-bins-orig">
    <!-- Bin 1 Original (Short: 3 stacked blocks, height = 108px -> top at y=698) -->
    <g id="why-order-blind-bin1-orig" clip-path="url(#why-order-blind-clip-bin-1)">
      <rect x="1470" y="772" width="42" height="30" rx="4" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="3"/>
      <line x1="1478" y1="787" x2="1504" y2="787" stroke="var(--sk-blue-mid)" stroke-width="3" stroke-linecap="round"/>
      <rect x="1470" y="736" width="42" height="30" rx="4" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="3"/>
      <line x1="1478" y1="751" x2="1504" y2="751" stroke="var(--sk-blue-mid)" stroke-width="3" stroke-linecap="round"/>
      <g id="why-order-blind-bin1-orig-top">
        <rect x="1470" y="700" width="42" height="30" rx="4" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="3"/>
        <line x1="1478" y1="715" x2="1504" y2="715" stroke="var(--sk-card)" stroke-width="3" stroke-linecap="round"/>
      </g>
    </g>

    <!-- Bin 2 Original (Medium: 4 stacked blocks, height = 144px -> top at y=662) -->
    <g id="why-order-blind-bin2-orig" clip-path="url(#why-order-blind-clip-bin-2)">
      <rect x="1596" y="772" width="42" height="30" rx="4" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="3"/>
      <line x1="1604" y1="787" x2="1630" y2="787" stroke="var(--sk-blue-mid)" stroke-width="3" stroke-linecap="round"/>
      <rect x="1596" y="736" width="42" height="30" rx="4" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="3"/>
      <line x1="1604" y1="751" x2="1630" y2="751" stroke="var(--sk-blue-mid)" stroke-width="3" stroke-linecap="round"/>
      <rect x="1596" y="700" width="42" height="30" rx="4" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="3"/>
      <line x1="1604" y1="715" x2="1630" y2="715" stroke="var(--sk-blue-mid)" stroke-width="3" stroke-linecap="round"/>
      <g id="why-order-blind-bin2-orig-top">
        <rect x="1596" y="664" width="42" height="30" rx="4" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="3"/>
        <line x1="1604" y1="679" x2="1630" y2="679" stroke="var(--sk-card)" stroke-width="3" stroke-linecap="round"/>
      </g>
    </g>

    <!-- Bin 3 Original (Long: 2 stacked blocks, height = 72px -> top at y=734) -->
    <g id="why-order-blind-bin3-orig" clip-path="url(#why-order-blind-clip-bin-3)">
      <rect x="1722" y="772" width="42" height="30" rx="4" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="3"/>
      <line x1="1730" y1="787" x2="1756" y2="787" stroke="var(--sk-blue-mid)" stroke-width="3" stroke-linecap="round"/>
      <g id="why-order-blind-bin3-orig-top">
        <rect x="1722" y="736" width="42" height="30" rx="4" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="3"/>
        <line x1="1730" y1="751" x2="1756" y2="751" stroke="var(--sk-card)" stroke-width="3" stroke-linecap="round"/>
      </g>
    </g>
  </g>

  <!-- 17. SHUFFLED STACKS IN BINS (Right half of each bin: EXACT SAME heights! Hidden in Step 1) -->
  <g id="why-order-blind-bins-shuf" opacity="0">
    <!-- Bin 1 Shuffled (Short: 3 stacked blocks -> top at y=698) -->
    <g clip-path="url(#why-order-blind-clip-bin-1)">
      <g id="why-order-blind-bin1-shuf-stack">
        <rect x="1522" y="772" width="42" height="30" rx="4" fill="var(--sk-accent-soft)" stroke="var(--sk-accent)" stroke-width="3"/>
        <line x1="1530" y1="787" x2="1556" y2="787" stroke="var(--sk-accent)" stroke-width="3" stroke-linecap="round"/>
        <rect x="1522" y="736" width="42" height="30" rx="4" fill="var(--sk-accent-soft)" stroke="var(--sk-accent)" stroke-width="3"/>
        <line x1="1530" y1="751" x2="1556" y2="751" stroke="var(--sk-accent)" stroke-width="3" stroke-linecap="round"/>
        <g id="why-order-blind-bin1-shuf-top">
          <rect x="1522" y="700" width="42" height="30" rx="4" fill="var(--sk-accent)" stroke="var(--sk-navy)" stroke-width="3"/>
          <line x1="1530" y1="715" x2="1556" y2="715" stroke="var(--sk-card)" stroke-width="3" stroke-linecap="round"/>
        </g>
      </g>
    </g>

    <!-- Bin 2 Shuffled (Medium: 4 stacked blocks -> top at y=662) -->
    <g clip-path="url(#why-order-blind-clip-bin-2)">
      <g id="why-order-blind-bin2-shuf-stack">
        <rect x="1648" y="772" width="42" height="30" rx="4" fill="var(--sk-accent-soft)" stroke="var(--sk-accent)" stroke-width="3"/>
        <line x1="1656" y1="787" x2="1682" y2="787" stroke="var(--sk-accent)" stroke-width="3" stroke-linecap="round"/>
        <rect x="1648" y="736" width="42" height="30" rx="4" fill="var(--sk-accent-soft)" stroke="var(--sk-accent)" stroke-width="3"/>
        <line x1="1656" y1="751" x2="1682" y2="751" stroke="var(--sk-accent)" stroke-width="3" stroke-linecap="round"/>
        <rect x="1648" y="700" width="42" height="30" rx="4" fill="var(--sk-accent-soft)" stroke="var(--sk-accent)" stroke-width="3"/>
        <line x1="1656" y1="715" x2="1682" y2="715" stroke="var(--sk-accent)" stroke-width="3" stroke-linecap="round"/>
        <g id="why-order-blind-bin2-shuf-top">
          <rect x="1648" y="664" width="42" height="30" rx="4" fill="var(--sk-accent)" stroke="var(--sk-navy)" stroke-width="3"/>
          <line x1="1656" y1="679" x2="1682" y2="679" stroke="var(--sk-card)" stroke-width="3" stroke-linecap="round"/>
        </g>
      </g>
    </g>

    <!-- Bin 3 Shuffled (Long: 2 stacked blocks -> top at y=734) -->
    <g clip-path="url(#why-order-blind-clip-bin-3)">
      <g id="why-order-blind-bin3-shuf-stack">
        <rect x="1774" y="772" width="42" height="30" rx="4" fill="var(--sk-accent-soft)" stroke="var(--sk-accent)" stroke-width="3"/>
        <line x1="1782" y1="787" x2="1808" y2="787" stroke="var(--sk-accent)" stroke-width="3" stroke-linecap="round"/>
        <g id="why-order-blind-bin3-shuf-top">
          <rect x="1774" y="736" width="42" height="30" rx="4" fill="var(--sk-accent)" stroke="var(--sk-navy)" stroke-width="3"/>
          <line x1="1782" y1="751" x2="1808" y2="751" stroke="var(--sk-card)" stroke-width="3" stroke-linecap="round"/>
        </g>
      </g>
    </g>

    <!-- Equal-height level bars spanning across both stacks in each bin -->
    <g id="why-order-blind-level-bars">
      <line x1="1466" y1="696" x2="1568" y2="696" stroke="var(--sk-navy)" stroke-width="3.5" stroke-linecap="round"/>
      <line x1="1592" y1="660" x2="1694" y2="660" stroke="var(--sk-navy)" stroke-width="3.5" stroke-linecap="round"/>
      <line x1="1718" y1="732" x2="1820" y2="732" stroke="var(--sk-navy)" stroke-width="3.5" stroke-linecap="round"/>
    </g>
  </g>

  <!-- 18. ALLOWED LABELS (Only: Schematic, Same counts, Different order — >= 40px, on white plates) -->
  <!-- Label 1: Schematic (Visible in all steps) -->
  <g id="why-order-blind-label-schematic">
    <rect x="112" y="772" width="232" height="56" rx="10" fill="var(--sk-card)" stroke="var(--sk-pale-border)" stroke-width="2.5"/>
    <text x="228" y="813" text-anchor="middle" font-family="inherit" font-size="40" font-weight="650" fill="var(--sk-navy)">Schematic</text>
  </g>

  <!-- Label 2: Same counts (Hidden in Step 1, revealed in Step 2+) -->
  <g id="why-order-blind-label-same" opacity="0">
    <rect x="1488" y="494" width="306" height="58" rx="10" fill="var(--sk-card)" stroke="var(--sk-pale-border)" stroke-width="2.5"/>
    <text x="1641" y="537" text-anchor="middle" font-family="inherit" font-size="42" font-weight="650" fill="var(--sk-navy)">Same counts</text>
  </g>

  <!-- Label 3: Different order (Hidden in Steps 1-2, revealed in Step 3) -->
  <g id="why-order-blind-label-diff" opacity="0">
    <rect x="646" y="766" width="350" height="58" rx="10" fill="var(--sk-card)" stroke="var(--sk-pale-border)" stroke-width="2.5"/>
    <text x="821" y="809" text-anchor="middle" font-family="inherit" font-size="42" font-weight="650" fill="var(--sk-navy)">Different order</text>
  </g>
</svg>
`;

JavaScript
FILE: scene.js
Scene.register('why-order-blind', (function () {
  'use strict';

  const SVG_NS = 'http://www.w3.org/2000/svg';

  // Exact same multiset in both strips: 3 Short, 4 Medium, 2 Long (9 bars per cycle)
  const LENGTHS = { S: 62, M: 98, L: 136 };
  const GAP = 24;

  // Original recorded sequence: smoothly clustered (high serial correlation)
  const SEQ_ORIG = ['S', 'S', 'S', 'M', 'M', 'M', 'M', 'L', 'L'];
  // Shuffled sequence: jagged, alternating (order destroyed, counts identical)
  const SEQ_SHUF = ['L', 'S', 'M', 'L', 'S', 'M', 'M', 'S', 'M'];

  const BELT_SPEED = 58; // px per second
  const CRANE_PERIOD = 4.6; // seconds per pick-and-place shuffle cycle

  // Compute cumulative layout positions for a sequence
  function buildSequenceLayout(seq) {
    const items = [];
    let cursor = 0;
    for (let i = 0; i < seq.length; i++) {
      const type = seq[i];
      const w = LENGTHS[type];
      items.push({ type: type, w: w, offset: cursor + w * 0.5 });
      cursor += w + GAP;
    }
    return { items: items, totalLen: cursor };
  }

  const LAYOUT_ORIG = buildSequenceLayout(SEQ_ORIG);
  const LAYOUT_SHUF = buildSequenceLayout(SEQ_SHUF);

  function clamp(v, lo, hi) {
    return v < lo ? lo : v > hi ? hi : v;
  }

  function smoothstep(edge0, edge1, x) {
    const u = clamp((x - edge0) / (edge1 - edge0), 0, 1);
    return u * u * (3 - 2 * u);
  }

  function lerp(a, b, u) {
    return a + (b - a) * u;
  }

  function el(tag, attrs) {
    const node = document.createElementNS(SVG_NS, tag);
    if (attrs) {
      for (const k in attrs) {
        if (Object.prototype.hasOwnProperty.call(attrs, k)) {
          node.setAttribute(k, String(attrs[k]));
        }
      }
    }
    return node;
  }

  // Create a flat textbook heartbeat interval bar with hearts at both ends
  function createIntervalBar(w, isShuffled) {
    const g = el('g');
    const half = w * 0.5;
    const fill = isShuffled ? 'var(--sk-accent-soft)' : 'var(--sk-card)';
    const stroke = isShuffled ? 'var(--sk-accent)' : 'var(--sk-navy)';
    const groove = isShuffled ? 'var(--sk-accent)' : 'var(--sk-blue-line)';
    const heartHref = isShuffled ? '#why-order-blind-heart-shuf' : '#why-order-blind-heart-orig';

    g.appendChild(el('rect', {
      x: -half,
      y: -12,
      width: w,
      height: 24,
      rx: 6,
      fill: fill,
      stroke: stroke,
      'stroke-width': 3.2
    }));

    const grooveHalf = Math.max(8, half - 17);
    g.appendChild(el('line', {
      x1: -grooveHalf,
      y1: 0,
      x2: grooveHalf,
      y2: 0,
      stroke: groove,
      'stroke-width': 2.4,
      'stroke-linecap': 'round'
    }));

    const leftHeart = el('use', { href: heartHref, x: -half, y: 0 });
    const rightHeart = el('use', { href: heartHref, x: half, y: 0 });
    g.appendChild(leftHeart);
    g.appendChild(rightHeart);

    return g;
  }

  // Create a transition tick marker between consecutive bars (Step 3)
  function createTransitionMarker(isLargeJump, isShuffled) {
    const g = el('g');
    if (isShuffled) {
      const h = isLargeJump ? 18 : 10;
      g.appendChild(el('path', {
        d: 'M-6 ' + (-h) + ' L0 ' + (-h - 7) + ' L6 ' + (-h) + ' M0 ' + (-h - 7) + ' L0 0',
        fill: 'none',
        stroke: 'var(--sk-accent)',
        'stroke-width': 3,
        'stroke-linecap': 'round',
        'stroke-linejoin': 'round'
      }));
    } else {
      g.appendChild(el('path', {
        d: 'M-7 -8 L7 -8',
        fill: 'none',
        stroke: 'var(--sk-blue-mid)',
        'stroke-width': 3,
        'stroke-linecap': 'round'
      }));
    }
    return g;
  }

  // Persistent scene state
  let currentStep = 1;
  let refs = null;

  function setup(api) {
    const root = api.slide;
    const q = function (id) {
      return root.querySelector('#why-order-blind-' + id);
    };

    const upperCleatsWrap = q('upper-cleats');
    const lowerCleatsWrap = q('lower-cleats');
    const upperRollersWrap = q('upper-rollers');
    const lowerRollersWrap = q('lower-rollers');
    const upperBarsWrap = q('upper-bars');
    const lowerBarsWrap = q('lower-bars');
    const orderUpperWrap = q('order-upper');
    const orderLowerWrap = q('order-lower');

    // Clear any prior dynamic content on re-setup
    [upperCleatsWrap, lowerCleatsWrap, upperRollersWrap, lowerRollersWrap,
      upperBarsWrap, lowerBarsWrap, orderUpperWrap, orderLowerWrap].forEach(function (node) {
      if (node) {
        while (node.firstChild) node.removeChild(node.firstChild);
      }
    });

    // 1. Build belt cleats groups (scrolling seamlessly by 44px pitch)
    const cleatPitch = 44;
    const upperCleatsGroup = el('g');
    for (let x = 60; x <= 1380; x += cleatPitch) {
      upperCleatsGroup.appendChild(el('rect', {
        x: x,
        y: 526,
        width: 12,
        height: 8,
        rx: 2,
        fill: 'var(--sk-blue-deep)'
      }));
    }
    upperCleatsWrap.appendChild(upperCleatsGroup);

    const lowerCleatsGroup = el('g');
    for (let x = 320; x <= 1380; x += cleatPitch) {
      lowerCleatsGroup.appendChild(el('rect', {
        x: x,
        y: 676,
        width: 12,
        height: 8,
        rx: 2,
        fill: 'var(--sk-blue-deep)'
      }));
    }
    lowerCleatsWrap.appendChild(lowerCleatsGroup);

    // 2. Build rotating conveyor rollers
    const upperRollers = [];
    for (let rx = 128; rx <= 1308; rx += 118) {
      const wrap = el('g', { transform: 'translate(' + rx + ' 546)' });
      const spin = el('g');
      spin.appendChild(el('use', { href: '#why-order-blind-roller' }));
      wrap.appendChild(spin);
      upperRollersWrap.appendChild(wrap);
      upperRollers.push(spin);
    }

    const lowerRollers = [];
    for (let rx = 374; rx <= 1310; rx += 117) {
      const wrap = el('g', { transform: 'translate(' + rx + ' 696)' });
      const spin = el('g');
      spin.appendChild(el('use', { href: '#why-order-blind-roller' }));
      wrap.appendChild(spin);
      lowerRollersWrap.appendChild(wrap);
      lowerRollers.push(spin);
    }

    // 3. Build pooled interval bars (2 full cycles = 18 bars on each belt so wraparound is seamless)
    const upperBars = [];
    for (let c = 0; c < 2; c++) {
      for (let i = 0; i < LAYOUT_ORIG.items.length; i++) {
        const item = LAYOUT_ORIG.items[i];
        const bar = createIntervalBar(item.w, false);
        upperBarsWrap.appendChild(bar);
        upperBars.push({
          node: bar,
          baseOffset: c * LAYOUT_ORIG.totalLen + item.offset,
          type: item.type,
          w: item.w
        });
      }
    }

    const lowerBars = [];
    for (let c = 0; c < 2; c++) {
      for (let i = 0; i < LAYOUT_SHUF.items.length; i++) {
        const item = LAYOUT_SHUF.items[i];
        const bar = createIntervalBar(item.w, true);
        lowerBarsWrap.appendChild(bar);
        lowerBars.push({
          node: bar,
          baseOffset: c * LAYOUT_SHUF.totalLen + item.offset,
          type: item.type,
          w: item.w
        });
      }
    }

    // 4. Build Step 3 sequence transition markers (between adjacent bars)
    const upperMarkers = [];
    for (let i = 0; i < LAYOUT_ORIG.items.length; i++) {
      const cur = LAYOUT_ORIG.items[i];
      const next = LAYOUT_ORIG.items[(i + 1) % LAYOUT_ORIG.items.length];
      const isJump = cur.type !== next.type;
      const m = createTransitionMarker(isJump, false);
      orderUpperWrap.appendChild(m);
      upperMarkers.push({
        node: m,
        baseOffset: cur.offset + cur.w * 0.5 + GAP * 0.5
      });
    }

    const lowerMarkers = [];
    for (let i = 0; i < LAYOUT_SHUF.items.length; i++) {
      const cur = LAYOUT_SHUF.items[i];
      const next = LAYOUT_SHUF.items[(i + 1) % LAYOUT_SHUF.items.length];
      const isJump = (cur.type === 'L' && next.type === 'S') || (cur.type === 'S' && next.type === 'L') || cur.type !== next.type;
      const m = createTransitionMarker(isJump, true);
      orderLowerWrap.appendChild(m);
      lowerMarkers.push({
        node: m,
        baseOffset: cur.offset + cur.w * 0.5 + GAP * 0.5
      });
    }

    refs = {
      cleatPitch: cleatPitch,
      upperCleatsGroup: upperCleatsGroup,
      lowerCleatsGroup: lowerCleatsGroup,
      upperRollers: upperRollers,
      lowerRollers: lowerRollers,
      upperBars: upperBars,
      lowerBars: lowerBars,
      upperBarsWrap: upperBarsWrap,
      lowerBarsWrap: lowerBarsWrap,
      upperMarkers: upperMarkers,
      lowerMarkers: lowerMarkers,
      orderMarkersWrap: q('order-markers'),
      motorPulley1: q('motor-pulley-1'),
      motorPulley2: q('motor-pulley-2'),
      feedLamp: q('feed-lamp'),
      festoonCable: q('festoon-cable'),
      craneTrolley: q('crane-trolley'),
      craneRod: q('crane-rod'),
      craneHead: q('crane-head'),
      jawLeft: q('jaw-left'),
      jawRight: q('jaw-right'),
      cranePayload: q('crane-payload'),
      payloadBody: q('payload-body'),
      payloadGroove: q('payload-groove'),
      payloadHeartL: q('payload-heart-l'),
      payloadHeartR: q('payload-heart-r'),
      vaneUpper: q('vane-upper'),
      vaneLower: q('vane-lower'),
      bin1OrigTop: q('bin1-orig-top'),
      bin2OrigTop: q('bin2-orig-top'),
      bin3OrigTop: q('bin3-orig-top'),
      bin1ShufTop: q('bin1-shuf-top'),
      bin2ShufTop: q('bin2-shuf-top'),
      bin3ShufTop: q('bin3-shuf-top'),
      binsShufWrap: q('bins-shuf'),
      bin1ShufStack: q('bin1-shuf-stack'),
      bin2ShufStack: q('bin2-shuf-stack'),
      bin3ShufStack: q('bin3-shuf-stack'),
      levelBars: q('level-bars'),
      labelSame: q('label-same'),
      labelDiff: q('label-diff'),
      lastPayloadType: ''
    };
  }

  function step(n) {
    currentStep = clamp(n | 0, 1, 3);
  }

  function updatePayloadWidth(type) {
    if (!refs || refs.lastPayloadType === type) return;
    refs.lastPayloadType = type;
    const w = LENGTHS[type];
    const half = w * 0.5;
    const grooveHalf = Math.max(8, half - 17);
    refs.payloadBody.setAttribute('x', (-half).toFixed(1));
    refs.payloadBody.setAttribute('width', w.toFixed(1));
    refs.payloadGroove.setAttribute('x1', (-grooveHalf).toFixed(1));
    refs.payloadGroove.setAttribute('x2', grooveHalf.toFixed(1));
    refs.payloadHeartL.setAttribute('x', (-half).toFixed(1));
    refs.payloadHeartR.setAttribute('x', half.toFixed(1));
  }

  function draw(api, t) {
    if (!refs) return;

    const stepElapsed = Math.max(0, t - (api.stepStarted || 0));

    // Step reveal blends (strictly 0 before their step, smooth ease-in on entry, instant 1 if jumped past)
    const s2 = currentStep > 2 ? 1 : currentStep === 2 ? smoothstep(0, 0.85, stepElapsed) : 0;
    const s2Bins = currentStep > 2 ? 1 : currentStep === 2 ? smoothstep(0.25, 1.35, stepElapsed) : 0;
    const s3 = currentStep >= 3 ? smoothstep(0, 0.85, stepElapsed) : 0;

    // 1. CONTINUOUS UPPER CONVEYOR MOTION (Original recorded intervals)
    const scrollUpper = t * BELT_SPEED;
    const cleatShiftU = scrollUpper % refs.cleatPitch;
    refs.upperCleatsGroup.setAttribute('transform', 'translate(' + cleatShiftU.toFixed(1) + ' 0)');

    const rollerDegU = (scrollUpper * 4.8) % 360;
    for (let i = 0; i < refs.upperRollers.length; i++) {
      refs.upperRollers[i].setAttribute('transform', 'rotate(' + rollerDegU.toFixed(1) + ')');
    }
    refs.motorPulley1.setAttribute('transform', 'translate(234 596) rotate(' + (rollerDegU * 1.4).toFixed(1) + ')');

    // Feed portal indicator lamp subtle breathing
    const lampOpacity = 0.65 + 0.35 * Math.sin(t * 2.6);
    refs.feedLamp.setAttribute('opacity', lampOpacity.toFixed(2));

    // Position upper interval bars seamlessly along x [20 .. 1380]
    const spanU = LAYOUT_ORIG.totalLen * 2;
    for (let i = 0; i < refs.upperBars.length; i++) {
      const b = refs.upperBars[i];
      let x = ((b.baseOffset + scrollUpper) % spanU) - 180;
      if (x < -180) x += spanU;
      b.node.setAttribute('transform', 'translate(' + x.toFixed(1) + ' 510)');
    }

    // 2. LOWER CONVEYOR MOTION (Active from Step 2 onward)
    refs.lowerBarsWrap.setAttribute('opacity', s2.toFixed(3));
    const scrollLower = currentStep >= 2 ? t * BELT_SPEED : 0;
    const cleatShiftL = scrollLower % refs.cleatPitch;
    refs.lowerCleatsGroup.setAttribute('transform', 'translate(' + cleatShiftL.toFixed(1) + ' 0)');

    const rollerDegL = (scrollLower * 4.8) % 360;
    for (let i = 0; i < refs.lowerRollers.length; i++) {
      refs.lowerRollers[i].setAttribute('transform', 'rotate(' + rollerDegL.toFixed(1) + ')');
    }
    refs.motorPulley2.setAttribute('transform', 'translate(474 742) rotate(' + (rollerDegL * 1.4).toFixed(1) + ')');

    const spanL = LAYOUT_SHUF.totalLen * 2;
    for (let i = 0; i < refs.lowerBars.length; i++) {
      const b = refs.lowerBars[i];
      let x = ((b.baseOffset + scrollLower) % spanL) + 180;
      if (x > spanL + 180) x -= spanL;
      b.node.setAttribute('transform', 'translate(' + x.toFixed(1) + ' 660)');
    }

    // 3. OVERHEAD CRANE GRIPPER SHUFFLE CYCLE (Continuous, smooth across all steps)
    const cycleIdx = Math.floor(t / CRANE_PERIOD);
    const phase = (t % CRANE_PERIOD) / CRANE_PERIOD; // [0 .. 1)

    // Pick position and drop position alternate across the sorting bay so copies genuinely exchange order
    const barType = SEQ_SHUF[cycleIdx % SEQ_SHUF.length];
    updatePayloadWidth(barType);

    const pickX = 595 + ((cycleIdx * 73) % 140);
    const dropX = 875 - ((cycleIdx * 97) % 175);

    // Target drop depth: Step 1 holds & exchanges in mid-transfer zone (y=588); Step 2+ lowers onto lower belt (y=660)
    const upperBarY = 510;
    const midHoverY = 588;
    const lowerBarY = lerp(midHoverY, 660, s2);
    const carryArcY = 556;

    let craneX = pickX;
    let gripY = upperBarY; // center of gripped bar
    let jawAngle = 22;     // degrees open
    let carrying = false;

    if (phase < 0.14) {
      // Lower onto upper belt and clamp copy
      const u = smoothstep(0, 0.14, phase);
      craneX = pickX;
      gripY = lerp(carryArcY, upperBarY, u);
      jawAngle = lerp(24, 4, u);
      carrying = u > 0.72;
    } else if (phase < 0.50) {
      // Arc smoothly across to swapped position
      const u = smoothstep(0.14, 0.50, phase);
      craneX = lerp(pickX, dropX, u);
      const arcLift = Math.sin(u * Math.PI) * 24;
      gripY = lerp(upperBarY, carryArcY, u) - arcLift * 0.5;
      jawAngle = 4;
      carrying = true;
    } else if (phase < 0.68) {
      // Lower down to transfer zone (Step 1) or onto lower belt (Step 2+)
      const u = smoothstep(0.50, 0.68, phase);
      craneX = dropX;
      gripY = lerp(carryArcY, lowerBarY, u);
      jawAngle = lerp(4, 24, smoothstep(0.62, 0.68, phase));
      carrying = phase < 0.64;
    } else if (phase < 0.80) {
      // Retract upward cleanly
      const u = smoothstep(0.68, 0.80, phase);
      craneX = dropX;
      gripY = lerp(lowerBarY, carryArcY, u);
      jawAngle = 24;
      carrying = false;
    } else {
      // Return trolley smoothly toward next pick position
      const nextPickX = 595 + (((cycleIdx + 1) * 73) % 140);
      const u = smoothstep(0.80, 1.0, phase);
      craneX = lerp(dropX, nextPickX, u);
      gripY = carryArcY;
      jawAngle = 24;
      carrying = false;
    }

    // Apply crane trolley & telescopic piston transforms
    const headRelY = clamp(gripY - 477 - 26, 20, 175);
    const rodLen = Math.max(8, headRelY - 38);

    refs.craneTrolley.setAttribute('transform', 'translate(' + craneX.toFixed(1) + ' 477)');
    refs.craneRod.setAttribute('height', rodLen.toFixed(1));
    refs.craneHead.setAttribute('transform', 'translate(0 ' + headRelY.toFixed(1) + ')');
    refs.jawLeft.setAttribute('transform', 'translate(-14 8) rotate(' + jawAngle.toFixed(1) + ')');
    refs.jawRight.setAttribute('transform', 'translate(14 8) rotate(' + (-jawAngle).toFixed(1) + ')');

    // Update sagging flexible power cable festoon from left gantry column (x=500) to trolley
    const cableMidX = (500 + craneX) * 0.5;
    const cableSlack = 14 + Math.max(0, (960 - craneX) * 0.065);
    const cableSagY = 488 + cableSlack;
    refs.festoonCable.setAttribute(
      'd',
      'M500 488 Q' + cableMidX.toFixed(1) + ' ' + cableSagY.toFixed(1) + ' ' + (craneX - 24).toFixed(1) + ' 482'
    );

    // Copied bar held in crane jaws
    if (carrying) {
      refs.cranePayload.setAttribute('opacity', '1');
      refs.cranePayload.setAttribute('transform', 'translate(' + craneX.toFixed(1) + ' ' + gripY.toFixed(1) + ')');
    } else {
      refs.cranePayload.setAttribute('opacity', '0');
    }

    // 4. DIVERTER VANES & HISTOGRAM BIN STACKS
    const vaneAngleU = Math.sin(t * 2.9) * 14;
    refs.vaneUpper.setAttribute('transform', 'translate(1374 532) rotate(' + vaneAngleU.toFixed(1) + ')');

    const vaneAngleL = currentStep >= 2 ? Math.sin(t * 3.3 + 1.1) * 14 : 0;
    refs.vaneLower.setAttribute('transform', 'translate(1374 680) rotate(' + vaneAngleL.toFixed(1) + ')');

    // Gentle mechanical settle bounce on top blocks as bars feed into bins
    const settle1U = Math.max(0, Math.sin(t * 2.4)) * -2.5;
    const settle2U = Math.max(0, Math.sin(t * 2.4 + 2.1)) * -2.5;
    const settle3U = Math.max(0, Math.sin(t * 2.4 + 4.2)) * -2.5;
    refs.bin1OrigTop.setAttribute('transform', 'translate(0 ' + settle1U.toFixed(2) + ')');
    refs.bin2OrigTop.setAttribute('transform', 'translate(0 ' + settle2U.toFixed(2) + ')');
    refs.bin3OrigTop.setAttribute('transform', 'translate(0 ' + settle3U.toFixed(2) + ')');

    // Shuffled bin stacks rise smoothly in Step 2 to the exact same heights as original stacks
    refs.binsShufWrap.setAttribute('opacity', s2Bins.toFixed(3));
    const rise1 = (1 - s2Bins) * 120;
    const rise2 = (1 - s2Bins) * 155;
    const rise3 = (1 - s2Bins) * 85;
    refs.bin1ShufStack.setAttribute('transform', 'translate(0 ' + rise1.toFixed(1) + ')');
    refs.bin2ShufStack.setAttribute('transform', 'translate(0 ' + rise2.toFixed(1) + ')');
    refs.bin3ShufStack.setAttribute('transform', 'translate(0 ' + rise3.toFixed(1) + ')');

    if (currentStep >= 2) {
      const settle1S = Math.max(0, Math.sin(t * 2.4 + 0.9)) * -2.5;
      const settle2S = Math.max(0, Math.sin(t * 2.4 + 3.0)) * -2.5;
      const settle3S = Math.max(0, Math.sin(t * 2.4 + 5.1)) * -2.5;
      refs.bin1ShufTop.setAttribute('transform', 'translate(0 ' + settle1S.toFixed(2) + ')');
      refs.bin2ShufTop.setAttribute('transform', 'translate(0 ' + settle2S.toFixed(2) + ')');
      refs.bin3ShufTop.setAttribute('transform', 'translate(0 ' + settle3S.toFixed(2) + ')');
    }

    // Equal-height level bars appear once stacks meet
    const levelOpacity = currentStep > 2 ? 1 : currentStep === 2 ? smoothstep(0.95, 1.45, stepElapsed) : 0;
    refs.levelBars.setAttribute('opacity', levelOpacity.toFixed(3));

    // 5. STEP 2 & STEP 3 LABELS AND ORDER-DIFFERENCE MARKERS
    refs.labelSame.setAttribute('opacity', levelOpacity.toFixed(3));
    refs.labelDiff.setAttribute('opacity', s3.toFixed(3));
    refs.orderMarkersWrap.setAttribute('opacity', s3.toFixed(3));

    if (s3 > 0.01) {
      for (let i = 0; i < refs.upperMarkers.length; i++) {
        const m = refs.upperMarkers[i];
        let x = ((m.baseOffset + scrollUpper) % LAYOUT_ORIG.totalLen) + 120;
        if (x > 1340) x -= LAYOUT_ORIG.totalLen;
        m.node.setAttribute('transform', 'translate(' + x.toFixed(1) + ' 496)');
      }
      for (let i = 0; i < refs.lowerMarkers.length; i++) {
        const m = refs.lowerMarkers[i];
        let x = ((m.baseOffset + scrollLower) % LAYOUT_SHUF.totalLen) + 340;
        if (x > 1340) x -= LAYOUT_SHUF.totalLen;
        m.node.setAttribute('transform', 'translate(' + x.toFixed(1) + ' 646)');
      }
    }
  }

  function dispose() {
    refs = null;
  }

  return {
    setup: setup,
    step: step,
    draw: draw,
    dispose: dispose
  };
})());

JSON
FILE: layout.json
{
  "p1": { "x": 108, "y": 248, "w": 538 },
  "p2": { "x": 674, "y": 248, "w": 606 },
  "p3": { "x": 1308, "y": 248, "w": 504 }
}
