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
<g id="why-order-blind-shift" transform="translate(0 30.2) scale(1 .965)">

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
</g>
</svg>
`;
