const ART = `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 236 1920 628" width="1920" height="628">
  <g transform="translate(0 30)">
  <!-- Full-width laboratory bench datum and single flat ground shadow -->
  <g id="autocorrelation-definition-bench">
    <ellipse cx="1454" cy="554" rx="164" ry="5" fill="var(--sk-pale-strong)"/>
    <rect x="0" y="550" width="1920" height="6" fill="var(--sk-pale-strong)"/>
    <line x1="0" y1="550" x2="1920" y2="550" stroke="var(--sk-blue-line)" stroke-width="3"/>
    <line x1="0" y1="556" x2="1920" y2="556" stroke="var(--sk-pale-border)" stroke-width="2"/>
    <line x1="64" y1="550" x2="64" y2="556" stroke="var(--sk-pale-border)" stroke-width="2"/>
    <line x1="1856" y1="550" x2="1856" y2="556" stroke="var(--sk-pale-border)" stroke-width="2"/>
    <circle cx="1888" cy="553" r="1.5" fill="var(--sk-blue-line)"/>
  </g>

  <!-- Left wall anchor column reaching slide edge x=0 -->
  <g id="autocorrelation-definition-wall-mount">
    <rect x="0" y="246" width="32" height="304" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="4" stroke-linejoin="round"/>
    <rect x="0" y="246" width="12" height="304" fill="var(--sk-pale)"/>
    <line x1="12" y1="250" x2="12" y2="546" stroke="var(--sk-pale-border)" stroke-width="2"/>
    <!-- Upper spine gusset bracket -->
    <polygon points="32,278 64,286 32,286" fill="var(--sk-pale)" stroke="var(--sk-blue-line)" stroke-width="2.5" stroke-linejoin="round"/>
    <polygon points="32,294 64,294 32,306" fill="var(--sk-pale)" stroke="var(--sk-blue-line)" stroke-width="2.5" stroke-linejoin="round"/>
    <!-- Lower guide rail gusset bracket -->
    <polygon points="32,516 74,544 32,544" fill="var(--sk-pale)" stroke="var(--sk-blue-line)" stroke-width="2.5" stroke-linejoin="round"/>
    <circle cx="44" cy="535" r="4" fill="var(--sk-card)" stroke="var(--sk-blue-line)" stroke-width="2"/>
    <!-- Mounting bolts -->
    <circle cx="22" cy="264" r="4" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2"/>
    <line x1="19.5" y1="264" x2="24.5" y2="264" stroke="var(--sk-navy)" stroke-width="1.5"/>
    <circle cx="22" cy="330" r="4" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2"/>
    <line x1="19.5" y1="330" x2="24.5" y2="330" stroke="var(--sk-navy)" stroke-width="1.5"/>
    <circle cx="22" cy="408" r="4" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2"/>
    <line x1="19.5" y1="408" x2="24.5" y2="408" stroke="var(--sk-navy)" stroke-width="1.5"/>
    <circle cx="22" cy="482" r="4" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2"/>
    <line x1="19.5" y1="482" x2="24.5" y2="482" stroke="var(--sk-navy)" stroke-width="1.5"/>
    <circle cx="22" cy="534" r="4" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2"/>
    <line x1="19.5" y1="534" x2="24.5" y2="534" stroke="var(--sk-navy)" stroke-width="1.5"/>
  </g>

  <!-- Dynamic vertical column alignment guides and overlap highlights (built in setup) -->
  <g id="autocorrelation-definition-col-guides"></g>

  <!-- Dynamic unpaired column markers (built in setup) -->
  <g id="autocorrelation-definition-unpaired-marks"></g>

  <!-- Fixed horizontal carriage guide rail and bumper stop -->
  <g id="autocorrelation-definition-rail">
    <rect x="32" y="544" width="1232" height="6" rx="2" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="3"/>
    <line x1="36" y1="547" x2="1248" y2="547" stroke="var(--sk-pale-border)" stroke-width="1.5"/>
    <!-- Right end-stop block (stops lag-3 carriage cleanly at x=1248) -->
    <rect x="1252" y="528" width="14" height="22" rx="3" fill="var(--sk-blue-deep)" stroke="var(--sk-navy)" stroke-width="3" stroke-linejoin="round"/>
    <rect x="1249" y="532" width="4" height="14" rx="1.5" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="2"/>
    <circle cx="1259" cy="534" r="2" fill="var(--sk-card)"/>
    <circle cx="1259" cy="544" r="2" fill="var(--sk-card)"/>
    <!-- Integer lag detent ticks populated from code -->
    <g id="autocorrelation-definition-lag-detents"></g>
  </g>

  <!-- Fixed vertical balance scale structure (rods, bridge, pedestal, gauge pillar, ticks) -->
  <g id="autocorrelation-definition-scale-base">
    <!-- Twin machined guide rods behind pan (top bridge bottom y=260 to pedestal top y=542) -->
    <rect x="1374" y="260" width="8" height="282" fill="var(--sk-pale)" stroke="var(--sk-blue-line)" stroke-width="2.5"/>
    <line x1="1377" y1="262" x2="1377" y2="540" stroke="var(--sk-card)" stroke-width="2"/>
    <rect x="1456" y="260" width="8" height="282" fill="var(--sk-pale)" stroke="var(--sk-blue-line)" stroke-width="2.5"/>
    <line x1="1459" y1="262" x2="1459" y2="540" stroke="var(--sk-card)" stroke-width="2"/>
    <!-- Top bridge crossbar (clears Pair average plate starting at x=1538) -->
    <rect x="1352" y="248" width="172" height="14" rx="5" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="4" stroke-linejoin="round"/>
    <line x1="1364" y1="255" x2="1512" y2="255" stroke="var(--sk-pale-border)" stroke-width="2"/>
    <circle cx="1364" cy="255" r="3" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2"/>
    <circle cx="1512" cy="255" r="3" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2"/>
    <rect x="1370" y="262" width="16" height="8" rx="2" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="2.5"/>
    <rect x="1452" y="262" width="16" height="8" rx="2" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="2.5"/>
    <!-- Heavy stepped pedestal base plate resting flush on bench -->
    <rect x="1326" y="542" width="256" height="10" rx="3" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="3.5" stroke-linejoin="round"/>
    <rect x="1340" y="538" width="228" height="4" rx="1" fill="var(--sk-pale)" stroke="var(--sk-blue-line)" stroke-width="2"/>
    <!-- Spring bottom anchor boss (top surface y=539) -->
    <rect x="1403" y="536" width="32" height="6" rx="2" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="2.5"/>
    <!-- Pedestal bolts -->
    <circle cx="1338" cy="547" r="2.5" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="1.5"/>
    <circle cx="1570" cy="547" r="2.5" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="1.5"/>
    <!-- Vertical calibrated gauge pillar -->
    <rect x="1548" y="304" width="8" height="238" rx="4" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="3"/>
    <rect x="1544" y="534" width="16" height="8" rx="2" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="2.5"/>
    <!-- Minor half-ticks (no labels: +0.5 and -0.5) -->
    <line x1="1556" y1="374" x2="1566" y2="374" stroke="var(--sk-pale-border)" stroke-width="2.5" stroke-linecap="round"/>
    <line x1="1556" y1="450" x2="1566" y2="450" stroke="var(--sk-pale-border)" stroke-width="2.5" stroke-linecap="round"/>
    <!-- Major ticks (+1, 0, -1) with 20 px air before labels at x=1594 -->
    <line x1="1556" y1="336" x2="1574" y2="336" stroke="var(--sk-navy)" stroke-width="4" stroke-linecap="round"/>
    <line x1="1556" y1="412" x2="1574" y2="412" stroke="var(--sk-navy)" stroke-width="4" stroke-linecap="round"/>
    <line x1="1556" y1="488" x2="1574" y2="488" stroke="var(--sk-navy)" stroke-width="4" stroke-linecap="round"/>
    <!-- Active indicator dots on pillar (colored by scene.js) -->
    <circle id="autocorrelation-definition-tick-plus1" cx="1552" cy="336" r="4.5" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2"/>
    <circle id="autocorrelation-definition-tick-zero" cx="1552" cy="412" r="4.5" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2"/>
    <circle id="autocorrelation-definition-tick-minus1" cx="1552" cy="488" r="4.5" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2"/>
    <!-- Gauge tick numbers (40 px house minimum) -->
    <text x="1594" y="350" font-family="inherit" font-weight="650" font-size="40" fill="var(--sk-navy)">+1</text>
    <text x="1594" y="426" font-family="inherit" font-weight="650" font-size="40" fill="var(--sk-navy)">0</text>
    <text x="1594" y="502" font-family="inherit" font-weight="650" font-size="40" fill="var(--sk-navy)">&#x2212;1</text>
  </g>

  <!-- Accordion coil spring (d updated per frame in draw: y=439+dy to y=539) -->
  <path id="autocorrelation-definition-scale-spring" d="M1419 439 L1441 451.5 L1397 476.5 L1441 501.5 L1397 526.5 L1419 539" fill="none" stroke="var(--sk-blue-line)" stroke-width="3.5" stroke-linecap="round" stroke-linejoin="round"/>

  <!-- Fixed upper comb spine and datum (zero line at y=290) -->
  <g id="autocorrelation-definition-fixed-beam">
    <rect x="32" y="286" width="1226" height="8" rx="3" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="4" stroke-linejoin="round"/>
    <line id="autocorrelation-definition-upper-zero" x1="54" y1="290" x2="1248" y2="290" stroke="var(--sk-blue-line)" stroke-width="2" stroke-dasharray="10 8"/>
    <!-- Left spine clamp collar -->
    <rect x="32" y="276" width="22" height="28" rx="4" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="3.5" stroke-linejoin="round"/>
    <circle cx="43" cy="283" r="2.5" fill="var(--sk-card)"/>
    <circle cx="43" cy="297" r="2.5" fill="var(--sk-card)"/>
    <!-- Right spine end cap -->
    <rect x="1250" y="276" width="16" height="28" rx="4" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="3.5" stroke-linejoin="round"/>
    <circle cx="1258" cy="283" r="2.5" fill="var(--sk-card)"/>
    <circle cx="1258" cy="297" r="2.5" fill="var(--sk-card)"/>
    <!-- Upper comb teeth +1, -1, +1, -1 populated in setup from code -->
    <g id="autocorrelation-definition-fixed-teeth"></g>
  </g>

  <!-- Movable lower comb carriage (rest position lag 0; translate(dx, 0) in draw) -->
  <g id="autocorrelation-definition-carriage" transform="translate(0 0)">
    <!-- Lower comb spine (zero line at y=468) -->
    <rect x="414" y="464" width="468" height="8" rx="3" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="4" stroke-linejoin="round"/>
    <line id="autocorrelation-definition-lower-zero" x1="422" y1="468" x2="874" y2="468" stroke="var(--sk-blue-line)" stroke-width="2" stroke-dasharray="10 8"/>
    <!-- Rigid end C-frame struts joining spine to chassis bed -->
    <rect x="408" y="458" width="11" height="72" rx="4" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="3.5" stroke-linejoin="round"/>
    <circle cx="413.5" cy="468" r="2.5" fill="var(--sk-card)"/>
    <circle cx="413.5" cy="522" r="2.5" fill="var(--sk-card)"/>
    <rect x="877" y="458" width="11" height="72" rx="4" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="3.5" stroke-linejoin="round"/>
    <circle cx="882.5" cy="468" r="2.5" fill="var(--sk-card)"/>
    <circle cx="882.5" cy="522" r="2.5" fill="var(--sk-card)"/>
    <!-- Small push/pull handle tab on right end -->
    <rect x="888" y="460" width="12" height="16" rx="5" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="3"/>
    <!-- Lower carriage chassis bed resting on flanged wheels -->
    <rect x="408" y="516" width="480" height="14" rx="4" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="4" stroke-linejoin="round"/>
    <line x1="424" y1="523" x2="872" y2="523" stroke="var(--sk-pale-border)" stroke-width="2"/>
    <circle cx="528" cy="523" r="2.5" fill="var(--sk-blue-line)"/>
    <circle cx="768" cy="523" r="2.5" fill="var(--sk-blue-line)"/>
    <!-- Integer lag pointer detent tab aligned under col 1 (x=468) -->
    <polygon id="autocorrelation-definition-detent-tab" points="462,530 474,530 468,541" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="2.5" stroke-linejoin="round"/>
    <!-- Three rotating flanged steel rollers (centered at cy=537, r=7, contact rail at y=544) -->
    <g id="autocorrelation-definition-wheel-1" transform="translate(450 537)">
      <circle r="7" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="3"/>
      <line x1="-5" y1="0" x2="5" y2="0" stroke="var(--sk-blue-line)" stroke-width="2"/>
      <line x1="0" y1="-5" x2="0" y2="5" stroke="var(--sk-blue-line)" stroke-width="2"/>
      <circle r="2" fill="var(--sk-navy)"/>
    </g>
    <g id="autocorrelation-definition-wheel-2" transform="translate(650 537)">
      <circle r="7" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="3"/>
      <line x1="-5" y1="0" x2="5" y2="0" stroke="var(--sk-blue-line)" stroke-width="2"/>
      <line x1="0" y1="-5" x2="0" y2="5" stroke="var(--sk-blue-line)" stroke-width="2"/>
      <circle r="2" fill="var(--sk-navy)"/>
    </g>
    <g id="autocorrelation-definition-wheel-3" transform="translate(850 537)">
      <circle r="7" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="3"/>
      <line x1="-5" y1="0" x2="5" y2="0" stroke="var(--sk-blue-line)" stroke-width="2"/>
      <line x1="0" y1="-5" x2="0" y2="5" stroke="var(--sk-blue-line)" stroke-width="2"/>
      <circle r="2" fill="var(--sk-navy)"/>
    </g>
    <!-- Lower comb teeth +1, -1, +1, -1 populated in setup from code -->
    <g id="autocorrelation-definition-shifted-teeth"></g>
  </g>

  <!-- Product lane conveyor trough, downward roll-out chute, idle rollers, stanchion -->
  <g id="autocorrelation-definition-conveyor">
    <!-- Subtle back guard wall behind sloped chute only (clears all teeth x<=1231) -->
    <path d="M1234 392 L1318 406 L1318 424 L1234 412 Z" fill="var(--sk-pale)" stroke="var(--sk-pale-border)" stroke-width="2" stroke-linejoin="round"/>
    <!-- Support stanchion leg beneath chute apron down to guide rail -->
    <rect x="1272" y="421" width="12" height="129" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="3" stroke-linejoin="round"/>
    <polygon points="1264,550 1272,534 1272,550" fill="var(--sk-pale)" stroke="var(--sk-blue-line)" stroke-width="2" stroke-linejoin="round"/>
    <polygon points="1292,550 1284,534 1284,550" fill="var(--sk-pale)" stroke="var(--sk-blue-line)" stroke-width="2" stroke-linejoin="round"/>
    <circle cx="1278" cy="436" r="2.5" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="1.5"/>
    <circle cx="1278" cy="542" r="2.5" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="1.5"/>
    <!-- Horizontal track bar (top y=406) curving smoothly down to chute lip (1320, 418) -->
    <path d="M420 406 L1234 406 L1320 418 L1320 424 L1234 411 L420 411 Z" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="3" stroke-linejoin="round"/>
    <rect x="416" y="403" width="6" height="11" rx="2" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="2.5"/>
    <!-- Four rotating idle rollers under sloped chute apron -->
    <g id="autocorrelation-definition-chute-roller-1" transform="translate(1246 413)">
      <circle r="4" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2"/>
      <line x1="-2.5" y1="0" x2="2.5" y2="0" stroke="var(--sk-blue-line)" stroke-width="1.5"/>
      <circle r="1.2" fill="var(--sk-navy)"/>
    </g>
    <g id="autocorrelation-definition-chute-roller-2" transform="translate(1268 416.2)">
      <circle r="4" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2"/>
      <line x1="-2.5" y1="0" x2="2.5" y2="0" stroke="var(--sk-blue-line)" stroke-width="1.5"/>
      <circle r="1.2" fill="var(--sk-navy)"/>
    </g>
    <g id="autocorrelation-definition-chute-roller-3" transform="translate(1290 419.4)">
      <circle r="4" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2"/>
      <line x1="-2.5" y1="0" x2="2.5" y2="0" stroke="var(--sk-blue-line)" stroke-width="1.5"/>
      <circle r="1.2" fill="var(--sk-navy)"/>
    </g>
    <g id="autocorrelation-definition-chute-roller-4" transform="translate(1312 422.6)">
      <circle r="4" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2"/>
      <line x1="-2.5" y1="0" x2="2.5" y2="0" stroke="var(--sk-blue-line)" stroke-width="1.5"/>
      <circle r="1.2" fill="var(--sk-navy)"/>
    </g>
  </g>

  <!-- Dynamic press dies that close on overlapping pairs (built in setup) -->
  <g id="autocorrelation-definition-press-jaws"></g>

  <!-- Dynamic product tiles pressed in the lane and rolling into the pan (built in setup) -->
  <g id="autocorrelation-definition-rolling-tiles"></g>

  <!-- Moving vertical balance scale pan and pointer (rest pointer_y=412; translate(0, dy) in draw) -->
  <g id="autocorrelation-definition-scale-assembly" transform="translate(0 0)">
    <!-- Linear bearing collar sleeves sliding along twin guide rods -->
    <rect x="1370" y="408" width="16" height="28" rx="3" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="3"/>
    <circle cx="1378" cy="414" r="2" fill="var(--sk-card)"/>
    <circle cx="1378" cy="430" r="2" fill="var(--sk-card)"/>
    <rect x="1452" y="408" width="16" height="28" rx="3" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="3"/>
    <circle cx="1460" cy="414" r="2" fill="var(--sk-card)"/>
    <circle cx="1460" cy="430" r="2" fill="var(--sk-card)"/>
    <!-- Pan back catch wall (sits behind landed tiles) -->
    <g id="autocorrelation-definition-pan-back">
      <rect x="1330" y="388" width="180" height="48" rx="6" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="4" stroke-linejoin="round"/>
      <line x1="1338" y1="398" x2="1502" y2="398" stroke="var(--sk-pale-border)" stroke-width="2"/>
      <!-- Right side catch lip -->
      <rect x="1502" y="388" width="8" height="48" rx="2" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="3"/>
    </g>
    <!-- Landed product tiles inside pan (ride with scale; built in setup) -->
    <g id="autocorrelation-definition-pan-tiles"></g>
    <!-- Pan cutaway front rim and cradle underside (sits in front of landed tiles) -->
    <g id="autocorrelation-definition-pan-front">
      <path d="M1328 424 L1338 424 L1342 428 L1498 428 L1502 414 L1512 414 L1512 436 L1328 436 Z" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="4" stroke-linejoin="round"/>
      <rect x="1340" y="434" width="158" height="6" rx="2" fill="var(--sk-blue-deep)" stroke="var(--sk-navy)" stroke-width="2.5"/>
      <rect x="1403" y="434" width="32" height="6" rx="2" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="2.5"/>
      <circle cx="1338" cy="431" r="2.2" fill="var(--sk-navy)"/>
      <circle cx="1502" cy="431" r="2.2" fill="var(--sk-navy)"/>
    </g>
    <!-- Horizontal pointer bar and needle pointing to gauge pillar x=1548 -->
    <rect id="autocorrelation-definition-pointer-arm" x="1510" y="409" width="24" height="6" rx="2" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="2.5"/>
    <circle cx="1514" cy="412" r="3" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2"/>
    <polygon id="autocorrelation-definition-pointer-head" points="1531,401 1546,412 1531,423" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="3" stroke-linejoin="round"/>
  </g>

  <!-- Crisp white label plates for allowed labels ONLY -->
  <g id="autocorrelation-definition-label-fixed">
    <rect x="108" y="262" width="290" height="56" rx="12" fill="var(--sk-card)" stroke="var(--sk-pale-border)" stroke-width="2.5"/>
    <text x="253" y="304" text-anchor="middle" font-family="inherit" font-weight="650" font-size="40" fill="var(--sk-navy)">Fixed trace</text>
  </g>

  <g id="autocorrelation-definition-label-shifted">
    <rect x="108" y="440" width="290" height="56" rx="12" fill="var(--sk-card)" stroke="var(--sk-pale-border)" stroke-width="2.5"/>
    <text x="253" y="482" text-anchor="middle" font-family="inherit" font-weight="650" font-size="40" fill="var(--sk-navy)">Shifted copy</text>
  </g>

  <g id="autocorrelation-definition-label-average">
    <rect x="1538" y="240" width="274" height="52" rx="12" fill="var(--sk-card)" stroke="var(--sk-pale-border)" stroke-width="2.5"/>
    <text x="1675" y="280" text-anchor="middle" font-family="inherit" font-weight="650" font-size="40" fill="var(--sk-navy)">Pair average</text>
  </g>

  <!-- Large calculated result directly beside the scale gauge (shown as en-dash until calculated) -->
  <text id="autocorrelation-definition-result" x="1742" y="440" text-anchor="middle" font-family="inherit" font-weight="650" font-size="80" fill="var(--sk-navy)">&#x2013;</text>
  </g>
</svg>`;
