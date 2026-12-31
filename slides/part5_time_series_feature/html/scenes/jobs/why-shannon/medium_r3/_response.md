JavaScript
FILE: scene.svg.js
const ART = `<svg id="why-shannon-svg" viewBox="0 236 1920 628" width="1920" height="628" xmlns="http://www.w3.org/2000/svg">
  <defs>
    <clipPath id="why-shannon-strip-clip">
      <rect x="128" y="606" width="446" height="100" rx="6"/>
    </clipPath>
    <clipPath id="why-shannon-bus-clip">
      <rect x="650" y="236" width="1270" height="628"/>
    </clipPath>
    <g id="why-shannon-bolt">
      <circle cx="0" cy="0" r="3.2" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="1.8"/>
      <line x1="-1.8" y1="-1.8" x2="1.8" y2="1.8" stroke="var(--sk-navy)" stroke-width="1.4" stroke-linecap="round"/>
    </g>
    <g id="why-shannon-cell-std">
      <rect x="0" y="0" width="22" height="34" rx="3" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="2.2"/>
      <rect x="13" y="1" width="8" height="32" rx="1.5" fill="var(--sk-pale-strong)"/>
      <rect x="4" y="-5" width="5" height="5" rx="1" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="1.8"/>
      <rect x="13" y="-5" width="5" height="5" rx="1" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="1.8"/>
      <line x1="4" y1="11" x2="18" y2="11" stroke="var(--sk-pale-border)" stroke-width="1.8" stroke-linecap="round"/>
      <line x1="4" y1="23" x2="18" y2="23" stroke="var(--sk-pale-border)" stroke-width="1.8" stroke-linecap="round"/>
    </g>
  </defs>

  <!-- 1. Workshop floor and ground shadows -->
  <g id="why-shannon-workshop-bg">
    <line x1="72" y1="844" x2="1920" y2="844" stroke="var(--sk-pale-border)" stroke-width="3" stroke-linecap="round"/>
    <line x1="120" y1="854" x2="590" y2="854" stroke="var(--sk-pale-strong)" stroke-width="3" stroke-linecap="round"/>
    <line x1="1605" y1="854" x2="1880" y2="854" stroke="var(--sk-pale-strong)" stroke-width="3" stroke-linecap="round"/>
    <ellipse cx="352" cy="844" rx="236" ry="8" fill="var(--sk-pale-strong)"/>
    <ellipse cx="718" cy="844" rx="52" ry="7" fill="var(--sk-pale-strong)"/>
    <ellipse cx="1700" cy="844" rx="68" ry="8" fill="var(--sk-pale-strong)"/>
    <ellipse cx="1822" cy="844" rx="56" ry="7" fill="var(--sk-pale-strong)"/>
  </g>

  <!-- 2. Rear/far hydraulic lift posts and cross-beams -->
  <g id="why-shannon-lift-rear">
    <!-- Far front post -->
    <rect x="728" y="438" width="24" height="398" rx="3" fill="var(--sk-pale-strong)" stroke="var(--sk-blue-line)" stroke-width="3"/>
    <rect x="720" y="828" width="40" height="14" rx="3" fill="var(--sk-pale-strong)" stroke="var(--sk-blue-line)" stroke-width="2.5"/>
    <line x1="740" y1="456" x2="740" y2="820" stroke="var(--sk-pale-border)" stroke-width="2" stroke-dasharray="10 12"/>
    <!-- Far rear post -->
    <rect x="1828" y="438" width="24" height="398" rx="3" fill="var(--sk-pale-strong)" stroke="var(--sk-blue-line)" stroke-width="3"/>
    <rect x="1820" y="828" width="40" height="14" rx="3" fill="var(--sk-pale-strong)" stroke="var(--sk-blue-line)" stroke-width="2.5"/>
    <line x1="1840" y1="456" x2="1840" y2="820" stroke="var(--sk-pale-border)" stroke-width="2" stroke-dasharray="10 12"/>
    <!-- Overhead hydraulic sync beam tucked along chassis -->
    <rect x="728" y="440" width="1124" height="12" fill="var(--sk-pale-strong)" stroke="var(--sk-blue-line)" stroke-width="2.5"/>
  </g>

  <!-- 3. Electric bus upper body (cut off cleanly at x=1920) -->
  <g id="why-shannon-bus-body" clip-path="url(#why-shannon-bus-clip)">
    <!-- Roof HVAC / battery thermal pod -->
    <path d="M970 268 L992 250 L1320 250 L1342 268 Z" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="4" stroke-linejoin="round"/>
    <line x1="1030" y1="259" x2="1115" y2="259" stroke="var(--sk-blue-line)" stroke-width="2.5" stroke-linecap="round"/>
    <line x1="1145" y1="259" x2="1230" y2="259" stroke="var(--sk-blue-line)" stroke-width="2.5" stroke-linecap="round"/>
    <line x1="1260" y1="259" x2="1305" y2="259" stroke="var(--sk-blue-line)" stroke-width="2.5" stroke-linecap="round"/>
    <!-- Rear roof pod -->
    <path d="M1410 268 L1426 254 L1560 254 L1574 268 Z" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="3.5" stroke-linejoin="round"/>

    <!-- Main bus body shell -->
    <path d="M686 268 L1930 268 L1930 426 L670 426 C663 426 660 420 661 412 L670 304 C672 280 677 268 686 268 Z" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="4.5" stroke-linejoin="round"/>
    <!-- Lower side body band -->
    <path d="M663 386 L1930 386 L1930 426 L670 426 C663 426 660 420 661 412 Z" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="3.5" stroke-linejoin="round"/>
    <!-- Blue livery stripe -->
    <rect x="665" y="374" width="1265" height="12" fill="var(--sk-blue-mid)"/>

    <!-- Front windshield -->
    <path d="M676 286 L734 286 L734 366 L667 366 L672 302 C673 292 674 286 676 286 Z" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="3.5" stroke-linejoin="round"/>
    <!-- Windshield wiper -->
    <line x1="670" y1="362" x2="704" y2="334" stroke="var(--sk-navy)" stroke-width="2.8" stroke-linecap="round"/>
    <circle cx="670" cy="362" r="3.5" fill="var(--sk-navy)"/>

    <!-- Front door with twin glass panels -->
    <rect x="752" y="286" width="84" height="134" rx="4" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="3"/>
    <rect x="760" y="294" width="30" height="72" rx="3" fill="var(--sk-card)" stroke="var(--sk-blue-line)" stroke-width="2.5"/>
    <rect x="798" y="294" width="30" height="72" rx="3" fill="var(--sk-card)" stroke="var(--sk-blue-line)" stroke-width="2.5"/>
    <line x1="794" y1="288" x2="794" y2="418" stroke="var(--sk-navy)" stroke-width="2.5"/>

    <!-- Passenger side windows -->
    <g id="why-shannon-bus-windows">
      <rect x="854" y="288" width="152" height="76" rx="6" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="3.5"/>
      <rect x="1024" y="288" width="152" height="76" rx="6" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="3.5"/>
      <rect x="1194" y="288" width="152" height="76" rx="6" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="3.5"/>
      <rect x="1364" y="288" width="152" height="76" rx="6" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="3.5"/>
      <rect x="1534" y="288" width="152" height="76" rx="6" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="3.5"/>
      <rect x="1704" y="288" width="152" height="76" rx="6" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="3.5"/>
      <rect x="1874" y="288" width="56" height="76" rx="6" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="3.5"/>
      <!-- Interior seat silhouettes inside windows -->
      <path d="M882 362 L882 338 L898 338 L902 362 M942 362 L942 338 L958 338 L962 362 M1052 362 L1052 338 L1068 338 L1072 362 M1112 362 L1112 338 L1128 338 L1132 362 M1222 362 L1222 338 L1238 338 L1242 362 M1282 362 L1282 338 L1298 338 L1302 362 M1392 362 L1392 338 L1408 338 L1412 362 M1452 362 L1452 338 L1468 338 L1472 362 M1562 362 L1562 338 L1578 338 L1582 362 M1622 362 L1622 338 L1638 338 L1642 362 M1732 362 L1732 338 L1748 338 L1752 362 M1792 362 L1792 338 L1808 338 L1812 362" fill="var(--sk-pale)" stroke="var(--sk-pale-border)" stroke-width="2" stroke-linejoin="round"/>
      <!-- Window transom bars -->
      <line x1="856" y1="312" x2="1004" y2="312" stroke="var(--sk-pale-border)" stroke-width="2"/>
      <line x1="1026" y1="312" x2="1174" y2="312" stroke="var(--sk-pale-border)" stroke-width="2"/>
      <line x1="1196" y1="312" x2="1344" y2="312" stroke="var(--sk-pale-border)" stroke-width="2"/>
      <line x1="1366" y1="312" x2="1514" y2="312" stroke="var(--sk-pale-border)" stroke-width="2"/>
      <line x1="1536" y1="312" x2="1684" y2="312" stroke="var(--sk-pale-border)" stroke-width="2"/>
      <line x1="1706" y1="312" x2="1854" y2="312" stroke="var(--sk-pale-border)" stroke-width="2"/>
    </g>

    <!-- Side mirror & headlight -->
    <path d="M674 306 L654 306 L654 334 L668 334" fill="none" stroke="var(--sk-navy)" stroke-width="3" stroke-linecap="round" stroke-linejoin="round"/>
    <rect x="648" y="308" width="12" height="26" rx="4" fill="var(--sk-blue-deep)" stroke="var(--sk-navy)" stroke-width="2.5"/>
    <rect x="662" y="394" width="22" height="16" rx="4" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2.5"/>
    <rect x="662" y="414" width="18" height="8" rx="2" fill="var(--sk-blue-deep)"/>

    <!-- Panel seams & access latches -->
    <line x1="1015" y1="386" x2="1015" y2="424" stroke="var(--sk-blue-line)" stroke-width="2"/>
    <line x1="1355" y1="386" x2="1355" y2="424" stroke="var(--sk-blue-line)" stroke-width="2"/>
    <line x1="1695" y1="386" x2="1695" y2="424" stroke="var(--sk-blue-line)" stroke-width="2"/>
    <rect x="1162" y="398" width="26" height="8" rx="3" fill="var(--sk-pale)" stroke="var(--sk-blue-line)" stroke-width="2"/>
    <rect x="1502" y="398" width="26" height="8" rx="3" fill="var(--sk-pale)" stroke="var(--sk-blue-line)" stroke-width="2"/>
  </g>

  <!-- 4. Bus chassis rail, wheels, and suspension -->
  <g id="why-shannon-bus-chassis">
    <!-- Heavy dark chassis rail -->
    <rect x="676" y="426" width="1244" height="18" fill="var(--sk-blue-deep)" stroke="var(--sk-navy)" stroke-width="3.5"/>
    <!-- Front wheel & wheel well (lifted off floor) -->
    <path d="M778 426 A56 56 0 0 1 890 426 Z" fill="var(--sk-navy)"/>
    <circle cx="834" cy="434" r="46" fill="var(--sk-navy)"/>
    <circle cx="834" cy="434" r="34" fill="var(--sk-blue-deep)" stroke="var(--sk-pale-border)" stroke-width="2.5"/>
    <circle cx="834" cy="434" r="22" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="3"/>
    <circle cx="834" cy="434" r="8" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="2.5"/>
    <circle cx="834" cy="419" r="2.5" fill="var(--sk-navy)"/>
    <circle cx="849" cy="434" r="2.5" fill="var(--sk-navy)"/>
    <circle cx="834" cy="449" r="2.5" fill="var(--sk-navy)"/>
    <circle cx="819" cy="434" r="2.5" fill="var(--sk-navy)"/>

    <!-- Rear wheel partially visible at far right -->
    <path d="M1856 426 A56 56 0 0 1 1920 400 L1920 426 Z" fill="var(--sk-navy)"/>
    <circle cx="1912" cy="434" r="46" fill="var(--sk-navy)"/>
    <circle cx="1912" cy="434" r="22" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="3"/>
    <circle cx="1912" cy="434" r="8" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="2.5"/>
  </g>

  <!-- 5. Open battery trays with rows of cells, terminals, bus bars -->
  <g id="why-shannon-battery-trays">
    <!-- Tray 1 (Left-center, holds the monitored orange-accented cell) -->
    <rect x="898" y="444" width="248" height="48" rx="6" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="3.5"/>
    <rect x="902" y="482" width="240" height="8" rx="2" fill="var(--sk-blue-band)"/>
    <!-- Hinged tray door folded slightly down-left -->
    <path d="M898 444 L890 488 L898 492 Z" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="2.5" stroke-linejoin="round"/>
    <!-- Tray 2 (Center) -->
    <rect x="1166" y="444" width="248" height="48" rx="6" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="3.5"/>
    <rect x="1170" y="482" width="240" height="8" rx="2" fill="var(--sk-blue-band)"/>
    <!-- Tray 3 (Right, above mechanic) -->
    <rect x="1434" y="444" width="268" height="52" rx="6" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="3.5"/>
    <rect x="1438" y="486" width="260" height="8" rx="2" fill="var(--sk-blue-band)"/>
    <!-- Tray latches and mounting brackets -->
    <rect x="920" y="438" width="14" height="8" rx="2" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="2"/>
    <rect x="1112" y="438" width="14" height="8" rx="2" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="2"/>
    <rect x="1188" y="438" width="14" height="8" rx="2" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="2"/>
    <rect x="1380" y="438" width="14" height="8" rx="2" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="2"/>
    <rect x="1456" y="438" width="14" height="8" rx="2" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="2"/>
    <rect x="1668" y="438" width="14" height="8" rx="2" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="2"/>
  </g>

  <!-- 6. Battery cells, bus bars, and hero monitored cell -->
  <g id="why-shannon-battery-cells">
    <!-- Tray 1 cells (x=908 to 1138): first cell is the monitored hero cell in orange -->
    <g id="why-shannon-hero-cell" transform="translate(908 450)">
      <rect x="0" y="0" width="24" height="34" rx="3" fill="var(--sk-accent-soft)" stroke="var(--sk-accent)" stroke-width="3"/>
      <rect x="14" y="2" width="8" height="30" rx="1.5" fill="var(--sk-accent)" opacity="0.22"/>
      <rect x="4" y="-5" width="5" height="5" rx="1" fill="var(--sk-accent)" stroke="var(--sk-navy)" stroke-width="1.8"/>
      <rect x="15" y="-5" width="5" height="5" rx="1" fill="var(--sk-accent)" stroke="var(--sk-navy)" stroke-width="1.8"/>
      <line x1="4" y1="12" x2="20" y2="12" stroke="var(--sk-accent)" stroke-width="2" stroke-linecap="round"/>
      <line x1="4" y1="22" x2="20" y2="22" stroke="var(--sk-accent)" stroke-width="2" stroke-linecap="round"/>
    </g>
    <use href="#why-shannon-cell-std" x="938" y="450"/>
    <use href="#why-shannon-cell-std" x="966" y="450"/>
    <use href="#why-shannon-cell-std" x="994" y="450"/>
    <use href="#why-shannon-cell-std" x="1022" y="450"/>
    <use href="#why-shannon-cell-std" x="1050" y="450"/>
    <use href="#why-shannon-cell-std" x="1078" y="450"/>
    <use href="#why-shannon-cell-std" x="1106" y="450"/>
    <!-- Bus bar connecting Tray 1 terminals -->
    <rect x="910" y="444" width="222" height="5" rx="2" fill="var(--sk-blue-line)" stroke="var(--sk-navy)" stroke-width="1.6"/>

    <!-- Tray 2 cells -->
    <use href="#why-shannon-cell-std" x="1176" y="450"/>
    <use href="#why-shannon-cell-std" x="1204" y="450"/>
    <use href="#why-shannon-cell-std" x="1232" y="450"/>
    <use href="#why-shannon-cell-std" x="1260" y="450"/>
    <use href="#why-shannon-cell-std" x="1288" y="450"/>
    <use href="#why-shannon-cell-std" x="1316" y="450"/>
    <use href="#why-shannon-cell-std" x="1344" y="450"/>
    <use href="#why-shannon-cell-std" x="1372" y="450"/>
    <rect x="1178" y="444" width="220" height="5" rx="2" fill="var(--sk-blue-line)" stroke="var(--sk-navy)" stroke-width="1.6"/>

    <!-- Tray 3 cells -->
    <use href="#why-shannon-cell-std" x="1444" y="452"/>
    <use href="#why-shannon-cell-std" x="1472" y="452"/>
    <use href="#why-shannon-cell-std" x="1500" y="452"/>
    <use href="#why-shannon-cell-std" x="1528" y="452"/>
    <use href="#why-shannon-cell-std" x="1556" y="452"/>
    <use href="#why-shannon-cell-std" x="1584" y="452"/>
    <use href="#why-shannon-cell-std" x="1612" y="452"/>
    <use href="#why-shannon-cell-std" x="1640" y="452"/>
    <use href="#why-shannon-cell-std" x="1668" y="452"/>
    <rect x="1446" y="446" width="248" height="5" rx="2" fill="var(--sk-blue-line)" stroke="var(--sk-navy)" stroke-width="1.6"/>
  </g>

  <!-- 7. Coolant hoses and manifold running between battery trays -->
  <g id="why-shannon-coolant-hoses">
    <!-- Inter-tray coolant hose loops -->
    <path d="M1146 462 C1152 462 1152 474 1156 474 C1160 474 1160 462 1166 462" fill="none" stroke="var(--sk-navy)" stroke-width="8" stroke-linecap="round"/>
    <path d="M1146 462 C1152 462 1152 474 1156 474 C1160 474 1160 462 1166 462" fill="none" stroke="var(--sk-blue-mid)" stroke-width="4" stroke-linecap="round"/>
    <path d="M1414 462 C1420 462 1420 474 1424 474 C1428 474 1428 462 1434 462" fill="none" stroke="var(--sk-navy)" stroke-width="8" stroke-linecap="round"/>
    <path d="M1414 462 C1420 462 1420 474 1424 474 C1428 474 1428 462 1434 462" fill="none" stroke="var(--sk-blue-mid)" stroke-width="4" stroke-linecap="round"/>
    <!-- Main coolant return manifold pipe along tray tops -->
    <path d="M892 436 L1748 436 C1762 436 1766 444 1766 456 L1766 478 C1766 486 1758 490 1746 490 L1702 490" fill="none" stroke="var(--sk-navy)" stroke-width="8.5" stroke-linecap="round" stroke-linejoin="round"/>
    <path d="M892 436 L1748 436 C1762 436 1766 444 1766 456 L1766 478 C1766 486 1758 490 1746 490 L1702 490" fill="none" stroke="var(--sk-pale-strong)" stroke-width="4.2" stroke-linecap="round" stroke-linejoin="round"/>
    <path id="why-shannon-coolant-flow" d="M892 436 L1748 436 C1762 436 1766 444 1766 456 L1766 478 C1766 486 1758 490 1746 490 L1702 490" fill="none" stroke="var(--sk-blue-mid)" stroke-width="3.6" stroke-dasharray="14 18" stroke-linecap="round"/>
    <!-- Hose clamps -->
    <rect x="1142" y="456" width="5" height="12" rx="1.5" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="1.8"/>
    <rect x="1410" y="456" width="5" height="12" rx="1.5" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="1.8"/>
    <rect x="1712" y="484" width="6" height="12" rx="1.5" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="1.8"/>
  </g>

  <!-- 8. Near-side hydraulic lifting posts (front and rear) -->
  <g id="why-shannon-lift-front">
    <!-- Front near post -->
    <rect x="688" y="438" width="32" height="402" rx="4" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="4"/>
    <rect x="706" y="440" width="12" height="398" fill="var(--sk-pale-strong)"/>
    <!-- Lift carriage & rubber contact pad -->
    <rect x="680" y="438" width="48" height="24" rx="4" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="3.5"/>
    <rect x="686" y="426" width="36" height="12" rx="2" fill="var(--sk-navy)"/>
    <!-- Hydraulic control box on front post -->
    <rect x="676" y="592" width="38" height="58" rx="6" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="3"/>
    <circle cx="695" cy="610" r="9" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="2.2"/>
    <line x1="695" y1="610" x2="700" y2="605" stroke="var(--sk-navy)" stroke-width="2" stroke-linecap="round"/>
    <rect x="686" y="628" width="18" height="12" rx="3" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="2"/>
    <!-- Front base plate & bolts -->
    <rect x="674" y="828" width="60" height="16" rx="4" fill="var(--sk-blue-deep)" stroke="var(--sk-navy)" stroke-width="3.5"/>
    <use href="#why-shannon-bolt" x="684" y="836"/>
    <use href="#why-shannon-bolt" x="724" y="836"/>
    <use href="#why-shannon-bolt" x="704" y="450"/>

    <!-- Rear near post -->
    <rect x="1786" y="438" width="32" height="402" rx="4" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="4"/>
    <rect x="1804" y="440" width="12" height="398" fill="var(--sk-pale-strong)"/>
    <rect x="1778" y="438" width="48" height="24" rx="4" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="3.5"/>
    <rect x="1784" y="426" width="36" height="12" rx="2" fill="var(--sk-navy)"/>
    <rect x="1772" y="828" width="60" height="16" rx="4" fill="var(--sk-blue-deep)" stroke="var(--sk-navy)" stroke-width="3.5"/>
    <use href="#why-shannon-bolt" x="1782" y="836"/>
    <use href="#why-shannon-bolt" x="1822" y="836"/>
    <use href="#why-shannon-bolt" x="1802" y="450"/>
  </g>

  <!-- 9. Test cable connecting monitored cell to test trolley -->
  <g id="why-shannon-cable">
    <!-- Orange probe clamp on the hero cell -->
    <rect x="914" y="484" width="12" height="14" rx="3" fill="var(--sk-accent)" stroke="var(--sk-navy)" stroke-width="2.5"/>
    <!-- Main cable path (routed cleanly above p2 and left of front post) -->
    <path d="M920 496 L920 499 C920 502 912 502 900 502 L724 502 C700 502 666 506 666 534 L666 640 C666 668 644 676 616 676 L596 676" fill="none" stroke="var(--sk-navy)" stroke-width="8" stroke-linecap="round" stroke-linejoin="round"/>
    <path id="why-shannon-cable-core" d="M920 496 L920 499 C920 502 912 502 900 502 L724 502 C700 502 666 506 666 534 L666 640 C666 668 644 676 616 676 L596 676" fill="none" stroke="var(--sk-accent)" stroke-width="4" stroke-linecap="round" stroke-linejoin="round"/>
    <!-- Animated sample pulses traveling along cable -->
    <path id="why-shannon-cable-pulses" d="M920 496 L920 499 C920 502 912 502 900 502 L724 502 C700 502 666 506 666 534 L666 640 C666 668 644 676 616 676 L596 676" fill="none" stroke="var(--sk-card)" stroke-width="2.8" stroke-dasharray="6 36" stroke-linecap="round"/>
    <!-- Cable strain-relief boot on trolley -->
    <rect x="590" y="668" width="14" height="16" rx="3" fill="var(--sk-blue-deep)" stroke="var(--sk-navy)" stroke-width="2.5"/>
  </g>

  <!-- 10. Mechanic's swaying workshop inspection lamp (pivots at 1614, 496) -->
  <g id="why-shannon-lamp" transform="translate(1614 496)">
    <!-- Mounting hook -->
    <path d="M-5 0 C-5 -8 6 -8 6 0 L2 14" fill="none" stroke="var(--sk-navy)" stroke-width="3" stroke-linecap="round"/>
    <!-- Lamp cord -->
    <line x1="0" y1="12" x2="0" y2="38" stroke="var(--sk-navy)" stroke-width="3" stroke-linecap="round"/>
    <!-- Soft flat light cone (no blur/gradient) -->
    <polygon points="-12,68 12,68 28,118 -28,118" fill="var(--sk-accent-soft)" opacity="0.65"/>
    <!-- Lamp handle & switch -->
    <rect x="-7" y="36" width="14" height="22" rx="4" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="2.8"/>
    <rect x="-3" y="42" width="6" height="8" rx="1.5" fill="var(--sk-pale)"/>
    <!-- Bulb & protective wire cage -->
    <path d="M-12 58 L12 58 L15 80 C15 88 8 92 0 92 C-8 92 -15 88 -15 80 Z" fill="var(--sk-accent-soft)" stroke="var(--sk-navy)" stroke-width="2.8" stroke-linejoin="round"/>
    <ellipse cx="0" cy="73" rx="6" ry="9" fill="var(--sk-card)" stroke="var(--sk-accent)" stroke-width="2"/>
    <line x1="-13" y1="70" x2="13" y2="70" stroke="var(--sk-navy)" stroke-width="2"/>
    <line x1="-12" y1="81" x2="12" y2="81" stroke="var(--sk-navy)" stroke-width="2"/>
    <line x1="0" y1="58" x2="0" y2="92" stroke="var(--sk-navy)" stroke-width="2"/>
  </g>

  <!-- 11. Mechanic standing under the lifted bus, inspecting open battery bay -->
  <g id="why-shannon-mechanic">
    <!-- Static lower legs and boots planted on workshop floor (y=842) -->
    <g id="why-shannon-mech-legs">
      <!-- Back leg (left) -->
      <path d="M1672 722 L1662 820 L1690 822 L1696 730 Z" fill="var(--sk-blue-deep)" stroke="var(--sk-navy)" stroke-width="3.8" stroke-linejoin="round"/>
      <!-- Front leg (right) -->
      <path d="M1696 720 L1710 820 L1740 818 L1726 720 Z" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="3.8" stroke-linejoin="round"/>
      <!-- Knee patch detail -->
      <rect x="1705" y="760" width="22" height="22" rx="4" fill="var(--sk-blue-deep)" stroke="var(--sk-navy)" stroke-width="2"/>
      <!-- Left work boot -->
      <path d="M1660 818 L1692 818 L1694 836 C1694 840 1688 842 1680 842 L1646 842 C1642 842 1642 835 1648 832 L1660 826 Z" fill="var(--sk-navy)" stroke="var(--sk-navy)" stroke-width="2.5" stroke-linejoin="round"/>
      <line x1="1646" y1="839" x2="1692" y2="839" stroke="var(--sk-pale-border)" stroke-width="2.2" stroke-linecap="round"/>
      <!-- Right work boot -->
      <path d="M1708 818 L1742 816 L1746 836 C1746 840 1740 842 1732 842 L1700 842 C1694 842 1694 835 1700 831 Z" fill="var(--sk-navy)" stroke="var(--sk-navy)" stroke-width="2.5" stroke-linejoin="round"/>
      <line x1="1698" y1="839" x2="1744" y2="839" stroke="var(--sk-pale-border)" stroke-width="2.2" stroke-linecap="round"/>
    </g>

    <!-- Upper body (subtle breathing motion) -->
    <g id="why-shannon-mech-torso">
      <!-- Raised left arm reaching toward open battery tray -->
      <path d="M1678 638 L1646 588 L1658 552 L1674 556 L1668 586 L1692 626 Z" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="3.8" stroke-linejoin="round"/>
      <!-- Rolled sleeve cuff -->
      <path d="M1650 582 L1672 588" stroke="var(--sk-navy)" stroke-width="3" stroke-linecap="round"/>
      <!-- Left hand & inspection mirror/probe -->
      <circle cx="1666" cy="548" r="9" fill="var(--sk-accent-soft)" stroke="var(--sk-navy)" stroke-width="2.8"/>
      <line x1="1664" y1="544" x2="1654" y2="510" stroke="var(--sk-navy)" stroke-width="3.2" stroke-linecap="round"/>
      <rect x="1648" y="502" width="12" height="10" rx="2" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="2.2"/>

      <!-- Coveralls / jacket torso -->
      <path d="M1670 626 C1672 614 1684 608 1700 608 C1718 608 1732 616 1734 632 L1734 724 L1670 724 Z" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="4" stroke-linejoin="round"/>
      <!-- Jacket lapel, collar & pocket -->
      <path d="M1692 608 L1702 628 L1714 608" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="2.5" stroke-linejoin="round"/>
      <line x1="1702" y1="628" x2="1702" y2="718" stroke="var(--sk-navy)" stroke-width="2.5"/>
      <rect x="1710" y="644" width="16" height="16" rx="2" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="2"/>
      <!-- Utility belt & tool pouch -->
      <rect x="1668" y="712" width="68" height="14" rx="3" fill="var(--sk-navy)"/>
      <rect x="1694" y="714" width="14" height="10" rx="2" fill="var(--sk-pale-strong)"/>
      <rect x="1720" y="710" width="18" height="24" rx="3" fill="var(--sk-blue-deep)" stroke="var(--sk-navy)" stroke-width="2.5"/>

      <!-- Right arm holding small diagnostic pad -->
      <path d="M1726 632 L1748 674 L1722 692 L1714 680 L1732 668 L1714 640 Z" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="3.8" stroke-linejoin="round"/>
      <circle cx="1714" cy="686" r="8.5" fill="var(--sk-accent-soft)" stroke="var(--sk-navy)" stroke-width="2.6"/>
      <rect x="1688" y="676" width="24" height="30" rx="3" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2.6" transform="rotate(-12 1700 691)"/>

      <!-- Head (pivots gently to look up at battery cells) -->
      <g id="why-shannon-mech-head" transform="translate(1700 606)">
        <!-- Neck -->
        <rect x="-7" y="-12" width="14" height="14" rx="4" fill="var(--sk-accent-soft)" stroke="var(--sk-navy)" stroke-width="2.8"/>
        <!-- Face in three-quarter profile looking up-left -->
        <circle cx="-2" cy="-28" r="19" fill="var(--sk-accent-soft)" stroke="var(--sk-navy)" stroke-width="3.5"/>
        <!-- Nose & eye -->
        <path d="M-19 -28 L-24 -25 L-19 -22" fill="var(--sk-accent-soft)" stroke="var(--sk-navy)" stroke-width="2.4" stroke-linejoin="round"/>
        <circle cx="-11" cy="-31" r="2.2" fill="var(--sk-navy)"/>
        <path d="M-14 -36 L-8 -37" stroke="var(--sk-navy)" stroke-width="2" stroke-linecap="round"/>
        <path d="M-14 -19 C-11 -18 -8 -18 -6 -20" fill="none" stroke="var(--sk-navy)" stroke-width="2" stroke-linecap="round"/>
        <!-- Hair & technician cap -->
        <path d="M-14 -42 C-6 -52 14 -50 18 -34 C20 -26 16 -18 10 -16 C12 -24 10 -34 2 -38 C-4 -40 -10 -40 -14 -42 Z" fill="var(--sk-navy)"/>
        <path d="M-18 -40 C-14 -50 8 -52 17 -41 L-24 -43 Z" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="2.8" stroke-linejoin="round"/>
        <!-- Ear -->
        <circle cx="8" cy="-26" r="4.2" fill="var(--sk-accent-soft)" stroke="var(--sk-navy)" stroke-width="2.2"/>
      </g>
    </g>
  </g>

  <!-- 12. Left diagnostic test trolley (x=108 to 596, y=546 to 842) -->
  <g id="why-shannon-trolley">
    <!-- Left tubular push handle -->
    <path d="M116 588 L98 588 C92 588 90 594 90 600 L90 638 C90 644 96 648 104 648 L116 648" fill="none" stroke="var(--sk-navy)" stroke-width="6" stroke-linecap="round" stroke-linejoin="round"/>
    <path d="M116 588 L98 588 C92 588 90 594 90 600 L90 638 C90 644 96 648 104 648 L116 648" fill="none" stroke="var(--sk-pale-strong)" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"/>

    <!-- Main trolley cabinet body -->
    <rect x="112" y="546" width="482" height="252" rx="14" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="4.5"/>
    <!-- Lower steel shelf / chassis bar -->
    <rect x="112" y="794" width="482" height="18" rx="6" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="4"/>
    <!-- Corner cabinet bolts -->
    <use href="#why-shannon-bolt" x="126" y="786"/>
    <use href="#why-shannon-bolt" x="580" y="786"/>
    <!-- Status LED indicator (top-left bezel) -->
    <circle id="why-shannon-led" cx="578" cy="560" r="5" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="2"/>

    <!-- Four caster wheels resting on floor (y=842) -->
    <!-- Left caster -->
    <rect x="148" y="812" width="18" height="12" rx="2" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="2.8"/>
    <circle cx="157" cy="830" r="13" fill="var(--sk-navy)"/>
    <circle cx="157" cy="830" r="6" fill="var(--sk-pale-strong)"/>
    <!-- Inner left caster -->
    <rect x="218" y="812" width="14" height="10" rx="2" fill="var(--sk-pale-strong)" stroke="var(--sk-blue-line)" stroke-width="2.2"/>
    <circle cx="225" cy="829" r="11" fill="var(--sk-blue-deep)"/>
    <circle cx="225" cy="829" r="4.5" fill="var(--sk-pale)"/>
    <!-- Inner right caster -->
    <rect x="476" y="812" width="14" height="10" rx="2" fill="var(--sk-pale-strong)" stroke="var(--sk-blue-line)" stroke-width="2.2"/>
    <circle cx="483" cy="829" r="11" fill="var(--sk-blue-deep)"/>
    <circle cx="483" cy="829" r="4.5" fill="var(--sk-pale)"/>
    <!-- Right caster -->
    <rect x="538" y="812" width="18" height="12" rx="2" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="2.8"/>
    <circle cx="547" cy="830" r="13" fill="var(--sk-navy)"/>
    <circle cx="547" cy="830" r="6" fill="var(--sk-pale-strong)"/>

    <!-- White plate for 'Reconstructed voltage' label (40 px) -->
    <rect x="122" y="553" width="444" height="44" rx="8" fill="var(--sk-card)" stroke="var(--sk-pale-border)" stroke-width="2"/>
    <text x="344" y="588" text-anchor="middle" font-family="inherit" font-size="40" font-weight="650" fill="var(--sk-navy)">Reconstructed voltage</text>
  </g>

  <!-- 13. Unscaled voltage strip viewport, curve, trailing bracket, and cursor -->
  <g id="why-shannon-strip-viewport">
    <!-- Recessed screen bezel -->
    <rect x="126" y="604" width="450" height="104" rx="8" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="3.5"/>

    <!-- Subtle horizontal voltage-bin bands (4 unnumbered bands) -->
    <rect x="128" y="606" width="446" height="25" fill="var(--sk-pale)" opacity="0.55"/>
    <rect x="128" y="656" width="446" height="25" fill="var(--sk-pale)" opacity="0.55"/>
    <line x1="128" y1="631" x2="574" y2="631" stroke="var(--sk-pale-border)" stroke-width="1.6" stroke-dasharray="6 6"/>
    <line x1="128" y1="656" x2="574" y2="656" stroke="var(--sk-pale-border)" stroke-width="1.6" stroke-dasharray="6 6"/>
    <line x1="128" y1="681" x2="574" y2="681" stroke="var(--sk-pale-border)" stroke-width="1.6" stroke-dasharray="6 6"/>

    <!-- Trailing sliding-window band & bracket (hidden in Step 1, shown in Steps 2-3) -->
    <g id="why-shannon-window-group" opacity="0">
      <g clip-path="url(#why-shannon-strip-clip)">
        <rect id="why-shannon-window-band" x="132" y="606" width="96" height="100" fill="var(--sk-accent-soft)" opacity="0.72"/>
        <line id="why-shannon-window-left" x1="132" y1="606" x2="132" y2="706" stroke="var(--sk-accent)" stroke-width="2.5" stroke-dasharray="6 5"/>
      </g>
      <!-- Crisp U-shaped trailing bracket hugging bottom of the strip -->
      <path id="why-shannon-window-bracket" d="M132 704 L132 714 L228 714 L228 704" fill="none" stroke="var(--sk-accent)" stroke-width="4" stroke-linecap="round" stroke-linejoin="round"/>
    </g>

    <!-- Unscaled reconstructed voltage curve (also synced in scene.js) -->
    <g clip-path="url(#why-shannon-strip-clip)">
      <path id="why-shannon-curve-path" d="M134 644 L568 644" fill="none" stroke="var(--sk-blue-band)" stroke-width="3.6" stroke-linecap="round" stroke-linejoin="round"/>
    </g>

    <!-- Sweeping unscaled cursor (visible in all steps) -->
    <g id="why-shannon-cursor-group">
      <line id="why-shannon-cursor-line" x1="200" y1="606" x2="200" y2="706" stroke="var(--sk-accent)" stroke-width="3.5" stroke-linecap="round"/>
      <polygon id="why-shannon-cursor-top" points="193,604 207,604 200,614" fill="var(--sk-accent)"/>
      <circle id="why-shannon-cursor-dot" cx="200" cy="644" r="6" fill="var(--sk-card)" stroke="var(--sk-accent)" stroke-width="3.5"/>
    </g>
  </g>

  <!-- 14. Four small voltage bins (hidden in Steps 1-2, shown & live-filled in Step 3) -->
  <g id="why-shannon-bins-group" opacity="0">
    <rect x="126" y="720" width="186" height="66" rx="8" fill="var(--sk-card)" stroke="var(--sk-blue-line)" stroke-width="2.8"/>
    <!-- Bin 0..3 slot backgrounds -->
    <rect x="138" y="728" width="32" height="50" rx="4" fill="var(--sk-pale)" stroke="var(--sk-pale-border)" stroke-width="1.8"/>
    <rect x="181" y="728" width="32" height="50" rx="4" fill="var(--sk-pale)" stroke="var(--sk-pale-border)" stroke-width="1.8"/>
    <rect x="224" y="728" width="32" height="50" rx="4" fill="var(--sk-pale)" stroke="var(--sk-pale-border)" stroke-width="1.8"/>
    <rect x="267" y="728" width="32" height="50" rx="4" fill="var(--sk-pale)" stroke="var(--sk-pale-border)" stroke-width="1.8"/>
    <!-- Live-filled bin bars -->
    <rect id="why-shannon-bin-0" x="140" y="772" width="28" height="4" rx="2.5" fill="var(--sk-blue-mid)"/>
    <rect id="why-shannon-bin-1" x="183" y="772" width="28" height="4" rx="2.5" fill="var(--sk-blue-mid)"/>
    <rect id="why-shannon-bin-2" x="226" y="772" width="28" height="4" rx="2.5" fill="var(--sk-blue-mid)"/>
    <rect id="why-shannon-bin-3" x="269" y="772" width="28" height="4" rx="2.5" fill="var(--sk-blue-mid)"/>
    <!-- Baseline -->
    <line x1="134" y1="778" x2="304" y2="778" stroke="var(--sk-navy)" stroke-width="2.5" stroke-linecap="round"/>
  </g>

  <!-- 15. Fixed report annotation tag: 'About 10 min' (NOT an axis) -->
  <g id="why-shannon-fixed-tag">
    <!-- Small pin linking fixed tag to strip frame -->
    <line x1="454" y1="708" x2="454" y2="725" stroke="var(--sk-accent)" stroke-width="3" stroke-dasharray="4 4" stroke-linecap="round"/>
    <circle cx="454" cy="708" r="4" fill="var(--sk-accent)"/>
    <!-- White plate with orange accent tab -->
    <rect x="324" y="725" width="256" height="54" rx="10" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="3"/>
    <rect x="324" y="725" width="12" height="54" rx="5" fill="var(--sk-accent)"/>
    <text x="458" y="766" text-anchor="middle" font-family="inherit" font-size="40" font-weight="650" fill="var(--sk-navy)">About 10 min</text>
  </g>

  <!-- 16. Top-right 'Schematic' label plate -->
  <g id="why-shannon-schematic-tag">
    <rect x="1590" y="244" width="218" height="50" rx="10" fill="var(--sk-card)" stroke="var(--sk-pale-border)" stroke-width="2.5"/>
    <text x="1699" y="282" text-anchor="middle" font-family="inherit" font-size="40" font-weight="650" fill="var(--sk-navy)">Schematic</text>
  </g>
</svg>`;

JavaScript
FILE: scene.js
Scene.register('why-shannon', {
  setup(api) {
    const q = (id) => api.slide.querySelector('#' + id);

    this.el = {
      curvePath: q('why-shannon-curve-path'),
      windowGroup: q('why-shannon-window-group'),
      windowBand: q('why-shannon-window-band'),
      windowLeft: q('why-shannon-window-left'),
      windowBracket: q('why-shannon-window-bracket'),
      cursorGroup: q('why-shannon-cursor-group'),
      cursorLine: q('why-shannon-cursor-line'),
      cursorTop: q('why-shannon-cursor-top'),
      cursorDot: q('why-shannon-cursor-dot'),
      binsGroup: q('why-shannon-bins-group'),
      bins: [
        q('why-shannon-bin-0'),
        q('why-shannon-bin-1'),
        q('why-shannon-bin-2'),
        q('why-shannon-bin-3'),
      ],
      lamp: q('why-shannon-lamp'),
      mechTorso: q('why-shannon-mech-torso'),
      mechHead: q('why-shannon-mech-head'),
      coolantFlow: q('why-shannon-coolant-flow'),
      cablePulses: q('why-shannon-cable-pulses'),
      led: q('why-shannon-led'),
    };

    // Strip geometry constants (true slide pixels inside viewBox)
    this.strip = {
      x0: 134,
      x1: 568,
      yTop: 608,
      yBot: 704,
      winFrac: 0.22,   // width of trailing sliding window as fraction of strip
      period: 12.0,    // seconds per constant-speed sweep across the strip
    };

    this.binGeom = {
      baseY: 777,
      maxH: 46,
      minH: 3,
    };

    // Build deterministic unscaled reconstructed voltage waveform:
    // Left third: steady in one voltage band (low spread -> 1 tall bin)
    // Middle third: moderate drift across two bands
    // Right third: wide oscillation across all four bands (high spread -> 4 fuller bins)
    const N = 140;
    this.samples = [];
    const parts = [];
    const { x0, x1, yTop, yBot } = this.strip;
    const spanX = x1 - x0;
    const spanY = yBot - yTop;

    for (let i = 0; i <= N; i++) {
      const u = i / N;
      let v; // normalized voltage in [0.05, 0.95], 0 = bottom, 1 = top
      if (u < 0.34) {
        // Steady regime: tightly clustered around band 2 (v ~ 0.62)
        v = 0.62 + 0.045 * Math.sin(u * 38) + 0.02 * Math.cos(u * 85);
      } else if (u < 0.62) {
        // Transition regime: drifts and ripples across bands 1 and 2
        const s = (u - 0.34) / 0.28;
        const env = 0.06 + 0.16 * s;
        v = 0.58 - 0.12 * s + env * Math.sin(u * 52) + 0.05 * Math.cos(u * 110);
      } else {
        // Broad-spread regime: traverses all four voltage bands
        const s = (u - 0.62) / 0.38;
        const env = 0.30 + 0.12 * Math.sin(s * Math.PI);
        v = 0.50 + env * Math.sin(u * 68) + 0.12 * Math.cos(u * 135) - 0.05 * Math.sin(u * 23);
      }

      if (v < 0.04) v = 0.04;
      if (v > 0.96) v = 0.96;

      const x = x0 + u * spanX;
      const y = yBot - v * spanY;
      // Assign to one of 4 equal bins: 0 (low) .. 3 (high)
      const binIdx = Math.min(3, Math.max(0, Math.floor(v * 4)));
      this.samples.push({ u, x, y, v, binIdx });
      parts.push((i === 0 ? 'M' : 'L') + x.toFixed(1) + ' ' + y.toFixed(1));
    }

    if (this.el.curvePath) {
      this.el.curvePath.setAttribute('d', parts.join(' '));
    }

    this.currentStep = 1;
    this.stepStartT = 0;
  },

  step(n, api) {
    this.currentStep = Math.max(1, Math.min(3, n || 1));
    this.stepStartT = typeof api.stepStarted === 'number' ? api.stepStarted : 0;
  },

  draw(api, t, dt) {
    const el = this.el;
    if (!el || !this.samples || this.samples.length === 0) return;

    const step = this.currentStep;
    const elapsed = Math.max(0, t - this.stepStartT);
    const smooth01 = (v) => {
      const c = Math.max(0, Math.min(1, v));
      return c * c * (3 - 2 * c);
    };

    // 1. Main movement: unscaled cursor sweeps right at constant display speed
    const { x0, x1, winFrac, period } = this.strip;
    const spanX = x1 - x0;
    const rawPhase = ((t % period) + period) % period;
    const frac = rawPhase / period; // 0..1 continuous loop
    // Slight margin at ends with gentle wrap opacity fade so sweep feels continuous
    const uCur = 0.02 + frac * 0.96;
    const wrapFade = Math.min(smooth01(frac / 0.04), smooth01((1 - frac) / 0.04));

    // Interpolate exact curve y at cursor uCur
    const N = this.samples.length - 1;
    const fIdx = uCur * N;
    const i0 = Math.min(N, Math.floor(fIdx));
    const i1 = Math.min(N, i0 + 1);
    const alpha = fIdx - i0;
    const cx = x0 + uCur * spanX;
    const cy = this.samples[i0].y * (1 - alpha) + this.samples[i1].y * alpha;

    if (el.cursorGroup) {
      el.cursorGroup.setAttribute('opacity', wrapFade.toFixed(3));
    }
    if (el.cursorLine) {
      el.cursorLine.setAttribute('x1', cx.toFixed(1));
      el.cursorLine.setAttribute('x2', cx.toFixed(1));
    }
    if (el.cursorTop) {
      const xL = (cx - 7).toFixed(1);
      const xR = (cx + 7).toFixed(1);
      const xC = cx.toFixed(1);
      el.cursorTop.setAttribute('points', `${xL},604 ${xR},604 ${xC},614`);
    }
    if (el.cursorDot) {
      el.cursorDot.setAttribute('cx', cx.toFixed(1));
      el.cursorDot.setAttribute('cy', cy.toFixed(1));
    }

    // 2. Step 2+: trailing sliding-window bracket glides along the strip behind cursor
    const showWindow = step >= 2;
    const winAlpha = !showWindow
      ? 0
      : step === 2
        ? smooth01(elapsed / 0.45) * wrapFade
        : wrapFade;

    if (el.windowGroup) {
      el.windowGroup.setAttribute('opacity', winAlpha.toFixed(3));
    }

    const uLeft = Math.max(0, uCur - winFrac);
    const wx0 = x0 + uLeft * spanX;
    const wWidth = Math.max(2, cx - wx0);

    if (showWindow) {
      if (el.windowBand) {
        el.windowBand.setAttribute('x', wx0.toFixed(1));
        el.windowBand.setAttribute('width', wWidth.toFixed(1));
      }
      if (el.windowLeft) {
        el.windowLeft.setAttribute('x1', wx0.toFixed(1));
        el.windowLeft.setAttribute('x2', wx0.toFixed(1));
      }
      if (el.windowBracket) {
        const bx0 = wx0.toFixed(1);
        const bx1 = cx.toFixed(1);
        el.windowBracket.setAttribute('d', `M${bx0} 703 L${bx0} 714 L${bx1} 714 L${bx1} 703`);
      }
    }

    // 3. Step 3: four voltage bins fill dynamically from the drawn curve inside [uLeft, uCur]
    const showBins = step >= 3;
    const binsAlpha = showBins ? smooth01(elapsed / 0.5) : 0;
    if (el.binsGroup) {
      el.binsGroup.setAttribute('opacity', binsAlpha.toFixed(3));
    }

    if (showBins) {
      const counts = [0, 0, 0, 0];
      let total = 0;
      const startIdx = Math.max(0, Math.floor(uLeft * N));
      const endIdx = Math.min(N, Math.ceil(uCur * N));

      for (let i = startIdx; i <= endIdx; i++) {
        counts[this.samples[i].binIdx] += 1;
        total += 1;
      }

      const { baseY, maxH, minH } = this.binGeom;
      for (let b = 0; b < 4; b++) {
        const bar = el.bins[b];
        if (!bar) continue;
        const prop = total > 0 ? counts[b] / total : 0;
        const h = minH + prop * (maxH - minH);
        const y = baseY - h;
        bar.setAttribute('y', y.toFixed(1));
        bar.setAttribute('height', h.toFixed(1));
        // Subtle accent highlight on bins currently populated inside the window
        bar.setAttribute('fill', prop > 0.08 ? 'var(--sk-accent)' : 'var(--sk-blue-mid)');
      }
    }

    // 4. Independent quiet movements (always running, natural rhythms)
    // Mechanic's inspection lamp sways gently like a pendulum
    if (el.lamp) {
      const swayDeg = 4.2 * Math.sin(t * 1.45) + 0.8 * Math.sin(t * 0.63 + 1.1);
      el.lamp.setAttribute('transform', `translate(1614 496) rotate(${swayDeg.toFixed(2)})`);
    }

    // Mechanic subtle breathing and upward inspection head nod
    if (el.mechTorso) {
      const breathY = 1.6 * Math.sin(t * 1.85 + 0.4);
      el.mechTorso.setAttribute('transform', `translate(0 ${breathY.toFixed(2)})`);
    }
    if (el.mechHead) {
      const nodDeg = 2.4 * Math.sin(t * 0.92 + 0.8);
      el.mechHead.setAttribute('transform', `translate(1700 606) rotate(${nodDeg.toFixed(2)})`);
    }

    // Coolant flow pulses along the underbody manifold
    if (el.coolantFlow) {
      const flowOffset = -(t * 28) % 32;
      el.coolantFlow.setAttribute('stroke-dashoffset', flowOffset.toFixed(1));
    }

    // Calm voltage-sample pulses traveling from monitored cell to trolley
    if (el.cablePulses) {
      const pulseOffset = -(t * 54) % 42;
      el.cablePulses.setAttribute('stroke-dashoffset', pulseOffset.toFixed(1));
    }

    // Subtle diagnostic trolley status LED pulse
    if (el.led) {
      const ledOn = Math.sin(t * 2.6) > -0.2;
      el.led.setAttribute('fill', ledOn ? 'var(--sk-blue-mid)' : 'var(--sk-pale-strong)');
    }
  },

  dispose() {
    this.el = null;
    this.samples = null;
  },
});

JSON
FILE: layout.json
{
  "p1": { "x": 108, "y": 252, "w": 530 },
  "p2": { "x": 768, "y": 506, "w": 815 },
  "p3": { "x": 768, "y": 678, "w": 815 }
}
