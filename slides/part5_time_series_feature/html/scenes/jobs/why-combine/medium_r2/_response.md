JavaScript
FILE: scene.svg.js
const ART = `
<svg id="why-combine-svg" viewBox="0 236 1920 628" width="1920" height="628" xmlns="http://www.w3.org/2000/svg">
  <defs>
    <clipPath id="why-combine-cavity-clip">
      <rect x="1156" y="378" width="628" height="412" rx="18"/>
    </clipPath>
    <clipPath id="why-combine-filter-clip">
      <rect x="784" y="638" width="48" height="86" rx="6"/>
    </clipPath>
    <clipPath id="why-combine-sensor-clip">
      <rect x="794" y="452" width="28" height="68" rx="4"/>
    </clipPath>
  </defs>

  <!-- Ground shadows -->
  <g id="why-combine-ground">
    <ellipse cx="298" cy="852" rx="206" ry="10" fill="var(--sk-pale-strong)"/>
    <ellipse cx="1312" cy="852" rx="574" ry="12" fill="var(--sk-pale-strong)"/>
  </g>

  <!-- Heavy test-rig bedplate -->
  <g id="why-combine-bedplate" stroke-linecap="round" stroke-linejoin="round">
    <rect x="764" y="822" width="1096" height="24" rx="6" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="4.5"/>
    <rect x="774" y="826" width="1076" height="7" rx="2" fill="var(--sk-pale)"/>
    <rect x="792" y="846" width="68" height="8" rx="3" fill="var(--sk-navy)"/>
    <rect x="1110" y="846" width="76" height="8" rx="3" fill="var(--sk-navy)"/>
    <rect x="1430" y="846" width="76" height="8" rx="3" fill="var(--sk-navy)"/>
    <rect x="1752" y="846" width="68" height="8" rx="3" fill="var(--sk-navy)"/>
    <!-- Anchor bolts on bedplate -->
    <rect x="816" y="814" width="18" height="8" rx="2" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="2.5"/>
    <rect x="1076" y="814" width="18" height="8" rx="2" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="2.5"/>
    <rect x="1458" y="814" width="18" height="8" rx="2" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="2.5"/>
    <rect x="1828" y="814" width="18" height="8" rx="2" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="2.5"/>
    <!-- Support stanchion for vertical oil riser -->
    <rect x="798" y="756" width="20" height="66" fill="var(--sk-pale)" stroke="var(--sk-blue-line)" stroke-width="3"/>
    <rect x="786" y="812" width="44" height="10" rx="2" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="3"/>
  </g>

  <!-- Vibration accelerometer cable routing (housing top-right -> right wall -> below bedplate -> gauge box) -->
  <g id="why-combine-vib-cable" fill="none" stroke-linecap="round" stroke-linejoin="round">
    <path id="why-combine-vib-cable-outer" d="M 1672 326 L 1848 326 Q 1864 326 1864 342 L 1864 818 Q 1864 834 1848 834 L 548 834 Q 532 834 532 818 L 532 758 Q 532 742 516 742 L 484 742" stroke="var(--sk-navy)" stroke-width="9"/>
    <path id="why-combine-vib-cable-core" d="M 1672 326 L 1848 326 Q 1864 326 1864 342 L 1864 818 Q 1864 834 1848 834 L 548 834 Q 532 834 532 818 L 532 758 Q 532 742 516 742 L 484 742" stroke="var(--sk-pale-strong)" stroke-width="3.5"/>
    <!-- Cable clamps along right housing wall and bottom run -->
    <rect x="1854" y="424" width="20" height="12" rx="3" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="2.5"/>
    <rect x="1854" y="616" width="20" height="12" rx="3" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="2.5"/>
    <rect x="1854" y="764" width="20" height="12" rx="3" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="2.5"/>
    <rect x="652" y="824" width="14" height="20" rx="3" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="2.5"/>
    <g id="why-combine-vib-pulses">
      <circle id="why-combine-vp-0" cx="1672" cy="326" r="6" fill="var(--sk-accent)" stroke="var(--sk-navy)" stroke-width="2"/>
      <circle id="why-combine-vp-1" cx="1864" cy="580" r="6" fill="var(--sk-accent)" stroke="var(--sk-navy)" stroke-width="2"/>
      <circle id="why-combine-vp-2" cx="980" cy="834" r="6" fill="var(--sk-accent)" stroke="var(--sk-navy)" stroke-width="2"/>
    </g>
  </g>

  <!-- Oil particle sensor cable routing (sensor ring -> left drop -> gauge box) -->
  <g id="why-combine-oil-cable" fill="none" stroke-linecap="round" stroke-linejoin="round">
    <path id="why-combine-oil-cable-outer" d="M 772 486 L 758 486 Q 746 486 746 498 L 746 782 Q 746 794 734 794 L 484 794" stroke="var(--sk-navy)" stroke-width="9"/>
    <path id="why-combine-oil-cable-core" d="M 772 486 L 758 486 Q 746 486 746 498 L 746 782 Q 746 794 734 794 L 484 794" stroke="var(--sk-pale-strong)" stroke-width="3.5"/>
    <!-- Cable clamps -->
    <rect x="736" y="572" width="20" height="12" rx="3" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="2.5"/>
    <rect x="736" y="712" width="20" height="12" rx="3" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="2.5"/>
    <rect x="610" y="784" width="14" height="20" rx="3" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="2.5"/>
    <g id="why-combine-oil-pulses">
      <circle id="why-combine-op-0" cx="746" cy="520" r="6" fill="var(--sk-accent)" stroke="var(--sk-navy)" stroke-width="2"/>
      <circle id="why-combine-op-1" cx="746" cy="700" r="6" fill="var(--sk-accent)" stroke="var(--sk-navy)" stroke-width="2"/>
      <circle id="why-combine-op-2" cx="590" cy="794" r="6" fill="var(--sk-accent)" stroke="var(--sk-navy)" stroke-width="2"/>
    </g>
  </g>

  <!-- Clockwise circulating oil pipe loop -->
  <g id="why-combine-oil-pipes" stroke-linecap="round" stroke-linejoin="round">
    <!-- Outer pipe wall -->
    <path id="why-combine-pipe-outer" d="M 1168 784 L 832 784 Q 808 784 808 760 L 808 338 Q 808 314 832 314 L 1416 314 Q 1440 314 1440 338 L 1440 378" fill="none" stroke="var(--sk-navy)" stroke-width="30"/>
    <!-- Inner oil bore -->
    <path id="why-combine-pipe-inner" d="M 1168 784 L 832 784 Q 808 784 808 760 L 808 338 Q 808 314 832 314 L 1416 314 Q 1440 314 1440 338 L 1440 378" fill="none" stroke="var(--sk-blue-mid)" stroke-width="20"/>
    <!-- Animated clockwise oil flow streamlines -->
    <path id="why-combine-oil-flow" d="M 1168 784 L 832 784 Q 808 784 808 760 L 808 338 Q 808 314 832 314 L 1416 314 Q 1440 314 1440 338 L 1440 378" fill="none" stroke="var(--sk-pale-strong)" stroke-width="4" stroke-dasharray="16 26" stroke-dashoffset="0"/>
    <!-- Bolted pipe flanges along loop -->
    <g id="why-combine-pipe-flanges">
      <!-- Sump outlet flange -->
      <rect x="1104" y="760" width="16" height="48" rx="3" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="3"/>
      <circle cx="1112" cy="768" r="2.8" fill="var(--sk-navy)"/>
      <circle cx="1112" cy="800" r="2.8" fill="var(--sk-navy)"/>
      <!-- Riser lower flange -->
      <rect x="784" y="734" width="48" height="14" rx="3" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="3"/>
      <circle cx="792" cy="741" r="2.8" fill="var(--sk-navy)"/>
      <circle cx="824" cy="741" r="2.8" fill="var(--sk-navy)"/>
      <!-- Riser mid flange -->
      <rect x="784" y="576" width="48" height="14" rx="3" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="3"/>
      <circle cx="792" cy="583" r="2.8" fill="var(--sk-navy)"/>
      <circle cx="824" cy="583" r="2.8" fill="var(--sk-navy)"/>
      <!-- Top pipe coupling flange -->
      <rect x="1120" y="290" width="16" height="48" rx="3" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="3"/>
      <circle cx="1128" cy="298" r="2.8" fill="var(--sk-navy)"/>
      <circle cx="1128" cy="330" r="2.8" fill="var(--sk-navy)"/>
      <!-- Roof entry flange -->
      <rect x="1414" y="332" width="52" height="14" rx="3" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="3"/>
      <circle cx="1423" cy="339" r="2.8" fill="var(--sk-navy)"/>
      <circle cx="1457" cy="339" r="2.8" fill="var(--sk-navy)"/>
    </g>
    <!-- Pipe support bracket on top -->
    <rect x="1146" y="328" width="14" height="20" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="2.5"/>
  </g>

  <!-- Oil circulation pump on sump return line -->
  <g id="why-combine-pump" stroke-linecap="round" stroke-linejoin="round">
    <!-- Pump mounting pedestal -->
    <path d="M 946 822 L 958 800 L 998 800 L 1010 822 Z" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="3.5"/>
    <!-- Pump side flanges -->
    <rect x="928" y="762" width="14" height="44" rx="3" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="3"/>
    <rect x="1014" y="762" width="14" height="44" rx="3" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="3"/>
    <!-- Pump volute casing -->
    <circle cx="978" cy="784" r="36" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="4.5"/>
    <circle cx="978" cy="784" r="24" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="3"/>
    <!-- Spinning impeller -->
    <g id="why-combine-pump-impeller" transform="translate(978 784)">
      <line x1="-18" y1="0" x2="18" y2="0" stroke="var(--sk-pale)" stroke-width="4.5"/>
      <line x1="-9" y1="-15.6" x2="9" y2="15.6" stroke="var(--sk-pale)" stroke-width="4.5"/>
      <line x1="-9" y1="15.6" x2="9" y2="-15.6" stroke="var(--sk-pale)" stroke-width="4.5"/>
      <circle cx="0" cy="0" r="7" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="2.5"/>
    </g>
    <!-- Pump casing bolts -->
    <circle cx="954" cy="760" r="3" fill="var(--sk-navy)"/>
    <circle cx="1002" cy="760" r="3" fill="var(--sk-navy)"/>
    <circle cx="954" cy="808" r="3" fill="var(--sk-navy)"/>
    <circle cx="1002" cy="808" r="3" fill="var(--sk-navy)"/>
  </g>

  <!-- Inline oil filter glass assembly -->
  <g id="why-combine-filter" stroke-linecap="round" stroke-linejoin="round">
    <!-- Glass cylinder body -->
    <rect x="780" y="634" width="56" height="94" rx="8" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="4"/>
    <!-- Oil visible inside filter glass -->
    <g clip-path="url(#why-combine-filter-clip)">
      <rect x="782" y="636" width="52" height="90" fill="var(--sk-pale)"/>
      <rect x="792" y="644" width="32" height="74" rx="4" fill="var(--sk-pale-strong)" stroke="var(--sk-blue-line)" stroke-width="2.5"/>
      <!-- Pleated filter screen lines -->
      <line x1="794" y1="656" x2="822" y2="656" stroke="var(--sk-blue-line)" stroke-width="2"/>
      <line x1="794" y1="668" x2="822" y2="668" stroke="var(--sk-blue-line)" stroke-width="2"/>
      <line x1="794" y1="680" x2="822" y2="680" stroke="var(--sk-blue-line)" stroke-width="2"/>
      <line x1="794" y1="692" x2="822" y2="692" stroke="var(--sk-blue-line)" stroke-width="2"/>
      <line x1="794" y1="704" x2="822" y2="704" stroke="var(--sk-blue-line)" stroke-width="2"/>
      <line x1="808" y1="644" x2="808" y2="718" stroke="var(--sk-pale-border)" stroke-width="2"/>
    </g>
    <!-- Top and bottom filter end caps -->
    <rect x="772" y="622" width="72" height="16" rx="4" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="3.5"/>
    <rect x="772" y="724" width="72" height="16" rx="4" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="3.5"/>
    <!-- External tie rods -->
    <line x1="778" y1="638" x2="778" y2="724" stroke="var(--sk-navy)" stroke-width="3"/>
    <line x1="838" y1="638" x2="838" y2="724" stroke="var(--sk-navy)" stroke-width="3"/>
  </g>

  <!-- Glass oil particle sensor ring -->
  <g id="why-combine-sensor-ring" stroke-linecap="round" stroke-linejoin="round">
    <!-- Clear glass sight tube -->
    <rect x="790" y="446" width="36" height="80" rx="6" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="4"/>
    <rect x="794" y="450" width="28" height="72" fill="var(--sk-pale)"/>
    <!-- Top and bottom sensor flanges -->
    <rect x="782" y="438" width="52" height="12" rx="3" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="3"/>
    <rect x="782" y="522" width="52" height="12" rx="3" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="3"/>
    <!-- Optical/inductive sensor ring collar -->
    <rect x="776" y="470" width="64" height="32" rx="8" fill="var(--sk-accent-soft)" stroke="var(--sk-accent)" stroke-width="4"/>
    <!-- Viewing window cutout in collar -->
    <rect x="794" y="476" width="28" height="20" rx="3" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2.5"/>
    <!-- Cable gland on left of collar -->
    <rect x="764" y="479" width="12" height="14" rx="2" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="2.5"/>
    <!-- Detection pulse indicator on right of collar -->
    <circle id="why-combine-sensor-led" cx="831" cy="486" r="4.5" fill="var(--sk-accent)" stroke="var(--sk-navy)" stroke-width="2"/>
  </g>

  <!-- Circulating tiny dark wear particles (animated clockwise in scene.js) -->
  <g id="why-combine-oil-particles">
    <circle id="why-combine-pt-0" cx="808" cy="510" r="3.4" fill="var(--sk-navy)"/>
    <circle id="why-combine-pt-1" cx="804" cy="482" r="2.8" fill="var(--sk-navy)"/>
    <circle id="why-combine-pt-2" cx="812" cy="458" r="3.6" fill="var(--sk-navy)"/>
    <circle id="why-combine-pt-3" cx="808" cy="390" r="3.0" fill="var(--sk-navy)"/>
    <circle id="why-combine-pt-4" cx="960" cy="314" r="3.2" fill="var(--sk-navy)"/>
    <circle id="why-combine-pt-5" cx="1180" cy="314" r="2.8" fill="var(--sk-navy)"/>
    <circle id="why-combine-pt-6" cx="1360" cy="314" r="3.5" fill="var(--sk-navy)"/>
    <circle id="why-combine-pt-7" cx="1090" cy="784" r="3.0" fill="var(--sk-navy)"/>
    <circle id="why-combine-pt-8" cx="920" cy="784" r="3.4" fill="var(--sk-navy)"/>
    <circle id="why-combine-pt-9" cx="808" cy="705" r="2.8" fill="var(--sk-navy)"/>
    <circle id="why-combine-pt-10" cx="811" cy="610" r="3.3" fill="var(--sk-navy)"/>
    <circle id="why-combine-pt-11" cx="805" cy="555" r="3.0" fill="var(--sk-navy)"/>
  </g>

  <!-- Open gearbox housing: outer body, cooling fins, lifting lug, cavity -->
  <g id="why-combine-housing-back" stroke-linecap="round" stroke-linejoin="round">
    <!-- Left-side cooling fins (below Oil particles label) -->
    <rect x="1098" y="546" width="24" height="10" rx="3" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="3"/>
    <rect x="1098" y="568" width="24" height="10" rx="3" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="3"/>
    <rect x="1098" y="590" width="24" height="10" rx="3" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="3"/>
    <rect x="1098" y="612" width="24" height="10" rx="3" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="3"/>
    <rect x="1098" y="634" width="24" height="10" rx="3" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="3"/>
    <rect x="1098" y="656" width="24" height="10" rx="3" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="3"/>
    <!-- Top-left lifting lug eye -->
    <path d="M 1212 344 L 1212 328 A 18 18 0 0 1 1248 328 L 1248 344 Z" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="4"/>
    <circle cx="1230" cy="328" r="7" fill="#f2f6fb" stroke="var(--sk-navy)" stroke-width="3"/>
    <!-- Main housing silhouette -->
    <rect x="1120" y="344" width="700" height="478" rx="28" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="5"/>
    <!-- Recessed inner flange tone -->
    <rect x="1142" y="366" width="656" height="434" rx="22" fill="var(--sk-pale-strong)" stroke="var(--sk-blue-line)" stroke-width="3"/>
    <!-- Deep open interior cavity -->
    <rect x="1156" y="378" width="628" height="412" rx="18" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="3.5"/>
    <!-- Internal casting rib lines -->
    <line x1="1158" y1="566" x2="1782" y2="566" stroke="var(--sk-pale)" stroke-width="3"/>
    <line x1="1320" y1="380" x2="1320" y2="788" stroke="var(--sk-pale)" stroke-width="3"/>
    <line x1="1590" y1="380" x2="1590" y2="788" stroke="var(--sk-pale)" stroke-width="3"/>
    <!-- Oil level sight glass on lower-right housing flange -->
    <rect x="1792" y="698" width="18" height="68" rx="5" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2.8"/>
    <rect x="1795" y="722" width="12" height="41" rx="3" fill="var(--sk-blue-mid)"/>
    <line x1="1795" y1="714" x2="1807" y2="714" stroke="var(--sk-navy)" stroke-width="2"/>
    <line x1="1795" y1="732" x2="1807" y2="732" stroke="var(--sk-navy)" stroke-width="2"/>
    <line x1="1795" y1="750" x2="1807" y2="750" stroke="var(--sk-navy)" stroke-width="2"/>
  </g>

  <!-- Sump oil bath inside gearbox cavity -->
  <g id="why-combine-oil-bath" clip-path="url(#why-combine-cavity-clip)">
    <path id="why-combine-oil-wave" d="M 1152 716 Q 1230 710 1310 716 T 1470 716 T 1630 716 T 1790 716 L 1790 796 L 1152 796 Z" fill="var(--sk-blue-band)" opacity="0.82"/>
    <path id="why-combine-oil-surface" d="M 1152 716 Q 1230 710 1310 716 T 1470 716 T 1630 716 T 1790 716" fill="none" stroke="var(--sk-blue-deep)" stroke-width="3.5"/>
    <!-- Sump drain strainer screen -->
    <rect x="1156" y="766" width="24" height="24" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="2.5"/>
    <line x1="1164" y1="768" x2="1164" y2="788" stroke="var(--sk-navy)" stroke-width="2"/>
    <line x1="1172" y1="768" x2="1172" y2="788" stroke="var(--sk-navy)" stroke-width="2"/>
  </g>

  <!-- Return oil spray nozzle inside top of gearbox -->
  <g id="why-combine-spray-nozzle" stroke-linecap="round" stroke-linejoin="round">
    <rect x="1426" y="376" width="28" height="14" rx="3" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="3"/>
    <path d="M 1430 390 L 1450 390 L 1456 404 L 1424 404 Z" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="3"/>
    <g id="why-combine-spray-drops">
      <line id="why-combine-drop-0" x1="1434" y1="414" x2="1430" y2="432" stroke="var(--sk-blue-mid)" stroke-width="3.5"/>
      <line id="why-combine-drop-1" x1="1440" y1="436" x2="1440" y2="456" stroke="var(--sk-blue-mid)" stroke-width="3.5"/>
      <line id="why-combine-drop-2" x1="1446" y1="420" x2="1450" y2="438" stroke="var(--sk-blue-mid)" stroke-width="3.5"/>
      <line id="why-combine-drop-3" x1="1436" y1="468" x2="1433" y2="486" stroke="var(--sk-blue-mid)" stroke-width="3.5"/>
      <line id="why-combine-drop-4" x1="1444" y1="484" x2="1447" y2="502" stroke="var(--sk-blue-mid)" stroke-width="3.5"/>
      <line id="why-combine-drop-5" x1="1440" y1="510" x2="1440" y2="528" stroke="var(--sk-blue-mid)" stroke-width="3.5"/>
    </g>
  </g>

  <!-- Left meshing spur gear (Z=16, R_pitch=120, center 1320,566) -->
  <g id="why-combine-gear-left" transform="translate(1320 566)" stroke-linecap="round" stroke-linejoin="round">
    <g id="why-combine-gear-left-rotor">
      <!-- Exact 16-tooth profile populated by setup() -->
      <path id="why-combine-gear-left-teeth" d="M 120 0 A 120 120 0 1 1 -120 0 A 120 120 0 1 1 120 0 Z" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="4.5"/>
      <!-- Recessed inner web -->
      <circle cx="0" cy="0" r="88" fill="var(--sk-pale)" stroke="var(--sk-blue-line)" stroke-width="3"/>
      <circle cx="0" cy="0" r="80" fill="none" stroke="var(--sk-pale-border)" stroke-width="2"/>
      <!-- 5 lightening holes -->
      <circle cx="58" cy="0" r="14" fill="var(--sk-card)" stroke="var(--sk-blue-line)" stroke-width="3"/>
      <circle cx="17.9" cy="55.2" r="14" fill="var(--sk-card)" stroke="var(--sk-blue-line)" stroke-width="3"/>
      <circle cx="-46.9" cy="34.1" r="14" fill="var(--sk-card)" stroke="var(--sk-blue-line)" stroke-width="3"/>
      <circle cx="-46.9" cy="-34.1" r="14" fill="var(--sk-card)" stroke="var(--sk-blue-line)" stroke-width="3"/>
      <circle cx="17.9" cy="-55.2" r="14" fill="var(--sk-card)" stroke="var(--sk-blue-line)" stroke-width="3"/>
      <!-- Central hub, shaft & keyway -->
      <circle cx="0" cy="0" r="34" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="3.5"/>
      <circle cx="0" cy="0" r="20" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="3"/>
      <rect x="-5" y="-26" width="10" height="10" rx="1.5" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="2.5"/>
    </g>
  </g>

  <!-- Right meshing spur gear (Z=20, R_pitch=150, center 1590,566) -->
  <g id="why-combine-gear-right" transform="translate(1590 566)" stroke-linecap="round" stroke-linejoin="round">
    <g id="why-combine-gear-right-rotor">
      <!-- Exact 20-tooth profile populated by setup() -->
      <path id="why-combine-gear-right-teeth" d="M 150 0 A 150 150 0 1 1 -150 0 A 150 150 0 1 1 150 0 Z" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="4.5"/>
      <!-- Recessed inner web -->
      <circle cx="0" cy="0" r="116" fill="var(--sk-pale)" stroke="var(--sk-blue-line)" stroke-width="3"/>
      <circle cx="0" cy="0" r="106" fill="none" stroke="var(--sk-pale-border)" stroke-width="2"/>
      <!-- 6 lightening holes -->
      <circle cx="76" cy="0" r="17" fill="var(--sk-card)" stroke="var(--sk-blue-line)" stroke-width="3"/>
      <circle cx="38" cy="65.8" r="17" fill="var(--sk-card)" stroke="var(--sk-blue-line)" stroke-width="3"/>
      <circle cx="-38" cy="65.8" r="17" fill="var(--sk-card)" stroke="var(--sk-blue-line)" stroke-width="3"/>
      <circle cx="-76" cy="0" r="17" fill="var(--sk-card)" stroke="var(--sk-blue-line)" stroke-width="3"/>
      <circle cx="-38" cy="-65.8" r="17" fill="var(--sk-card)" stroke="var(--sk-blue-line)" stroke-width="3"/>
      <circle cx="38" cy="-65.8" r="17" fill="var(--sk-card)" stroke="var(--sk-blue-line)" stroke-width="3"/>
      <!-- Central hub, shaft & keyway -->
      <circle cx="0" cy="0" r="40" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="3.5"/>
      <circle cx="0" cy="0" r="24" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="3"/>
      <rect x="-6" y="-31" width="12" height="11" rx="1.5" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="2.5"/>
    </g>
  </g>

  <!-- Stationary bearing cap rings and center pins -->
  <g id="why-combine-bearings" stroke-linecap="round" stroke-linejoin="round">
    <circle cx="1320" cy="566" r="8" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="2.5"/>
    <circle cx="1590" cy="566" r="9" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="2.5"/>
  </g>

  <!-- Meshing contact / gear pitting highlight at pitch point (1440, 566) -->
  <g id="why-combine-pitting-zone" transform="translate(1440 566)" stroke-linecap="round" stroke-linejoin="round">
    <circle id="why-combine-pit-halo" cx="0" cy="0" r="22" fill="var(--sk-accent-soft)" stroke="var(--sk-accent)" stroke-width="3" opacity="0.7"/>
    <circle cx="-4" cy="-5" r="2.6" fill="var(--sk-accent)"/>
    <circle cx="4" cy="3" r="2.2" fill="var(--sk-accent)"/>
    <circle cx="-1" cy="7" r="2.0" fill="var(--sk-accent)"/>
  </g>

  <!-- Perimeter flange hex bolts on open gearbox housing -->
  <g id="why-combine-housing-bolts" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2.5">
    <!-- Top row -->
    <circle cx="1142" cy="356" r="5.5"/>
    <circle cx="1276" cy="356" r="5.5"/>
    <circle cx="1532" cy="356" r="5.5"/>
    <circle cx="1668" cy="356" r="5.5"/>
    <circle cx="1798" cy="356" r="5.5"/>
    <!-- Bottom row -->
    <circle cx="1142" cy="806" r="5.5"/>
    <circle cx="1276" cy="806" r="5.5"/>
    <circle cx="1410" cy="806" r="5.5"/>
    <circle cx="1544" cy="806" r="5.5"/>
    <circle cx="1678" cy="806" r="5.5"/>
    <circle cx="1798" cy="806" r="5.5"/>
    <!-- Left column -->
    <circle cx="1136" cy="466" r="5.5"/>
    <circle cx="1136" cy="580" r="5.5"/>
    <circle cx="1136" cy="694" r="5.5"/>
    <!-- Right column -->
    <circle cx="1802" cy="466" r="5.5"/>
    <circle cx="1802" cy="580" r="5.5"/>
  </g>

  <!-- Housing-mounted vibration accelerometer -->
  <g id="why-combine-accelerometer" transform="translate(1640 344)" stroke-linecap="round" stroke-linejoin="round">
    <g id="why-combine-accel-body">
      <!-- Mounting stud pad & hex base -->
      <rect x="-24" y="-8" width="48" height="8" rx="2" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="3"/>
      <rect x="-18" y="-18" width="36" height="10" rx="2" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="3"/>
      <!-- Sensor cylinder body with orange sensing band -->
      <rect x="-15" y="-36" width="30" height="18" rx="3" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="3.5"/>
      <rect x="-15" y="-29" width="30" height="7" fill="var(--sk-accent)"/>
      <!-- Knurled top cap -->
      <rect x="-12" y="-42" width="24" height="6" rx="2" fill="var(--sk-navy)"/>
      <!-- Right-angle coaxial connector -->
      <rect x="15" y="-25" width="17" height="13" rx="3" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="3"/>
      <!-- Subtle vibration wave arcs on left side -->
      <path id="why-combine-vib-arc-1" d="M -24 -34 A 14 14 0 0 0 -24 -16" fill="none" stroke="var(--sk-accent)" stroke-width="3"/>
      <path id="why-combine-vib-arc-2" d="M -32 -39 A 22 22 0 0 0 -32 -11" fill="none" stroke="var(--sk-accent)" stroke-width="2.5"/>
    </g>
  </g>

  <!-- Double gauge box at bottom-left (x 112-484, y 690-842) with two connected lamps, no value -->
  <g id="why-combine-gauge-box" stroke-linecap="round" stroke-linejoin="round">
    <!-- Rubber isolation feet -->
    <rect x="138" y="840" width="44" height="10" rx="3" fill="var(--sk-navy)"/>
    <rect x="414" y="840" width="44" height="10" rx="3" fill="var(--sk-navy)"/>
    <!-- Main instrument enclosure -->
    <rect x="112" y="690" width="372" height="150" rx="18" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="5"/>
    <!-- Recessed faceplate -->
    <rect x="130" y="706" width="336" height="118" rx="12" fill="var(--sk-card)" stroke="var(--sk-blue-line)" stroke-width="3"/>
    <!-- Corner screws -->
    <circle cx="144" cy="720" r="4" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="2"/>
    <circle cx="452" cy="720" r="4" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="2"/>
    <circle cx="144" cy="810" r="4" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="2"/>
    <circle cx="452" cy="810" r="4" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="2"/>
    <!-- Left-edge cooling louvers -->
    <line x1="142" y1="742" x2="156" y2="742" stroke="var(--sk-pale-border)" stroke-width="3.5"/>
    <line x1="142" y1="754" x2="156" y2="754" stroke="var(--sk-pale-border)" stroke-width="3.5"/>
    <line x1="142" y1="766" x2="156" y2="766" stroke="var(--sk-pale-border)" stroke-width="3.5"/>
    <line x1="142" y1="778" x2="156" y2="778" stroke="var(--sk-pale-border)" stroke-width="3.5"/>
    <line x1="142" y1="790" x2="156" y2="790" stroke="var(--sk-pale-border)" stroke-width="3.5"/>
    <!-- Right-side threaded cable glands -->
    <rect x="484" y="732" width="16" height="20" rx="3" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="3"/>
    <rect x="484" y="784" width="16" height="20" rx="3" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="3"/>
    <!-- Internal connection traces from glands to the two lamps -->
    <path d="M 464 742 L 420 742 L 404 724 L 228 724 L 228 738" fill="none" stroke="var(--sk-blue-line)" stroke-width="3.5"/>
    <path d="M 464 794 L 368 794 L 368 788" fill="none" stroke="var(--sk-blue-line)" stroke-width="3.5"/>
    <!-- Terminal posts -->
    <circle cx="446" cy="742" r="4.5" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="2.5"/>
    <circle cx="446" cy="794" r="4.5" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="2.5"/>

    <!-- Step-2-only combining check bracket uniting both lamps (hidden in Step 1) -->
    <g id="why-combine-combine-bridge" opacity="0">
      <rect x="176" y="728" width="244" height="76" rx="38" fill="var(--sk-accent-soft)" stroke="var(--sk-accent)" stroke-width="4"/>
      <line x1="262" y1="766" x2="334" y2="766" stroke="var(--sk-accent)" stroke-width="5"/>
      <circle cx="298" cy="766" r="8" fill="var(--sk-accent)" stroke="var(--sk-navy)" stroke-width="2.5"/>
    </g>

    <!-- Lamp 1 (Vibration channel) -->
    <g id="why-combine-lamp-vib" transform="translate(228 766)">
      <circle cx="0" cy="0" r="30" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="4"/>
      <circle id="why-combine-lamp-vib-halo" cx="0" cy="0" r="22" fill="var(--sk-accent-soft)" stroke="var(--sk-blue-line)" stroke-width="2.5"/>
      <circle id="why-combine-lamp-vib-core" cx="0" cy="0" r="14" fill="var(--sk-accent)"/>
      <circle cx="-5" cy="-5" r="3.5" fill="var(--sk-card)"/>
    </g>

    <!-- Lamp 2 (Oil particles channel) -->
    <g id="why-combine-lamp-oil" transform="translate(368 766)">
      <circle cx="0" cy="0" r="30" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="4"/>
      <circle id="why-combine-lamp-oil-halo" cx="0" cy="0" r="22" fill="var(--sk-accent-soft)" stroke="var(--sk-blue-line)" stroke-width="2.5"/>
      <circle id="why-combine-lamp-oil-core" cx="0" cy="0" r="14" fill="var(--sk-accent)"/>
      <circle cx="-5" cy="-5" r="3.5" fill="var(--sk-card)"/>
    </g>
  </g>

  <!-- Allowed labels only (40px, white plates, inside x 108-1812) -->
  <g id="why-combine-labels" stroke-linecap="round" stroke-linejoin="round">
    <!-- Schematic -->
    <rect x="866" y="240" width="218" height="52" rx="12" fill="var(--sk-card)" stroke="var(--sk-pale-border)" stroke-width="2.5"/>
    <text x="975" y="279" text-anchor="middle" font-family="inherit" font-size="40" font-weight="650" fill="var(--sk-navy)">Schematic</text>

    <!-- Oil particles -->
    <line x1="842" y1="486" x2="862" y2="486" stroke="var(--sk-navy)" stroke-width="3.5"/>
    <rect x="862" y="458" width="246" height="56" rx="12" fill="var(--sk-card)" stroke="var(--sk-pale-border)" stroke-width="2.5"/>
    <text x="985" y="499" text-anchor="middle" font-family="inherit" font-size="40" font-weight="650" fill="var(--sk-navy)">Oil particles</text>

    <!-- Vibration measures -->
    <line x1="1640" y1="296" x2="1640" y2="306" stroke="var(--sk-navy)" stroke-width="3.5"/>
    <rect x="1442" y="240" width="368" height="56" rx="12" fill="var(--sk-card)" stroke="var(--sk-pale-border)" stroke-width="2.5"/>
    <text x="1626" y="281" text-anchor="middle" font-family="inherit" font-size="40" font-weight="650" fill="var(--sk-navy)">Vibration measures</text>
  </g>
</svg>
`;

JavaScript
FILE: scene.js
Scene.register('why-combine', {
  setup(api) {
    const q = (id) => api.slide.querySelector('#why-combine-' + id);

    // Build mathematically exact meshing spur gear tooth paths (module m = 15)
    // Left gear: Z=16, pitch radius 120, phase 0 (tooth centered at 0 deg)
    // Right gear: Z=20, pitch radius 150, phase +9 deg (valley centered at 180 deg)
    function buildSpurGearPath(teeth, modulePx, phaseDeg) {
      const rp = (modulePx * teeth) / 2;
      const ra = rp + 0.85 * modulePx;
      const rr = rp - 1.15 * modulePx;
      const step = (Math.PI * 2) / teeth;
      const phase = (phaseDeg * Math.PI) / 180;
      const pts = [];

      for (let i = 0; i < teeth; i++) {
        const a0 = phase + i * step;
        // Symmetric involute-like trapezoidal profile with fillet clearance
        const aRoot1 = a0 - step * 0.34;
        const aPitch1 = a0 - step * 0.24;
        const aTip1 = a0 - step * 0.14;
        const aTip2 = a0 + step * 0.14;
        const aPitch2 = a0 + step * 0.24;
        const aRoot2 = a0 + step * 0.34;

        pts.push([rr * Math.cos(aRoot1), rr * Math.sin(aRoot1)]);
        pts.push([rp * Math.cos(aPitch1), rp * Math.sin(aPitch1)]);
        pts.push([ra * Math.cos(aTip1), ra * Math.sin(aTip1)]);
        pts.push([ra * Math.cos(aTip2), ra * Math.sin(aTip2)]);
        pts.push([rp * Math.cos(aPitch2), rp * Math.sin(aPitch2)]);
        pts.push([rr * Math.cos(aRoot2), rr * Math.sin(aRoot2)]);
      }

      let d = 'M ' + pts[0][0].toFixed(1) + ' ' + pts[0][1].toFixed(1);
      for (let j = 1; j < pts.length; j++) {
        d += ' L ' + pts[j][0].toFixed(1) + ' ' + pts[j][1].toFixed(1);
      }
      return d + ' Z';
    }

    const leftTeeth = q('gear-left-teeth');
    const rightTeeth = q('gear-right-teeth');
    if (leftTeeth) leftTeeth.setAttribute('d', buildSpurGearPath(16, 15, 0));
    if (rightTeeth) rightTeeth.setAttribute('d', buildSpurGearPath(20, 15, 9));

    // Precompute polyline sampler for smooth particle & signal motion
    function makePolyline(points) {
      const segs = [];
      let total = 0;
      for (let i = 0; i < points.length - 1; i++) {
        const dx = points[i + 1][0] - points[i][0];
        const dy = points[i + 1][1] - points[i][1];
        const len = Math.hypot(dx, dy);
        segs.push({
          x0: points[i][0],
          y0: points[i][1],
          dx,
          dy,
          len,
          start: total,
          nx: len > 0 ? -dy / len : 0,
          ny: len > 0 ? dx / len : 0,
        });
        total += len;
      }
      return {
        total,
        at(u, lateral) {
          const dist = (((u % 1) + 1) % 1) * total;
          for (let i = 0; i < segs.length; i++) {
            const s = segs[i];
            if (dist <= s.start + s.len || i === segs.length - 1) {
              const f = s.len > 0 ? (dist - s.start) / s.len : 0;
              const lat = lateral || 0;
              return {
                x: s.x0 + s.dx * f + s.nx * lat,
                y: s.y0 + s.dy * f + s.ny * lat,
              };
            }
          }
          return { x: points[0][0], y: points[0][1] };
        },
      };
    }

    // Clockwise oil loop polyline: sump -> left -> up -> right -> down into spray
    const oilLoop = makePolyline([
      [1168, 784],
      [818, 784],
      [808, 774],
      [808, 324],
      [818, 314],
      [1430, 314],
      [1440, 324],
      [1440, 378],
    ]);

    // Vibration cable polyline: accelerometer -> right -> bottom -> gauge box upper gland
    const vibCable = makePolyline([
      [1672, 326],
      [1858, 326],
      [1864, 336],
      [1864, 824],
      [1854, 834],
      [542, 834],
      [532, 824],
      [532, 752],
      [522, 742],
      [484, 742],
    ]);

    // Oil sensor cable polyline: sensor ring -> down -> gauge box lower gland
    const oilCable = makePolyline([
      [772, 486],
      [752, 486],
      [746, 494],
      [746, 786],
      [738, 794],
      [484, 794],
    ]);

    const particles = [];
    const particleOffsets = [-4, 3, -2, 4, -3, 2, -4, 3, 0, -3, 4, -1];
    for (let i = 0; i < 12; i++) {
      const el = q('pt-' + i);
      if (el) {
        particles.push({
          el,
          phase: i / 12,
          lat: particleOffsets[i],
        });
      }
    }

    const drops = [];
    const dropSpecs = [
      { x0: 1434, x1: 1424, phase: 0.0 },
      { x0: 1440, x1: 1440, phase: 0.17 },
      { x0: 1446, x1: 1456, phase: 0.34 },
      { x0: 1436, x1: 1429, phase: 0.51 },
      { x0: 1444, x1: 1451, phase: 0.68 },
      { x0: 1440, x1: 1440, phase: 0.85 },
    ];
    for (let i = 0; i < dropSpecs.length; i++) {
      const el = q('drop-' + i);
      if (el) drops.push({ el, ...dropSpecs[i] });
    }

    const vibPulses = [q('vp-0'), q('vp-1'), q('vp-2')].filter(Boolean);
    const oilPulses = [q('op-0'), q('op-1'), q('op-2')].filter(Boolean);

    this._state = {
      step: 1,
      leftRotor: q('gear-left-rotor'),
      rightRotor: q('gear-right-rotor'),
      pumpImpeller: q('pump-impeller'),
      oilFlow: q('oil-flow'),
      oilWave: q('oil-wave'),
      oilSurface: q('oil-surface'),
      pitHalo: q('pit-halo'),
      accelBody: q('accel-body'),
      vibArc1: q('vib-arc-1'),
      vibArc2: q('vib-arc-2'),
      sensorLed: q('sensor-led'),
      lampVibHalo: q('lamp-vib-halo'),
      lampVibCore: q('lamp-vib-core'),
      lampOilHalo: q('lamp-oil-halo'),
      lampOilCore: q('lamp-oil-core'),
      combineBridge: q('combine-bridge'),
      particles,
      drops,
      vibPulses,
      oilPulses,
      oilLoop,
      vibCable,
      oilCable,
    };
  },

  step(n, api) {
    if (this._state) {
      this._state.step = n;
    }
  },

  draw(api, t, dt) {
    const s = this._state;
    if (!s) return;

    // 1. Main motion: counterrotating spur gears with exact 16:20 kinematic ratio
    const omegaLeft = 24; // deg/s clockwise
    const omegaRight = -omegaLeft * (16 / 20); // -19.2 deg/s counter-clockwise
    const angL = (t * omegaLeft) % 360;
    const angR = (t * omegaRight) % 360;
    if (s.leftRotor) s.leftRotor.setAttribute('transform', 'rotate(' + angL.toFixed(2) + ')');
    if (s.rightRotor) s.rightRotor.setAttribute('transform', 'rotate(' + angR.toFixed(2) + ')');

    // Tooth engagement pulse at mesh point (16 teeth * 24 / 360 = 1.0667 Hz)
    const meshFreq = (16 * omegaLeft) / 360;
    const meshBeat = 0.5 + 0.5 * Math.sin(t * Math.PI * 2 * meshFreq);
    if (s.pitHalo) {
      const pitScale = 0.92 + 0.16 * meshBeat;
      s.pitHalo.setAttribute('transform', 'scale(' + pitScale.toFixed(3) + ')');
      s.pitHalo.setAttribute('opacity', (0.45 + 0.45 * meshBeat).toFixed(2));
    }

    // 2. Consequence: clockwise oil circulation, spinning pump impeller, particles, spray, sump wave
    if (s.pumpImpeller) {
      const pumpAng = (t * 115) % 360;
      s.pumpImpeller.setAttribute('transform', 'translate(978 784) rotate(' + pumpAng.toFixed(1) + ')');
    }

    if (s.oilFlow) {
      // Negative dashoffset moves dashes forward along the clockwise path
      const dashOff = -(t * 68) % 42;
      s.oilFlow.setAttribute('stroke-dashoffset', dashOff.toFixed(1));
    }

    // Move tiny dark wear particles clockwise around the oil loop
    let particleInSensor = 0;
    const loopSpeed = 0.085; // full loop every ~11.8 seconds
    for (let i = 0; i < s.particles.length; i++) {
      const p = s.particles[i];
      const u = (p.phase + t * loopSpeed) % 1;
      const pos = s.oilLoop.at(u, p.lat);
      p.el.setAttribute('cx', pos.x.toFixed(1));
      p.el.setAttribute('cy', pos.y.toFixed(1));
      // Check if particle is inside the glass sensor ring (x ~ 808, y between 466 and 506)
      if (Math.abs(pos.x - 808) < 16 && pos.y >= 466 && pos.y <= 506) {
        const proximity = 1 - Math.abs(pos.y - 486) / 20;
        if (proximity > particleInSensor) particleInSensor = proximity;
      }
    }

    if (s.sensorLed) {
      s.sensorLed.setAttribute('opacity', (0.35 + 0.65 * particleInSensor).toFixed(2));
    }

    // Return spray droplets falling from nozzle (y 408) onto meshing gears (y 538)
    for (let i = 0; i < s.drops.length; i++) {
      const d = s.drops[i];
      const u = (d.phase + t * 1.15) % 1;
      const y1 = 408 + u * 124;
      const y2 = y1 + 16;
      const x1 = d.x0 + (d.x1 - d.x0) * u;
      const x2 = d.x0 + (d.x1 - d.x0) * Math.min(1, u + 0.12);
      const op = u < 0.12 ? u / 0.12 : u > 0.85 ? (1 - u) / 0.15 : 1;
      d.el.setAttribute('x1', x1.toFixed(1));
      d.el.setAttribute('y1', y1.toFixed(1));
      d.el.setAttribute('x2', x2.toFixed(1));
      d.el.setAttribute('y2', y2.toFixed(1));
      d.el.setAttribute('opacity', op.toFixed(2));
    }

    // Gentle sump oil surface wave driven by the dipping gear teeth
    if (s.oilWave && s.oilSurface) {
      const w1 = Math.sin(t * 2.4) * 3.5;
      const w2 = Math.cos(t * 2.4 + 1.1) * 3.5;
      const wavePath =
        'M 1152 ' + (716 + w1).toFixed(1) +
        ' Q 1232 ' + (711 - w2).toFixed(1) + ' 1312 ' + (716 + w2).toFixed(1) +
        ' T 1472 ' + (716 - w1).toFixed(1) +
        ' T 1632 ' + (716 + w1).toFixed(1) +
        ' T 1790 ' + (716 - w2).toFixed(1);
      s.oilSurface.setAttribute('d', wavePath);
      s.oilWave.setAttribute('d', wavePath + ' L 1790 796 L 1152 796 Z');
    }

    // 3. Quiet secondary motion: accelerometer tremor and dual cable signal pulses
    if (s.accelBody) {
      const tremor = Math.sin(t * 28) * (0.4 + 0.65 * meshBeat);
      s.accelBody.setAttribute('transform', 'translate(0 ' + tremor.toFixed(2) + ')');
    }
    if (s.vibArc1 && s.vibArc2) {
      const arcPhase = (t * meshFreq) % 1;
      s.vibArc1.setAttribute('opacity', (0.25 + 0.75 * Math.sin(arcPhase * Math.PI)).toFixed(2));
      const arcPhase2 = (t * meshFreq + 0.35) % 1;
      s.vibArc2.setAttribute('opacity', (0.15 + 0.65 * Math.sin(arcPhase2 * Math.PI)).toFixed(2));
    }

    // Pulses traveling along vibration cable into gauge box
    const vibSpeed = 0.19;
    let vibArrive = 0;
    for (let i = 0; i < s.vibPulses.length; i++) {
      const u = (t * vibSpeed + i / s.vibPulses.length) % 1;
      const pos = s.vibCable.at(u, 0);
      const el = s.vibPulses[i];
      el.setAttribute('cx', pos.x.toFixed(1));
      el.setAttribute('cy', pos.y.toFixed(1));
      const fade = u < 0.04 ? u / 0.04 : u > 0.94 ? (1 - u) / 0.06 : 1;
      el.setAttribute('opacity', fade.toFixed(2));
      if (u > 0.86) vibArrive = Math.max(vibArrive, (u - 0.86) / 0.14);
    }

    // Pulses traveling along oil sensor cable into gauge box
    const oilCableSpeed = 0.24;
    let oilArrive = 0;
    for (let i = 0; i < s.oilPulses.length; i++) {
      const u = (t * oilCableSpeed + i / s.oilPulses.length) % 1;
      const pos = s.oilCable.at(u, 0);
      const el = s.oilPulses[i];
      el.setAttribute('cx', pos.x.toFixed(1));
      el.setAttribute('cy', pos.y.toFixed(1));
      const fade = u < 0.05 ? u / 0.05 : u > 0.93 ? (1 - u) / 0.07 : 1;
      el.setAttribute('opacity', fade.toFixed(2));
      if (u > 0.84) oilArrive = Math.max(oilArrive, (u - 0.84) / 0.16);
    }

    // Step 2 smooth reveal of combining check bridge (strictly hidden in Step 1)
    let combineMix = 0;
    if (s.step >= 2) {
      const elapsed = Math.max(0, t - (api.stepStarted || 0));
      const raw = Math.min(1, elapsed / 0.65);
      combineMix = raw * raw * (3 - 2 * raw); // smoothstep
    }

    if (s.combineBridge) {
      s.combineBridge.setAttribute('opacity', combineMix.toFixed(3));
    }

    // Dual indicator lamps on the gauge box (no values, purely connected observation lamps)
    const vibGlow = 0.35 + 0.45 * Math.max(vibArrive, 0.3 * meshBeat) + 0.2 * combineMix;
    const oilGlow = 0.35 + 0.45 * Math.max(oilArrive, 0.45 * particleInSensor) + 0.2 * combineMix;

    if (s.lampVibCore && s.lampVibHalo) {
      s.lampVibCore.setAttribute('opacity', Math.min(1, vibGlow).toFixed(2));
      s.lampVibHalo.setAttribute('opacity', (0.3 + 0.55 * Math.min(1, vibGlow)).toFixed(2));
    }
    if (s.lampOilCore && s.lampOilHalo) {
      s.lampOilCore.setAttribute('opacity', Math.min(1, oilGlow).toFixed(2));
      s.lampOilHalo.setAttribute('opacity', (0.3 + 0.55 * Math.min(1, oilGlow)).toFixed(2));
    }
  },

  dispose() {
    this._state = null;
  },
});

JSON