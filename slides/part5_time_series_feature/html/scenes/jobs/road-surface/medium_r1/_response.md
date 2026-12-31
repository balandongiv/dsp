JavaScript
FILE: scene.svg.js
const ART = `<svg viewBox="0 236 1920 628" width="1920" height="628" xmlns="http://www.w3.org/2000/svg">
  <defs>
    <clipPath id="road-surface-clip-scene">
      <rect x="0" y="236" width="1920" height="628"/>
    </clipPath>
    <clipPath id="road-surface-clip-wall">
      <rect x="0" y="236" width="1920" height="519"/>
    </clipPath>
    <g id="road-surface-wall-tile">
      <g id="road-surface-wall-wainscot">
        <rect x="0" y="616" width="1920" height="139" fill="var(--sk-pale)"/>
        <rect x="0" y="610" width="1920" height="10" fill="var(--sk-pale-strong)" stroke="var(--sk-pale-border)" stroke-width="2"/>
        <rect x="0" y="736" width="1920" height="19" fill="var(--sk-pale-strong)" stroke="var(--sk-pale-border)" stroke-width="2"/>
        <line x1="0" y1="676" x2="1920" y2="676" stroke="var(--sk-pale-border)" stroke-width="1.5" stroke-dasharray="18 14"/>
      </g>
      <g id="road-surface-wall-pilasters">
        <rect x="108" y="368" width="38" height="387" fill="var(--sk-pale-strong)" stroke="var(--sk-pale-border)" stroke-width="2.5"/>
        <rect x="98" y="734" width="58" height="21" rx="3" fill="var(--sk-pale)" stroke="var(--sk-pale-border)" stroke-width="2.5"/>
        <circle cx="110" cy="744" r="3" fill="var(--sk-pale-border)"/>
        <circle cx="144" cy="744" r="3" fill="var(--sk-pale-border)"/>
        <rect x="748" y="368" width="38" height="387" fill="var(--sk-pale-strong)" stroke="var(--sk-pale-border)" stroke-width="2.5"/>
        <rect x="738" y="734" width="58" height="21" rx="3" fill="var(--sk-pale)" stroke="var(--sk-pale-border)" stroke-width="2.5"/>
        <circle cx="750" cy="744" r="3" fill="var(--sk-pale-border)"/>
        <circle cx="784" cy="744" r="3" fill="var(--sk-pale-border)"/>
        <rect x="1388" y="368" width="38" height="387" fill="var(--sk-pale-strong)" stroke="var(--sk-pale-border)" stroke-width="2.5"/>
        <rect x="1378" y="734" width="58" height="21" rx="3" fill="var(--sk-pale)" stroke="var(--sk-pale-border)" stroke-width="2.5"/>
        <circle cx="1390" cy="744" r="3" fill="var(--sk-pale-border)"/>
        <circle cx="1424" cy="744" r="3" fill="var(--sk-pale-border)"/>
      </g>
      <g id="road-surface-wall-win-1">
        <rect x="216" y="388" width="462" height="176" rx="4" fill="var(--sk-card)" stroke="var(--sk-pale-border)" stroke-width="3"/>
        <rect x="228" y="400" width="438" height="152" fill="var(--sk-pale)" stroke="var(--sk-pale-border)" stroke-width="2"/>
        <rect x="234" y="406" width="136" height="66" fill="var(--sk-card)"/>
        <rect x="379" y="406" width="136" height="66" fill="var(--sk-card)"/>
        <rect x="524" y="406" width="136" height="66" fill="var(--sk-card)"/>
        <rect x="234" y="480" width="136" height="66" fill="var(--sk-card)"/>
        <rect x="379" y="480" width="136" height="66" fill="var(--sk-card)"/>
        <rect x="524" y="480" width="136" height="66" fill="var(--sk-card)"/>
        <line x1="374" y1="400" x2="374" y2="552" stroke="var(--sk-pale-border)" stroke-width="3"/>
        <line x1="519" y1="400" x2="519" y2="552" stroke="var(--sk-pale-border)" stroke-width="3"/>
        <line x1="228" y1="476" x2="666" y2="476" stroke="var(--sk-pale-border)" stroke-width="3"/>
        <rect x="206" y="562" width="482" height="12" rx="3" fill="var(--sk-pale-strong)" stroke="var(--sk-pale-border)" stroke-width="2.5"/>
        <rect x="441" y="544" width="12" height="6" rx="2" fill="var(--sk-pale-border)"/>
      </g>
      <g id="road-surface-wall-win-2">
        <rect x="1486" y="388" width="366" height="176" rx="4" fill="var(--sk-card)" stroke="var(--sk-pale-border)" stroke-width="3"/>
        <rect x="1498" y="400" width="342" height="152" fill="var(--sk-pale)" stroke="var(--sk-pale-border)" stroke-width="2"/>
        <rect x="1504" y="406" width="104" height="66" fill="var(--sk-card)"/>
        <rect x="1617" y="406" width="104" height="66" fill="var(--sk-card)"/>
        <rect x="1730" y="406" width="104" height="66" fill="var(--sk-card)"/>
        <rect x="1504" y="480" width="104" height="66" fill="var(--sk-card)"/>
        <rect x="1617" y="480" width="104" height="66" fill="var(--sk-card)"/>
        <rect x="1730" y="480" width="104" height="66" fill="var(--sk-card)"/>
        <line x1="1612" y1="400" x2="1612" y2="552" stroke="var(--sk-pale-border)" stroke-width="3"/>
        <line x1="1725" y1="400" x2="1725" y2="552" stroke="var(--sk-pale-border)" stroke-width="3"/>
        <line x1="1498" y1="476" x2="1840" y2="476" stroke="var(--sk-pale-border)" stroke-width="3"/>
        <rect x="1476" y="562" width="386" height="12" rx="3" fill="var(--sk-pale-strong)" stroke="var(--sk-pale-border)" stroke-width="2.5"/>
      </g>
      <g id="road-surface-wall-shelves">
        <rect x="854" y="486" width="468" height="10" rx="2" fill="var(--sk-pale-strong)" stroke="var(--sk-pale-border)" stroke-width="2.5"/>
        <polygon points="886,496 886,522 912,496" fill="var(--sk-pale-strong)" stroke="var(--sk-pale-border)" stroke-width="2" stroke-linejoin="round"/>
        <polygon points="1290,496 1290,522 1264,496" fill="var(--sk-pale-strong)" stroke="var(--sk-pale-border)" stroke-width="2" stroke-linejoin="round"/>
        <rect x="876" y="440" width="76" height="46" rx="3" fill="var(--sk-card)" stroke="var(--sk-pale-border)" stroke-width="2.5"/>
        <rect x="896" y="454" width="36" height="12" rx="2" fill="var(--sk-pale)" stroke="var(--sk-pale-border)" stroke-width="1.8"/>
        <rect x="966" y="440" width="76" height="46" rx="3" fill="var(--sk-pale)" stroke="var(--sk-pale-border)" stroke-width="2.5"/>
        <rect x="986" y="454" width="36" height="12" rx="2" fill="var(--sk-card)" stroke="var(--sk-pale-border)" stroke-width="1.8"/>
        <rect x="1076" y="452" width="110" height="34" rx="4" fill="var(--sk-pale-strong)" stroke="var(--sk-pale-border)" stroke-width="2.5"/>
        <path d="M1112 452 V442 H1150 V452" fill="none" stroke="var(--sk-pale-border)" stroke-width="2.5" stroke-linejoin="round"/>
        <line x1="1076" y1="466" x2="1186" y2="466" stroke="var(--sk-pale-border)" stroke-width="2"/>
        <rect x="1222" y="450" width="40" height="36" rx="4" fill="var(--sk-card)" stroke="var(--sk-pale-border)" stroke-width="2.5"/>
        <path d="M1242 450 L1254 426 L1260 428 L1248 450" fill="var(--sk-pale-strong)" stroke="var(--sk-pale-border)" stroke-width="2" stroke-linejoin="round"/>
        <path d="M1262 458 C1274 458 1274 476 1262 476" fill="none" stroke="var(--sk-pale-border)" stroke-width="2.5"/>
        <rect x="854" y="558" width="468" height="10" rx="2" fill="var(--sk-pale-strong)" stroke="var(--sk-pale-border)" stroke-width="2.5"/>
        <polygon points="886,568 886,594 912,568" fill="var(--sk-pale-strong)" stroke="var(--sk-pale-border)" stroke-width="2" stroke-linejoin="round"/>
        <polygon points="1290,568 1290,594 1264,568" fill="var(--sk-pale-strong)" stroke="var(--sk-pale-border)" stroke-width="2" stroke-linejoin="round"/>
        <rect x="884" y="520" width="94" height="38" rx="3" fill="var(--sk-pale)" stroke="var(--sk-pale-border)" stroke-width="2.5"/>
        <line x1="884" y1="534" x2="978" y2="534" stroke="var(--sk-pale-border)" stroke-width="2"/>
        <rect x="996" y="528" width="84" height="30" rx="3" fill="var(--sk-card)" stroke="var(--sk-pale-border)" stroke-width="2.5"/>
        <rect x="1116" y="538" width="164" height="20" rx="10" fill="var(--sk-card)" stroke="var(--sk-pale-border)" stroke-width="2.5"/>
        <ellipse cx="1126" cy="548" rx="5" ry="10" fill="var(--sk-pale)" stroke="var(--sk-pale-border)" stroke-width="2"/>
      </g>
      <g id="road-surface-wall-conduit">
        <line x1="0" y1="598" x2="1920" y2="598" stroke="var(--sk-pale-border)" stroke-width="4"/>
        <rect x="434" y="586" width="28" height="24" rx="4" fill="var(--sk-card)" stroke="var(--sk-pale-border)" stroke-width="2.5"/>
        <circle cx="448" cy="598" r="4" fill="var(--sk-pale-strong)" stroke="var(--sk-pale-border)" stroke-width="1.8"/>
        <rect x="1084" y="586" width="28" height="24" rx="4" fill="var(--sk-card)" stroke="var(--sk-pale-border)" stroke-width="2.5"/>
        <circle cx="1098" cy="598" r="4" fill="var(--sk-pale-strong)" stroke="var(--sk-pale-border)" stroke-width="1.8"/>
        <rect x="1654" y="586" width="28" height="24" rx="4" fill="var(--sk-card)" stroke="var(--sk-pale-border)" stroke-width="2.5"/>
        <circle cx="1668" cy="598" r="4" fill="var(--sk-pale-strong)" stroke="var(--sk-pale-border)" stroke-width="1.8"/>
      </g>
    </g>
  </defs>

  <g clip-path="url(#road-surface-clip-scene)">
    <g id="road-surface-wall-layer" clip-path="url(#road-surface-clip-wall)">
      <rect x="0" y="236" width="1920" height="519" fill="#f2f6fb"/>
      <g id="road-surface-wall-track">
        <use href="#road-surface-wall-tile" x="0" y="0"/>
        <use href="#road-surface-wall-tile" x="1920" y="0"/>
      </g>
    </g>

    <g id="road-surface-floor-layer">
      <path id="road-surface-floor-slab" d="M -16 755 L 1936 755 L 1936 864 L -16 864 Z" fill="var(--sk-pale-strong)"/>
      <rect x="0" y="838" width="1920" height="26" fill="var(--sk-pale)"/>
      <line x1="0" y1="838" x2="1920" y2="838" stroke="var(--sk-pale-border)" stroke-width="2"/>
      <g id="road-surface-floor-joints"></g>
      <path id="road-surface-floor-ridge-band" d="M -100 900" fill="var(--sk-pale-border)"/>
      <line id="road-surface-floor-ridge-base" x1="-100" y1="755" x2="-100" y2="755" stroke="var(--sk-blue-line)" stroke-width="2.5" stroke-dasharray="10 8"/>
      <path id="road-surface-floor-top" d="M -16 755 L 1936 755" fill="none" stroke="var(--sk-navy)" stroke-width="4.5" stroke-linecap="round" stroke-linejoin="round"/>

      <g id="road-surface-label-smooth" transform="translate(680 814)">
        <rect x="-142" y="-30" width="284" height="58" rx="10" fill="var(--sk-card)" stroke="var(--sk-blue-line)" stroke-width="2.5"/>
        <text x="0" y="13" text-anchor="middle" font-family="inherit" font-size="40" font-weight="650" fill="var(--sk-navy)">Smooth floor</text>
      </g>
      <g id="road-surface-label-rough" transform="translate(1520 814)">
        <rect x="-126" y="-30" width="252" height="58" rx="10" fill="var(--sk-card)" stroke="var(--sk-blue-line)" stroke-width="2.5"/>
        <text x="0" y="13" text-anchor="middle" font-family="inherit" font-size="40" font-weight="650" fill="var(--sk-navy)">Rough floor</text>
      </g>
    </g>

    <ellipse id="road-surface-cart-shadow" cx="840" cy="757" rx="236" ry="11" fill="var(--sk-pale-border)" opacity="0.58"/>

    <g id="road-surface-cart-root">
      <g id="road-surface-spring-rear" transform="translate(700 636)">
        <rect x="-6" y="0" width="12" height="31" rx="3" fill="var(--sk-pale-strong)" stroke="var(--sk-blue-line)" stroke-width="2"/>
        <path d="M -15 3 L 15 8 L -15 13 L 15 18 L -15 23 L 15 28" fill="none" stroke="var(--sk-navy)" stroke-width="4.5" stroke-linecap="round" stroke-linejoin="round"/>
        <path d="M -15 3 L 15 8 L -15 13 L 15 18 L -15 23 L 15 28" fill="none" stroke="var(--sk-blue-line)" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"/>
      </g>
      <g id="road-surface-spring-front" transform="translate(980 636)">
        <rect x="-6" y="0" width="12" height="31" rx="3" fill="var(--sk-pale-strong)" stroke="var(--sk-blue-line)" stroke-width="2"/>
        <path d="M -15 3 L 15 8 L -15 13 L 15 18 L -15 23 L 15 28" fill="none" stroke="var(--sk-navy)" stroke-width="4.5" stroke-linecap="round" stroke-linejoin="round"/>
        <path d="M -15 3 L 15 8 L -15 13 L 15 18 L -15 23 L 15 28" fill="none" stroke="var(--sk-blue-line)" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"/>
      </g>

      <g id="road-surface-chassis">
        <g id="road-surface-box-back">
          <rect x="614" y="546" width="456" height="74" rx="4" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="3.5"/>
          <line x1="616" y1="572" x2="1068" y2="572" stroke="var(--sk-pale-border)" stroke-width="2"/>
          <line x1="616" y1="596" x2="1068" y2="596" stroke="var(--sk-pale-border)" stroke-width="2"/>
        </g>

        <g id="road-surface-crate-1">
          <rect x="638" y="470" width="150" height="94" rx="5" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="4" stroke-linejoin="round"/>
          <rect x="652" y="484" width="122" height="66" rx="2" fill="var(--sk-pale)" stroke="var(--sk-blue-line)" stroke-width="2.5"/>
          <polygon points="656,548 656,536 758,486 770,486 770,498 668,548" fill="var(--sk-card)" stroke="var(--sk-blue-line)" stroke-width="2.5" stroke-linejoin="round"/>
          <rect x="692" y="492" width="42" height="11" rx="5" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="2"/>
          <rect x="638" y="470" width="18" height="18" rx="3" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="2.5"/>
          <rect x="770" y="470" width="18" height="18" rx="3" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="2.5"/>
          <circle cx="647" cy="479" r="2.5" fill="var(--sk-card)"/>
          <circle cx="779" cy="479" r="2.5" fill="var(--sk-card)"/>
          <circle cx="647" cy="554" r="2.5" fill="var(--sk-navy)"/>
          <circle cx="779" cy="554" r="2.5" fill="var(--sk-navy)"/>
        </g>

        <g id="road-surface-crate-2">
          <rect x="802" y="488" width="138" height="76" rx="5" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="4" stroke-linejoin="round"/>
          <rect x="814" y="499" width="114" height="54" rx="2" fill="var(--sk-pale)" stroke="var(--sk-blue-line)" stroke-width="2.2"/>
          <line x1="814" y1="517" x2="928" y2="517" stroke="var(--sk-pale-border)" stroke-width="2.2"/>
          <line x1="814" y1="535" x2="928" y2="535" stroke="var(--sk-pale-border)" stroke-width="2.2"/>
          <rect x="862" y="488" width="18" height="76" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="2.5"/>
          <rect x="859" y="514" width="24" height="14" rx="3" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="2.2"/>
          <rect x="802" y="488" width="16" height="16" rx="3" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="2.2"/>
          <rect x="924" y="488" width="16" height="16" rx="3" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="2.2"/>
          <circle cx="810" cy="496" r="2.3" fill="var(--sk-card)"/>
          <circle cx="932" cy="496" r="2.3" fill="var(--sk-card)"/>
        </g>

        <g id="road-surface-handle">
          <path d="M 612 624 L 584 522 C 580 506 568 500 552 500 L 530 500" fill="none" stroke="var(--sk-navy)" stroke-width="11" stroke-linecap="round" stroke-linejoin="round"/>
          <path d="M 612 624 L 584 522 C 580 506 568 500 552 500 L 530 500" fill="none" stroke="var(--sk-blue-mid)" stroke-width="5" stroke-linecap="round" stroke-linejoin="round"/>
          <line x1="612" y1="566" x2="588" y2="538" stroke="var(--sk-navy)" stroke-width="7" stroke-linecap="round"/>
          <line x1="612" y1="566" x2="588" y2="538" stroke="var(--sk-blue-line)" stroke-width="2.8" stroke-linecap="round"/>
          <rect x="518" y="492" width="44" height="16" rx="8" fill="var(--sk-blue-deep)" stroke="var(--sk-navy)" stroke-width="3.5"/>
          <line x1="530" y1="494" x2="530" y2="506" stroke="var(--sk-blue-line)" stroke-width="2"/>
          <line x1="540" y1="494" x2="540" y2="506" stroke="var(--sk-blue-line)" stroke-width="2"/>
          <line x1="550" y1="494" x2="550" y2="506" stroke="var(--sk-blue-line)" stroke-width="2"/>
          <polygon points="598,622 620,622 620,596 604,602" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="3" stroke-linejoin="round"/>
          <circle cx="611" cy="613" r="3" fill="var(--sk-pale)"/>
        </g>

        <g id="road-surface-wooden-box">
          <rect x="610" y="552" width="464" height="68" rx="4" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="4" stroke-linejoin="round"/>
          <rect x="612" y="575" width="460" height="22" fill="var(--sk-pale-strong)"/>
          <line x1="612" y1="575" x2="1072" y2="575" stroke="var(--sk-blue-line)" stroke-width="2.5"/>
          <line x1="612" y1="597" x2="1072" y2="597" stroke="var(--sk-blue-line)" stroke-width="2.5"/>
          <line x1="646" y1="564" x2="704" y2="564" stroke="var(--sk-pale-border)" stroke-width="2" stroke-linecap="round"/>
          <line x1="812" y1="586" x2="884" y2="586" stroke="var(--sk-pale-border)" stroke-width="2" stroke-linecap="round"/>
          <line x1="956" y1="608" x2="1028" y2="608" stroke="var(--sk-pale-border)" stroke-width="2" stroke-linecap="round"/>
          <rect x="604" y="544" width="476" height="11" rx="4" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="3.5"/>
          <rect x="618" y="553" width="18" height="67" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="3"/>
          <rect x="758" y="553" width="18" height="67" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="3"/>
          <rect x="904" y="553" width="18" height="67" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="3"/>
          <rect x="1048" y="553" width="18" height="67" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="3"/>
          <circle cx="627" cy="564" r="3" fill="var(--sk-card)"/>
          <circle cx="627" cy="586" r="3" fill="var(--sk-card)"/>
          <circle cx="627" cy="608" r="3" fill="var(--sk-card)"/>
          <circle cx="767" cy="564" r="3" fill="var(--sk-card)"/>
          <circle cx="767" cy="586" r="3" fill="var(--sk-card)"/>
          <circle cx="767" cy="608" r="3" fill="var(--sk-card)"/>
          <circle cx="913" cy="564" r="3" fill="var(--sk-card)"/>
          <circle cx="913" cy="586" r="3" fill="var(--sk-card)"/>
          <circle cx="913" cy="608" r="3" fill="var(--sk-card)"/>
          <circle cx="1057" cy="564" r="3" fill="var(--sk-card)"/>
          <circle cx="1057" cy="586" r="3" fill="var(--sk-card)"/>
          <circle cx="1057" cy="608" r="3" fill="var(--sk-card)"/>
        </g>

        <g id="road-surface-chassis-frame">
          <rect x="596" y="620" width="492" height="20" rx="5" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="4" stroke-linejoin="round"/>
          <rect x="598" y="632" width="488" height="7" fill="var(--sk-blue-deep)"/>
          <rect x="1088" y="618" width="16" height="24" rx="5" fill="var(--sk-navy)"/>
          <rect x="676" y="638" width="48" height="10" rx="3" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="3"/>
          <rect x="956" y="638" width="48" height="10" rx="3" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="3"/>
          <circle cx="614" cy="628" r="3" fill="var(--sk-pale)"/>
          <circle cx="654" cy="628" r="3" fill="var(--sk-pale)"/>
          <circle cx="700" cy="628" r="3" fill="var(--sk-pale)"/>
          <circle cx="767" cy="628" r="3" fill="var(--sk-pale)"/>
          <circle cx="840" cy="628" r="3" fill="var(--sk-pale)"/>
          <circle cx="913" cy="628" r="3" fill="var(--sk-pale)"/>
          <circle cx="980" cy="628" r="3" fill="var(--sk-pale)"/>
          <circle cx="1032" cy="628" r="3" fill="var(--sk-pale)"/>
          <circle cx="1072" cy="628" r="3" fill="var(--sk-pale)"/>
        </g>
      </g>

      <g id="road-surface-axle-rear" transform="translate(700 691)">
        <g id="road-surface-wheel-rear">
          <circle cx="0" cy="0" r="64" fill="var(--sk-blue-deep)" stroke="var(--sk-navy)" stroke-width="4.5"/>
          <circle cx="0" cy="0" r="52" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="3.5"/>
          <circle cx="0" cy="0" r="44" fill="var(--sk-card)" stroke="var(--sk-blue-line)" stroke-width="2.5"/>
          <line x1="-44" y1="0" x2="44" y2="0" stroke="var(--sk-blue-line)" stroke-width="4" stroke-linecap="round"/>
          <line x1="0" y1="-44" x2="0" y2="44" stroke="var(--sk-blue-line)" stroke-width="4" stroke-linecap="round"/>
          <line x1="-31" y1="-31" x2="31" y2="31" stroke="var(--sk-blue-line)" stroke-width="4" stroke-linecap="round"/>
          <line x1="-31" y1="31" x2="31" y2="-31" stroke="var(--sk-blue-line)" stroke-width="4" stroke-linecap="round"/>
          <circle cx="0" cy="0" r="18" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="3.5"/>
          <path d="M 0 0 L 11 -14 A 18 18 0 0 1 18 0 Z" fill="var(--sk-accent-soft)"/>
          <polygon points="0,-6 44,-7 44,7 0,6" fill="var(--sk-accent)" stroke="var(--sk-navy)" stroke-width="2.5" stroke-linejoin="round"/>
          <circle cx="0" cy="0" r="10" fill="var(--sk-accent)" stroke="var(--sk-navy)" stroke-width="3"/>
          <circle cx="0" cy="0" r="3.5" fill="var(--sk-card)"/>
          <circle cx="-11" cy="-9" r="2.2" fill="var(--sk-navy)"/>
          <circle cx="-11" cy="9" r="2.2" fill="var(--sk-navy)"/>
          <circle cx="0" cy="-13" r="2.2" fill="var(--sk-navy)"/>
          <circle cx="0" cy="13" r="2.2" fill="var(--sk-navy)"/>
        </g>
        <path d="M -18 -24 H 18 V -14 L 11 -10 H -11 L -18 -14 Z" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="3" stroke-linejoin="round"/>
        <circle cx="-11" cy="-19" r="2.2" fill="var(--sk-card)"/>
        <circle cx="11" cy="-19" r="2.2" fill="var(--sk-card)"/>
      </g>

      <g id="road-surface-axle-front" transform="translate(980 691)">
        <g id="road-surface-wheel-front">
          <circle cx="0" cy="0" r="64" fill="var(--sk-blue-deep)" stroke="var(--sk-navy)" stroke-width="4.5"/>
          <circle cx="0" cy="0" r="52" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="3.5"/>
          <circle cx="0" cy="0" r="44" fill="var(--sk-card)" stroke="var(--sk-blue-line)" stroke-width="2.5"/>
          <line x1="-44" y1="0" x2="44" y2="0" stroke="var(--sk-blue-line)" stroke-width="4" stroke-linecap="round"/>
          <line x1="0" y1="-44" x2="0" y2="44" stroke="var(--sk-blue-line)" stroke-width="4" stroke-linecap="round"/>
          <line x1="-31" y1="-31" x2="31" y2="31" stroke="var(--sk-blue-line)" stroke-width="4" stroke-linecap="round"/>
          <line x1="-31" y1="31" x2="31" y2="-31" stroke="var(--sk-blue-line)" stroke-width="4" stroke-linecap="round"/>
          <circle cx="0" cy="0" r="18" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="3.5"/>
          <path d="M 0 0 L 11 -14 A 18 18 0 0 1 18 0 Z" fill="var(--sk-accent-soft)"/>
          <polygon points="0,-6 44,-7 44,7 0,6" fill="var(--sk-accent)" stroke="var(--sk-navy)" stroke-width="2.5" stroke-linejoin="round"/>
          <circle cx="0" cy="0" r="10" fill="var(--sk-accent)" stroke="var(--sk-navy)" stroke-width="3"/>
          <circle cx="0" cy="0" r="3.5" fill="var(--sk-card)"/>
          <circle cx="-11" cy="-9" r="2.2" fill="var(--sk-navy)"/>
          <circle cx="-11" cy="9" r="2.2" fill="var(--sk-navy)"/>
          <circle cx="0" cy="-13" r="2.2" fill="var(--sk-navy)"/>
          <circle cx="0" cy="13" r="2.2" fill="var(--sk-navy)"/>
        </g>
        <path d="M -18 -24 H 18 V -14 L 11 -10 H -11 L -18 -14 Z" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="3" stroke-linejoin="round"/>
        <circle cx="-11" cy="-19" r="2.2" fill="var(--sk-card)"/>
        <circle cx="11" cy="-19" r="2.2" fill="var(--sk-card)"/>
      </g>
    </g>

    <g id="road-surface-label-cart">
      <line id="road-surface-cart-leader" x1="1136" y1="612" x2="1006" y2="680" stroke="var(--sk-accent)" stroke-width="3.5" stroke-linecap="round"/>
      <circle id="road-surface-cart-dot" cx="1006" cy="680" r="6" fill="var(--sk-accent)" stroke="var(--sk-navy)" stroke-width="2.5"/>
      <rect x="1136" y="582" width="234" height="58" rx="11" fill="var(--sk-card)" stroke="var(--sk-accent)" stroke-width="3"/>
      <text x="1253" y="625" text-anchor="middle" font-family="inherit" font-size="40" font-weight="650" fill="var(--sk-navy)">Same cart</text>
    </g>
  </g>
</svg>`;

JavaScript
FILE: scene.js
Scene.register('road-surface', {
  setup(api) {
    const svgNS = 'http://www.w3.org/2000/svg';
    const root = api.slide;
    const q = (id) => root.querySelector('#road-surface-' + id);

    this.els = {
      wallTrack: q('wall-track'),
      floorSlab: q('floor-slab'),
      floorTop: q('floor-top'),
      floorRidgeBand: q('floor-ridge-band'),
      floorRidgeBase: q('floor-ridge-base'),
      floorJoints: q('floor-joints'),
      labelSmooth: q('label-smooth'),
      labelRough: q('label-rough'),
      shadow: q('cart-shadow'),
      springRear: q('spring-rear'),
      springFront: q('spring-front'),
      chassis: q('chassis'),
      crate1: q('crate-1'),
      crate2: q('crate-2'),
      axleRear: q('axle-rear'),
      axleFront: q('axle-front'),
      wheelRear: q('wheel-rear'),
      wheelFront: q('wheel-front'),
      cartLeader: q('cart-leader'),
      cartDot: q('cart-dot'),
    };

    // Build repeating concrete expansion joints and aggregate marks once
    const jointsG = this.els.floorJoints;
    if (jointsG && jointsG.childNodes.length === 0) {
      const tileW = 240;
      for (let i = 0; i < 10; i++) {
        const bx = i * tileW;
        const seam = document.createElementNS(svgNS, 'line');
        seam.setAttribute('x1', String(bx));
        seam.setAttribute('y1', '756');
        seam.setAttribute('x2', String(bx));
        seam.setAttribute('y2', '838');
        seam.setAttribute('stroke', 'var(--sk-pale-border)');
        seam.setAttribute('stroke-width', '2');
        jointsG.appendChild(seam);

        const dash1 = document.createElementNS(svgNS, 'line');
        dash1.setAttribute('x1', String(bx + 42));
        dash1.setAttribute('y1', '774');
        dash1.setAttribute('x2', String(bx + 76));
        dash1.setAttribute('y2', '774');
        dash1.setAttribute('stroke', 'var(--sk-pale-border)');
        dash1.setAttribute('stroke-width', '2');
        dash1.setAttribute('stroke-linecap', 'round');
        jointsG.appendChild(dash1);

        const dash2 = document.createElementNS(svgNS, 'line');
        dash2.setAttribute('x1', String(bx + 148));
        dash2.setAttribute('y1', '802');
        dash2.setAttribute('x2', String(bx + 174));
        dash2.setAttribute('y2', '802');
        dash2.setAttribute('stroke', 'var(--sk-pale-border)');
        dash2.setAttribute('stroke-width', '2');
        dash2.setAttribute('stroke-linecap', 'round');
        jointsG.appendChild(dash2);

        const dot = document.createElementNS(svgNS, 'circle');
        dot.setAttribute('cx', String(bx + 110));
        dot.setAttribute('cy', '786');
        dot.setAttribute('r', '2.5');
        dot.setAttribute('fill', 'var(--sk-pale-border)');
        jointsG.appendChild(dot);
      }
    }

    // Physical constants
    this.V = 150;          // Cart forward speed (px/s)
    this.V_BG = 36;        // Background wall parallax speed (px/s)
    this.R = 64;           // Wheel radius (px)
    this.X_REAR = 700;     // Rear axle nominal x
    this.X_FRONT = 980;    // Front axle nominal x
    this.Y_FLOOR = 755;    // Smooth floor surface y
    this.Y_AXLE = 691;     // Nominal axle y (Y_FLOOR - R)
    this.P = 76;           // Ridge wavelength (px)
    this.A = 14;           // Ridge height (px)

    this.currentStep = 1;
    this.step1Start = 0;
    this.roughStart = this.X_FRONT + this.V * 2.0; // First ridge arrives ~2s into step 1
    this.roughEnd = Infinity;
  },

  step(n, api) {
    const t0 = typeof api.stepStarted === 'number' ? api.stepStarted : 0;
    this.currentStep = n;

    if (n <= 1) {
      this.step1Start = t0;
      this.roughStart = this.X_FRONT + this.V * (t0 + 2.0);
      this.roughEnd = Infinity;
    } else {
      // Smoothly end the ridged stretch just ahead of the front wheel,
      // snapped to an integer number of ridge periods so the last ridge closes cleanly.
      const targetEnd = this.X_FRONT + this.V * (t0 + 1.15);
      if (!isFinite(this.roughStart) || this.roughStart > targetEnd - this.P * 8) {
        this.roughStart = targetEnd - this.P * 14;
      }
      const periods = Math.max(8, Math.round((targetEnd - this.roughStart) / this.P));
      this.roughEnd = this.roughStart + periods * this.P;
    }
  },

  ridgeHeight(worldX) {
    if (worldX <= this.roughStart || worldX >= this.roughEnd) return 0;
    const phase = ((worldX - this.roughStart) % this.P) / this.P;
    return this.A * (0.5 - 0.5 * Math.cos(2 * Math.PI * phase));
  },

  wheelLift(screenX, worldOffset) {
    const wx = screenX + worldOffset;
    if (wx + 24 <= this.roughStart || wx - 24 >= this.roughEnd) return 0;
    let best = 0;
    const R = this.R;
    for (let dx = -20; dx <= 20; dx += 10) {
      const h = this.ridgeHeight(wx + dx);
      if (h > 0) {
        const drop = R - Math.sqrt(R * R - dx * dx);
        const lift = h - drop;
        if (lift > best) best = lift;
      }
    }
    return best;
  },

  sprungEndOffset(screenX, worldOffset) {
    const wx = screenX + worldOffset;
    const P = this.P;
    const wf = (2 * Math.PI * this.V) / P; // Ridge excitation angular frequency

    if (wx <= this.roughStart) {
      return { y: 0, energy: 0 };
    }

    if (wx <= this.roughEnd) {
      const distIn = wx - this.roughStart;
      const ramp = Math.min(1, distIn / (P * 1.4));
      const smoothRamp = ramp * ramp * (3 - 2 * ramp);
      const phase = (2 * Math.PI * distIn) / P - 0.85;
      const primary = -5.5 - 8.2 * Math.sin(phase);
      const subHarmonic = -2.4 * Math.sin(phase * 0.43 + 0.6);
      return {
        y: (primary + subHarmonic) * smoothRamp,
        energy: smoothRamp,
      };
    }

    // Natural underdamped settling after rolling back onto smooth floor
    const distPast = wx - this.roughEnd;
    const dtAfter = distPast / this.V;
    if (dtAfter > 3.2) {
      return { y: 0, energy: 0 };
    }
    const endDist = this.roughEnd - this.roughStart;
    const endPhase = (2 * Math.PI * endDist) / P - 0.85;
    const yAtEnd = -5.5 - 8.2 * Math.sin(endPhase) - 2.4 * Math.sin(endPhase * 0.43 + 0.6);
    const decay = Math.exp(-1.75 * dtAfter);
    const ring = Math.cos(10.2 * dtAfter) * 0.72 + Math.sin(10.2 * dtAfter) * 0.28;
    return {
      y: yAtEnd * decay * ring,
      energy: decay,
    };
  },

  placeFloorLabel(el, x, halfW) {
    if (!el) return;
    // Keep plate strictly inside x = 108..1812 with smooth edge fade
    const minX = 116 + halfW;
    const maxX = 1804 - halfW;
    let opacity = 0;
    if (x > minX - 40 && x < maxX + 40) {
      const leftFade = Math.max(0, Math.min(1, (x - (minX - 40)) / 75));
      const rightFade = Math.max(0, Math.min(1, ((maxX + 40) - x) / 75));
      opacity = Math.min(leftFade, rightFade);
    }
    const clampedX = Math.max(minX, Math.min(maxX, x));
    el.setAttribute('transform', 'translate(' + clampedX.toFixed(1) + ' 814)');
    el.setAttribute('opacity', opacity.toFixed(3));
  },

  draw(api, t) {
    const els = this.els;
    if (!els || !els.wheelRear) return;

    const worldOffset = this.V * t;

    // 1. Background workshop wall slow parallax
    const wallShift = -((this.V_BG * t) % 1920);
    els.wallTrack.setAttribute('transform', 'translate(' + wallShift.toFixed(1) + ' 0)');

    // 2. Floor joints scroll at full cart speed
    const jointShift = -(worldOffset % 240);
    els.floorJoints.setAttribute('transform', 'translate(' + jointShift.toFixed(1) + ' 0)');

    // 3. Dynamic floor surface path (smooth concrete + round ridges)
    const sStart = this.roughStart - worldOffset;
    const sEnd = isFinite(this.roughEnd) ? this.roughEnd - worldOffset : 100000;
    const yF = this.Y_FLOOR;

    if (sEnd <= -16 || sStart >= 1936) {
      const flatTop = 'M -16 ' + yF + ' L 1936 ' + yF;
      els.floorTop.setAttribute('d', flatTop);
      els.floorSlab.setAttribute('d', flatTop + ' L 1936 864 L -16 864 Z');
      els.floorRidgeBand.setAttribute('d', 'M -100 900');
      els.floorRidgeBase.setAttribute('x1', '-100');
      els.floorRidgeBase.setAttribute('x2', '-100');
    } else {
      const a = Math.max(-16, sStart);
      const b = Math.min(1936, sEnd);
      let topD = 'M -16 ' + yF;
      if (a > -16) topD += ' L ' + a.toFixed(1) + ' ' + yF;

      let bandD = 'M ' + a.toFixed(1) + ' ' + yF;
      const stepPx = 6;
      for (let sx = a; sx < b; sx += stepPx) {
        const sy = yF - this.ridgeHeight(sx + worldOffset);
        const pt = ' L ' + sx.toFixed(1) + ' ' + sy.toFixed(1);
        topD += pt;
        bandD += pt;
      }
      const syEnd = yF - this.ridgeHeight(b + worldOffset);
      const endPt = ' L ' + b.toFixed(1) + ' ' + syEnd.toFixed(1);
      topD += endPt;
      bandD += endPt + ' L ' + b.toFixed(1) + ' ' + yF + ' Z';

      if (b < 1936) topD += ' L 1936 ' + yF;

      els.floorTop.setAttribute('d', topD);
      els.floorSlab.setAttribute('d', topD + ' L 1936 864 L -16 864 Z');
      els.floorRidgeBand.setAttribute('d', bandD);
      els.floorRidgeBase.setAttribute('x1', a.toFixed(1));
      els.floorRidgeBase.setAttribute('x2', b.toFixed(1));
    }

    // 4. Floor labels gliding with their respective floor stretches
    const labelRepeat = 1140;
    let smoothLabelX = -500;
    let roughLabelX = -500;

    if (this.currentStep <= 1) {
      // Smooth label sits ahead of the rough transition (exiting left)
      smoothLabelX = sStart - 520;
      // Rough label rides along the incoming & continuing rough stretch
      const firstRough = sStart + 250;
      if (firstRough >= 240) {
        roughLabelX = firstRough;
      } else {
        const k = Math.ceil((240 - firstRough) / labelRepeat);
        roughLabelX = firstRough + k * labelRepeat;
      }
    } else {
      // Rough label rides on the exiting rough stretch
      roughLabelX = sEnd - 250;
      // Smooth label enters right behind the rough stretch and repeats along smooth floor
      const firstSmooth = sEnd + 270;
      if (firstSmooth >= 260) {
        smoothLabelX = firstSmooth;
      } else {
        const k = Math.ceil((260 - firstSmooth) / labelRepeat);
        smoothLabelX = firstSmooth + k * labelRepeat;
      }
    }
    this.placeFloorLabel(els.labelSmooth, smoothLabelX, 142);
    this.placeFloorLabel(els.labelRough, roughLabelX, 126);

    // 5. Wheels: constant clockwise rotation (no slip) + individual ridge climb
    const wheelDeg = ((worldOffset / this.R) * (180 / Math.PI)) % 360;
    const liftRear = this.wheelLift(this.X_REAR, worldOffset);
    const liftFront = this.wheelLift(this.X_FRONT, worldOffset);
    const yAxleRear = this.Y_AXLE - liftRear;
    const yAxleFront = this.Y_AXLE - liftFront;

    els.axleRear.setAttribute('transform', 'translate(' + this.X_REAR + ' ' + yAxleRear.toFixed(1) + ')');
    els.axleFront.setAttribute('transform', 'translate(' + this.X_FRONT + ' ' + yAxleFront.toFixed(1) + ')');
    els.wheelRear.setAttribute('transform', 'rotate(' + wheelDeg.toFixed(2) + ')');
    els.wheelFront.setAttribute('transform', 'rotate(' + wheelDeg.toFixed(2) + ')');

    // 6. Sprung chassis bounce, pitch & coil spring compression
    const spRear = this.sprungEndOffset(this.X_REAR, worldOffset);
    const spFront = this.sprungEndOffset(this.X_FRONT, worldOffset);

    const chassisDy = 0.5 * (spRear.y + spFront.y);
    const chassisPitch = Math.atan2(spFront.y - spRear.y, this.X_FRONT - this.X_REAR) * (180 / Math.PI);
    els.chassis.setAttribute(
      'transform',
      'translate(0 ' + chassisDy.toFixed(2) + ') rotate(' + chassisPitch.toFixed(2) + ' 840 626)'
    );

    const yPerchRear = 636 + spRear.y;
    const ySeatRear = yAxleRear - 24;
    const scaleRear = Math.max(0.45, Math.min(1.45, (ySeatRear - yPerchRear) / 31));
    els.springRear.setAttribute(
      'transform',
      'translate(' + this.X_REAR + ' ' + yPerchRear.toFixed(1) + ') scale(1 ' + scaleRear.toFixed(3) + ')'
    );

    const yPerchFront = 636 + spFront.y;
    const ySeatFront = yAxleFront - 24;
    const scaleFront = Math.max(0.45, Math.min(1.45, (ySeatFront - yPerchFront) / 31));
    els.springFront.setAttribute(
      'transform',
      'translate(' + this.X_FRONT + ' ' + yPerchFront.toFixed(1) + ') scale(1 ' + scaleFront.toFixed(3) + ')'
    );

    // 7. Independent crate rattle driven by local chassis vibration energy
    const e1 = spRear.energy;
    const e2 = 0.45 * spRear.energy + 0.55 * spFront.energy;
    const wf = (2 * Math.PI * this.V) / this.P;

    const c1Dy = -Math.abs(Math.sin(wf * t * 1.07 + 0.4)) * 6.5 * e1;
    const c1Rot = Math.sin(wf * t * 0.91 + 1.1) * 2.2 * e1;
    els.crate1.setAttribute(
      'transform',
      'translate(0 ' + c1Dy.toFixed(2) + ') rotate(' + c1Rot.toFixed(2) + ' 713 558)'
    );

    const c2Dy = -Math.abs(Math.sin(wf * t * 1.18 + 1.9)) * 9.0 * e2;
    const c2Rot = Math.sin(wf * t * 1.04 + 2.4) * 3.1 * e2;
    els.crate2.setAttribute(
      'transform',
      'translate(0 ' + c2Dy.toFixed(2) + ') rotate(' + c2Rot.toFixed(2) + ' 871 558)'
    );

    // 8. Subtle ground shadow response & 'Same cart' leader tracking front axle
    const shadowRx = 236 - Math.max(0, -chassisDy) * 0.9;
    els.shadow.setAttribute('rx', shadowRx.toFixed(1));

    const dotY = yAxleFront - 11;
    els.cartLeader.setAttribute('y2', dotY.toFixed(1));
    els.cartDot.setAttribute('cy', dotY.toFixed(1));
  },

  dispose() {
    this.els = null;
  },
});

JSON