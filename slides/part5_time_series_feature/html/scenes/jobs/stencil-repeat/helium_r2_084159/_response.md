JavaScript
FILE: scene.svg.js
const ART = `<svg id="stencil-repeat-svg" viewBox="0 236 1920 628" width="1920" height="628" xmlns="http://www.w3.org/2000/svg" stroke-linecap="round" stroke-linejoin="round">
  <defs>
    <clipPath id="stencil-repeat-table-clip">
      <rect x="0" y="236" width="1920" height="628"/>
    </clipPath>
    <clipPath id="stencil-repeat-film-clip">
      <rect x="332" y="562" width="816" height="130" rx="2"/>
    </clipPath>
    <clipPath id="stencil-repeat-gauge-clip">
      <rect x="358" y="771" width="764" height="14" rx="5"/>
    </clipPath>
    <clipPath id="stencil-repeat-pot1-clip">
      <ellipse cx="1567" cy="472" rx="34" ry="8"/>
    </clipPath>
    <clipPath id="stencil-repeat-pot2-clip">
      <ellipse cx="1660" cy="477" rx="31" ry="7.5"/>
    </clipPath>
  </defs>

  <g clip-path="url(#stencil-repeat-table-clip)">
    <!-- Subtle calm workshop wall base -->
    <g id="stencil-repeat-wall">
      <rect x="0" y="236" width="1920" height="286" fill="#f2f6fb"/>
      <line x1="0" y1="510" x2="1920" y2="510" stroke="var(--sk-pale-border)" stroke-width="2"/>
      <rect x="0" y="510" width="1920" height="12" fill="var(--sk-pale-strong)"/>
      <line x1="0" y1="522" x2="1920" y2="522" stroke="var(--sk-blue-line)" stroke-width="3.5"/>
      <!-- Subtle outer vertical wall panel lines far from text center -->
      <line x1="68" y1="448" x2="68" y2="510" stroke="var(--sk-pale-border)" stroke-width="2"/>
      <line x1="1852" y1="448" x2="1852" y2="510" stroke="var(--sk-pale-border)" stroke-width="2"/>
    </g>

    <!-- Sturdy table legs and floor shadows -->
    <g id="stencil-repeat-table-legs">
      <ellipse cx="144" cy="862" rx="68" ry="6" fill="var(--sk-navy)" opacity="0.14"/>
      <ellipse cx="1196" cy="862" rx="64" ry="6" fill="var(--sk-navy)" opacity="0.14"/>
      <ellipse cx="1744" cy="862" rx="68" ry="6" fill="var(--sk-navy)" opacity="0.14"/>
      <!-- Left leg -->
      <rect x="114" y="828" width="60" height="36" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="4"/>
      <rect x="122" y="828" width="14" height="36" fill="var(--sk-blue-mid)"/>
      <rect x="104" y="828" width="80" height="12" rx="2" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="3"/>
      <circle cx="116" cy="834" r="2.8" fill="var(--sk-navy)"/>
      <circle cx="172" cy="834" r="2.8" fill="var(--sk-navy)"/>
      <!-- Center-right support leg -->
      <rect x="1168" y="828" width="56" height="36" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="4"/>
      <rect x="1176" y="828" width="13" height="36" fill="var(--sk-blue-mid)"/>
      <rect x="1158" y="828" width="76" height="12" rx="2" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="3"/>
      <circle cx="1170" cy="834" r="2.8" fill="var(--sk-navy)"/>
      <circle cx="1222" cy="834" r="2.8" fill="var(--sk-navy)"/>
      <!-- Far-right leg -->
      <rect x="1714" y="828" width="60" height="36" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="4"/>
      <rect x="1722" y="828" width="14" height="36" fill="var(--sk-blue-mid)"/>
      <rect x="1704" y="828" width="80" height="12" rx="2" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="3"/>
      <circle cx="1716" cy="834" r="2.8" fill="var(--sk-navy)"/>
      <circle cx="1772" cy="834" r="2.8" fill="var(--sk-navy)"/>
      <!-- Lower steel stretcher bar peeking along bottom -->
      <rect x="174" y="846" width="994" height="12" fill="var(--sk-blue-deep)" stroke="var(--sk-navy)" stroke-width="3"/>
      <rect x="1224" y="846" width="490" height="12" fill="var(--sk-blue-deep)" stroke="var(--sk-navy)" stroke-width="3"/>
    </g>

    <!-- Long screen-printing table bed, edge trim, and front apron -->
    <g id="stencil-repeat-table-bed">
      <!-- Platen surface edge-to-edge -->
      <rect x="0" y="522" width="1920" height="214" fill="var(--sk-pale)"/>
      <!-- Faint cutting-mat registration grid ticks matched to spacing -->
      <line x1="250" y1="548" x2="1830" y2="548" stroke="var(--sk-pale-border)" stroke-width="1.5"/>
      <line x1="250" y1="706" x2="1830" y2="706" stroke="var(--sk-pale-border)" stroke-width="1.5"/>
      <line x1="390" y1="544" x2="390" y2="710" stroke="var(--sk-pale-border)" stroke-width="1.5" stroke-dasharray="6 8"/>
      <line x1="490" y1="544" x2="490" y2="710" stroke="var(--sk-pale-border)" stroke-width="1.5" stroke-dasharray="6 8"/>
      <line x1="590" y1="544" x2="590" y2="710" stroke="var(--sk-pale-border)" stroke-width="1.5" stroke-dasharray="6 8"/>
      <line x1="690" y1="544" x2="690" y2="710" stroke="var(--sk-pale-border)" stroke-width="1.5" stroke-dasharray="6 8"/>
      <line x1="790" y1="544" x2="790" y2="710" stroke="var(--sk-pale-border)" stroke-width="1.5" stroke-dasharray="6 8"/>
      <line x1="890" y1="544" x2="890" y2="710" stroke="var(--sk-pale-border)" stroke-width="1.5" stroke-dasharray="6 8"/>
      <line x1="990" y1="544" x2="990" y2="710" stroke="var(--sk-pale-border)" stroke-width="1.5" stroke-dasharray="6 8"/>
      <line x1="1090" y1="544" x2="1090" y2="710" stroke="var(--sk-pale-border)" stroke-width="1.5" stroke-dasharray="6 8"/>
      <line x1="1190" y1="544" x2="1190" y2="710" stroke="var(--sk-pale-border)" stroke-width="1.5" stroke-dasharray="6 8"/>
      <line x1="1290" y1="544" x2="1290" y2="710" stroke="var(--sk-pale-border)" stroke-width="1.5" stroke-dasharray="6 8"/>
      <line x1="1390" y1="544" x2="1390" y2="710" stroke="var(--sk-pale-border)" stroke-width="1.5" stroke-dasharray="6 8"/>
      <line x1="1490" y1="544" x2="1490" y2="710" stroke="var(--sk-pale-border)" stroke-width="1.5" stroke-dasharray="6 8"/>
      <!-- Tabletop steel front edge lip -->
      <rect x="0" y="736" width="1920" height="12" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="3.5"/>
      <!-- Apron front panel -->
      <rect x="0" y="748" width="1920" height="72" fill="var(--sk-pale-strong)"/>
      <line x1="0" y1="748" x2="1920" y2="748" stroke="var(--sk-navy)" stroke-width="4"/>
      <!-- Bottom structural apron rail -->
      <rect x="0" y="818" width="1920" height="11" fill="var(--sk-blue-line)" stroke="var(--sk-navy)" stroke-width="3.5"/>
      <!-- Apron panel bolts along left and right edges -->
      <circle cx="48" cy="762" r="4" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2"/>
      <circle cx="48" cy="804" r="4" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2"/>
      <circle cx="310" cy="784" r="4" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2"/>
      <circle cx="1182" cy="762" r="4" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2"/>
      <circle cx="1182" cy="804" r="4" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2"/>
      <circle cx="1640" cy="762" r="4" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2"/>
      <circle cx="1640" cy="804" r="4" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2"/>
      <circle cx="1872" cy="762" r="4" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2"/>
      <circle cx="1872" cy="804" r="4" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2"/>
    </g>

    <!-- Apron left-side hanging shop cloth (gentle independent sway) -->
    <g id="stencil-repeat-apron-rag-mount">
      <rect x="196" y="756" width="84" height="10" rx="4" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="2.5"/>
      <circle cx="206" cy="761" r="2.2" fill="var(--sk-navy)"/>
      <circle cx="270" cy="761" r="2.2" fill="var(--sk-navy)"/>
      <g id="stencil-repeat-apron-rag" transform="rotate(0 238 762)">
        <path d="M210 760 L266 760 L270 806 Q254 812 242 806 Q226 814 206 808 Z" fill="var(--sk-card)" stroke="var(--sk-blue-line)" stroke-width="3"/>
        <line x1="224" y1="762" x2="222" y2="804" stroke="var(--sk-pale-border)" stroke-width="2"/>
        <line x1="252" y1="762" x2="255" y2="803" stroke="var(--sk-pale-border)" stroke-width="2"/>
        <path d="M211 794 L268 793" fill="none" stroke="var(--sk-blue-mid)" stroke-width="4"/>
      </g>
    </g>

    <!-- Benchtop wire drying rack with freshly printed strips (far left, clear of p1) -->
    <g id="stencil-repeat-drying-rack">
      <ellipse cx="122" cy="726" rx="102" ry="7" fill="var(--sk-navy)" opacity="0.14"/>
      <!-- Rack frame back crossbars -->
      <line x1="34" y1="484" x2="210" y2="484" stroke="var(--sk-navy)" stroke-width="4.5"/>
      <line x1="32" y1="576" x2="212" y2="576" stroke="var(--sk-navy)" stroke-width="4.5"/>
      <line x1="30" y1="670" x2="214" y2="670" stroke="var(--sk-navy)" stroke-width="4.5"/>
      <!-- Wire rack slat lines -->
      <line x1="40" y1="676" x2="204" y2="676" stroke="var(--sk-blue-line)" stroke-width="2"/>
      <line x1="40" y1="684" x2="204" y2="684" stroke="var(--sk-blue-line)" stroke-width="2"/>
      <line x1="40" y1="692" x2="204" y2="692" stroke="var(--sk-blue-line)" stroke-width="2"/>
      <!-- Angled side uprights -->
      <path d="M30 722 L42 464 Q44 456 54 456 L190 456 Q200 456 202 464 L214 722" fill="none" stroke="var(--sk-navy)" stroke-width="5"/>
      <path d="M30 722 L42 464 Q44 456 54 456 L190 456 Q200 456 202 464 L214 722" fill="none" stroke="var(--sk-blue-line)" stroke-width="2"/>
      <!-- Gusset hinge plates and bolts -->
      <rect x="33" y="478" width="14" height="12" rx="2" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="2.5"/>
      <rect x="197" y="478" width="14" height="12" rx="2" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="2.5"/>
      <rect x="29" y="570" width="14" height="12" rx="2" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="2.5"/>
      <rect x="201" y="570" width="14" height="12" rx="2" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="2.5"/>
      <rect x="25" y="664" width="14" height="12" rx="2" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="2.5"/>
      <rect x="205" y="664" width="14" height="12" rx="2" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="2.5"/>
      <!-- Rubber feet -->
      <rect x="18" y="716" width="24" height="10" rx="4" fill="var(--sk-blue-deep)" stroke="var(--sk-navy)" stroke-width="2.5"/>
      <rect x="202" y="716" width="24" height="10" rx="4" fill="var(--sk-blue-deep)" stroke="var(--sk-navy)" stroke-width="2.5"/>
      <!-- Bottom shelf tray with resting stack of test prints -->
      <g id="stencil-repeat-print-stack">
        <rect x="46" y="688" width="152" height="12" rx="2" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="2.5"/>
        <rect x="52" y="682" width="140" height="8" rx="1" fill="var(--sk-card)" stroke="var(--sk-blue-line)" stroke-width="2"/>
        <rect x="56" y="675" width="132" height="8" rx="1" fill="var(--sk-card)" stroke="var(--sk-blue-line)" stroke-width="2"/>
        <rect x="64" y="668" width="116" height="8" rx="1" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2"/>
      </g>
      <!-- Top hanging print (sways gently from top wire bar) -->
      <g id="stencil-repeat-print-1" transform="rotate(0 122 484)">
        <rect x="58" y="492" width="128" height="62" rx="3" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="3"/>
        <line x1="66" y1="502" x2="178" y2="502" stroke="var(--sk-pale-border)" stroke-width="1.5"/>
        <line x1="66" y1="544" x2="178" y2="544" stroke="var(--sk-pale-border)" stroke-width="1.5"/>
        <!-- Mini alternating prints: star circle star -->
        <polygon points="84,510 87.3,518.5 96.4,519.1 89.4,524.8 91.7,533.6 84,528.6 76.3,533.6 78.6,524.8 71.6,519.1 80.7,518.5" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="1.8"/>
        <circle cx="122" cy="523" r="10.5" fill="var(--sk-pale-border)" stroke="var(--sk-blue-line)" stroke-width="2"/>
        <polygon points="160,510 163.3,518.5 172.4,519.1 165.4,524.8 167.7,533.6 160,528.6 152.3,533.6 154.6,524.8 147.6,519.1 156.7,518.5" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="1.8"/>
        <!-- Wooden/blue spring clips -->
        <rect x="74" y="476" width="14" height="22" rx="3" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="2"/>
        <circle cx="81" cy="487" r="2" fill="var(--sk-card)"/>
        <rect x="156" y="476" width="14" height="22" rx="3" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="2"/>
        <circle cx="163" cy="487" r="2" fill="var(--sk-card)"/>
      </g>
      <!-- Middle hanging print (sways independently from middle wire bar) -->
      <g id="stencil-repeat-print-2" transform="rotate(0 122 576)">
        <rect x="56" y="584" width="132" height="62" rx="3" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="3"/>
        <line x1="64" y1="594" x2="180" y2="594" stroke="var(--sk-pale-border)" stroke-width="1.5"/>
        <line x1="64" y1="636" x2="180" y2="636" stroke="var(--sk-pale-border)" stroke-width="1.5"/>
        <!-- Mini alternating prints: circle star circle -->
        <circle cx="84" cy="615" r="10.5" fill="var(--sk-pale-border)" stroke="var(--sk-blue-line)" stroke-width="2"/>
        <polygon points="122,602 125.3,610.5 134.4,611.1 127.4,616.8 129.7,625.6 122,620.6 114.3,625.6 116.6,616.8 109.6,611.1 118.7,610.5" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="1.8"/>
        <circle cx="160" cy="615" r="10.5" fill="var(--sk-pale-border)" stroke="var(--sk-blue-line)" stroke-width="2"/>
        <!-- Spring clips -->
        <rect x="72" y="568" width="14" height="22" rx="3" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="2"/>
        <circle cx="79" cy="579" r="2" fill="var(--sk-card)"/>
        <rect x="158" y="568" width="14" height="22" rx="3" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="2"/>
        <circle cx="165" cy="579" r="2" fill="var(--sk-card)"/>
      </g>
    </g>

    <!-- Rear-right tabletop ink pots with gently rippling liquid -->
    <g id="stencil-repeat-paint-pots">
      <!-- Ground shadows on tabletop ledge -->
      <ellipse cx="1567" cy="521" rx="42" ry="4" fill="var(--sk-navy)" opacity="0.14"/>
      <ellipse cx="1660" cy="521" rx="38" ry="4" fill="var(--sk-navy)" opacity="0.14"/>
      <ellipse cx="1718" cy="521" rx="18" ry="3" fill="var(--sk-navy)" opacity="0.12"/>
      <!-- Pot 1: dark blue ink tub + wooden stir paddle -->
      <path d="M1531 474 L1531 516 Q1567 525 1603 516 L1603 474 Z" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="3.5"/>
      <path d="M1531 488 L1531 509```js
FILE: scene.svg.js
const ART = `
<svg id="stencil-repeat-svg" viewBox="0 236 1920 628" width="1920" height="628" xmlns="[http://www.w3.org/2000/svg](http://www.w3.org/2000/svg)">
  <defs>
    <clipPath id="stencil-repeat-ink-clip-1">
      <ellipse cx="81" cy="560" rx="37" ry="9.5"/>
    </clipPath>
    <clipPath id="stencil-repeat-ink-clip-2">
      <ellipse cx="177" cy="586" rx="33" ry="8.5"/>
    </clipPath>
    <clipPath id="stencil-repeat-film-clip">
      <rect x="344" y="544" width="760" height="124" rx="2"/>
    </clipPath>
    <clipPath id="stencil-repeat-gauge-slot-clip">
      <rect x="716" y="766" width="448" height="18" rx="5"/>
    </clipPath>
  </defs>

  <g id="stencil-repeat-wall">
    <rect x="0" y="236" width="1920" height="628" fill="#f2f6fb"/>
    <path d="M0 492 H1920" fill="none" stroke="var(--sk-pale-border)" stroke-width="2.5"/>
    <path d="M244 236 V492 M888 236 V492 M1658 236 V492" fill="none" stroke="var(--sk-pale-strong)" stroke-width="2"/>
    <rect x="16" y="236" width="12" height="256" fill="var(--sk-pale-strong)" stroke="var(--sk-pale-border)" stroke-width="2"/>
    <rect x="12" y="290" width="20" height="10" rx="2" fill="var(--sk-pale)" stroke="var(--sk-pale-border)" stroke-width="2"/>
    <rect x="12" y="426" width="20" height="10" rx="2" fill="var(--sk-pale)" stroke="var(--sk-pale-border)" stroke-width="2"/>
    <path d="M920 250 H1818 V432 H920 Z" fill="var(--sk-pale)" opacity="0.35"/>
    <line x1="1658" y1="456" x2="1920" y2="456" stroke="var(--sk-pale-strong)" stroke-width="2"/>
    <rect x="1844" y="256" width="60" height="168" rx="6" fill="var(--sk-pale)" stroke="var(--sk-pale-border)" stroke-width="2"/>
    <line x1="1858" y1="286" x2="1890" y2="286" stroke="var(--sk-pale-border)" stroke-width="2.5" stroke-linecap="round"/>
    <line x1="1858" y1="316" x2="1890" y2="316" stroke="var(--sk-pale-border)" stroke-width="2.5" stroke-linecap="round"/>
    <line x1="1858" y1="346" x2="1890" y2="346" stroke="var(--sk-pale-border)" stroke-width="2.5" stroke-linecap="round"/>
    <line x1="1858" y1="376" x2="1890" y2="376" stroke="var(--sk-pale-border)" stroke-width="2.5" stroke-linecap="round"/>
  </g>

  <g id="stencil-repeat-squeegee-rack">
    <rect x="44" y="424" width="24" height="58" rx="4" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="3"/>
    <rect x="178" y="424" width="24" height="58" rx="4" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="3"/>
    <circle cx="56" cy="436" r="3.5" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2"/>
    <circle cx="190" cy="436" r="3.5" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2"/>
    <circle cx="56" cy="472" r="3.5" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2"/>
    <circle cx="190" cy="472" r="3.5" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2"/>
    <rect x="48" y="458" width="16" height="9" rx="3" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="2"/>
    <rect x="182" y="458" width="16" height="9" rx="3" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="2"/>
    <path d="M28 430 Q28 420 38 420 H210 Q220 420 220 430 V446 H28 Z" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="3.5" stroke-linejoin="round"/>
    <path d="M36 428 H212 M44 437 H198" fill="none" stroke="var(--sk-pale-border)" stroke-width="2" stroke-linecap="round"/>
    <rect x="26" y="446" width="196" height="14" rx="2" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="3"/>
    <circle cx="44" cy="453" r="2.8" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="1.8"/>
    <circle cx="84" cy="453" r="2.8" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="1.8"/>
    <circle cx="124" cy="453" r="2.8" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="1.8"/>
    <circle cx="164" cy="453" r="2.8" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="1.8"/>
    <circle cx="204" cy="453" r="2.8" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="1.8"/>
    <polygon points="32,460 216,460 212,477 36,477" fill="var(--sk-blue-deep)" stroke="var(--sk-navy)" stroke-width="3" stroke-linejoin="round"/>
    <rect x="35" y="471" width="178" height="5" fill="var(--sk-blue-mid)"/>
  </g>

  <g id="stencil-repeat-table-legs">
    <ellipse cx="116" cy="858" rx="68" ry="6" fill="var(--sk-pale-strong)"/>
    <ellipse cx="484" cy="858" rx="56" ry="5" fill="var(--sk-pale-strong)"/>
    <ellipse cx="1434" cy="858" rx="56" ry="5" fill="var(--sk-pale-strong)"/>
    <ellipse cx="1802" cy="858" rx="68" ry="6" fill="var(--sk-pale-strong)"/>
    <rect x="128" y="834" width="1662" height="16" rx="2" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="3"/>
    <rect x="86" y="818" width="60" height="38" rx="2" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="3.5"/>
    <rect x="108" y="818" width="16" height="38" fill="var(--sk-pale)"/>
    <rect x="78" y="850" width="76" height="9" rx="3" fill="var(--sk-blue-deep)" stroke="var(--sk-navy)" stroke-width="2.5"/>
    <rect x="458" y="818" width="52" height="38" rx="2" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="3"/>
    <rect x="450" y="850" width="68" height="9" rx="3" fill="var(--sk-blue-deep)" stroke="var(--sk-navy)" stroke-width="2.5"/>
    <rect x="1408" y="818" width="52" height="38" rx="2" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="3"/>
    <rect x="1400" y="850" width="68" height="9" rx="3" fill="var(--sk-blue-deep)" stroke="var(--sk-navy)" stroke-width="2.5"/>
    <rect x="1772" y="818" width="60" height="38" rx="2" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="3.5"/>
    <rect x="1794" y="818" width="16" height="38" fill="var(--sk-pale)"/>
    <rect x="1764" y="850" width="76" height="9" rx="3" fill="var(--sk-blue-deep)" stroke="var(--sk-navy)" stroke-width="2.5"/>
    <polygon points="146,822 178,822 146,842" fill="var(--sk-blue-line)" stroke="var(--sk-navy)" stroke-width="2"/>
    <polygon points="1772,822 1740,822 1772,842" fill="var(--sk-blue-line)" stroke="var(--sk-navy)" stroke-width="2"/>
    <circle cx="116" cy="836" r="3" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="1.8"/>
    <circle cx="484" cy="836" r="3" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="1.8"/>
    <circle cx="1434" cy="836" r="3" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="1.8"/>
    <circle cx="1802" cy="836" r="3" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="1.8"/>
  </g>

  <g id="stencil-repeat-table-body">
    <rect x="0" y="492" width="1920" height="226" fill="var(--sk-pale)"/>
    <path d="M0 492 H1920" fill="none" stroke="var(--sk-navy)" stroke-width="4.5"/>
    <path d="M0 532 H1920 M0 578 H1920 M0 634 H1920 M0 680 H1920" fill="none" stroke="var(--sk-pale-border)" stroke-width="2"/>
    <path d="M294 492 V532 M642 532 V578 M1288 492 V532 M1030 680 V718 M1582 578 V634 M388 680 V718" fill="none" stroke="var(--sk-pale-border)" stroke-width="2"/>
    <rect x="0" y="718" width="1920" height="16" fill="var(--sk-pale-strong)"/>
    <path d="M0 718 H1920 M0 734 H1920" fill="none" stroke="var(--sk-navy)" stroke-width="4"/>
    <rect x="0" y="734" width="1920" height="88" fill="var(--sk-card)"/>
    <rect x="0" y="734" width="1920" height="12" fill="var(--sk-pale-strong)"/>
    <path d="M0 822 H1920" fill="none" stroke="var(--sk-navy)" stroke-width="4.5"/>
    <path d="M24 750 V806 M270 750 V806 M1650 750 V806 M1896 750 V806" fill="none" stroke="var(--sk-pale-border)" stroke-width="2.5"/>
    <rect x="78" y="756" width="76" height="44" rx="5" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="2.8"/>
    <circle cx="92" cy="770" r="3" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="1.8"/>
    <circle cx="140" cy="770" r="3" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="1.8"/>
    <circle cx="92" cy="786" r="3" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="1.8"/>
    <circle cx="140" cy="786" r="3" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="1.8"/>
    <rect x="1764" y="756" width="76" height="44" rx="5" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="2.8"/>
    <circle cx="1778" cy="770" r="3" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="1.8"/>
    <circle cx="1826" cy="770" r="3" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="1.8"/>
    <circle cx="1778" cy="786" r="3" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="1.8"/>
    <circle cx="1826" cy="786" r="3" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="1.8"/>
    <rect x="1282" y="762" width="12" height="34" rx="2" fill="var(--sk-pale)" stroke="var(--sk-blue-line)" stroke-width="2"/>
    <rect x="1508" y="762" width="12" height="34" rx="2" fill="var(--sk-pale)" stroke="var(--sk-blue-line)" stroke-width="2"/>
  </g>

  <g id="stencil-repeat-paint-pot-1">
    <ellipse cx="81" cy="696" rx="48" ry="7.5" fill="var(--sk-pale-strong)"/>
    <path d="M10 688 Q20 676 38 680 Q50 674 62 686 Q60 706 42 708 Q16 710 8 698 Z" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="3" stroke-linejoin="round"/>
    <path d="M18 690 Q32 682 48 692 Q34 699 16 699 Z" fill="var(--sk-pale-strong)"/>
    <path d="M22 694 Q30 689 39 694" fill="none" stroke="var(--sk-blue-line)" stroke-width="2" stroke-linecap="round"/>
    <path d="M38 564 V684 C38 696 124 696 124 684 V564 Z" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="3.5" stroke-linejoin="round"/>
    <path d="M92 564 V690 C108 692 124 689 124 684 V564 Z" fill="var(--sk-pale)"/>
    <rect x="38" y="616" width="86" height="44" fill="var(--sk-pale-strong)" stroke="var(--sk-blue-line)" stroke-width="2"/>
    <rect x="38" y="628" width="86" height="12" fill="var(--sk-blue-band)"/>
    <path d="M38 672 C38 683 124 683 124 672" fill="none" stroke="var(--sk-pale-border)" stroke-width="2.5"/>
    <path d="M38 564 V684 C38 696 124 696 124 684 V564" fill="none" stroke="var(--sk-navy)" stroke-width="3.5" stroke-linejoin="round"/>
    <ellipse cx="81" cy="560" rx="43" ry="13" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="3.5"/>
    <ellipse cx="81" cy="560" rx="37" ry="9.5" fill="var(--sk-blue-deep)"/>
    <g clip-path="url(#stencil-repeat-ink-clip-1)">
      <path id="stencil-repeat-ink-1" d="M40 560 Q52 556 64 560 T88 560 T112 560 T124 560 V574 H40 Z" fill="var(--sk-blue-band)"/>
    </g>
    <g id="stencil-repeat-stir-paddle" transform="translate(81 560)">
      <g transform="rotate(14)">
        <path d="M-8 6 L-10 -64 A10 10 0 0 1 10 -64 L8 6 Z" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="3" stroke-linejoin="round"/>
        <circle cx="0" cy="-62" r="3.5" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2"/>
        <path d="M-8 0 H8 L8 6 H-8 Z" fill="var(--sk-blue-band)"/>
        <line x1="-2" y1="-50" x2="-2" y2="-10" stroke="var(--sk-pale-border)" stroke-width="2" stroke-linecap="round"/>
      </g>
    </g>
    <path d="M44 563 A37 9.5 0 0 0 118 563" fill="none" stroke="var(--sk-navy)" stroke-width="2.5"/>
  </g>

  <g id="stencil-repeat-paint-pot-2">
    <ellipse cx="177" cy="700" rx="44" ry="7" fill="var(--sk-pale-strong)"/>
    <path d="M138 590 V688 C138 699 216 699 216 688 V590 Z" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="3.5" stroke-linejoin="round"/>
    <path d="M188 590 V694 C202 695 216 692 216 688 V590 Z" fill="var(--sk-pale-strong)"/>
    <rect x="138" y="632" width="78" height="36" fill="var(--sk-pale)" stroke="var(--sk-blue-line)" stroke-width="2"/>
    <rect x="138" y="642" width="78" height="10" fill="var(--sk-blue-mid)"/>
    <rect x="131" y="600" width="7" height="12" rx="2" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="2"/>
    <rect x="216" y="600" width="7" height="12" rx="2" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="2"/>
    <path d="M138 590 V688 C138 699 216 699 216 688 V590" fill="none" stroke="var(--sk-navy)" stroke-width="3.5" stroke-linejoin="round"/>
    <ellipse cx="177" cy="586" rx="39" ry="12" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="3.5"/>
    <ellipse cx="177" cy="586" rx="33" ry="8.5" fill="var(--sk-blue-band)"/>
    <g clip-path="url(#stencil-repeat-ink-clip-2)">
      <path id="stencil-repeat-ink-2" d="M140 586 Q152 582 164 586 T188 586 T214 586 V598 H140 Z" fill="var(--sk-blue-mid)"/>
    </g>
    <path d="M144 589 A33 8.5 0 0 0 210 589" fill="none" stroke="var(--sk-navy)" stroke-width="2.5"/>
    <g transform="translate(206 704)">
      <ellipse cx="0" cy="2" rx="29" ry="7" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="3"/>
      <ellipse cx="0" cy="-2" rx="26" ry="6" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2.5"/>
      <ellipse cx="0" cy="-2" rx="18" ry="3.8" fill="var(--sk-pale)" stroke="var(--sk-blue-mid)" stroke-width="2"/>
    </g>
  </g>

  <g id="stencil-repeat-drying-rack">
    <ellipse cx="1682" cy="712" rx="22" ry="5" fill="var(--sk-pale-strong)"/>
    <ellipse cx="1892" cy="712" rx="22" ry="5" fill="var(--sk-pale-strong)"/>
    <rect x="1662" y="704" width="40" height="8" rx="3" fill="var(--sk-blue-deep)" stroke="var(--sk-navy)" stroke-width="2.5"/>
    <rect x="1872" y="704" width="40" height="8" rx="3" fill="var(--sk-blue-deep)" stroke="var(--sk-navy)" stroke-width="2.5"/>
    <circle cx="1669" cy="708" r="2.2" fill="var(--sk-card)"/>
    <circle cx="1695" cy="708" r="2.2" fill="var(--sk-card)"/>
    <circle cx="1879" cy="708" r="2.2" fill="var(--sk-card)"/>
    <circle cx="1905" cy="708" r="2.2" fill="var(--sk-card)"/>
    <rect x="1677" y="454" width="10" height="250" rx="2" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="3"/>
    <rect x="1887" y="454" width="10" height="250" rx="2" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="3"/>
    <rect x="1674" y="446" width="16" height="9" rx="3" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="2.5"/>
    <rect x="1884" y="446" width="16" height="9" rx="3" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="2.5"/>
    <rect x="1687" y="458" width="200" height="8" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="2.5"/>
    <rect x="1687" y="576" width="200" height="7" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="2.5"/>
    <polygon points="1687,466 1705,466 1687,484" fill="var(--sk-blue-line)" stroke="var(--sk-navy)" stroke-width="2"/>
    <polygon points="1887,466 1869,466 1887,484" fill="var(--sk-blue-line)" stroke="var(--sk-navy)" stroke-width="2"/>
    <line x1="1687" y1="472" x2="1887" y2="472" stroke="var(--sk-navy)" stroke-width="2.5"/>
    <line x1="1687" y1="590" x2="1887" y2="590" stroke="var(--sk-navy)" stroke-width="2.5"/>
    <rect x="1687" y="468" width="10" height="8" rx="2" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="2"/>
    <rect x="1877" y="586" width="10" height="8" rx="2" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="2"/>
    <g id="stencil-repeat-print-0" transform="translate(1736 472)">
      <path d="M-32 4 H32 V78 L20 90 H-32 Z" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2.8" stroke-linejoin="round"/>
      <polygon points="20,78 32,78 20,90" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="2" stroke-linejoin="round"/>
      <polygon points="0,18 3.2,26.8 12.6,27.1 5.2,32.8 7.8,41.8 0,36.6 -7.8,41.8 -5.2,32.8 -12.6,27.1 -3.2,26.8" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="1.6" stroke-linejoin="round"/>
      <circle cx="0" cy="64" r="10.5" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="1.6"/>
      <rect x="-5" y="-12" width="10" height="24" rx="2.5" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="2"/>
      <line x1="-5" y1="0" x2="5" y2="0" stroke="var(--sk-blue-line)" stroke-width="2"/>
    </g>
    <g id="stencil-repeat-print-1" transform="translate(1838 472)">
      <path d="M-32 4 H32 V92 H-32 Z" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2.8" stroke-linejoin="round"/>
      <circle cx="0" cy="30" r="10.5" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="1.6"/>
      <polygon points="0,50 3.2,58.8 12.6,59.1 5.2,64.8 7.8,73.8 0,68.6 -7.8,73.8 -5.2,64.8 -12.6,59.1 -3.2,58.8" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="1.6" stroke-linejoin="round"/>
      <rect x="-5" y="-12" width="10" height="24" rx="2.5" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="2"/>
      <line x1="-5" y1="0" x2="5" y2="0" stroke="var(--sk-blue-line)" stroke-width="2"/>
    </g>
    <g id="stencil-repeat-print-2" transform="translate(1736 590)">
      <path d="M-32 4 H32 V94 H-32 Z" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2.8" stroke-linejoin="round"/>
      <polygon points="0,19 3.2,27.8 12.6,28.1 5.2,33.8 7.8,42.8 0,37.6 -7.8,42.8 -5.2,33.8 -12.6,28.1 -3.2,27.8" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="1.6" stroke-linejoin="round"/>
      <circle cx="0" cy="66" r="10.5" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="1.6"/>
      <rect x="-5" y="-12" width="10" height="24" rx="2.5" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="2"/>
      <line x1="-5" y1="0" x2="5" y2="0" stroke="var(--sk-blue-line)" stroke-width="2"/>
    </g>
    <g id="stencil-repeat-print-3" transform="translate(1838 590)">
      <path d="M-32 4 H32 V80 L20 92 H-32 Z" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2.8" stroke-linejoin="round"/>
      <polygon points="20,80 32,80 20,92" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="2" stroke-linejoin="round"/>
      <circle cx="0" cy="30" r="10.5" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="1.6"/>
      <polygon points="0,50 3.2,58.8 12.6,59.1 5.2,64.8 7.8,73.8 0,68.6 -7.8,73.8 -5.2,64.8 -12.6,59.1 -3.2,58.8" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="1.6" stroke-linejoin="round"/>
      <rect x="-5" y="-12" width="10" height="24" rx="2.5" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="2"/>
      <line x1="-5" y1="0" x2="5" y2="0" stroke="var(--sk-blue-line)" stroke-width="2"/>
    </g>
  </g>

  <g id="stencil-repeat-rails-back">
    <rect x="242" y="506" width="1396" height="12" rx="3" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="3"/>
    <line x1="252" y1="511" x2="1628" y2="511" stroke="var(--sk-card)" stroke-width="2.2"/>
    <rect x="242" y="686" width="1396" height="12" rx="3" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="3"/>
    <line x1="252" y1="691" x2="1628" y2="691" stroke="var(--sk-card)" stroke-width="2.2"/>
    <rect x="228" y="496" width="28" height="214" rx="5" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="3.5"/>
    <rect x="235" y="528" width="14" height="150" rx="3" fill="var(--sk-pale)" stroke="var(--sk-blue-line)" stroke-width="2"/>
    <circle cx="242" cy="512" r="4" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2"/>
    <circle cx="242" cy="692" r="4" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2"/>
    <circle cx="242" cy="602" r="3" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="1.8"/>
    <rect x="256" y="504" width="9" height="16" rx="2" fill="var(--sk-blue-deep)" stroke="var(--sk-navy)" stroke-width="2"/>
    <rect x="256" y="684" width="9" height="16" rx="2" fill="var(--sk-blue-deep)" stroke="var(--sk-navy)" stroke-width="2"/>
    <rect x="1624" y="496" width="28" height="214" rx="5" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="3.5"/>
    <rect x="1631" y="528" width="14" height="150" rx="3" fill="var(--sk-pale)" stroke="var(--sk-blue-line)" stroke-width="2"/>
    <circle cx="1638" cy="512" r="4" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2"/>
    <circle cx="1638" cy="692" r="4" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2"/>
    <circle cx="1638" cy="602" r="3" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="1.8"/>
    <rect x="1615" y="504" width="9" height="16" rx="2" fill="var(--sk-blue-deep)" stroke="var(--sk-navy)" stroke-width="2"/>
    <rect x="1615" y="684" width="9" height="16" rx="2" fill="var(--sk-blue-deep)" stroke="var(--sk-navy)" stroke-width="2"/>
  </g>

  <g id="stencil-repeat-fixed-strip">
    <rect x="333" y="553" width="1224" height="116" rx="4" fill="var(--sk-pale-strong)"/>
    <rect x="328" y="548" width="1224" height="116" rx="4" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="3.5"/>
    <line x1="340" y1="559" x2="1540" y2="559" stroke="var(--sk-pale-border)" stroke-width="1.8"/>
    <line x1="340" y1="653" x2="1540" y2="653" stroke="var(--sk-pale-border)" stroke-width="1.8"/>
    <g id="stencil-repeat-tape-tabs">
      <polygon points="312,556 348,538 354,552 318,570" fill="var(--sk-pale-strong)" stroke="var(--sk-blue-line)" stroke-width="2" stroke-linejoin="round"/>
      <polygon points="314,650 322,638 356,660 348,672" fill="var(--sk-pale-strong)" stroke="var(--sk-blue-line)" stroke-width="2" stroke-linejoin="round"/>
      <polygon points="1532,540 1568,556 1562,570 1526,554" fill="var(--sk-pale-strong)" stroke="var(--sk-blue-line)" stroke-width="2" stroke-linejoin="round"/>
      <polygon points="1526,658 1560,636 1568,648 1534,670" fill="var(--sk-pale-strong)" stroke="var(--sk-blue-line)" stroke-width="2" stroke-linejoin="round"/>
    </g>
    <g id="stencil-repeat-fixed-motifs">
      <polygon transform="translate(400 606)" points="0,-35 8.8,-12.1 33.3,-10.8 14.3,4.6 20.6,28.3 0,15 -20.6,28.3 -14.3,4.6 -33.3,-10.8 -8.8,-12.1" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="3" stroke-linejoin="round"/>
      <circle cx="508" cy="606" r="28" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="3"/>
      <circle cx="508" cy="606" r="15" fill="none" stroke="var(--sk-pale)" stroke-width="2.2"/>
      <polygon transform="translate(616 606)" points="0,-35 8.8,-12.1 33.3,-10.8 14.3,4.6 20.6,28.3 0,15 -20.6,28.3 -14.3,4.6 -33.3,-10.8 -8.8,-12.1" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="3" stroke-linejoin="round"/>
      <circle cx="724" cy="606" r="28" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="3"/>
      <circle cx="724" cy="606" r="15" fill="none" stroke="var(--sk-pale)" stroke-width="2.2"/>
      <polygon transform="translate(832 606)" points="0,-35 8.8,-12.1 33.3,-10.8 14.3,4.6 20.6,28.3 0,15 -20.6,28.3 -14.3,4.6 -33.3,-10.8 -8.8,-12.1" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="3" stroke-linejoin="round"/>
      <circle cx="940" cy="606" r="28" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="3"/>
      <circle cx="940" cy="606" r="15" fill="none" stroke="var(--sk-pale)" stroke-width="2.2"/>
      <polygon transform="translate(1048 606)" points="0,-35 8.8,-12.1 33.3,-10.8 14.3,4.6 20.6,28.3 0,15 -20.6,28.3 -14.3,4.6 -33.3,-10.8 -8.8,-12.1" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="3" stroke-linejoin="round"/>
      <circle cx="1156" cy="606" r="28" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="3"/>
      <circle cx="1156" cy="606" r="15" fill="none" stroke="var(--sk-pale)" stroke-width="2.2"/>
      <polygon transform="translate(1264 606)" points="0,-35 8.8,-12.1 33.3,-10.8 14.3,4.6 20.6,28.3 0,15 -20.6,28.3 -14.3,4.6 -33.3,-10.8 -8.8,-12.1" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="3" stroke-linejoin="round"/>
      <circle cx="1372" cy="606" r="28" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="3"/>
      <circle cx="1372" cy="606" r="15" fill="none" stroke="var(--sk-pale)" stroke-width="2.2"/>
      <polygon transform="translate(1480 606)" points="0,-35 8.8,-12.1 33.3,-10.8 14.3,4.6 20.6,28.3 0,15 -20.6,28.3 -14.3,4.6 -33.3,-10.8 -8.8,-12.1" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="3" stroke-linejoin="round"/>
    </g>
  </g>

  <g id="stencil-repeat-fixed-label">
    <line x1="478" y1="748" x2="478" y2="710" stroke="var(--sk-navy)" stroke-width="3" stroke-linecap="round"/>
    <circle cx="478" cy="708" r="4" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2.5"/>
    <rect x="342" y="748" width="272" height="54" rx="10" fill="var(--sk-card)" stroke="var(--sk-blue-line)" stroke-width="3"/>
    <text x="478" y="788" text-anchor="middle" font-family="inherit" font-weight="650" font-size="40" fill="var(--sk-navy)">Fixed strip</text>
  </g>

  <g id="stencil-repeat-gauge">
    <rect x="682" y="744" width="504" height="68" rx="10" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="3.5"/>
    <circle cx="696" cy="758" r="3.5" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2"/>
    <circle cx="1172" cy="758" r="3.5" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2"/>
    <circle cx="696" cy="798" r="3.5" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2"/>
    <circle cx="1172" cy="798" r="3.5" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2"/>
    <rect x="716" y="766" width="448" height="18" rx="5" fill="var(--sk-card)" stroke="var(--sk-blue-line)" stroke-width="2.5"/>
    <g clip-path="url(#stencil-repeat-gauge-slot-clip)">
      <rect id="stencil-repeat-gauge-fill" x="724" y="769" width="0" height="12" rx="3" fill="var(--sk-blue-mid)"/>
    </g>
    <g id="stencil-repeat-gauge-subticks"></g>
    <g id="stencil-repeat-gauge-notches">
      <line x1="724" y1="752" x2="724" y2="792" stroke="var(--sk-navy)" stroke-width="4" stroke-linecap="round"/>
      <line x1="832" y1="758" x2="832" y2="789" stroke="var(--sk-blue-line)" stroke-width="3" stroke-linecap="round"/>
      <line x1="940" y1="752" x2="940" y2="792" stroke="var(--sk-navy)" stroke-width="4" stroke-linecap="round"/>
      <line x1="1048" y1="758" x2="1048" y2="789" stroke="var(--sk-blue-line)" stroke-width="3" stroke-linecap="round"/>
      <line x1="1156" y1="752" x2="1156" y2="792" stroke="var(--sk-navy)" stroke-width="4" stroke-linecap="round"/>
    </g>
    <polygon id="stencil-repeat-pip-0" points="724,795 730,801 724,807 718,801" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2.2"/>
    <circle cx="832" cy="801" r="3" fill="var(--sk-pale-border)"/>
    <polygon id="stencil-repeat-pip-2" points="940,795 946,801 940,807 934,801" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2.2"/>
    <circle cx="1048" cy="801" r="3" fill="var(--sk-pale-border)"/>
    <polygon id="stencil-repeat-pip-4" points="1156,795 1162,801 1156,807 1150,801" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2.2"/>
    <g id="stencil-repeat-gauge-pointer" transform="translate(724 0)">
      <polygon points="0,765 -9,750 9,750" fill="var(--sk-navy)" stroke="var(--sk-navy)" stroke-width="2" stroke-linejoin="round"/>
      <circle id="stencil-repeat-pointer-dot" cx="0" cy="755" r="2.8" fill="var(--sk-card)"/>
    </g>
  </g>

  <g id="stencil-repeat-stencil" transform="translate(0 0)">
    <g id="stencil-repeat-stencil-tab">
      <rect x="652" y="494" width="12" height="32" rx="2" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="2.5"/>
      <rect x="784" y="494" width="12" height="32" rx="2" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="2.5"/>
      <rect x="556" y="444" width="336" height="54" rx="10" fill="var(--sk-card)" stroke="var(--sk-blue-line)" stroke-width="3"/>
      <text x="724" y="484" text-anchor="middle" font-family="inherit" font-weight="650" font-size="40" fill="var(--sk-navy)">Moving stencil</text>
    </g>

    <g id="stencil-repeat-stencil-drop">
      <rect x="716" y="684" width="16" height="68" rx="3" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="3"/>
      <circle cx="724" cy="708" r="3.5" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2"/>
      <circle cx="724" cy="738" r="3" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="1.8"/>
    </g>

    <g id="stencil-repeat-stencil-film">
      <rect x="344" y="544" width="760" height="124" fill="var(--sk-pale)" fill-opacity="0.3"/>
      <line x1="354" y1="556" x2="1094" y2="556" stroke="var(--sk-pale-border)" stroke-width="1.5"/>
      <line x1="354" y1="656" x2="1094" y2="656" stroke="var(--sk-pale-border)" stroke-width="1.5"/>
      <g id="stencil-repeat-sprockets"></g>
      <circle cx="356" cy="554" r="4" fill="var(--sk-card)" stroke="var(--sk-blue-line)" stroke-width="2"/>
      <circle cx="1092" cy="554" r="4" fill="var(--sk-card)" stroke="var(--sk-blue-line)" stroke-width="2"/>
      <circle cx="356" cy="658" r="4" fill="var(--sk-card)" stroke="var(--sk-blue-line)" stroke-width="2"/>
      <circle cx="1092" cy="658" r="4" fill="var(--sk-card)" stroke="var(--sk-blue-line)" stroke-width="2"/>

      <g clip-path="url(#stencil-repeat-film-clip)">
        <g id="stencil-repeat-stencil-motifs-navy">
          <polygon transform="translate(400 606)" points="0,-38.5 9.7,-13.3 36.6,-11.9 15.7,5.1 22.6,31.1 0,16.5 -22.6,31.1 -15.7,5.1 -36.6,-11.9 -9.7,-13.3" fill="none" stroke="var(--sk-navy)" stroke-width="4.5" stroke-linejoin="round"/>
          <circle cx="508" cy="606" r="30.5" fill="none" stroke="var(--sk-navy)" stroke-width="4.5"/>
          <polygon transform="translate(616 606)" points="0,-38.5 9.7,-13.3 36.6,-11.9 15.7,5.1 22.6,31.1 0,16.5 -22.6,31.1 -15.7,5.1 -36.6,-11.9 -9.7,-13.3" fill="none" stroke="var(--sk-navy)" stroke-width="4.5" stroke-linejoin="round"/>
          <circle cx="724" cy="606" r="30.5" fill="none" stroke="var(--sk-navy)" stroke-width="4.5"/>
          <polygon transform="translate(832 606)" points="0,-38.5 9.7,-13.3 36.6,-11.9 15.7,5.1 22.6,31.1 0,16.5 -22.6,31.1 -15.7,5.1 -36.6,-11.9 -9.7,-13.3" fill="none" stroke="var(--sk-navy)" stroke-width="4.5" stroke-linejoin="round"/>
          <circle cx="940" cy="606" r="30.5" fill="none" stroke="var(--sk-navy)" stroke-width="4.5"/>
          <polygon transform="translate(1048 606)" points="0,-38.5 9.7,-13.3 36.6,-11.9 15.7,5.1 22.6,31.1 0,16.5 -22.6,31.1 -15.7,5.1 -36.6,-11.9 -9.7,-13.3" fill="none" stroke="var(--sk-navy)" stroke-width="4.5" stroke-linejoin="round"/>
        </g>

        <g id="stencil-repeat-stencil-motifs-amber" opacity="1">
          <polygon transform="translate(400 606)" points="0,-38.5 9.7,-13.3 36.6,-11.9 15.7,5.1 22.6,31.1 0,16.5 -22.6,31.1 -15.7,5.1 -36.6,-11.9 -9.7,-13.3" fill="none" stroke="var(--sk-accent-soft)" stroke-width="11" stroke-linejoin="round"/>
          <circle cx="508" cy="606" r="30.5" fill="none" stroke="var(--sk-accent-soft)" stroke-width="11"/>
          <polygon transform="translate(616 606)" points="0,-38.5 9.7,-13.3 36.6,-11.9 15.7,5.1 22.6,31.1 0,16.5 -22.6,31.1 -15.7,5.1 -36.6,-11.9 -9.7,-13.3" fill="none" stroke="var(--sk-accent-soft)" stroke-width="11" stroke-linejoin="round"/>
          <circle cx="724" cy="606" r="30.5" fill="none" stroke="var(--sk-accent-soft)" stroke-width="11"/>
          <polygon transform="translate(832 606)" points="0,-38.5 9.7,-13.3 36.6,-11.9 15.7,5.1 22.6,31.1 0,16.5 -22.6,31.1 -15.7,5.1 -36.6,-11.9 -9.7,-13.3" fill="none" stroke="var(--sk-accent-soft)" stroke-width="11" stroke-linejoin="round"/>
          <circle cx="940" cy="606" r="30.5" fill="none" stroke="var(--sk-accent-soft)" stroke-width="11"/>
          <polygon transform="translate(1048 606)" points="0,-38.5 9.7,-13.3 36.6,-11.9 15.7,5.1 22.6,31.1 0,16.5 -22.6,31.1 -15.7,5.1 -36.6,-11.9 -9.7,-13.3" fill="none" stroke="var(--sk-accent-soft)" stroke-width="11" stroke-linejoin="round"/>
          <polygon transform="translate(400 606)" points="0,-38.5 9.7,-13.3 36.6,-11.9 15.7,5.1 22.6,31.1 0,16.5 -22.6,31.1 -15.7,5.1 -36.6,-11.9 -9.7,-13.3" fill="none" stroke="var(--sk-accent)" stroke-width="5.5" stroke-linejoin="round"/>
          <circle cx="508" cy="606" r="30.5" fill="none" stroke="var(--sk-accent)" stroke-width="5.5"/>
          <polygon transform="translate(616 606)" points="0,-38.5 9.7,-13.3 36.6,-11.9 15.7,5.1 22.6,31.1 0,16.5 -22.6,31.1 -15.7,5.1 -36.6,-11.9 -9.7,-13.3" fill="none" stroke="var(--sk-accent)" stroke-width="5.5" stroke-linejoin="round"/>
          <circle cx="724" cy="606" r="30.5" fill="none" stroke="var(--sk-accent)" stroke-width="5.5"/>
          <polygon transform="translate(832 606)" points="0,-38.5 9.7,-13.3 36.6,-11.9 15.7,5.1 22.6,31.1 0,16.5 -22.6,31.1 -15.7,5.1 -36.6,-11.9 -9.7,-13.3" fill="none" stroke="var(--sk-accent)" stroke-width="5.5" stroke-linejoin="round"/>
          <circle cx="940" cy="606" r="30.5" fill="none" stroke="var(--sk-accent)" stroke-width="5.5"/>
          <polygon transform="translate(1048 606)" points="0,-38.5 9.7,-13.3 36.6,-11.9 15.7,5.1 22.6,31.1 0,16.5 -22.6,31.1 -15.7,5.1 -36.6,-11.9 -9.7,-13.3" fill="none" stroke="var(--sk-accent)" stroke-width="5.5" stroke-linejoin="round"/>
        </g>
      </g>
    </g>

    <g id="stencil-repeat-stencil-frame">
      <path d="M328 522 H1120 A10 10 0 0 1 1130 532 V680 A10 10 0 0 1 1120 690 H328 A10 10 0 0 1 318 680 V532 A10 10 0 0 1 328 522 Z M344 544 V668 H1104 V544 Z" fill="var(--sk-pale-strong)" fill-rule="evenodd" stroke="var(--sk-navy)" stroke-width="4" stroke-linejoin="round"/>
      <rect x="342" y="542" width="764" height="128" fill="none" stroke="var(--sk-blue-line)" stroke-width="2.2"/>
      <path d="M322 522 H356 V542 H342 V560 H322 Z" fill="var(--sk-blue-line)" stroke="var(--sk-navy)" stroke-width="2.5" stroke-linejoin="round"/>
      <path d="M1126 522 H1092 V542 H1106 V560 H1126 Z" fill="var(--sk-blue-line)" stroke="var(--sk-navy)" stroke-width="2.5" stroke-linejoin="round"/>
      <path d="M322 690 H356 V670 H342 V652 H322 Z" fill="var(--sk-blue-line)" stroke="var(--sk-navy)" stroke-width="2.5" stroke-linejoin="round"/>
      <path d="M1126 690 H1092 V670 H1106 V652 H1126 Z" fill="var(--sk-blue-line)" stroke="var(--sk-navy)" stroke-width="2.5" stroke-linejoin="round"/>
      <circle cx="332" cy="532" r="3.2" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="1.8"/>
      <circle cx="332" cy="552" r="2.8" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="1.6"/>
      <circle cx="1116" cy="532" r="3.2" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="1.8"/>
      <circle cx="1116" cy="552" r="2.8" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="1.6"/>
      <circle cx="332" cy="680" r="3.2" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="1.8"/>
      <circle cx="332" cy="660" r="2.8" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="1.6"/>
      <circle cx="1116" cy="680" r="3.2" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="1.8"/>
      <circle cx="1116" cy="660" r="2.8" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="1.6"/>

      <g id="stencil-repeat-clamps">
        <rect x="488" y="528" width="40" height="22" rx="3" fill="var(--sk-blue-deep)" stroke="var(--sk-navy)" stroke-width="2.2"/>
        <circle cx="508" cy="536" r="2.6" fill="var(--sk-card)"/>
        <rect x="920" y="528" width="40" height="22" rx="3" fill="var(--sk-blue-deep)" stroke="var(--sk-navy)" stroke-width="2.2"/>
        <circle cx="940" cy="536" r="2.6" fill="var(--sk-card)"/>
        <rect x="488" y="662" width="40" height="22" rx="3" fill="var(--sk-blue-deep)" stroke="var(--sk-navy)" stroke-width="2.2"/>
        <circle cx="508" cy="676" r="2.6" fill="var(--sk-card)"/>
        <rect x="920" y="662" width="40" height="22" rx="3" fill="var(--sk-blue-deep)" stroke="var(--sk-navy)" stroke-width="2.2"/>
        <circle cx="940" cy="676" r="2.6" fill="var(--sk-card)"/>
      </g>

      <g id="stencil-repeat-handle-left">
        <rect x="292" y="576" width="26" height="10" rx="2" fill="var(--sk-blue-line)" stroke="var(--sk-navy)" stroke-width="2.5"/>
        <rect x="292" y="626" width="26" height="10" rx="2" fill="var(--sk-blue-line)" stroke="var(--sk-navy)" stroke-width="2.5"/>
        <rect x="274" y="564" width="26" height="84" rx="11" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="3.5"/>
        <line x1="286" y1="576" x2="286" y2="636" stroke="var(--sk-pale-border)" stroke-width="2.2" stroke-linecap="round"/>
      </g>

      <g id="stencil-repeat-handle-right">
        <rect x="1130" y="576" width="26" height="10" rx="2" fill="var(--sk-blue-line)" stroke="var(--sk-navy)" stroke-width="2.5"/>
        <rect x="1130" y="626" width="26" height="10" rx="2" fill="var(--sk-blue-line)" stroke="var(--sk-navy)" stroke-width="2.5"/>
        <rect x="1144" y="564" width="26" height="84" rx="11" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="3.5"/>
        <line x1="1156" y1="576" x2="1156" y2="636" stroke="var(--sk-pale-border)" stroke-width="2.2" stroke-linecap="round"/>
      </g>
    </g>

    <g id="stencil-repeat-stencil-rollers">
      <g id="stencil-repeat-wheel-0" transform="translate(372 512) rotate(0)">
        <circle cx="0" cy="0" r="12" fill="var(--sk-blue-deep)" stroke="var(--sk-navy)" stroke-width="2.8"/>
        <circle cx="0" cy="0" r="8.2" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="2"/>
        <line x1="-8" y1="0" x2="8" y2="0" stroke="var(--sk-blue-line)" stroke-width="2"/>
        <line x1="0" y1="-8" x2="0" y2="8" stroke="var(--sk-blue-line)" stroke-width="2"/>
        <circle cx="0" cy="0" r="3.4" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="1.8"/>
      </g>
      <g id="stencil-repeat-wheel-1" transform="translate(1076 512) rotate(0)">
        <circle cx="0" cy="0" r="12" fill="var(--sk-blue-deep)" stroke="var(--sk-navy)" stroke-width="2.8"/>
        <circle cx="0" cy="0" r="8.2" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="2"/>
        <line x1="-8" y1="0" x2="8" y2="0" stroke="var(--sk-blue-line)" stroke-width="2"/>
        <line x1="0" y1="-8" x2="0" y2="8" stroke="var(--sk-blue-line)" stroke-width="2"/>
        <circle cx="0" cy="0" r="3.4" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="1.8"/>
      </g>
      <g id="stencil-repeat-wheel-2" transform="translate(372 692) rotate(0)">
        <circle cx="0" cy="0" r="12" fill="var(--sk-blue-deep)" stroke="var(--sk-navy)" stroke-width="2.8"/>
        <circle cx="0" cy="0" r="8.2" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="2"/>
        <line x1="-8" y1="0" x2="8" y2="0" stroke="var(--sk-blue-line)" stroke-width="2"/>
        <line x1="0" y1="-8" x2="0" y2="8" stroke="var(--sk-blue-line)" stroke-width="2"/>
        <circle cx="0" cy="0" r="3.4" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="1.8"/>
      </g>
      <g id="stencil-repeat-wheel-3" transform="translate(1076 692) rotate(0)">
        <circle cx="0" cy="0" r="12" fill="var(--sk-blue-deep)" stroke="var(--sk-navy)" stroke-width="2.8"/>
        <circle cx="0" cy="0" r="8.2" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="2"/>
        <line x1="-8" y1="0" x2="8" y2="0" stroke="var(--sk-blue-line)" stroke-width="2"/>
        <line x1="0" y1="-8" x2="0" y2="8" stroke="var(--sk-blue-line)" stroke-width="2"/>
        <circle cx="0" cy="0" r="3.4" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="1.8"/>
      </g>
    </g>
  </g>

  <g id="stencil-repeat-arm">
    <g id="stencil-repeat-forearm" transform="translate(1174 640) rotate(50.5)">
      <path d="M-4 -25 L110 -31 L110 31 L-4 25 A25 25 0 0 1 -4 -25 Z" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="3.8" stroke-linejoin="round"/>
      <path d="M26 -14 Q52 -16 84 -10" fill="none" stroke="var(--sk-pale-border)" stroke-width="2.2" stroke-linecap="round"/>
      <rect x="96" y="-36" width="26" height="72" rx="8" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="3.5"/>
      <path d="M122 -35 L460 -46 L460 46 L122 35 Z" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="4" stroke-linejoin="round"/>
      <path d="M122 10 L460 16 L460 46 L122 35 Z" fill="var(--sk-blue-band)"/>
      <path d="M140 -12 Q210 -6 290 -16 M170 22 Q240 24 310 18" fill="none" stroke="var(--sk-blue-deep)" stroke-width="2.2" stroke-linecap="round"/>
    </g>
    <g id="stencil-repeat-hand" transform="translate(1154 606) rotate(0)">
      <path d="M10 -30 C24 -28 38 -14 40 12 L42 36 C42 50 10 54 0 40 L-10 22 C-16 8 -14 -24 10 -30 Z" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="3.8" stroke-linejoin="round"/>
      <path d="M8 -28 C-4 -36 -20 -36 -24 -24 C-26 -16 -18 -10 -8 -14 L6 -16" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="3.5" stroke-linejoin="round"/>
      <path d="M-21 -23 C-19 -27 -13 -27 -12 -23" fill="none" stroke="var(--sk-pale-border)" stroke-width="2" stroke-linecap="round"/>
      <rect x="-18" y="-22" width="40" height="14" rx="7" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="3.2"/>
      <rect x="-20" y="-7" width="44" height="14" rx="7" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="3.2"/>
      <rect x="-18" y="8" width="42" height="14" rx="7" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="3.2"/>
      <rect x="-14" y="23" width="36" height="13" rx="6.5" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="3.2"/>
      <path d="M-12 -18 V-12 M-14 -3 V3 M-12 12 V18 M-8 27 V32" fill="none" stroke="var(--sk-pale-border)" stroke-width="2" stroke-linecap="round"/>
      <path d="M6 -18 V-12 M8 -3 V3 M6 12 V18 M4 27 V32" fill="none" stroke="var(--sk-blue-line)" stroke-width="1.8" stroke-linecap="round"/>
    </g>
  </g>
</svg>
`;

JavaScript
FILE: scene.js
Scene.register('stencil-repeat', {
  _els: null,
  _step: 0,
  _lastStep: 0,
  _hasDrawn: false,
  _currentK: 0,
  _startK: 0,
  _created: null,

  setup(api) {
    const slide = api.slide;
    const SVG_NS = '[http://www.w3.org/2000/svg](http://www.w3.org/2000/svg)';
    this._created = [];

    const make = (tag, attrs) => {
      const el = document.createElementNS(SVG_NS, tag);
      for (const key in attrs) {
        el.setAttribute(key, String(attrs[key]));
      }
      return el;
    };

    const q = (sel) => slide.querySelector(sel);
    this._els = {
      stencil: q('#stencil-repeat-stencil'),
      amber: q('#stencil-repeat-stencil-motifs-amber'),
      gaugeFill: q('#stencil-repeat-gauge-fill'),
      gaugePointer: q('#stencil-repeat-gauge-pointer'),
      pointerDot: q('#stencil-repeat-pointer-dot'),
      pip0: q('#stencil-repeat-pip-0'),
      pip2: q('#stencil-repeat-pip-2'),
      pip4: q('#stencil-repeat-pip-4'),
      forearm: q('#stencil-repeat-forearm'),
      hand: q('#stencil-repeat-hand'),
      ink1: q('#stencil-repeat-ink-1'),
      ink2: q('#stencil-repeat-ink-2'),
      paddle: q('#stencil-repeat-stir-paddle'),
      wheels: [
        q('#stencil-repeat-wheel-0'),
        q('#stencil-repeat-wheel-1'),
        q('#stencil-repeat-wheel-2'),
        q('#stencil-repeat-wheel-3'),
      ],
      prints: [
        q('#stencil-repeat-print-0'),
        q('#stencil-repeat-print-1'),
        q('#stencil-repeat-print-2'),
        q('#stencil-repeat-print-3'),
      ],
      subticks: q('#stencil-repeat-gauge-subticks'),
      sprockets: q('#stencil-repeat-sprockets'),
    };

    if (this._els.subticks && !this._els.subticks.hasChildNodes()) {
      for (let seg = 0; seg < 4; seg += 1) {
        const baseX = 724 + seg * 108;
        for (let s = 1; s <= 3; s += 1) {
          const sx = baseX + s * 27;
          const tick = make('line', {
            x1: sx,
            y1: s === 2 ? 757 : 761,
            x2: sx,
            y2: 766,
            stroke: 'var(--sk-pale-border)',
            'stroke-width': s === 2 ? '2.2' : '1.8',
            'stroke-linecap': 'round',
          });
          this._els.subticks.appendChild(tick);
          this._created.push(tick);
        }
      }
    }

    if (this._els.sprockets && !this._els.sprockets.hasChildNodes()) {
      for (let i = 0; i < 15; i += 1) {
        const px = 380 + i * 49;
        const topHole = make('rect', {
          x: px,
          y: 547,
          width: 9,
          height: 5,
          rx: 1.5,
          fill: 'var(--sk-card)',
          stroke: 'var(--sk-pale-border)',
          'stroke-width': '1.2',
        });
        const botHole = make('rect', {
          x: px,
          y: 660,
          width: 9,
          height: 5,
          rx: 1.5,
          fill: 'var(--sk-card)',
          stroke: 'var(--sk-pale-border)',
          'stroke-width': '1.2',
        });
        this._els.sprockets.appendChild(topHole);
        this._els.sprockets.appendChild(botHole);
        this._created.push(topHole, botHole);
      }
    }

    this._step = 0;
    this._lastStep = 0;
    this._hasDrawn = false;
    this._currentK = 0;
    this._startK = 0;
  },

  step(n, api) {
    const nextStep = Math.max(0, Math.min(2, Number(n) || 0));
    if (!this._hasDrawn) {
      this._startK = nextStep === 2 ? 2 : 0;
    } else if (nextStep !== this._lastStep) {
      this._startK = this._currentK;
    }
    this._lastStep = this._step;
    this._step = nextStep;
  },

  _ease(u) {
    const c = Math.max(0, Math.min(1, u));
    return c < 0.5 ? 4 * c * c * c : 1 - Math.pow(-2 * c + 2, 3) / 2;
  },

  _evalK(step, tau, startK) {
    if (step <= 0) {
      return 0;
    }

    if (step === 1) {
      if (startK > 1.25 && startK <= 4.05) {
        if (tau < 1.2) {
          return startK + (2 - startK) * this._ease(tau / 1.2);
        }
        return 2;
      }
      if (tau < 0.28) return startK;
      if (tau < 1.48) {
        return startK + (1 - startK) * this._ease((tau - 0.28) / 1.2);
      }
      if (tau < 3.12) return 1;
      if (tau < 4.32) {
        return 1 + this._ease((tau - 3.12) / 1.2);
      }
      return 2;
    }

    const firstDur = Math.max(0.95, Math.min(2.1, Math.abs(3 - startK) * 1.15));
    const t1 = firstDur;
    const t2 = t1 + 1.65;
    const t3 = t2 + 1.2;
    const t4 = t3 + 3.0;

    if (tau < t1) {
      return startK + (3 - startK) * this._ease(tau / firstDur);
    }
    if (tau < t2) return 3;
    if (tau < t3) {
      return 3 + this._ease((tau - t2) / 1.2);
    }
    if (tau < t4) return 4;

    const cycleLen = 15.8;
    const ct = (tau - t4) % cycleLen;
    if (ct < 2.6) {
      return 4 - 4 * this._ease(ct / 2.6);
    }
    if (ct < 4.0) return 0;
    if (ct < 5.2) return this._ease((ct - 4.0) / 1.2);
    if (ct < 6.6) return 1;
    if (ct < 7.8) return 1 + this._ease((ct - 6.6) / 1.2);
    if (ct < 9.2) return 2;
    if (ct < 10.4) return 2 + this._ease((ct - 9.2) / 1.2);
    if (ct < 11.8) return 3;
    if (ct < 13.0) return 3 + this._ease((ct - 11.8) / 1.2);
    return 4;
  },

  _matchAlpha(k) {
    const nearestEven = Math.round(k / 2) * 2;
    const dist = Math.abs(k - nearestEven);
    const band = 0.14;
    if (dist >= band) return 0;
    const u = 1 - dist / band;
    return u * u * (3 - 2 * u);
  },

  _setPip(el, active) {
    if (!el) return;
    if (active) {
      el.setAttribute('fill', 'var(--sk-accent)');
      el.setAttribute('stroke', 'var(--sk-navy)');
    } else {
      el.setAttribute('fill', 'var(--sk-card)');
      el.setAttribute('stroke', 'var(--sk-navy)');
    }
  },

  _inkPath(x0, x1, yBase, bottomY, t, freq, phase, amp) {
    const span = x1 - x0;
    const step = span / 4;
    const y1 = yBase + Math.sin(t * freq + phase) * amp;
    const y2 = yBase + Math.sin(t * freq + phase + 1.5) * amp;
    const y3 = yBase + Math.sin(t * freq + phase + 3.0) * amp;
    const y4 = yBase + Math.sin(t * freq + phase + 4.5) * amp;
    const y5 = yBase + Math.sin(t * freq + phase + 6.0) * amp;
    return (
      'M' + x0.toFixed(1) + ' ' + y1.toFixed(2) +
      ' Q' + (x0 + step * 0.5).toFixed(1) + ' ' + (y1 - amp * 0.85).toFixed(2) +
      ' ' + (x0 + step).toFixed(1) + ' ' + y2.toFixed(2) +
      ' T' + (x0 + step * 2).toFixed(1) + ' ' + y3.toFixed(2) +
      ' T' + (x0 + step * 3).toFixed(1) + ' ' + y4.toFixed(2) +
      ' T' + (x0 + step * 4).toFixed(1) + ' ' + y5.toFixed(2) +
      ' V' + bottomY + ' H' + x0.toFixed(1) + ' Z'
    );
  },

  draw(api, t) {
    const els = this._els;
    if (!els || !els.stencil) return;

    const tau = Math.max(0, t - (api.stepStarted || 0));
    const k = this._evalK(this._step, tau, this._startK);
    const prevK = this._currentK;
    this._currentK = k;
    this._hasDrawn = true;

    const spacing = 108;
    const dx = k * spacing;
    const speed = Math.abs(k - prevK);

    els.stencil.setAttribute('transform', 'translate(' + dx.toFixed(2) + ' 0)');

    const wheelDeg = (dx / 12) * (180 / Math.PI);
    const wheelXs = [372, 1076, 372, 1076];
    const wheelYs = [512, 512, 692, 692];
    for (let i = 0; i < 4; i += 1) {
      if (els.wheels[i]) {
        els.wheels[i].setAttribute(
          'transform',
          'translate(' + wheelXs[i] + ' ' + wheelYs[i] + ') rotate(' + wheelDeg.toFixed(1) + ')'
        );
      }
    }

    const match = this._matchAlpha(k);
    const pulse = 0.84 + 0.16 * Math.sin(t * 2.8);
    if (els.amber) {
      els.amber.setAttribute('opacity', (match * pulse).toFixed(3));
    }

    if (els.gaugeFill) {
      const fillW = Math.max(0, Math.min(432, dx));
      els.gaugeFill.setAttribute('width', fillW.toFixed(2));
    }
    if (els.gaugePointer) {
      els.gaugePointer.setAttribute('transform', 'translate(' + (724 + dx).toFixed(2) + ' 0)');
    }
    if (els.pointerDot) {
      els.pointerDot.setAttribute('fill', match > 0.5 ? 'var(--sk-accent)' : 'var(--sk-card)');
    }

    this._setPip(els.pip0, match > 0.5 && Math.abs(k - 0) < 0.25);
    this._setPip(els.pip2, match > 0.5 && Math.abs(k - 2) < 0.25);
    this._setPip(els.pip4, match > 0.5 && Math.abs(k - 4) < 0.25);

    const gripX = 1154 + dx;
    const gripY = 606;
    const breathTilt = speed < 0.002 ? Math.sin(t * 1.15) * 1.3 : 0;
    const wristX = gripX + 20;
    const wristY = gripY + 34;
    const elbowX = 1488 + (dx - 216) * 0.34;
    const elbowY = 932;
    const armDeg = Math.atan2(elbowY - wristY, elbowX - wristX) * (180 / Math.PI);

    if (els.forearm) {
      els.forearm.setAttribute(
        'transform',
        'translate(' + wristX.toFixed(2) + ' ' + wristY.toFixed(2) + ') rotate(' + armDeg.toFixed(2) + ')'
      );
    }
    if (els.hand) {
      els.hand.setAttribute(
        'transform',
        'translate(' + gripX.toFixed(2) + ' ' + gripY.toFixed(2) + ') rotate(' + breathTilt.toFixed(2) + ')'
      );
    }

    const printDefs = [
      { x: 1736, y: 472, freq: 0.78, phase: 0.0, amp: 2.3 },
      { x: 1838, y: 472, freq: 0.94, phase: 1.7, amp: 2.0 },
      { x: 1736, y: 590, freq: 0.71, phase: 3.1, amp: 2.5 },
      { x: 1838, y: 590, freq: 0.87, phase: 4.6, amp: 1.9 },
    ];
    for (let i = 0; i < 4; i += 1) {
      const p = printDefs[i];
      if (els.prints[i]) {
        const ang = Math.sin(t * p.freq + p.phase) * p.amp + Math.sin(t * p.freq * 2.1 + p.phase) * 0.45;
        els.prints[i].setAttribute(
          'transform',
          'translate(' + p.x + ' ' + p.y + ') rotate(' + ang.toFixed(2) + ')'
        );
      }
    }

    if (els.ink1) {
      els.ink1.setAttribute('d', this._inkPath(40, 122, 560, 574, t, 1.38, 0.2, 1.7));
    }
    if (els.ink2) {
      els.ink2.setAttribute('d', this._inkPath(140, 214, 586, 598, t, 1.66, 2.3, 1.5));
    }
    if (els.paddle) {
      const sway = Math.sin(t * 0.64 + 0.8) * 1.4;
      els.paddle.setAttribute('transform', 'translate(81 560) rotate(' + sway.toFixed(2) + ')');
    }
  },

  dispose() {
    if (this._created) {
      for (let i = 0; i < this._created.length; i += 1) {
        const node = this._created[i];
        if (node && node.parentNode) node.parentNode.removeChild(node);
      }
    }
    this._created = null;
    this._els = null;
  },
});

JSON
FILE: layout.json
{
  "p1": { "x": 108, "y": 258, "w": 720 },
  "remember": { "x": 920, "y": 254, "w": 892, "plate": true }
}
