JavaScript
FILE: scene.svg.js
const ART = `
<svg viewBox="0 236 1920 628" width="1920" height="628" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="Screen-printing workshop showing a fixed star-and-circle strip under a sliding transparent stencil on rails with a spacing gauge underneath">
  <defs>
    <path id="stencil-repeat-star-path" d="M0 -36 L9.4 -12.9 L34.2 -11.1 L15.2 4.9 L21.2 29.1 L0 16 L-21.2 29.1 L-15.2 4.9 L-34.2 -11.1 L-9.4 -12.9 Z" stroke-linejoin="round" stroke-linecap="round"/>
    <path id="stencil-repeat-star-inner" d="M0 -20 L5.3 -7.3 L19 -6.2 L8.6 2.8 L11.8 16.2 L0 9 L-11.8 16.2 L-8.6 2.8 L-19 -6.2 L-5.3 -7.3 Z" stroke-linejoin="round"/>
    <circle id="stencil-repeat-circle-path" cx="0" cy="0" r="31"/>
    <g id="stencil-repeat-mini-star">
      <path d="M0 -8 L2.1 -2.9 L7.6 -2.5 L3.4 1.1 L4.7 6.5 L0 3.6 L-4.7 6.5 L-3.4 1.1 L-7.6 -2.5 L-2.1 -2.9 Z" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="1.5" stroke-linejoin="round"/>
    </g>
    <g id="stencil-repeat-mini-circle">
      <circle cx="0" cy="0" r="6.8" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="1.5"/>
    </g>
    <g id="stencil-repeat-match-burst">
      <line x1="0" y1="-44" x2="0" y2="-52" stroke="var(--sk-accent)" stroke-width="3.5" stroke-linecap="round"/>
      <line x1="0" y1="44" x2="0" y2="52" stroke="var(--sk-accent)" stroke-width="3.5" stroke-linecap="round"/>
      <line x1="-44" y1="0" x2="-52" y2="0" stroke="var(--sk-accent)" stroke-width="3.5" stroke-linecap="round"/>
      <line x1="44" y1="0" x2="52" y2="0" stroke="var(--sk-accent)" stroke-width="3.5" stroke-linecap="round"/>
    </g>
    <g id="stencil-repeat-bolt">
      <circle cx="0" cy="0" r="4.2" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2"/>
      <line x1="-2.2" y1="-1.2" x2="2.2" y2="1.2" stroke="var(--sk-navy)" stroke-width="1.6" stroke-linecap="round"/>
    </g>
    <g id="stencil-repeat-binder-clip">
      <path d="M-8 -16 C-8 -28 8 -28 8 -16" fill="none" stroke="var(--sk-navy)" stroke-width="2.4" stroke-linecap="round"/>
      <rect x="-12" y="-11" width="24" height="22" rx="3" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="2.6"/>
      <rect x="-10" y="-3" width="20" height="5" rx="1.5" fill="var(--sk-pale-strong)"/>
      <circle cx="-6" cy="-7" r="1.8" fill="var(--sk-pale-strong)"/>
      <circle cx="6" cy="-7" r="1.8" fill="var(--sk-pale-strong)"/>
    </g>
    <g id="stencil-repeat-clothespin">
      <rect x="-4" y="-8" width="8" height="22" rx="2.5" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="2.2"/>
      <circle cx="0" cy="1" r="2.2" fill="var(--sk-blue-mid)"/>
      <line x1="-3.5" y1="7" x2="3.5" y2="7" stroke="var(--sk-navy)" stroke-width="1.6"/>
    </g>
    <clipPath id="stencil-repeat-pot1-clip">
      <ellipse cx="58" cy="518" rx="30" ry="7.5"/>
    </clipPath>
    <clipPath id="stencil-repeat-pot2-clip">
      <ellipse cx="92" cy="602" rx="35" ry="8.5"/>
    </clipPath>
    <clipPath id="stencil-repeat-viewport">
      <rect x="0" y="236" width="1920" height="628"/>
    </clipPath>
  </defs>

  <g clip-path="url(#stencil-repeat-viewport)">

    <!-- Background Workshop Wall -->
    <g id="stencil-repeat-wall">
      <rect x="0" y="236" width="1920" height="276" fill="#f2f6fb"/>
      <rect x="0" y="438" width="1920" height="74" fill="var(--sk-pale)"/>
      <line x1="0" y1="438" x2="1920" y2="438" stroke="var(--sk-pale-border)" stroke-width="2.5"/>
      <path d="M240 438 V512 M480 438 V512 M720 438 V512 M960 438 V512 M1200 438 V512 M1440 438 V512 M1680 438 V512" fill="none" stroke="var(--sk-pale-border)" stroke-width="2"/>
      <rect x="0" y="236" width="14" height="276" fill="var(--sk-pale-strong)"/>
      <rect x="1906" y="236" width="14" height="276" fill="var(--sk-pale-strong)"/>
      <line x1="14" y1="236" x2="14" y2="512" stroke="var(--sk-pale-border)" stroke-width="2"/>
      <line x1="1906" y1="236" x2="1906" y2="512" stroke="var(--sk-pale-border)" stroke-width="2"/>
      <rect x="1844" y="458" width="38" height="28" rx="4" fill="var(--sk-card)" stroke="var(--sk-pale-border)" stroke-width="2"/>
      <circle cx="1856" cy="472" r="3" fill="var(--sk-pale-border)"/>
      <circle cx="1870" cy="472" r="3" fill="var(--sk-pale-border)"/>
    </g>

    <!-- Workshop Floor & Ground Shadows -->
    <g id="stencil-repeat-floor">
      <rect x="0" y="752" width="1920" height="112" fill="#f2f6fb"/>
      <rect x="0" y="852" width="1920" height="12" fill="var(--sk-pale)"/>
      <line x1="0" y1="852" x2="1920" y2="852" stroke="var(--sk-pale-border)" stroke-width="2.5"/>
      <ellipse cx="78" cy="857" rx="56" ry="5" fill="var(--sk-pale-strong)"/>
      <ellipse cx="1387" cy="857" rx="58" ry="5" fill="var(--sk-pale-strong)"/>
      <ellipse cx="1836" cy="857" rx="58" ry="5" fill="var(--sk-pale-strong)"/>
      <ellipse cx="960" cy="858" rx="880" ry="4" fill="var(--sk-pale-strong)"/>
    </g>

    <!-- Workbench Legs & Stretchers -->
    <g id="stencil-repeat-table-legs">
      <!-- Horizontal stretchers -->
      <rect x="102" y="818" width="1262" height="16" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="3.5" stroke-linejoin="round"/>
      <rect x="1410" y="818" width="402" height="16" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="3.5" stroke-linejoin="round"/>
      <!-- Corner gussets -->
      <polygon points="102,752 148,752 102,796" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="3" stroke-linejoin="round"/>
      <polygon points="1364,752 1318,752 1364,796" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="3" stroke-linejoin="round"/>
      <polygon points="1410,752 1454,752 1410,796" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="3" stroke-linejoin="round"/>
      <polygon points="1812,752 1766,752 1812,796" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="3" stroke-linejoin="round"/>
      <!-- Left leg -->
      <rect x="54" y="752" width="48" height="98" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="4" stroke-linejoin="round"/>
      <rect x="54" y="752" width="16" height="98" fill="var(--sk-blue-mid)"/>
      <rect x="44" y="846" width="68" height="10" rx="3" fill="var(--sk-blue-deep)" stroke="var(--sk-navy)" stroke-width="3"/>
      <!-- Center-right leg -->
      <rect x="1364" y="752" width="46" height="98" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="4" stroke-linejoin="round"/>
      <rect x="1364" y="752" width="15" height="98" fill="var(--sk-blue-mid)"/>
      <rect x="1354" y="846" width="66" height="10" rx="3" fill="var(--sk-blue-deep)" stroke="var(--sk-navy)" stroke-width="3"/>
      <!-- Right leg -->
      <rect x="1812" y="752" width="48" height="98" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="4" stroke-linejoin="round"/>
      <rect x="1812" y="752" width="16" height="98" fill="var(--sk-blue-mid)"/>
      <rect x="1802" y="846" width="68" height="10" rx="3" fill="var(--sk-blue-deep)" stroke="var(--sk-navy)" stroke-width="3"/>
      <!-- Gusset bolts -->
      <use href="#stencil-repeat-bolt" x="115" y="766"/>
      <use href="#stencil-repeat-bolt" x="1351" y="766"/>
      <use href="#stencil-repeat-bolt" x="1423" y="766"/>
      <use href="#stencil-repeat-bolt" x="1799" y="766"/>
    </g>

    <!-- Lower Right Storage Shelf & Spare Supplies -->
    <g id="stencil-repeat-shelf-props">
      <rect x="1422" y="806" width="378" height="12" rx="2" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="3"/>
      <!-- Spare ink can 1 -->
      <rect x="1464" y="760" width="54" height="46" rx="3" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="3"/>
      <rect x="1464" y="772" width="54" height="20" fill="var(--sk-blue-mid)"/>
      <rect x="1460" y="756" width="62" height="7" rx="3" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="2.5"/>
      <line x1="1466" y1="798" x2="1516" y2="798" stroke="var(--sk-pale-border)" stroke-width="2"/>
      <!-- Spare ink can 2 -->
      <rect x="1536" y="768" width="56" height="38" rx="3" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="3"/>
      <rect x="1536" y="779" width="56" height="14" fill="var(--sk-blue-band)"/>
      <rect x="1532" y="764" width="64" height="7" rx="3" fill="var(--sk-blue-deep)" stroke="var(--sk-navy)" stroke-width="2.5"/>
      <!-- Rolled paper tube -->
      <rect x="1624" y="780" width="138" height="26" rx="4" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="3"/>
      <rect x="1624" y="794" width="138" height="12" fill="var(--sk-pale)"/>
      <ellipse cx="1762" cy="793" rx="9" ry="13" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="3"/>
      <ellipse cx="1762" cy="793" rx="4.5" ry="6.5" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="2"/>
      <line x1="1648" y1="780" x2="1648" y2="806" stroke="var(--sk-blue-line)" stroke-width="2.5"/>
      <line x1="1728" y1="780" x2="1728" y2="806" stroke="var(--sk-blue-line)" stroke-width="2.5"/>
    </g>

    <!-- Long Edge-to-Edge Workbench Table -->
    <g id="stencil-repeat-bench">
      <!-- Top back rail molding -->
      <rect x="0" y="502" width="1920" height="12" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="3.5"/>
      <!-- Tabletop surface band -->
      <rect x="0" y="514" width="1920" height="202" fill="var(--sk-pale-strong)"/>
      <!-- Subtle plank seams across tabletop -->
      <line x1="0" y1="564" x2="1920" y2="564" stroke="var(--sk-pale-border)" stroke-width="2"/>
      <line x1="0" y1="615" x2="1920" y2="615" stroke="var(--sk-pale-border)" stroke-width="2"/>
      <line x1="0" y1="666" x2="1920" y2="666" stroke="var(--sk-pale-border)" stroke-width="2"/>
      <!-- Subtle table joint edge lines -->
      <line x1="14" y1="514" x2="1906" y2="514" stroke="var(--sk-navy)" stroke-width="3"/>
      <!-- Front apron slab -->
      <rect x="0" y="716" width="1920" height="36" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="4"/>
      <rect x="0" y="741" width="1920" height="11" fill="var(--sk-pale-strong)"/>
      <line x1="0" y1="716" x2="1920" y2="716" stroke="var(--sk-navy)" stroke-width="4"/>
      <line x1="0" y1="741" x2="1920" y2="741" stroke="var(--sk-pale-border)" stroke-width="2"/>
      <!-- Apron mounting bolts -->
      <use href="#stencil-repeat-bolt" x="78" y="730"/>
      <use href="#stencil-repeat-bolt" x="180" y="730"/>
      <use href="#stencil-repeat-bolt" x="1387" y="730"/>
      <use href="#stencil-repeat-bolt" x="1580" y="730"/>
      <use href="#stencil-repeat-bolt" x="1836" y="730"/>
    </g>

    <!-- Left Wing Props: Paint Pots, Lid, Rag, Brush & Stir Paddle -->
    <g id="stencil-repeat-pots">
      <!-- Ground flat shadows under pots -->
      <ellipse cx="58" cy="603" rx="37" ry="7" fill="var(--sk-pale-border)"/>
      <ellipse cx="92" cy="675" rx="43" ry="8" fill="var(--sk-pale-border)"/>
      <!-- Leaning lid for Pot 1 -->
      <path d="M12 598 L24 548 L36 551 L24 601 Z" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="3" stroke-linejoin="round"/>
      <ellipse cx="29" cy="575" rx="4" ry="18" transform="rotate(14 29 575)" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="2"/>
      <!-- Pot 1 (Back tall tub) -->
      <path d="M24 518 L24 594 A34 9 0 0 0 92 594 L92 518 Z" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="3.5" stroke-linejoin="round"/>
      <rect x="25.5" y="542" width="65" height="32" fill="var(--sk-blue-band)"/>
      <line x1="25" y1="536" x2="91" y2="536" stroke="var(--sk-pale-border)" stroke-width="2"/>
      <line x1="25" y1="581" x2="91" y2="581" stroke="var(--sk-pale-border)" stroke-width="2"/>
      <!-- Pot 1 rim & dark ink pool -->
      <ellipse cx="58" cy="518" rx="34" ry="10" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="3.5"/>
      <ellipse cx="58" cy="518" rx="29" ry="7" fill="var(--sk-blue-deep)" stroke="var(--sk-navy)" stroke-width="2"/>
      <!-- Pot 1 ink drip bead -->
      <path d="M72 525 C72 533 76 537 74 547 C73 551 67 550 68 544 C69 537 66 532 66 525 Z" fill="var(--sk-blue-deep)" stroke="var(--sk-navy)" stroke-width="2"/>
      <!-- Pot 1 wire bail handle -->
      <path d="M24 528 C14 552 30 578 58 580 C86 578 102 552 92 528" fill="none" stroke="var(--sk-navy)" stroke-width="2.5" stroke-linecap="round"/>
      <!-- Resting brush -->
      <g transform="translate(36 626) rotate(-26)">
        <rect x="-26" y="-4" width="34" height="8" rx="3" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="2.5"/>
        <rect x="8" y="-5" width="9" height="10" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="2"/>
        <path d="M17 -6 L28 -5 L28 5 L17 6 Z" fill="var(--sk-blue-deep)" stroke="var(--sk-navy)" stroke-width="2" stroke-linejoin="round"/>
      </g>
      <!-- Folded wiping rag -->
      <path d="M8 656 L48 648 L60 668 L52 688 L14 686 Z" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="3" stroke-linejoin="round"/>
      <path d="M14 667 L54 662 M19 676 L49 674" fill="none" stroke="var(--sk-pale-border)" stroke-width="2.2" stroke-linecap="round"/>
      <!-- Pot 2 (Front wider tub) -->
      <path d="M52 602 L52 666 A40 10 0 0 0 132 666 L132 602 Z" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="3.5" stroke-linejoin="round"/>
      <rect x="53.5" y="624" width="77" height="24" fill="var(--sk-blue-mid)"/>
      <line x1="53" y1="619" x2="131" y2="619" stroke="var(--sk-pale-border)" stroke-width="2"/>
      <line x1="53" y1="654" x2="131" y2="654" stroke="var(--sk-pale-border)" stroke-width="2"/>
      <!-- Pot 2 rim & mid-blue ink pool -->
      <ellipse cx="92" cy="602" rx="40" ry="11" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="3.5"/>
      <ellipse cx="92" cy="602" rx="34" ry="8" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="2"/>
      <!-- Stir paddle dipping into Pot 2 -->
      <path d="M97 604 L120 538 L131 542 L109 605 Z" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="2.8" stroke-linejoin="round"/>
      <path d="M97 604 L102 589 L113 593 L109 605 Z" fill="var(--sk-blue-deep)"/>
      <circle cx="123" cy="548" r="2.2" fill="var(--sk-navy)"/>
    </g>

    <!-- Quiet Ambient Ink Surface Ripples -->
    <g id="stencil-repeat-pot-ripples">
      <g clip-path="url(#stencil-repeat-pot1-clip)">
        <ellipse id="stencil-repeat-ripple-1a" cx="56" cy="518" rx="8" ry="2.2" fill="none" stroke="var(--sk-pale-border)" stroke-width="2" opacity="0.6"/>
        <ellipse id="stencil-repeat-ripple-1b" cx="56" cy="518" rx="18" ry="4.5" fill="none" stroke="var(--sk-pale-border)" stroke-width="1.6" opacity="0.3"/>
      </g>
      <g clip-path="url(#stencil-repeat-pot2-clip)">
        <ellipse id="stencil-repeat-ripple-2a" cx="88" cy="602" rx="10" ry="2.6" fill="none" stroke="var(--sk-pale-strong)" stroke-width="2" opacity="0.6"/>
        <ellipse id="stencil-repeat-ripple-2b" cx="88" cy="602" rx="22" ry="5.5" fill="none" stroke="var(--sk-pale-strong)" stroke-width="1.6" opacity="0.3"/>
      </g>
    </g>

    <!-- Right Wing Prop: Squeegee on Bolted Cradle -->
    <g id="stencil-repeat-squeegee">
      <ellipse cx="1490" cy="688" rx="64" ry="8" fill="var(--sk-pale-border)"/>
      <!-- Steel cradle -->
      <rect x="1434" y="672" width="112" height="16" rx="4" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="3.5"/>
      <path d="M1446 672 L1454 636 L1466 636 L1462 672 Z" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="3" stroke-linejoin="round"/>
      <path d="M1534 672 L1526 636 L1514 636 L1518 672 Z" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="3" stroke-linejoin="round"/>
      <use href="#stencil-repeat-bolt" x="1446" y="680"/>
      <use href="#stencil-repeat-bolt" x="1534" y="680"/>
      <!-- Tilted squeegee -->
      <g transform="translate(1490 598) rotate(-14)">
        <!-- Handle -->
        <rect x="-15" y="-68" width="30" height="74" rx="11" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="3.8"/>
        <rect x="-5" y="-62" width="14" height="62" rx="5" fill="var(--sk-pale)"/>
        <line x1="-9" y1="-52" x2="-9" y2="-6" stroke="var(--sk-pale-border)" stroke-width="2.5" stroke-linecap="round"/>
        <!-- Clamp channel -->
        <rect x="-46" y="2" width="92" height="22" rx="4" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="3.8"/>
        <rect x="-42" y="6" width="84" height="7" rx="2" fill="var(--sk-pale-strong)"/>
        <use href="#stencil-repeat-bolt" x="-34" y="15"/>
        <use href="#stencil-repeat-bolt" x="-17" y="15"/>
        <use href="#stencil-repeat-bolt" x="0" y="15"/>
        <use href="#stencil-repeat-bolt" x="17" y="15"/>
        <use href="#stencil-repeat-bolt" x="34" y="15"/>
        <!-- Beveled rubber blade -->
        <polygon points="-44,24 44,24 48,54 -48,54" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="3.8" stroke-linejoin="round"/>
        <!-- Ink edge bead -->
        <path d="M-47 46 L47 46 L48 54 L-48 54 Z" fill="var(--sk-blue-deep)"/>
        <line x1="-38" y1="44" x2="38" y2="44" stroke="var(--sk-navy)" stroke-width="2"/>
      </g>
    </g>

    <!-- Right Wing Prop: Drying Rack with Finished Prints -->
    <g id="stencil-repeat-drying-rack">
      <ellipse cx="1693" cy="711" rx="126" ry="8" fill="var(--sk-pale-border)"/>
      <!-- Rear angled support brace -->
      <line x1="1806" y1="464" x2="1842" y2="704" stroke="var(--sk-blue-band)" stroke-width="8" stroke-linecap="round"/>
      <line x1="1806" y1="464" x2="1842" y2="704" stroke="var(--sk-navy)" stroke-width="2.5" stroke-linecap="round"/>
      <rect x="1828" y="698" width="26" height="12" rx="3" fill="var(--sk-blue-deep)" stroke="var(--sk-navy)" stroke-width="2.5"/>
      <!-- Lower rack shelf & stacked finished sheets -->
      <rect x="1584" y="688" width="218" height="10" rx="2" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="3"/>
      <rect x="1604" y="678" width="174" height="10" rx="2" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2.5"/>
      <rect x="1608" y="670" width="174" height="9" rx="2" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="2.5"/>
      <rect x="1602" y="662" width="174" height="9" rx="2" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2.5"/>
      <rect x="1606" y="654" width="174" height="9" rx="2" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="2.5"/>
      <!-- Steel uprights -->
      <rect x="1572" y="446" width="14" height="258" rx="3" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="3.5"/>
      <rect x="1800" y="446" width="14" height="258" rx="3" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="3.5"/>
      <!-- Finial caps & base plates -->
      <circle cx="1579" cy="444" r="7" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="3"/>
      <circle cx="1807" cy="444" r="7" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="3"/>
      <rect x="1562" y="698" width="34" height="13" rx="3" fill="var(--sk-blue-deep)" stroke="var(--sk-navy)" stroke-width="3"/>
      <rect x="1790" y="698" width="34" height="13" rx="3" fill="var(--sk-blue-deep)" stroke="var(--sk-navy)" stroke-width="3"/>
      <!-- Crossbar wires -->
      <line x1="1586" y1="458" x2="1800" y2="458" stroke="var(--sk-navy)" stroke-width="4"/>
      <line x1="1586" y1="548" x2="1800" y2="548" stroke="var(--sk-navy)" stroke-width="4"/>
      <!-- Rack bolts -->
      <use href="#stencil-repeat-bolt" x="1579" y="458"/>
      <use href="#stencil-repeat-bolt" x="1807" y="458"/>
      <use href="#stencil-repeat-bolt" x="1579" y="548"/>
      <use href="#stencil-repeat-bolt" x="1807" y="548"/>
      <use href="#stencil-repeat-bolt" x="1579" y="693"/>
      <use href="#stencil-repeat-bolt" x="1807" y="693"/>
    </g>

    <!-- Upper Row Swaying Hanging Prints -->
    <g id="stencil-repeat-prints-row1">
      <g id="stencil-repeat-print-0" transform="translate(1624 458)">
        <rect x="-27" y="8" width="54" height="66" rx="2" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2.6"/>
        <use href="#stencil-repeat-mini-star" x="-11" y="28"/>
        <use href="#stencil-repeat-mini-circle" x="11" y="28"/>
        <use href="#stencil-repeat-mini-circle" x="-11" y="52"/>
        <use href="#stencil-repeat-mini-star" x="11" y="52"/>
        <use href="#stencil-repeat-clothespin" x="0" y="2"/>
      </g>
      <g id="stencil-repeat-print-1" transform="translate(1693 458)">
        <rect x="-27" y="8" width="54" height="66" rx="2" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2.6"/>
        <use href="#stencil-repeat-mini-circle" x="-11" y="28"/>
        <use href="#stencil-repeat-mini-star" x="11" y="28"/>
        <use href="#stencil-repeat-mini-star" x="-11" y="52"/>
        <use href="#stencil-repeat-mini-circle" x="11" y="52"/>
        <use href="#stencil-repeat-clothespin" x="0" y="2"/>
      </g>
      <g id="stencil-repeat-print-2" transform="translate(1762 458)">
        <rect x="-27" y="8" width="54" height="66" rx="2" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2.6"/>
        <use href="#stencil-repeat-mini-star" x="-11" y="28"/>
        <use href="#stencil-repeat-mini-circle" x="11" y="28"/>
        <use href="#stencil-repeat-mini-star" x="-11" y="52"/>
        <use href="#stencil-repeat-mini-circle" x="11" y="52"/>
        <use href="#stencil-repeat-clothespin" x="0" y="2"/>
      </g>
    </g>

    <!-- Middle Row Swaying Hanging Prints -->
    <g id="stencil-repeat-prints-row2">
      <g id="stencil-repeat-print-3" transform="translate(1624 548)">
        <rect x="-27" y="8" width="54" height="66" rx="2" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2.6"/>
        <use href="#stencil-repeat-mini-circle" x="-11" y="28"/>
        <use href="#stencil-repeat-mini-star" x="11" y="28"/>
        <use href="#stencil-repeat-mini-circle" x="-11" y="52"/>
        <use href="#stencil-repeat-mini-star" x="11" y="52"/>
        <use href="#stencil-repeat-clothespin" x="0" y="2"/>
      </g>
      <g id="stencil-repeat-print-4" transform="translate(1693 548)">
        <rect x="-27" y="8" width="54" height="66" rx="2" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2.6"/>
        <use href="#stencil-repeat-mini-star" x="-11" y="28"/>
        <use href="#stencil-repeat-mini-circle" x="11" y="28"/>
        <use href="#stencil-repeat-mini-circle" x="-11" y="52"/>
        <use href="#stencil-repeat-mini-star" x="11" y="52"/>
        <use href="#stencil-repeat-clothespin" x="0" y="2"/>
      </g>
      <g id="stencil-repeat-print-5" transform="translate(1762 548)">
        <rect x="-27" y="8" width="54" height="66" rx="2" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2.6"/>
        <use href="#stencil-repeat-mini-circle" x="-11" y="28"/>
        <use href="#stencil-repeat-mini-star" x="11" y="28"/>
        <use href="#stencil-repeat-mini-star" x="-11" y="52"/>
        <use href="#stencil-repeat-mini-circle" x="11" y="52"/>
        <use href="#stencil-repeat-clothespin" x="0" y="2"/>
      </g>
    </g>

    <!-- Upper & Lower Steel Guide Rails + End Stanchions -->
    <g id="stencil-repeat-rails">
      <!-- Upper rail bar -->
      <rect x="158" y="498" width="1238" height="12" rx="3" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="3.5"/>
      <line x1="164" y1="502" x2="1390" y2="502" stroke="var(--sk-card)" stroke-width="2.5"/>
      <!-- Lower rail bar -->
      <rect x="158" y="704" width="1238" height="12" rx="3" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="3.5"/>
      <line x1="164" y1="708" x2="1390" y2="708" stroke="var(--sk-card)" stroke-width="2.5"/>
      <!-- Left rail end stanchions -->
      <rect x="148" y="490" width="22" height="32" rx="4" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="3.5"/>
      <rect x="170" y="496" width="8" height="16" rx="2" fill="var(--sk-blue-deep)" stroke="var(--sk-navy)" stroke-width="2"/>
      <use href="#stencil-repeat-bolt" x="159" y="504"/>
      <rect x="148" y="694" width="22" height="32" rx="4" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="3.5"/>
      <rect x="170" y="702" width="8" height="16" rx="2" fill="var(--sk-blue-deep)" stroke="var(--sk-navy)" stroke-width="2"/>
      <use href="#stencil-repeat-bolt" x="159" y="710"/>
      <!-- Right rail end stanchions -->
      <rect x="1384" y="490" width="22" height="32" rx="4" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="3.5"/>
      <rect x="1376" y="496" width="8" height="16" rx="2" fill="var(--sk-blue-deep)" stroke="var(--sk-navy)" stroke-width="2"/>
      <use href="#stencil-repeat-bolt" x="1395" y="504"/>
      <rect x="1384" y="694" width="22" height="32" rx="4" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="3.5"/>
      <rect x="1376" y="702" width="8" height="16" rx="2" fill="var(--sk-blue-deep)" stroke="var(--sk-navy)" stroke-width="2"/>
      <use href="#stencil-repeat-bolt" x="1395" y="710"/>
    </g>

    <!-- Fixed Paper Strip Base -->
    <g id="stencil-repeat-fixed-strip">
      <!-- Flat edge drop shadow -->
      <rect x="210" y="668" width="1112" height="6" rx="2" fill="var(--sk-pale-border)"/>
      <!-- Main paper sheet -->
      <rect x="208" y="542" width="1112" height="126" rx="4" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="4" stroke-linejoin="round"/>
      <!-- Registration baseline ticks -->
      <path d="M280 542 V551 M384 542 V549 M488 542 V551 M592 542 V549 M696 542 V551 M800 542 V549 M904 542 V551 M1008 542 V549 M1112 542 V551 M1216 542 V549" fill="none" stroke="var(--sk-pale-border)" stroke-width="2.5"/>
      <path d="M280 659 V668 M384 661 V668 M488 659 V668 M592 661 V668 M696 659 V668 M800 661 V668 M904 659 V668 M1008 661 V668 M1112 659 V668 M1216 661 V668" fill="none" stroke="var(--sk-pale-border)" stroke-width="2.5"/>
      <!-- Four corner masking tape strips -->
      <polygon points="194,548 228,530 236,544 202,562" fill="var(--sk-pale-strong)" stroke="var(--sk-blue-line)" stroke-width="2.4" stroke-linejoin="round"/>
      <polygon points="194,660 202,646 236,664 228,678" fill="var(--sk-pale-strong)" stroke="var(--sk-blue-line)" stroke-width="2.4" stroke-linejoin="round"/>
      <polygon points="1294,544 1302,530 1336,548 1328,562" fill="var(--sk-pale-strong)" stroke="var(--sk-blue-line)" stroke-width="2.4" stroke-linejoin="round"/>
      <polygon points="1294,664 1328,646 1336,660 1302,678" fill="var(--sk-pale-strong)" stroke="var(--sk-blue-line)" stroke-width="2.4" stroke-linejoin="round"/>
    </g>

    <!-- 10 Alternating Printed Motifs on Fixed Strip -->
    <g id="stencil-repeat-fixed-motifs">
      <g transform="translate(280 605)">
        <use href="#stencil-repeat-star-path" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="3.2"/>
        <use href="#stencil-repeat-star-inner" fill="var(--sk-blue-mid)"/>
      </g>
      <g transform="translate(384 605)">
        <use href="#stencil-repeat-circle-path" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="3.2"/>
        <circle cx="0" cy="0" r="18" fill="none" stroke="var(--sk-pale-strong)" stroke-width="2.8"/>
      </g>
      <g transform="translate(488 605)">
        <use href="#stencil-repeat-star-path" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="3.2"/>
        <use href="#stencil-repeat-star-inner" fill="var(--sk-blue-mid)"/>
      </g>
      <g transform="translate(592 605)">
        <use href="#stencil-repeat-circle-path" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="3.2"/>
        <circle cx="0" cy="0" r="18" fill="none" stroke="var(--sk-pale-strong)" stroke-width="2.8"/>
      </g>
      <g transform="translate(696 605)">
        <use href="#stencil-repeat-star-path" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="3.2"/>
        <use href="#stencil-repeat-star-inner" fill="var(--sk-blue-mid)"/>
      </g>
      <g transform="translate(800 605)">
        <use href="#stencil-repeat-circle-path" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="3.2"/>
        <circle cx="0" cy="0" r="18" fill="none" stroke="var(--sk-pale-strong)" stroke-width="2.8"/>
      </g>
      <g transform="translate(904 605)">
        <use href="#stencil-repeat-star-path" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="3.2"/>
        <use href="#stencil-repeat-star-inner" fill="var(--sk-blue-mid)"/>
      </g>
      <g transform="translate(1008 605)">
        <use href="#stencil-repeat-circle-path" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="3.2"/>
        <circle cx="0" cy="0" r="18" fill="none" stroke="var(--sk-pale-strong)" stroke-width="2.8"/>
      </g>
      <g transform="translate(1112 605)">
        <use href="#stencil-repeat-star-path" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="3.2"/>
        <use href="#stencil-repeat-star-inner" fill="var(--sk-blue-mid)"/>
      </g>
      <g transform="translate(1216 605)">
        <use href="#stencil-repeat-circle-path" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="3.2"/>
        <circle cx="0" cy="0" r="18" fill="none" stroke="var(--sk-pale-strong)" stroke-width="2.8"/>
      </g>
    </g>

    <!-- Static Label: Fixed strip (points to exposed right corner) -->
    <g id="stencil-repeat-label-fixed">
      <line x1="1308" y1="484" x2="1308" y2="544" stroke="var(--sk-navy)" stroke-width="3" stroke-linecap="round"/>
      <circle cx="1308" cy="545" r="5" fill="var(--sk-navy)"/>
      <rect x="1058" y="434" width="268" height="50" rx="10" fill="var(--sk-card)" stroke="var(--sk-pale-border)" stroke-width="2.5"/>
      <text x="1192" y="472" text-anchor="middle" font-family="inherit" font-size="40" font-weight="650" fill="var(--sk-navy)">Fixed strip</text>
    </g>

    <!-- Spacing Gauge Under Table Edge (no numbers) -->
    <g id="stencil-repeat-gauge-body">
      <!-- Mounting hanger brackets -->
      <rect x="234" y="752" width="16" height="18" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="2.8"/>
      <rect x="726" y="752" width="16" height="18" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="2.8"/>
      <!-- Steel gauge plate -->
      <rect x="226" y="766" width="524" height="44" rx="8" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="3.8"/>
      <!-- Recessed track slot -->
      <rect x="256" y="782" width="464" height="10" rx="4" fill="var(--sk-pale-strong)" stroke="var(--sk-pale-border)" stroke-width="2"/>
      <!-- Five engraved spacing notches (even taller than odd, zero numbers) -->
      <line x1="280" y1="766" x2="280" y2="782" stroke="var(--sk-navy)" stroke-width="4.5" stroke-linecap="round"/>
      <line x1="384" y1="771" x2="384" y2="782" stroke="var(--sk-blue-line)" stroke-width="3.2" stroke-linecap="round"/>
      <line x1="488" y1="766" x2="488" y2="782" stroke="var(--sk-navy)" stroke-width="4.5" stroke-linecap="round"/>
      <line x1="592" y1="771" x2="592" y2="782" stroke="var(--sk-blue-line)" stroke-width="3.2" stroke-linecap="round"/>
      <line x1="696" y1="766" x2="696" y2="782" stroke="var(--sk-navy)" stroke-width="4.5" stroke-linecap="round"/>
      <!-- Housing end bolts -->
      <use href="#stencil-repeat-bolt" x="242" y="788"/>
      <use href="#stencil-repeat-bolt" x="734" y="788"/>
    </g>

    <!-- Gauge Progress Fill & Notch Indicator Caps -->
    <g id="stencil-repeat-gauge-progress">
      <rect id="stencil-repeat-gauge-fill" x="280" y="783" width="0" height="8" rx="3" fill="var(--sk-blue-mid)"/>
      <rect id="stencil-repeat-gauge-fill-amber" x="280" y="783" width="0" height="8" rx="3" fill="var(--sk-accent)" opacity="0"/>
      <polygon id="stencil-repeat-notch-0" points="280,794 286,800 280,806 274,800" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="2"/>
      <circle id="stencil-repeat-notch-1" cx="384" cy="800" r="4.8" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="2"/>
      <polygon id="stencil-repeat-notch-2" points="488,794 494,800 488,806 482,800" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="2"/>
      <circle id="stencil-repeat-notch-3" cx="592" cy="800" r="4.8" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="2"/>
      <polygon id="stencil-repeat-notch-4" points="696,794 702,800 696,806 690,800" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="2"/>
    </g>

    <!-- Moving Stencil Carriage Assembly -->
    <g id="stencil-repeat-carriage">

      <!-- Drop Yoke & Gauge Pointer (connects left frame directly to spacing gauge) -->
      <g id="stencil-repeat-yoke">
        <rect x="275" y="688" width="10" height="68" rx="2" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="3"/>
        <circle cx="280" cy="696" r="4.2" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="2"/>
        <polygon points="271,754 289,754 280,768" fill="var(--sk-blue-deep)" stroke="var(--sk-navy)" stroke-width="2.5" stroke-linejoin="round"/>
      </g>

      <!-- Transparent Film Sheet -->
      <g id="stencil-repeat-film">
        <rect x="216" y="538" width="648" height="130" fill="var(--sk-pale)" opacity="0.16"/>
        <rect x="218" y="540" width="644" height="126" fill="none" stroke="var(--sk-blue-line)" stroke-width="2"/>
        <!-- Flat acetate reflection ticks (no gradients) -->
        <line x1="234" y1="564" x2="254" y2="544" stroke="var(--sk-card)" stroke-width="3" stroke-linecap="round" opacity="0.65"/>
        <line x1="242" y1="572" x2="268" y2="546" stroke="var(--sk-card)" stroke-width="2" stroke-linecap="round" opacity="0.5"/>
        <line x1="824" y1="660" x2="844" y2="640" stroke="var(--sk-card)" stroke-width="3" stroke-linecap="round" opacity="0.55"/>
      </g>

      <!-- 6 Stencil Outline Motifs: Crisp White-Halo + Navy Base -->
      <g id="stencil-repeat-stencil-motifs">
        <g id="stencil-repeat-base-outlines">
          <use href="#stencil-repeat-star-path" x="280" y="605" fill="none" stroke="var(--sk-card)" stroke-width="10"/>
          <use href="#stencil-repeat-circle-path" x="384" y="605" fill="none" stroke="var(--sk-card)" stroke-width="10"/>
          <use href="#stencil-repeat-star-path" x="488" y="605" fill="none" stroke="var(--sk-card)" stroke-width="10"/>
          <use href="#stencil-repeat-circle-path" x="592" y="605" fill="none" stroke="var(--sk-card)" stroke-width="10"/>
          <use href="#stencil-repeat-star-path" x="696" y="605" fill="none" stroke="var(--sk-card)" stroke-width="10"/>
          <use href="#stencil-repeat-circle-path" x="800" y="605" fill="none" stroke="var(--sk-card)" stroke-width="10"/>
          <use href="#stencil-repeat-star-path" x="280" y="605" fill="none" stroke="var(--sk-navy)" stroke-width="5"/>
          <use href="#stencil-repeat-circle-path" x="384" y="605" fill="none" stroke="var(--sk-navy)" stroke-width="5"/>
          <use href="#stencil-repeat-star-path" x="488" y="605" fill="none" stroke="var(--sk-navy)" stroke-width="5"/>
          <use href="#stencil-repeat-circle-path" x="592" y="605" fill="none" stroke="var(--sk-navy)" stroke-width="5"/>
          <use href="#stencil-repeat-star-path" x="696" y="605" fill="none" stroke="var(--sk-navy)" stroke-width="5"/>
          <use href="#stencil-repeat-circle-path" x="800" y="605" fill="none" stroke="var(--sk-navy)" stroke-width="5"/>
        </g>

        <!-- Soft Amber Halo Overlay (hidden at opacity 0 unless aligned at even spacing) -->
        <g id="stencil-repeat-match-halos" opacity="0">
          <use href="#stencil-repeat-star-path" x="280" y="605" fill="none" stroke="var(--sk-accent-soft)" stroke-width="16"/>
          <use href="#stencil-repeat-circle-path" x="384" y="605" fill="none" stroke="var(--sk-accent-soft)" stroke-width="16"/>
          <use href="#stencil-repeat-star-path" x="488" y="605" fill="none" stroke="var(--sk-accent-soft)" stroke-width="16"/>
          <use href="#stencil-repeat-circle-path" x="592" y="605" fill="none" stroke="var(--sk-accent-soft)" stroke-width="16"/>
          <use href="#stencil-repeat-star-path" x="696" y="605" fill="none" stroke="var(--sk-accent-soft)" stroke-width="16"/>
          <use href="#stencil-repeat-circle-path" x="800" y="605" fill="none" stroke="var(--sk-accent-soft)" stroke-width="16"/>
        </g>

        <!-- Amber Outline Overlay -->
        <g id="stencil-repeat-amber-outlines" opacity="0">
          <use href="#stencil-repeat-star-path" x="280" y="605" fill="none" stroke="var(--sk-accent)" stroke-width="6.5"/>
          <use href="#stencil-repeat-circle-path" x="384" y="605" fill="none" stroke="var(--sk-accent)" stroke-width="6.5"/>
          <use href="#stencil-repeat-star-path" x="488" y="605" fill="none" stroke="var(--sk-accent)" stroke-width="6.5"/>
          <use href="#stencil-repeat-circle-path" x="592" y="605" fill="none" stroke="var(--sk-accent)" stroke-width="6.5"/>
          <use href="#stencil-repeat-star-path" x="696" y="605" fill="none" stroke="var(--sk-accent)" stroke-width="6.5"/>
          <use href="#stencil-repeat-circle-path" x="800" y="605" fill="none" stroke="var(--sk-accent)" stroke-width="6.5"/>
        </g>

        <!-- Alignment Tick Bursts (4 short amber dashes per motif when matched) -->
        <g id="stencil-repeat-match-ticks" opacity="0">
          <use href="#stencil-repeat-match-burst" x="280" y="605"/>
          <use href="#stencil-repeat-match-burst" x="384" y="605"/>
          <use href="#stencil-repeat-match-burst" x="488" y="605"/>
          <use href="#stencil-repeat-match-burst" x="592" y="605"/>
          <use href="#stencil-repeat-match-burst" x="696" y="605"/>
          <use href="#stencil-repeat-match-burst" x="800" y="605"/>
        </g>
      </g>

      <!-- Steel Frame, Corner Gussets, Binder Clips & Handles -->
      <g id="stencil-repeat-frame">
        <!-- Side handles (left & right) -->
        <path d="M196 582 L181 582 A5 5 0 0 0 176 587 L176 623 A5 5 0 0 0 181 628 L196 628" fill="none" stroke="var(--sk-navy)" stroke-width="8" stroke-linecap="round" stroke-linejoin="round"/>
        <rect x="172" y="590" width="9" height="30" rx="4" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="2.5"/>
        <path d="M884 582 L899 582 A5 5 0 0 1 904 587 L904 623 A5 5 0 0 1 899 628 L884 628" fill="none" stroke="var(--sk-navy)" stroke-width="8" stroke-linecap="round" stroke-linejoin="round"/>
        <rect x="899" y="590" width="9" height="30" rx="4" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="2.5"/>
        <!-- Outer rectangular steel frame bars (hollow cutout via 4 clean bars) -->
        <rect x="196" y="518" width="688" height="20" rx="4" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="4" stroke-linejoin="round"/>
        <rect x="196" y="668" width="688" height="20" rx="4" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="4" stroke-linejoin="round"/>
        <rect x="196" y="520" width="20" height="166" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="4" stroke-linejoin="round"/>
        <rect x="864" y="520" width="20" height="166" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="4" stroke-linejoin="round"/>
        <!-- Inner recessed face stripe on steel bars -->
        <line x1="224" y1="528" x2="856" y2="528" stroke="var(--sk-blue-line)" stroke-width="3"/>
        <line x1="224" y1="678" x2="856" y2="678" stroke="var(--sk-blue-line)" stroke-width="3"/>
        <!-- Four bolted corner gusset plates -->
        <rect x="194" y="516" width="38" height="28" rx="4" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="3.2"/>
        <rect x="848" y="516" width="38" height="28" rx="4" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="3.2"/>
        <rect x="194" y="662" width="38" height="28" rx="4" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="3.2"/>
        <rect x="848" y="662" width="38" height="28" rx="4" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="3.2"/>
        <use href="#stencil-repeat-bolt" x="205" y="525"/>
        <use href="#stencil-repeat-bolt" x="221" y="535"/>
        <use href="#stencil-repeat-bolt" x="875" y="525"/>
        <use href="#stencil-repeat-bolt" x="859" y="535"/>
        <use href="#stencil-repeat-bolt" x="205" y="681"/>
        <use href="#stencil-repeat-bolt" x="221" y="671"/>
        <use href="#stencil-repeat-bolt" x="875" y="681"/>
        <use href="#stencil-repeat-bolt" x="859" y="671"/>
        <!-- Six spring-steel binder clips holding transparent film -->
        <use href="#stencil-repeat-binder-clip" x="332" y="536"/>
        <use href="#stencil-repeat-binder-clip" x="540" y="536"/>
        <use href="#stencil-repeat-binder-clip" x="748" y="536"/>
        <g transform="translate(332 670) rotate(180)"><use href="#stencil-repeat-binder-clip"/></g>
        <g transform="translate(540 670) rotate(180)"><use href="#stencil-repeat-binder-clip"/></g>
        <g transform="translate(748 670) rotate(180)"><use href="#stencil-repeat-binder-clip"/></g>
        <!-- Bottom-front ergonomic push handle (gripped by hand) -->
        <rect x="728" y="674" width="12" height="24" rx="2" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="2.6"/>
        <rect x="796" y="674" width="12" height="24" rx="2" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="2.6"/>
        <rect x="716" y="688" width="104" height="14" rx="7" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="3.2"/>
      </g>

      <!-- Four Wheel Bogies with Rotating Spokes -->
      <g id="stencil-repeat-wheels">
        <!-- Upper-left wheel -->
        <g transform="translate(224 484)">
          <rect x="-10" y="0" width="20" height="36" rx="3" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="3"/>
          <circle cx="0" cy="0" r="14" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="3.2"/>
          <circle cx="0" cy="0" r="9.5" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="2"/>
          <g id="stencil-repeat-spokes-0">
            <line x1="-9" y1="0" x2="9" y2="0" stroke="var(--sk-navy)" stroke-width="2.4"/>
            <line x1="0" y1="-9" x2="0" y2="9" stroke="var(--sk-navy)" stroke-width="2.4"/>
          </g>
          <circle cx="0" cy="0" r="3.4" fill="var(--sk-navy)"/>
        </g>
        <!-- Upper-right wheel -->
        <g transform="translate(856 484)">
          <rect x="-10" y="0" width="20" height="36" rx="3" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="3"/>
          <circle cx="0" cy="0" r="14" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="3.2"/>
          <circle cx="0" cy="0" r="9.5" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="2"/>
          <g id="stencil-repeat-spokes-1">
            <line x1="-9" y1="0" x2="9" y2="0" stroke="var(--sk-navy)" stroke-width="2.4"/>
            <line x1="0" y1="-9" x2="0" y2="9" stroke="var(--sk-navy)" stroke-width="2.4"/>
          </g>
          <circle cx="0" cy="0" r="3.4" fill="var(--sk-navy)"/>
        </g>
        <!-- Lower-left wheel -->
        <g transform="translate(224 690)">
          <rect x="-10" y="-22" width="20" height="22" rx="3" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="3"/>
          <circle cx="0" cy="0" r="14" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="3.2"/>
          <circle cx="0" cy="0" r="9.5" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="2"/>
          <g id="stencil-repeat-spokes-2">
            <line x1="-9" y1="0" x2="9" y2="0" stroke="var(--sk-navy)" stroke-width="2.4"/>
            <line x1="0" y1="-9" x2="0" y2="9" stroke="var(--sk-navy)" stroke-width="2.4"/>
          </g>
          <circle cx="0" cy="0" r="3.4" fill="var(--sk-navy)"/>
        </g>
        <!-- Lower-right wheel -->
        <g transform="translate(856 690)">
          <rect x="-10" y="-22" width="20" height="22" rx="3" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="3"/>
          <circle cx="0" cy="0" r="14" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="3.2"/>
          <circle cx="0" cy="0" r="9.5" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="2"/>
          <g id="stencil-repeat-spokes-3">
            <line x1="-9" y1="0" x2="9" y2="0" stroke="var(--sk-navy)" stroke-width="2.4"/>
            <line x1="0" y1="-9" x2="0" y2="9" stroke="var(--sk-navy)" stroke-width="2.4"/>
          </g>
          <circle cx="0" cy="0" r="3.4" fill="var(--sk-navy)"/>
        </g>
      </g>

      <!-- Moving Label: Moving stencil (tracks frame, stays clear of wheels and Fixed strip label) -->
      <g id="stencil-repeat-label-moving">
        <line x1="420" y1="484" x2="420" y2="518" stroke="var(--sk-navy)" stroke-width="3" stroke-linecap="round"/>
        <circle cx="420" cy="518" r="4.8" fill="var(--sk-navy)"/>
        <rect x="254" y="434" width="332" height="50" rx="10" fill="var(--sk-card)" stroke="var(--sk-pale-border)" stroke-width="2.5"/>
        <text x="420" y="472" text-anchor="middle" font-family="inherit" font-size="40" font-weight="650" fill="var(--sk-navy)">Moving stencil</text>
      </g>
    </g>

    <!-- Operator Forearm & Hand Rig (gripping front handle, pivoting cleanly to off-canvas shoulder) -->
    <g id="stencil-repeat-hand-rig" transform="translate(768 694)">
      <!-- Forearm & rolled work-shirt sleeve -->
      <g id="stencil-repeat-forearm" transform="rotate(-32)">
        <path d="M-24 22 L-30 98 L30 98 L24 22 Z" fill="#f2f6fb" stroke="var(--sk-navy)" stroke-width="3.6" stroke-linejoin="round"/>
        <path d="M-12 36 L-14 96 M10 38 L12 94" fill="none" stroke="var(--sk-pale-border)" stroke-width="2" stroke-linecap="round"/>
        <!-- Rolled shirt cuff -->
        <rect x="-34" y="92" width="68" height="28" rx="8" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="3.6"/>
        <circle cx="18" cy="106" r="3.6" fill="var(--sk-blue-band)"/>
        <!-- Shirt sleeve reaching smoothly past bottom viewport -->
        <path d="M-32 118 L-42 320 L42 320 L32 118 Z" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="3.8" stroke-linejoin="round"/>
        <path d="M-2 126 L-4 316" fill="none" stroke="var(--sk-blue-band)" stroke-width="2.5" stroke-linecap="round"/>
      </g>
      <!-- Hand & curled fingers gripping the handle bar -->
      <g id="stencil-repeat-hand">
        <!-- Palm / back of hand -->
        <path d="M-26 10 C-30 -6 -22 -18 -8 -18 L24 -18 C32 -18 36 -8 34 8 L28 32 C24 44 10 48 -6 46 C-18 44 -26 32 -26 10 Z" fill="#f2f6fb" stroke="var(--sk-navy)" stroke-width="3.6" stroke-linejoin="round"/>
        <!-- Thumb tucking smoothly against side -->
        <path d="M-24 22 C-38 22 -42 8 -34 0 C-28 -6 -18 0 -18 10" fill="#f2f6fb" stroke="var(--sk-navy)" stroke-width="3.2" stroke-linecap="round" stroke-linejoin="round"/>
        <!-- Four curled fingers wrapping over top of handle bar -->
        <rect x="-22" y="-19" width="12.5" height="23" rx="6" fill="#f2f6fb" stroke="var(--sk-navy)" stroke-width="3"/>
        <rect x="-9" y="-21" width="12.5" height="26" rx="6" fill="#f2f6fb" stroke="var(--sk-navy)" stroke-width="3"/>
        <rect x="4" y="-20" width="12.5" height="25" rx="6" fill="#f2f6fb" stroke="var(--sk-navy)" stroke-width="3"/>
        <rect x="17" y="-16" width="11.5" height="21" rx="5.5" fill="#f2f6fb" stroke="var(--sk-navy)" stroke-width="3"/>
        <!-- Subtle knuckle creases -->
        <path d="M-19 16 H-12 M-6 18 H2 M7 17 H14 M19 15 H25" fill="none" stroke="var(--sk-pale-border)" stroke-width="2" stroke-linecap="round"/>
        <!-- Fingernail accents on curled tips -->
        <line x1="-18" y1="-13" x2="-13" y2="-13" stroke="var(--sk-pale-border)" stroke-width="2" stroke-linecap="round"/>
        <line x1="-5" y1="-15" x2="0" y2="-15" stroke="var(--sk-pale-border)" stroke-width="2" stroke-linecap="round"/>
        <line x1="8" y1="-14" x2="13" y2="-14" stroke="var(--sk-pale-border)" stroke-width="2" stroke-linecap="round"/>
      </g>
    </g>

  </g>
</svg>
`;

JavaScript
FILE: scene.js
Scene.register('stencil-repeat', {
  setup(api) {
    const q = (id) => api.slide.querySelector('#' + id);

    this.refs = {
      carriage: q('stencil-repeat-carriage'),
      matchHalos: q('stencil-repeat-match-halos'),
      amberOutlines: q('stencil-repeat-amber-outlines'),
      matchTicks: q('stencil-repeat-match-ticks'),
      gaugeFill: q('stencil-repeat-gauge-fill'),
      gaugeFillAmber: q('stencil-repeat-gauge-fill-amber'),
      handRig: q('stencil-repeat-hand-rig'),
      forearm: q('stencil-repeat-forearm'),
      hand: q('stencil-repeat-hand'),
      spokes: [
        q('stencil-repeat-spokes-0'),
        q('stencil-repeat-spokes-1'),
        q('stencil-repeat-spokes-2'),
        q('stencil-repeat-spokes-3'),
      ],
      notches: [
        q('stencil-repeat-notch-0'),
        q('stencil-repeat-notch-1'),
        q('stencil-repeat-notch-2'),
        q('stencil-repeat-notch-3'),
        q('stencil-repeat-notch-4'),
      ],
      prints: [
        { el: q('stencil-repeat-print-0'), x: 1624, y: 458, freq: 1.15, phase: 0.2, amp: 2.6 },
        { el: q('stencil-repeat-print-1'), x: 1693, y: 458, freq: 1.38, phase: 1.9, amp: 2.2 },
        { el: q('stencil-repeat-print-2'), x: 1762, y: 458, freq: 1.04, phase: 3.7, amp: 2.9 },
        { el: q('stencil-repeat-print-3'), x: 1624, y: 548, freq: 1.46, phase: 0.9, amp: 2.4 },
        { el: q('stencil-repeat-print-4'), x: 1693, y: 548, freq: 1.18, phase: 2.8, amp: 2.7 },
        { el: q('stencil-repeat-print-5'), x: 1762, y: 548, freq: 1.62, phase: 4.4, amp: 2.0 },
      ],
      ripples: [
        { el: q('stencil-repeat-ripple-1a'), period: 3.4, offset: 0.0, maxRx: 25, maxRy: 6.2 },
        { el: q('stencil-repeat-ripple-1b'), period: 3.4, offset: 1.7, maxRx: 25, maxRy: 6.2 },
        { el: q('stencil-repeat-ripple-2a'), period: 4.6, offset: 0.4, maxRx: 30, maxRy: 7.0 },
        { el: q('stencil-repeat-ripple-2b'), period: 4.6, offset: 2.7, maxRx: 30, maxRy: 7.0 },
      ],
    };

    this.SPACING = 104;
    this.WHEEL_R = 14;
    this.HANDLE_X0 = 768;
    this.HANDLE_Y = 694;
    this.SHOULDER_X = 1050;
    this.SHOULDER_Y = 1140;
    this.currentStep = 1;
    this.notchState = [-1, -1, -1, -1, -1];
  },

  easeInOutCubic(u) {
    const x = u < 0 ? 0 : u > 1 ? 1 : u;
    return x < 0.5 ? 4 * x * x * x : 1 - Math.pow(-2 * x + 2, 3) / 2;
  },

  settleOffset(sinceLand) {
    if (sinceLand < 0 || sinceLand > 0.65) return 0;
    return 0.022 * Math.sin(sinceLand * 22) * Math.exp(-sinceLand * 8.5);
  },

  computeState(step, tau) {
    const s = this.easeInOutCubic;
    const settle = this.settleOffset;

    if (step <= 0) {
      return { d: 0, maxReached: 0 };
    }

    if (step === 1) {
      // Hold at 0 -> slide to 1 (mismatch) -> hold -> slide to 2 (first repeat) -> hold
      if (tau < 0.70) {
        return { d: 0, maxReached: 0 };
      }
      if (tau < 2.00) {
        const u = (tau - 0.70) / 1.30;
        return { d: s(u), maxReached: 0 };
      }
      if (tau < 3.40) {
        return { d: 1 + settle(tau - 2.00), maxReached: 1 };
      }
      if (tau < 4.70) {
        const u = (tau - 3.40) / 1.30;
        return { d: 1 + s(u), maxReached: 1 };
      }
      return { d: 2 + settle(tau - 4.70), maxReached: 2 };
    }

    // Step 2: starts seamlessly at d = 2 -> 3 (mismatch) -> 4 (second repeat) -> smooth return cycle forever
    if (tau < 0.65) {
      return { d: 2, maxReached: 2 };
    }
    if (tau < 1.95) {
      const u = (tau - 0.65) / 1.30;
      return { d: 2 + s(u), maxReached: 2 };
    }
    if (tau < 3.35) {
      return { d: 3 + settle(tau - 1.95), maxReached: 3 };
    }
    if (tau < 4.65) {
      const u = (tau - 3.35) / 1.30;
      return { d: 3 + s(u), maxReached: 3 };
    }
    if (tau < 8.15) {
      return { d: 4 + settle(tau - 4.65), maxReached: 4 };
    }

    // Continuous looping cycle after the first landing at 4 (period 16.40 s)
    const c = (tau - 8.15) % 16.40;
    if (c < 1.80) {
      const u = c / 1.80;
      return { d: 4 - 4 * s(u), maxReached: 4 };
    }
    if (c < 2.80) {
      return { d: 0 + settle(c - 1.80), maxReached: 4 };
    }
    if (c < 4.00) {
      return { d: s((c - 2.80) / 1.20), maxReached: 4 };
    }
    if (c < 5.20) {
      return { d: 1 + settle(c - 4.00), maxReached: 4 };
    }
    if (c < 6.40) {
      return { d: 1 + s((c - 5.20) / 1.20), maxReached: 4 };
    }
    if (c < 7.80) {
      return { d: 2 + settle(c - 6.40), maxReached: 4 };
    }
    if (c < 9.00) {
      return { d: 2 + s((c - 7.80) / 1.20), maxReached: 4 };
    }
    if (c < 10.20) {
      return { d: 3 + settle(c - 9.00), maxReached: 4 };
    }
    if (c < 11.40) {
      return { d: 3 + s((c - 10.20) / 1.20), maxReached: 4 };
    }
    return { d: 4 + settle(c - 11.40), maxReached: 4 };
  },

  step(n, api) {
    this.currentStep = n;
    // Reset notch cache so jumps immediately repaint accurate states
    this.notchState = [-1, -1, -1, -1, -1];
  },

  draw(api, t, dt) {
    const refs = this.refs;
    if (!refs || !refs.carriage) return;

    const stepStart = typeof api.stepStarted === 'number' ? api.stepStarted : 0;
    const tau = Math.max(0, t - stepStart);
    const state = this.computeState(this.currentStep, tau);

    const d = Math.max(0, Math.min(4.05, state.d));
    const dx = d * this.SPACING;
    const clampedDx = Math.max(0, Math.min(4 * this.SPACING, dx));

    // 1. Main carriage translation
    refs.carriage.setAttribute('transform', 'translate(' + dx.toFixed(2) + ' 0)');

    // 2. Four steel wheels rolling without slip (angle = arc / r)
    const wheelDeg = (dx / this.WHEEL_R) * (180 / Math.PI);
    const wheelAttr = 'rotate(' + wheelDeg.toFixed(2) + ')';
    for (let i = 0; i < refs.spokes.length; i++) {
      if (refs.spokes[i]) {
        refs.spokes[i].setAttribute('transform', wheelAttr);
      }
    }

    // 3. Alignment glow-free amber lighting at even spacings (0, 2, 4)
    const evenDist = Math.min(
      Math.abs(d - 0),
      Math.abs(d - 2),
      Math.abs(d - 4)
    );
    const rawMatch = Math.max(0, 1 - evenDist / 0.16);
    const matchStrength = rawMatch * rawMatch * (3 - 2 * rawMatch);
    const pulse = 0.78 + 0.22 * Math.sin(t * 3.6);

    if (refs.amberOutlines) {
      refs.amberOutlines.setAttribute('opacity', matchStrength.toFixed(3));
    }
    if (refs.matchHalos) {
      refs.matchHalos.setAttribute('opacity', (matchStrength * (0.72 + 0.28 * pulse)).toFixed(3));
    }
    if (refs.matchTicks) {
      refs.matchTicks.setAttribute('opacity', (matchStrength * pulse).toFixed(3));
    }

    // 4. Spacing gauge fill bar and notch indicators
    const barW = clampedDx.toFixed(2);
    if (refs.gaugeFill) {
      refs.gaugeFill.setAttribute('width', barW);
    }
    if (refs.gaugeFillAmber) {
      refs.gaugeFillAmber.setAttribute('width', barW);
      refs.gaugeFillAmber.setAttribute('opacity', matchStrength.toFixed(3));
    }

    const nearest = Math.round(d);
    const onStop = Math.abs(d - nearest) < 0.08;
    for (let k = 0; k < 5; k++) {
      const notchEl = refs.notches[k];
      if (!notchEl) continue;
      const isEven = (k % 2) === 0;
      const isActive = onStop && nearest === k;
      const isPassed = k <= state.maxReached;
      // Encode visual state cleanly (0 = empty, 1 = passed odd, 2 = passed even, 3 = active odd, 4 = active even)
      let code = 0;
      if (isActive) {
        code = isEven ? 4 : 3;
      } else if (isPassed) {
        code = isEven ? 2 : 1;
      }
      if (this.notchState[k] !== code) {
        this.notchState[k] = code;
        if (code === 0) {
          notchEl.setAttribute('fill', 'var(--sk-pale-strong)');
          notchEl.setAttribute('stroke', 'var(--sk-navy)');
        } else if (code === 1) {
          notchEl.setAttribute('fill', 'var(--sk-pale-border)');
          notchEl.setAttribute('stroke', 'var(--sk-blue-line)');
        } else if (code === 2) {
          notchEl.setAttribute('fill', 'var(--sk-accent-soft)');
          notchEl.setAttribute('stroke', 'var(--sk-accent)');
        } else if (code === 3) {
          notchEl.setAttribute('fill', 'var(--sk-blue-mid)');
          notchEl.setAttribute('stroke', 'var(--sk-navy)');
        } else {
          notchEl.setAttribute('fill', 'var(--sk-accent)');
          notchEl.setAttribute('stroke', 'var(--sk-navy)');
        }
      }
    }

    // 5. Coupled operator hand & forearm pivoting cleanly to off-screen shoulder
    const handleX = this.HANDLE_X0 + dx;
    const breatheY = Math.sin(t * 1.55) * 1.3;
    const armDeg = Math.atan2(handleX - this.SHOULDER_X, this.SHOULDER_Y - this.HANDLE_Y) * (180 / Math.PI);
    if (refs.handRig) {
      refs.handRig.setAttribute('transform', 'translate(' + handleX.toFixed(2) + ' ' + (this.HANDLE_Y + breatheY).toFixed(2) + ')');
    }
    if (refs.forearm) {
      refs.forearm.setAttribute('transform', 'rotate(' + armDeg.toFixed(2) + ')');
    }
    if (refs.hand) {
      const wristTilt = armDeg * 0.22;
      refs.hand.setAttribute('transform', 'rotate(' + wristTilt.toFixed(2) + ')');
    }

    // 6. Quiet ambient motion: 6 hanging prints swaying independently on drying rack
    for (let p = 0; p < refs.prints.length; p++) {
      const pr = refs.prints[p];
      if (!pr.el) continue;
      const sway = Math.sin(t * pr.freq + pr.phase) * pr.amp;
      pr.el.setAttribute('transform', 'translate(' + pr.x + ' ' + pr.y + ') rotate(' + sway.toFixed(2) + ')');
    }

    // 7. Quiet ambient motion: staggered expanding ink surface ripples in both pots
    for (let r = 0; r < refs.ripples.length; r++) {
      const rp = refs.ripples[r];
      if (!rp.el) continue;
      const u = ((t + rp.offset) % rp.period) / rp.period;
      const rx = 4 + u * (rp.maxRx - 4);
      const ry = 1.2 + u * (rp.maxRy - 1.2);
      const op = (1 - u) * (1 - u) * 0.72;
      rp.el.setAttribute('rx', rx.toFixed(2));
      rp.el.setAttribute('ry', ry.toFixed(2));
      rp.el.setAttribute('opacity', op.toFixed(3));
    }
  },

  dispose() {
    this.refs = null;
    this.notchState = [-1, -1, -1, -1, -1];
  },
});

JSON
FILE: layout.json
{
  "p1": { "x": 108, "y": 250, "w": 710 },
  "remember": { "x": 910, "y": 250, "w": 900, "plate": true }
}
