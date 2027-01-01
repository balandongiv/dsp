const ART = `
<svg id="motor-decision-svg" viewBox="0 236 1920 628" width="1920" height="628" xmlns="http://www.w3.org/2000/svg">
  <defs>
    <clipPath id="motor-decision-clip-1">
      <rect x="346" y="290" width="558" height="116" rx="8"/>
    </clipPath>
    <clipPath id="motor-decision-clip-2">
      <rect x="346" y="424" width="558" height="116" rx="8"/>
    </clipPath>
    <clipPath id="motor-decision-clip-3">
      <rect x="346" y="558" width="558" height="116" rx="8"/>
    </clipPath>
    <clipPath id="motor-decision-mag-lens-clip">
      <circle cx="1726" cy="468" r="30"/>
    </clipPath>

    <!-- Reusable steel ball (flat 2D textbook style, r=8.5) -->
    <g id="motor-decision-ball">
      <circle cx="0" cy="0" r="8.5" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2.5"/>
      <path d="M-4.5 -4.5 A6.2 6.2 0 0 1 4.5 -4.5 A7 7 0 0 0 -4.5 -4.5 Z" fill="var(--sk-pale-strong)"/>
      <circle cx="-2.8" cy="-2.8" r="1.8" fill="var(--sk-pale-border)"/>
    </g>

    <!-- Reusable 8-ball cage assembly centered at (0,0), pitch radius 37 -->
    <g id="motor-decision-cage-shape">
      <circle cx="0" cy="0" r="37" fill="none" stroke="var(--sk-blue-band)" stroke-width="3.2" stroke-dasharray="11 18"/>
      <!-- 8 steel balls at 0, 45, 90, 135, 180, 225, 270, 315 deg -->
      <use href="#motor-decision-ball" x="37" y="0"/>
      <use href="#motor-decision-ball" x="26.2" y="26.2"/>
      <use href="#motor-decision-ball" x="0" y="37"/>
      <use href="#motor-decision-ball" x="-26.2" y="26.2"/>
      <use href="#motor-decision-ball" x="-37" y="0"/>
      <use href="#motor-decision-ball" x="-26.2" y="-26.2"/>
      <use href="#motor-decision-ball" x="0" y="-37"/>
      <use href="#motor-decision-ball" x="26.2" y="-26.2"/>
      <!-- 8 cage rivets midway between balls (22.5 deg offsets) -->
      <circle cx="34.2" cy="14.2" r="2.2" fill="var(--sk-navy)"/>
      <circle cx="14.2" cy="34.2" r="2.2" fill="var(--sk-navy)"/>
      <circle cx="-14.2" cy="34.2" r="2.2" fill="var(--sk-navy)"/>
      <circle cx="-34.2" cy="14.2" r="2.2" fill="var(--sk-navy)"/>
      <circle cx="-34.2" cy="-14.2" r="2.2" fill="var(--sk-navy)"/>
      <circle cx="-14.2" cy="-34.2" r="2.2" fill="var(--sk-navy)"/>
      <circle cx="14.2" cy="-34.2" r="2.2" fill="var(--sk-navy)"/>
      <circle cx="34.2" cy="-14.2" r="2.2" fill="var(--sk-navy)"/>
    </g>

    <!-- Reusable inner race + shaft with keyway centered at (0,0) -->
    <g id="motor-decision-shaft-shape">
      <!-- Inner race ring -->
      <circle cx="0" cy="0" r="28" fill="var(--sk-pale)" stroke="var(--sk-blue-line)" stroke-width="2.5"/>
      <!-- Steel shaft -->
      <circle cx="0" cy="0" r="19" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="3.5"/>
      <!-- Second flat tone on lower-right half of shaft -->
      <path d="M-13.4 13.4 A19 19 0 0 0 13.4 -13.4 L0 0 Z" fill="var(--sk-blue-band)"/>
      <circle cx="0" cy="0" r="19" fill="none" stroke="var(--sk-navy)" stroke-width="3.5"/>
      <!-- Keyway and key at 12 o'clock -->
      <rect x="-5" y="-21.5" width="10" height="8.5" rx="1.5" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2.5"/>
      <!-- Center lathe mark & index line for clear clockwise reading -->
      <line x1="0" y1="-12" x2="0" y2="-4" stroke="var(--sk-card)" stroke-width="2.5" stroke-linecap="round"/>
      <circle cx="0" cy="0" r="3.5" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2"/>
    </g>

    <!-- Reusable pillow-block mounting flange on left of bearing (centered at bearing 0,0) -->
    <g id="motor-decision-housing-flange">
      <ellipse cx="0" cy="60" rx="66" ry="5" fill="var(--sk-pale-strong)"/>
      <path d="M-86 -44 L-44 -44 L-44 44 L-86 44 Q-92 44 -92 38 L-92 -38 Q-92 -44 -86 -44 Z" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="3.5" stroke-linejoin="round"/>
      <rect x="-92" y="-34" width="12" height="68" fill="var(--sk-pale-strong)"/>
      <path d="M-86 -44 L-44 -44 L-44 44 L-86 44 Q-92 44 -92 38 L-92 -38 Q-92 -44 -86 -44 Z" fill="none" stroke="var(--sk-navy)" stroke-width="3.5" stroke-linejoin="round"/>
      <!-- Top & bottom hex mounting bolts -->
      <polygon points="-74,-31 -67,-35 -60,-31 -60,-23 -67,-19 -74,-23" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2.2" stroke-linejoin="round"/>
      <circle cx="-67" cy="-27" r="2.2" fill="var(--sk-blue-line)"/>
      <polygon points="-74,23 -67,19 -60,23 -60,31 -67,35 -74,31" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2.2" stroke-linejoin="round"/>
      <circle cx="-67" cy="27" r="2.2" fill="var(--sk-blue-line)"/>
      <!-- Accelerometer pickup stud on upper-right housing shoulder -->
      <g transform="rotate(-32)">
        <rect x="57" y="-7" width="13" height="14" rx="2" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="2.5"/>
        <rect x="70" y="-4" width="6" height="8" rx="1" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="2"/>
      </g>
    </g>
  </defs>
  <g transform="translate(0 29)">

  <!-- Subtle horizontal lane dividers (in gaps between sentences, never behind text) -->
  <line x1="76" y1="415" x2="1844" y2="415" stroke="var(--sk-pale-border)" stroke-width="2" stroke-dasharray="8 8"/>
  <line x1="76" y1="549" x2="1844" y2="549" stroke="var(--sk-pale-border)" stroke-width="2" stroke-dasharray="8 8"/>

  <!-- Header band (y 238 to 280): axis unit and allowed labels -->
  <g id="motor-decision-header">
    <text id="motor-decision-unit" x="324" y="272" text-anchor="end" font-family="inherit" font-size="40" font-weight="650" fill="var(--sk-navy)">m/s²</text>

    <g id="motor-decision-label-same">
      <rect x="476" y="238" width="300" height="42" rx="8" fill="var(--sk-card)" stroke="var(--sk-pale-border)" stroke-width="2"/>
      <text x="626" y="272" text-anchor="middle" font-family="inherit" font-size="40" font-weight="650" fill="var(--sk-navy)">Same settings</text>
    </g>

    <g id="motor-decision-label-open">
      <rect x="1008" y="238" width="344" height="42" rx="8" fill="var(--sk-card)" stroke="var(--sk-pale-border)" stroke-width="2"/>
      <text x="1180" y="272" text-anchor="middle" font-family="inherit" font-size="40" font-weight="650" fill="var(--sk-navy)">Cause still open</text>
    </g>

    <g id="motor-decision-label-next">
      <rect x="1428" y="238" width="384" height="42" rx="8" fill="var(--sk-card)" stroke="var(--sk-pale-border)" stroke-width="2"/>
      <text x="1620" y="272" text-anchor="middle" font-family="inherit" font-size="40" font-weight="650" fill="var(--sk-navy)">Next measurement</text>
    </g>
  </g>

  <!-- ==================== LANE 1: HEALTHY ==================== -->
  <g id="motor-decision-lane-1">
    <!-- Bearing 1 (Healthy: intact outer raceway, no notch) -->
    <g id="motor-decision-bearing-1" transform="translate(168 348)">
      <use href="#motor-decision-housing-flange"/>
      <!-- Signal cable from pickup stud toward scope -->
      <path d="M64 -39 C82 -50 112 -52 174 -52" fill="none" stroke="var(--sk-blue-line)" stroke-width="2.8" stroke-linecap="round"/>
      <!-- Fixed outer race -->
      <circle cx="0" cy="0" r="58" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="4"/>
      <circle cx="0" cy="0" r="46" fill="var(--sk-card)" stroke="var(--sk-blue-line)" stroke-width="2.5"/>
      <!-- Rotating cage + 8 steel balls -->
      <g id="motor-decision-cage-1">
        <use href="#motor-decision-cage-shape"/>
      </g>
      <!-- Rotating inner race + shaft with keyway -->
      <g id="motor-decision-shaft-1">
        <use href="#motor-decision-shaft-shape"/>
      </g>
    </g>

    <!-- Oscilloscope strip 1 -->
    <g id="motor-decision-scope-1">
      <rect x="344" y="288" width="562" height="120" rx="10" fill="var(--sk-card)" stroke="var(--sk-pale-border)" stroke-width="2.5"/>
      <line x1="344" y1="288" x2="344" y2="408" stroke="var(--sk-navy)" stroke-width="3.5" stroke-linecap="round"/>
      <g id="motor-decision-ticks-1"></g>
      <g clip-path="url(#motor-decision-clip-1)">
        <g id="motor-decision-grid-1"></g>
        <line x1="344" y1="348" x2="906" y2="348" stroke="var(--sk-blue-line)" stroke-width="2" stroke-dasharray="6 6"/>
        <path id="motor-decision-trace-1" d="" fill="none" stroke="var(--sk-blue-mid)" stroke-width="3" stroke-linejoin="round" stroke-linecap="round"/>
        <circle id="motor-decision-head-1" cx="902" cy="348" r="5" fill="var(--sk-navy)"/>
      </g>
    </g>

    <!-- Tool 1: Calendar page + Oil can (Routine monitoring) -->
    <g id="motor-decision-tool-1">
      <ellipse cx="1737" cy="402" rx="68" ry="5" fill="var(--sk-pale-strong)"/>
      <!-- Calendar pad (left) -->
      <g id="motor-decision-calendar">
        <rect x="1666" y="304" width="70" height="88" rx="8" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="3.5"/>
        <path d="M1666 312 Q1666 304 1674 304 L1728 304 Q1736 304 1736 312 L1736 326 L1666 326 Z" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="3.5" stroke-linejoin="round"/>
        <!-- Spiral binding rings -->
        <path d="M1682 296 L1682 312 M1701 296 L1701 312 M1720 296 L1720 312" stroke="var(--sk-navy)" stroke-width="3.5" stroke-linecap="round"/>
        <!-- Calendar day grid -->
        <rect x="1676" y="336" width="12" height="12" rx="2" fill="var(--sk-pale-strong)"/>
        <rect x="1695" y="336" width="12" height="12" rx="2" fill="var(--sk-pale-strong)"/>
        <rect x="1714" y="336" width="12" height="12" rx="2" fill="var(--sk-pale-strong)"/>
        <rect x="1676" y="355" width="12" height="12" rx="2" fill="var(--sk-pale-strong)"/>
        <rect x="1695" y="355" width="12" height="12" rx="2" fill="var(--sk-blue-mid)"/>
        <rect x="1714" y="355" width="12" height="12" rx="2" fill="var(--sk-pale-strong)"/>
        <rect x="1676" y="374" width="12" height="10" rx="2" fill="var(--sk-pale-strong)"/>
        <rect x="1695" y="374" width="12" height="10" rx="2" fill="var(--sk-pale-strong)"/>
        <!-- Turning corner page -->
        <g id="motor-decision-cal-page" transform="translate(1736 392)">
          <path d="M-20 0 L0 -20 L0 0 Z" fill="var(--sk-pale)" stroke="var(--sk-blue-line)" stroke-width="2.2" stroke-linejoin="round"/>
        </g>
      </g>

      <!-- Mechanical oil can (right) -->
      <g id="motor-decision-oilcan">
        <!-- Spout pointing left-up -->
        <path d="M1768 334 L1746 306 L1752 303 L1776 332 Z" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="2.8" stroke-linejoin="round"/>
        <!-- Animated oil drop -->
        <path id="motor-decision-oil-drop" d="M1747 312 C1747 312 1742 320 1742 323 A5 5 0 0 0 1752 323 C1752 320 1747 312 1747 312 Z" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="2"/>
        <!-- C-handle -->
        <path d="M1794 344 C1810 344 1810 380 1794 380" fill="none" stroke="var(--sk-navy)" stroke-width="4" stroke-linecap="round"/>
        <!-- Pump trigger lever -->
        <path id="motor-decision-oil-lever" d="M1792 346 L1804 336" stroke="var(--sk-blue-band)" stroke-width="4" stroke-linecap="round"/>
        <!-- Reservoir body -->
        <path d="M1758 342 L1790 342 L1796 392 L1752 392 Z" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="3.5" stroke-linejoin="round"/>
        <!-- Second flat tone on right face of oil can -->
        <path d="M1776 342 L1790 342 L1796 392 L1778 392 Z" fill="var(--sk-blue-line)" opacity="0.28"/>
        <path d="M1758 342 L1790 342 L1796 392 L1752 392 Z" fill="none" stroke="var(--sk-navy)" stroke-width="3.5" stroke-linejoin="round"/>
        <!-- Collar nut & oil band -->
        <rect x="1764" y="331" width="20" height="11" rx="2" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="2.5"/>
        <line x1="1755" y1="368" x2="1793" y2="368" stroke="var(--sk-blue-line)" stroke-width="2.5"/>
      </g>
    </g>
  </g>

  <!-- ==================== LANE 2: EARLY IMPACTS ==================== -->
  <g id="motor-decision-lane-2">
    <!-- Bearing 2 (Early impacts: fixed V-notch at 3 o'clock on outer raceway) -->
    <g id="motor-decision-bearing-2" transform="translate(168 482)">
      <use href="#motor-decision-housing-flange"/>
      <path d="M64 -39 C82 -50 112 -52 174 -52" fill="none" stroke="var(--sk-blue-line)" stroke-width="2.8" stroke-linecap="round"/>
      <!-- Fixed outer race -->
      <circle cx="0" cy="0" r="58" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="4"/>
      <circle cx="0" cy="0" r="46" fill="var(--sk-card)" stroke="var(--sk-blue-line)" stroke-width="2.5"/>
      <!-- Fixed outer-race notch at 3 o'clock -->
      <path d="M45 -8 L54 0 L45 8 Z" fill="var(--sk-accent-soft)" stroke="var(--sk-accent)" stroke-width="3" stroke-linejoin="round"/>
      <!-- Impact flash at notch (animated in draw) -->
      <g id="motor-decision-notch-flash-2" opacity="0">
        <circle cx="46" cy="0" r="11" fill="var(--sk-accent-soft)" stroke="var(--sk-accent)" stroke-width="2.5"/>
        <path d="M58 -10 L66 -15 M60 0 L69 0 M58 10 L66 15" stroke="var(--sk-accent)" stroke-width="3" stroke-linecap="round"/>
      </g>
      <!-- Rotating cage + 8 steel balls -->
      <g id="motor-decision-cage-2">
        <use href="#motor-decision-cage-shape"/>
      </g>
      <!-- Rotating inner race + shaft with keyway -->
      <g id="motor-decision-shaft-2">
        <use href="#motor-decision-shaft-shape"/>
      </g>
    </g>

    <!-- Oscilloscope strip 2 -->
    <g id="motor-decision-scope-2">
      <rect x="344" y="422" width="562" height="120" rx="10" fill="var(--sk-card)" stroke="var(--sk-pale-border)" stroke-width="2.5"/>
      <line x1="344" y1="422" x2="344" y2="542" stroke="var(--sk-navy)" stroke-width="3.5" stroke-linecap="round"/>
      <g id="motor-decision-ticks-2"></g>
      <g clip-path="url(#motor-decision-clip-2)">
        <g id="motor-decision-grid-2"></g>
        <line x1="344" y1="482" x2="906" y2="482" stroke="var(--sk-blue-line)" stroke-width="2" stroke-dasharray="6 6"/>
        <!-- Orange burst highlight zone at right edge when ring-down enters -->
        <rect id="motor-decision-burst-cue-2" x="850" y="426" width="54" height="112" rx="6" fill="var(--sk-accent-soft)" opacity="0"/>
        <path id="motor-decision-trace-2" d="" fill="none" stroke="var(--sk-blue-mid)" stroke-width="3" stroke-linejoin="round" stroke-linecap="round"/>
        <circle id="motor-decision-head-2" cx="902" cy="482" r="5" fill="var(--sk-accent)"/>
      </g>
    </g>

    <!-- Tool 2: Inspection magnifier over the notch following repeated bursts -->
    <g id="motor-decision-tool-2">
      <ellipse cx="1737" cy="536" rx="68" ry="5" fill="var(--sk-pale-strong)"/>
      <!-- Raceway specimen block with notch -->
      <path d="M1670 528 Q1726 508 1782 528 L1782 534 L1670 534 Z" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="3.2" stroke-linejoin="round"/>
      <path d="M1717 518 L1726 527 L1735 518" fill="var(--sk-accent-soft)" stroke="var(--sk-accent)" stroke-width="3" stroke-linejoin="round"/>

      <!-- Magnifier loupe group (rocks/tracks over notch in sync with bursts) -->
      <g id="motor-decision-magnifier">
        <!-- Handle -->
        <line x1="1751" y1="491" x2="1796" y2="528" stroke="var(--sk-navy)" stroke-width="13" stroke-linecap="round"/>
        <line x1="1751" y1="491" x2="1796" y2="528" stroke="var(--sk-blue-band)" stroke-width="7" stroke-linecap="round"/>
        <!-- Collar ferrule -->
        <rect x="1747" y="485" width="12" height="10" rx="2" transform="rotate(40 1753 490)" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="2.2"/>
        <!-- Lens glass background -->
        <circle cx="1726" cy="468" r="32" fill="var(--sk-card)"/>
        <!-- Magnified view inside lens -->
        <g clip-path="url(#motor-decision-mag-lens-clip)">
          <!-- Zoomed raceway curve with pronounced V-notch -->
          <path d="M1692 480 Q1712 475 1717 475 L1726 490 L1735 475 Q1740 475 1760 480 L1760 504 L1692 504 Z" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="3" stroke-linejoin="round"/>
          <path d="M1717 475 L1726 490 L1735 475" fill="var(--sk-accent-soft)" stroke="var(--sk-accent)" stroke-width="3.2" stroke-linejoin="round"/>
          <!-- Animated burst waves inside magnifier -->
          <g id="motor-decision-mag-burst" opacity="0.85">
            <path d="M1714 468 A13 13 0 0 1 1738 468" fill="none" stroke="var(--sk-accent)" stroke-width="2.8" stroke-linecap="round"/>
            <path d="M1707 460 A21 21 0 0 1 1745 460" fill="none" stroke="var(--sk-accent)" stroke-width="2.2" stroke-linecap="round" stroke-dasharray="5 4"/>
          </g>
          <!-- Flat textbook glass reflection lines -->
          <line x1="1704" y1="452" x2="1714" y2="444" stroke="var(--sk-pale-border)" stroke-width="3" stroke-linecap="round"/>
          <line x1="1710" y1="456" x2="1718" y2="449" stroke="var(--sk-pale-border)" stroke-width="2" stroke-linecap="round"/>
        </g>
        <!-- Outer lens bezel -->
        <circle cx="1726" cy="468" r="32" fill="none" stroke="var(--sk-blue-band)" stroke-width="7"/>
        <circle cx="1726" cy="468" r="35.5" fill="none" stroke="var(--sk-navy)" stroke-width="3"/>
        <circle cx="1726" cy="468" r="28.5" fill="none" stroke="var(--sk-navy)" stroke-width="2"/>
      </g>
    </g>
  </g>

  <!-- ==================== LANE 3: CLIPPED ==================== -->
  <g id="motor-decision-lane-3">
    <!-- Bearing 3 (Clipped: same notch, signal saturates sensor range) -->
    <g id="motor-decision-bearing-3" transform="translate(168 616)">
      <use href="#motor-decision-housing-flange"/>
      <path d="M64 -39 C82 -50 112 -52 174 -52" fill="none" stroke="var(--sk-accent)" stroke-width="3" stroke-linecap="round"/>
      <!-- Fixed outer race -->
      <circle cx="0" cy="0" r="58" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="4"/>
      <circle cx="0" cy="0" r="46" fill="var(--sk-card)" stroke="var(--sk-blue-line)" stroke-width="2.5"/>
      <!-- Fixed outer-race notch at 3 o'clock -->
      <path d="M45 -8 L54 0 L45 8 Z" fill="var(--sk-accent-soft)" stroke="var(--sk-accent)" stroke-width="3" stroke-linejoin="round"/>
      <!-- Impact flash at notch -->
      <g id="motor-decision-notch-flash-3" opacity="0">
        <circle cx="46" cy="0" r="11" fill="var(--sk-accent-soft)" stroke="var(--sk-accent)" stroke-width="2.5"/>
        <path d="M58 -10 L66 -15 M60 0 L69 0 M58 10 L66 15" stroke="var(--sk-accent)" stroke-width="3" stroke-linecap="round"/>
      </g>
      <!-- Rotating cage + 8 steel balls -->
      <g id="motor-decision-cage-3">
        <use href="#motor-decision-cage-shape"/>
      </g>
      <!-- Rotating inner race + shaft with keyway -->
      <g id="motor-decision-shaft-3">
        <use href="#motor-decision-shaft-shape"/>
      </g>
    </g>

    <!-- Oscilloscope strip 3 (with ±6 clipping rails) -->
    <g id="motor-decision-scope-3">
      <rect x="344" y="556" width="562" height="120" rx="10" fill="var(--sk-card)" stroke="var(--sk-pale-border)" stroke-width="2.5"/>
      <line x1="344" y1="556" x2="344" y2="676" stroke="var(--sk-navy)" stroke-width="3.5" stroke-linecap="round"/>
      <g id="motor-decision-ticks-3"></g>
      <g clip-path="url(#motor-decision-clip-3)">
        <g id="motor-decision-grid-3"></g>
        <!-- Saturation / clipping rail bands at ±6 m/s² (y = 616 ± 13.8) -->
        <g id="motor-decision-rails-3">
          <rect x="346" y="558" width="558" height="44.2" fill="var(--sk-accent-soft)" opacity="0.55"/>
          <rect x="346" y="629.8" width="558" height="44.2" fill="var(--sk-accent-soft)" opacity="0.55"/>
          <line x1="346" y1="602.2" x2="904" y2="602.2" stroke="var(--sk-accent)" stroke-width="3" stroke-dasharray="10 6"/>
          <line x1="346" y1="629.8" x2="904" y2="629.8" stroke="var(--sk-accent)" stroke-width="3" stroke-dasharray="10 6"/>
        </g>
        <line x1="344" y1="616" x2="906" y2="616" stroke="var(--sk-blue-line)" stroke-width="2" stroke-dasharray="6 6"/>
        <path id="motor-decision-trace-3" d="" fill="none" stroke="var(--sk-navy)" stroke-width="3" stroke-linejoin="round" stroke-linecap="round"/>
        <circle id="motor-decision-head-3" cx="902" cy="616" r="5" fill="var(--sk-accent)"/>
      </g>
    </g>

    <!-- Tool 3: Sensor with rotary range dial turned to a wider range -->
    <g id="motor-decision-tool-3">
      <ellipse cx="1737" cy="672" rx="64" ry="5" fill="var(--sk-pale-strong)"/>
      <!-- Top BNC connector + cable stub -->
      <rect x="1729" y="562" width="16" height="10" rx="2" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="2.5"/>
      <path d="M1737 562 C1737 554 1756 554 1766 560" fill="none" stroke="var(--sk-navy)" stroke-width="3.5" stroke-linecap="round"/>
      <!-- Bottom mounting stud -->
      <rect x="1729" y="662" width="16" height="8" rx="1.5" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="2.5"/>
      <!-- Sensor body enclosure -->
      <rect x="1678" y="572" width="118" height="90" rx="12" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="4"/>
      <!-- Corner screws -->
      <circle cx="1688" cy="582" r="3" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="1.8"/>
      <circle cx="1786" cy="582" r="3" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="1.8"/>
      <circle cx="1688" cy="652" r="3" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="1.8"/>
      <circle cx="1786" cy="652" r="3" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="1.8"/>
      <!-- Dial face -->
      <circle cx="1737" cy="618" r="35" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="3"/>
      <!-- Narrow range (orange) arc on left to wide range (blue) arc on right -->
      <path d="M1711 633 A30 30 0 0 1 1711 603" fill="none" stroke="var(--sk-accent)" stroke-width="5" stroke-linecap="round"/>
      <path d="M1717 596 A30 30 0 0 1 1763 633" fill="none" stroke="var(--sk-blue-mid)" stroke-width="5" stroke-linecap="round"/>
      <!-- Radial range ticks (5 positions: -120, -60, 0, +60, +120 deg from top) -->
      <g stroke="var(--sk-navy)" stroke-width="2.5" stroke-linecap="round">
        <line x1="1713" y1="632" x2="1718" y2="629"/>
        <line x1="1713" y1="604" x2="1718" y2="607"/>
        <line x1="1737" y1="590" x2="1737" y2="596"/>
        <line x1="1761" y1="604" x2="1756" y2="607"/>
        <line x1="1761" y1="632" x2="1756" y2="629"/>
      </g>
      <!-- Rotating range knob & pointer (rest position at narrow/clipped setting; turns CW to wide range) -->
      <g id="motor-decision-range-knob" transform="translate(1737 618)">
        <circle cx="0" cy="0" r="14" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="3"/>
        <polygon points="-4,-10 4,-10 0,-29" fill="var(--sk-accent)" stroke="var(--sk-navy)" stroke-width="2" stroke-linejoin="round"/>
        <circle cx="0" cy="0" r="4" fill="var(--sk-card)"/>
      </g>
    </g>
  </g>
  </g>
</svg>
`;
