JavaScript
FILE: scene.svg.js
const ART = `
<svg id="cook-several-tastes-svg" viewBox="0 236 1920 628" width="1920" height="628" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="A cook behind a counter testing broth taste with a spoon and potato texture with a fork, recording both observations on a slate to reach a decision.">
  <defs>
    <clipPath id="cook-several-tastes-clip">
      <rect x="0" y="236" width="1920" height="628"/>
    </clipPath>
    <clipPath id="cook-several-tastes-oven-win-clip">
      <rect x="44" y="576" width="194" height="106" rx="10"/>
    </clipPath>
    <clipPath id="cook-several-tastes-pot-clip">
      <path d="M456 596 H644 V686 Q644 708 620 708 H480 Q456 708 456 686 Z"/>
    </clipPath>
    <pattern id="cook-several-tastes-tile-pat" width="120" height="56" patternUnits="userSpaceOnUse">
      <rect width="120" height="56" fill="var(--sk-pale)"/>
      <path d="M0 28 H120 M0 56 H120 M0 0 V28 M60 28 V56 M120 0 V28" fill="none" stroke="var(--sk-pale-border)" stroke-width="1.6" opacity="0.55"/>
    </pattern>
  </defs>

  <g clip-path="url(#cook-several-tastes-clip)">

    <!-- 1. Calm wall & subway tile backsplash -->
    <g id="cook-several-tastes-wall">
      <rect x="0" y="236" width="1920" height="196" fill="#f2f6fb"/>
      <rect x="0" y="432" width="1920" height="276" fill="url(#cook-several-tastes-tile-pat)"/>
      <rect x="0" y="424" width="1920" height="12" fill="var(--sk-pale-strong)"/>
      <line x1="0" y1="424" x2="1920" y2="424" stroke="var(--sk-pale-border)" stroke-width="2.2"/>
      <line x1="0" y1="436" x2="1920" y2="436" stroke="var(--sk-blue-line)" stroke-width="3"/>
      <rect x="0" y="698" width="1920" height="10" fill="var(--sk-pale-strong)"/>
      <line x1="0" y1="698" x2="1920" y2="698" stroke="var(--sk-pale-border)" stroke-width="2"/>
      <line x1="274" y1="436" x2="274" y2="698" stroke="var(--sk-pale-border)" stroke-width="2"/>
      <line x1="1256" y1="436" x2="1256" y2="698" stroke="var(--sk-pale-border)" stroke-width="2"/>
      <line x1="1844" y1="436" x2="1844" y2="698" stroke="var(--sk-pale-border)" stroke-width="2"/>
    </g>

    <!-- 2. Wall spice shelf -->
    <g id="cook-several-tastes-spice-shelf">
      <path d="M38 468 V486 L56 468 Z" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="2.5" stroke-linejoin="round"/>
      <path d="M236 468 V486 L218 468 Z" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="2.5" stroke-linejoin="round"/>
      <circle cx="43" cy="474" r="2.2" fill="var(--sk-navy)"/>
      <circle cx="231" cy="474" r="2.2" fill="var(--sk-navy)"/>
      <rect x="20" y="458" width="234" height="11" rx="4" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="3"/>
      <line x1="24" y1="464" x2="250" y2="464" stroke="var(--sk-pale-border)" stroke-width="2"/>
    </g>

    <!-- 3. Spice jars on shelf (5 distinct shapes) -->
    <g id="cook-several-tastes-spice-jars">
      <!-- Jar 1: tall glass herb jar -->
      <rect x="34" y="410" width="32" height="48" rx="6" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2.6"/>
      <rect x="37" y="427" width="26" height="28" rx="3" fill="var(--sk-pale-strong)"/>
      <rect x="38" y="428" width="24" height="15" rx="2" fill="var(--sk-card)" stroke="var(--sk-blue-line)" stroke-width="1.6"/>
      <rect x="39" y="400" width="22" height="10" rx="3" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="2.4"/>
      <line x1="44" y1="402" x2="44" y2="408" stroke="var(--sk-pale)" stroke-width="1.8"/>
      <line x1="56" y1="402" x2="56" y2="408" stroke="var(--sk-pale)" stroke-width="1.8"/>
      <!-- Jar 2: squat round spice jar -->
      <rect x="78" y="422" width="38" height="36" rx="10" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2.6"/>
      <path d="M81 436 H113 V449 Q113 455 107 455 H87 Q81 455 81 449 Z" fill="var(--sk-blue-band)" opacity="0.22"/>
      <rect x="84" y="434" width="26" height="13" rx="2" fill="var(--sk-card)" stroke="var(--sk-blue-line)" stroke-width="1.6"/>
      <rect x="85" y="413" width="24" height="10" rx="3" fill="var(--sk-blue-deep)" stroke="var(--sk-navy)" stroke-width="2.4"/>
      <!-- Jar 3: cork-topped bottle -->
      <path d="M134 416 H152 V424 L161 432 V453 Q161 458 156 458 H130 Q125 458 125 453 V432 L134 424 Z" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2.6" stroke-linejoin="round"/>
      <rect x="128" y="438" width="30" height="17" rx="2" fill="var(--sk-pale-strong)"/>
      <line x1="133" y1="444" x2="153" y2="444" stroke="var(--sk-blue-line)" stroke-width="2"/>
      <rect x="136" y="405" width="14" height="12" rx="2" fill="var(--sk-pale-border)" stroke="var(--sk-navy)" stroke-width="2.4"/>
      <!-- Jar 4: salt cellar with lid knob -->
      <path d="M174 426 H204 L200 458 H178 Z" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="2.6" stroke-linejoin="round"/>
      <path d="M172 426 Q189 418 206 426 Z" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="2.4" stroke-linejoin="round"/>
      <circle cx="189" cy="417" r="4" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2.2"/>
      <line x1="181" y1="442" x2="197" y2="442" stroke="var(--sk-pale-border)" stroke-width="2"/>
      <!-- Jar 5: shaker cylinder -->
      <rect x="216" y="414" width="28" height="44" rx="5" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2.6"/>
      <rect x="219" y="435" width="22" height="20" rx="2" fill="var(--sk-pale-strong)"/>
      <path d="M218 414 Q230 404 242 414 Z" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="2.4" stroke-linejoin="round"/>
      <circle cx="226" cy="410" r="1.4" fill="var(--sk-navy)"/>
      <circle cx="230" cy="408" r="1.4" fill="var(--sk-navy)"/>
      <circle cx="234" cy="410" r="1.4" fill="var(--sk-navy)"/>
      <line x1="221" y1="426" x2="239" y2="426" stroke="var(--sk-blue-line)" stroke-width="1.8"/>
    </g>

    <!-- 4. Commercial left oven with glowing window -->
    <g id="cook-several-tastes-oven">
      <ellipse cx="141" cy="708" rx="126" ry="6" fill="var(--sk-navy)" opacity="0.1"/>
      <rect x="18" y="492" width="246" height="216" rx="10" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="4.2"/>
      <rect x="18" y="492" width="246" height="50" rx="10" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="4.2"/>
      <rect x="18" y="528" width="246" height="14" fill="var(--sk-pale)"/>
      <line x1="20" y1="542" x2="262" y2="542" stroke="var(--sk-navy)" stroke-width="3.6"/>
      <!-- Top louver vents -->
      <line x1="40" y1="504" x2="242" y2="504" stroke="var(--sk-pale-border)" stroke-width="2.4" stroke-linecap="round"/>
      <line x1="40" y1="510" x2="242" y2="510" stroke="var(--sk-pale-border)" stroke-width="2.4" stroke-linecap="round"/>
      <!-- Rotary knobs & indicator -->
      <circle cx="56" cy="527" r="11" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2.6"/>
      <line x1="56" y1="527" x2="62" y2="520" stroke="var(--sk-navy)" stroke-width="2.6" stroke-linecap="round"/>
      <circle cx="96" cy="527" r="11" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2.6"/>
      <line x1="96" y1="527" x2="90" y2="520" stroke="var(--sk-navy)" stroke-width="2.6" stroke-linecap="round"/>
      <rect x="122" y="518" width="38" height="18" rx="4" fill="var(--sk-blue-deep)" stroke="var(--sk-navy)" stroke-width="2.2"/>
      <circle cx="132" cy="527" r="3" fill="var(--sk-accent)"/>
      <line x1="140" y1="527" x2="153" y2="527" stroke="var(--sk-pale)" stroke-width="2.2" stroke-linecap="round"/>
      <circle cx="186" cy="527" r="11" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2.6"/>
      <line x1="186" y1="527" x2="194" y2="523" stroke="var(--sk-navy)" stroke-width="2.6" stroke-linecap="round"/>
      <circle cx="226" cy="527" r="11" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2.6"/>
      <line x1="226" y1="527" x2="226" y2="518" stroke="var(--sk-navy)" stroke-width="2.6" stroke-linecap="round"/>
      <!-- Door outer & hinges -->
      <rect x="30" y="552" width="222" height="144" rx="8" fill="var(--sk-card)" stroke="var(--sk-blue-line)" stroke-width="3"/>
      <rect x="40" y="559" width="202" height="10" rx="5" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="2.8"/>
      <rect x="52" y="554" width="12" height="16" rx="2" fill="var(--sk-navy)"/>
      <rect x="218" y="554" width="12" height="16" rx="2" fill="var(--sk-navy)"/>
      <rect x="26" y="676" width="8" height="14" rx="2" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="2"/>
      <rect x="248" y="676" width="8" height="14" rx="2" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="2"/>
      <!-- Glowing window (flat soft orange + pulsing element bars) -->
      <rect x="44" y="576" width="194" height="106" rx="10" fill="var(--sk-accent-soft)" stroke="var(--sk-navy)" stroke-width="3.2"/>
      <g clip-path="url(#cook-several-tastes-oven-win-clip)">
        <rect id="cook-several-tastes-oven-glow" x="44" y="576" width="194" height="106" fill="var(--sk-accent)" opacity="0.2"/>
        <path id="cook-several-tastes-oven-coil" d="M58 591 H224 M58 671 H224" fill="none" stroke="var(--sk-accent)" stroke-width="5" stroke-linecap="round" opacity="0.68"/>
        <rect x="78" y="622" width="126" height="22" rx="6" fill="var(--sk-card)" stroke="var(--sk-accent)" stroke-width="2.4" opacity="0.88"/>
        <path d="M90 622 Q141 602 192 622 Z" fill="var(--sk-accent-soft)" stroke="var(--sk-accent)" stroke-width="2.2"/>
        <line x1="48" y1="644" x2="234" y2="644" stroke="var(--sk-navy)" stroke-width="3"/>
        <line x1="48" y1="652" x2="234" y2="652" stroke="var(--sk-blue-line)" stroke-width="2"/>
        <line x1="88" y1="644" x2="88" y2="652" stroke="var(--sk-navy)" stroke-width="2"/>
        <line x1="141" y1="644" x2="141" y2="652" stroke="var(--sk-navy)" stroke-width="2"/>
        <line x1="194" y1="644" x2="194" y2="652" stroke="var(--sk-navy)" stroke-width="2"/>
      </g>
      <rect x="44" y="576" width="194" height="106" rx="10" fill="none" stroke="var(--sk-navy)" stroke-width="3.2"/>
    </g>

    <!-- 5. Pan rail & 3 independently swaying hanging utensils -->
    <g id="cook-several-tastes-pan-rail">
      <rect x="282" y="405" width="184" height="10" rx="5" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="3"/>
      <rect x="286" y="400" width="16" height="20" rx="3" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="2.5"/>
      <rect x="446" y="400" width="16" height="20" rx="3" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="2.5"/>
      <circle cx="294" cy="404" r="1.8" fill="var(--sk-card)"/>
      <circle cx="294" cy="416" r="1.8" fill="var(--sk-card)"/>
      <circle cx="454" cy="404" r="1.8" fill="var(--sk-card)"/>
      <circle cx="454" cy="416" r="1.8" fill="var(--sk-card)"/>
    </g>

    <!-- Pan 1: small saucepan (sways around hook 324, 412) -->
    <g id="cook-several-tastes-pan-1" transform="translate(324 412)">
      <path d="M0 0 C-5 4 -5 10 0 13 C4 16 4 20 0 22" fill="none" stroke="var(--sk-navy)" stroke-width="2.8" stroke-linecap="round"/>
      <rect x="-5" y="18" width="10" height="58" rx="4" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="2.8"/>
      <circle cx="0" cy="25" r="2.6" fill="var(--sk-card)"/>
      <circle cx="-16" cy="100" r="28" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="3.6"/>
      <circle cx="-16" cy="100" r="20" fill="var(--sk-pale)" stroke="var(--sk-blue-line)" stroke-width="2.4"/>
      <path d="M-30 106 A18 18 0 0 0 -2 106" fill="none" stroke="var(--sk-pale-border)" stroke-width="2"/>
      <rect x="-8" y="70" width="16" height="10" rx="2" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="2.2"/>
      <circle cx="-3" cy="75" r="1.7" fill="var(--sk-navy)"/>
      <circle cx="3" cy="75" r="1.7" fill="var(--sk-navy)"/>
    </g>

    <!-- Pan 2: wide frying skillet (sways around hook 394, 412) -->
    <g id="cook-several-tastes-pan-2" transform="translate(394 412)">
      <path d="M0 0 C-5 4 -5 10 0 13 C4 16 4 20 0 22" fill="none" stroke="var(--sk-navy)" stroke-width="2.8" stroke-linecap="round"/>
      <rect x="-6" y="18" width="12" height="102" rx="5" fill="var(--sk-blue-deep)" stroke="var(--sk-navy)" stroke-width="2.8"/>
      <circle cx="0" cy="26" r="2.8" fill="var(--sk-card)"/>
      <circle cx="0" cy="154" r="40" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="4"/>
      <circle cx="0" cy="154" r="32" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="2.4"/>
      <circle cx="0" cy="154" r="22" fill="var(--sk-pale)" stroke="var(--sk-pale-border)" stroke-width="2"/>
      <rect x="-9" y="114" width="18" height="10" rx="2" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="2.2"/>
      <circle cx="-4" cy="119" r="1.8" fill="var(--sk-navy)"/>
      <circle cx="4" cy="119" r="1.8" fill="var(--sk-navy)"/>
    </g>

    <!-- Pan 3: slotted skimmer (sways around hook 438, 412) -->
    <g id="cook-several-tastes-pan-3" transform="translate(438 412)">
      <path d="M0 0 C4 4 4 10 0 13 C-4 16 -4 20 0 22" fill="none" stroke="var(--sk-navy)" stroke-width="2.6" stroke-linecap="round"/>
      <rect x="-3.5" y="18" width="7" height="68" rx="3" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="2.5"/>
      <circle cx="0" cy="24" r="1.9" fill="var(--sk-navy)"/>
      <ellipse cx="0" cy="100" rx="15" ry="18" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="3"/>
      <line x1="-8" y1="95" x2="8" y2="95" stroke="var(--sk-blue-line)" stroke-width="2.2" stroke-linecap="round"/>
      <line x1="-9" y1="101" x2="9" y2="101" stroke="var(--sk-blue-line)" stroke-width="2.2" stroke-linecap="round"/>
      <line x1="-7" y1="107" x2="7" y2="107" stroke="var(--sk-blue-line)" stroke-width="2.2" stroke-linecap="round"/>
    </g>

    <!-- 6. Resting pot lid on countertop left -->
    <g id="cook-several-tastes-pot-lid">
      <ellipse cx="364" cy="708" rx="64" ry="5" fill="var(--sk-navy)" opacity="0.1"/>
      <path d="M304 699 Q364 666 424 699 Z" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="3.6" stroke-linejoin="round"/>
      <path d="M364 676 Q396 680 422 699 H364 Z" fill="var(--sk-pale)"/>
      <rect x="298" y="698" width="132" height="9" rx="4" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="3.2"/>
      <rect x="357" y="672" width="14" height="9" rx="2" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="2.4"/>
      <rect x="348" y="665" width="32" height="9" rx="4" fill="var(--sk-blue-deep)" stroke="var(--sk-navy)" stroke-width="2.6"/>
    </g>

    <!-- 7. Cook upper body (breathing container wraps torso, scarf, head, and arms) -->
    <g id="cook-several-tastes-cook-upper">

      <!-- Torso & chef coat -->
      <g id="cook-several-tastes-cook-torso">
        <path d="M724 532 C724 504 756 492 798 492 H912 C954 492 986 504 986 532 L1002 708 H708 Z" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="4.4" stroke-linejoin="round"/>
        <path d="M912 492 C954 492 986 504 986 532 L1002 708 H942 L930 538 Z" fill="var(--sk-pale)"/>
        <!-- Re-stroke crisp outer silhouette over right shade -->
        <path d="M724 532 C724 504 756 492 798 492 H912 C954 492 986 504 986 532 L1002 708 H708 Z" fill="none" stroke="var(--sk-navy)" stroke-width="4.4" stroke-linejoin="round"/>
        <!-- Mandarin collar & double-breasted placket -->
        <path d="M812 492 L855 524 L898 492" fill="none" stroke="var(--sk-navy)" stroke-width="3.2" stroke-linejoin="round"/>
        <path d="M812 522 V612 M898 522 V612" fill="none" stroke="var(--sk-pale-border)" stroke-width="2.2"/>
        <!-- Left chest pocket + pen -->
        <rect x="752" y="544" width="44" height="28" rx="3" fill="var(--sk-pale)" stroke="var(--sk-blue-line)" stroke-width="2.2"/>
        <line x1="752" y1="552" x2="796" y2="552" stroke="var(--sk-blue-line)" stroke-width="2"/>
        <rect x="762" y="528" width="7" height="24" rx="2" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="2"/>
        <rect x="774" y="534" width="6" height="18" rx="2" fill="var(--sk-blue-deep)" stroke="var(--sk-navy)" stroke-width="1.8"/>
        <!-- Double-breasted buttons (visible above apron bib) -->
        <circle cx="826" cy="542" r="4.2" fill="var(--sk-navy)"/>
        <circle cx="884" cy="542" r="4.2" fill="var(--sk-navy)"/>
        <circle cx="826" cy="568" r="4.2" fill="var(--sk-navy)"/>
        <circle cx="884" cy="568" r="4.2" fill="var(--sk-navy)"/>
        <!-- Natural armhole seam arcs -->
        <path d="M750 510 C744 542 742 568 746 592" fill="none" stroke="var(--sk-pale-border)" stroke-width="2.4" stroke-linecap="round"/>
        <path d="M960 510 C966 542 968 568 964 592" fill="none" stroke="var(--sk-pale-border)" stroke-width="2.4" stroke-linecap="round"/>
      </g>

      <!-- Apron over chef coat -->
      <g id="cook-several-tastes-apron">
        <path d="M800 502 V578 M910 502 V578" fill="none" stroke="var(--sk-blue-band)" stroke-width="7" stroke-linecap="round"/>
        <path d="M792 574 H918 L926 628 H962 L972 708 H738 L748 628 H784 Z" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="4" stroke-linejoin="round"/>
        <path d="M888 574 H918 L926 628 H962 L972 708 H922 Z" fill="var(--sk-pale)" opacity="0.65"/>
        <path d="M792 574 H918 L926 628 H962 L972 708 H738 L748 628 H784 Z" fill="none" stroke="var(--sk-navy)" stroke-width="4" stroke-linejoin="round"/>
        <!-- Bib trim, buttons, waist ties -->
        <line x1="798" y1="582" x2="912" y2="582" stroke="var(--sk-blue-line)" stroke-width="2.2"/>
        <circle cx="803" cy="586" r="4" fill="var(--sk-blue-deep)" stroke="var(--sk-navy)" stroke-width="1.8"/>
        <circle cx="907" cy="586" r="4" fill="var(--sk-blue-deep)" stroke="var(--sk-navy)" stroke-width="1.8"/>
        <rect x="740" y="622" width="230" height="14" rx="5" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="2.8"/>
        <!-- Apron front pocket & stitching -->
        <path d="M806 654 H904 V708 H806 Z" fill="var(--sk-pale)" stroke="var(--sk-blue-line)" stroke-width="2.6" stroke-linejoin="round"/>
        <line x1="855" y1="654" x2="855" y2="708" stroke="var(--sk-pale-border)" stroke-width="2"/>
        <line x1="806" y1="664" x2="904" y2="664" stroke="var(--sk-pale-border)" stroke-width="2"/>
        <!-- Side towel tucked into waist tie -->
        <path d="M746 632 L782 632 L786 708 L742 708 Z" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2.8" stroke-linejoin="round"/>
        <line x1="754" y1="636" x2="754" y2="704" stroke="var(--sk-blue-mid)" stroke-width="3"/>
        <line x1="772" y1="636" x2="772" y2="704" stroke="var(--sk-blue-mid)" stroke-width="3"/>
      </g>

      <!-- Neck & knotted chef neckerchief/scarf -->
      <g id="cook-several-tastes-neck-scarf">
        <rect x="832" y="466" width="46" height="40" rx="8" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="3.6"/>
        <path d="M834 470 Q855 486 876 470 Z" fill="var(--sk-pale-strong)"/>
        <path d="M820 486 Q855 508 890 486 L898 506 Q855 524 812 506 Z" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="3.2" stroke-linejoin="round"/>
        <path d="M846 508 L830 554 L852 544 L858 510 Z" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="2.8" stroke-linejoin="round"/>
        <path d="M856 510 L862 546 L882 558 L868 508 Z" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="2.8" stroke-linejoin="round"/>
        <ellipse cx="855" cy="508" rx="13" ry="10" fill="var(--sk-blue-deep)" stroke="var(--sk-navy)" stroke-width="2.8"/>
      </g>

      <!-- Head, hair, hat, and animated face expressions (pivot at neck base 855, 488) -->
      <g id="cook-several-tastes-head" transform="translate(0 0)">
        <!-- Ears -->
        <ellipse cx="801" cy="422" rx="10" ry="14" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="3.4"/>
        <path d="M801 416 C797 418 797 426 802 428" fill="none" stroke="var(--sk-pale-border)" stroke-width="2.2" stroke-linecap="round"/>
        <ellipse cx="909" cy="422" rx="10" ry="14" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="3.4"/>
        <path d="M909 416 C913 418 913 426 908 428" fill="none" stroke="var(--sk-pale-border)" stroke-width="2.2" stroke-linecap="round"/>
        <!-- Face oval -->
        <path d="M803 396 C803 364 907 364 907 396 V430 C907 464 880 480 855 480 C830 480 803 464 803 430 Z" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="4.2" stroke-linejoin="round"/>
        <path d="M892 384 C901 392 907 404 907 430 C907 458 886 476 864 479 C880 468 892 448 892 424 Z" fill="var(--sk-pale)"/>
        <path d="M803 396 C803 364 907 364 907 396 V430 C907 464 880 480 855 480 C830 480 803 464 803 430 Z" fill="none" stroke="var(--sk-navy)" stroke-width="4.2" stroke-linejoin="round"/>
        <!-- Cheek flat tones & nose -->
        <ellipse cx="826" cy="438" rx="10" ry="5.5" fill="var(--sk-pale-strong)"/>
        <ellipse cx="884" cy="438" rx="10" ry="5.5" fill="var(--sk-pale-strong)"/>
        <path d="M854 416 Q848 430 852 436 Q858 439 863 434" fill="none" stroke="var(--sk-navy)" stroke-width="2.6" stroke-linecap="round" stroke-linejoin="round"/>
        <!-- Hair peeking cleanly under toque -->
        <path d="M798 370 C796 392 800 408 806 414 L809 390 C820 384 832 382 848 376 C864 382 880 382 900 390 L904 414 C910 406 914 390 912 370 Z" fill="var(--sk-navy)"/>

        <!-- Animated facial expressions -->
        <g id="cook-several-tastes-face-expr">
          <path id="cook-several-tastes-brow-l" d="M821 402 Q832 396 843 401" fill="none" stroke="var(--sk-navy)" stroke-width="3.6" stroke-linecap="round"/>
          <path id="cook-several-tastes-brow-r" d="M867 401 Q878 396 889 402" fill="none" stroke="var(--sk-navy)" stroke-width="3.6" stroke-linecap="round"/>
          <g id="cook-several-tastes-eye-l" transform="translate(833 417)">
            <ellipse cx="0" cy="0" rx="5.2" ry="6.2" fill="var(--sk-navy)"/>
            <circle cx="-1.6" cy="-2" r="1.8" fill="var(--sk-card)"/>
          </g>
          <g id="cook-several-tastes-eye-r" transform="translate(877 417)">
            <ellipse cx="0" cy="0" rx="5.2" ry="6.2" fill="var(--sk-navy)"/>
            <circle cx="-1.6" cy="-2" r="1.8" fill="var(--sk-card)"/>
          </g>
          <path id="cook-several-tastes-mouth-calm" d="M840 452 Q855 462 870 452" fill="none" stroke="var(--sk-navy)" stroke-width="3.4" stroke-linecap="round"/>
          <g id="cook-several-tastes-mouth-taste" opacity="0">
            <ellipse cx="855" cy="454" rx="8.5" ry="6" fill="var(--sk-blue-deep)" stroke="var(--sk-navy)" stroke-width="2.6"/>
            <path d="M848 456 Q855 453 862 456" fill="none" stroke="var(--sk-card)" stroke-width="1.8" stroke-linecap="round"/>
          </g>
        </g>

        <!-- Chef toque hat (tall pleated textbook silhouette) -->
        <path d="M792 326 C766 320 758 292 778 274 C786 252 818 244 834 256 C848 242 872 242 886 256 C904 244 934 254 938 278 C954 296 944 322 918 326 Z" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="4.2" stroke-linejoin="round"/>
        <path d="M886 256 C904 244 934 254 938 278 C954 296 944 322 918 326 H890 C906 312 910 282 886 256 Z" fill="var(--sk-pale)"/>
        <path d="M792 326 C766 320 758 292 778 274 C786 252 818 244 834 256 C848 242 872 242 886 256 C904 244 934 254 938 278 C954 296 944 322 918 326 Z" fill="none" stroke="var(--sk-navy)" stroke-width="4.2" stroke-linejoin="round"/>
        <path d="M812 326 C810 302 814 282 820 268 M840 326 C838 296 840 278 844 264 M870 326 C872 296 870 278 866 264 M898 326 C900 302 896 282 890 270" fill="none" stroke="var(--sk-pale-border)" stroke-width="2.2" stroke-linecap="round"/>
        <rect x="792" y="324" width="126" height="48" rx="6" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="4.2"/>
        <rect x="890" y="326" width="26" height="44" rx="4" fill="var(--sk-pale)"/>
        <line x1="796" y1="358" x2="914" y2="358" stroke="var(--sk-blue-line)" stroke-width="2.4"/>
        <line x1="796" y1="364" x2="914" y2="364" stroke="var(--sk-pale-border)" stroke-width="1.8"/>
      </g>

    </g>

    <!-- 8. Stockpot back half + simmering broth (behind spoon tip!) -->
    <g id="cook-several-tastes-pot-back">
      <ellipse cx="550" cy="708" rx="108" ry="6" fill="var(--sk-navy)" opacity="0.1"/>
      <ellipse cx="550" cy="596" rx="94" ry="14" fill="var(--sk-blue-deep)" stroke="var(--sk-navy)" stroke-width="3.6"/>
      <ellipse cx="550" cy="601" rx="88" ry="11" fill="var(--sk-blue-mid)" opacity="0.34"/>
      <ellipse cx="550" cy="601" rx="88" ry="11" fill="var(--sk-pale-strong)"/>
      <!-- Animated broth ripples -->
      <ellipse id="cook-several-tastes-ripple-1" cx="536" cy="601" rx="24" ry="4" fill="none" stroke="var(--sk-blue-line)" stroke-width="2.2" opacity="0.65"/>
      <ellipse id="cook-several-tastes-ripple-2" cx="574" cy="602" rx="16" ry="3" fill="none" stroke="var(--sk-blue-line)" stroke-width="2" opacity="0.5"/>
      <ellipse id="cook-several-tastes-ripple-3" cx="550" cy="601" rx="34" ry="5" fill="none" stroke="var(--sk-blue-mid)" stroke-width="1.8" opacity="0.35"/>
      <g id="cook-several-tastes-broth-herbs">
        <circle cx="516" cy="600" r="3" fill="var(--sk-blue-band)"/>
        <ellipse cx="556" cy="603" rx="4.5" ry="2" fill="var(--sk-blue-mid)"/>
        <circle cx="592" cy="600" r="2.6" fill="var(--sk-blue-band)"/>
      </g>
    </g>

    <!-- 9. Cook's right arm (viewer's LEFT — IK articulated wooden spoon arm) -->
    <g id="cook-several-tastes-arm-spoon">
      <g id="cook-several-tastes-sp-upper">
        <path d="M-12 -22 H92 C104 -22 104 22 92 22 H-12 C-26 22 -26 -22 -12 -22 Z" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="4" stroke-linejoin="round"/>
        <path d="M0 10 H88" fill="none" stroke="var(--sk-pale-strong)" stroke-width="9" stroke-linecap="round"/>
        <line x1="8" y1="-2" x2="78" y2="-2" stroke="var(--sk-pale-border)" stroke-width="2"/>
      </g>
      <g id="cook-several-tastes-sp-fore">
        <rect x="-8" y="-13" width="112" height="26" rx="12" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="3.8"/>
        <rect x="-12" y="-18" width="24" height="36" rx="7" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="3.6"/>
        <line x1="-2" y1="-16" x2="-2" y2="16" stroke="var(--sk-blue-line)" stroke-width="2"/>
        <line x1="22" y1="6" x2="90" y2="6" stroke="var(--sk-pale-strong)" stroke-width="6" stroke-linecap="round"/>
      </g>
      <!-- Wooden spoon (local grip at 0,0, bowl extends right along +X to x=+96) -->
      <g id="cook-several-tastes-spoon">
        <path d="M-18 -4 H74 L74 4 H-18 Z" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="3.2" stroke-linejoin="round"/>
        <line x1="-10" y1="0" x2="66" y2="0" stroke="var(--sk-pale-border)" stroke-width="1.6"/>
        <ellipse cx="90" cy="0" rx="20" ry="12" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="3.4"/>
        <ellipse cx="91" cy="0" rx="13" ry="7" fill="var(--sk-pale)" stroke="var(--sk-blue-line)" stroke-width="1.8"/>
        <ellipse id="cook-several-tastes-spoon-drop" cx="92" cy="-2" rx="11" ry="6" fill="var(--sk-accent-soft)" stroke="var(--sk-accent)" stroke-width="2.8" opacity="0"/>
        <circle id="cook-several-tastes-spoon-ring" cx="92" cy="0" r="24" fill="none" stroke="var(--sk-accent)" stroke-width="3.2" stroke-dasharray="6 5" opacity="0"/>
      </g>
      <!-- Hand clasping spoon grip -->
      <g id="cook-several-tastes-sp-hand">
        <rect x="-14" y="-12" width="28" height="24" rx="10" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="3.4"/>
        <line x1="-4" y1="-11" x2="-4" y2="11" stroke="var(--sk-pale-border)" stroke-width="2"/>
        <line x1="4" y1="-11" x2="4" y2="11" stroke="var(--sk-pale-border)" stroke-width="2"/>
        <ellipse cx="4" cy="-9" rx="7" ry="4.2" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="2.6"/>
      </g>
    </g>

    <!-- 10. Stockpot front wall (masks submerged spoon bowl tip naturally!) -->
    <g id="cook-several-tastes-pot-front">
      <!-- Side loop handles -->
      <path d="M456 626 H434 Q426 626 426 636 V650 Q426 660 434 660 H456" fill="none" stroke="var(--sk-navy)" stroke-width="8" stroke-linecap="round" stroke-linejoin="round"/>
      <path d="M456 626 H434 Q426 626 426 636 V650 Q426 660 434 660 H456" fill="none" stroke="var(--sk-pale-strong)" stroke-width="3.2" stroke-linecap="round" stroke-linejoin="round"/>
      <path d="M644 626 H666 Q674 626 674 636 V650 Q674 660 666 660 H644" fill="none" stroke="var(--sk-navy)" stroke-width="8" stroke-linecap="round" stroke-linejoin="round"/>
      <path d="M644 626 H666 Q674 626 674 636 V650 Q674 660 666 660 H644" fill="none" stroke="var(--sk-pale-strong)" stroke-width="3.2" stroke-linecap="round" stroke-linejoin="round"/>
      <!-- Cylinder body front half -->
      <path d="M456 596 A94 14 0 0 0 644 596 V686 Q644 708 620 708 H480 Q456 708 456 686 Z" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="4.2" stroke-linejoin="round"/>
      <path d="M590 606 A94 14 0 0 0 644 596 V686 Q644 708 620 708 H584 Z" fill="var(--sk-pale-strong)"/>
      <path d="M456 596 A94 14 0 0 0 644 596 V686 Q644 708 620 708 H480 Q456 708 456 686 Z" fill="none" stroke="var(--sk-navy)" stroke-width="4.2" stroke-linejoin="round"/>
      <!-- Rolled rim & structural bands -->
      <path d="M452 596 A98 15 0 0 0 648 596" fill="none" stroke="var(--sk-navy)" stroke-width="5.5" stroke-linecap="round"/>
      <path d="M452 596 A98 15 0 0 0 648 596" fill="none" stroke="var(--sk-card)" stroke-width="2" stroke-linecap="round"/>
      <path d="M458 672 A94 12 0 0 0 642 672" fill="none" stroke="var(--sk-blue-line)" stroke-width="2.2"/>
      <!-- Handle flange rivets -->
      <rect x="458" y="620" width="12" height="44" rx="3" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="2.2"/>
      <circle cx="464" cy="628" r="2.2" fill="var(--sk-navy)"/>
      <circle cx="464" cy="656" r="2.2" fill="var(--sk-navy)"/>
      <rect x="630" y="620" width="12" height="44" rx="3" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="2.2"/>
      <circle cx="636" cy="628" r="2.2" fill="var(--sk-navy)"/>
      <circle cx="636" cy="656" r="2.2" fill="var(--sk-navy)"/>
    </g>

    <!-- 11. Continuous rising steam wisps (strictly below p1!) -->
    <g id="cook-several-tastes-steam">
      <path id="cook-several-tastes-steam-1" d="M510 582 C500 554 522 532 512 504 C502 478 518 456 508 430" fill="none" stroke="var(--sk-pale-border)" stroke-width="4.5" stroke-linecap="round" opacity="0.6"/>
      <path id="cook-several-tastes-steam-2" d="M546 584 C558 552 536 528 548 498 C560 470 542 448 552 424" fill="none" stroke="var(--sk-pale-border)" stroke-width="5" stroke-linecap="round" opacity="0.7"/>
      <path id="cook-several-tastes-steam-3" d="M584 582 C572 556 594 530 582 502 C570 476 588 452 578 428" fill="none" stroke="var(--sk-pale-border)" stroke-width="4" stroke-linecap="round" opacity="0.55"/>
      <path id="cook-several-tastes-steam-4" d="M614 586 C624 562 608 540 618 516 C626 494 612 476 620 456" fill="none" stroke="var(--sk-pale-border)" stroke-width="3.6" stroke-linecap="round" opacity="0.45"/>
    </g>

    <!-- 12. Ceramic plate with garnish -->
    <g id="cook-several-tastes-plate">
      <ellipse cx="1124" cy="708" rx="108" ry="6" fill="var(--sk-navy)" opacity="0.1"/>
      <path d="M1050 698 H1198 L1190 708 H1058 Z" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="3.2" stroke-linejoin="round"/>
      <path d="M1016 682 H1232 Q1218 702 1196 702 H1052 Q1030 702 1016 682 Z" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="4" stroke-linejoin="round"/>
      <ellipse cx="1124" cy="682" rx="108" ry="12" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="3.6"/>
      <ellipse cx="1124" cy="683" rx="90" ry="8" fill="var(--sk-pale)" stroke="var(--sk-blue-line)" stroke-width="2.2"/>
      <!-- Subtle herb sprigs & seasoning dots -->
      <path d="M1046 686 Q1040 676 1052 674 Q1058 680 1046 686 Z" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="1.8"/>
      <path d="M1200 686 Q1208 675 1196 673 Q1190 680 1200 686 Z" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="1.8"/>
      <circle cx="1062" cy="688" r="2.2" fill="var(--sk-navy)"/>
      <circle cx="1186" cy="688" r="2.2" fill="var(--sk-navy)"/>
      <circle cx="1192" cy="683" r="1.8" fill="var(--sk-blue-line)"/>
    </g>

    <!-- 13. Deformable potato sample on plate -->
    <g id="cook-several-tastes-potato">
      <path id="cook-several-tastes-potato-body" d="M1058 694 C1050 662 1076 638 1124 638 C1172 638 1198 662 1190 694 Z" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="4" stroke-linejoin="round"/>
      <path id="cook-several-tastes-potato-shade" d="M1060 684 C1094 691 1154 691 1188 684 L1190 694 H1058 Z" fill="var(--sk-pale-border)" opacity="0.5"/>
      <path id="cook-several-tastes-potato-outline" d="M1058 694 C1050 662 1076 638 1124 638 C1172 638 1198 662 1190 694 Z" fill="none" stroke="var(--sk-navy)" stroke-width="4" stroke-linejoin="round"/>
      <path id="cook-several-tastes-potato-scores" d="M1098 648 Q1124 654 1150 648 M1104 658 Q1124 662 1144 658" fill="none" stroke="var(--sk-blue-line)" stroke-width="2.4" stroke-linecap="round"/>
      <g id="cook-several-tastes-potato-specks">
        <circle cx="1084" cy="672" r="2.6" fill="var(--sk-navy)" opacity="0.5"/>
        <circle cx="1102" cy="680" r="2" fill="var(--sk-navy)" opacity="0.45"/>
        <circle cx="1148" cy="676" r="2.5" fill="var(--sk-navy)" opacity="0.5"/>
        <circle cx="1166" cy="668" r="2.2" fill="var(--sk-navy)" opacity="0.45"/>
      </g>
      <path id="cook-several-tastes-potato-creases" d="M1076 672 Q1086 680 1094 676 M1154 676 Q1162 680 1172 672" fill="none" stroke="var(--sk-accent)" stroke-width="3" stroke-linecap="round" opacity="0"/>
      <path id="cook-several-tastes-potato-press-arc" d="M1094 652 Q1124 670 1154 652" fill="none" stroke="var(--sk-accent)" stroke-width="4.2" stroke-linecap="round" opacity="0"/>
    </g>

    <!-- 14. Cook's left arm (viewer's RIGHT — IK articulated fork arm) -->
    <g id="cook-several-tastes-arm-fork">
      <g id="cook-several-tastes-fk-upper">
        <path d="M-12 -22 H94 C106 -22 106 22 94 22 H-12 C-26 22 -26 -22 -12 -22 Z" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="4" stroke-linejoin="round"/>
        <path d="M0 10 H90" fill="none" stroke="var(--sk-pale-strong)" stroke-width="9" stroke-linecap="round"/>
        <line x1="8" y1="-2" x2="80" y2="-2" stroke="var(--sk-pale-border)" stroke-width="2"/>
      </g>
      <g id="cook-several-tastes-fk-fore">
        <rect x="-8" y="-13" width="112" height="26" rx="12" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="3.8"/>
        <rect x="-12" y="-18" width="24" height="36" rx="7" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="3.6"/>
        <line x1="-2" y1="-16" x2="-2" y2="16" stroke="var(--sk-blue-line)" stroke-width="2"/>
        <line x1="22" y1="6" x2="90" y2="6" stroke="var(--sk-pale-strong)" stroke-width="6" stroke-linecap="round"/>
      </g>
      <!-- Stainless tasting fork (origin 0,0 at hand palm; tines extend down +Y to +106) -->
      <g id="cook-several-tastes-fork">
        <rect x="-5" y="-22" width="10" height="82" rx="4" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="3"/>
        <path d="M-5 58 L-16 74 H16 L5 58 Z" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="3" stroke-linejoin="round"/>
        <line id="cook-several-tastes-tine-1" x1="-13" y1="74" x2="-13" y2="106" stroke="var(--sk-navy)" stroke-width="3.2" stroke-linecap="round"/>
        <line id="cook-several-tastes-tine-2" x1="-4.5" y1="74" x2="-4.5" y2="106" stroke="var(--sk-navy)" stroke-width="3.2" stroke-linecap="round"/>
        <line id="cook-several-tastes-tine-3" x1="4.5" y1="74" x2="4.5" y2="106" stroke="var(--sk-navy)" stroke-width="3.2" stroke-linecap="round"/>
        <line id="cook-several-tastes-tine-4" x1="13" y1="74" x2="13" y2="106" stroke="var(--sk-navy)" stroke-width="3.2" stroke-linecap="round"/>
        <line x1="-10" y1="75" x2="10" y2="75" stroke="var(--sk-blue-line)" stroke-width="2"/>
      </g>
      <!-- Hand clasping fork handle -->
      <g id="cook-several-tastes-fk-hand">
        <rect x="-14" y="-12" width="28" height="24" rx="10" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="3.4"/>
        <line x1="-4" y1="-11" x2="-4" y2="11" stroke="var(--sk-pale-border)" stroke-width="2"/>
        <line x1="4" y1="-11" x2="4" y2="11" stroke="var(--sk-pale-border)" stroke-width="2"/>
        <ellipse cx="-5" cy="-9" rx="7" ry="4.2" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="2.6"/>
      </g>
    </g>

    <!-- 15. Slate board standing firmly on counter right -->
    <g id="cook-several-tastes-slate-frame">
      <ellipse cx="1555" cy="708" rx="280" ry="6" fill="var(--sk-navy)" opacity="0.1"/>
      <!-- Two grounded stand feet -->
      <path d="M1320 698 L1312 708 H1358 L1350 698 Z" fill="var(--sk-blue-deep)" stroke="var(--sk-navy)" stroke-width="3" stroke-linejoin="round"/>
      <path d="M1760 698 L1752 708 H1798 L1790 698 Z" fill="var(--sk-blue-deep)" stroke="var(--sk-navy)" stroke-width="3" stroke-linejoin="round"/>
      <!-- Main slate bezel -->
      <rect x="1280" y="516" width="550" height="186" rx="14" fill="var(--sk-blue-deep)" stroke="var(--sk-navy)" stroke-width="4.4"/>
      <rect x="1296" y="532" width="518" height="154" rx="8" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2.8"/>
      <!-- Corner mounting rivets -->
      <circle cx="1290" cy="526" r="2.6" fill="var(--sk-pale-border)"/>
      <circle cx="1820" cy="526" r="2.6" fill="var(--sk-pale-border)"/>
      <circle cx="1290" cy="692" r="2.6" fill="var(--sk-pale-border)"/>
      <circle cx="1820" cy="692" r="2.6" fill="var(--sk-pale-border)"/>
      <!-- Top metal spring clip -->
      <rect x="1518" y="508" width="74" height="18" rx="5" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="3"/>
      <circle cx="1532" cy="517" r="2.5" fill="var(--sk-navy)"/>
      <circle cx="1578" cy="517" r="2.5" fill="var(--sk-navy)"/>
      <!-- Bottom chalk/marker tray + resting marker -->
      <rect x="1310" y="692" width="142" height="10" rx="3" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="2.4"/>
      <rect x="1332" y="688" width="74" height="8" rx="3" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2"/>
      <rect x="1386" y="688" width="20" height="8" rx="2" fill="var(--sk-accent)" stroke="var(--sk-navy)" stroke-width="2"/>
    </g>

    <!-- Slate interior content: Taste & Texture tick boxes + Step 2 Decision -->
    <g id="cook-several-tastes-slate-board">
      <line x1="1314" y1="609" x2="1540" y2="609" stroke="var(--sk-pale-border)" stroke-width="1.8"/>
      <!-- Active row highlight plates -->
      <rect id="cook-several-tastes-row1-hi" x="1308" y="544" width="224" height="54" rx="8" fill="var(--sk-accent-soft)" opacity="0"/>
      <rect id="cook-several-tastes-row2-hi" x="1308" y="620" width="224" height="54" rx="8" fill="var(--sk-accent-soft)" opacity="0"/>

      <!-- Row 1: Taste checkbox + checkmark stroke + label -->
      <rect id="cook-several-tastes-box-taste" x="1318" y="552" width="38" height="38" rx="6" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="3.2"/>
      <path id="cook-several-tastes-check-taste" d="M1326 571 L1335 581 L1350 561" fill="none" stroke="var(--sk-accent)" stroke-width="5" stroke-linecap="round" stroke-linejoin="round" pathLength="1" stroke-dasharray="1" stroke-dashoffset="1"/>
      <text x="1374" y="585" font-family="inherit" font-size="40" font-weight="650" fill="var(--sk-navy)">Taste</text>

      <!-- Row 2: Texture checkbox + checkmark stroke + label -->
      <rect id="cook-several-tastes-box-texture" x="1318" y="628" width="38" height="38" rx="6" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="3.2"/>
      <path id="cook-several-tastes-check-texture" d="M1326 647 L1335 657 L1350 637" fill="none" stroke="var(--sk-accent)" stroke-width="5" stroke-linecap="round" stroke-linejoin="round" pathLength="1" stroke-dasharray="1" stroke-dashoffset="1"/>
      <text x="1374" y="661" font-family="inherit" font-size="40" font-weight="650" fill="var(--sk-navy)">Texture</text>
    </g>

    <!-- Step 2 only: merging bracket, arrow, and Decision badge (hidden before Step 2!) -->
    <g id="cook-several-tastes-decision-group" opacity="0">
      <path id="cook-several-tastes-dec-bracket" d="M1536 571 H1556 V647 H1536" fill="none" stroke="var(--sk-navy)" stroke-width="4" stroke-linecap="round" stroke-linejoin="round" pathLength="1" stroke-dasharray="1" stroke-dashoffset="1"/>
      <line id="cook-several-tastes-dec-arrow" x1="1556" y1="609" x2="1596" y2="609" stroke="var(--sk-navy)" stroke-width="4" stroke-linecap="round" pathLength="1" stroke-dasharray="1" stroke-dashoffset="1"/>
      <path id="cook-several-tastes-dec-head" d="M1588 598 L1604 609 L1588 620" fill="none" stroke="var(--sk-navy)" stroke-width="4" stroke-linecap="round" stroke-linejoin="round" opacity="0"/>
      <rect id="cook-several-tastes-dec-pill" x="1610" y="576" width="194" height="66" rx="14" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="3.6"/>
      <rect id="cook-several-tastes-dec-pulse" x="1610" y="576" width="194" height="66" rx="14" fill="var(--sk-accent-soft)" stroke="var(--sk-accent)" stroke-width="4" opacity="0"/>
      <text x="1707" y="623" text-anchor="middle" font-family="inherit" font-size="40" font-weight="650" fill="var(--sk-navy)">Decision</text>
    </g>

    <!-- 16. Full-width foreground restaurant counter & cabinets -->
    <g id="cook-several-tastes-counter">
      <!-- Folded kitchen cloths resting near far-right edge -->
      <rect x="1854" y="678" width="66" height="16" rx="5" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="3"/>
      <rect x="1862" y="692" width="58" height="16" rx="5" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="3"/>
      <line x1="1868" y1="700" x2="1918" y2="700" stroke="var(--sk-blue-mid)" stroke-width="2.6"/>

      <!-- Main countertop slab -->
      <rect x="0" y="708" width="1920" height="32" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="4.4"/>
      <line x1="0" y1="728" x2="1920" y2="728" stroke="var(--sk-pale-border)" stroke-width="2.4"/>
      <rect x="0" y="740" width="1920" height="12" fill="var(--sk-pale-strong)"/>
      <line x1="0" y1="740" x2="1920" y2="740" stroke="var(--sk-navy)" stroke-width="3.4"/>

      <!-- Base cabinet facade (6 symmetrical bays spanning full slide) -->
      <rect x="0" y="752" width="1920" height="112" fill="var(--sk-pale)"/>
      <g stroke="var(--sk-blue-line)" stroke-width="2.8">
        <line x1="320" y1="752" x2="320" y2="864"/>
        <line x1="640" y1="752" x2="640" y2="864"/>
        <line x1="960" y1="752" x2="960" y2="864"/>
        <line x1="1280" y1="752" x2="1280" y2="864"/>
        <line x1="1600" y1="752" x2="1600" y2="864"/>
      </g>
      <!-- Cabinet doors & drawers with handles and bolts -->
      <!-- Bay 1 -->
      <rect x="24" y="766" width="272" height="90" rx="6" fill="var(--sk-card)" stroke="var(--sk-blue-line)" stroke-width="2.4"/>
      <line x1="24" y1="808" x2="296" y2="808" stroke="var(--sk-pale-border)" stroke-width="2"/>
      <rect x="118" y="782" width="84" height="10" rx="5" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="2.4"/>
      <rect x="118" y="830" width="84" height="10" rx="5" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="2.4"/>
      <!-- Bay 2 (with towel bar & hanging striped kitchen towel) -->
      <rect x="344" y="766" width="272" height="90" rx="6" fill="var(--sk-card)" stroke="var(--sk-blue-line)" stroke-width="2.4"/>
      <rect x="380" y="780" width="200" height="10" rx="5" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="2.6"/>
      <circle cx="388" cy="785" r="3" fill="var(--sk-navy)"/>
      <circle cx="572" cy="785" r="3" fill="var(--sk-navy)"/>
      <path d="M430 778 H514 L520 854 H424 Z" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="3" stroke-linejoin="round"/>
      <line x1="436" y1="782" x2="432" y2="850" stroke="var(--sk-blue-line)" stroke-width="2.4"/>
      <line x1="428" y1="830" x2="516" y2="830" stroke="var(--sk-blue-band)" stroke-width="3"/>
      <line x1="427" y1="840" x2="517" y2="840" stroke="var(--sk-blue-band)" stroke-width="3"/>
      <!-- Bay 3 -->
      <rect x="664" y="766" width="272" height="90" rx="6" fill="var(--sk-card)" stroke="var(--sk-blue-line)" stroke-width="2.4"/>
      <line x1="800" y1="766" x2="800" y2="856" stroke="var(--sk-pale-border)" stroke-width="2.2"/>
      <rect x="774" y="790" width="10" height="44" rx="5" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="2.4"/>
      <rect x="816" y="790" width="10" height="44" rx="5" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="2.4"/>
      <!-- Bay 4 -->
      <rect x="984" y="766" width="272" height="90" rx="6" fill="var(--sk-card)" stroke="var(--sk-blue-line)" stroke-width="2.4"/>
      <line x1="1120" y1="766" x2="1120" y2="856" stroke="var(--sk-pale-border)" stroke-width="2.2"/>
      <rect x="1094" y="790" width="10" height="44" rx="5" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="2.4"/>
      <rect x="1136" y="790" width="10" height="44" rx="5" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="2.4"/>
      <!-- Bay 5 -->
      <rect x="1304" y="766" width="272" height="90" rx="6" fill="var(--sk-card)" stroke="var(--sk-blue-line)" stroke-width="2.4"/>
      <line x1="1304" y1="808" x2="1576" y2="808" stroke="var(--sk-pale-border)" stroke-width="2"/>
      <rect x="1398" y="782" width="84" height="10" rx="5" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="2.4"/>
      <rect x="1398" y="830" width="84" height="10" rx="5" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="2.4"/>
      <!-- Bay 6 -->
      <rect x="1624" y="766" width="272" height="90" rx="6" fill="var(--sk-card)" stroke="var(--sk-blue-line)" stroke-width="2.4"/>
      <line x1="1624" y1="808" x2="1896" y2="808" stroke="var(--sk-pale-border)" stroke-width="2"/>
      <rect x="1718" y="782" width="84" height="10" rx="5" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="2.4"/>
      <rect x="1718" y="830" width="84" height="10" rx="5" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="2.4"/>
    </g>

  </g>
</svg>
`;

JavaScript
FILE: scene.js
Scene.register('cook-several-tastes', {
  els: null,
  currentStep: 1,
  lastPose: null,
  blendFrom: null,

  clamp01(v) {
    return v < 0 ? 0 : v > 1 ? 1 : v;
  },

  smooth(v) {
    const x = this.clamp01(v);
    return x * x * (3 - 2 * x);
  },

  lerp(a, b, u) {
    return a + (b - a) * u;
  },

  solveIK(sx, sy, hx, hy, L1, L2, bendSign) {
    const dx = hx - sx;
    const dy = hy - sy;
    let d = Math.hypot(dx, dy);
    const maxD = L1 + L2 - 0.5;
    const minD = Math.abs(L1 - L2) + 0.5;
    if (d > maxD) d = maxD;
    if (d < minD) d = minD;
    const baseAng = Math.atan2(dy, dx);
    let cosA = (L1 * L1 + d * d - L2 * L2) / (2 * L1 * d);
    if (cosA > 1) cosA = 1;
    if (cosA < -1) cosA = -1;
    const a = Math.acos(cosA);
    const upperAng = baseAng + bendSign * a;
    const ex = sx + Math.cos(upperAng) * L1;
    const ey = sy + Math.sin(upperAng) * L1;
    const foreAng = Math.atan2(hy - ey, hx - ex);
    return {
      ex,
      ey,
      upperDeg: (upperAng * 180) / Math.PI,
      foreDeg: (foreAng * 180) / Math.PI
    };
  },

  setup(api) {
    const q = (id) => api.slide.querySelector('#cook-several-tastes-' + id);
    this.els = {
      cookUpper: q('cook-upper'),
      head: q('head'),
      browL: q('brow-l'),
      browR: q('brow-r'),
      eyeL: q('eye-l'),
      eyeR: q('eye-r'),
      mouthCalm: q('mouth-calm'),
      mouthTaste: q('mouth-taste'),

      spUpper: q('sp-upper'),
      spFore: q('sp-fore'),
      spoon: q('spoon'),
      spHand: q('sp-hand'),
      spoonDrop: q('spoon-drop'),
      spoonRing: q('spoon-ring'),

      fkUpper: q('fk-upper'),
      fkFore: q('fk-fore'),
      fork: q('fork'),
      fkHand: q('fk-hand'),

      potatoBody: q('potato-body'),
      potatoShade: q('potato-shade'),
      potatoOutline: q('potato-outline'),
      potatoScores: q('potato-scores'),
      potatoSpecks: q('potato-specks'),
      potatoCreases: q('potato-creases'),
      potatoPressArc: q('potato-press-arc'),

      steam1: q('steam-1'),
      steam2: q('steam-2'),
      steam3: q('steam-3'),
      steam4: q('steam-4'),

      ripple1: q('ripple-1'),
      ripple2: q('ripple-2'),
      ripple3: q('ripple-3'),
      brothHerbs: q('broth-herbs'),

      pan1: q('pan-1'),
      pan2: q('pan-2'),
      pan3: q('pan-3'),

      ovenGlow: q('oven-glow'),
      ovenCoil: q('oven-coil'),

      row1Hi: q('row1-hi'),
      row2Hi: q('row2-hi'),
      checkTaste: q('check-taste'),
      checkTexture: q('check-texture'),

      decGroup: q('decision-group'),
      decBracket: q('dec-bracket'),
      decArrow: q('dec-arrow'),
      decHead: q('dec-head'),
      decPulse: q('dec-pulse')
    };

    this.currentStep = 1;
    this.lastPose = null;
    this.blendFrom = null;
    this.applyPose(this.computePose(1, 0, 0), 0);
  },

  step(n, api) {
    const nextStep = n >= 2 ? 2 : 1;
    if (this.lastPose && nextStep !== this.currentStep) {
      this.blendFrom = { ...this.lastPose, startT: api.stepStarted || 0 };
    } else if (!this.lastPose) {
      this.blendFrom = null;
    }
    this.currentStep = nextStep;
  },

  // Compute deterministic physical state from step index, total time t, and step elapsed time dt
  computePose(stepNum, t, stepDt) {
    const dt = Math.max(0, stepDt);
    let spoonLift = 0;      // 0 = resting in pot, 1 = raised to mouth
    let forkPress = 0;      // 0 = poised above potato, 1 = pressed down into potato
    let deform = 0;         // 0 = round dome, 1 = squished under fork tines
    let tasteHi = 0;        // 0..1 active orange highlight for Taste
    let textureHi = 0;      // 0..1 active orange highlight for Texture
    let check1 = 0;         // 0..1 stroke drawn for Taste checkbox
    let check2 = 0;         // 0..1 stroke drawn for Texture checkbox
    let decShow = 0;        // 0..1 visibility of Decision group (strictly 0 in Step 1!)
    let decDraw = 0;        // 0..1 bracket/arrow draw progress
    let decPulse = 0;       // 0..1 active Decision pulse
    let headTurn = 0;       // degrees around neck base (-left, +right)
    let headNod = 0;        // vertical px nod offset
    let browLift = 0;       // px upward eyebrow lift
    let mouthTaste = 0;     // 0..1 tasting expression blend

    if (stepNum === 1) {
      // Phase A: raise spoon to mouth (0.2 -> 1.5s), hold & taste (1.5 -> 2.4s), return (2.4 -> 3.4s)
      if (dt < 1.5) {
        spoonLift = this.smooth((dt - 0.2) / 1.3);
      } else if (dt < 2.4) {
        spoonLift = 1;
      } else if (dt < 3.4) {
        spoonLift = 1 - this.smooth((dt - 2.4) / 1.0);
      } else {
        spoonLift = 0;
      }

      // Taste reaction & checkbox 1 drawing stroke
      const tastePeak =
        dt < 1.4 ? 0 :
        dt < 1.7 ? this.smooth((dt - 1.4) / 0.3) :
        dt < 2.45 ? 1 :
        dt < 2.9 ? 1 - this.smooth((dt - 2.45) / 0.45) : 0;

      tasteHi = Math.max(tastePeak, spoonLift * 0.45);
      mouthTaste = tastePeak;
      check1 = this.smooth((dt - 1.65) / 0.55);

      // Phase B: press fork smoothly into potato (3.3 -> 4.6s), hold gently at end of Step 1
      if (dt >= 3.3) {
        forkPress = this.smooth((dt - 3.3) / 1.3);
        const pressDelay = this.clamp01((forkPress - 0.22) / 0.78);
        deform = Math.pow(pressDelay, 0.92);
        // Subtle live breathing yield while holding pressed after 5.4s
        if (dt > 5.4) {
          const micro = Math.sin((t - 5.4) * 1.9) * 0.045;
          forkPress = this.clamp01(1 + micro * 0.6);
          deform = this.clamp01(1 + micro);
        }
      }

      const texPeak = dt < 4.15 ? 0 : this.smooth((dt - 4.15) / 0.45);
      textureHi = dt < 5.8 ? texPeak : 0.45 + 0.2 * Math.sin((t - 5.8) * 1.9);
      check2 = this.smooth((dt - 4.5) / 0.55);

      // Natural head gaze, raised brows, and gentle nods
      const nodTaste = dt >= 1.6 && dt <= 2.45 ? Math.sin(((dt - 1.6) / 0.85) * Math.PI * 2) * 3.5 : 0;
      const nodTex = dt >= 4.45 && dt <= 5.25 ? Math.sin(((dt - 4.45) / 0.8) * Math.PI * 2) * 3 : 0;
      headTurn = -4.2 * spoonLift + 4.8 * forkPress;
      headNod = nodTaste + nodTex + 2.2 * Math.max(tastePeak, texPeak * 0.7);
      browLift = 5.2 * Math.max(tastePeak, texPeak * 0.9) + 1.4 * spoonLift;

      // Decision strictly invisible in Step 1
      decShow = 0;
      decDraw = 0;
      decPulse = 0;
    } else {
      // Step 2: Checkmarks already complete; Decision reveals cleanly; fork releases & motions repeat forever!
      check1 = 1;
      check2 = 1;
      decShow = this.smooth(dt / 0.35);
      decDraw = this.smooth((dt - 0.15) / 0.9);

      const cycleLen = 7.4;

      if (dt < 1.1) {
        // Initial fork release with viscoelastic potato rebound (zero jump from end of Step 1!)
        const rel = this.smooth(dt / 0.85);
        forkPress = 1 - rel;
        // Slight realistic damped spring overshoot as potato springs back
        const rebound = Math.exp(-dt * 4.5) * Math.cos(dt * 9.5);
        deform = Math.max(-0.08, Math.min(1, rebound * (1 - 0.15 * rel)));
        if (dt > 0.7) deform *= 1 - this.smooth((dt - 0.7) / 0.4);
        headTurn = 4.8 * forkPress;
        textureHi = (1 - rel) * 0.55;
      } else {
        // Repeating continuous cycle: Taste (0..3.0s) -> Texture (3.1..6.6s) -> brief calm settle (6.6..7.4s)
        const c = (dt - 1.1) % cycleLen;

        // Spoon tasting motion
        if (c < 1.25) {
          spoonLift = this.smooth(c / 1.25);
        } else if (c < 2.15) {
          spoonLift = 1;
        } else if (c < 3.1) {
          spoonLift = 1 - this.smooth((c - 2.15) / 0.95);
        } else {
          spoonLift = 0;
        }

        const tastePeak =
          c < 1.1 ? 0 :
          c < 1.38 ? this.smooth((c - 1.1) / 0.28) :
          c < 2.15 ? 1 :
          c < 2.55 ? 1 - this.smooth((c - 2.15) / 0.4) : 0;

        tasteHi = Math.max(tastePeak, spoonLift * 0.4);
        mouthTaste = tastePeak;

        // Fork press & release motion
        if (c >= 3.2 && c < 4.45) {
          forkPress = this.smooth((c - 3.2) / 1.25);
          deform = Math.pow(this.clamp01((forkPress - 0.22) / 0.78), 0.92);
        } else if (c >= 4.45 && c < 5.35) {
          forkPress = 1;
          deform = 1 + Math.sin(((c - 4.45) / 0.9) * Math.PI) * 0.05;
        } else if (c >= 5.35 && c < 6.45) {
          const r = this.smooth((c - 5.35) / 0.85);
          const u = c - 5.35;
          forkPress = 1 - r;
          const spring = Math.exp(-u * 4.8) * Math.cos(u * 10.2);
          deform = r < 0.92 ? Math.max(-0.07, spring * (1 - 0.1 * r)) : (1 - this.smooth((c - 6.15) / 0.3)) * spring;
        } else {
          forkPress = 0;
          deform = 0;
        }

        const texPeak =
          c < 4.25 ? 0 :
          c < 4.55 ? this.smooth((c - 4.25) / 0.3) :
          c < 5.35 ? 1 :
          c < 5.75 ? 1 - this.smooth((c - 5.35) / 0.4) : 0;

        textureHi = Math.max(texPeak, forkPress * 0.4);

        // Nods, gaze, brows
        const nodTaste = c >= 1.35 && c <= 2.15 ? Math.sin(((c - 1.35) / 0.8) * Math.PI * 2) * 3.4 : 0;
        const nodTex = c >= 4.45 && c <= 5.25 ? Math.sin(((c - 4.45) / 0.8) * Math.PI * 2) * 3 : 0;
        headTurn = -4.2 * spoonLift + 4.8 * forkPress;
        headNod = nodTaste + nodTex + 2.0 * Math.max(tastePeak, texPeak * 0.7);
        browLift = 5.0 * Math.max(tastePeak, texPeak * 0.85) + 1.3 * spoonLift;

        // Decision glows warmly whenever observations feed across the bracket
        const settleGlow =
          c >= 5.7 && c <= 7.3 ? Math.sin(((c - 5.7) / 1.6) * Math.PI) : 0;
        decPulse = this.clamp01(0.22 + 0.52 * settleGlow + 0.25 * Math.max(tastePeak, texPeak));
      }

      if (dt < 1.1) {
        decPulse = this.smooth(dt / 0.9) * 0.35;
      }
    }

    return {
      spoonLift,
      forkPress,
      deform,
      tasteHi,
      textureHi,
      check1,
      check2,
      decShow,
      decDraw,
      decPulse,
      headTurn,
      headNod,
      browLift,
      mouthTaste
    };
  },

  blendPoses(a, b, u) {
    const out = {};
    const keys = [
      'spoonLift', 'forkPress', 'deform', 'tasteHi', 'textureHi',
      'check1', 'check2', 'decShow', 'decDraw', 'decPulse',
      'headTurn', 'headNod', 'browLift', 'mouthTaste'
    ];
    for (let i = 0; i < keys.length; i++) {
      const k = keys[i];
      out[k] = this.lerp(a[k], b[k], u);
    }
    return out;
  },

  applyPose(p, t) {
    const e = this.els;
    if (!e) return;

    // 1. Quiet breathing on entire cook upper body (shoulders, head, arms together)
    const breathY = Math.sin(t * 1.48) * 2.4;
    e.cookUpper.setAttribute('transform', 'translate(0 ' + breathY.toFixed(2) + ')');

    // 2. Head turn + nod + facial expression
    e.head.setAttribute(
      'transform',
      'translate(0 ' + p.headNod.toFixed(2) + ') rotate(' + p.headTurn.toFixed(2) + ' 855 488)'
    );
    const bl = -p.browLift;
    e.browL.setAttribute('transform', 'translate(0 ' + bl.toFixed(2) + ')');
    e.browR.setAttribute('transform', 'translate(0 ' + bl.toFixed(2) + ')');

    // Gentle natural blink every ~4.7 s
    const blinkCycle = t % 4.7;
    const blinkScale =
      blinkCycle > 4.45 && blinkCycle < 4.62
        ? Math.max(0.12, Math.abs(Math.sin(((blinkCycle - 4.45) / 0.17) * Math.PI - Math.PI / 2)))
        : 1;
    e.eyeL.setAttribute('transform', 'translate(833 417) scale(1 ' + blinkScale.toFixed(2) + ')');
    e.eyeR.setAttribute('transform', 'translate(877 417) scale(1 ' + blinkScale.toFixed(2) + ')');

    e.mouthCalm.setAttribute('opacity', (1 - p.mouthTaste).toFixed(2));
    e.mouthTaste.setAttribute('opacity', p.mouthTaste.toFixed(2));

    // 3. Right arm (viewer's LEFT): Wooden spoon smoothly lifts from pot rim to lips
    const s = p.spoonLift;
    const liftArcY = -Math.sin(s * Math.PI) * 20;
    const handSx = this.lerp(562, 736, s);
    const handSy = this.lerp(508, 468, s) + liftArcY - breathY * (1 - s * 0.4);
    const spoonDeg = this.lerp(82, -6, s);

    const ikS = this.solveIK(734, 532, handSx, handSy, 102, 102, -1);
    e.spUpper.setAttribute('transform', 'translate(734 532) rotate(' + ikS.upperDeg.toFixed(2) + ')');
    e.spFore.setAttribute(
      'transform',
      'translate(' + ikS.ex.toFixed(2) + ' ' + ikS.ey.toFixed(2) + ') rotate(' + ikS.foreDeg.toFixed(2) + ')'
    );
    e.spoon.setAttribute(
      'transform',
      'translate(' + handSx.toFixed(2) + ' ' + handSy.toFixed(2) + ') rotate(' + spoonDeg.toFixed(2) + ')'
    );
    e.spHand.setAttribute(
      'transform',
      'translate(' + handSx.toFixed(2) + ' ' + handSy.toFixed(2) + ') rotate(' + (spoonDeg * 0.35).toFixed(2) + ')'
    );
    const dropOp = this.clamp01((s - 0.18) / 0.35);
    e.spoonDrop.setAttribute('opacity', dropOp.toFixed(2));
    e.spoonRing.setAttribute('opacity', (p.tasteHi * 0.92).toFixed(2));

    // 4. Left arm (viewer's RIGHT): Stainless fork presses vertically into potato
    const f = p.forkPress;
    const handFx = 1124;
    const handFy = this.lerp(520, 560, f) - breathY;
    const forkDeg = this.lerp(3, 0, f);

    const ikF = this.solveIK(976, 534, handFx, handFy, 98, 98, 1);
    e.fkUpper.setAttribute('transform', 'translate(976 534) rotate(' + ikF.upperDeg.toFixed(2) + ')');
    e.fkFore.setAttribute(
      'transform',
      'translate(' + ikF.ex.toFixed(2) + ' ' + ikF.ey.toFixed(2) + ') rotate(' + ikF.foreDeg.toFixed(2) + ')'
    );
    e.fork.setAttribute(
      'transform',
      'translate(' + handFx.toFixed(2) + ' ' + handFy.toFixed(2) + ') rotate(' + forkDeg.toFixed(2) + ')'
    );
    e.fkHand.setAttribute(
      'transform',
      'translate(' + handFx.toFixed(2) + ' ' + handFy.toFixed(2) + ') rotate(' + (forkDeg * 0.5).toFixed(2) + ')'
    );

    // 5. Deformable potato (base pinned firmly on plate well at y=694)
    const d = p.deform;
    const bulge = d * 14;         // flanks widen smoothly outward
    const crownY = 638 + d * 24;  // crown sinks under fork tines
    const sideY = 662 + d * 10;
    const xl = 1058 - bulge;
    const xr = 1190 + bulge;
    const cl = 1050 - bulge * 1.25;
    const cr = 1198 + bulge * 1.25;
    const dip = d > 0 ? d * 5.5 : 0;

    const potatoPath =
      'M' + xl.toFixed(1) + ' 694 ' +
      'C' + cl.toFixed(1) + ' ' + sideY.toFixed(1) + ' ' +
      (1076 - bulge * 0.5).toFixed(1) + ' ' + (crownY - dip * 0.35).toFixed(1) + ' ' +
      '1106 ' + (crownY + dip * 0.55).toFixed(1) + ' ' +
      'Q1124 ' + (crownY + dip * 1.45).toFixed(1) + ' ' +
      '1142 ' + (crownY + dip * 0.55).toFixed(1) + ' ' +
      'C' + (1172 + bulge * 0.5).toFixed(1) + ' ' + (crownY - dip * 0.35).toFixed(1) + ' ' +
      cr.toFixed(1) + ' ' + sideY.toFixed(1) + ' ' +
      xr.toFixed(1) + ' 694 Z';

    const shadePath =
      'M' + (xl + 2).toFixed(1) + ' 684 ' +
      'Q1124 ' + (691 + d * 2).toFixed(1) + ' ' + (xr - 2).toFixed(1) + ' 684 ' +
      'L' + xr.toFixed(1) + ' 694 H' + xl.toFixed(1) + ' Z';

    const scorePath =
      'M' + (1098 - bulge * 0.45).toFixed(1) + ' ' + (648 + d * 21).toFixed(1) +
      ' Q1124 ' + (654 + d * 24).toFixed(1) + ' ' + (1150 + bulge * 0.45).toFixed(1) + ' ' + (648 + d * 21).toFixed(1) +
      ' M' + (1104 - bulge * 0.35).toFixed(1) + ' ' + (658 + d * 17).toFixed(1) +
      ' Q1124 ' + (662 + d * 20).toFixed(1) + ' ' + (1144 + bulge * 0.35).toFixed(1) + ' ' + (658 + d * 17).toFixed(1);

    e.potatoBody.setAttribute('d', potatoPath);
    e.potatoOutline.setAttribute('d', potatoPath);
    e.potatoShade.setAttribute('d', shadePath);
    e.potatoScores.setAttribute('d', scorePath);

    const sxScale = 1 + d * 0.14;
    const syScale = 1 - d * 0.18;
    e.potatoSpecks.setAttribute(
      'transform',
      'translate(1124 694) scale(' + sxScale.toFixed(3) + ' ' + syScale.toFixed(3) + ') translate(-1124 -694)'
    );

    const pressOp = this.clamp01((d - 0.14) / 0.45);
    e.potatoCreases.setAttribute('opacity', pressOp.toFixed(2));
    e.potatoPressArc.setAttribute('opacity', (pressOp * 0.92).toFixed(2));
    e.potatoPressArc.setAttribute(
      'd',
      'M' + (1094 - bulge * 0.25).toFixed(1) + ' ' + (crownY + 4).toFixed(1) +
      ' Q1124 ' + (crownY + 18 + d * 6).toFixed(1) + ' ' +
      (1154 + bulge * 0.25).toFixed(1) + ' ' + (crownY + 4).toFixed(1)
    );

    // 6. Quiet continuous steam plumes (4 independent waves rising strictly below p1!)
    const steams = [
      { el: e.steam1, phase: 0.0, speed: 0.34, amp: 8, baseOp: 0.62 },
      { el: e.steam2, phase: 0.35, speed: 0.29, amp: 9, baseOp: 0.72 },
      { el: e.steam3, phase: 0.68, speed: 0.38, amp: 7, baseOp: 0.56 },
      { el: e.steam4, phase: 0.19, speed: 0.31, amp: 6, baseOp: 0.48 }
    ];
    for (let i = 0; i < steams.length; i++) {
      const st = steams[i];
      const u = (t * st.speed + st.phase) % 1;
      const dy = -u * 26;
      const dx = Math.sin(t * 1.4 + st.phase * 6.28) * st.amp;
      const fade = Math.sin(u * Math.PI);
      st.el.setAttribute('transform', 'translate(' + dx.toFixed(1) + ' ' + dy.toFixed(1) + ')');
      st.el.setAttribute('opacity', (0.14 + fade * st.baseOp).toFixed(2));
    }

    // 7. Simmering broth ripples & gently drifting herbs
    const r1 = (t * 0.55) % 1;
    const r2 = (t * 0.48 + 0.42) % 1;
    const r3 = (t * 0.41 + 0.73) % 1;
    e.ripple1.setAttribute('rx', (10 + r1 * 34).toFixed(1));
    e.ripple1.setAttribute('ry', (2 + r1 * 5).toFixed(1));
    e.ripple1.setAttribute('opacity', ((1 - r1) * 0.75).toFixed(2));
    e.ripple2.setAttribute('rx', (8 + r2 * 28).toFixed(1));
    e.ripple2.setAttribute('ry', (1.8 + r2 * 4.2).toFixed(1));
    e.ripple2.setAttribute('opacity', ((1 - r2) * 0.65).toFixed(2));
    e.ripple3.setAttribute('rx', (12 + r3 * 36).toFixed(1));
    e.ripple3.setAttribute('ry', (2 + r3 * 5.2).toFixed(1));
    e.ripple3.setAttribute('opacity', ((1 - r3) * 0.55).toFixed(2));
    e.brothHerbs.setAttribute(
      'transform',
      'translate(' + (Math.sin(t * 0.9) * 3.5).toFixed(1) + ' ' + (Math.cos(t * 1.3) * 1.1).toFixed(1) + ')'
    );

    // 8. Hanging pans subtle independent air-draft sway
    e.pan1.setAttribute('transform', 'translate(324 412) rotate(' + (Math.sin(t * 1.15) * 1.7).toFixed(2) + ')');
    e.pan2.setAttribute('transform', 'translate(394 412) rotate(' + (Math.sin(t * 0.92 + 1.8) * 1.3).toFixed(2) + ')');
    e.pan3.setAttribute('transform', 'translate(438 412) rotate(' + (Math.sin(t * 1.48 + 3.2) * 2.1).toFixed(2) + ')');

    // 9. Oven warm window pulse (flat opacity breath only)
    const heat = 0.5 + 0.5 * Math.sin(t * 1.05);
    e.ovenGlow.setAttribute('opacity', (0.14 + heat * 0.14).toFixed(2));
    e.ovenCoil.setAttribute('opacity', (0.55 + heat * 0.3).toFixed(2));

    // 10. Slate rows, ticks, and Step 2 Decision reveal
    e.row1Hi.setAttribute('opacity', (p.tasteHi * 0.85).toFixed(2));
    e.row2Hi.setAttribute('opacity', (p.textureHi * 0.85).toFixed(2));
    e.checkTaste.setAttribute('stroke-dashoffset', (1 - p.check1).toFixed(3));
    e.checkTexture.setAttribute('stroke-dashoffset', (1 - p.check2).toFixed(3));

    e.decGroup.setAttribute('opacity', p.decShow.toFixed(2));
    const brkProg = this.clamp01(p.decDraw / 0.55);
    const arrProg = this.clamp01((p.decDraw - 0.45) / 0.45);
    e.decBracket.setAttribute('stroke-dashoffset', (1 - brkProg).toFixed(3));
    e.decArrow.setAttribute('stroke-dashoffset', (1 - arrProg).toFixed(3));
    e.decHead.setAttribute('opacity', this.clamp01((p.decDraw - 0.78) / 0.22).toFixed(2));
    e.decPulse.setAttribute('opacity', (p.decPulse * p.decShow).toFixed(2));
  },

  draw(api, t) {
    if (!this.els) return;
    const stepDt = t - (api.stepStarted || 0);
    let pose = this.computePose(this.currentStep, t, stepDt);

    // Smooth cross-fade if user advances/returns mid-motion
    if (this.blendFrom) {
      const u = (t - this.blendFrom.startT) / 0.42;
      if (u >= 1) {
        this.blendFrom = null;
      } else {
        pose = this.blendPoses(this.blendFrom, pose, this.smooth(u));
      }
    }

    this.lastPose = pose;
    this.applyPose(pose, t);
  },

  dispose() {
    this.els = null;
    this.lastPose = null;
    this.blendFrom = null;
  }
});

JSON
FILE: layout.json
{
  "p1": { "x": 108, "y": 262, "w": 590 },
  "remember": { "x": 1072, "y": 254, "w": 740, "plate": true }
}
