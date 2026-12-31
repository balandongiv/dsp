JavaScript
FILE: scene.svg.js
const ART = `<svg id="why-crest-svg" viewBox="0 236 1920 628" width="1920" height="628" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="Ball bearing cross-section schematic beside a laboratory study bench">
  <defs>
    <pattern id="why-crest-hatch-housing" width="14" height="14" patternUnits="userSpaceOnUse" patternTransform="rotate(45)">
      <line x1="0" y1="0" x2="0" y2="14" stroke="var(--sk-pale-border)" stroke-width="2.2" />
    </pattern>
    <clipPath id="why-crest-ball-clip">
      <circle cx="0" cy="0" r="25.5" />
    </clipPath>
    <clipPath id="why-crest-fan-clip">
      <rect x="174" y="692" width="24" height="44" rx="4" />
    </clipPath>
    <clipPath id="why-crest-belt-window">
      <rect x="438" y="661" width="44" height="74" rx="22" />
    </clipPath>
    <g id="why-crest-cage-bridge-def">
      <path d="M 155.39 -33.68 A 31 31 0 0 0 174.53 -39.74 A 179 179 0 0 1 174.53 39.74 A 31 31 0 0 0 155.39 33.68 A 159 159 0 0 1 155.39 -33.68 Z" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="3" stroke-linejoin="round" />
      <circle cx="169" cy="0" r="6.8" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2.2" />
      <circle cx="169" cy="0" r="2.6" fill="var(--sk-blue-band)" />
    </g>
    <g id="why-crest-housing-bolt-def">
      <circle cx="0" cy="0" r="14.5" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="2.5" />
      <polygon points="10.5,0 5.25,9.09 -5.25,9.09 -10.5,0 -5.25,-9.09 5.25,-9.09" fill="var(--sk-card)" stroke="var(--sk-blue-line)" stroke-width="2.2" stroke-linejoin="round" />
      <line x1="-5" y1="0" x2="5" y2="0" stroke="var(--sk-navy)" stroke-width="2.2" stroke-linecap="round" />
    </g>
  </defs>

  <g id="why-crest-datum">
    <rect x="0" y="850" width="1920" height="14" fill="var(--sk-pale-strong)" />
    <line x1="0" y1="850" x2="1920" y2="850" stroke="var(--sk-blue-line)" stroke-width="3" />
    <line x1="88" y1="850" x2="76" y2="862" stroke="var(--sk-pale-border)" stroke-width="2" />
    <line x1="960" y1="850" x2="948" y2="862" stroke="var(--sk-pale-border)" stroke-width="2" />
    <line x1="1040" y1="850" x2="1028" y2="862" stroke="var(--sk-pale-border)" stroke-width="2" />
    <line x1="1812" y1="850" x2="1800" y2="862" stroke="var(--sk-pale-border)" stroke-width="2" />
  </g>

  <g id="why-crest-ground-shadows">
    <ellipse cx="1422" cy="849" rx="338" ry="8" fill="var(--sk-pale-strong)" />
    <ellipse cx="509" cy="849" rx="408" ry="7" fill="var(--sk-pale-strong)" />
  </g>

  <g id="why-crest-bench-structure">
    <rect x="134" y="780" width="750" height="66" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="4" stroke-linejoin="round" />
    <line x1="134" y1="788" x2="884" y2="788" stroke="var(--sk-pale-border)" stroke-width="2" />
    <rect x="114" y="780" width="22" height="64" rx="2" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="3.5" stroke-linejoin="round" />
    <rect x="882" y="780" width="22" height="64" rx="2" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="3.5" stroke-linejoin="round" />
    <rect x="109" y="842" width="32" height="8" rx="2" fill="var(--sk-navy)" />
    <rect x="877" y="842" width="32" height="8" rx="2" fill="var(--sk-navy)" />
    <circle cx="125" cy="798" r="2.8" fill="var(--sk-card)" />
    <circle cx="125" cy="828" r="2.8" fill="var(--sk-card)" />
    <circle cx="893" cy="798" r="2.8" fill="var(--sk-card)" />
    <circle cx="893" cy="828" r="2.8" fill="var(--sk-card)" />
    <rect x="108" y="762" width="802" height="18" rx="4" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="4" stroke-linejoin="round" />
    <line x1="114" y1="774" x2="904" y2="774" stroke="var(--sk-pale-border)" stroke-width="2" />
  </g>

  <g id="why-crest-bench-bedplate">
    <polygon points="150,750 644,750 652,762 142,762" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="3.5" stroke-linejoin="round" />
    <rect x="160" y="744" width="12" height="6" rx="1" fill="var(--sk-blue-line)" stroke="var(--sk-navy)" stroke-width="2" />
    <rect x="314" y="744" width="12" height="6" rx="1" fill="var(--sk-blue-line)" stroke="var(--sk-navy)" stroke-width="2" />
    <rect x="500" y="744" width="12" height="6" rx="1" fill="var(--sk-blue-line)" stroke="var(--sk-navy)" stroke-width="2" />
    <rect x="626" y="744" width="12" height="6" rx="1" fill="var(--sk-blue-line)" stroke="var(--sk-navy)" stroke-width="2" />
  </g>

  <g id="why-crest-power-cord">
    <path d="M 218 672 C 166 672, 128 692, 128 732 L 128 762" fill="none" stroke="var(--sk-blue-line)" stroke-width="4.5" stroke-linecap="round" />
    <rect x="121" y="748" width="14" height="8" rx="2" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="2" />
  </g>

  <g id="why-crest-motor-body">
    <rect x="186" y="738" width="102" height="12" rx="2" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="3" stroke-linejoin="round" />
    <rect x="194" y="732" width="14" height="7" rx="1" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2" />
    <rect x="266" y="732" width="14" height="7" rx="1" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2" />
    <path d="M 184 686 Q 162 686 162 714 Q 162 742 184 742 L 198 742 L 198 686 Z" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="3.5" stroke-linejoin="round" />
    <rect x="198" y="682" width="84" height="60" rx="4" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="3.5" stroke-linejoin="round" />
    <path d="M 282 686 L 294 686 Q 308 686 308 714 Q 308 742 294 742 L 282 742 Z" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="3.5" stroke-linejoin="round" />
    <line x1="204" y1="690" x2="276" y2="690" stroke="var(--sk-blue-line)" stroke-width="2.4" stroke-linecap="round" />
    <line x1="204" y1="697" x2="276" y2="697" stroke="var(--sk-blue-line)" stroke-width="2.4" stroke-linecap="round" />
    <line x1="204" y1="704" x2="276" y2="704" stroke="var(--sk-blue-line)" stroke-width="2.4" stroke-linecap="round" />
    <line x1="204" y1="711" x2="276" y2="711" stroke="var(--sk-blue-line)" stroke-width="2.4" stroke-linecap="round" />
    <line x1="204" y1="718" x2="276" y2="718" stroke="var(--sk-blue-line)" stroke-width="2.4" stroke-linecap="round" />
    <line x1="204" y1="725" x2="276" y2="725" stroke="var(--sk-blue-line)" stroke-width="2.4" stroke-linecap="round" />
    <rect x="224" y="726" width="32" height="12" rx="2" fill="var(--sk-card)" stroke="var(--sk-blue-line)" stroke-width="1.8" />
    <line x1="229" y1="730" x2="251" y2="730" stroke="var(--sk-pale-border)" stroke-width="1.6" />
    <line x1="229" y1="734" x2="246" y2="734" stroke="var(--sk-pale-border)" stroke-width="1.6" />
    <rect x="218" y="664" width="44" height="19" rx="3" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="3" stroke-linejoin="round" />
    <rect x="215" y="661" width="50" height="6" rx="2" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2.5" stroke-linejoin="round" />
    <circle cx="222" cy="664" r="1.8" fill="var(--sk-navy)" />
    <circle cx="258" cy="664" r="1.8" fill="var(--sk-navy)" />
    <rect x="212" y="669" width="7" height="9" rx="1.5" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="2" />
  </g>

  <g id="why-crest-motor-fan">
    <rect x="174" y="692" width="24" height="44" rx="4" fill="var(--sk-blue-deep)" stroke="var(--sk-navy)" stroke-width="2" />
    <g clip-path="url(#why-crest-fan-clip)">
      <g id="why-crest-fan-blades">
        <rect x="172" y="696" width="28" height="4.5" rx="2" fill="var(--sk-pale)" />
        <rect x="172" y="707" width="28" height="4.5" rx="2" fill="var(--sk-pale)" />
        <rect x="172" y="718" width="28" height="4.5" rx="2" fill="var(--sk-pale)" />
        <rect x="172" y="729" width="28" height="4.5" rx="2" fill="var(--sk-pale)" />
      </g>
    </g>
    <line x1="179" y1="692" x2="179" y2="736" stroke="var(--sk-navy)" stroke-width="2" />
    <line x1="186" y1="692" x2="186" y2="736" stroke="var(--sk-navy)" stroke-width="2" />
    <line x1="193" y1="692" x2="193" y2="736" stroke="var(--sk-navy)" stroke-width="2" />
  </g>

  <g id="why-crest-coupling">
    <rect x="307" y="708" width="28" height="16" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="3" />
    <rect x="373" y="708" width="28" height="16" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="3" />
    <rect x="334" y="692" width="16" height="48" rx="3" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="3.2" stroke-linejoin="round" />
    <rect x="350" y="695" width="10" height="42" rx="2" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="2.5" stroke-linejoin="round" />
    <rect x="360" y="692" width="16" height="48" rx="3" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="3.2" stroke-linejoin="round" />
    <g id="why-crest-coupling-lugs">
      <rect id="why-crest-lug-0" x="337" y="713" width="36" height="6" rx="2" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="1.6" />
      <rect id="why-crest-lug-1" x="337" y="713" width="36" height="6" rx="2" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="1.6" />
      <rect id="why-crest-lug-2" x="337" y="713" width="36" height="6" rx="2" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="1.6" />
      <rect id="why-crest-lug-3" x="337" y="713" width="36" height="6" rx="2" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="1.6" />
    </g>
    <rect x="394" y="700" width="22" height="50" rx="3" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="3" stroke-linejoin="round" />
    <circle cx="405" cy="716" r="8" fill="var(--sk-card)" stroke="var(--sk-blue-line)" stroke-width="2" />
    <circle cx="405" cy="716" r="3" fill="var(--sk-navy)" />
  </g>

  <g id="why-crest-belt-guard">
    <rect x="434" y="736" width="52" height="14" rx="2" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="3" stroke-linejoin="round" />
    <rect x="428" y="652" width="64" height="90" rx="32" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="4" stroke-linejoin="round" />
    <rect x="433" y="657" width="54" height="80" rx="27" fill="none" stroke="var(--sk-pale-border)" stroke-width="2" />
    <rect x="438" y="661" width="44" height="74" rx="22" fill="var(--sk-card)" stroke="var(--sk-blue-line)" stroke-width="2.5" />
    <g clip-path="url(#why-crest-belt-window)">
      <path id="why-crest-belt-loop" d="M 448.06 674.80 A 12 12 0 1 1 471.94 674.80 L 475.92 714.40 A 16 16 0 1 1 444.08 714.40 Z" fill="none" stroke="var(--sk-blue-deep)" stroke-width="6.5" stroke-linejoin="round" />
      <path id="why-crest-belt-dashes" d="M 448.06 674.80 A 12 12 0 1 1 471.94 674.80 L 475.92 714.40 A 16 16 0 1 1 444.08 714.40 Z" fill="none" stroke="var(--sk-pale)" stroke-width="2.6" stroke-dasharray="6 7" stroke-linejoin="round" />
      <g id="why-crest-pulley-upper" transform="translate(460 676)">
        <circle r="11" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="2.5" />
        <line x1="-9" y1="0" x2="9" y2="0" stroke="var(--sk-blue-band)" stroke-width="2.4" />
        <line x1="0" y1="-9" x2="0" y2="9" stroke="var(--sk-blue-band)" stroke-width="2.4" />
        <circle r="3.5" fill="var(--sk-navy)" />
      </g>
      <g id="why-crest-pulley-lower" transform="translate(460 716)">
        <circle r="15" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="2.8" />
        <line x1="-12.5" y1="0" x2="12.5" y2="0" stroke="var(--sk-blue-band)" stroke-width="2.8" />
        <line x1="0" y1="-12.5" x2="0" y2="12.5" stroke="var(--sk-blue-band)" stroke-width="2.8" />
        <circle r="4.5" fill="var(--sk-navy)" />
      </g>
    </g>
    <circle cx="437" cy="676" r="2.6" fill="var(--sk-navy)" />
    <circle cx="483" cy="676" r="2.6" fill="var(--sk-navy)" />
    <circle cx="437" cy="722" r="2.6" fill="var(--sk-navy)" />
    <circle cx="483" cy="722" r="2.6" fill="var(--sk-navy)" />
  </g>

  <g id="why-crest-test-block">
    <rect x="492" y="708" width="38" height="16" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="3" />
    <rect x="526" y="704" width="110" height="46" rx="4" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="3.8" stroke-linejoin="round" />
    <rect x="532" y="709" width="98" height="36" rx="2" fill="none" stroke="var(--sk-pale-border)" stroke-width="2" />
    <rect x="536" y="738" width="16" height="12" rx="1" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="2.2" />
    <rect x="610" y="738" width="16" height="12" rx="1" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="2.2" />
    <circle cx="581" cy="727" r="14" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="2.8" />
    <g id="why-crest-test-shaft-cap" transform="translate(581 727)">
      <circle r="7.5" fill="var(--sk-card)" stroke="var(--sk-blue-line)" stroke-width="2" />
      <line x1="0" y1="0" x2="0" y2="-6.5" stroke="var(--sk-navy)" stroke-width="2.5" stroke-linecap="round" />
    </g>
    <circle cx="546" cy="716" r="2.8" fill="var(--sk-blue-line)" />
    <circle cx="616" cy="716" r="2.8" fill="var(--sk-blue-line)" />
  </g>

  <g id="why-crest-accelerometer">
    <rect x="560" y="694" width="42" height="10" rx="2" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="3" stroke-linejoin="round" />
    <line x1="572" y1="694" x2="572" y2="704" stroke="var(--sk-navy)" stroke-width="2" />
    <line x1="590" y1="694" x2="590" y2="704" stroke="var(--sk-navy)" stroke-width="2" />
    <rect x="565" y="676" width="32" height="18" rx="3" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="3" stroke-linejoin="round" />
    <rect x="571" y="665" width="20" height="11" rx="2" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2.5" stroke-linejoin="round" />
    <line x1="576" y1="666" x2="576" y2="675" stroke="var(--sk-pale-border)" stroke-width="1.8" />
    <line x1="581" y1="666" x2="581" y2="675" stroke="var(--sk-pale-border)" stroke-width="1.8" />
    <line x1="586" y1="666" x2="586" y2="675" stroke="var(--sk-pale-border)" stroke-width="1.8" />
    <rect x="575" y="655" width="12" height="11" rx="2" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="2.2" />
  </g>

  <g id="why-crest-signal-cable">
    <path id="why-crest-cable-line" d="M 581 655 C 581 642, 646 644, 653 704 C 659 754, 678 712, 695 712" fill="none" stroke="var(--sk-navy)" stroke-width="5.5" stroke-linecap="round" />
    <path d="M 581 655 C 581 642, 646 644, 653 704 C 659 754, 678 712, 695 712" fill="none" stroke="var(--sk-blue-line)" stroke-width="2" stroke-linecap="round" />
    <g id="why-crest-cable-pulses">
      <circle id="why-crest-pulse-0" cx="581" cy="655" r="4.5" fill="var(--sk-card)" stroke="var(--sk-blue-mid)" stroke-width="2" opacity="0" />
      <circle id="why-crest-pulse-1" cx="581" cy="655" r="4.5" fill="var(--sk-card)" stroke="var(--sk-blue-mid)" stroke-width="2" opacity="0" />
      <circle id="why-crest-pulse-2" cx="581" cy="655" r="4.5" fill="var(--sk-card)" stroke="var(--sk-blue-mid)" stroke-width="2" opacity="0" />
    </g>
    <path d="M 656 750 L 668 750 L 668 762 L 656 762 Z" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="2" />
  </g>

  <g id="why-crest-measuring-case">
    <rect x="692" y="704" width="12" height="16" rx="2" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="2.5" />
    <rect x="716" y="756" width="22" height="6" rx="2" fill="var(--sk-navy)" />
    <rect x="852" y="756" width="22" height="6" rx="2" fill="var(--sk-navy)" />
    <path d="M 762 690 L 762 672 Q 762 658 776 658 L 814 658 Q 828 658 828 672 L 828 690" fill="none" stroke="var(--sk-navy)" stroke-width="11" stroke-linecap="round" />
    <path d="M 762 690 L 762 672 Q 762 658 776 658 L 814 658 Q 828 658 828 672 L 828 690" fill="none" stroke="var(--sk-blue-band)" stroke-width="4.5" stroke-linecap="round" />
    <rect x="702" y="690" width="186" height="68" rx="8" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="4" stroke-linejoin="round" />
    <path d="M 702 706 L 702 698 Q 702 690 710 690 L 880 690 Q 888 690 888 698 L 888 706 Z" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="3.5" stroke-linejoin="round" />
    <rect x="720" y="714" width="8" height="36" rx="3" fill="var(--sk-pale)" stroke="var(--sk-pale-border)" stroke-width="1.8" />
    <rect x="752" y="714" width="8" height="36" rx="3" fill="var(--sk-pale)" stroke="var(--sk-pale-border)" stroke-width="1.8" />
    <rect x="830" y="714" width="8" height="36" rx="3" fill="var(--sk-pale)" stroke="var(--sk-pale-border)" stroke-width="1.8" />
    <rect x="870" y="714" width="8" height="36" rx="3" fill="var(--sk-pale)" stroke="var(--sk-pale-border)" stroke-width="1.8" />
    <rect x="734" y="696" width="16" height="22" rx="3" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2.8" />
    <line x1="736" y1="707" x2="748" y2="707" stroke="var(--sk-blue-line)" stroke-width="2.2" />
    <rect x="840" y="696" width="16" height="22" rx="3" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2.8" />
    <line x1="842" y1="707" x2="854" y2="707" stroke="var(--sk-blue-line)" stroke-width="2.2" />
    <rect x="768" y="722" width="54" height="20" rx="3" fill="var(--sk-card)" stroke="var(--sk-blue-line)" stroke-width="2" />
    <line x1="775" y1="729" x2="815" y2="729" stroke="var(--sk-pale-border)" stroke-width="2" />
    <line x1="775" y1="735" x2="804" y2="735" stroke="var(--sk-pale-border)" stroke-width="2" />
    <circle cx="739" cy="734" r="6" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="2.2" />
    <line x1="736" y1="734" x2="742" y2="734" stroke="var(--sk-navy)" stroke-width="1.8" />
    <circle id="why-crest-lamp-halo" cx="852" cy="734" r="12" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="2.8" />
    <circle id="why-crest-lamp-lens" cx="852" cy="734" r="7" fill="var(--sk-blue-mid)" />
    <circle cx="849.5" cy="731.5" r="2.2" fill="var(--sk-card)" opacity="0.85" />
  </g>

  <g id="why-crest-bench-labels">
    <rect x="148" y="786" width="376" height="54" rx="8" fill="var(--sk-card)" stroke="var(--sk-blue-line)" stroke-width="2.5" />
    <text x="336" y="827" text-anchor="middle" font-family="inherit" font-size="40" font-weight="650" fill="var(--sk-navy)">Laboratory study</text>
    <rect x="564" y="786" width="286" height="54" rx="8" fill="var(--sk-card)" stroke="var(--sk-blue-line)" stroke-width="2.5" />
    <text x="707" y="827" text-anchor="middle" font-family="inherit" font-size="40" font-weight="650" fill="var(--sk-navy)">11 bearings</text>
  </g>

  <g id="why-crest-bearing-axes">
    <line x1="1096" y1="560" x2="1748" y2="560" stroke="var(--sk-pale-border)" stroke-width="2" stroke-dasharray="18 10 4 10" />
    <line x1="1422" y1="244" x2="1422" y2="848" stroke="var(--sk-pale-border)" stroke-width="2" stroke-dasharray="18 10 4 10" />
  </g>

  <g id="why-crest-bearing-origin" transform="translate(1422 560)">
    <g id="why-crest-pedestal">
      <polygon points="-242,140 -296,240 -216,240 -178,180" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="4" stroke-linejoin="round" />
      <polygon points="242,140 296,240 216,240 178,180" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="4" stroke-linejoin="round" />
      <path d="M -302 240 L 302 240 L 302 276 L -302 276 Z" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="4.5" stroke-linejoin="round" />
      <rect x="-126" y="256" width="252" height="20" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="3.2" />
      <polygon points="-322,276 322,276 326,290 -326,290" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="4" stroke-linejoin="round" />
      <rect x="-284" y="232" width="32" height="8" rx="2" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2.6" />
      <rect x="-279" y="216" width="22" height="16" rx="2" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="2.8" />
      <line x1="-272" y1="216" x2="-272" y2="232" stroke="var(--sk-blue-line)" stroke-width="2" />
      <line x1="-264" y1="216" x2="-264" y2="232" stroke="var(--sk-blue-line)" stroke-width="2" />
      <rect x="-273" y="208" width="10" height="8" rx="1" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="2.2" />
      <rect x="252" y="232" width="32" height="8" rx="2" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2.6" />
      <rect x="257" y="216" width="22" height="16" rx="2" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="2.8" />
      <line x1="264" y1="216" x2="264" y2="232" stroke="var(--sk-blue-line)" stroke-width="2" />
      <line x1="272" y1="216" x2="272" y2="232" stroke="var(--sk-blue-line)" stroke-width="2" />
      <rect x="263" y="208" width="10" height="8" rx="1" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="2.2" />
    </g>

    <g id="why-crest-housing-lugs">
      <rect x="-298" y="-30" width="34" height="60" rx="5" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="4.2" stroke-linejoin="round" />
      <rect x="-298" y="-30" width="34" height="60" rx="5" fill="url(#why-crest-hatch-housing)" />
      <rect x="-298" y="-30" width="34" height="60" rx="5" fill="none" stroke="var(--sk-navy)" stroke-width="4.2" stroke-linejoin="round" />
      <line x1="-298" y1="0" x2="-232" y2="0" stroke="var(--sk-navy)" stroke-width="3" />
      <rect x="-294" y="-42" width="18" height="12" rx="2" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2.6" />
      <rect x="-294" y="30" width="18" height="12" rx="2" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="2.6" />
      <rect x="264" y="-30" width="34" height="60" rx="5" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="4.2" stroke-linejoin="round" />
      <rect x="264" y="-30" width="34" height="60" rx="5" fill="url(#why-crest-hatch-housing)" />
      <rect x="264" y="-30" width="34" height="60" rx="5" fill="none" stroke="var(--sk-navy)" stroke-width="4.2" stroke-linejoin="round" />
      <line x1="232" y1="0" x2="298" y2="0" stroke="var(--sk-navy)" stroke-width="3" />
      <rect x="276" y="-42" width="18" height="12" rx="2" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2.6" />
      <rect x="276" y="30" width="18" height="12" rx="2" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="2.6" />
    </g>

    <g id="why-crest-lubrication-port">
      <rect x="-15" y="-294" width="30" height="18" rx="2" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="3" />
      <polygon points="-9,-294 9,-294 5,-302 -5,-302" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="2.4" stroke-linejoin="round" />
      <circle cx="0" cy="-307" r="6.5" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2.6" />
      <rect x="-4" y="-280" width="8" height="48" fill="var(--sk-card)" stroke="var(--sk-blue-line)" stroke-width="2" />
    </g>

    <g id="why-crest-housing-body">
      <circle cx="0" cy="0" r="232" fill="var(--sk-card)" />
      <path d="M -280 0 A 280 280 0 1 0 280 0 A 280 280 0 1 0 -280 0 Z M -232 0 A 232 232 0 1 1 232 0 A 232 232 0 1 1 -232 0 Z" fill="var(--sk-pale-strong)" fill-rule="evenodd" />
      <path d="M -280 0 A 280 280 0 1 0 280 0 A 280 280 0 1 0 -280 0 Z M -232 0 A 232 232 0 1 1 232 0 A 232 232 0 1 1 -232 0 Z" fill="url(#why-crest-hatch-housing)" fill-rule="evenodd" />
      <circle cx="0" cy="0" r="280" fill="none" stroke="var(--sk-navy)" stroke-width="4.5" />
      <circle cx="0" cy="0" r="232" fill="none" stroke="var(--sk-navy)" stroke-width="3.8" />
      <line x1="-280" y1="0" x2="-232" y2="0" stroke="var(--sk-navy)" stroke-width="3" />
      <line x1="232" y1="0" x2="280" y2="0" stroke="var(--sk-navy)" stroke-width="3" />
      <rect x="-4" y="-278" width="8" height="46" fill="var(--sk-card)" stroke="var(--sk-blue-line)" stroke-width="2" />
    </g>

    <g id="why-crest-housing-bolts">
      <use href="#why-crest-housing-bolt-def" transform="translate(236.5 98.0)" />
      <use href="#why-crest-housing-bolt-def" transform="translate(98.0 236.5)" />
      <use href="#why-crest-housing-bolt-def" transform="translate(-98.0 236.5)" />
      <use href="#why-crest-housing-bolt-def" transform="translate(-236.5 98.0)" />
      <use href="#why-crest-housing-bolt-def" transform="translate(-236.5 -98.0)" />
      <use href="#why-crest-housing-bolt-def" transform="translate(-98.0 -236.5)" />
      <use href="#why-crest-housing-bolt-def" transform="translate(98.0 -236.5)" />
      <use href="#why-crest-housing-bolt-def" transform="translate(236.5 -98.0)" />
    </g>

    <g id="why-crest-outer-ring">
      <path d="M -232 0 A 232 232 0 1 0 232 0 A 232 232 0 1 0 -232 0 Z M -196 0 A 196 196 0 1 1 196 0 A 196 196 0 1 1 -196 0 Z" fill="var(--sk-pale)" fill-rule="evenodd" />
      <circle cx="0" cy="0" r="232" fill="none" stroke="var(--sk-navy)" stroke-width="4" />
      <circle cx="0" cy="0" r="224" fill="none" stroke="var(--sk-blue-line)" stroke-width="2" />
      <circle cx="0" cy="0" r="203" fill="none" stroke="var(--sk-blue-line)" stroke-width="2" />
      <circle cx="0" cy="0" r="196" fill="none" stroke="var(--sk-navy)" stroke-width="4" />
      <rect x="-7" y="224" width="14" height="16" rx="2" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="2.5" />
    </g>

    <g id="why-crest-cage" transform="rotate(0)">
      <circle cx="0" cy="0" r="169" fill="none" stroke="var(--sk-blue-deep)" stroke-width="18" />
      <circle cx="0" cy="0" r="178" fill="none" stroke="var(--sk-navy)" stroke-width="2.5" />
      <circle cx="0" cy="0" r="160" fill="none" stroke="var(--sk-navy)" stroke-width="2.5" />

      <g id="why-crest-balls">
        <g transform="translate(169 0)">
          <g id="why-crest-ball-spin-0" transform="rotate(0)">
            <circle r="27" fill="var(--sk-card)" />
            <g clip-path="url(#why-crest-ball-clip)">
              <path d="M -27 0 A 27 27 0 0 1 27 0 L 27 10 Q 0 18 -27 10 Z" fill="var(--sk-pale-strong)" />
              <line x1="-26" y1="0" x2="26" y2="0" stroke="var(--sk-pale-border)" stroke-width="2" />
              <line x1="0" y1="-26" x2="0" y2="26" stroke="var(--sk-pale-border)" stroke-width="2" />
              <circle cx="0" cy="-14" r="4.5" fill="var(--sk-blue-line)" />
              <circle cx="0" cy="14" r="3.4" fill="none" stroke="var(--sk-blue-line)" stroke-width="2" />
            </g>
            <circle r="27" fill="none" stroke="var(--sk-navy)" stroke-width="3.5" />
          </g>
        </g>
        <g transform="translate(119.50 119.50)">
          <g id="why-crest-ball-spin-1" transform="rotate(0)">
            <circle r="27" fill="var(--sk-card)" />
            <g clip-path="url(#why-crest-ball-clip)">
              <path d="M -27 0 A 27 27 0 0 1 27 0 L 27 10 Q 0 18 -27 10 Z" fill="var(--sk-pale-strong)" />
              <line x1="-26" y1="0" x2="26" y2="0" stroke="var(--sk-pale-border)" stroke-width="2" />
              <line x1="0" y1="-26" x2="0" y2="26" stroke="var(--sk-pale-border)" stroke-width="2" />
              <circle cx="0" cy="-14" r="4.5" fill="var(--sk-blue-line)" />
              <circle cx="0" cy="14" r="3.4" fill="none" stroke="var(--sk-blue-line)" stroke-width="2" />
            </g>
            <circle r="27" fill="none" stroke="var(--sk-navy)" stroke-width="3.5" />
          </g>
        </g>
        <g transform="translate(0 169)">
          <g id="why-crest-ball-spin-2" transform="rotate(0)">
            <circle r="27" fill="var(--sk-card)" />
            <g clip-path="url(#why-crest-ball-clip)">
              <path d="M -27 0 A 27 27 0 0 1 27 0 L 27 10 Q 0 18 -27 10 Z" fill="var(--sk-pale-strong)" />
              <line x1="-26" y1="0" x2="26" y2="0" stroke="var(--sk-pale-border)" stroke-width="2" />
              <line x1="0" y1="-26" x2="0" y2="26" stroke="var(--sk-pale-border)" stroke-width="2" />
              <circle cx="0" cy="-14" r="4.5" fill="var(--sk-blue-line)" />
              <circle cx="0" cy="14" r="3.4" fill="none" stroke="var(--sk-blue-line)" stroke-width="2" />
            </g>
            <circle r="27" fill="none" stroke="var(--sk-navy)" stroke-width="3.5" />
          </g>
        </g>
        <g transform="translate(-119.50 119.50)">
          <g id="why-crest-ball-spin-3" transform="rotate(0)">
            <circle r="27" fill="var(--sk-card)" />
            <g clip-path="url(#why-crest-ball-clip)">
              <path d="M -27 0 A 27 27 0 0 1 27 0 L 27 10 Q 0 18 -27 10 Z" fill="var(--sk-pale-strong)" />
              <line x1="-26" y1="0" x2="26" y2="0" stroke="var(--sk-pale-border)" stroke-width="2" />
              <line x1="0" y1="-26" x2="0" y2="26" stroke="var(--sk-pale-border)" stroke-width="2" />
              <circle cx="0" cy="-14" r="4.5" fill="var(--sk-blue-line)" />
              <circle cx="0" cy="14" r="3.4" fill="none" stroke="var(--sk-blue-line)" stroke-width="2" />
            </g>
            <circle r="27" fill="none" stroke="var(--sk-navy)" stroke-width="3.5" />
          </g>
        </g>
        <g transform="translate(-169 0)">
          <g id="why-crest-ball-spin-4" transform="rotate(0)">
            <circle r="27" fill="var(--sk-card)" />
            <g clip-path="url(#why-crest-ball-clip)">
              <path d="M -27 0 A 27 27 0 0 1 27 0 L 27 10 Q 0 18 -27 10 Z" fill="var(--sk-pale-strong)" />
              <line x1="-26" y1="0" x2="26" y2="0" stroke="var(--sk-pale-border)" stroke-width="2" />
              <line x1="0" y1="-26" x2="0" y2="26" stroke="var(--sk-pale-border)" stroke-width="2" />
              <circle cx="0" cy="-14" r="4.5" fill="var(--sk-blue-line)" />
              <circle cx="0" cy="14" r="3.4" fill="none" stroke="var(--sk-blue-line)" stroke-width="2" />
            </g>
            <circle r="27" fill="none" stroke="var(--sk-navy)" stroke-width="3.5" />
          </g>
        </g>
        <g transform="translate(-119.50 -119.50)">
          <g id="why-crest-ball-spin-5" transform="rotate(0)">
            <circle r="27" fill="var(--sk-card)" />
            <g clip-path="url(#why-crest-ball-clip)">
              <path d="M -27 0 A 27 27 0 0 1 27 0 L 27 10 Q 0 18 -27 10 Z" fill="var(--sk-pale-strong)" />
              <line x1="-26" y1="0" x2="26" y2="0" stroke="var(--sk-pale-border)" stroke-width="2" />
              <line x1="0" y1="-26" x2="0" y2="26" stroke="var(--sk-pale-border)" stroke-width="2" />
              <circle cx="0" cy="-14" r="4.5" fill="var(--sk-blue-line)" />
              <circle cx="0" cy="14" r="3.4" fill="none" stroke="var(--sk-blue-line)" stroke-width="2" />
            </g>
            <circle r="27" fill="none" stroke="var(--sk-navy)" stroke-width="3.5" />
          </g>
        </g>
        <g transform="translate(0 -169)">
          <g id="why-crest-ball-spin-6" transform="rotate(0)">
            <circle r="27" fill="var(--sk-card)" />
            <g clip-path="url(#why-crest-ball-clip)">
              <path d="M -27 0 A 27 27 0 0 1 27 0 L 27 10 Q 0 18 -27 10 Z" fill="var(--sk-pale-strong)" />
              <line x1="-26" y1="0" x2="26" y2="0" stroke="var(--sk-pale-border)" stroke-width="2" />
              <line x1="0" y1="-26" x2="0" y2="26" stroke="var(--sk-pale-border)" stroke-width="2" />
              <circle cx="0" cy="-14" r="4.5" fill="var(--sk-blue-line)" />
              <circle cx="0" cy="14" r="3.4" fill="none" stroke="var(--sk-blue-line)" stroke-width="2" />
            </g>
            <circle r="27" fill="none" stroke="var(--sk-navy)" stroke-width="3.5" />
          </g>
        </g>
        <g transform="translate(119.50 -119.50)">
          <g id="why-crest-ball-spin-7" transform="rotate(0)">
            <circle r="27" fill="var(--sk-card)" />
            <g clip-path="url(#why-crest-ball-clip)">
              <path d="M -27 0 A 27 27 0 0 1 27 0 L 27 10 Q 0 18 -27 10 Z" fill="var(--sk-pale-strong)" />
              <line x1="-26" y1="0" x2="26" y2="0" stroke="var(--sk-pale-border)" stroke-width="2" />
              <line x1="0" y1="-26" x2="0" y2="26" stroke="var(--sk-pale-border)" stroke-width="2" />
              <circle cx="0" cy="-14" r="4.5" fill="var(--sk-blue-line)" />
              <circle cx="0" cy="14" r="3.4" fill="none" stroke="var(--sk-blue-line)" stroke-width="2" />
            </g>
            <circle r="27" fill="none" stroke="var(--sk-navy)" stroke-width="3.5" />
          </g>
        </g>
      </g>

      <g id="why-crest-cage-bridges">
        <use href="#why-crest-cage-bridge-def" transform="rotate(22.5)" />
        <use href="#why-crest-cage-bridge-def" transform="rotate(67.5)" />
        <use href="#why-crest-cage-bridge-def" transform="rotate(112.5)" />
        <use href="#why-crest-cage-bridge-def" transform="rotate(157.5)" />
        <use href="#why-crest-cage-bridge-def" transform="rotate(202.5)" />
        <use href="#why-crest-cage-bridge-def" transform="rotate(247.5)" />
        <use href="#why-crest-cage-bridge-def" transform="rotate(292.5)" />
        <use href="#why-crest-cage-bridge-def" transform="rotate(337.5)" />
      </g>
    </g>

    <g id="why-crest-rotor" transform="rotate(0)">
      <g id="why-crest-inner-ring">
        <path d="M -142 0 A 142 142 0 1 0 142 0 A 142 142 0 1 0 -142 0 Z M -104 0 A 104 104 0 1 1 104 0 A 104 104 0 1 1 -104 0 Z" fill="var(--sk-accent-soft)" fill-rule="evenodd" />
        <circle cx="0" cy="0" r="135" fill="none" stroke="var(--sk-accent)" stroke-width="4" />
        <circle cx="0" cy="0" r="112" fill="none" stroke="var(--sk-accent)" stroke-width="2" />
        <circle cx="0" cy="0" r="142" fill="none" stroke="var(--sk-navy)" stroke-width="4" />
        <circle cx="0" cy="0" r="104" fill="none" stroke="var(--sk-navy)" stroke-width="3.6" />
        <line x1="117" y1="0" x2="129" y2="0" stroke="var(--sk-accent)" stroke-width="3.5" stroke-linecap="round" />
        <line x1="0" y1="117" x2="0" y2="129" stroke="var(--sk-accent)" stroke-width="3.5" stroke-linecap="round" />
        <line x1="-117" y1="0" x2="-129" y2="0" stroke="var(--sk-accent)" stroke-width="3.5" stroke-linecap="round" />
      </g>

      <g id="why-crest-shaft">
        <circle cx="0" cy="0" r="104" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="3.6" />
        <circle cx="0" cy="0" r="80" fill="none" stroke="var(--sk-pale-border)" stroke-width="2.2" />
        <circle cx="0" cy="0" r="36" fill="var(--sk-pale-strong)" stroke="var(--sk-blue-line)" stroke-width="2.4" />
        <circle cx="0" cy="0" r="11" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2.5" />
        <line x1="-16" y1="0" x2="-4" y2="0" stroke="var(--sk-pale-border)" stroke-width="2" />
        <line x1="4" y1="0" x2="16" y2="0" stroke="var(--sk-pale-border)" stroke-width="2" />
        <line x1="0" y1="4" x2="0" y2="16" stroke="var(--sk-pale-border)" stroke-width="2" />
        <line x1="0" y1="-16" x2="0" y2="-4" stroke="var(--sk-pale-border)" stroke-width="2" />
        <line x1="0" y1="-44" x2="0" y2="-76" stroke="var(--sk-blue-line)" stroke-width="2.4" stroke-dasharray="6 6" />
        <rect x="-14" y="-118" width="28" height="26" rx="3" fill="var(--sk-accent)" stroke="var(--sk-navy)" stroke-width="3" stroke-linejoin="round" />
        <line x1="-14" y1="-104" x2="14" y2="-104" stroke="var(--sk-navy)" stroke-width="2" />
      </g>
    </g>

    <g id="why-crest-step1-indicator">
      <path d="M -41 -46 A 62 62 0 0 1 41 -46" fill="none" stroke="var(--sk-accent)" stroke-width="4.5" stroke-linecap="round" />
      <polygon points="48,-36 33,-41 44,-53" fill="var(--sk-accent)" stroke="var(--sk-accent)" stroke-width="1.5" stroke-linejoin="round" />
    </g>

    <g id="why-crest-step2-group" opacity="0">
      <g id="why-crest-cage-arc" transform="rotate(0)">
        <path d="M 149.8 -114.9 A 189 189 0 0 1 185.6 -35.8" fill="none" stroke="var(--sk-blue-mid)" stroke-width="4.5" stroke-linecap="round" stroke-dasharray="10 8" />
        <polygon points="187.8,-22.5 177.2,-35.8 193.0,-39.5" fill="var(--sk-blue-mid)" stroke="var(--sk-blue-mid)" stroke-width="1.2" stroke-linejoin="round" />
      </g>
    </g>

    <g id="why-crest-step3-group" opacity="0">
      <polygon points="0,-220 -9,-238 9,-238" fill="var(--sk-navy)" />
      <g id="why-crest-ref-shaft" transform="rotate(0)">
        <polygon points="0,-102 -8,-84 8,-84" fill="var(--sk-accent)" stroke="var(--sk-navy)" stroke-width="2" stroke-linejoin="round" />
      </g>
      <g id="why-crest-ref-cage" transform="rotate(0)">
        <circle cx="189" cy="0" r="6" fill="var(--sk-blue-mid)" stroke="var(--sk-card)" stroke-width="2" />
      </g>
    </g>
  </g>

  <g id="why-crest-label-schematic">
    <rect x="1564" y="242" width="248" height="54" rx="8" fill="var(--sk-card)" stroke="var(--sk-blue-line)" stroke-width="2.5" />
    <text x="1688" y="283" text-anchor="middle" font-family="inherit" font-size="40" font-weight="650" fill="var(--sk-navy)">Schematic</text>
  </g>
</svg>`;

JavaScript
FILE: scene.js
Scene.register('why-crest', {
  _refs: null,
  _step: 1,
  _prevStep: 0,
  _lastT: 0,
  _cableSamples: null,
  _lastBeltOffset: null,
  _lastStep2Op: null,
  _lastStep3Op: null,
  _lastLampOp: null,
  _lastHaloOp: null,

  setup(api) {
    if (!api || !api.slide) return;
    const q = (sel) => api.slide.querySelector(sel);

    this._refs = {
      rotor: q('#why-crest-rotor'),
      cage: q('#why-crest-cage'),
      ballSpins: [0, 1, 2, 3, 4, 5, 6, 7].map((i) => q(`#why-crest-ball-spin-${i}`)),
      step2Group: q('#why-crest-step2-group'),
      cageArc: q('#why-crest-cage-arc'),
      step3Group: q('#why-crest-step3-group'),
      refShaft: q('#why-crest-ref-shaft'),
      refCage: q('#why-crest-ref-cage'),
      fanBlades: q('#why-crest-fan-blades'),
      lugs: [0, 1, 2, 3].map((i) => q(`#why-crest-lug-${i}`)),
      pulleyUpper: q('#why-crest-pulley-upper'),
      pulleyLower: q('#why-crest-pulley-lower'),
      beltDashes: q('#why-crest-belt-dashes'),
      testShaftCap: q('#why-crest-test-shaft-cap'),
      lampLens: q('#why-crest-lamp-lens'),
      lampHalo: q('#why-crest-lamp-halo'),
      cableLine: q('#why-crest-cable-line'),
      pulses: [0, 1, 2].map((i) => q(`#why-crest-pulse-${i}`)),
    };

    this._step = 1;
    this._prevStep = 0;
    this._lastT = 0;
    this._lastBeltOffset = null;
    this._lastStep2Op = null;
    this._lastStep3Op = null;
    this._lastLampOp = null;
    this._lastHaloOp = null;

    this._cableSamples = this._sampleCable(this._refs.cableLine, 48);
    this._renderFrame(0, 0);
  },

  step(n, api) {
    const next = Math.max(1, Math.min(3, n | 0));
    if (next !== this._step) {
      this._prevStep = this._step;
      this._step = next;
    }
    if (api && typeof api.stepStarted === 'number') {
      this._renderFrame(this._lastT, api.stepStarted);
    } else {
      this._renderFrame(this._lastT, this._lastT);
    }
  },

  draw(api, t) {
    this._lastT = t;
    const stepStarted = api && typeof api.stepStarted === 'number' ? api.stepStarted : 0;
    this._renderFrame(t, stepStarted);
  },

  dispose() {
    this._refs = null;
    this._cableSamples = null;
  },

  _sampleCable(pathEl, count) {
    if (pathEl && typeof pathEl.getTotalLength === 'function') {
      try {
        const total = pathEl.getTotalLength();
        const pts = new Array(count + 1);
        for (let i = 0; i <= count; i++) {
          const p = pathEl.getPointAtLength((i / count) * total);
          pts[i] = [p.x, p.y];
        }
        return pts;
      } catch (e) {
        // Fallback below
      }
    }
    const pts = [];
    for (let i = 0; i <= count; i++) {
      const u = i / count;
      if (u <= 0.5) {
        const s = u * 2;
        const m = 1 - s;
        pts.push([
          m * m * m * 581 + 3 * m * m * s * 581 + 3 * m * s * s * 646 + s * s * s * 653,
          m * m * m * 655 + 3 * m * m * s * 642 + 3 * m * s * s * 644 + s * s * s * 704,
        ]);
      } else {
        const s = (u - 0.5) * 2;
        const m = 1 - s;
        pts.push([
          m * m * m * 653 + 3 * m * m * s * 659 + 3 * m * s * s * 678 + s * s * s * 695,
          m * m * m * 704 + 3 * m * m * s * 754 + 3 * m * s * s * 712 + s * s * s * 712,
        ]);
      }
    }
    return pts;
  },

  _ease(x) {
    const c = Math.max(0, Math.min(1, x));
    return c * c * (3 - 2 * c);
  },

  _sampleAt(u) {
    const pts = this._cableSamples;
    const n = pts.length - 1;
    const pos = Math.max(0, Math.min(1, u)) * n;
    const idx = Math.min(n - 1, Math.floor(pos));
    const frac = pos - idx;
    const a = pts[idx];
    const b = pts[idx + 1];
    return [a[0] + (b[0] - a[0]) * frac, a[1] + (b[1] - a[1]) * frac];
  },

  _renderFrame(t, stepStarted) {
    const r = this._refs;
    if (!r) return;

    const SHAFT_DEG_PER_SEC = 45;
    const R_IN_RACE = 142;
    const R_OUT_RACE = 196;
    const R_BALL = 27;
    const CAGE_RATIO = R_IN_RACE / (R_IN_RACE + R_OUT_RACE); // 0.420118
    const BALL_REL_RATIO = -(R_OUT_RACE / R_BALL); // exact zero-slip roll relative to cage

    const shaftDeg = t * SHAFT_DEG_PER_SEC;
    const cageDeg = shaftDeg * CAGE_RATIO;
    const ballRelDeg = cageDeg * BALL_REL_RATIO;
    const shaftRad = (shaftDeg * Math.PI) / 180;

    if (r.rotor) {
      r.rotor.setAttribute('transform', `rotate(${shaftDeg.toFixed(2)})`);
    }
    if (r.cage) {
      r.cage.setAttribute('transform', `rotate(${cageDeg.toFixed(2)})`);
    }
    const ballRot = `rotate(${ballRelDeg.toFixed(2)})`;
    for (let i = 0; i < r.ballSpins.length; i++) {
      const el = r.ballSpins[i];
      if (el) el.setAttribute('transform', ballRot);
    }

    // Drive-train on laboratory bench (exact shaft speed match)
    if (r.pulleyLower) {
      r.pulleyLower.setAttribute('transform', `translate(460 716) rotate(${shaftDeg.toFixed(2)})`);
    }
    if (r.pulleyUpper) {
      const upperDeg = shaftDeg * (16 / 12);
      r.pulleyUpper.setAttribute('transform', `translate(460 676) rotate(${upperDeg.toFixed(2)})`);
    }
    if (r.beltDashes) {
      const linearSpeed = 16 * ((SHAFT_DEG_PER_SEC * Math.PI) / 180);
      const offset = ((-t * linearSpeed) % 13).toFixed(2);
      if (offset !== this._lastBeltOffset) {
        r.beltDashes.setAttribute('stroke-dashoffset', offset);
        this._lastBeltOffset = offset;
      }
    }
    if (r.testShaftCap) {
      r.testShaftCap.setAttribute('transform', `translate(581 727) rotate(${shaftDeg.toFixed(2)})`);
    }
    if (r.fanBlades) {
      const fanShift = ((t * 14) % 11).toFixed(2);
      r.fanBlades.setAttribute('transform', `translate(0 ${fanShift})`);
    }

    // Coupling lugs in side-view projection
    for (let i = 0; i < r.lugs.length; i++) {
      const el = r.lugs[i];
      if (!el) continue;
      const th = shaftRad + (i * Math.PI) / 2;
      const front = Math.cos(th);
      const y = 716 + 17.5 * Math.sin(th) - 3;
      const op = front <= -0.18 ? 0 : Math.min(1, (front + 0.18) / 0.36);
      el.setAttribute('y', y.toFixed(2));
      el.setAttribute('opacity', op.toFixed(2));
    }

    // Quiet ambient instrument status lamp pulse (independent rhythm)
    const breath = 0.5 + 0.5 * Math.sin(t * ((Math.PI * 2) / 2.9));
    const lampOp = (0.48 + 0.52 * breath).toFixed(2);
    const haloOp = (0.72 + 0.28 * breath).toFixed(2);
    if (r.lampLens && lampOp !== this._lastLampOp) {
      r.lampLens.setAttribute('opacity', lampOp);
      this._lastLampOp = lampOp;
    }
    if (r.lampHalo && haloOp !== this._lastHaloOp) {
      r.lampHalo.setAttribute('opacity', haloOp);
      this._lastHaloOp = haloOp;
    }

    // Quiet steady signal pulses gliding along coaxial cable from accelerometer to case
    if (this._cableSamples) {
      const period = 3.4;
      for (let i = 0; i < r.pulses.length; i++) {
        const dot = r.pulses[i];
        if (!dot) continue;
        const u = ((t / period) + i / r.pulses.length) % 1;
        const pt = this._sampleAt(u);
        const edgeFade = Math.min(1, u / 0.12, (1 - u) / 0.12);
        dot.setAttribute('cx', pt[0].toFixed(1));
        dot.setAttribute('cy', pt[1].toFixed(1));
        dot.setAttribute('opacity', (0.85 * edgeFade).toFixed(2));
      }
    }

    // Step-gated indicators: completely hidden (opacity 0) before their step
    const elapsed = Math.max(0, t - stepStarted);
    let op2 = 0;
    let op3 = 0;
    if (this._step >= 2) {
      op2 = this._step === 2 && this._prevStep === 1 ? this._ease(elapsed / 0.5) : 1;
    }
    if (this._step >= 3) {
      op3 = this._step === 3 && this._prevStep === 2 ? this._ease(elapsed / 0.5) : 1;
    }

    const op2Str = op2.toFixed(2);
    if (r.step2Group && op2Str !== this._lastStep2Op) {
      r.step2Group.setAttribute('opacity', op2Str);
      this._lastStep2Op = op2Str;
    }
    if (r.cageArc && op2 > 0) {
      r.cageArc.setAttribute('transform', `rotate(${cageDeg.toFixed(2)})`);
    }

    const op3Str = op3.toFixed(2);
    if (r.step3Group && op3Str !== this._lastStep3Op) {
      r.step3Group.setAttribute('opacity', op3Str);
      this._lastStep3Op = op3Str;
    }
    if (op3 > 0) {
      if (r.refShaft) r.refShaft.setAttribute('transform', `rotate(${shaftDeg.toFixed(2)})`);
      if (r.refCage) r.refCage.setAttribute('transform', `rotate(${cageDeg.toFixed(2)})`);
    }
  },
});

JSON
FILE: layout.json
{
  "p1": { "x": 108, "y": 252, "w": 990 },
  "p2": { "x": 108, "y": 396, "w": 760 },
  "p3": { "x": 108, "y": 480, "w": 960 }
}
