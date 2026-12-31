JavaScript
FILE: scene.svg.js
const ART = `<svg id="pencil-route-svg" viewBox="0 236 1920 628" width="1920" height="628" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="A flat textbook drafting table with a large blue pencil tracing five stair platforms, vertical distance brackets, reversal rings labeled Turns, a Route label, and in the second step an amber Long move bracket on the tallest vertical step.">
  <defs>
    <clipPath id="pencil-route-paper-clip">
      <rect x="0" y="434" width="1920" height="412"/>
    </clipPath>

    <pattern id="pencil-route-grid" width="48" height="48" patternUnits="userSpaceOnUse">
      <path d="M 48 0 L 0 0 0 48" fill="none" stroke="var(--sk-pale-border)" stroke-width="1.2" opacity="0.34"/>
      <path d="M 24 0 V 48 M 0 24 H 48" fill="none" stroke="var(--sk-pale-border)" stroke-width="0.9" opacity="0.18"/>
    </pattern>

    <pattern id="pencil-route-hatch" width="16" height="16" patternUnits="userSpaceOnUse" patternTransform="rotate(45)">
      <line x1="0" y1="0" x2="0" y2="16" stroke="var(--sk-pale-border)" stroke-width="2" opacity="0.48"/>
    </pattern>

    <g id="pencil-route-sheet-art">
      <rect x="0" y="434" width="1920" height="412" fill="var(--sk-card)"/>
      <rect x="0" y="434" width="1920" height="412" fill="url(#pencil-route-grid)"/>
      <rect x="190" y="448" width="1220" height="384" fill="none" stroke="var(--sk-pale-border)" stroke-width="1.5" stroke-dasharray="10 8" opacity="0.55"/>
      <path d="M 190 462 V 448 H 204 M 1396 448 H 1410 V 462 M 190 818 V 832 H 204 M 1396 832 H 1410 V 818" fill="none" stroke="var(--sk-blue-line)" stroke-width="2.2" stroke-linecap="round" opacity="0.5"/>
      <line x1="1902" y1="434" x2="1902" y2="846" stroke="var(--sk-pale-border)" stroke-width="2" stroke-dasharray="6 10" opacity="0.7"/>
      <path d="M 1914 434 V 846" fill="none" stroke="var(--sk-blue-line)" stroke-width="2" opacity="0.35"/>

      <g id="pencil-route-baseline-art">
        <rect x="206" y="788" width="1174" height="8" rx="4" fill="var(--sk-pale-strong)"/>
        <line x1="196" y1="788" x2="1392" y2="788" stroke="var(--sk-blue-line)" stroke-width="3" stroke-linecap="round"/>
        <path d="M 196 780 V 796 M 1392 780 V 796" fill="none" stroke="var(--sk-blue-line)" stroke-width="2.5" stroke-linecap="round"/>
      </g>

      <g id="pencil-route-plat-1">
        <rect x="220" y="662" width="190" height="126" fill="var(--sk-pale)"/>
        <rect x="220" y="662" width="190" height="126" fill="url(#pencil-route-hatch)"/>
        <rect x="234" y="676" width="162" height="96" rx="4" fill="none" stroke="var(--sk-pale-border)" stroke-width="2"/>
        <line x1="315" y1="676" x2="315" y2="772" stroke="var(--sk-pale-border)" stroke-width="2"/>
        <rect x="220" y="648" width="190" height="16" rx="2" fill="var(--sk-pale-strong)" stroke="var(--sk-blue-line)" stroke-width="3" stroke-linejoin="round"/>
        <line x1="224" y1="653" x2="406" y2="653" stroke="var(--sk-card)" stroke-width="2"/>
        <path d="M 220 662 V 788 H 410 V 662" fill="none" stroke="var(--sk-blue-line)" stroke-width="3" stroke-linejoin="round"/>
        <rect x="216" y="780" width="22" height="8" rx="2" fill="var(--sk-pale-strong)" stroke="var(--sk-blue-line)" stroke-width="2"/>
        <circle cx="232" cy="656" r="2.6" fill="var(--sk-blue-line)"/>
        <circle cx="398" cy="656" r="2.6" fill="var(--sk-blue-line)"/>
      </g>

      <g id="pencil-route-plat-2">
        <rect x="410" y="590" width="200" height="198" fill="var(--sk-pale)"/>
        <rect x="410" y="590" width="200" height="198" fill="url(#pencil-route-hatch)"/>
        <rect x="424" y="606" width="172" height="166" rx="4" fill="none" stroke="var(--sk-pale-border)" stroke-width="2"/>
        <line x1="482" y1="606" x2="482" y2="772" stroke="var(--sk-pale-border)" stroke-width="2"/>
        <line x1="538" y1="606" x2="538" y2="772" stroke="var(--sk-pale-border)" stroke-width="2"/>
        <line x1="424" y1="688" x2="596" y2="688" stroke="var(--sk-pale-border)" stroke-width="2"/>
        <rect x="410" y="576" width="200" height="16" rx="2" fill="var(--sk-pale-strong)" stroke="var(--sk-blue-line)" stroke-width="3" stroke-linejoin="round"/>
        <line x1="414" y1="581" x2="606" y2="581" stroke="var(--sk-card)" stroke-width="2"/>
        <path d="M 410 590 V 788 H 610 V 590" fill="none" stroke="var(--sk-blue-line)" stroke-width="3" stroke-linejoin="round"/>
        <circle cx="422" cy="584" r="2.6" fill="var(--sk-blue-line)"/>
        <circle cx="510" cy="584" r="2.6" fill="var(--sk-blue-line)"/>
        <circle cx="598" cy="584" r="2.6" fill="var(--sk-blue-line)"/>
      </g>

      <g id="pencil-route-plat-3">
        <rect x="610" y="748" width="200" height="40" fill="var(--sk-pale)"/>
        <rect x="610" y="748" width="200" height="40" fill="url(#pencil-route-hatch)"/>
        <rect x="626" y="756" width="168" height="22" rx="3" fill="none" stroke="var(--sk-pale-border)" stroke-width="2"/>
        <line x1="710" y1="756" x2="710" y2="778" stroke="var(--sk-pale-border)" stroke-width="2"/>
        <rect x="610" y="734" width="200" height="16" rx="2" fill="var(--sk-pale-strong)" stroke="var(--sk-blue-line)" stroke-width="3" stroke-linejoin="round"/>
        <line x1="614" y1="739" x2="806" y2="739" stroke="var(--sk-card)" stroke-width="2"/>
        <path d="M 610 748 V 788 H 810 V 748" fill="none" stroke="var(--sk-blue-line)" stroke-width="3" stroke-linejoin="round"/>
        <circle cx="622" cy="742" r="2.6" fill="var(--sk-blue-line)"/>
        <circle cx="798" cy="742" r="2.6" fill="var(--sk-blue-line)"/>
      </g>

      <g id="pencil-route-plat-4">
        <rect x="810" y="502" width="346" height="286" fill="var(--sk-pale)"/>
        <rect x="810" y="502" width="346" height="286" fill="url(#pencil-route-hatch)"/>
        <rect x="826" y="520" width="314" height="252" rx="4" fill="none" stroke="var(--sk-pale-border)" stroke-width="2"/>
        <line x1="930" y1="520" x2="930" y2="772" stroke="var(--sk-pale-border)" stroke-width="2"/>
        <line x1="1036" y1="520" x2="1036" y2="772" stroke="var(--sk-pale-border)" stroke-width="2"/>
        <line x1="826" y1="604" x2="1140" y2="604" stroke="var(--sk-pale-border)" stroke-width="2"/>
        <line x1="826" y1="688" x2="1140" y2="688" stroke="var(--sk-pale-border)" stroke-width="2"/>
        <rect x="810" y="488" width="346" height="16" rx="2" fill="var(--sk-pale-strong)" stroke="var(--sk-blue-line)" stroke-width="3" stroke-linejoin="round"/>
        <line x1="814" y1="493" x2="1152" y2="493" stroke="var(--sk-card)" stroke-width="2"/>
        <path d="M 810 502 V 788 H 1156 V 502" fill="none" stroke="var(--sk-blue-line)" stroke-width="3" stroke-linejoin="round"/>
        <circle cx="824" cy="496" r="2.6" fill="var(--sk-blue-line)"/>
        <circle cx="983" cy="496" r="2.6" fill="var(--sk-blue-line)"/>
        <circle cx="1142" cy="496" r="2.6" fill="var(--sk-blue-line)"/>
      </g>

      <g id="pencil-route-plat-5">
        <rect x="1156" y="626" width="210" height="162" fill="var(--sk-pale)"/>
        <rect x="1156" y="626" width="210" height="162" fill="url(#pencil-route-hatch)"/>
        <rect x="1172" y="642" width="178" height="130" rx="4" fill="none" stroke="var(--sk-pale-border)" stroke-width="2"/>
        <line x1="1261" y1="642" x2="1261" y2="772" stroke="var(--sk-pale-border)" stroke-width="2"/>
        <line x1="1172" y1="706" x2="1350" y2="706" stroke="var(--sk-pale-border)" stroke-width="2"/>
        <rect x="1156" y="612" width="210" height="16" rx="2" fill="var(--sk-pale-strong)" stroke="var(--sk-blue-line)" stroke-width="3" stroke-linejoin="round"/>
        <line x1="1160" y1="617" x2="1362" y2="617" stroke="var(--sk-card)" stroke-width="2"/>
        <path d="M 1156 626 V 788 H 1366 V 626" fill="none" stroke="var(--sk-blue-line)" stroke-width="3" stroke-linejoin="round"/>
        <rect x="1348" y="780" width="22" height="8" rx="2" fill="var(--sk-pale-strong)" stroke="var(--sk-blue-line)" stroke-width="2"/>
        <circle cx="1170" cy="620" r="2.6" fill="var(--sk-blue-line)"/>
        <circle cx="1352" cy="620" r="2.6" fill="var(--sk-blue-line)"/>
      </g>
    </g>
  </defs>

  <g id="pencil-route-table">
    <rect x="0" y="236" width="1920" height="628" fill="var(--sk-pale-strong)"/>
    <line x1="0" y1="292" x2="1920" y2="292" stroke="var(--sk-pale-border)" stroke-width="2" opacity="0.38"/>
    <line x1="0" y1="364" x2="1920" y2="364" stroke="var(--sk-pale-border)" stroke-width="2" opacity="0.38"/>
    <rect x="0" y="422" width="1920" height="12" fill="var(--sk-pale-border)" opacity="0.45"/>
    <line x1="0" y1="434" x2="1920" y2="434" stroke="var(--sk-blue-line)" stroke-width="3"/>
    <rect x="0" y="846" width="1920" height="18" fill="var(--sk-pale)"/>
    <line x1="0" y1="846" x2="1920" y2="846" stroke="var(--sk-blue-line)" stroke-width="3"/>
    <line x1="0" y1="862" x2="1920" y2="862" stroke="var(--sk-navy)" stroke-width="3"/>
    <circle cx="34" cy="854" r="3" fill="var(--sk-blue-line)"/>
    <circle cx="1886" cy="854" r="3" fill="var(--sk-blue-line)"/>
  </g>

  <g id="pencil-route-paper-viewport" clip-path="url(#pencil-route-paper-clip)">
    <g id="pencil-route-sheet-a" transform="translate(0 0)">
      <use href="#pencil-route-sheet-art"/>

      <path id="pencil-route-trace-a" d="M 220 648 H 410 V 576 H 610 V 734 H 810 V 488 H 1156 V 612 H 1366" pathLength="1746" fill="none" stroke="var(--sk-navy)" stroke-width="5.5" stroke-linecap="round" stroke-linejoin="round" stroke-dasharray="1746 1746" stroke-dashoffset="1746"/>

      <g id="pencil-route-brk-a1" opacity="0">
        <line x1="380" y1="648" x2="394" y2="648" stroke="var(--sk-blue-line)" stroke-width="3.5" stroke-linecap="round"/>
        <line id="pencil-route-brk-a1-spine" x1="380" y1="648" x2="380" y2="648" stroke="var(--sk-blue-line)" stroke-width="3.5" stroke-linecap="round"/>
        <g id="pencil-route-brk-a1-head" transform="translate(380 648)">
          <line x1="0" y1="0" x2="14" y2="0" stroke="var(--sk-blue-line)" stroke-width="3.5" stroke-linecap="round"/>
          <polyline points="-7,11 0,0 7,11" fill="none" stroke="var(--sk-blue-line)" stroke-width="3.5" stroke-linecap="round" stroke-linejoin="round"/>
        </g>
        <circle id="pencil-route-brk-a1-pulse" cx="380" cy="612" r="4.2" fill="var(--sk-blue-mid)" stroke="var(--sk-card)" stroke-width="2" opacity="0"/>
      </g>

      <g id="pencil-route-brk-a2" opacity="0">
        <line x1="634" y1="576" x2="648" y2="576" stroke="var(--sk-blue-line)" stroke-width="3.5" stroke-linecap="round"/>
        <line id="pencil-route-brk-a2-spine" x1="648" y1="576" x2="648" y2="576" stroke="var(--sk-blue-line)" stroke-width="3.5" stroke-linecap="round"/>
        <g id="pencil-route-brk-a2-head" transform="translate(648 576)">
          <line x1="-14" y1="0" x2="0" y2="0" stroke="var(--sk-blue-line)" stroke-width="3.5" stroke-linecap="round"/>
          <polyline points="-7,-11 0,0 7,-11" fill="none" stroke="var(--sk-blue-line)" stroke-width="3.5" stroke-linecap="round" stroke-linejoin="round"/>
        </g>
        <circle id="pencil-route-brk-a2-pulse" cx="648" cy="655" r="4.2" fill="var(--sk-blue-mid)" stroke="var(--sk-card)" stroke-width="2" opacity="0"/>
      </g>

      <g id="pencil-route-brk-a3" opacity="0">
        <line x1="834" y1="734" x2="848" y2="734" stroke="var(--sk-blue-line)" stroke-width="3.5" stroke-linecap="round"/>
        <line id="pencil-route-brk-a3-spine" x1="848" y1="734" x2="848" y2="734" stroke="var(--sk-blue-line)" stroke-width="3.5" stroke-linecap="round"/>
        <g id="pencil-route-brk-a3-head" transform="translate(848 734)">
          <line x1="-14" y1="0" x2="0" y2="0" stroke="var(--sk-blue-line)" stroke-width="3.5" stroke-linecap="round"/>
          <polyline points="-7,11 0,0 7,11" fill="none" stroke="var(--sk-blue-line)" stroke-width="3.5" stroke-linecap="round" stroke-linejoin="round"/>
        </g>
        <circle id="pencil-route-brk-a3-pulse" cx="848" cy="611" r="4.2" fill="var(--sk-blue-mid)" stroke="var(--sk-card)" stroke-width="2" opacity="0"/>
      </g>

      <g id="pencil-route-brk-a4" opacity="0">
        <line x1="1180" y1="488" x2="1194" y2="488" stroke="var(--sk-blue-line)" stroke-width="3.5" stroke-linecap="round"/>
        <line id="pencil-route-brk-a4-spine" x1="1194" y1="488" x2="1194" y2="488" stroke="var(--sk-blue-line)" stroke-width="3.5" stroke-linecap="round"/>
        <g id="pencil-route-brk-a4-head" transform="translate(1194 488)">
          <line x1="-14" y1="0" x2="0" y2="0" stroke="var(--sk-blue-line)" stroke-width="3.5" stroke-linecap="round"/>
          <polyline points="-7,-11 0,0 7,-11" fill="none" stroke="var(--sk-blue-line)" stroke-width="3.5" stroke-linecap="round" stroke-linejoin="round"/>
        </g>
        <circle id="pencil-route-brk-a4-pulse" cx="1194" cy="550" r="4.2" fill="var(--sk-blue-mid)" stroke="var(--sk-card)" stroke-width="2" opacity="0"/>
      </g>

      <g id="pencil-route-turns-a">
        <g id="pencil-route-turn-a1" transform="translate(610 576)" opacity="0">
          <circle r="20" fill="var(--sk-card)" fill-opacity="0.82" stroke="var(--sk-blue-band)" stroke-width="3.5"/>
          <g id="pencil-route-turn-a1-arc">
            <path d="M -14 -21 A 25 25 0 0 1 16 -19" fill="none" stroke="var(--sk-blue-mid)" stroke-width="2.6" stroke-linecap="round"/>
            <polyline points="12,-24 18,-18 10,-15" fill="none" stroke="var(--sk-blue-mid)" stroke-width="2.5" stroke-linecap="round" stroke-linejoin="round"/>
          </g>
          <circle r="5.2" fill="var(--sk-navy)"/>
        </g>

        <g id="pencil-route-turn-a2" transform="translate(810 734)" opacity="0">
          <circle r="20" fill="var(--sk-card)" fill-opacity="0.82" stroke="var(--sk-blue-band)" stroke-width="3.5"/>
          <g id="pencil-route-turn-a2-arc">
            <path d="M -14 21 A 25 25 0 0 0 16 19" fill="none" stroke="var(--sk-blue-mid)" stroke-width="2.6" stroke-linecap="round"/>
            <polyline points="12,24 18,18 10,15" fill="none" stroke="var(--sk-blue-mid)" stroke-width="2.5" stroke-linecap="round" stroke-linejoin="round"/>
          </g>
          <circle r="5.2" fill="var(--sk-navy)"/>
        </g>

        <g id="pencil-route-turn-a3" transform="translate(1156 488)" opacity="0">
          <circle r="20" fill="var(--sk-card)" fill-opacity="0.82" stroke="var(--sk-blue-band)" stroke-width="3.5"/>
          <g id="pencil-route-turn-a3-arc">
            <path d="M -14 -21 A 25 25 0 0 1 16 -19" fill="none" stroke="var(--sk-blue-mid)" stroke-width="2.6" stroke-linecap="round"/>
            <polyline points="12,-24 18,-18 10,-15" fill="none" stroke="var(--sk-blue-mid)" stroke-width="2.5" stroke-linecap="round" stroke-linejoin="round"/>
          </g>
          <circle r="5.2" fill="var(--sk-navy)"/>
        </g>
      </g>

      <g id="pencil-route-lbl-route-a" opacity="0">
        <line x1="282" y1="586" x2="282" y2="638" stroke="var(--sk-blue-line)" stroke-width="3" stroke-linecap="round"/>
        <circle cx="282" cy="640" r="3.5" fill="var(--sk-navy)"/>
        <rect x="206" y="530" width="152" height="56" rx="12" fill="var(--sk-card)" stroke="var(--sk-blue-line)" stroke-width="3"/>
        <text x="282" y="572" font-family="inherit" font-weight="650" font-size="42" fill="var(--sk-navy)" text-anchor="middle">Route</text>
      </g>

      <g id="pencil-route-lbl-turns-a" opacity="0">
        <line x1="610" y1="534" x2="610" y2="552" stroke="var(--sk-blue-band)" stroke-width="3" stroke-linecap="round"/>
        <rect x="532" y="478" width="156" height="56" rx="12" fill="var(--sk-card)" stroke="var(--sk-blue-band)" stroke-width="3"/>
        <text x="610" y="520" font-family="inherit" font-weight="650" font-size="42" fill="var(--sk-navy)" text-anchor="middle">Turns</text>
      </g>

      <circle id="pencil-route-bead-a" cx="220" cy="648" r="7.5" fill="var(--sk-blue-mid)" stroke="var(--sk-card)" stroke-width="3" opacity="0"/>
    </g>

    <g id="pencil-route-sheet-b" transform="translate(1920 0)" display="none">
      <use href="#pencil-route-sheet-art"/>

      <rect id="pencil-route-long-strip" x="798" y="734" width="24" height="0" rx="4" fill="var(--sk-accent-soft)" opacity="0"/>

      <path id="pencil-route-trace-b" d="M 220 648 H 410 V 576 H 610 V 734 H 810 V 488 H 1156 V 612 H 1366" pathLength="1746" fill="none" stroke="var(--sk-navy)" stroke-width="5.5" stroke-linecap="round" stroke-linejoin="round" stroke-dasharray="1746 1746" stroke-dashoffset="1746"/>

      <path id="pencil-route-m3-amber" d="M 810 734 V 488" pathLength="246" fill="none" stroke="var(--sk-accent)" stroke-width="7.5" stroke-linecap="round" stroke-dasharray="246 246" stroke-dashoffset="246" opacity="0"/>

      <g id="pencil-route-brk-b1" opacity="0">
        <line x1="380" y1="648" x2="394" y2="648" stroke="var(--sk-blue-line)" stroke-width="3.5" stroke-linecap="round"/>
        <line id="pencil-route-brk-b1-spine" x1="380" y1="648" x2="380" y2="648" stroke="var(--sk-blue-line)" stroke-width="3.5" stroke-linecap="round"/>
        <g id="pencil-route-brk-b1-head" transform="translate(380 648)">
          <line x1="0" y1="0" x2="14" y2="0" stroke="var(--sk-blue-line)" stroke-width="3.5" stroke-linecap="round"/>
          <polyline points="-7,11 0,0 7,11" fill="none" stroke="var(--sk-blue-line)" stroke-width="3.5" stroke-linecap="round" stroke-linejoin="round"/>
        </g>
        <circle id="pencil-route-brk-b1-pulse" cx="380" cy="612" r="4.2" fill="var(--sk-blue-mid)" stroke="var(--sk-card)" stroke-width="2" opacity="0"/>
      </g>

      <g id="pencil-route-brk-b2" opacity="0">
        <line x1="634" y1="576" x2="648" y2="576" stroke="var(--sk-blue-line)" stroke-width="3.5" stroke-linecap="round"/>
        <line id="pencil-route-brk-b2-spine" x1="648" y1="576" x2="648" y2="576" stroke="var(--sk-blue-line)" stroke-width="3.5" stroke-linecap="round"/>
        <g id="pencil-route-brk-b2-head" transform="translate(648 576)">
          <line x1="-14" y1="0" x2="0" y2="0" stroke="var(--sk-blue-line)" stroke-width="3.5" stroke-linecap="round"/>
          <polyline points="-7,-11 0,0 7,-11" fill="none" stroke="var(--sk-blue-line)" stroke-width="3.5" stroke-linecap="round" stroke-linejoin="round"/>
        </g>
        <circle id="pencil-route-brk-b2-pulse" cx="648" cy="655" r="4.2" fill="var(--sk-blue-mid)" stroke="var(--sk-card)" stroke-width="2" opacity="0"/>
      </g>

      <g id="pencil-route-brk-b3" opacity="0">
        <line x1="832" y1="734" x2="848" y2="734" stroke="var(--sk-accent)" stroke-width="4.5" stroke-linecap="round"/>
        <line id="pencil-route-brk-b3-spine" x1="848" y1="734" x2="848" y2="734" stroke="var(--sk-accent)" stroke-width="4.5" stroke-linecap="round"/>
        <g id="pencil-route-brk-b3-head" transform="translate(848 734)">
          <line x1="-16" y1="0" x2="0" y2="0" stroke="var(--sk-accent)" stroke-width="4.5" stroke-linecap="round"/>
          <polyline points="-9,13 0,0 9,13" fill="none" stroke="var(--sk-accent)" stroke-width="4.5" stroke-linecap="round" stroke-linejoin="round"/>
        </g>
        <circle id="pencil-route-brk-b3-pulse" cx="848" cy="611" r="5.2" fill="var(--sk-accent)" stroke="var(--sk-card)" stroke-width="2" opacity="0"/>
      </g>

      <g id="pencil-route-brk-b4" opacity="0">
        <line x1="1180" y1="488" x2="1194" y2="488" stroke="var(--sk-blue-line)" stroke-width="3.5" stroke-linecap="round"/>
        <line id="pencil-route-brk-b4-spine" x1="1194" y1="488" x2="1194" y2="488" stroke="var(--sk-blue-line)" stroke-width="3.5" stroke-linecap="round"/>
        <g id="pencil-route-brk-b4-head" transform="translate(1194 488)">
          <line x1="-14" y1="0" x2="0" y2="0" stroke="var(--sk-blue-line)" stroke-width="3.5" stroke-linecap="round"/>
          <polyline points="-7,-11 0,0 7,-11" fill="none" stroke="var(--sk-blue-line)" stroke-width="3.5" stroke-linecap="round" stroke-linejoin="round"/>
        </g>
        <circle id="pencil-route-brk-b4-pulse" cx="1194" cy="550" r="4.2" fill="var(--sk-blue-mid)" stroke="var(--sk-card)" stroke-width="2" opacity="0"/>
      </g>

      <g id="pencil-route-turns-b">
        <g id="pencil-route-turn-b1" transform="translate(610 576)" opacity="0">
          <circle r="20" fill="var(--sk-card)" fill-opacity="0.82" stroke="var(--sk-blue-band)" stroke-width="3.5"/>
          <g id="pencil-route-turn-b1-arc">
            <path d="M -14 -21 A 25 25 0 0 1 16 -19" fill="none" stroke="var(--sk-blue-mid)" stroke-width="2.6" stroke-linecap="round"/>
            <polyline points="12,-24 18,-18 10,-15" fill="none" stroke="var(--sk-blue-mid)" stroke-width="2.5" stroke-linecap="round" stroke-linejoin="round"/>
          </g>
          <circle r="5.2" fill="var(--sk-navy)"/>
        </g>

        <g id="pencil-route-turn-b2" transform="translate(810 734)" opacity="0">
          <circle r="20" fill="var(--sk-card)" fill-opacity="0.82" stroke="var(--sk-blue-band)" stroke-width="3.5"/>
          <g id="pencil-route-turn-b2-arc">
            <path d="M -14 21 A 25 25 0 0 0 16 19" fill="none" stroke="var(--sk-blue-mid)" stroke-width="2.6" stroke-linecap="round"/>
            <polyline points="12,24 18,18 10,15" fill="none" stroke="var(--sk-blue-mid)" stroke-width="2.5" stroke-linecap="round" stroke-linejoin="round"/>
          </g>
          <circle r="5.2" fill="var(--sk-navy)"/>
        </g>

        <g id="pencil-route-turn-b3" transform="translate(1156 488)" opacity="0">
          <circle r="20" fill="var(--sk-card)" fill-opacity="0.82" stroke="var(--sk-blue-band)" stroke-width="3.5"/>
          <g id="pencil-route-turn-b3-arc">
            <path d="M -14 -21 A 25 25 0 0 1 16 -19" fill="none" stroke="var(--sk-blue-mid)" stroke-width="2.6" stroke-linecap="round"/>
            <polyline points="12,-24 18,-18 10,-15" fill="none" stroke="var(--sk-blue-mid)" stroke-width="2.5" stroke-linecap="round" stroke-linejoin="round"/>
          </g>
          <circle r="5.2" fill="var(--sk-navy)"/>
        </g>
      </g>

      <g id="pencil-route-lbl-route-b" opacity="0">
        <line x1="282" y1="586" x2="282" y2="638" stroke="var(--sk-blue-line)" stroke-width="3" stroke-linecap="round"/>
        <circle cx="282" cy="640" r="3.5" fill="var(--sk-navy)"/>
        <rect x="206" y="530" width="152" height="56" rx="12" fill="var(--sk-card)" stroke="var(--sk-blue-line)" stroke-width="3"/>
        <text x="282" y="572" font-family="inherit" font-weight="650" font-size="42" fill="var(--sk-navy)" text-anchor="middle">Route</text>
      </g>

      <g id="pencil-route-lbl-turns-b" opacity="0">
        <line x1="610" y1="534" x2="610" y2="552" stroke="var(--sk-blue-band)" stroke-width="3" stroke-linecap="round"/>
        <rect x="532" y="478" width="156" height="56" rx="12" fill="var(--sk-card)" stroke="var(--sk-blue-band)" stroke-width="3"/>
        <text x="610" y="520" font-family="inherit" font-weight="650" font-size="42" fill="var(--sk-navy)" text-anchor="middle">Turns</text>
      </g>

      <g id="pencil-route-long-move" opacity="0">
        <line x1="848" y1="684" x2="870" y2="684" stroke="var(--sk-accent)" stroke-width="4" stroke-linecap="round"/>
        <rect x="870" y="656" width="262" height="56" rx="12" fill="var(--sk-card)" stroke="var(--sk-accent)" stroke-width="4"/>
        <text x="1001" y="698" font-family="inherit" font-weight="650" font-size="42" fill="var(--sk-navy)" text-anchor="middle">Long move</text>
      </g>

      <circle id="pencil-route-bead-b" cx="220" cy="648" r="8" fill="var(--sk-blue-mid)" stroke="var(--sk-card)" stroke-width="3" opacity="0"/>
    </g>
  </g>

  <g id="pencil-route-clips">
    <g transform="translate(46 414)">
      <rect x="0" y="0" width="44" height="32" rx="6" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="3"/>
      <rect x="6" y="18" width="32" height="12" rx="3" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="2.5"/>
      <circle cx="13" cy="9" r="3" fill="var(--sk-pale)"/>
      <circle cx="31" cy="9" r="3" fill="var(--sk-pale)"/>
    </g>
    <g transform="translate(1830 414)">
      <rect x="0" y="0" width="44" height="32" rx="6" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="3"/>
      <rect x="6" y="18" width="32" height="12" rx="3" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="2.5"/>
      <circle cx="13" cy="9" r="3" fill="var(--sk-pale)"/>
      <circle cx="31" cy="9" r="3" fill="var(--sk-pale)"/>
    </g>
  </g>

  <g id="pencil-route-cup">
    <ellipse cx="96" cy="728" rx="60" ry="12" fill="var(--sk-pale-border)" opacity="0.45"/>

    <g id="pencil-route-brush-1" transform="translate(64 592) rotate(-14)">
      <path d="M -5 10 L -7 -76 L 7 -76 L 5 10 Z" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="3" stroke-linejoin="round"/>
      <rect x="-8" y="-102" width="16" height="26" rx="2" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="2.5"/>
      <path d="M -8 -95 H 8 M -8 -84 H 8" stroke="var(--sk-blue-line)" stroke-width="2"/>
      <path d="M -9 -102 L -11 -132 H 11 L 9 -102 Z" fill="var(--sk-navy)" stroke="var(--sk-navy)" stroke-width="2.5" stroke-linejoin="round"/>
      <path d="M -4 -105 V -130 M 1 -105 V -130 M 6 -105 V -130" stroke="var(--sk-blue-line)" stroke-width="1.6"/>
    </g>

    <g id="pencil-route-brush-2" transform="translate(88 590) rotate(-3)">
      <path d="M -4.5 10 L -5.5 -86 L 5.5 -86 L 4.5 10 Z" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="3" stroke-linejoin="round"/>
      <line x1="-5" y1="-64" x2="5" y2="-64" stroke="var(--sk-pale)" stroke-width="3"/>
      <rect x="-6.5" y="-110" width="13" height="24" rx="2" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="2.5"/>
      <path d="M -6.5 -102 H 6.5" stroke="var(--sk-blue-line)" stroke-width="2"/>
      <path d="M -6 -110 C -8 -122 -5 -134 0 -142 C 5 -134 8 -122 6 -110 Z" fill="var(--sk-navy)" stroke="var(--sk-navy)" stroke-width="2.2" stroke-linejoin="round"/>
    </g>

    <g id="pencil-route-brush-3" transform="translate(111 592) rotate(8)">
      <path d="M -3.5 10 L -4 -78 L 4 -78 L 3.5 10 Z" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="2.8" stroke-linejoin="round"/>
      <rect x="-4.5" y="-96" width="9" height="18" rx="1.5" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="2.2"/>
      <path d="M -3.5 -96 C -3 -110 -1 -120 0 -128 C 1 -120 3 -110 3.5 -96 Z" fill="var(--sk-navy)"/>
    </g>

    <g id="pencil-route-brush-4" transform="translate(132 596) rotate(20)">
      <rect x="-5" y="-66" width="10" height="76" rx="3" fill="var(--sk-navy)" stroke="var(--sk-navy)" stroke-width="2.5"/>
      <rect x="-5.5" y="-76" width="11" height="12" rx="2" fill="var(--sk-blue-line)" stroke="var(--sk-navy)" stroke-width="2.2"/>
      <path d="M -5 -76 L -6 -88 L 0 -106 L 6 -88 L 5 -76 Z" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="2.4" stroke-linejoin="round"/>
      <line x1="0" y1="-104" x2="0" y2="-89" stroke="var(--sk-navy)" stroke-width="1.8"/>
      <circle cx="0" cy="-88" r="1.8" fill="var(--sk-navy)"/>
    </g>

    <path d="M 46 588 H 146 L 138 716 C 137 724 130 728 122 728 H 70 C 62 728 55 724 54 716 Z" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="4" stroke-linejoin="round"/>
    <path d="M 49 606 H 143 L 141 642 H 51 Z" fill="var(--sk-blue-band)"/>
    <line x1="51" y1="642" x2="141" y2="642" stroke="var(--sk-navy)" stroke-width="2.5"/>
    <line x1="50" y1="612" x2="142" y2="612" stroke="var(--sk-pale)" stroke-width="3"/>
    <rect x="42" y="576" width="108" height="16" rx="7" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="4"/>
    <path d="M 68 652 L 71 716 M 96 652 V 716 M 124 652 L 121 716" fill="none" stroke="var(--sk-pale-border)" stroke-width="2.4" stroke-linecap="round"/>
    <path d="M 58 708 H 134" stroke="var(--sk-blue-line)" stroke-width="2.8" stroke-linecap="round"/>
  </g>

  <g id="pencil-route-ruler">
    <rect x="116" y="806" width="664" height="36" rx="6" fill="var(--sk-pale-border)" opacity="0.45"/>
    <rect x="110" y="798" width="664" height="38" rx="6" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="4"/>
    <rect x="114" y="800" width="656" height="14" rx="3" fill="var(--sk-pale-strong)"/>
    <line x1="114" y1="814" x2="770" y2="814" stroke="var(--sk-blue-line)" stroke-width="2"/>
    <line x1="164" y1="825" x2="758" y2="825" stroke="var(--sk-pale-border)" stroke-width="2"/>
    <circle cx="136" cy="817" r="7.5" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="3"/>
    <circle cx="136" cy="817" r="10.5" fill="none" stroke="var(--sk-blue-line)" stroke-width="1.8"/>
    <g id="pencil-route-ruler-ticks"></g>
  </g>

  <g id="pencil-route-eraser">
    <ellipse cx="1534" cy="832" rx="58" ry="8" fill="var(--sk-pale-border)" opacity="0.45"/>
    <rect x="1480" y="792" width="104" height="38" rx="8" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="4"/>
    <path d="M 1480 816 H 1584 V 822 C 1584 826 1580 830 1576 830 H 1488 C 1484 830 1480 826 1480 822 Z" fill="var(--sk-pale)"/>
    <path d="M 1516 792 H 1578 C 1581 792 1584 795 1584 798 V 824 C 1584 827 1581 830 1578 830 H 1516 Z" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="3.5" stroke-linejoin="round"/>
    <path d="M 1516 792 H 1532 L 1516 808 Z" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2.5" stroke-linejoin="round"/>
    <line x1="1532" y1="818" x2="1570" y2="818" stroke="var(--sk-pale)" stroke-width="3" stroke-linecap="round"/>
    <line x1="1494" y1="802" x2="1504" y2="802" stroke="var(--sk-pale-border)" stroke-width="2" stroke-linecap="round"/>
  </g>

  <g id="pencil-route-crumbs">
    <ellipse cx="868" cy="816" rx="8" ry="4" fill="var(--sk-card)" stroke="var(--sk-blue-line)" stroke-width="1.8" transform="rotate(-18 868 816)"/>
    <path d="M 888 824 C 892 818 902 820 906 825 C 901 830 891 829 888 824 Z" fill="var(--sk-pale-strong)" stroke="var(--sk-blue-line)" stroke-width="1.8"/>
    <circle cx="924" cy="812" r="3.5" fill="var(--sk-card)" stroke="var(--sk-blue-line)" stroke-width="1.6"/>
    <ellipse cx="944" cy="826" rx="9" ry="4.5" fill="var(--sk-card)" stroke="var(--sk-blue-line)" stroke-width="1.8" transform="rotate(14 944 826)"/>
    <circle cx="972" cy="814" r="2.8" fill="var(--sk-pale-strong)" stroke="var(--sk-blue-line)" stroke-width="1.5"/>
    <path d="M 992 828 C 997 821 1010 822 1014 828 C 1008 833 996 832 992 828 Z" fill="var(--sk-card)" stroke="var(--sk-blue-line)" stroke-width="1.8"/>
    <ellipse cx="1036" cy="816" rx="6.5" ry="3.5" fill="var(--sk-pale-strong)" stroke="var(--sk-blue-line)" stroke-width="1.6" transform="rotate(-24 1036 816)"/>
    <circle cx="1062" cy="826" r="3.2" fill="var(--sk-card)" stroke="var(--sk-blue-line)" stroke-width="1.6"/>
    <ellipse cx="182" cy="774" rx="7" ry="3.5" fill="var(--sk-card)" stroke="var(--sk-blue-line)" stroke-width="1.6" transform="rotate(20 182 774)"/>
    <circle cx="204" cy="764" r="3" fill="var(--sk-pale-strong)" stroke="var(--sk-blue-line)" stroke-width="1.5"/>
    <circle cx="198" cy="784" r="2.6" fill="var(--sk-card)" stroke="var(--sk-blue-line)" stroke-width="1.5"/>
    <ellipse cx="1604" cy="816" rx="7.5" ry="3.8" fill="var(--sk-card)" stroke="var(--sk-blue-line)" stroke-width="1.6" transform="rotate(-12 1604 816)"/>
    <circle cx="1628" cy="806" r="3.2" fill="var(--sk-pale-strong)" stroke="var(--sk-blue-line)" stroke-width="1.5"/>
    <ellipse cx="1646" cy="826" rx="6" ry="3.2" fill="var(--sk-card)" stroke="var(--sk-blue-line)" stroke-width="1.6" transform="rotate(26 1646 826)"/>
  </g>

  <g id="pencil-route-compass" transform="translate(1506 504) rotate(-2)">
    <ellipse cx="164" cy="36" rx="146" ry="11" fill="var(--sk-pale-border)" opacity="0.38"/>

    <rect x="6" y="-8" width="38" height="16" rx="4" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="3.5"/>
    <path d="M 14 -6 V 6 M 22 -6 V 6 M 30 -6 V 6 M 38 -6 V 6" stroke="var(--sk-pale)" stroke-width="1.8"/>

    <path d="M 68 -12 C 118 -26 206 -22 252 -4" fill="none" stroke="var(--sk-blue-line)" stroke-width="3"/>
    <path d="M 68 12 C 118 26 206 22 252 4" fill="none" stroke="var(--sk-blue-line)" stroke-width="3"/>

    <polygon points="64,-12 246,-36 250,-22 72,0" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="3.5" stroke-linejoin="round"/>
    <line x1="78" y1="-6" x2="244" y2="-28" stroke="var(--sk-pale-border)" stroke-width="2"/>
    <rect x="242" y="-39" width="22" height="18" rx="3" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="3"/>
    <polygon points="264,-34 316,-31 264,-25" fill="var(--sk-navy)"/>

    <polygon points="64,12 204,34 206,18 72,0" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="3.5" stroke-linejoin="round"/>
    <rect x="198" y="16" width="22" height="22" rx="4" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="3"/>
    <circle cx="209" cy="27" r="4" fill="var(--sk-pale)"/>
    <polygon points="220,21 266,24 268,36 220,34" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="3" stroke-linejoin="round"/>
    <rect x="256" y="17" width="18" height="24" rx="3" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="3"/>
    <rect x="274" y="23" width="24" height="12" rx="2" fill="var(--sk-navy)"/>
    <polygon points="298,24 318,29 298,34" fill="var(--sk-blue-deep)"/>
    <rect x="261" y="41" width="8" height="10" rx="2" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="2.5"/>

    <line x1="168" y1="-34" x2="168" y2="38" stroke="var(--sk-navy)" stroke-width="3.5" stroke-linecap="round"/>
    <rect x="159" y="-6" width="18" height="12" rx="2" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="2.8"/>
    <line x1="164" y1="-5" x2="164" y2="5" stroke="var(--sk-pale)" stroke-width="1.6"/>
    <line x1="172" y1="-5" x2="172" y2="5" stroke="var(--sk-pale)" stroke-width="1.6"/>
    <rect x="163" y="-36" width="10" height="6" rx="1.5" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="2.2"/>
    <rect x="163" y="34" width="10" height="6" rx="1.5" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="2.2"/>

    <circle cx="58" cy="0" r="19" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="4"/>
    <circle cx="58" cy="0" r="8" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="2.5"/>
    <line x1="53" y1="-3" x2="63" y2="3" stroke="var(--sk-pale)" stroke-width="2" stroke-linecap="round"/>
  </g>

  <g id="pencil-route-pencil-shadow" transform="translate(224 660) rotate(14)" opacity="0.22">
    <path d="M 0 0 L 76 -14 L 418 -14 C 424 -14 424 14 418 14 L 76 14 Z" fill="var(--sk-navy)"/>
  </g>

  <g id="pencil-route-pencil" transform="translate(220 648) rotate(14)">
    <circle id="pencil-route-nib-ring" cx="0" cy="0" r="9" fill="none" stroke="var(--sk-navy)" stroke-width="2.4" opacity="0"/>

    <path d="M 22 -6 L 76 -17 V 17 L 22 6 Z" fill="var(--sk-pale)"/>
    <path d="M 22 2 L 76 6 V 17 L 22 6 Z" fill="var(--sk-pale-strong)"/>
    <line x1="34" y1="-6" x2="66" y2="-11" stroke="var(--sk-pale-border)" stroke-width="1.8" stroke-linecap="round"/>
    <line x1="36" y1="3" x2="66" y2="8" stroke="var(--sk-pale-border)" stroke-width="1.8" stroke-linecap="round"/>
    <path d="M 22 -6 L 76 -17 V 17 L 22 6 Z" fill="none" stroke="var(--sk-navy)" stroke-width="4" stroke-linejoin="round"/>

    <polygon points="0,0 24,-6.5 24,6.5" fill="var(--sk-navy)" stroke="var(--sk-navy)" stroke-width="2.5" stroke-linejoin="round"/>
    <polygon points="5,0 23,-5 23,0" fill="var(--sk-blue-deep)"/>

    <path d="M 76 -17 H 344 V 17 H 76 Q 63 11.5 76 6 Q 61 0 76 -6 Q 63 -11.5 76 -17 Z" fill="var(--sk-blue-mid)"/>
    <path d="M 76 6 H 344 V 17 H 76 Q 63 11.5 76 6 Z" fill="var(--sk-blue-band)"/>
    <line x1="76" y1="-6" x2="344" y2="-6" stroke="var(--sk-navy)" stroke-width="2.4"/>
    <line x1="76" y1="6" x2="344" y2="6" stroke="var(--sk-navy)" stroke-width="2.4"/>
    <line x1="88" y1="-11.5" x2="296" y2="-11.5" stroke="var(--sk-pale)" stroke-width="2.2" stroke-linecap="round" opacity="0.65"/>
    <line x1="316" y1="-15" x2="316" y2="15" stroke="var(--sk-pale)" stroke-width="3.2"/>
    <line x1="326" y1="-15" x2="326" y2="15" stroke="var(--sk-pale)" stroke-width="3.2"/>
    <path d="M 76 -17 H 344 V 17 H 76 Q 63 11.5 76 6 Q 61 0 76 -6 Q 63 -11.5 76 -17 Z" fill="none" stroke="var(--sk-navy)" stroke-width="4.5" stroke-linejoin="round"/>

    <rect x="342" y="-18" width="46" height="36" rx="3" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="4"/>
    <rect x="344" y="-15" width="42" height="10" rx="1" fill="var(--sk-pale)"/>
    <line x1="352" y1="-17" x2="352" y2="17" stroke="var(--sk-blue-line)" stroke-width="2.6"/>
    <line x1="360" y1="-17" x2="360" y2="17" stroke="var(--sk-blue-line)" stroke-width="2.6"/>
    <line x1="370" y1="-17" x2="370" y2="17" stroke="var(--sk-blue-line)" stroke-width="2.6"/>
    <line x1="378" y1="-17" x2="378" y2="17" stroke="var(--sk-blue-line)" stroke-width="2.6"/>
    <circle cx="356" cy="-8" r="1.9" fill="var(--sk-navy)"/>
    <circle cx="356" cy="8" r="1.9" fill="var(--sk-navy)"/>
    <circle cx="374" cy="-8" r="1.9" fill="var(--sk-navy)"/>
    <circle cx="374" cy="8" r="1.9" fill="var(--sk-navy)"/>

    <path d="M 388 -16 H 408 C 416 -16 420 -10 420 0 C 420 10 416 16 408 16 H 388 Z" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="4" stroke-linejoin="round"/>
    <path d="M 390 6 H 416 C 414 11 411 14 407 14 H 390 Z" fill="var(--sk-pale)"/>
    <line x1="406" y1="-11" x2="406" y2="-4" stroke="var(--sk-pale-border)" stroke-width="2.2" stroke-linecap="round"/>
    <line x1="412" y1="-7" x2="412" y2="7" stroke="var(--sk-pale-border)" stroke-width="2.2" stroke-linecap="round"/>
  </g>
</svg>`;

JavaScript
FILE: scene.js
Scene.register('pencil-route', {
  setup(api) {
    const root = api.slide;
    const $ = (sel) => root.querySelector(sel);

    const ROUTE_PTS = [
      { x: 220,  y: 648 }, // 0: start P1
      { x: 410,  y: 648 }, // 1: end P1 / bottom M1
      { x: 410,  y: 576 }, // 2: top M1 / start P2
      { x: 610,  y: 576 }, // 3: end P2 / top M2 (Turn 1)
      { x: 610,  y: 734 }, // 4: bottom M2 / start P3
      { x: 810,  y: 734 }, // 5: end P3 / bottom M3 (Turn 2)
      { x: 810,  y: 488 }, // 6: top M3 / start P4 (Long move!)
      { x: 1156, y: 488 }, // 7: end P4 / top M4 (Turn 3)
      { x: 1156, y: 612 }, // 8: bottom M4 / start P5
      { x: 1366, y: 612 }, // 9: end P5
    ];

    const SEGS = [];
    let totalLen = 0;
    for (let i = 0; i < ROUTE_PTS.length - 1; i++) {
      const a = ROUTE_PTS[i];
      const b = ROUTE_PTS[i + 1];
      const len = Math.hypot(b.x - a.x, b.y - a.y);
      SEGS.push({ ax: a.x, ay: a.y, bx: b.x, by: b.y, len, s0: totalLen, s1: totalLen + len });
      totalLen += len;
    }

    const SPEED = 360; // px per second steady tracing pace
    const TRACE_DUR = totalLen / SPEED; // ~4.85s
    const SLIDE_DUR = 1.35; // Sheet transition duration in step 2

    const clamp = (v, lo, hi) => (v < lo ? lo : v > hi ? hi : v);
    const easeOutCubic = (u) => 1 - Math.pow(1 - clamp(u, 0, 1), 3);
    const easeInOutCubic = (u) => {
      u = clamp(u, 0, 1);
      return u < 0.5 ? 4 * u * u * u : 1 - Math.pow(-2 * u + 2, 3) / 2;
    };

    function sampleRoute(s) {
      s = clamp(s, 0, totalLen);
      for (let i = 0; i < SEGS.length; i++) {
        const seg = SEGS[i];
        if (s <= seg.s1 || i === SEGS.length - 1) {
          const u = seg.len > 0 ? clamp((s - seg.s0) / seg.len, 0, 1) : 0;
          return {
            x: seg.ax + (seg.bx - seg.ax) * u,
            y: seg.ay + (seg.by - seg.ay) * u,
            segIndex: i,
            u,
          };
        }
      }
      return { x: 1366, y: 612, segIndex: SEGS.length - 1, u: 1 };
    }

    // Build crisp ruler tick marks once in setup (no numbers!)
    const ticksGroup = $('#pencil-route-ruler-ticks');
    if (ticksGroup && ticksGroup.children.length === 0) {
      const svgNS = 'http://www.w3.org/2000/svg';
      let dMajor = '';
      let dMinor = '';
      for (let i = 0; i <= 58; i++) {
        const x = 166 + i * 10.2;
        if (x > 760) break;
        if (i % 5 === 0) {
          dMajor += `M ${x.toFixed(1)} 836 V 818 `;
        } else if (i % 2 === 0) {
          dMinor += `M ${x.toFixed(1)} 836 V 825 `;
        } else {
          dMinor += `M ${x.toFixed(1)} 836 V 829 `;
        }
      }
      const pMinor = document.createElementNS(svgNS, 'path');
      pMinor.setAttribute('d', dMinor);
      pMinor.setAttribute('stroke', 'var(--sk-blue-line)');
      pMinor.setAttribute('stroke-width', '1.8');
      pMinor.setAttribute('stroke-linecap', 'round');
      ticksGroup.appendChild(pMinor);

      const pMajor = document.createElementNS(svgNS, 'path');
      pMajor.setAttribute('d', dMajor);
      pMajor.setAttribute('stroke', 'var(--sk-navy)');
      pMajor.setAttribute('stroke-width', '2.5');
      pMajor.setAttribute('stroke-linecap', 'round');
      ticksGroup.appendChild(pMajor);
    }

    const els = {
      sheetA: $('#pencil-route-sheet-a'),
      sheetB: $('#pencil-route-sheet-b'),
      traceA: $('#pencil-route-trace-a'),
      traceB: $('#pencil-route-trace-b'),
      m3Amber: $('#pencil-route-m3-amber'),
      longStrip: $('#pencil-route-long-strip'),
      longMoveLbl: $('#pencil-route-long-move'),
      lblRouteA: $('#pencil-route-lbl-route-a'),
      lblTurnsA: $('#pencil-route-lbl-turns-a'),
      lblRouteB: $('#pencil-route-lbl-route-b'),
      lblTurnsB: $('#pencil-route-lbl-turns-b'),
      beadA: $('#pencil-route-bead-a'),
      beadB: $('#pencil-route-bead-b'),
      pencil: $('#pencil-route-pencil'),
      pencilShadow: $('#pencil-route-pencil-shadow'),
      nibRing: $('#pencil-route-nib-ring'),
      brushes: [
        { el: $('#pencil-route-brush-1'), cx: 64, cy: 592, base: -14, amp: 1.4, freq: 0.37, phase: 0.0 },
        { el: $('#pencil-route-brush-2'), cx: 88, cy: 590, base: -3,  amp: 1.1, freq: 0.29, phase: 1.7 },
        { el: $('#pencil-route-brush-3'), cx: 111, cy: 592, base: 8,  amp: 1.5, freq: 0.43, phase: 3.1 },
        { el: $('#pencil-route-brush-4'), cx: 132, cy: 596, base: 20, amp: 0.8, freq: 0.23, phase: 4.5 },
      ],
      brkA: [
        { g: $('#pencil-route-brk-a1'), spine: $('#pencil-route-brk-a1-spine'), head: $('#pencil-route-brk-a1-head'), pulse: $('#pencil-route-brk-a1-pulse'), x: 380, y0: 648, y1: 576, s0: SEGS[1].s0, s1: SEGS[1].s1, phase: 0.0, rate: 82 },
        { g: $('#pencil-route-brk-a2'), spine: $('#pencil-route-brk-a2-spine'), head: $('#pencil-route-brk-a2-head'), pulse: $('#pencil-route-brk-a2-pulse'), x: 648, y0: 576, y1: 734, s0: SEGS[3].s0, s1: SEGS[3].s1, phase: 1.9, rate: 82 },
        { g: $('#pencil-route-brk-a3'), spine: $('#pencil-route-brk-a3-spine'), head: $('#pencil-route-brk-a3-head'), pulse: $('#pencil-route-brk-a3-pulse'), x: 848, y0: 734, y1: 488, s0: SEGS[5].s0, s1: SEGS[5].s1, phase: 3.4, rate: 82 },
        { g: $('#pencil-route-brk-a4'), spine: $('#pencil-route-brk-a4-spine'), head: $('#pencil-route-brk-a4-head'), pulse: $('#pencil-route-brk-a4-pulse'), x: 1194, y0: 488, y1: 612, s0: SEGS[7].s0, s1: SEGS[7].s1, phase: 5.0, rate: 82 },
      ],
      brkB: [
        { g: $('#pencil-route-brk-b1'), spine: $('#pencil-route-brk-b1-spine'), head: $('#pencil-route-brk-b1-head'), pulse: $('#pencil-route-brk-b1-pulse'), x: 380, y0: 648, y1: 576, s0: SEGS[1].s0, s1: SEGS[1].s1, phase: 0.0, rate: 82 },
        { g: $('#pencil-route-brk-b2'), spine: $('#pencil-route-brk-b2-spine'), head: $('#pencil-route-brk-b2-head'), pulse: $('#pencil-route-brk-b2-pulse'), x: 648, y0: 576, y1: 734, s0: SEGS[3].s0, s1: SEGS[3].s1, phase: 1.9, rate: 82 },
        { g: $('#pencil-route-brk-b3'), spine: $('#pencil-route-brk-b3-spine'), head: $('#pencil-route-brk-b3-head'), pulse: $('#pencil-route-brk-b3-pulse'), x: 848, y0: 734, y1: 488, s0: SEGS[5].s0, s1: SEGS[5].s1, phase: 3.4, rate: 82 },
        { g: $('#pencil-route-brk-b4'), spine: $('#pencil-route-brk-b4-spine'), head: $('#pencil-route-brk-b4-head'), pulse: $('#pencil-route-brk-b4-pulse'), x: 1194, y0: 488, y1: 612, s0: SEGS[7].s0, s1: SEGS[7].s1, phase: 5.0, rate: 82 },
      ],
      turnsA: [
        { g: $('#pencil-route-turn-a1'), arc: $('#pencil-route-turn-a1-arc'), cx: 610, cy: 576, trigger: SEGS[3].s0, phase: 0.0 },
        { g: $('#pencil-route-turn-a2'), arc: $('#pencil-route-turn-a2-arc'), cx: 810, cy: 734, trigger: SEGS[5].s0, phase: 2.1 },
        { g: $('#pencil-route-turn-a3'), arc: $('#pencil-route-turn-a3-arc'), cx: 1156, cy: 488, trigger: SEGS[7].s0, phase: 4.2 },
      ],
      turnsB: [
        { g: $('#pencil-route-turn-b1'), arc: $('#pencil-route-turn-b1-arc'), cx: 610, cy: 576, trigger: SEGS[3].s0, phase: 0.0 },
        { g: $('#pencil-route-turn-b2'), arc: $('#pencil-route-turn-b2-arc'), cx: 810, cy: 734, trigger: SEGS[5].s0, phase: 2.1 },
        { g: $('#pencil-route-turn-b3'), arc: $('#pencil-route-turn-b3-arc'), cx: 1156, cy: 488, trigger: SEGS[7].s0, phase: 4.2 },
      ],
    };

    // Angle chosen purely from tip y so the 420 px pencil stays inside paper margins and clears ruler & labels
    function pencilAngleForY(y, breathDeg) {
      const u = clamp((734 - y) / (734 - 488), 0, 1);
      return 8 + u * 16 + breathDeg;
    }

    function setBracket(b, curS, t, isAmbient) {
      const p = clamp((curS - b.s0) / (b.s1 - b.s0), 0, 1);
      if (p <= 0) {
        b.g.setAttribute('opacity', '0');
        return;
      }
      b.g.setAttribute('opacity', String(Math.min(1, p * 5).toFixed(3)));
      const yCur = b.y0 + (b.y1 - b.y0) * p;
      b.spine.setAttribute('y2', yCur.toFixed(1));
      b.head.setAttribute('transform', `translate(${b.x} ${yCur.toFixed(1)})`);

      if (isAmbient && p >= 1) {
        const span = Math.abs(b.y1 - b.y0);
        const cycle = (span / b.rate) + 0.9; // Longer vertical move takes noticeably longer pulse travel!
        const raw = ((t + b.phase) % cycle + cycle) % cycle;
        const frac = raw / (span / b.rate);
        if (frac >= 0 && frac <= 1) {
          const py = b.y0 + (b.y1 - b.y0) * frac;
          const fade = Math.sin(frac * Math.PI);
          b.pulse.setAttribute('cy', py.toFixed(1));
          b.pulse.setAttribute('opacity', (fade * 0.95).toFixed(3));
        } else {
          b.pulse.setAttribute('opacity', '0');
        }
      } else {
        b.pulse.setAttribute('opacity', '0');
      }
    }

    function setTurn(tn, curS, t) {
      if (curS < tn.trigger - 8) {
        tn.g.setAttribute('opacity', '0');
        return;
      }
      const p = easeOutCubic((curS - (tn.trigger - 8)) / 95);
      const scale = 0.65 + 0.35 * p + 0.035 * Math.sin(t * 2.1 + tn.phase) * p;
      const swing = Math.sin(t * 1.45 + tn.phase) * 14 * p;
      tn.g.setAttribute('opacity', p.toFixed(3));
      tn.g.setAttribute('transform', `translate(${tn.cx} ${tn.cy}) scale(${scale.toFixed(3)})`);
      tn.arc.setAttribute('transform', `rotate(${swing.toFixed(2)})`);
    }

    function setSheetLabels(lblRoute, lblTurns, curS) {
      const pRoute = easeOutCubic((curS - 110) / 80);
      lblRoute.setAttribute('opacity', pRoute.toFixed(3));
      const pTurns = easeOutCubic((curS - (SEGS[3].s0 - 8)) / 100);
      lblTurns.setAttribute('opacity', pTurns.toFixed(3));
    }

    function updateTravelBead(el, t, traceDone, isStep2) {
      if (!traceDone) {
        el.setAttribute('opacity', '0');
        return;
      }
      const lapSpeed = 215;
      const pauseLen = 170;
      const dist = ((t * lapSpeed) % (totalLen + pauseLen) + (totalLen + pauseLen)) % (totalLen + pauseLen);
      if (dist > totalLen) {
        el.setAttribute('opacity', '0');
        return;
      }
      const pt = sampleRoute(dist);
      const edgeFade = Math.min(clamp(dist / 65, 0, 1), clamp((totalLen - dist) / 65, 0, 1));
      const onLongMove = isStep2 && pt.segIndex === 5;
      el.setAttribute('cx', pt.x.toFixed(1));
      el.setAttribute('cy', pt.y.toFixed(1));
      el.setAttribute('r', onLongMove ? '9.5' : '7.5');
      el.setAttribute('fill', onLongMove ? 'var(--sk-accent)' : 'var(--sk-blue-mid)');
      el.setAttribute('opacity', (edgeFade * 0.95).toFixed(3));
    }

    function applyPencil(x, y, ang, lift, drawActive, t) {
      const shadowX = x + 4 + lift * 0.25;
      const shadowY = y + 11 + lift * 0.32;
      const shadowOp = clamp(0.22 - lift * 0.004, 0.08, 0.24);
      const shadowScale = 1 + lift * 0.003;

      els.pencil.setAttribute('transform', `translate(${x.toFixed(1)} ${(y - lift).toFixed(1)}) rotate(${ang.toFixed(2)})`);
      els.pencilShadow.setAttribute(
        'transform',
        `translate(${shadowX.toFixed(1)} ${shadowY.toFixed(1)}) rotate(${ang.toFixed(2)}) scale(${shadowScale.toFixed(3)})`
      );
      els.pencilShadow.setAttribute('opacity', shadowOp.toFixed(3));

      if (drawActive) {
        const pulse = 0.5 + 0.5 * Math.sin(t * 14);
        els.nibRing.setAttribute('r', (6 + pulse * 4).toFixed(1));
        els.nibRing.setAttribute('opacity', (0.35 + pulse * 0.35).toFixed(3));
      } else {
        els.nibRing.setAttribute('opacity', '0');
      }
    }

    function updateSheetA(s, t, showAmbient) {
      els.traceA.setAttribute('stroke-dashoffset', (totalLen - s).toFixed(1));
      for (let i = 0; i < els.brkA.length; i++) setBracket(els.brkA[i], s, t, showAmbient);
      for (let i = 0; i < els.turnsA.length; i++) setTurn(els.turnsA[i], s, t);
      setSheetLabels(els.lblRouteA, els.lblTurnsA, s);
      updateTravelBead(els.beadA, t, showAmbient && s >= totalLen, false);
    }

    function updateSheetB(s, t, showAmbient) {
      els.traceB.setAttribute('stroke-dashoffset', (totalLen - s).toFixed(1));
      for (let i = 0; i < els.brkB.length; i++) setBracket(els.brkB[i], s, t, showAmbient);
      for (let i = 0; i < els.turnsB.length; i++) setTurn(els.turnsB[i], s, t);
      setSheetLabels(els.lblRouteB, els.lblTurnsB, s);

      // Move 3 amber highlight strip & amber segment grow with the pencil climb
      const m3p = clamp((s - SEGS[5].s0) / SEGS[5].len, 0, 1);
      if (m3p > 0) {
        const h = m3p * SEGS[5].len;
        els.m3Amber.setAttribute('opacity', '1');
        els.m3Amber.setAttribute('stroke-dashoffset', (SEGS[5].len - h).toFixed(1));
        els.longStrip.setAttribute('opacity', (0.72 + 0.14 * Math.sin(t * 2.3)).toFixed(3));
        els.longStrip.setAttribute('y', (734 - h).toFixed(1));
        els.longStrip.setAttribute('height', h.toFixed(1));
      } else {
        els.m3Amber.setAttribute('opacity', '0');
        els.m3Amber.setAttribute('stroke-dashoffset', SEGS[5].len.toFixed(1));
        els.longStrip.setAttribute('opacity', '0');
        els.longStrip.setAttribute('height', '0');
      }

      // Reveal 'Long move' plate right as the tip reaches top of Move 3 (y=488), clearing the pencil shaft cleanly
      const lblP = easeOutCubic((s - SEGS[5].s1 + 2) / 90);
      els.longMoveLbl.setAttribute('opacity', lblP.toFixed(3));

      updateTravelBead(els.beadB, t, showAmbient && s >= totalLen, true);
    }

    this._state = {
      step: 1,
      fallbackStepStart: 0,
      lastT: 0,
      els,
      SPEED,
      TRACE_DUR,
      SLIDE_DUR,
      totalLen,
      sampleRoute,
      easeInOutCubic,
      pencilAngleForY,
      applyPencil,
      updateSheetA,
      updateSheetB,
    };
  },

  step(n, api) {
    if (!this._state) return;
    const target = n >= 2 ? 2 : 1;
    this._state.step = target;
    this._state.fallbackStepStart = this._state.lastT;
  },

  draw(api, t) {
    const st = this._state;
    if (!st) return;
    st.lastT = t;

    const currentStep = api && typeof api.step === 'number' && api.step >= 2 ? 2 : st.step;
    const stepStarted = api && typeof api.stepStarted === 'number' ? api.stepStarted : st.fallbackStepStart;
    const elapsed = Math.max(0, t - stepStarted);
    const { els } = st;

    // Quiet ambient sway on cup brushes (independent prime-ratio periods, always running)
    for (let i = 0; i < els.brushes.length; i++) {
      const br = els.brushes[i];
      if (!br.el) continue;
      const sway = br.base + Math.sin(t * br.freq * Math.PI * 2 + br.phase) * br.amp;
      br.el.setAttribute('transform', `translate(${br.cx} ${br.cy}) rotate(${sway.toFixed(2)})`);
    }

    if (currentStep < 2) {
      // STEP 1: Pure blue brackets + Turn rings + Route, NO amber Long move anywhere
      els.sheetA.setAttribute('transform', 'translate(0 0)');
      els.sheetA.setAttribute('display', 'inline');
      els.sheetB.setAttribute('display', 'none');
      els.sheetB.setAttribute('transform', 'translate(1920 0)');

      const s = Math.min(st.totalLen, elapsed * st.SPEED);
      const isDrawing = elapsed < st.TRACE_DUR;
      st.updateSheetA(s, t, !isDrawing);

      const pt = st.sampleRoute(s);
      const breath = isDrawing ? Math.sin(t * 9) * 0.45 : Math.sin(t * 1.4) * 1.65;
      const ang = st.pencilAngleForY(pt.y, breath);
      st.applyPencil(pt.x, pt.y, ang, 0, isDrawing, t);
    } else {
      // STEP 2: Smooth paper advance from Sheet A to Sheet B, retrace, reveal amber Long move on Move 3
      els.sheetB.setAttribute('display', 'inline');

      if (elapsed < st.SLIDE_DUR) {
        const u = elapsed / st.SLIDE_DUR;
        const e = st.easeInOutCubic(u);
        const shiftX = -1920 * e;

        els.sheetA.setAttribute('display', 'inline');
        els.sheetA.setAttribute('transform', `translate(${shiftX.toFixed(1)} 0)`);
        els.sheetB.setAttribute('transform', `translate(${(shiftX + 1920).toFixed(1)} 0)`);

        st.updateSheetA(st.totalLen, t, false);
        st.updateSheetB(0, t, false);

        // Pencil lifts cleanly off the endpoint and glides smoothly back to start as the fresh sheet glides in
        const px = 1366 + (220 - 1366) * e;
        const py = 612 + (648 - 612) * e;
        const lift = Math.sin(u * Math.PI) * 28;
        const ang = st.pencilAngleForY(py, Math.sin(u * Math.PI) * 4);
        st.applyPencil(px, py, ang, lift, false, t);
      } else {
        els.sheetA.setAttribute('display', 'none');
        els.sheetB.setAttribute('transform', 'translate(0 0)');

        const traceElapsed = elapsed - st.SLIDE_DUR;
        const s = Math.min(st.totalLen, traceElapsed * st.SPEED);
        const isDrawing = traceElapsed < st.TRACE_DUR;
        st.updateSheetB(s, t, !isDrawing);

        const pt = st.sampleRoute(s);
        const breath = isDrawing ? Math.sin(t * 9) * 0.45 : Math.sin(t * 1.35) * 1.65;
        const ang = st.pencilAngleForY(pt.y, breath);
        st.applyPencil(pt.x, pt.y, ang, 0, isDrawing, t);
      }
    }
  },

  dispose() {
    this._state = null;
  },
});

JSON
FILE: layout.json
{
  "p1": { "x": 108, "y": 258, "w": 772 },
  "remember": { "x": 916, "y": 248, "w": 896, "plate": true }
}
