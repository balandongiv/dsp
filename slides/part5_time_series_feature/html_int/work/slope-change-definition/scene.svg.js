const ART = `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 236 1920 628" width="1920" height="628">
  <defs>

    <!-- Reusable swallowtail pennant cloth (origin 0,0 at top-left hoist) -->
    <g id="slope-change-definition-flag-pennant">
      <path d="M0 0 L48 0 L36 12 L48 24 L0 24 Z" fill="var(--sk-accent)" stroke="var(--sk-navy)" stroke-width="3" stroke-linejoin="round"/>
      <path d="M3 8 L31 8 L27 12 L31 16 L3 16 Z" fill="var(--sk-accent-soft)"/>
      <circle cx="5" cy="5" r="2" fill="var(--sk-card)"/>
      <circle cx="5" cy="19" r="2" fill="var(--sk-card)"/>
    </g>

    <!-- Reusable miniature docked flag badge for counter slots (origin 0,0 centered) -->
    <g id="slope-change-definition-flag-badge">
      <line x1="-26" y1="-13" x2="-26" y2="13" stroke="var(--sk-navy)" stroke-width="3.5" stroke-linecap="round"/>
      <path d="M-24 -12 L24 -12 L12 0 L24 12 L-24 12 Z" fill="var(--sk-accent)" stroke="var(--sk-navy)" stroke-width="3" stroke-linejoin="round"/>
      <path d="M-21 -4 L7 -4 L3 0 L7 4 L-21 4 Z" fill="var(--sk-accent-soft)"/>
      <circle cx="-19" cy="-7" r="1.8" fill="var(--sk-card)"/>
      <circle cx="-19" cy="7" r="1.8" fill="var(--sk-card)"/>
      <circle cx="-26" cy="-14" r="3" fill="var(--sk-navy)"/>
    </g>

    <!-- Empty dashed socket outline inside counter slots (origin 0,0 centered) -->
    <path id="slope-change-definition-flag-slot-ghost" d="M-24 -12 L24 -12 L12 0 L24 12 L-24 12 Z" fill="none" stroke="var(--sk-pale-border)" stroke-width="2" stroke-dasharray="5 4" stroke-linejoin="round"/>
  </defs>

  <g transform="translate(-14.4 19) scale(1.015)">
  <!-- 1. Distant edge-to-edge alpine horizon (low valleys under tick labels and big count readout) -->
  <g id="slope-change-definition-bg">
    <path d="M22 582 L58 474 L126 522 L192 552 L288 564 L388 524 L486 458 L572 496 L732 436 L822 486 L978 448 L1056 478 L1218 442 L1342 490 L1452 552 L1496 582 L1826 582 L1882 544 L1898 582 L22 582 Z" fill="var(--sk-pale)"/>
    <!-- Flat sunlit facet tones on distant peaks -->
    <polygon points="58,474 126,522 72,538 38,504" fill="var(--sk-card)"/>
    <polygon points="486,458 572,496 518,526 468,494" fill="var(--sk-card)"/>
    <polygon points="732,436 822,486 764,514 708,474" fill="var(--sk-card)"/>
    <polygon points="1218,442 1342,490 1268,518 1200,480" fill="var(--sk-card)"/>
    <!-- Thin ridge outline -->
    <path d="M22 582 L58 474 L126 522 L192 552 L288 564 L388 524 L486 458 L572 496 L732 436 L822 486 L978 448 L1056 478 L1218 442 L1342 490 L1452 552 L1496 582 M1826 582 L1882 544 L1898 582" fill="none" stroke="var(--sk-pale-border)" stroke-width="2" stroke-linejoin="round"/>
    <!-- Subtle alpine shoulder ridge lines -->
    <path d="M58 474 L72 538 M486 458 L518 526 M732 436 L764 514 M1218 442 L1268 518" fill="none" stroke="var(--sk-pale-border)" stroke-width="1.5"/>
  </g>

  <!-- 2. Static reference dashed gridlines (values 2 and 5, Y_ZERO=582, Y_SCALE=32) + arrow lane tray -->
  <g id="slope-change-definition-grid">
    <line x1="296" y1="422" x2="1448" y2="422" stroke="var(--sk-pale-border)" stroke-width="2" stroke-dasharray="8 8"/>
    <line x1="296" y1="518" x2="1448" y2="518" stroke="var(--sk-pale-border)" stroke-width="2" stroke-dasharray="8 8"/>
    <!-- Recessed instrument track behind the 4 step-direction tiles (aligned under segments x=390..1350) -->
    <rect x="403" y="598" width="934" height="54" rx="14" fill="var(--sk-pale)" stroke="var(--sk-pale-border)" stroke-width="2"/>
  </g>

  <!-- 3. EMPTY GROUP: Mountain cross-section, peak facets, crease lines (built in setup from Signals.S) -->
  <!-- Coordinate spec: xOf(i)=390+i*240, yOf(v)=582-v*32, base at y=582, flanks to x=310 and x=1436 -->
  <g id="slope-change-definition-mountain"></g>

  <!-- 4. EMPTY GROUP: Paved road deck following exact piecewise Signals.S (top surface at yOf(S[i]), 14 px thick downward) -->
  <g id="slope-change-definition-road"></g>

  <!-- 5. Static plot axes (Y-axis at x=296, Zero datum at y=582; zero line stays cleanly below road) -->
  <g id="slope-change-definition-axes">
    <line id="slope-change-definition-y-axis" x1="296" y1="408" x2="296" y2="582" stroke="var(--sk-navy)" stroke-width="4" stroke-linecap="round"/>
    <path d="M289 416 L296 402 L303 416" fill="none" stroke="var(--sk-navy)" stroke-width="3.5" stroke-linecap="round" stroke-linejoin="round"/>
    <line id="slope-change-definition-zero-line" x1="296" y1="582" x2="1448" y2="582" stroke="var(--sk-navy)" stroke-width="4" stroke-linecap="round"/>
  </g>

  <!-- 6. EMPTY GROUP: Y-axis ticks & labels (0, 2, 5 m/s² right-aligned at x=272, font-size=40, white plates over ridge) -->
  <g id="slope-change-definition-y-ticks"></g>

  <!-- 7. EMPTY GROUP: Five steel mountain-road marker piers (y=582 up to road), base flanges, bolts, top hub dots -->
  <g id="slope-change-definition-posts"></g>

  <!-- 8. Sliding stencil soft backing plate (behind arrow tiles; rest position covers seg 1 & 2 around post 2 x=630) -->
  <g id="slope-change-definition-stencil-bg" transform="translate(0 0)">
    <rect x="407" y="596" width="446" height="76" rx="16" fill="var(--sk-accent-soft)"/>
  </g>

  <!-- 9. EMPTY GROUP: Four step-direction tiles (+2, −1, +3, −1) centered at x=510, 750, 990, 1230, y=602..648 -->
  <g id="slope-change-definition-dir-tiles"></g>

  <!-- 10. EMPTY GROUP: Three opposite-neighbour brackets beneath posts 2, 3, 4 (x=630, 870, 1110, y=652..666) -->
  <g id="slope-change-definition-brackets"></g>

  <!-- 11. Sliding stencil caliper bezel (rest position around post 2 x=630; script translates dx=0, 240, 480 and updates guide y2) -->
  <g id="slope-change-definition-stencil" transform="translate(0 0)">
    <line id="slope-change-definition-stencil-guide" x1="630" y1="594" x2="630" y2="486" stroke="var(--sk-accent)" stroke-width="3" stroke-dasharray="7 7"/>
    <rect x="407" y="596" width="446" height="76" rx="16" fill="none" stroke="var(--sk-accent)" stroke-width="4.5"/>
    <!-- Machined side grip ears -->
    <rect x="401" y="618" width="6" height="32" rx="3" fill="var(--sk-accent)" stroke="var(--sk-navy)" stroke-width="2"/>
    <rect x="853" y="618" width="6" height="32" rx="3" fill="var(--sk-accent)" stroke="var(--sk-navy)" stroke-width="2"/>
    <!-- Center top registration notch & upward pointer caret -->
    <rect x="614" y="592" width="32" height="8" rx="3" fill="var(--sk-accent)" stroke="var(--sk-navy)" stroke-width="2"/>
    <polygon points="630,584 622,593 638,593" fill="var(--sk-accent)" stroke="var(--sk-navy)" stroke-width="2" stroke-linejoin="round"/>
    <!-- Subtle navy corner registration bolts -->
    <circle cx="418" cy="607" r="2.5" fill="var(--sk-navy)"/>
    <circle cx="842" cy="607" r="2.5" fill="var(--sk-navy)"/>
    <circle cx="418" cy="661" r="2.5" fill="var(--sk-navy)"/>
    <circle cx="842" cy="661" r="2.5" fill="var(--sk-navy)"/>
  </g>

  <!-- 12. Spring-up post flags at reversal posts 2, 3, 4 (drawn upright at rest coords, hidden opacity=0 until triggered) -->
  <g id="slope-change-definition-flags">
    <!-- Flag 1 at Post 2 (x=630, S=3, y=486) -->
    <g id="slope-change-definition-flag-1" transform="translate(630 486)" opacity="0">
      <line x1="0" y1="0" x2="0" y2="-45" stroke="var(--sk-navy)" stroke-width="4.5" stroke-linecap="round"/>
      <use href="#slope-change-definition-flag-pennant" x="0" y="-44"/>
      <circle cx="0" cy="-46" r="3.5" fill="var(--sk-navy)"/>
    </g>
    <!-- Flag 2 at Post 3 (x=870, S=2, y=518; taller mast so pennant clears rising +3 slope) -->
    <g id="slope-change-definition-flag-2" transform="translate(870 518)" opacity="0">
      <line x1="0" y1="0" x2="0" y2="-65" stroke="var(--sk-navy)" stroke-width="4.5" stroke-linecap="round"/>
      <use href="#slope-change-definition-flag-pennant" x="0" y="-64"/>
      <circle cx="0" cy="-66" r="3.5" fill="var(--sk-navy)"/>
    </g>
    <!-- Flag 3 at Post 4 (x=1110, S=5, y=422; clears p2 above and descending −1 slope below) -->
    <g id="slope-change-definition-flag-3" transform="translate(1110 422)" opacity="0">
      <line x1="0" y1="0" x2="0" y2="-41" stroke="var(--sk-navy)" stroke-width="4.5" stroke-linecap="round"/>
      <use href="#slope-change-definition-flag-pennant" x="0" y="-40"/>
      <circle cx="0" cy="-42" r="3.5" fill="var(--sk-navy)"/>
    </g>
  </g>

  <!-- 13. EMPTY GROUP: Five white-plated sample value labels (1, 3, 2, 5, 4) — above stencil guide so digits stay crisp -->
  <g id="slope-change-definition-sample-values"></g>

  <!-- 14. Cyclist-sized mechanical rolling ball resting tangent at Post 1 (390, 550); center at (390, 534), R=16 -->
  <g id="slope-change-definition-ball" transform="translate(390 534)">
    <ellipse id="slope-change-definition-ball-shadow" cx="0" cy="15.5" rx="13" ry="3" fill="var(--sk-navy)" opacity="0.16" transform="rotate(-14.93 0 16)"/>
    <g id="slope-change-definition-ball-wheel" transform="rotate(0)">
      <circle cx="0" cy="0" r="16" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="4"/>
      <circle cx="0" cy="0" r="10.5" fill="var(--sk-card)" stroke="var(--sk-blue-line)" stroke-width="2"/>
      <line x1="0" y1="-10.5" x2="0" y2="10.5" stroke="var(--sk-pale-border)" stroke-width="2.5"/>
      <line x1="-10.5" y1="0" x2="10.5" y2="0" stroke="var(--sk-pale-border)" stroke-width="2.5"/>
      <circle cx="0" cy="-6.8" r="2.4" fill="var(--sk-blue-band)"/>
      <circle cx="0" cy="6.8" r="2.2" fill="var(--sk-blue-line)"/>
    </g>
    <!-- Direction arrow vane pivots independently along current segment slope (rest angle = -14.93° for seg +2) -->
    <g id="slope-change-definition-ball-arrow" transform="rotate(-14.93)">
      <line x1="0" y1="0" x2="34" y2="0" stroke="var(--sk-navy)" stroke-width="8" stroke-linecap="round"/>
      <line x1="0" y1="0" x2="31" y2="0" stroke="var(--sk-accent)" stroke-width="4" stroke-linecap="round"/>
      <polygon points="48,0 26,-11 31,0 26,11" fill="var(--sk-accent)" stroke="var(--sk-navy)" stroke-width="3" stroke-linejoin="round"/>
      <circle cx="0" cy="0" r="5" fill="var(--sk-navy)"/>
      <circle cx="0" cy="0" r="2" fill="var(--sk-card)"/>
    </g>
  </g>

  <!-- 15. Tall mechanical flag-tally counter tower (0 to 3 slots) + big calculated result readout -->
  <g id="slope-change-definition-counter">
    <!-- Ground shadow ellipse -->
    <ellipse cx="1621" cy="666" rx="88" ry="4" fill="var(--sk-pale-strong)"/>

    <!-- Main tower frame -->
    <rect x="1554" y="436" width="134" height="190" rx="14" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="4.5"/>
    <!-- Flat second-tone side bevel inside housing -->
    <rect x="1558" y="440" width="14" height="182" rx="6" fill="var(--sk-pale)"/>

    <!-- Machined top cap & rivets -->
    <rect x="1546" y="426" width="150" height="14" rx="6" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="4"/>
    <circle cx="1560" cy="433" r="2.4" fill="var(--sk-card)"/>
    <circle cx="1682" cy="433" r="2.4" fill="var(--sk-card)"/>

    <!-- Bolted base plinth (level 0) -->
    <rect x="1540" y="626" width="162" height="36" rx="8" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="4.5"/>
    <rect x="1544" y="630" width="154" height="8" rx="3" fill="var(--sk-blue-mid)"/>
    <circle cx="1558" cy="648" r="3.5" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="2"/>
    <circle cx="1590" cy="648" r="3.5" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="2"/>
    <circle cx="1652" cy="648" r="3.5" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="2"/>
    <circle cx="1684" cy="648" r="3.5" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="2"/>

    <!-- Three recessed flag socket wells (levels 3, 2, 1 at y=472, 532, 592) -->
    <!-- Slot 3 (top) -->
    <g id="slope-change-definition-slot-3">
      <rect x="1572" y="452" width="102" height="40" rx="8" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2.5"/>
      <rect x="1574" y="464" width="8" height="16" rx="2" fill="var(--sk-blue-line)"/>
      <use href="#slope-change-definition-flag-slot-ghost" x="1628" y="472"/>
      <g id="slope-change-definition-slot-flag-3" transform="translate(1628 472)" opacity="0">
        <use href="#slope-change-definition-flag-badge"/>
      </g>
    </g>
    <!-- Slot 2 (middle) -->
    <g id="slope-change-definition-slot-2">
      <rect x="1572" y="512" width="102" height="40" rx="8" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2.5"/>
      <rect x="1574" y="524" width="8" height="16" rx="2" fill="var(--sk-blue-line)"/>
      <use href="#slope-change-definition-flag-slot-ghost" x="1628" y="532"/>
      <g id="slope-change-definition-slot-flag-2" transform="translate(1628 532)" opacity="0">
        <use href="#slope-change-definition-flag-badge"/>
      </g>
    </g>
    <!-- Slot 1 (bottom) -->
    <g id="slope-change-definition-slot-1">
      <rect x="1572" y="572" width="102" height="40" rx="8" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2.5"/>
      <rect x="1574" y="584" width="8" height="16" rx="2" fill="var(--sk-blue-line)"/>
      <use href="#slope-change-definition-flag-slot-ghost" x="1628" y="592"/>
      <g id="slope-change-definition-slot-flag-1" transform="translate(1628 592)" opacity="0">
        <use href="#slope-change-definition-flag-badge"/>
      </g>
    </g>

    <!-- Corner casing bolts -->
    <circle cx="1564" cy="448" r="2.5" fill="var(--sk-blue-line)" stroke="var(--sk-navy)" stroke-width="1.2"/>
    <circle cx="1678" cy="448" r="2.5" fill="var(--sk-blue-line)" stroke="var(--sk-navy)" stroke-width="1.2"/>
    <circle cx="1564" cy="614" r="2.5" fill="var(--sk-blue-line)" stroke="var(--sk-navy)" stroke-width="1.2"/>
    <circle cx="1678" cy="614" r="2.5" fill="var(--sk-blue-line)" stroke="var(--sk-navy)" stroke-width="1.2"/>

    <!-- EMPTY GROUP: Counter ticks 0, 1, 2, 3 (x=1540..1554, right-aligned labels at x=1528, y=659, 606, 546, 486) -->
    <g id="slope-change-definition-counter-ticks"></g>

    <!-- Large calculated result readout beside the counter ("–" until calculated, then 1, 2, 3) -->
    <text id="slope-change-definition-count-value" x="1756" y="576" text-anchor="middle" font-family="inherit" font-weight="650" font-size="76" fill="var(--sk-navy)">–</text>
  </g>

  <!-- 16. EMPTY GROUP: Flying opposed arrow pairs sent from the stencil across to the count tower -->
  <g id="slope-change-definition-travel-arrows"></g>

  <!-- 17. Flying flag sprites traveling from Posts 2, 3, 4 into counter slots 1, 2, 3 (opacity=0 at rest) -->
  <g id="slope-change-definition-fly-flags">
    <g id="slope-change-definition-fly-flag-1" transform="translate(654 454)" opacity="0">
      <use href="#slope-change-definition-flag-badge"/>
    </g>
    <g id="slope-change-definition-fly-flag-2" transform="translate(894 466)" opacity="0">
      <use href="#slope-change-definition-flag-badge"/>
    </g>
    <g id="slope-change-definition-fly-flag-3" transform="translate(1134 394)" opacity="0">
      <use href="#slope-change-definition-flag-badge"/>
    </g>
  </g>

  <!-- 18. Static allowed drawing labels (minimum 40 px, clear of all moving parts and sentences) -->
  <g id="slope-change-definition-labels">
    <text id="slope-change-definition-label-step-direction" x="392" y="646" text-anchor="end" font-family="inherit" font-weight="650" font-size="40" fill="var(--sk-navy)">Step direction</text>
    <text id="slope-change-definition-label-turn-count" x="1652" y="406" text-anchor="middle" font-family="inherit" font-weight="650" font-size="40" fill="var(--sk-navy)">Turn count</text>
  </g>
  </g>
</svg>`;
