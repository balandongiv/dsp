const ART = `
<svg viewBox="0 236 1920 640" xmlns="http://www.w3.org/2000/svg">
  <defs>
    <clipPath id="decision-handover-strip-clip">
      <rect x="350" y="684" width="1220" height="102" rx="4"/>
    </clipPath>
    <clipPath id="decision-handover-live-write-clip">
      <rect x="350" y="684" width="1135" height="102"/>
    </clipPath>
    <clipPath id="decision-handover-saved-clip">
      <rect x="1106" y="492" width="340" height="98"/>
    </clipPath>
    <clipPath id="decision-handover-exit-tape-clip">
      <rect x="86" y="704" width="244" height="62"/>
    </clipPath>
    <clipPath id="decision-handover-feed-tape-clip">
      <rect x="1590" y="704" width="246" height="62"/>
    </clipPath>
  </defs>

  <!-- Subtle architectural floor strip & baseboard reaching both edges -->
  <rect x="0" y="838" width="1920" height="12" fill="var(--sk-pale)"/>
  <line x1="0" y1="838" x2="1920" y2="838" stroke="var(--sk-pale-border)" stroke-width="2"/>
  <line x1="0" y1="850" x2="1920" y2="850" stroke="var(--sk-pale-border)" stroke-width="3"/>

  <!-- Flat ellipse ground shadows (strictly above y=860) -->
  <ellipse cx="64" cy="851" rx="56" ry="6" fill="var(--sk-pale-strong)"/>
  <ellipse cx="1856" cy="851" rx="56" ry="6" fill="var(--sk-pale-strong)"/>
  <ellipse cx="242" cy="851" rx="88" ry="7" fill="var(--sk-pale-strong)"/>
  <ellipse cx="1678" cy="851" rx="88" ry="7" fill="var(--sk-pale-strong)"/>
  <ellipse cx="960" cy="851" rx="642" ry="7" fill="var(--sk-pale-strong)"/>

  <!-- Background left paper take-up stand & spool (edge-to-edge composition) -->
  <g id="decision-handover-left-wing">
    <path d="M0 735 H86" stroke="var(--sk-pale-border)" stroke-width="2.5"/>
    <rect x="16" y="842" width="96" height="8" rx="3" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="3.5"/>
    <path d="M40 842 L58 735 H70 L88 842 Z" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="3.5" stroke-linejoin="round"/>
    <rect x="0" y="704" width="16" height="62" fill="var(--sk-pale)" stroke="var(--sk-pale-border)" stroke-width="2"/>
    <!-- Exiting recorded paper ribbon behind technician -->
    <rect x="86" y="704" width="244" height="62" fill="var(--sk-card)" stroke="var(--sk-blue-line)" stroke-width="3"/>
    <g clip-path="url(#decision-handover-exit-tape-clip)">
      <g id="decision-handover-exit-tape-ticks"></g>
    </g>
    <!-- Take-up reel drum -->
    <circle cx="64" cy="735" r="46" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="4"/>
    <circle cx="64" cy="735" r="36" fill="var(--sk-card)" stroke="var(--sk-blue-line)" stroke-width="2.5"/>
    <g id="decision-handover-left-spool" transform="translate(64 735)">
      <line x1="-34" y1="0" x2="34" y2="0" stroke="var(--sk-blue-band)" stroke-width="5" stroke-linecap="round"/>
      <line x1="0" y1="-34" x2="0" y2="34" stroke="var(--sk-blue-band)" stroke-width="5" stroke-linecap="round"/>
      <line x1="-24" y1="-24" x2="24" y2="24" stroke="var(--sk-pale-border)" stroke-width="3" stroke-linecap="round"/>
      <line x1="24" y1="-24" x2="-24" y2="24" stroke="var(--sk-pale-border)" stroke-width="3" stroke-linecap="round"/>
    </g>
    <circle cx="64" cy="735" r="9" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="3"/>
  </g>

  <!-- Background right paper supply stand & spool -->
  <g id="decision-handover-right-wing">
    <path d="M1834 735 H1920" stroke="var(--sk-pale-border)" stroke-width="2.5"/>
    <rect x="1808" y="842" width="96" height="8" rx="3" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="3.5"/>
    <path d="M1832 842 L1850 735 H1862 L1880 842 Z" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="3.5" stroke-linejoin="round"/>
    <rect x="1904" y="704" width="16" height="62" fill="var(--sk-pale)" stroke="var(--sk-pale-border)" stroke-width="2"/>
    <!-- Blank incoming paper ribbon behind engineer -->
    <rect x="1590" y="704" width="246" height="62" fill="var(--sk-card)" stroke="var(--sk-blue-line)" stroke-width="3"/>
    <g clip-path="url(#decision-handover-feed-tape-clip)">
      <g id="decision-handover-feed-tape-ticks"></g>
    </g>
    <!-- Supply reel drum -->
    <circle cx="1856" cy="735" r="46" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="4"/>
    <circle cx="1856" cy="735" r="36" fill="var(--sk-card)" stroke="var(--sk-blue-line)" stroke-width="2.5"/>
    <g id="decision-handover-right-spool" transform="translate(1856 735)">
      <line x1="-34" y1="0" x2="34" y2="0" stroke="var(--sk-blue-band)" stroke-width="5" stroke-linecap="round"/>
      <line x1="0" y1="-34" x2="0" y2="34" stroke="var(--sk-blue-band)" stroke-width="5" stroke-linecap="round"/>
      <line x1="-24" y1="-24" x2="24" y2="24" stroke="var(--sk-pale-border)" stroke-width="3" stroke-linecap="round"/>
      <line x1="24" y1="-24" x2="-24" y2="24" stroke="var(--sk-pale-border)" stroke-width="3" stroke-linecap="round"/>
    </g>
    <circle cx="1856" cy="735" r="9" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="3"/>
  </g>

  <!-- Workbench steel frame legs, gussets & stretcher rail -->
  <g id="decision-handover-bench-frame">
    <polygon points="366,804 406,804 366,826" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="3" stroke-linejoin="round"/>
    <polygon points="1554,804 1514,804 1554,826" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="3" stroke-linejoin="round"/>
    <rect x="366" y="822" width="1188" height="10" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="3"/>
    <rect x="342" y="802" width="24" height="42" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="3.5"/>
    <rect x="1554" y="802" width="24" height="42" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="3.5"/>
    <rect x="336" y="843" width="36" height="7" rx="3" fill="var(--sk-navy)"/>
    <rect x="1548" y="843" width="36" height="7" rx="3" fill="var(--sk-navy)"/>
    <!-- Under-bench utility conduit box -->
    <rect x="432" y="802" width="164" height="20" rx="4" fill="var(--sk-pale)" stroke="var(--sk-blue-line)" stroke-width="2.5"/>
    <line x1="490" y1="812" x2="538" y2="812" stroke="var(--sk-navy)" stroke-width="3" stroke-linecap="round"/>
    <circle cx="448" cy="812" r="2.5" fill="var(--sk-blue-mid)"/>
    <circle cx="580" cy="812" r="2.5" fill="var(--sk-blue-mid)"/>
  </g>

  <!-- Subtle transfer dashed connector guides behind tray & people (animated in Step 1) -->
  <g id="decision-handover-links" fill="none" stroke-linecap="round">
    <path id="decision-handover-link-number" d="M930 676 C840 632 640 636 556 592" stroke="var(--sk-accent)" stroke-width="3" stroke-dasharray="9 9" opacity="0"/>
    <path id="decision-handover-link-window" d="M760 676 L720 592 M1100 676 L1024 592" stroke="var(--sk-blue-line)" stroke-width="3" stroke-dasharray="8 8" opacity="0"/>
    <path id="decision-handover-link-wave" d="M930 676 C1040 634 1190 636 1276 592" stroke="var(--sk-blue-band)" stroke-width="3" stroke-dasharray="9 9" opacity="0"/>
  </g>

  <!-- Workbench tabletop & running chart recorder housing -->
  <g id="decision-handover-recorder">
    <!-- Bench tabletop slab -->
    <rect x="316" y="654" width="1288" height="14" rx="5" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="4" stroke-linejoin="round"/>
    <!-- Upper & lower bezel rails -->
    <rect x="316" y="668" width="1288" height="16" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="4" stroke-linejoin="round"/>
    <rect x="316" y="786" width="1288" height="18" rx="3" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="4" stroke-linejoin="round"/>
    <!-- White running strip paper background -->
    <rect x="350" y="684" width="1220" height="102" fill="var(--sk-card)"/>

    <!-- Clipped scrolling paper content -->
    <g clip-path="url(#decision-handover-strip-clip)">
      <g id="decision-handover-strip-grid"></g>
      <!-- Center dashed baseline -->
      <line x1="350" y1="754" x2="1570" y2="754" stroke="var(--sk-pale-border)" stroke-width="2" stroke-dasharray="10 8"/>
      <!-- Selected window background band -->
      <rect x="760" y="684" width="340" height="102" fill="var(--sk-pale)" opacity="0.82"/>
      <rect id="decision-handover-win-accent-bg" x="760" y="684" width="340" height="102" fill="var(--sk-accent-soft)" opacity="0"/>
      <!-- Live waveform trace clipped to stylus position x=1485 -->
      <g clip-path="url(#decision-handover-live-write-clip)">
        <path id="decision-handover-live-wave" d="" fill="none" stroke="var(--sk-blue-band)" stroke-width="4" stroke-linecap="round" stroke-linejoin="round"/>
        <path id="decision-handover-live-peak" d="" fill="none" stroke="var(--sk-accent)" stroke-width="4.5" stroke-linecap="round" stroke-linejoin="round"/>
      </g>
      <circle id="decision-handover-live-peak-dot" cx="1230" cy="706" r="7.5" fill="var(--sk-accent)" stroke="var(--sk-card)" stroke-width="2.5" opacity="1"/>
    </g>

    <!-- Trailing window bracket overlay on live strip (x=760..1100, exact 340px width) -->
    <g id="decision-handover-window-bracket">
      <line x1="760" y1="686" x2="760" y2="784" stroke="var(--sk-navy)" stroke-width="3" stroke-dasharray="6 5"/>
      <line x1="1100" y1="686" x2="1100" y2="784" stroke="var(--sk-navy)" stroke-width="3" stroke-dasharray="6 5"/>
      <path d="M778 688 H760 V782 H778" fill="none" stroke="var(--sk-navy)" stroke-width="4.5" stroke-linecap="round" stroke-linejoin="round"/>
      <path d="M1082 688 H1100 V782 H1082" fill="none" stroke="var(--sk-navy)" stroke-width="4.5" stroke-linecap="round" stroke-linejoin="round"/>
      <!-- Active capture border overlay (fades in when peak sits inside window) -->
      <g id="decision-handover-win-accent-rim" opacity="0">
        <path d="M778 688 H760 V782 H778" fill="none" stroke="var(--sk-accent)" stroke-width="4.5" stroke-linecap="round" stroke-linejoin="round"/>
        <path d="M1082 688 H1100 V782 H1082" fill="none" stroke="var(--sk-accent)" stroke-width="4.5" stroke-linecap="round" stroke-linejoin="round"/>
      </g>
      <!-- Top & bottom rail clamp ticks -->
      <rect x="752" y="672" width="16" height="10" rx="2" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2.5"/>
      <rect x="1092" y="672" width="16" height="10" rx="2" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2.5"/>
      <rect x="752" y="789" width="16" height="10" rx="2" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2.5"/>
      <rect x="1092" y="789" width="16" height="10" rx="2" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2.5"/>
    </g>

    <!-- Live stylus twin guide rails & sliding pen carriage at x=1485 -->
    <g id="decision-handover-stylus">
      <line x1="1481" y1="684" x2="1481" y2="786" stroke="var(--sk-pale-border)" stroke-width="2.5"/>
      <line x1="1489" y1="684" x2="1489" y2="786" stroke="var(--sk-pale-border)" stroke-width="2.5"/>
      <rect x="1473" y="666" width="24" height="18" rx="3" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="3"/>
      <rect x="1473" y="786" width="24" height="14" rx="3" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="3"/>
      <g id="decision-handover-stylus-head" transform="translate(1485 754)">
        <rect x="-12" y="-9" width="24" height="18" rx="4" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="3"/>
        <circle cx="0" cy="0" r="4.5" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2"/>
      </g>
    </g>

    <!-- Inner edge strip borders & left/right end roller housings -->
    <rect x="316" y="654" width="34" height="150" rx="4" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="4" stroke-linejoin="round"/>
    <rect x="1570" y="654" width="34" height="150" rx="4" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="4" stroke-linejoin="round"/>
    <line x1="350" y1="684" x2="1570" y2="684" stroke="var(--sk-navy)" stroke-width="3.5"/>
    <line x1="350" y1="786" x2="1570" y2="786" stroke="var(--sk-navy)" stroke-width="3.5"/>
    <!-- Left rotating guide roller -->
    <circle cx="333" cy="735" r="11" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="3"/>
    <g id="decision-handover-left-roller" transform="translate(333 735)">
      <line x1="-8" y1="0" x2="8" y2="0" stroke="var(--sk-blue-mid)" stroke-width="3" stroke-linecap="round"/>
      <line x1="0" y1="-8" x2="0" y2="8" stroke="var(--sk-blue-mid)" stroke-width="3" stroke-linecap="round"/>
    </g>
    <!-- Right rotating guide roller -->
    <circle cx="1587" cy="735" r="11" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="3"/>
    <g id="decision-handover-right-roller" transform="translate(1587 735)">
      <line x1="-8" y1="0" x2="8" y2="0" stroke="var(--sk-blue-mid)" stroke-width="3" stroke-linecap="round"/>
      <line x1="0" y1="-8" x2="0" y2="8" stroke="var(--sk-blue-mid)" stroke-width="3" stroke-linecap="round"/>
    </g>
    <!-- End cap hex bolts -->
    <circle cx="333" cy="672" r="3.5" fill="var(--sk-navy)"/>
    <circle cx="333" cy="792" r="3.5" fill="var(--sk-navy)"/>
    <circle cx="1587" cy="672" r="3.5" fill="var(--sk-navy)"/>
    <circle cx="1587" cy="792" r="3.5" fill="var(--sk-navy)"/>
    <!-- Front rail decorative bolt rivets -->
    <circle cx="515" cy="795" r="2.8" fill="var(--sk-pale-strong)"/>
    <circle cx="930" cy="795" r="2.8" fill="var(--sk-pale-strong)"/>
    <circle cx="1345" cy="795" r="2.8" fill="var(--sk-pale-strong)"/>
  </g>

  <!-- TECHNICIAN (left, facing right, 480 px tall: y=370..850) -->
  <g id="decision-handover-tech">
    <!-- Rear arm (behind torso, holds tray underside) -->
    <g id="decision-handover-tech-rear-ua">
      <rect x="-12" y="-12" width="136" height="24" rx="12" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="3.5"/>
    </g>
    <g id="decision-handover-tech-rear-fa">
      <rect x="-11" y="-11" width="118" height="22" rx="11" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="3.5"/>
      <circle cx="106" cy="0" r="10" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="3"/>
    </g>

    <!-- Back leg & shoe -->
    <path d="M210 645 L242 645 L234 832 H200 Z" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="4" stroke-linejoin="round"/>
    <path d="M188 830 H238 C246 830 250 838 250 848 H186 V838 C186 833 186 830 188 830 Z" fill="var(--sk-navy)"/>
    <line x1="186" y1="846" x2="250" y2="846" stroke="var(--sk-pale-border)" stroke-width="2.5"/>

    <!-- Front leg & shoe -->
    <path d="M236 645 L278 645 L274 832 H238 Z" fill="var(--sk-blue-deep)" stroke="var(--sk-navy)" stroke-width="4" stroke-linejoin="round"/>
    <line x1="258" y1="712" x2="256" y2="818" stroke="var(--sk-blue-line)" stroke-width="2"/>
    <path d="M234 830 H282 C294 830 302 838 302 848 H232 V838 C232 833 232 830 234 830 Z" fill="var(--sk-navy)"/>
    <line x1="232" y1="846" x2="302" y2="846" stroke="var(--sk-pale-border)" stroke-width="2.5"/>

    <!-- Upper body (lab coat) & head group -->
    <g id="decision-handover-tech-torso">
      <path d="M206 476 C220 462 262 460 278 474 L292 692 H190 L198 518 Z" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="4.5" stroke-linejoin="round"/>
      <!-- Coat shadow back panel -->
      <path d="M206 476 L220 472 L212 690 H190 L198 518 Z" fill="var(--sk-pale-strong)"/>
      <path d="M206 476 C220 462 262 460 278 474 L292 692 H190 L198 518 Z" fill="none" stroke="var(--sk-navy)" stroke-width="4.5" stroke-linejoin="round"/>
      <!-- Inner shirt collar V -->
      <polygon points="244,462 272,468 264,504" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="3" stroke-linejoin="round"/>
      <!-- Lapel seam & buttons -->
      <path d="M244 464 L264 504 L264 690" fill="none" stroke="var(--sk-navy)" stroke-width="2.5" stroke-linecap="round"/>
      <path d="M264 504 L278 476" fill="none" stroke="var(--sk-navy)" stroke-width="2.5" stroke-linecap="round"/>
      <circle cx="272" cy="542" r="3" fill="var(--sk-navy)"/>
      <circle cx="274" cy="586" r="3" fill="var(--sk-navy)"/>
      <circle cx="276" cy="630" r="3" fill="var(--sk-navy)"/>
      <!-- Chest pocket with pen -->
      <rect x="230" y="532" width="24" height="24" rx="3" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="2.2"/>
      <line x1="238" y1="521" x2="238" y2="538" stroke="var(--sk-blue-deep)" stroke-width="3.5" stroke-linecap="round"/>
      <line x1="244" y1="524" x2="244" y2="536" stroke="var(--sk-blue-line)" stroke-width="2.5" stroke-linecap="round"/>

      <!-- Head group (neck pivot 246,456) -->
      <g id="decision-handover-tech-head">
        <rect x="233" y="432" width="26" height="34" rx="6" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="3.5"/>
        <!-- Face profile facing right -->
        <path d="M218 402 C218 378 268 374 274 398 L279 412 L273 416 C274 434 264 443 248 443 C230 443 218 429 218 402 Z" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="4" stroke-linejoin="round"/>
        <!-- Hair -->
        <path d="M215 406 C210 384 226 369 250 370 C268 371 278 381 276 393 C268 385 256 385 245 388 C236 391 232 400 232 414 L221 416 Z" fill="var(--sk-navy)"/>
        <!-- Ear -->
        <path d="M225 404 C219 404 218 416 225 418" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2.5" stroke-linecap="round"/>
        <!-- Glasses & eye -->
        <circle cx="264" cy="405" r="8" fill="none" stroke="var(--sk-navy)" stroke-width="2.5"/>
        <line x1="256" y1="405" x2="229" y2="404" stroke="var(--sk-navy)" stroke-width="2.5"/>
        <circle id="decision-handover-tech-eye" cx="265" cy="406" r="2.8" fill="var(--sk-navy)"/>
        <path id="decision-handover-tech-lid" d="M261 406 H269" stroke="var(--sk-navy)" stroke-width="2.5" stroke-linecap="round" opacity="0"/>
        <path d="M258 394 Q264 391 271 394" fill="none" stroke="var(--sk-navy)" stroke-width="2.3" stroke-linecap="round"/>
        <!-- Mouth -->
        <path d="M260 426 Q266 429 271 425" fill="none" stroke="var(--sk-navy)" stroke-width="2.3" stroke-linecap="round"/>
      </g>
    </g>
  </g>

  <!-- ENGINEER (right, facing left, 480 px tall: y=370..850) -->
  <g id="decision-handover-eng">
    <!-- Rear arm (behind torso, holds tray underside) -->
    <g id="decision-handover-eng-rear-ua">
      <rect x="-124" y="-12" width="136" height="24" rx="12" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="3.5"/>
    </g>
    <g id="decision-handover-eng-rear-fa">
      <rect x="-107" y="-11" width="118" height="22" rx="11" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="3.5"/>
      <circle cx="-106" cy="0" r="10" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="3"/>
    </g>

    <!-- Back leg & shoe -->
    <path d="M1678 645 L1710 645 L1720 832 H1686 Z" fill="var(--sk-pale-border)" stroke="var(--sk-navy)" stroke-width="4" stroke-linejoin="round"/>
    <path d="M1682 830 H1732 C1734 830 1734 833 1734 838 V848 H1670 C1670 838 1674 830 1682 830 Z" fill="var(--sk-navy)"/>
    <line x1="1670" y1="846" x2="1734" y2="846" stroke="var(--sk-pale-border)" stroke-width="2.5"/>

    <!-- Front leg & shoe -->
    <path d="M1642 645 L1684 645 L1682 832 H1646 Z" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="4" stroke-linejoin="round"/>
    <line x1="1662" y1="712" x2="1664" y2="818" stroke="var(--sk-pale-border)" stroke-width="2"/>
    <path d="M1638 830 H1686 C1688 830 1688 833 1688 838 V848 H1618 C1618 838 1626 830 1638 830 Z" fill="var(--sk-navy)"/>
    <line x1="1618" y1="846" x2="1688" y2="846" stroke="var(--sk-pale-border)" stroke-width="2.5"/>

    <!-- Upper body (blue jacket + lanyard badge) & head group -->
    <g id="decision-handover-eng-torso">
      <path d="M1642 474 C1658 460 1700 462 1714 476 L1726 664 H1630 Z" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="4.5" stroke-linejoin="round"/>
      <!-- Jacket back panel tone -->
      <path d="M1700 472 L1714 476 L1726 664 H1702 Z" fill="var(--sk-blue-band)"/>
      <path d="M1642 474 C1658 460 1700 462 1714 476 L1726 664 H1630 Z" fill="none" stroke="var(--sk-navy)" stroke-width="4.5" stroke-linejoin="round"/>
      <!-- Crisp inner white shirt V & collar -->
      <polygon points="1648,468 1676,462 1656,506" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="3" stroke-linejoin="round"/>
      <line x1="1656" y1="506" x2="1648" y2="662" stroke="var(--sk-navy)" stroke-width="2.5"/>
      <!-- Lanyard & ID badge -->
      <path d="M1672 466 L1656 544" fill="none" stroke="var(--sk-pale)" stroke-width="2.5"/>
      <rect x="1646" y="542" width="20" height="26" rx="3" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2.2"/>
      <rect x="1650" y="549" width="12" height="8" rx="1" fill="var(--sk-pale-strong)"/>
      <line x1="1650" y1="562" x2="1662" y2="562" stroke="var(--sk-blue-line)" stroke-width="2"/>

      <!-- Head group (neck pivot 1674,456) -->
      <g id="decision-handover-eng-head">
        <rect x="1661" y="432" width="26" height="34" rx="6" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="3.5"/>
        <!-- Face profile facing left -->
        <path d="M1702 402 C1702 378 1652 374 1646 398 L1641 412 L1647 416 C1646 434 1656 443 1672 443 C1690 443 1702 429 1702 402 Z" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="4" stroke-linejoin="round"/>
        <!-- Hair + bun at back right -->
        <circle cx="1710" cy="408" r="14" fill="var(--sk-navy)"/>
        <path d="M1705 408 C1710 384 1694 369 1670 370 C1652 371 1642 381 1644 394 C1654 385 1666 384 1676 389 C1685 393 1689 403 1691 418 L1704 416 Z" fill="var(--sk-navy)"/>
        <!-- Ear & eye -->
        <path d="M1695 404 C1701 404 1702 416 1695 418" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2.5" stroke-linecap="round"/>
        <circle id="decision-handover-eng-eye" cx="1655" cy="406" r="2.8" fill="var(--sk-navy)"/>
        <path id="decision-handover-eng-lid" d="M1651 406 H1659" stroke="var(--sk-navy)" stroke-width="2.5" stroke-linecap="round" opacity="0"/>
        <path d="M1649 394 Q1656 391 1662 394" fill="none" stroke="var(--sk-navy)" stroke-width="2.3" stroke-linecap="round"/>
        <!-- Mouth -->
        <path d="M1649 425 Q1654 429 1660 426" fill="none" stroke="var(--sk-navy)" stroke-width="2.3" stroke-linecap="round"/>
      </g>
    </g>
  </g>

  <!-- HAND-OVER TRAY & THREE EVIDENCE ARTIFACTS -->
  <g id="decision-handover-tray-group">
    <!-- Tray back shelf lip & handles -->
    <rect x="402" y="588" width="24" height="16" rx="6" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="3.5"/>
    <rect x="1494" y="588" width="24" height="16" rx="6" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="3.5"/>
    <rect x="420" y="588" width="1080" height="12" rx="4" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="3.5"/>

    <!-- ARTIFACT 1: Card "Number" (x=444..668, width 224) -->
    <g id="decision-handover-card-number" opacity="0">
      <rect x="444" y="442" width="224" height="150" rx="12" fill="var(--sk-card)" stroke="var(--sk-blue-line)" stroke-width="4"/>
      <path d="M444 454 A12 12 0 0 1 456 442 H656 A12 12 0 0 1 668 454 V460 H444 Z" fill="var(--sk-pale)"/>
      <line x1="444" y1="460" x2="668" y2="460" stroke="var(--sk-pale-border)" stroke-width="2"/>
      <circle cx="556" cy="451" r="3.5" fill="var(--sk-card)" stroke="var(--sk-blue-line)" stroke-width="2"/>
      <!-- White plate label -->
      <rect x="456" y="468" width="200" height="44" rx="6" fill="var(--sk-card)"/>
      <text x="556" y="502" text-anchor="middle" font-family="inherit" font-weight="650" font-size="40" fill="var(--sk-navy)">Number</text>
      <!-- Visual measurement bar & peak marker (no invented digits) -->
      <rect id="decision-handover-card-peak-glow" x="536" y="518" width="40" height="50" rx="10" fill="var(--sk-accent-soft)" opacity="0.7"/>
      <line x1="474" y1="568" x2="638" y2="568" stroke="var(--sk-pale-border)" stroke-width="3" stroke-linecap="round"/>
      <line x1="490" y1="568" x2="490" y2="554" stroke="var(--sk-blue-line)" stroke-width="5" stroke-linecap="round"/>
      <line x1="514" y1="568" x2="514" y2="560" stroke="var(--sk-blue-line)" stroke-width="5" stroke-linecap="round"/>
      <line x1="538" y1="568" x2="538" y2="550" stroke="var(--sk-blue-line)" stroke-width="5" stroke-linecap="round"/>
      <line x1="556" y1="568" x2="556" y2="528" stroke="var(--sk-accent)" stroke-width="6" stroke-linecap="round"/>
      <line x1="574" y1="568" x2="574" y2="552" stroke="var(--sk-blue-line)" stroke-width="5" stroke-linecap="round"/>
      <line x1="598" y1="568" x2="598" y2="558" stroke="var(--sk-blue-line)" stroke-width="5" stroke-linecap="round"/>
      <line x1="622" y1="568" x2="622" y2="555" stroke="var(--sk-blue-line)" stroke-width="5" stroke-linecap="round"/>
      <circle id="decision-handover-card-peak-dot" cx="556" cy="526" r="8" fill="var(--sk-accent)" stroke="var(--sk-card)" stroke-width="2.5"/>
    </g>

    <!-- ARTIFACT 2: Card "Window settings" (x=692..1052, width 360) -->
    <g id="decision-handover-card-window" opacity="0">
      <rect x="692" y="442" width="360" height="150" rx="12" fill="var(--sk-card)" stroke="var(--sk-blue-line)" stroke-width="4"/>
      <path d="M692 454 A12 12 0 0 1 704 442 H1040 A12 12 0 0 1 1052 454 V460 H692 Z" fill="var(--sk-pale)"/>
      <line x1="692" y1="460" x2="1052" y2="460" stroke="var(--sk-pale-border)" stroke-width="2"/>
      <circle cx="872" cy="451" r="3.5" fill="var(--sk-card)" stroke="var(--sk-blue-line)" stroke-width="2"/>
      <!-- White plate label -->
      <rect x="702" y="468" width="340" height="44" rx="6" fill="var(--sk-card)"/>
      <text x="872" y="502" text-anchor="middle" font-family="inherit" font-weight="650" font-size="40" fill="var(--sk-navy)">Window settings</text>
      <!-- Mini bracket span & slider bars (no invented numbers) -->
      <rect x="772" y="520" width="200" height="22" rx="4" fill="var(--sk-pale-strong)"/>
      <path d="M784 520 H772 V542 H784 M960 520 H972 V542 H960" fill="none" stroke="var(--sk-navy)" stroke-width="3.5" stroke-linecap="round" stroke-linejoin="round"/>
      <line x1="794" y1="531" x2="950" y2="531" stroke="var(--sk-blue-line)" stroke-width="2.5" stroke-dasharray="6 6"/>
      <!-- Parameter slider 1 -->
      <rect x="740" y="553" width="264" height="6" rx="3" fill="var(--sk-pale-strong)"/>
      <rect x="740" y="553" width="96" height="6" rx="3" fill="var(--sk-blue-mid)"/>
      <circle id="decision-handover-win-knob1" cx="836" cy="556" r="7.5" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="3"/>
      <!-- Parameter slider 2 -->
      <rect x="740" y="572" width="264" height="6" rx="3" fill="var(--sk-pale-strong)"/>
      <rect x="740" y="572" width="168" height="6" rx="3" fill="var(--sk-blue-mid)"/>
      <circle id="decision-handover-win-knob2" cx="908" cy="575" r="7.5" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="3"/>
    </g>

    <!-- ARTIFACT 3: Strip "Original waveform" (x=1076..1476, width 400; inner waveform 340px = 1:1 match with live window!) -->
    <g id="decision-handover-card-wave" opacity="0">
      <!-- White label plate above strip cutout -->
      <rect x="1076" y="434" width="400" height="50" rx="10" fill="var(--sk-card)" stroke="var(--sk-blue-line)" stroke-width="4"/>
      <text x="1276" y="471" text-anchor="middle" font-family="inherit" font-weight="650" font-size="40" fill="var(--sk-navy)">Original waveform</text>
      <!-- Retained paper strip cutout mounted in slim frame -->
      <rect x="1076" y="490" width="400" height="102" rx="6" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="3.5"/>
      <rect x="1106" y="492" width="340" height="98" fill="var(--sk-card)"/>
      <!-- Clipped inner waveform & replay cursor -->
      <g clip-path="url(#decision-handover-saved-clip)">
        <g id="decision-handover-saved-grid"></g>
        <line x1="1106" y1="560" x2="1446" y2="560" stroke="var(--sk-pale-border)" stroke-width="2" stroke-dasharray="10 8"/>
        <path id="decision-handover-saved-wave" d="" fill="none" stroke="var(--sk-blue-band)" stroke-width="4" stroke-linecap="round" stroke-linejoin="round"/>
        <path id="decision-handover-saved-peak" d="" fill="none" stroke="var(--sk-accent)" stroke-width="4.5" stroke-linecap="round" stroke-linejoin="round"/>
        <!-- Replay progress baseline bar -->
        <rect id="decision-handover-replay-progress" x="1106" y="582" width="0" height="3.5" rx="1.5" fill="var(--sk-accent)" opacity="0"/>
        <!-- Replay cursor (retraces left to right in Step 2) -->
        <g id="decision-handover-replay-cursor" transform="translate(1106 0)" opacity="0">
          <rect x="-18" y="492" width="18" height="98" fill="var(--sk-accent-soft)" opacity="0.65"/>
          <line x1="0" y1="494" x2="0" y2="588" stroke="var(--sk-accent)" stroke-width="3.5"/>
          <polygon points="-8,492 8,492 0,504" fill="var(--sk-accent)"/>
          <circle id="decision-handover-replay-dot" cx="0" cy="560" r="7.5" fill="var(--sk-accent)" stroke="var(--sk-card)" stroke-width="2.5"/>
        </g>
      </g>
      <!-- Cutout corner binder clips & side clamp bars -->
      <line x1="1106" y1="492" x2="1106" y2="590" stroke="var(--sk-navy)" stroke-width="3"/>
      <line x1="1446" y1="492" x2="1446" y2="590" stroke="var(--sk-navy)" stroke-width="3"/>
      <rect x="1085" y="502" width="12" height="10" rx="2" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2"/>
      <rect x="1085" y="570" width="12" height="10" rx="2" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2"/>
      <rect x="1455" y="502" width="12" height="10" rx="2" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2"/>
      <rect x="1455" y="570" width="12" height="10" rx="2" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2"/>
    </g>

    <!-- Tray front lip rim (overlaps bottom 2px of artifacts so they sit firmly inside the tray) -->
    <rect x="420" y="592" width="1080" height="22" rx="6" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="4" stroke-linejoin="round"/>
    <line x1="428" y1="598" x2="1492" y2="598" stroke="var(--sk-card)" stroke-width="3" stroke-linecap="round"/>
    <circle cx="446" cy="606" r="2.8" fill="var(--sk-navy)"/>
    <circle cx="680" cy="606" r="2.8" fill="var(--sk-navy)"/>
    <circle cx="1064" cy="606" r="2.8" fill="var(--sk-navy)"/>
    <circle cx="1474" cy="606" r="2.8" fill="var(--sk-navy)"/>
  </g>

  <!-- FRONT ARMS & HANDS (drawn in front of tray handles so hands grip cleanly over rims) -->
  <g id="decision-handover-tech-front-arm">
    <g id="decision-handover-tech-ua">
      <rect x="-14" y="-14" width="140" height="28" rx="14" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="4"/>
    </g>
    <g id="decision-handover-tech-fa">
      <rect x="-12" y="-12" width="114" height="24" rx="12" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="4"/>
      <rect x="86" y="-12" width="12" height="24" rx="3" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="2.5"/>
      <path d="M96 -10 H114 C121 -10 124 -5 124 0 C124 6 120 11 113 11 H96 Z" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="3.5" stroke-linejoin="round"/>
      <line x1="112" y1="-4" x2="112" y2="9" stroke="var(--sk-navy)" stroke-width="2" stroke-linecap="round"/>
    </g>
  </g>

  <g id="decision-handover-eng-front-arm">
    <g id="decision-handover-eng-ua">
      <rect x="-126" y="-14" width="140" height="28" rx="14" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="4"/>
    </g>
    <g id="decision-handover-eng-fa">
      <rect x="-102" y="-12" width="114" height="24" rx="12" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="4"/>
      <rect x="-98" y="-12" width="12" height="24" rx="3" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2.5"/>
      <rect x="-86" y="-11" width="6" height="22" rx="1.5" fill="var(--sk-navy)"/>
      <path d="M-96 -10 H-114 C-121 -10 -124 -5 -124 0 C-124 6 -120 11 -113 11 H-96 Z" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="3.5" stroke-linejoin="round"/>
      <line x1="-112" y1="-4" x2="-112" y2="9" stroke="var(--sk-navy)" stroke-width="2" stroke-linecap="round"/>
    </g>
  </g>
</svg>
`;
