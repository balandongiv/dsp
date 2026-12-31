const ART = `
<svg id="train-frame-svg" viewBox="0 236 1920 640" width="1920" height="640" xmlns="http://www.w3.org/2000/svg" stroke-linecap="round" stroke-linejoin="round">
  <defs>
    <clipPath id="train-frame-glass-clip">
      <rect x="656" y="312" width="1080" height="430" rx="16"/>
    </clipPath>

    <g id="train-frame-clouds-tile">
      <path d="M98 518 H222 C232 518 238 510 238 501 C238 492 230 485 220 486 C217 472 203 464 188 468 C179 456 157 456 147 470 C134 468 122 476 121 489 C108 486 94 494 94 506 C94 513 96 518 98 518 Z" fill="var(--sk-card)" stroke="var(--sk-pale-border)" stroke-width="2.5"/>
      <path d="M466 502 H634 C646 502 652 493 652 483 C652 473 644 466 632 467 C626 452 609 446 594 452 C583 438 558 438 546 454 C532 449 514 455 509 470 C497 466 483 472 480 484 C470 484 462 492 462 498 C462 500 464 502 466 502 Z" fill="var(--sk-card)" stroke="var(--sk-pale-border)" stroke-width="2.5"/>
      <path d="M844 522 H960 C970 522 975 514 975 506 C975 498 968 492 959 493 C955 481 941 474 928 478 C918 467 899 469 891 481 C879 478 867 485 866 497 C855 496 841 502 841 513 C841 518 842 522 844 522 Z" fill="var(--sk-card)" stroke="var(--sk-pale-border)" stroke-width="2.5"/>
    </g>

    <g id="train-frame-farhills-tile">
      <path d="M0 588 C100 588 180 546 285 546 C390 546 470 598 580 598 C690 598 765 554 875 554 C960 554 1015 588 1080 588 V746 H0 Z" fill="var(--sk-pale-strong)" stroke="var(--sk-pale-border)" stroke-width="2.5"/>
    </g>

    <g id="train-frame-midhills-tile">
      <g>
        <line x1="128" y1="612" x2="128" y2="646" stroke="var(--sk-blue-line)" stroke-width="3.5"/>
        <path d="M102 612 C96 594 108 574 128 574 C148 574 160 594 154 612 C146 618 110 618 102 612 Z" fill="var(--sk-pale-strong)" stroke="var(--sk-blue-line)" stroke-width="2.5"/>
      </g>
      <g>
        <line x1="308" y1="598" x2="308" y2="634" stroke="var(--sk-blue-line)" stroke-width="3"/>
        <circle cx="308" cy="586" r="20" fill="var(--sk-pale-strong)" stroke="var(--sk-blue-line)" stroke-width="2.5"/>
        <circle cx="294" cy="596" r="13" fill="var(--sk-pale-strong)" stroke="var(--sk-blue-line)" stroke-width="2.5"/>
      </g>
      <g>
        <line x1="518" y1="628" x2="518" y2="656" stroke="var(--sk-blue-line)" stroke-width="3"/>
        <path d="M498 628 C494 614 504 598 518 598 C532 598 542 614 538 628 Z" fill="var(--sk-pale-strong)" stroke="var(--sk-blue-line)" stroke-width="2.5"/>
      </g>
      <g>
        <line x1="744" y1="600" x2="744" y2="636" stroke="var(--sk-blue-line)" stroke-width="3.5"/>
        <circle cx="744" cy="584" r="23" fill="var(--sk-pale-strong)" stroke="var(--sk-blue-line)" stroke-width="2.5"/>
        <circle cx="763" cy="594" r="14" fill="var(--sk-pale-strong)" stroke="var(--sk-blue-line)" stroke-width="2.5"/>
        <circle cx="727" cy="596" r="12" fill="var(--sk-pale-strong)" stroke="var(--sk-blue-line)" stroke-width="2.5"/>
      </g>
      <g>
        <line x1="948" y1="612" x2="948" y2="646" stroke="var(--sk-blue-line)" stroke-width="3"/>
        <path d="M926 612 C922 598 932 582 948 582 C964 582 974 598 970 612 Z" fill="var(--sk-pale-strong)" stroke="var(--sk-blue-line)" stroke-width="2.5"/>
      </g>
      <path d="M0 634 C95 634 150 598 245 598 C345 598 430 644 545 644 C645 644 725 604 830 604 C935 604 995 634 1080 634 V746 H0 Z" fill="var(--sk-pale-border)" stroke="var(--sk-blue-line)" stroke-width="2.5"/>
      <path d="M192 642 C192 630 206 624 218 630 C226 622 246 624 250 636 C258 636 264 642 264 650 H190 C190 646 190 644 192 642 Z" fill="var(--sk-pale-strong)" stroke="var(--sk-blue-line)" stroke-width="2"/>
      <path d="M642 652 C642 642 654 636 666 640 C674 632 692 636 696 646 C704 646 708 652 708 658 H640 Z" fill="var(--sk-pale-strong)" stroke="var(--sk-blue-line)" stroke-width="2"/>
    </g>

    <g id="train-frame-pebbles-tile">
      <ellipse cx="26" cy="712" rx="7" ry="3.5" fill="var(--sk-pale-border)"/>
      <ellipse cx="74" cy="728" rx="9" ry="4" fill="var(--sk-pale-border)"/>
      <ellipse cx="118" cy="707" rx="6" ry="3" fill="var(--sk-pale-border)"/>
      <ellipse cx="164" cy="722" rx="8" ry="3.5" fill="var(--sk-pale-border)"/>
      <ellipse cx="206" cy="732" rx="7" ry="3" fill="var(--sk-pale-border)"/>
      <ellipse cx="246" cy="714" rx="6" ry="3" fill="var(--sk-pale-border)"/>
    </g>

    <g id="train-frame-post-def">
      <ellipse cx="0" cy="720" rx="34" ry="7" fill="var(--sk-blue-band)" opacity="0.18"/>
      <rect x="-26" y="706" width="52" height="14" rx="3" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="3"/>
      <rect x="-19" y="695" width="38" height="12" rx="2" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="2.5"/>
      <circle cx="-12" cy="701" r="2.2" fill="var(--sk-pale)"/>
      <circle cx="12" cy="701" r="2.2" fill="var(--sk-pale)"/>
      <rect x="-14" y="498" width="28" height="198" rx="3" fill="var(--sk-accent)" stroke="var(--sk-navy)" stroke-width="4"/>
      <rect x="4" y="500" width="8" height="194" rx="1" fill="var(--sk-accent-soft)"/>
      <rect x="-17" y="541" width="34" height="16" rx="3" fill="var(--sk-accent-soft)" stroke="var(--sk-navy)" stroke-width="2.5"/>
      <circle cx="-9" cy="549" r="2.5" fill="var(--sk-navy)"/>
      <circle cx="9" cy="549" r="2.5" fill="var(--sk-navy)"/>
      <rect x="-17" y="629" width="34" height="16" rx="3" fill="var(--sk-accent-soft)" stroke="var(--sk-navy)" stroke-width="2.5"/>
      <circle cx="-9" cy="637" r="2.5" fill="var(--sk-navy)"/>
      <circle cx="9" cy="637" r="2.5" fill="var(--sk-navy)"/>
      <path d="M-20 494 C-20 486 -12 482 0 482 C12 482 20 486 20 494 V503 H-20 Z" fill="var(--sk-accent)" stroke="var(--sk-navy)" stroke-width="4"/>
      <line x1="-14" y1="494" x2="14" y2="494" stroke="var(--sk-accent-soft)" stroke-width="2.5"/>
    </g>
  </defs>

  <!-- Interior carriage wall -->
  <rect x="0" y="236" width="1920" height="640" fill="var(--sk-pale)"/>
  <rect x="0" y="742" width="1920" height="134" fill="var(--sk-pale-strong)"/>
  <rect x="0" y="738" width="560" height="16" fill="var(--sk-pale-strong)" stroke="var(--sk-blue-line)" stroke-width="3"/>
  <rect x="1812" y="738" width="108" height="16" fill="var(--sk-pale-strong)" stroke="var(--sk-blue-line)" stroke-width="3"/>
  <!-- Left wall recessed architectural panel seams -->
  <rect x="26" y="336" width="504" height="384" rx="14" fill="none" stroke="var(--sk-pale-border)" stroke-width="2.5"/>
  <line x1="26" y1="774" x2="530" y2="774" stroke="var(--sk-pale-border)" stroke-width="2"/>
  <rect x="1836" y="336" width="76" height="384" rx="12" fill="none" stroke="var(--sk-pale-border)" stroke-width="2.5"/>

  <!-- Exterior view clipped strictly to window pane glass opening -->
  <rect x="656" y="312" width="1080" height="430" rx="16" fill="var(--sk-pale)"/>
  <g clip-path="url(#train-frame-glass-clip)">
    <g id="train-frame-exterior-bob">
      <g id="train-frame-clouds">
        <use href="#train-frame-clouds-tile" x="656" y="0"/>
        <use href="#train-frame-clouds-tile" x="1736" y="0"/>
      </g>
      <g id="train-frame-farhills">
        <use href="#train-frame-farhills-tile" x="656" y="0"/>
        <use href="#train-frame-farhills-tile" x="1736" y="0"/>
      </g>
      <g id="train-frame-midhills">
        <use href="#train-frame-midhills-tile" x="656" y="0"/>
        <use href="#train-frame-midhills-tile" x="1736" y="0"/>
      </g>

      <!-- Trackside grass verge and gravel ballast -->
      <rect x="640" y="666" width="1112" height="30" fill="var(--sk-pale-strong)"/>
      <line x1="640" y1="666" x2="1752" y2="666" stroke="var(--sk-blue-line)" stroke-width="2.5"/>
      <rect x="640" y="696" width="1112" height="58" fill="var(--sk-pale)"/>
      <line x1="640" y1="696" x2="1752" y2="696" stroke="var(--sk-blue-line)" stroke-width="3"/>

      <g id="train-frame-sleepers"></g>
      <g id="train-frame-pebbles"></g>

      <!-- Continuous connecting amber line joining the posts -->
      <line x1="640" y1="637" x2="1752" y2="637" stroke="var(--sk-accent)" stroke-width="4"/>
      <line x1="640" y1="549" x2="1752" y2="549" stroke="var(--sk-navy)" stroke-width="9"/>
      <line x1="640" y1="549" x2="1752" y2="549" stroke="var(--sk-accent)" stroke-width="5"/>

      <!-- Hero amber line of evenly spaced posts (populated in setup) -->
      <g id="train-frame-posts"></g>
    </g>
  </g>

  <!-- Window wall recess & outer blue carriage window casing -->
  <rect x="560" y="268" width="1252" height="492" rx="18" fill="none" stroke="var(--sk-blue-line)" stroke-width="3"/>
  <path d="M560 286 C560 276 568 268 578 268 H1794 C1804 268 1812 276 1812 286 V760 H560 Z M672 312 C663 312 656 319 656 328 V726 C656 735 663 742 672 742 H1720 C1729 742 1736 735 1736 726 V328 C1736 319 1729 312 1720 312 Z" fill="var(--sk-pale-strong)" fill-rule="evenodd" stroke="var(--sk-navy)" stroke-width="4.5"/>

  <!-- Continuous Blue Train Pane Sash (hero blue frame) -->
  <path d="M636 312 C636 300 645 292 656 292 H1736 C1747 292 1756 300 1756 312 V742 C1756 753 1747 762 1736 762 H656 C645 762 636 753 636 742 Z M672 312 C663 312 656 319 656 328 V726 C656 735 663 742 672 742 H1720 C1729 742 1736 735 1736 726 V328 C1736 319 1729 312 1720 312 Z" fill="var(--sk-blue-mid)" fill-rule="evenodd" stroke="var(--sk-navy)" stroke-width="4.5"/>
  <rect x="646" y="302" width="1100" height="450" rx="18" fill="none" stroke="var(--sk-pale-strong)" stroke-width="2"/>
  <rect x="656" y="312" width="1080" height="430" rx="16" fill="none" stroke="var(--sk-navy)" stroke-width="4"/>

  <!-- Window corner bolts -->
  <circle cx="646" cy="302" r="3" fill="var(--sk-navy)"/>
  <circle cx="1746" cy="302" r="3" fill="var(--sk-navy)"/>
  <circle cx="646" cy="752" r="3" fill="var(--sk-navy)"/>
  <circle cx="1746" cy="752" r="3" fill="var(--sk-navy)"/>

  <!-- Window sill and lower apron fascia -->
  <rect x="596" y="846" width="38" height="20" rx="6" fill="var(--sk-blue-deep)" stroke="var(--sk-navy)" stroke-width="3.5"/>
  <rect x="1738" y="846" width="38" height="20" rx="6" fill="var(--sk-blue-deep)" stroke="var(--sk-navy)" stroke-width="3.5"/>
  <rect x="564" y="786" width="1244" height="68" rx="10" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="4.5"/>
  <line x1="584" y1="800" x2="1788" y2="800" stroke="var(--sk-blue-mid)" stroke-width="2.5"/>
  <circle cx="590" cy="822" r="5" fill="var(--sk-pale-border)" stroke="var(--sk-navy)" stroke-width="2.5"/>
  <circle cx="1782" cy="822" r="5" fill="var(--sk-pale-border)" stroke="var(--sk-navy)" stroke-width="2.5"/>
  <rect x="554" y="758" width="1264" height="30" rx="10" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="4.5"/>
  <line x1="572" y1="768" x2="1800" y2="768" stroke="var(--sk-pale-strong)" stroke-width="2.5"/>

  <!-- Curtain rod, brackets & rings -->
  <rect x="550" y="254" width="14" height="26" rx="4" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="3"/>
  <rect x="1808" y="254" width="14" height="26" rx="4" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="3"/>
  <rect x="536" y="260" width="1300" height="12" rx="6" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="3.5"/>
  <circle cx="534" cy="266" r="10" fill="var(--sk-blue-deep)" stroke="var(--sk-navy)" stroke-width="3.5"/>
  <circle cx="1838" cy="266" r="10" fill="var(--sk-blue-deep)" stroke="var(--sk-navy)" stroke-width="3.5"/>

  <!-- Left curtain -->
  <g>
    <g id="train-frame-curtain-left-hem">
      <path d="M544 516 H610 C618 592 630 676 632 758 H540 C539 676 541 592 544 516 Z" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="4"/>
      <path d="M562 520 C562 596 560 676 558 756 M584 520 C588 596 594 676 596 756 M601 520 C607 596 615 676 616 756" fill="none" stroke="var(--sk-blue-deep)" stroke-width="3"/>
    </g>
    <path d="M540 272 H634 C633 356 626 436 610 516 H544 C541 436 539 356 540 272 Z" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="4"/>
    <path d="M560 274 C559 358 559 436 562 514 M584 274 C584 358 584 436 584 514 M610 274 C608 358 604 436 600 514" fill="none" stroke="var(--sk-blue-deep)" stroke-width="3"/>
    <!-- Rings -->
    <rect x="546" y="256" width="10" height="22" rx="5" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2.5"/>
    <rect x="572" y="256" width="10" height="22" rx="5" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2.5"/>
    <rect x="598" y="256" width="10" height="22" rx="5" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2.5"/>
    <rect x="620" y="256" width="10" height="22" rx="5" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2.5"/>
    <!-- Tie-back band & swaying tassel -->
    <rect x="536" y="505" width="80" height="18" rx="8" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="3.5"/>
    <g id="train-frame-tassel-left" transform="translate(611 522)">
      <line x1="0" y1="0" x2="0" y2="20" stroke="var(--sk-navy)" stroke-width="3"/>
      <circle cx="0" cy="24" r="7" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="3"/>
      <path d="M-9 44 L-6 28 H6 L9 44 Z" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="2.5"/>
    </g>
  </g>

  <!-- Right curtain -->
  <g>
    <g id="train-frame-curtain-right-hem">
      <path d="M1778 516 H1844 C1847 592 1848 676 1846 758 H1758 C1760 676 1770 592 1778 516 Z" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="4"/>
      <path d="M1790 520 C1783 596 1775 676 1774 756 M1808 520 C1804 596 1798 676 1796 756 M1826 520 C1826 596 1828 676 1830 756" fill="none" stroke="var(--sk-blue-deep)" stroke-width="3"/>
    </g>
    <path d="M1758 272 H1848 C1849 356 1847 436 1844 516 H1778 C1766 436 1759 356 1758 272 Z" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="4"/>
    <path d="M1780 274 C1782 358 1786 436 1790 514 M1806 274 C1806 358 1806 436 1808 514 M1828 274 C1829 358 1828 436 1826 514" fill="none" stroke="var(--sk-blue-deep)" stroke-width="3"/>
    <!-- Rings -->
    <rect x="1760" y="256" width="10" height="22" rx="5" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2.5"/>
    <rect x="1784" y="256" width="10" height="22" rx="5" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2.5"/>
    <rect x="1810" y="256" width="10" height="22" rx="5" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2.5"/>
    <rect x="1834" y="256" width="10" height="22" rx="5" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2.5"/>
    <!-- Tie-back band & swaying tassel -->
    <rect x="1772" y="505" width="78" height="18" rx="8" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="3.5"/>
    <g id="train-frame-tassel-right" transform="translate(1777 522)">
      <line x1="0" y1="0" x2="0" y2="20" stroke="var(--sk-navy)" stroke-width="3"/>
      <circle cx="0" cy="24" r="7" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="3"/>
      <path d="M-9 44 L-6 28 H6 L9 44 Z" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="2.5"/>
    </g>
  </g>

  <!-- Overhead Luggage Rack (Left wall) -->
  <g>
    <!-- Suitcase resting cleanly at far left corner -->
    <rect x="6" y="238" width="84" height="40" rx="8" fill="var(--sk-blue-deep)" stroke="var(--sk-navy)" stroke-width="3.5"/>
    <rect x="24" y="238" width="10" height="40" fill="var(--sk-blue-line)" stroke="var(--sk-navy)" stroke-width="2"/>
    <rect x="62" y="238" width="10" height="40" fill="var(--sk-blue-line)" stroke="var(--sk-navy)" stroke-width="2"/>
    <!-- Brackets & bolted wall plates -->
    <rect x="44" y="266" width="24" height="58" rx="5" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="3.5"/>
    <circle cx="56" cy="280" r="3.5" fill="var(--sk-pale)"/>
    <circle cx="56" cy="312" r="3.5" fill="var(--sk-pale)"/>
    <rect x="492" y="266" width="24" height="58" rx="5" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="3.5"/>
    <circle cx="504" cy="280" r="3.5" fill="var(--sk-pale)"/>
    <circle cx="504" cy="312" r="3.5" fill="var(--sk-pale)"/>
    <!-- Support ribs -->
    <path d="M56 300 Q72 288 84 274 M504 300 Q488 288 476 274" fill="none" stroke="var(--sk-navy)" stroke-width="3.5"/>
    <!-- Horizontal rack slats & rail -->
    <rect x="16" y="274" width="520" height="28" rx="6" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="3.5"/>
    <line x1="20" y1="286" x2="532" y2="286" stroke="var(--sk-blue-line)" stroke-width="2.5"/>
    <line x1="88" y1="276" x2="88" y2="300" stroke="var(--sk-blue-line)" stroke-width="2"/>
    <line x1="128" y1="276" x2="128" y2="300" stroke="var(--sk-blue-line)" stroke-width="2"/>
    <line x1="168" y1="276" x2="168" y2="300" stroke="var(--sk-blue-line)" stroke-width="2"/>
    <line x1="208" y1="276" x2="208" y2="300" stroke="var(--sk-blue-line)" stroke-width="2"/>
    <line x1="248" y1="276" x2="248" y2="300" stroke="var(--sk-blue-line)" stroke-width="2"/>
    <line x1="288" y1="276" x2="288" y2="300" stroke="var(--sk-blue-line)" stroke-width="2"/>
    <line x1="328" y1="276" x2="328" y2="300" stroke="var(--sk-blue-line)" stroke-width="2"/>
    <line x1="368" y1="276" x2="368" y2="300" stroke="var(--sk-blue-line)" stroke-width="2"/>
    <line x1="408" y1="276" x2="408" y2="300" stroke="var(--sk-blue-line)" stroke-width="2"/>
    <line x1="448" y1="276" x2="448" y2="300" stroke="var(--sk-blue-line)" stroke-width="2"/>
    <rect x="16" y="268" width="520" height="10" rx="5" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="3.5"/>
  </g>

  <!-- Right rack continuation & swinging passenger grab strap -->
  <g>
    <rect x="1834" y="274" width="86" height="28" rx="6" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="3.5"/>
    <rect x="1834" y="268" width="86" height="10" rx="5" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="3.5"/>
    <rect x="1858" y="294" width="16" height="14" rx="4" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="3"/>
    <g id="train-frame-strap" transform="translate(1866 306)">
      <rect x="-5" y="0" width="10" height="54" rx="4" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="3"/>
      <rect x="-8" y="48" width="16" height="10" rx="3" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="2.5"/>
      <path d="M-20 82 C-20 66 -12 58 0 58 C12 58 20 66 20 82 C20 98 14 106 0 106 C-14 106 -20 98 -20 82 Z" fill="none" stroke="var(--sk-navy)" stroke-width="11"/>
      <path d="M-20 82 C-20 66 -12 58 0 58 C12 58 20 66 20 82 C20 98 14 106 0 106 C-14 106 -20 98 -20 82 Z" fill="none" stroke="var(--sk-blue-line)" stroke-width="5"/>
    </g>
  </g>

  <!-- SVG Allowed Label: Passing posts (white plate + downward pointer) -->
  <g>
    <line x1="1552" y1="400" x2="1552" y2="462" stroke="var(--sk-navy)" stroke-width="3"/>
    <path d="M1543 453 L1552 465 L1561 453" fill="none" stroke="var(--sk-navy)" stroke-width="3"/>
    <rect x="1400" y="342" width="304" height="58" rx="12" fill="var(--sk-card)" stroke="var(--sk-pale-border)" stroke-width="2.5"/>
    <text x="1552" y="384" text-anchor="middle" font-family="inherit" font-size="38" font-weight="650" fill="var(--sk-navy)">Passing posts</text>
  </g>

  <!-- SVG Allowed Label: Train pane (white plate on blue window sill fascia + upward pointer) -->
  <g>
    <line x1="1196" y1="794" x2="1196" y2="774" stroke="var(--sk-card)" stroke-width="3.5"/>
    <path d="M1187 781 L1196 771 L1205 781" fill="none" stroke="var(--sk-card)" stroke-width="3.5"/>
    <rect x="1072" y="794" width="248" height="54" rx="12" fill="var(--sk-card)" stroke="var(--sk-pale-border)" stroke-width="2.5"/>
    <text x="1196" y="834" text-anchor="middle" font-family="inherit" font-size="38" font-weight="650" fill="var(--sk-navy)">Train pane</text>
  </g>

  <!-- Train seat back behind passenger -->
  <path d="M466 876 V792 C466 764 484 748 514 748 H542 C558 748 570 760 570 778 V876 Z" fill="var(--sk-blue-deep)" stroke="var(--sk-navy)" stroke-width="4.5"/>
  <path d="M482 778 C494 764 522 762 544 766" fill="none" stroke="var(--sk-blue-line)" stroke-width="2.5"/>

  <!-- Passenger at left counting with finger -->
  <g id="train-frame-passenger">
    <!-- Torso & shoulders -->
    <path d="M512 876 C512 818 536 772 574 762 H624 C654 768 674 798 680 876 Z" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="4.5"/>
    <path d="M542 876 C546 828 558 794 584 770" fill="none" stroke="var(--sk-blue-band)" stroke-width="3.5"/>
    <!-- Coat lapel / collar -->
    <path d="M570 762 L598 792 L624 762 Z" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="3"/>
    <path d="M598 792 V876" fill="none" stroke="var(--sk-navy)" stroke-width="3"/>

    <!-- Head (3/4 right profile facing pane) -->
    <g id="train-frame-head" transform="translate(594 756)">
      <rect x="-14" y="-22" width="28" height="28" rx="8" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="3.5"/>
      <!-- Face & skull -->
      <path d="M-36 -56 C-36 -88 -12 -108 14 -108 C36 -108 46 -88 46 -68 L53 -52 C55 -48 53 -44 47 -44 L45 -32 C44 -18 32 -12 18 -14 C-10 -14 -36 -28 -36 -56 Z" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="4"/>
      <!-- Sculpted hair cap -->
      <path d="M-38 -52 C-42 -84 -24 -110 10 -110 C32 -110 47 -95 48 -78 C36 -82 26 -76 18 -64 C10 -70 0 -68 -4 -58 C-14 -58 -24 -52 -28 -36 C-34 -40 -37 -45 -38 -52 Z" fill="var(--sk-navy)"/>
      <!-- Ear -->
      <circle cx="-12" cy="-50" r="8" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2.5"/>
      <path d="M-13 -54 C-10 -53 -9 -48 -13 -46" fill="none" stroke="var(--sk-navy)" stroke-width="2"/>
      <!-- Attentive eye & brow looking right -->
      <circle cx="32" cy="-58" r="3.4" fill="var(--sk-navy)"/>
      <path d="M24 -67 Q32 -71 39 -67" fill="none" stroke="var(--sk-navy)" stroke-width="2.5"/>
      <!-- Calm mouth -->
      <path d="M36 -30 Q42 -28 45 -30" fill="none" stroke="var(--sk-navy)" stroke-width="2.2"/>
    </g>

    <!-- Right arm & counting hand pointing toward passing amber posts -->
    <g id="train-frame-arm" transform="translate(638 796)">
      <!-- Sleeve (upper arm + bent forearm) -->
      <path d="M-16 -10 C-6 -20 14 -20 26 -14 L60 -20 L108 -58 C116 -64 126 -58 124 -48 L74 2 C64 12 52 14 40 12 L0 18 C-14 18 -24 2 -16 -10 Z" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="4.5"/>
      <path d="M20 -4 L48 0" fill="none" stroke="var(--sk-blue-band)" stroke-width="3"/>
      <!-- Cuff -->
      <path d="M100 -54 L118 -38 L128 -47 L110 -63 Z" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="3"/>
      <!-- Hand with curled fingers & extended index finger -->
      <path d="M114 -59 L126 -70 C130 -74 137 -71 135 -64 L154 -80 C159 -84 165 -78 160 -73 L139 -54 C143 -51 143 -45 138 -42 C139 -38 136 -34 131 -35 L122 -37 L110 -46 Z" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="3.2"/>
    </g>
  </g>
</svg>
`;
