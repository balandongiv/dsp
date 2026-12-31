JavaScript
FILE: scene.svg.js
const ART = `<svg id="stamp-on-stack-svg" viewBox="0 236 1920 628" width="1920" height="628" xmlns="http://www.w3.org/2000/svg">
  <defs>
    <clipPath id="stamp-on-stack-clip-stack">
      <rect x="764" y="482" width="342" height="192" rx="4"/>
    </clipPath>
    <clipPath id="stamp-on-stack-clip-drawer">
      <rect x="774" y="702" width="322" height="128" rx="6"/>
    </clipPath>
    <clipPath id="stamp-on-stack-clip-frame">
      <rect x="1492" y="512" width="236" height="176" rx="4"/>
    </clipPath>
    <clipPath id="stamp-on-stack-clip-bottle-lg">
      <rect x="130" y="654" width="52" height="60" rx="5"/>
    </clipPath>
    <clipPath id="stamp-on-stack-clip-bottle-sm">
      <rect x="200" y="672" width="40" height="42" rx="4"/>
    </clipPath>

    <g id="stamp-on-stack-bolt">
      <circle r="4.5" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="1.8"/>
      <line x1="-2.5" y1="-1.5" x2="2.5" y2="1.5" stroke="var(--sk-navy)" stroke-width="1.6" stroke-linecap="round"/>
    </g>

    <g id="stamp-on-stack-round-stamp">
      <circle r="27" fill="none" stroke="var(--sk-accent)" stroke-width="4.5"/>
      <circle r="19" fill="none" stroke="var(--sk-accent)" stroke-width="2.2"/>
      <line x1="-23" y1="0" x2="-15" y2="0" stroke="var(--sk-accent)" stroke-width="2.2" stroke-linecap="round"/>
      <line x1="15" y1="0" x2="23" y2="0" stroke="var(--sk-accent)" stroke-width="2.2" stroke-linecap="round"/>
      <line x1="0" y1="-23" x2="0" y2="-15" stroke="var(--sk-accent)" stroke-width="2.2" stroke-linecap="round"/>
      <line x1="0" y1="15" x2="0" y2="23" stroke="var(--sk-accent)" stroke-width="2.2" stroke-linecap="round"/>
      <line x1="-16" y1="-16" x2="-11" y2="-11" stroke="var(--sk-accent)" stroke-width="2.2" stroke-linecap="round"/>
      <line x1="11" y1="-11" x2="16" y2="-16" stroke="var(--sk-accent)" stroke-width="2.2" stroke-linecap="round"/>
      <line x1="-16" y1="16" x2="-11" y2="11" stroke="var(--sk-accent)" stroke-width="2.2" stroke-linecap="round"/>
      <line x1="11" y1="11" x2="16" y2="16" stroke="var(--sk-accent)" stroke-width="2.2" stroke-linecap="round"/>
      <rect x="-25" y="-5" width="50" height="10" rx="2" fill="var(--sk-accent)"/>
      <line x1="-16" y1="0" x2="16" y2="0" stroke="var(--sk-accent-soft)" stroke-width="2.4" stroke-linecap="round"/>
    </g>

    <g id="stamp-on-stack-light-face">
      <rect x="-61" y="-90" width="122" height="90" rx="5" fill="var(--sk-card)" stroke="var(--sk-blue-line)" stroke-width="3" stroke-linejoin="round"/>
      <line x1="-44" y1="-72" x2="44" y2="-72" stroke="var(--sk-pale-border)" stroke-width="3.2" stroke-linecap="round"/>
      <line x1="-44" y1="-57" x2="36" y2="-57" stroke="var(--sk-pale-border)" stroke-width="2.6" stroke-linecap="round"/>
      <line x1="-44" y1="-44" x2="42" y2="-44" stroke="var(--sk-pale-border)" stroke-width="2.6" stroke-linecap="round"/>
      <line x1="-44" y1="-31" x2="28" y2="-31" stroke="var(--sk-pale-border)" stroke-width="2.6" stroke-linecap="round"/>
      <line x1="-44" y1="-18" x2="40" y2="-18" stroke="var(--sk-pale-border)" stroke-width="2.6" stroke-linecap="round"/>
    </g>

    <g id="stamp-on-stack-dark-face">
      <rect x="-61" y="-90" width="122" height="90" rx="5" fill="var(--sk-blue-deep)" stroke="var(--sk-navy)" stroke-width="3.5" stroke-linejoin="round"/>
      <rect x="-54" y="-83" width="108" height="76" rx="2" fill="none" stroke="var(--sk-blue-band)" stroke-width="2"/>
      <line x1="-44" y1="-71" x2="44" y2="-71" stroke="var(--sk-pale-border)" stroke-width="2.5" stroke-linecap="round" opacity="0.55"/>
      <line x1="-44" y1="-58" x2="40" y2="-58" stroke="var(--sk-pale-border)" stroke-width="2.2" stroke-linecap="round" opacity="0.45"/>
      <line x1="-44" y1="-28" x2="42" y2="-28" stroke="var(--sk-pale-border)" stroke-width="2.2" stroke-linecap="round" opacity="0.45"/>
      <line x1="-44" y1="-15" x2="32" y2="-15" stroke="var(--sk-pale-border)" stroke-width="2.2" stroke-linecap="round" opacity="0.45"/>
      <use href="#stamp-on-stack-round-stamp" transform="translate(0 -45) scale(1.02)"/>
    </g>
  </defs>

  <g id="stamp-on-stack-room-wall">
    <rect x="0" y="602" width="1920" height="214" fill="var(--sk-pale)"/>
    <line x1="0" y1="602" x2="1920" y2="602" stroke="var(--sk-pale-border)" stroke-width="3"/>
    <line x1="0" y1="609" x2="1920" y2="609" stroke="var(--sk-pale-border)" stroke-width="1.8" opacity="0.7"/>
    <line x1="240" y1="609" x2="240" y2="816" stroke="var(--sk-pale-border)" stroke-width="1.8" opacity="0.45"/>
    <line x1="560" y1="609" x2="560" y2="816" stroke="var(--sk-pale-border)" stroke-width="1.8" opacity="0.45"/>
    <line x1="880" y1="609" x2="880" y2="816" stroke="var(--sk-pale-border)" stroke-width="1.8" opacity="0.45"/>
    <line x1="1200" y1="609" x2="1200" y2="816" stroke="var(--sk-pale-border)" stroke-width="1.8" opacity="0.45"/>
    <line x1="1520" y1="609" x2="1520" y2="816" stroke="var(--sk-pale-border)" stroke-width="1.8" opacity="0.45"/>
    <line x1="1840" y1="609" x2="1840" y2="816" stroke="var(--sk-pale-border)" stroke-width="1.8" opacity="0.45"/>
    <rect x="0" y="816" width="1920" height="28" fill="var(--sk-pale-strong)"/>
    <line x1="0" y1="816" x2="1920" y2="816" stroke="var(--sk-blue-line)" stroke-width="2.5"/>
    <rect x="0" y="844" width="1920" height="20" fill="var(--sk-pale-strong)"/>
    <line x1="0" y1="844" x2="1920" y2="844" stroke="var(--sk-blue-line)" stroke-width="3.5"/>
  </g>

  <g id="stamp-on-stack-room-edges">
    <rect x="0" y="556" width="76" height="288" fill="var(--sk-pale-strong)" stroke="var(--sk-blue-line)" stroke-width="3" stroke-linejoin="round"/>
    <line x1="0" y1="636" x2="76" y2="636" stroke="var(--sk-blue-line)" stroke-width="3"/>
    <line x1="0" y1="734" x2="76" y2="734" stroke="var(--sk-blue-line)" stroke-width="3"/>
    <rect x="0" y="608" width="58" height="28" rx="3" fill="var(--sk-card)" stroke="var(--sk-blue-line)" stroke-width="2.5"/>
    <line x1="0" y1="622" x2="54" y2="622" stroke="var(--sk-pale-border)" stroke-width="2"/>
    <rect x="0" y="698" width="64" height="36" rx="3" fill="var(--sk-pale)" stroke="var(--sk-blue-line)" stroke-width="2.5"/>
    <rect x="0" y="698" width="46" height="12" fill="var(--sk-blue-mid)"/>
    <line x1="0" y1="720" x2="60" y2="720" stroke="var(--sk-pale-border)" stroke-width="2"/>
    <rect x="1840" y="726" width="44" height="58" rx="6" fill="var(--sk-card)" stroke="var(--sk-blue-line)" stroke-width="2.5"/>
    <circle cx="1862" cy="744" r="8" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="2"/>
    <circle cx="1858" cy="744" r="1.8" fill="var(--sk-navy)"/>
    <circle cx="1866" cy="744" r="1.8" fill="var(--sk-navy)"/>
    <circle cx="1862" cy="768" r="8" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="2"/>
    <rect x="1854" y="762" width="16" height="12" rx="3" fill="var(--sk-blue-deep)" stroke="var(--sk-navy)" stroke-width="2"/>
    <path d="M1862 774 C1862 818 1824 832 1784 832 L1748 832" fill="none" stroke="var(--sk-navy)" stroke-width="3.5" stroke-linecap="round"/>
  </g>

  <g id="stamp-on-stack-shadows">
    <ellipse cx="412" cy="847" rx="328" ry="8" fill="var(--sk-pale-border)" opacity="0.5"/>
    <ellipse cx="935" cy="847" rx="224" ry="8" fill="var(--sk-pale-border)" opacity="0.55"/>
    <ellipse cx="1610" cy="847" rx="168" ry="8" fill="var(--sk-pale-border)" opacity="0.5"/>
  </g>

  <g id="stamp-on-stack-bench-frame">
    <rect x="128" y="742" width="24" height="94" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="4" stroke-linejoin="round"/>
    <rect x="120" y="834" width="40" height="10" rx="3" fill="var(--sk-blue-deep)" stroke="var(--sk-navy)" stroke-width="3"/>
    <rect x="670" y="742" width="24" height="94" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="4" stroke-linejoin="round"/>
    <rect x="662" y="834" width="40" height="10" rx="3" fill="var(--sk-blue-deep)" stroke="var(--sk-navy)" stroke-width="3"/>
    <polygon points="152,742 180,742 152,770" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="2.5" stroke-linejoin="round"/>
    <polygon points="670,742 642,742 670,770" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="2.5" stroke-linejoin="round"/>
    <rect x="152" y="798" width="518" height="14" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="3.5" stroke-linejoin="round"/>
    <rect x="152" y="742" width="518" height="16" fill="var(--sk-blue-deep)" opacity="0.18"/>
    <rect x="96" y="720" width="630" height="22" rx="5" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="4.5" stroke-linejoin="round"/>
    <rect x="98" y="732" width="626" height="8" rx="2" fill="var(--sk-pale-strong)"/>
    <line x1="100" y1="731" x2="722" y2="731" stroke="var(--sk-blue-line)" stroke-width="2.2"/>
    <use href="#stamp-on-stack-bolt" x="140" y="756"/>
    <use href="#stamp-on-stack-bolt" x="140" y="805"/>
    <use href="#stamp-on-stack-bolt" x="682" y="756"/>
    <use href="#stamp-on-stack-bolt" x="682" y="805"/>
  </g>

  <g id="stamp-on-stack-bench-storage">
    <rect x="184" y="766" width="128" height="32" rx="3" fill="var(--sk-card)" stroke="var(--sk-blue-line)" stroke-width="3"/>
    <rect x="228" y="766" width="40" height="32" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="2.2"/>
    <line x1="190" y1="777" x2="224" y2="777" stroke="var(--sk-pale-border)" stroke-width="2"/>
    <line x1="190" y1="787" x2="224" y2="787" stroke="var(--sk-pale-border)" stroke-width="2"/>
    <line x1="272" y1="777" x2="306" y2="777" stroke="var(--sk-pale-border)" stroke-width="2"/>
    <line x1="272" y1="787" x2="306" y2="787" stroke="var(--sk-pale-border)" stroke-width="2"/>
    <rect x="330" y="768" width="122" height="30" rx="3" fill="var(--sk-card)" stroke="var(--sk-blue-line)" stroke-width="3"/>
    <rect x="372" y="768" width="38" height="30" fill="var(--sk-pale-strong)" stroke="var(--sk-blue-line)" stroke-width="2.2"/>
    <line x1="336" y1="779" x2="368" y2="779" stroke="var(--sk-pale-border)" stroke-width="2"/>
    <line x1="414" y1="779" x2="446" y2="779" stroke="var(--sk-pale-border)" stroke-width="2"/>
    <rect x="498" y="758" width="132" height="40" rx="4" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="3"/>
    <rect x="494" y="752" width="140" height="10" rx="3" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="2.8"/>
    <rect x="546" y="772" width="36" height="10" rx="5" fill="var(--sk-blue-deep)" stroke="var(--sk-navy)" stroke-width="2"/>
  </g>

  <g id="stamp-on-stack-ink-bottles">
    <path d="M138 646 L174 646 L184 658 L184 712 Q184 720 176 720 L136 720 Q128 720 128 712 L128 658 Z" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="4" stroke-linejoin="round"/>
    <g clip-path="url(#stamp-on-stack-clip-bottle-lg)">
      <path id="stamp-on-stack-ink-lg" d="M124 678 Q140 675 156 678 T188 678 V726 H124 Z" fill="var(--sk-blue-deep)"/>
    </g>
    <rect x="134" y="684" width="44" height="24" rx="2" fill="var(--sk-pale)" stroke="var(--sk-blue-line)" stroke-width="2"/>
    <line x1="141" y1="692" x2="171" y2="692" stroke="var(--sk-navy)" stroke-width="2.5" stroke-linecap="round"/>
    <line x1="145" y1="700" x2="167" y2="700" stroke="var(--sk-blue-line)" stroke-width="2" stroke-linecap="round"/>
    <line x1="136" y1="660" x2="136" y2="680" stroke="var(--sk-pale-strong)" stroke-width="3.5" stroke-linecap="round"/>
    <rect x="142" y="638" width="28" height="10" rx="2" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="3"/>
    <rect x="139" y="626" width="34" height="14" rx="3" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="3.2"/>
    <line x1="146" y1="628" x2="146" y2="638" stroke="var(--sk-navy)" stroke-width="1.8"/>
    <line x1="156" y1="628" x2="156" y2="638" stroke="var(--sk-navy)" stroke-width="1.8"/>
    <line x1="166" y1="628" x2="166" y2="638" stroke="var(--sk-navy)" stroke-width="1.8"/>

    <path d="M206 664 L234 664 L242 674 L242 712 Q242 720 234 720 L206 720 Q198 720 198 712 L198 674 Z" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="3.8" stroke-linejoin="round"/>
    <g clip-path="url(#stamp-on-stack-clip-bottle-sm)">
      <path id="stamp-on-stack-ink-sm" d="M196 688 Q208 686 220 688 T244 688 V726 H196 Z" fill="var(--sk-blue-mid)"/>
    </g>
    <rect x="204" y="692" width="32" height="19" rx="2" fill="var(--sk-pale)" stroke="var(--sk-blue-line)" stroke-width="1.8"/>
    <circle cx="220" cy="701.5" r="4.5" fill="var(--sk-accent)"/>
    <rect x="210" y="657" width="20" height="8" rx="2" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="2.6"/>
    <rect x="207" y="646" width="26" height="12" rx="3" fill="var(--sk-blue-deep)" stroke="var(--sk-navy)" stroke-width="3"/>
    <line x1="214" y1="648" x2="214" y2="656" stroke="var(--sk-blue-line)" stroke-width="1.8"/>
    <line x1="220" y1="648" x2="220" y2="656" stroke="var(--sk-blue-line)" stroke-width="1.8"/>
    <line x1="226" y1="648" x2="226" y2="656" stroke="var(--sk-blue-line)" stroke-width="1.8"/>
  </g>

  <g id="stamp-on-stack-stamp-pad">
    <path d="M276 696 L252 638 Q250 632 256 629 L264 626 Q268 625 270 630 L292 688 Z" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="3.5" stroke-linejoin="round"/>
    <rect x="274" y="695" width="118" height="25" rx="4" fill="var(--sk-blue-deep)" stroke="var(--sk-navy)" stroke-width="3.8" stroke-linejoin="round"/>
    <rect x="278" y="699" width="110" height="10" rx="2" fill="var(--sk-blue-band)"/>
    <rect x="319" y="707" width="28" height="7" rx="3" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="2"/>
    <circle cx="277" cy="696" r="4.5" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="2"/>
    <rect x="284" y="687" width="98" height="9" rx="3" fill="var(--sk-accent-soft)" stroke="var(--sk-accent)" stroke-width="2.5"/>
    <line x1="288" y1="691" x2="378" y2="691" stroke="var(--sk-accent)" stroke-width="2.2" stroke-linecap="round"/>

    <g id="stamp-on-stack-hand-stamp" transform="translate(335 688)">
      <rect x="-25" y="-6" width="50" height="6" rx="2" fill="var(--sk-accent)" stroke="var(--sk-navy)" stroke-width="2.4"/>
      <rect x="-29" y="-17" width="58" height="11" rx="3" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="3"/>
      <path d="M-20 -17 L-12 -28 L12 -28 L20 -17 Z" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="3" stroke-linejoin="round"/>
      <rect x="-11" y="-34" width="22" height="7" rx="2" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="2.5"/>
      <path d="M-8 -34 C-9 -48 -14 -56 -14 -64 C-14 -74 -8 -78 0 -78 C8 -78 14 -74 14 -64 C14 -56 9 -48 8 -34 Z" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="3.6" stroke-linejoin="round"/>
      <path d="M-4 -69 C-8 -65 -8 -57 -4 -50" fill="none" stroke="var(--sk-pale-border)" stroke-width="2.4" stroke-linecap="round"/>
      <circle cx="0" cy="-64" r="2.2" fill="var(--sk-pale)"/>
    </g>
  </g>

  <g id="stamp-on-stack-feed-chassis">
    <rect x="444" y="666" width="22" height="54" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="3.8" stroke-linejoin="round"/>
    <rect x="436" y="712" width="38" height="8" rx="2" fill="var(--sk-blue-deep)" stroke="var(--sk-navy)" stroke-width="2.8"/>
    <rect x="656" y="666" width="22" height="54" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="3.8" stroke-linejoin="round"/>
    <rect x="648" y="712" width="38" height="8" rx="2" fill="var(--sk-blue-deep)" stroke="var(--sk-navy)" stroke-width="2.8"/>
    <polygon points="444,616 444,648 338,578 364,578" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="3" stroke-linejoin="round"/>
    <rect x="422" y="582" width="286" height="86" rx="10" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="4.2" stroke-linejoin="round"/>
    <rect x="432" y="592" width="266" height="66" rx="6" fill="var(--sk-pale)" stroke="var(--sk-blue-line)" stroke-width="2"/>
    <rect x="622" y="604" width="54" height="50" rx="6" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="3"/>
    <line x1="630" y1="616" x2="668" y2="616" stroke="var(--sk-navy)" stroke-width="2.4" stroke-linecap="round"/>
    <line x1="630" y1="626" x2="668" y2="626" stroke="var(--sk-navy)" stroke-width="2.4" stroke-linecap="round"/>
    <line x1="630" y1="636" x2="668" y2="636" stroke="var(--sk-navy)" stroke-width="2.4" stroke-linecap="round"/>
    <line x1="630" y1="646" x2="668" y2="646" stroke="var(--sk-navy)" stroke-width="2.4" stroke-linecap="round"/>
    <rect x="688" y="598" width="10" height="54" rx="4" fill="var(--sk-pale-border)"/>
    <use href="#stamp-on-stack-bolt" x="438" y="598"/>
    <use href="#stamp-on-stack-bolt" x="438" y="652"/>
    <use href="#stamp-on-stack-bolt" x="692" y="658"/>
  </g>

  <g id="stamp-on-stack-feed-tray">
    <path d="M132 544 L148 544 L158 568 L392 568 L392 580 L146 580 Z" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="3.8" stroke-linejoin="round"/>
    <rect x="130" y="538" width="18" height="12" rx="3" fill="var(--sk-blue-deep)" stroke="var(--sk-navy)" stroke-width="2.8"/>
    <line x1="158" y1="574" x2="386" y2="574" stroke="var(--sk-pale-strong)" stroke-width="2.2" stroke-dasharray="10 6"/>
    <g id="stamp-on-stack-waiting-fan">
      <rect x="164" y="476" width="118" height="86" rx="4" fill="var(--sk-pale)" stroke="var(--sk-blue-line)" stroke-width="2.4" transform="rotate(-5 223 562)"/>
      <rect x="172" y="476" width="118" height="86" rx="4" fill="var(--sk-card)" stroke="var(--sk-blue-line)" stroke-width="2.4" transform="rotate(-3 231 562)"/>
      <rect x="180" y="476" width="118" height="86" rx="4" fill="var(--sk-pale)" stroke="var(--sk-blue-line)" stroke-width="2.4" transform="rotate(-1.5 239 562)"/>
      <use href="#stamp-on-stack-light-face" transform="translate(248 566)"/>
    </g>
    <rect x="314" y="556" width="12" height="24" rx="2" fill="var(--sk-blue-deep)" stroke="var(--sk-navy)" stroke-width="2.5"/>
    <circle cx="320" cy="548" r="6" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="2.2"/>
  </g>

  <g id="stamp-on-stack-feed-belt">
    <line x1="362" y1="470" x2="362" y2="568" stroke="var(--sk-blue-line)" stroke-width="3.5"/>
    <line x1="686" y1="470" x2="686" y2="568" stroke="var(--sk-blue-line)" stroke-width="3.5"/>
    <rect x="352" y="466" width="346" height="8" rx="4" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="2.6"/>
    <rect x="380" y="567" width="268" height="33" rx="16.5" fill="var(--sk-blue-deep)" stroke="var(--sk-navy)" stroke-width="3.5"/>
    <rect id="stamp-on-stack-belt-track" x="383" y="570" width="262" height="27" rx="13.5" fill="none" stroke="var(--sk-pale-border)" stroke-width="3" stroke-dasharray="14 14"/>
  </g>

  <g id="stamp-on-stack-gear-train">
    <path d="M578 606 L640 578 M574 630 L640 600" fill="none" stroke="var(--sk-navy)" stroke-width="3.2" stroke-linecap="round"/>
  </g>

  <g id="stamp-on-stack-rollers">
    <g id="stamp-on-stack-roller-1" transform="translate(396 583.5)">
      <circle r="14" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="3"/>
      <line x1="-11" y1="0" x2="11" y2="0" stroke="var(--sk-blue-band)" stroke-width="3" stroke-linecap="round"/>
      <line x1="0" y1="-11" x2="0" y2="11" stroke="var(--sk-blue-band)" stroke-width="3" stroke-linecap="round"/>
      <circle r="4.5" fill="var(--sk-navy)"/>
    </g>
    <g id="stamp-on-stack-roller-2" transform="translate(514 583.5)">
      <circle r="14" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="3"/>
      <line x1="-11" y1="0" x2="11" y2="0" stroke="var(--sk-blue-band)" stroke-width="3" stroke-linecap="round"/>
      <line x1="0" y1="-11" x2="0" y2="11" stroke="var(--sk-blue-band)" stroke-width="3" stroke-linecap="round"/>
      <circle r="4.5" fill="var(--sk-navy)"/>
    </g>
    <g id="stamp-on-stack-roller-3" transform="translate(632 583.5)">
      <circle r="14" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="3"/>
      <line x1="-11" y1="0" x2="11" y2="0" stroke="var(--sk-blue-band)" stroke-width="3" stroke-linecap="round"/>
      <line x1="0" y1="-11" x2="0" y2="11" stroke="var(--sk-blue-band)" stroke-width="3" stroke-linecap="round"/>
      <circle r="4.5" fill="var(--sk-navy)"/>
    </g>
  </g>

  <g id="stamp-on-stack-diverter">
    <path d="M674 494 Q712 494 744 508 L744 524 Q706 510 674 510 Z" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="3.2" stroke-linejoin="round"/>
    <path d="M674 612 Q710 612 744 652 L744 666 Q702 628 674 628 Z" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="3.2" stroke-linejoin="round"/>
    <rect x="698" y="512" width="46" height="140" fill="var(--sk-pale)" opacity="0.6"/>
    <g id="stamp-on-stack-diverter-flap" transform="translate(684 574)">
      <path d="M0 -6 L56 -3 Q62 0 56 3 L0 6 Z" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="3" stroke-linejoin="round"/>
      <circle cx="0" cy="0" r="7" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="2.8"/>
      <circle cx="0" cy="0" r="2.5" fill="var(--sk-navy)"/>
    </g>
  </g>

  <g id="stamp-on-stack-conveyor-pages"></g>

  <g id="stamp-on-stack-stacker-pedestal">
    <rect x="738" y="690" width="394" height="146" rx="6" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="4.5" stroke-linejoin="round"/>
    <rect x="734" y="834" width="402" height="10" rx="3" fill="var(--sk-blue-deep)" stroke="var(--sk-navy)" stroke-width="3.2"/>
    <rect x="768" y="698" width="334" height="134" rx="5" fill="var(--sk-blue-deep)" opacity="0.16" stroke="var(--sk-navy)" stroke-width="2.5"/>
    <line x1="749" y1="712" x2="760" y2="712" stroke="var(--sk-navy)" stroke-width="2.5" stroke-linecap="round"/>
    <line x1="749" y1="724" x2="760" y2="724" stroke="var(--sk-navy)" stroke-width="2.5" stroke-linecap="round"/>
    <line x1="749" y1="736" x2="760" y2="736" stroke="var(--sk-navy)" stroke-width="2.5" stroke-linecap="round"/>
    <line x1="749" y1="748" x2="760" y2="748" stroke="var(--sk-navy)" stroke-width="2.5" stroke-linecap="round"/>
    <line x1="1110" y1="712" x2="1121" y2="712" stroke="var(--sk-navy)" stroke-width="2.5" stroke-linecap="round"/>
    <line x1="1110" y1="724" x2="1121" y2="724" stroke="var(--sk-navy)" stroke-width="2.5" stroke-linecap="round"/>
    <line x1="1110" y1="736" x2="1121" y2="736" stroke="var(--sk-navy)" stroke-width="2.5" stroke-linecap="round"/>
    <line x1="1110" y1="748" x2="1121" y2="748" stroke="var(--sk-navy)" stroke-width="2.5" stroke-linecap="round"/>
    <rect x="1132" y="790" width="12" height="28" rx="3" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="3"/>
    <use href="#stamp-on-stack-bolt" x="754" y="818"/>
    <use href="#stamp-on-stack-bolt" x="1116" y="818"/>
    <use href="#stamp-on-stack-bolt" x="754" y="700"/>
    <use href="#stamp-on-stack-bolt" x="1116" y="700"/>
  </g>

  <g id="stamp-on-stack-stack-glass-back">
    <rect x="764" y="482" width="342" height="192" fill="var(--sk-card)"/>
    <rect x="764" y="482" width="342" height="192" fill="var(--sk-pale)" opacity="0.45"/>
    <rect x="780" y="482" width="8" height="184" fill="var(--sk-pale-strong)" stroke="var(--sk-blue-line)" stroke-width="2"/>
    <rect x="1082" y="482" width="8" height="184" fill="var(--sk-pale-strong)" stroke="var(--sk-blue-line)" stroke-width="2"/>
    <line x1="766" y1="588" x2="780" y2="588" stroke="var(--sk-blue-line)" stroke-width="2.5"/>
    <line x1="1090" y1="588" x2="1104" y2="588" stroke="var(--sk-blue-line)" stroke-width="2.5"/>
    <rect x="772" y="666" width="326" height="10" rx="2" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="2.5"/>
    <rect id="stamp-on-stack-empty-slot" x="790" y="582" width="290" height="12" rx="3" fill="var(--sk-pale)" stroke="var(--sk-blue-line)" stroke-width="2" stroke-dasharray="10 6" opacity="0"/>
  </g>

  <g id="stamp-on-stack-stack-sheets" clip-path="url(#stamp-on-stack-clip-stack)"></g>

  <g id="stamp-on-stack-stack-presser" clip-path="url(#stamp-on-stack-clip-stack)">
    <path id="stamp-on-stack-spring-l" d="" fill="none" stroke="var(--sk-blue-band)" stroke-width="3.2" stroke-linecap="round" stroke-linejoin="round"/>
    <path id="stamp-on-stack-spring-r" d="" fill="none" stroke="var(--sk-blue-band)" stroke-width="3.2" stroke-linecap="round" stroke-linejoin="round"/>
    <g id="stamp-on-stack-presser-bar" transform="translate(0 572)">
      <rect x="792" y="0" width="286" height="9" rx="3" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="2.8"/>
      <rect x="826" y="-5" width="22" height="5" rx="1.5" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="2"/>
      <rect x="1022" y="-5" width="22" height="5" rx="1.5" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="2"/>
    </g>
  </g>

  <g id="stamp-on-stack-stack-glass-front">
    <polygon points="796,484 824,484 780,610 766,610 766,574" fill="var(--sk-card)" opacity="0.32"/>
    <polygon points="846,484 862,484 804,672 788,672" fill="var(--sk-card)" opacity="0.26"/>
    <polygon points="1032,484 1052,484 994,672 974,672" fill="var(--sk-card)" opacity="0.22"/>
    <rect x="764" y="482" width="342" height="192" fill="none" stroke="var(--sk-blue-line)" stroke-width="2.5"/>
    <rect x="764" y="482" width="12" height="12" fill="var(--sk-navy)"/>
    <rect x="1094" y="482" width="12" height="12" fill="var(--sk-navy)"/>
    <rect x="764" y="662" width="12" height="12" fill="var(--sk-navy)"/>
    <rect x="1094" y="662" width="12" height="12" fill="var(--sk-navy)"/>
  </g>

  <g id="stamp-on-stack-stacker-frame">
    <rect x="742" y="466" width="22" height="224" rx="4" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="4.2" stroke-linejoin="round"/>
    <rect x="1106" y="466" width="22" height="224" rx="4" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="4.2" stroke-linejoin="round"/>
    <rect x="742" y="504" width="22" height="148" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="2.8"/>
    <line x1="749" y1="518" x2="757" y2="518" stroke="var(--sk-navy)" stroke-width="2.2"/>
    <line x1="749" y1="638" x2="757" y2="638" stroke="var(--sk-navy)" stroke-width="2.2"/>
    <rect x="738" y="466" width="394" height="18" rx="6" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="4.2" stroke-linejoin="round"/>
    <rect x="905" y="456" width="60" height="10" rx="4" fill="var(--sk-blue-deep)" stroke="var(--sk-navy)" stroke-width="3"/>
    <rect x="738" y="674" width="394" height="16" rx="3" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="4" stroke-linejoin="round"/>
    <use href="#stamp-on-stack-bolt" x="753" y="476"/>
    <use href="#stamp-on-stack-bolt" x="1117" y="476"/>
    <use href="#stamp-on-stack-bolt" x="753" y="682"/>
    <use href="#stamp-on-stack-bolt" x="1117" y="682"/>
  </g>

  <g id="stamp-on-stack-drawer-closed">
    <rect x="774" y="702" width="322" height="126" rx="5" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="4" stroke-linejoin="round"/>
    <rect x="786" y="714" width="298" height="102" rx="4" fill="none" stroke="var(--sk-pale-border)" stroke-width="2.4"/>
    <rect x="868" y="748" width="134" height="24" rx="12" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="3.2"/>
    <rect x="880" y="754" width="110" height="12" rx="6" fill="var(--sk-blue-deep)"/>
    <circle cx="935" cy="792" r="8" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="2.4"/>
    <line x1="935" y1="788" x2="935" y2="796" stroke="var(--sk-navy)" stroke-width="2.4" stroke-linecap="round"/>
    <circle cx="804" cy="730" r="4.5" fill="var(--sk-blue-line)"/>
    <use href="#stamp-on-stack-bolt" x="794" y="806"/>
    <use href="#stamp-on-stack-bolt" x="1076" y="806"/>
    <use href="#stamp-on-stack-bolt" x="1076" y="724"/>
  </g>

  <g id="stamp-on-stack-drawer-open" opacity="0" visibility="hidden">
    <rect x="786" y="594" width="10" height="108" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="2.4"/>
    <rect x="1074" y="594" width="10" height="108" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="2.4"/>
    <g id="stamp-on-stack-drawer-carriage" transform="translate(0 0)">
      <rect x="774" y="702" width="322" height="126" rx="5" fill="var(--sk-blue-deep)" stroke="var(--sk-navy)" stroke-width="4" stroke-linejoin="round"/>
      <rect x="786" y="712" width="298" height="104" rx="4" fill="var(--sk-pale)" stroke="var(--sk-blue-line)" stroke-width="2.5"/>
      <line x1="794" y1="712" x2="794" y2="816" stroke="var(--sk-pale-border)" stroke-width="2"/>
      <line x1="1076" y1="712" x2="1076" y2="816" stroke="var(--sk-pale-border)" stroke-width="2"/>
      <g clip-path="url(#stamp-on-stack-clip-drawer)">
        <g id="stamp-on-stack-drawer-dark-page" transform="translate(935 762) scale(1 1)">
          <rect x="-89" y="-44" width="178" height="88" rx="5" fill="var(--sk-blue-deep)" stroke="var(--sk-navy)" stroke-width="3.6" stroke-linejoin="round"/>
          <rect x="-81" y="-36" width="162" height="72" rx="2" fill="none" stroke="var(--sk-blue-band)" stroke-width="2"/>
          <line x1="-68" y1="-22" x2="-36" y2="-22" stroke="var(--sk-pale-border)" stroke-width="2.6" stroke-linecap="round" opacity="0.6"/>
          <line x1="-68" y1="-8" x2="-38" y2="-8" stroke="var(--sk-pale-border)" stroke-width="2.4" stroke-linecap="round" opacity="0.5"/>
          <line x1="-68" y1="6" x2="-34" y2="6" stroke="var(--sk-pale-border)" stroke-width="2.4" stroke-linecap="round" opacity="0.5"/>
          <line x1="-68" y1="20" x2="-44" y2="20" stroke="var(--sk-pale-border)" stroke-width="2.4" stroke-linecap="round" opacity="0.5"/>
          <line x1="36" y1="-22" x2="68" y2="-22" stroke="var(--sk-pale-border)" stroke-width="2.6" stroke-linecap="round" opacity="0.6"/>
          <line x1="36" y1="-8" x2="64" y2="-8" stroke="var(--sk-pale-border)" stroke-width="2.4" stroke-linecap="round" opacity="0.5"/>
          <line x1="36" y1="6" x2="68" y2="6" stroke="var(--sk-pale-border)" stroke-width="2.4" stroke-linecap="round" opacity="0.5"/>
          <line x1="36" y1="20" x2="58" y2="20" stroke="var(--sk-pale-border)" stroke-width="2.4" stroke-linecap="round" opacity="0.5"/>
          <use href="#stamp-on-stack-round-stamp" transform="translate(0 0) scale(1.12)"/>
        </g>
      </g>
      <rect x="822" y="714" width="12" height="10" rx="2" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="2"/>
      <rect x="1036" y="714" width="12" height="10" rx="2" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="2"/>
      <rect x="868" y="814" width="134" height="18" rx="9" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="3.2"/>
      <rect x="886" y="819" width="98" height="8" rx="4" fill="var(--sk-blue-mid)"/>
    </g>
  </g>

  <g id="stamp-on-stack-conduit">
    <path d="M1142 804 L1466 804" fill="none" stroke="var(--sk-navy)" stroke-width="18" stroke-linecap="butt"/>
    <path d="M1142 804 L1466 804" fill="none" stroke="var(--sk-blue-band)" stroke-width="11" stroke-linecap="butt"/>
    <path d="M1142 804 L1466 804" fill="none" stroke="var(--sk-blue-line)" stroke-width="3" stroke-dasharray="14 22" opacity="0.5"/>
    <rect x="1280" y="788" width="26" height="32" rx="4" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="3"/>
    <rect x="1286" y="818" width="14" height="26" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="2.6"/>
    <rect x="1276" y="838" width="34" height="6" rx="2" fill="var(--sk-blue-deep)" stroke="var(--sk-navy)" stroke-width="2.4"/>
    <use href="#stamp-on-stack-bolt" x="1293" y="804"/>
    <circle id="stamp-on-stack-pulse-0" cx="1150" cy="804" r="4.5" fill="var(--sk-pale)"/>
    <circle id="stamp-on-stack-pulse-1" cx="1230" cy="804" r="4.5" fill="var(--sk-pale)"/>
    <circle id="stamp-on-stack-pulse-2" cx="1310" cy="804" r="4.5" fill="var(--sk-pale)"/>
    <circle id="stamp-on-stack-pulse-3" cx="1390" cy="804" r="4.5" fill="var(--sk-pale)"/>
  </g>

  <g id="stamp-on-stack-stand">
    <rect x="1576" y="728" width="68" height="90" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="4" stroke-linejoin="round"/>
    <rect x="1588" y="728" width="14" height="90" fill="var(--sk-blue-mid)"/>
    <rect x="1466" y="818" width="288" height="20" rx="5" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="4" stroke-linejoin="round"/>
    <rect x="1462" y="836" width="34" height="8" rx="2" fill="var(--sk-blue-deep)" stroke="var(--sk-navy)" stroke-width="2.8"/>
    <rect x="1724" y="836" width="34" height="8" rx="2" fill="var(--sk-blue-deep)" stroke="var(--sk-navy)" stroke-width="2.8"/>
    <rect x="1458" y="790" width="14" height="28" rx="3" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="3"/>
    <use href="#stamp-on-stack-bolt" x="1484" y="828"/>
    <use href="#stamp-on-stack-bolt" x="1736" y="828"/>
  </g>

  <g id="stamp-on-stack-avg-frame">
    <rect x="1584" y="462" width="52" height="12" rx="5" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="3"/>
    <circle cx="1610" cy="468" r="2.6" fill="var(--sk-pale)"/>
    <rect x="1446" y="472" width="328" height="256" rx="16" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="4.5" stroke-linejoin="round"/>
    <rect x="1458" y="484" width="304" height="232" rx="10" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="3" stroke-linejoin="round"/>
    <rect x="1474" y="498" width="272" height="204" rx="6" fill="var(--sk-card)" stroke="var(--sk-blue-line)" stroke-width="2.5"/>
    <g clip-path="url(#stamp-on-stack-clip-frame)">
      <rect x="1492" y="512" width="236" height="176" fill="var(--sk-card)"/>
      <rect id="stamp-on-stack-avg-tint" x="1492" y="512" width="236" height="176" fill="var(--sk-blue-deep)" opacity="1"/>
      <g id="stamp-on-stack-avg-lines" opacity="0.55">
        <line x1="1518" y1="538" x2="1702" y2="538" stroke="var(--sk-pale-border)" stroke-width="4" stroke-linecap="round"/>
        <line x1="1518" y1="556" x2="1688" y2="556" stroke="var(--sk-pale-border)" stroke-width="3.5" stroke-linecap="round"/>
        <line x1="1518" y1="646" x2="1696" y2="646" stroke="var(--sk-pale-border)" stroke-width="3.5" stroke-linecap="round"/>
        <line x1="1518" y1="664" x2="1674" y2="664" stroke="var(--sk-pale-border)" stroke-width="3.5" stroke-linecap="round"/>
      </g>
      <g id="stamp-on-stack-avg-stamp" opacity="0.95" transform="translate(1610 600) scale(1.42)">
        <use href="#stamp-on-stack-round-stamp"/>
      </g>
      <polygon points="1516,512 1546,512 1492,616 1492,566" fill="var(--sk-card)" opacity="0.16"/>
    </g>
    <rect x="1492" y="512" width="236" height="176" rx="4" fill="none" stroke="var(--sk-pale-border)" stroke-width="2.5"/>
    <use href="#stamp-on-stack-bolt" x="1466" y="492"/>
    <use href="#stamp-on-stack-bolt" x="1754" y="492"/>
    <use href="#stamp-on-stack-bolt" x="1466" y="708"/>
    <use href="#stamp-on-stack-bolt" x="1754" y="708"/>
  </g>

  <g id="stamp-on-stack-labels">
    <g id="stamp-on-stack-leader-stack" opacity="1">
      <polyline points="1162,570 1138,588 1094,588" fill="none" stroke="var(--sk-card)" stroke-width="7" stroke-linecap="round" stroke-linejoin="round"/>
      <polyline points="1162,570 1138,588 1094,588" fill="none" stroke="var(--sk-navy)" stroke-width="3.2" stroke-linecap="round" stroke-linejoin="round"/>
      <circle cx="1094" cy="588" r="6" fill="var(--sk-accent)" stroke="var(--sk-card)" stroke-width="2.2"/>
    </g>
    <g id="stamp-on-stack-leader-drawer" opacity="0">
      <polyline points="1238,600 1238,762 1030,762" fill="none" stroke="var(--sk-card)" stroke-width="7" stroke-linecap="round" stroke-linejoin="round"/>
      <polyline points="1238,600 1238,762 1030,762" fill="none" stroke="var(--sk-navy)" stroke-width="3.2" stroke-linecap="round" stroke-linejoin="round"/>
      <circle cx="1030" cy="762" r="6" fill="var(--sk-accent)" stroke="var(--sk-card)" stroke-width="2.2"/>
    </g>

    <rect x="1162" y="540" width="250" height="60" rx="12" fill="var(--sk-card)" stroke="var(--sk-blue-line)" stroke-width="3"/>
    <text x="1287" y="585" text-anchor="middle" font-family="inherit" font-size="42" font-weight="650" fill="var(--sk-navy)">Dark page</text>

    <rect x="1477" y="744" width="266" height="58" rx="12" fill="var(--sk-card)" stroke="var(--sk-blue-line)" stroke-width="3"/>
    <text x="1610" y="788" text-anchor="middle" font-family="inherit" font-size="42" font-weight="650" fill="var(--sk-navy)">Pale stack</text>
  </g>
</svg>`;

JavaScript
FILE: scene.js
Scene.register('stamp-on-stack', {
  _state: null,

  setup(api) {
    const svgNS = 'http://www.w3.org/2000/svg';
    const root = api.slide;
    const qs = (id) => root.querySelector('#stamp-on-stack-' + id);

    function el(tag, attrs, parent) {
      const node = document.createElementNS(svgNS, tag);
      if (attrs) {
        for (const k in attrs) node.setAttribute(k, String(attrs[k]));
      }
      if (parent) parent.appendChild(node);
      return node;
    }

    function buildGearPath(teeth, mod) {
      const rp = (teeth * mod) / 2;
      const ra = rp + mod * 0.85;
      const rd = rp - mod * 1.05;
      const step = (Math.PI * 2) / teeth;
      let d = '';
      for (let i = 0; i < teeth; i++) {
        const a0 = i * step;
        const a1 = a0 - step * 0.24;
        const a2 = a0 - step * 0.13;
        const a3 = a0 + step * 0.13;
        const a4 = a0 + step * 0.24;
        const p1x = (Math.cos(a1) * rd).toFixed(2);
        const p1y = (Math.sin(a1) * rd).toFixed(2);
        const p2x = (Math.cos(a2) * ra).toFixed(2);
        const p2y = (Math.sin(a2) * ra).toFixed(2);
        const p3x = (Math.cos(a3) * ra).toFixed(2);
        const p3y = (Math.sin(a3) * ra).toFixed(2);
        const p4x = (Math.cos(a4) * rd).toFixed(2);
        const p4y = (Math.sin(a4) * rd).toFixed(2);
        d += (i === 0 ? `M${p1x} ${p1y}` : ` L${p1x} ${p1y}`) +
             ` L${p2x} ${p2y} L${p3x} ${p3y} L${p4x} ${p4y}`;
      }
      return d + ' Z';
    }

    function addGear(parent, cx, cy, teeth, mod, fill, spokes) {
      const g = el('g', { transform: `translate(${cx} ${cy})` }, parent);
      el('path', {
        d: buildGearPath(teeth, mod),
        fill,
        stroke: 'var(--sk-navy)',
        'stroke-width': '2.6',
        'stroke-linejoin': 'round',
      }, g);
      const rp = (teeth * mod) / 2;
      el('circle', {
        r: (rp - mod * 1.45).toFixed(1),
        fill: 'var(--sk-pale)',
        stroke: 'var(--sk-navy)',
        'stroke-width': '2',
      }, g);
      for (let s = 0; s < spokes; s++) {
        const ang = (s / spokes) * Math.PI * 2;
        const rIn = 6;
        const rOut = rp - mod * 1.5;
        el('line', {
          x1: (Math.cos(ang) * rIn).toFixed(1),
          y1: (Math.sin(ang) * rIn).toFixed(1),
          x2: (Math.cos(ang) * rOut).toFixed(1),
          y2: (Math.sin(ang) * rOut).toFixed(1),
          stroke: 'var(--sk-navy)',
          'stroke-width': '2.6',
          'stroke-linecap': 'round',
        }, g);
      }
      el('circle', {
        r: '6.5',
        fill: 'var(--sk-pale-strong)',
        stroke: 'var(--sk-navy)',
        'stroke-width': '2.2',
      }, g);
      el('circle', { r: '2.5', fill: 'var(--sk-navy)' }, g);
      return g;
    }

    // Build meshing involute-style gears on cheek plate
    // Module m = 4.0: A(14t, R=28), B(11t, R=22), C(9t, R=18)
    // Distances: AB = 50.00, BC = 40.00 exact pitch contacts
    const gearTrain = qs('gear-train');
    gearTrain.querySelectorAll('g').forEach((n) => n.remove());
    const gearA = addGear(gearTrain, 484, 622, 14, 4.0, 'var(--sk-blue-mid)', 4);
    const gearB = addGear(gearTrain, 532.54, 634, 11, 4.0, 'var(--sk-pale-strong)', 3);
    const gearC = addGear(gearTrain, 568.26, 616, 9, 4.0, 'var(--sk-blue-band)', 3);

    // Exact contact angles in radians so teeth drop into opposing valleys
    const phiAB = Math.atan2(634 - 622, 532.54 - 484);
    const phiBC = Math.atan2(616 - 634, 568.26 - 532.54);

    // Build pooled conveyor flying light pages (max 3 simultaneously visible)
    const convLayer = qs('conveyor-pages');
    convLayer.innerHTML = '';
    const flyingPool = [];
    for (let i = 0; i < 3; i++) {
      const g = el('g', { opacity: '0', visibility: 'hidden' }, convLayer);
      el('use', { href: '#stamp-on-stack-light-face' }, g);
      flyingPool.push(g);
    }

    // Build stacked sheets inside glass chamber
    // Dark page sits at center y = 582..594 (h=12)
    // Top 6 light pages stack upward: y = 569, 558, 547, 536, 525, 514 (h=8, pitch=11)
    // Bottom 6 light pages fill platen upward: y = 655, 644, 633, 622, 611, 600 (h=8, pitch=11)
    const stackLayer = qs('stack-sheets');
    stackLayer.innerHTML = '';
    const topOffsets = [1.5, -1.0, 2.0, -0.5, 1.0, -1.5];
    const botOffsets = [-1.5, 1.0, -0.5, 1.8, -1.2, 0.8];
    const topYs = [569, 558, 547, 536, 525, 514];
    const botYs = [655, 644, 633, 622, 611, 600];

    const lightSheets = []; // ordered by arrival: 0=top0, 1=bot0, 2=top1, 3=bot1 ...
    for (let i = 0; i < 12; i++) {
      const isTop = (i % 2 === 0);
      const slot = Math.floor(i / 2);
      const targetY = isTop ? topYs[slot] : botYs[slot];
      const targetX = 786 + (isTop ? topOffsets[slot] : botOffsets[slot]);
      const g = el('g', { opacity: '0', transform: `translate(${targetX - 310} ${targetY})` }, stackLayer);
      el('rect', {
        x: '0',
        y: '0',
        width: '298',
        height: '8',
        rx: '2.5',
        fill: 'var(--sk-card)',
        stroke: 'var(--sk-blue-line)',
        'stroke-width': '2',
      }, g);
      el('line', {
        x1: '10',
        y1: '4',
        x2: '288',
        y2: '4',
        stroke: 'var(--sk-pale-border)',
        'stroke-width': '1.6',
      }, g);
      lightSheets.push({ el: g, isTop, slot, targetX, targetY });
    }

    // Dark page edge inside stacker (rendered between bottom and top visually via z-order)
    const darkEdge = el('g', { transform: 'translate(785 582)' }, stackLayer);
    el('rect', {
      x: '0',
      y: '0',
      width: '300',
      height: '12',
      rx: '3',
      fill: 'var(--sk-blue-deep)',
      stroke: 'var(--sk-navy)',
      'stroke-width': '2.4',
    }, darkEdge);
    el('rect', {
      x: '124',
      y: '1.5',
      width: '52',
      height: '9',
      rx: '2',
      fill: 'var(--sk-accent)',
    }, darkEdge);
    el('line', {
      x1: '132',
      y1: '6',
      x2: '168',
      y2: '6',
      stroke: 'var(--sk-accent-soft)',
      'stroke-width': '2',
      'stroke-linecap': 'round',
    }, darkEdge);

    this._state = {
      step: 1,
      gearA,
      gearB,
      gearC,
      phiAB,
      phiBC,
      roller1: qs('roller-1'),
      roller2: qs('roller-2'),
      roller3: qs('roller-3'),
      beltTrack: qs('belt-track'),
      diverterFlap: qs('diverter-flap'),
      waitingFan: qs('waiting-fan'),
      flyingPool,
      lightSheets,
      darkEdge,
      emptySlot: qs('empty-slot'),
      presserBar: qs('presser-bar'),
      springL: qs('spring-l'),
      springR: qs('spring-r'),
      drawerClosed: qs('drawer-closed'),
      drawerOpen: qs('drawer-open'),
      drawerCarriage: qs('drawer-carriage'),
      drawerDarkPage: qs('drawer-dark-page'),
      avgTint: qs('avg-tint'),
      avgLines: qs('avg-lines'),
      avgStamp: qs('avg-stamp'),
      leaderStack: qs('leader-stack'),
      leaderDrawer: qs('leader-drawer'),
      inkLg: qs('ink-lg'),
      inkSm: qs('ink-sm'),
      pulses: [qs('pulse-0'), qs('pulse-1'), qs('pulse-2'), qs('pulse-3')],
      last: {},
    };
  },

  step(n, api) {
    if (!this._state) return;
    this._state.step = n >= 2 ? 2 : 1;
  },

  draw(api, t, dt) {
    const s = this._state;
    if (!s) return;

    const clamp = (v, a, b) => Math.max(a, Math.min(b, v));
    const easeOutCubic = (x) => 1 - Math.pow(1 - clamp(x, 0, 1), 3);
    const easeInOutCubic = (x) => {
      const c = clamp(x, 0, 1);
      return c < 0.5 ? 4 * c * c * c : 1 - Math.pow(-2 * c + 2, 3) / 2;
    };
    const easeOutBack = (x) => {
      const c = clamp(x, 0, 1);
      const c1 = 1.70158;
      const c3 = c1 + 1;
      return 1 + c3 * Math.pow(c - 1, 3) + c1 * Math.pow(c - 1, 2);
    };
    const springD = (x, yTop, yBot, coils) => {
      const h = Math.max(14, yBot - yTop);
      const seg = h / (coils * 2);
      const amp = 8.5;
      let d = `M${x} ${yTop.toFixed(1)}`;
      for (let i = 1; i < coils * 2; i++) {
        const px = x + (i % 2 === 1 ? -amp : amp);
        const py = yTop + i * seg;
        d += ` L${px.toFixed(1)} ${py.toFixed(1)}`;
      }
      return d + ` L${x} ${yBot.toFixed(1)}`;
    };

    const started = (api && typeof api.stepStarted === 'number') ? api.stepStarted : 0;
    const localT = Math.max(0, t - started);

    const NUM_LIGHT = 12;
    let flyingPages = []; // { u, isTop, slot }
    let sheetStates = new Array(NUM_LIGHT).fill(null); // { op, x, y }
    let effectiveN = 1;
    let darkDropY = 0; // 0 = seated inside glass stacker, >0 = descended toward drawer
    let emptySlotOp = 0;
    let drawerReveal = 0; // 0 = closed, 1 = open inspection tray
    let pageUnfold = 0.12;
    let flapTargetDeg = 0;
    let feedEnergy = 0.35; // roller pulse speed multiplier
    let topStackY = 582; // presser rests directly on top surface

    const topYs = [569, 558, 547, 536, 525, 514];
    const botYs = [655, 644, 633, 622, 611, 600];

    if (s.step === 1) {
      // Step 1: 12 light pages slide in one per beat, thickening stack around dark page
      const LEAD = 0.55;
      const BEAT = 1.15;
      const TRAVEL = 0.90;
      const LAND = 0.28;

      let arrivedFloat = 0;
      let maxTopSlot = -1;

      for (let i = 0; i < NUM_LIGHT; i++) {
        const isTop = (i % 2 === 0);
        const slot = Math.floor(i / 2);
        const tLeave = LEAD + i * BEAT;
        const tArrive = tLeave + TRAVEL;
        const targetX = s.lightSheets[i].targetX;
        const targetY = s.lightSheets[i].targetY;

        if (localT >= tLeave && localT < tArrive) {
          const u = (localT - tLeave) / TRAVEL;
          flyingPages.push({ u, isTop, slot });
          flapTargetDeg = isTop ? -22 : 22;
          feedEnergy = Math.max(feedEnergy, 1.0 + 0.35 * Math.sin(u * Math.PI));
        }
        if (localT >= tArrive) {
          const lt = localT - tArrive;
          const p = clamp(lt / LAND, 0, 1);
          const xNow = targetX - 305 * (1 - easeOutCubic(p));
          const bounce = p < 1 ? (1 - p) * Math.sin(p * Math.PI * 2) * (isTop ? -3.0 : 2.5) : 0;
          sheetStates[i] = { op: Math.min(1, p * 3), x: xNow, y: targetY + bounce };
          arrivedFloat += easeOutCubic(clamp(lt / 0.38, 0, 1));
          if (isTop && slot > maxTopSlot) maxTopSlot = slot;
        }
      }

      effectiveN = 1 + arrivedFloat;
      if (maxTopSlot >= 0) {
        topStackY = topYs[maxTopSlot];
      }
      // Subtle flap settle after all pages arrived
      if (localT > LEAD + NUM_LIGHT * BEAT + 0.3) {
        flapTargetDeg = Math.sin(t * 0.9) * 3.5;
      }
    } else {
      // Step 2: seamless repeating loop starting with full stack & pale frame
      // 0.0-1.8: drawer slides out, dark page drops out unchanged, frame stays pale
      // 1.8-6.2: inspection hold
      // 6.2-7.8: drawer slides back in
      // 7.8-8.8: stack clears cleanly to reset to lone dark page
      // 8.8-16.4: quick rebuild batch (12 * 0.56s)
      const CYCLE = 16.4;
      const cT = localT % CYCLE;

      if (cT < 7.8) {
        // Full pale stack held steady on right
        effectiveN = 13;
        topStackY = topYs[5];
        for (let i = 0; i < NUM_LIGHT; i++) {
          const sh = s.lightSheets[i];
          sheetStates[i] = { op: 1, x: sh.targetX, y: sh.targetY };
        }
        flapTargetDeg = Math.sin(t * 1.1) * 3.0;

        let outP = 0;
        if (cT < 1.8) {
          outP = easeInOutCubic(cT / 1.8);
        } else if (cT < 6.2) {
          outP = 1;
        } else {
          outP = 1 - easeInOutCubic((cT - 6.2) / 1.6);
        }
        drawerReveal = outP;
        darkDropY = outP * 108;
        emptySlotOp = clamp((outP - 0.12) * 1.5, 0, 0.95);
        pageUnfold = 0.14 + 0.86 * easeOutCubic(clamp((outP - 0.18) / 0.72, 0, 1));
        feedEnergy = 0.38;
      } else if (cT < 8.8) {
        // Clear light sheets rightward and reset average frame back to dark
        const u = (cT - 7.8) / 1.0;
        const clearEase = easeInOutCubic(u);
        for (let i = 0; i < NUM_LIGHT; i++) {
          const sh = s.lightSheets[i];
          const delay = (NUM_LIGHT - 1 - i) * 0.03;
          const lu = clamp((u - delay) / 0.62, 0, 1);
          const e = easeInOutCubic(lu);
          sheetStates[i] = {
            op: 1 - lu * 0.95,
            x: sh.targetX + e * 335,
            y: sh.targetY,
          };
        }
        effectiveN = 13 - 12 * clearEase;
        topStackY = topYs[5] + (582 - topYs[5]) * easeInOutCubic(clamp((u - 0.25) / 0.75, 0, 1));
        feedEnergy = 0.85;
        flapTargetDeg = Math.sin(u * Math.PI * 2) * 14;
      } else {
        // Quick rebuild batch around the lone dark page
        const rT = cT - 8.8;
        const BEAT2 = 0.56;
        const TRAVEL2 = 0.50;
        const LAND2 = 0.18;
        let arrivedFloat = 0;
        let maxTopSlot = -1;

        for (let i = 0; i < NUM_LIGHT; i++) {
          const isTop = (i % 2 === 0);
          const slot = Math.floor(i / 2);
          const tLeave = i * BEAT2;
          const tArrive = tLeave + TRAVEL2;
          const targetX = s.lightSheets[i].targetX;
          const targetY = s.lightSheets[i].targetY;

          if (rT >= tLeave && rT < tArrive) {
            const u = (rT - tLeave) / TRAVEL2;
            flyingPages.push({ u, isTop, slot });
            flapTargetDeg = isTop ? -22 : 22;
            feedEnergy = Math.max(feedEnergy, 1.35);
          }
          if (rT >= tArrive) {
            const lt = rT - tArrive;
            const p = clamp(lt / LAND2, 0, 1);
            const xNow = targetX - 305 * (1 - easeOutCubic(p));
            sheetStates[i] = { op: Math.min(1, p * 3), x: xNow, y: targetY };
            arrivedFloat += easeOutCubic(clamp(lt / 0.26, 0, 1));
            if (isTop && slot > maxTopSlot) maxTopSlot = slot;
          }
        }
        effectiveN = 1 + arrivedFloat;
        if (maxTopSlot >= 0) topStackY = topYs[maxTopSlot];
      }
    }

    // Smooth continuous rotation (monotonic function of t + gentle rhythm wave)
    const wheelDeg = (t * 92 + 12 * Math.sin(t * 2.1)) * (s.step === 1 ? 1.0 : 0.96);
    const rAngle1 = wheelDeg;
    const rAngle2 = wheelDeg * 1.04;
    const rAngle3 = wheelDeg * 0.98;
    s.roller1.setAttribute('transform', `translate(396 583.5) rotate(${rAngle1.toFixed(1)})`);
    s.roller2.setAttribute('transform', `translate(514 583.5) rotate(${rAngle2.toFixed(1)})`);
    s.roller3.setAttribute('transform', `translate(632 583.5) rotate(${rAngle3.toFixed(1)})`);

    // Exact meshing gear kinematics: A(14t) -> B(11t) -> C(9t)
    const radA = ((t * 48) * Math.PI) / 180;
    const radB = s.phiAB + Math.PI + Math.PI / 11 - (14 / 11) * (radA - s.phiAB);
    const radC = s.phiBC + Math.PI + Math.PI / 9 - (11 / 9) * (radB - s.phiBC);
    s.gearA.setAttribute('transform', `translate(484 622) rotate(${((radA * 180) / Math.PI).toFixed(1)})`);
    s.gearB.setAttribute('transform', `translate(532.54 634) rotate(${((radB * 180) / Math.PI).toFixed(1)})`);
    s.gearC.setAttribute('transform', `translate(568.26 616) rotate(${((radC * 180) / Math.PI).toFixed(1)})`);

    // Moving belt dashes
    const beltOffset = -((t * 44 * (0.65 + 0.35 * Math.min(feedEnergy, 1.3))) % 28);
    s.beltTrack.setAttribute('stroke-dashoffset', beltOffset.toFixed(1));

    // Diverter flap rotation
    s.diverterFlap.setAttribute('transform', `translate(684 574) rotate(${flapTargetDeg.toFixed(1)})`);

    // Quiet breathing motion on supply waiting fan & bottle ink meniscus
    const fanBreath = Math.sin(t * 1.45) * 1.2;
    s.waitingFan.setAttribute('transform', `translate(0 ${fanBreath.toFixed(2)})`);
    const inkBobLg = Math.sin(t * 1.15) * 0.9;
    const inkBobSm = Math.cos(t * 1.55) * 0.8;
    s.inkLg.setAttribute('transform', `translate(0 ${inkBobLg.toFixed(2)})`);
    s.inkSm.setAttribute('transform', `translate(0 ${inkBobSm.toFixed(2)})`);

    // Update flying light pages on conveyor (pooled nodes, zero creation)
    for (let p = 0; p < s.flyingPool.length; p++) {
      const node = s.flyingPool[p];
      if (p < flyingPages.length) {
        const fp = flyingPages[p];
        const u = fp.u;
        let x, y, sx = 1, sy = 1, rot = 0, op = 1;
        if (u < 0.72) {
          const nu = u / 0.72;
          x = 248 + (636 - 248) * easeInOutCubic(nu);
          y = 566 - Math.sin(nu * Math.PI) * 1.5;
          rot = Math.sin(nu * Math.PI) * 2.5;
        } else {
          const nu = (u - 0.72) / 0.28;
          const slotY = fp.isTop ? topYs[fp.slot] + 8 : botYs[fp.slot] + 8;
          x = 636 + (756 - 636) * nu;
          y = 566 + (slotY - 566) * easeInOutCubic(nu);
          sx = 1 - 0.72 * nu;
          sy = 1 - 0.85 * nu;
          rot = (fp.isTop ? -10 : 12) * Math.sin(nu * Math.PI);
          op = 1 - Math.max(0, (nu - 0.82) / 0.18);
        }
        node.setAttribute('visibility', 'visible');
        node.setAttribute('opacity', op.toFixed(2));
        node.setAttribute('transform', `translate(${x.toFixed(1)} ${y.toFixed(1)}) rotate(${rot.toFixed(1)}) scale(${sx.toFixed(2)} ${sy.toFixed(2)})`);
      } else {
        node.setAttribute('visibility', 'hidden');
        node.setAttribute('opacity', '0');
      }
    }

    // Update stacked light pages inside glass chamber
    for (let i = 0; i < NUM_LIGHT; i++) {
      const st = sheetStates[i];
      const el = s.lightSheets[i].el;
      if (st) {
        el.setAttribute('opacity', st.op.toFixed(2));
        el.setAttribute('transform', `translate(${st.x.toFixed(1)} ${st.y.toFixed(1)})`);
      } else {
        el.setAttribute('opacity', '0');
      }
    }

    // Dark page edge inside stack + empty dashed slot reveal
    s.darkEdge.setAttribute('transform', `translate(785 ${(582 + darkDropY).toFixed(1)})`);
    s.darkEdge.setAttribute('opacity', darkDropY > 82 ? '0' : '1');
    s.emptySlot.setAttribute('opacity', emptySlotOp.toFixed(2));

    // Presser bar + helical springs compress smoothly with stack height + subtle breathing
    const breathPresser = Math.sin(t * 2.1) * 0.55;
    const barY = (topStackY - 9) + breathPresser;
    s.presserBar.setAttribute('transform', `translate(0 ${barY.toFixed(1)})`);
    s.springL.setAttribute('d', springD(837, 482, barY - 4, 5));
    s.springR.setAttribute('d', springD(1033, 482, barY - 4, 5));

    // Inspection drawer closed <-> open transition (strictly hidden in Step 1!)
    if (drawerReveal <= 0.005) {
      s.drawerClosed.setAttribute('opacity', '1');
      s.drawerClosed.setAttribute('visibility', 'visible');
      s.drawerOpen.setAttribute('opacity', '0');
      s.drawerOpen.setAttribute('visibility', 'hidden');
    } else {
      const closedOp = clamp(1 - drawerReveal * 2.4, 0, 1);
      s.drawerClosed.setAttribute('opacity', closedOp.toFixed(2));
      s.drawerClosed.setAttribute('visibility', closedOp > 0.01 ? 'visible' : 'hidden');
      s.drawerOpen.setAttribute('visibility', 'visible');
      s.drawerOpen.setAttribute('opacity', clamp(drawerReveal * 1.4, 0, 1).toFixed(2));
      const slideY = -28 * (1 - drawerReveal);
      s.drawerCarriage.setAttribute('transform', `translate(0 ${slideY.toFixed(1)})`);
      s.drawerDarkPage.setAttribute('transform', `translate(935 762) scale(${(0.92 + 0.08 * pageUnfold).toFixed(2)} ${pageUnfold.toFixed(2)})`);
    }

    // Leader line switches cleanly between dark edge in stack vs dark page in drawer
    const drawerLeader = clamp((drawerReveal - 0.35) / 0.4, 0, 1);
    s.leaderStack.setAttribute('opacity', (1 - drawerLeader).toFixed(2));
    s.leaderDrawer.setAttribute('opacity', drawerLeader.toFixed(2));

    // Right-hand average preview frame: pure linear mean 1 / effectiveN (dark -> pale!)
    const darkFraction = clamp(1 / Math.max(1, effectiveN), 0.075, 1);
    s.avgTint.setAttribute('opacity', darkFraction.toFixed(3));
    s.avgStamp.setAttribute('opacity', (darkFraction * 0.96).toFixed(3));
    s.avgLines.setAttribute('opacity', (0.14 + 0.44 * darkFraction).toFixed(3));

    // Quiet signal flow pulses traveling along conduit from stacker -> average stand
    for (let k = 0; k < 4; k++) {
      const f = ((t * 0.42 + k * 0.25) % 1);
      const px = 1146 + f * 314;
      const pop = Math.sin(f * Math.PI);
      s.pulses[k].setAttribute('cx', px.toFixed(1));
      s.pulses[k].setAttribute('opacity', (0.15 + 0.72 * pop).toFixed(2));
    }
  },

  dispose() {
    this._state = null;
  },
});

JSON
FILE: layout.json
{
  "p1": { "x": 108, "y": 262, "w": 752 },
  "remember": { "x": 944, "y": 250, "w": 868, "plate": true }
}
