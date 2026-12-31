JavaScript
FILE: scene.svg.js
const ART = `
<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 236 1920 628" width="1920" height="628" role="img" aria-label="Comparison of a loose garden shed shutter struck once per cycle by a cam-driven mallet with a loose sheet-metal panel rattled continuously by a tumble dryer eccentric drive, each over a dust tray.">
  <defs>
    <clipPath id="occasional-to-steady-clip-drum">
      <circle cx="1143" cy="624" r="55"/>
    </clipPath>
    <clipPath id="occasional-to-steady-clip-window">
      <rect x="330" y="468" width="296" height="208" rx="2"/>
    </clipPath>
    <clipPath id="occasional-to-steady-clip-tray-l">
      <rect x="332" y="688" width="292" height="58"/>
    </clipPath>
    <clipPath id="occasional-to-steady-clip-tray-r">
      <rect x="1462" y="692" width="262" height="54"/>
    </clipPath>
  </defs>

  <g id="occasional-to-steady-floor">
    <rect x="0" y="776" width="1920" height="88" fill="var(--sk-pale-strong)"/>
    <rect x="0" y="776" width="905" height="88" fill="var(--sk-pale)"/>
    <line x1="905" y1="776" x2="905" y2="864" stroke="var(--sk-pale-border)" stroke-width="3"/>
    <line x1="0" y1="816" x2="905" y2="816" stroke="var(--sk-pale-border)" stroke-width="2" stroke-dasharray="18 22"/>
    <line x1="160" y1="776" x2="146" y2="864" stroke="var(--sk-pale-border)" stroke-width="2"/>
    <line x1="690" y1="776" x2="700" y2="864" stroke="var(--sk-pale-border)" stroke-width="2"/>
    <line x1="1040" y1="776" x2="1040" y2="864" stroke="var(--sk-pale-border)" stroke-width="2"/>
    <line x1="1760" y1="776" x2="1760" y2="864" stroke="var(--sk-pale-border)" stroke-width="2"/>
    <line x1="0" y1="776" x2="1920" y2="776" stroke="var(--sk-navy)" stroke-width="4.5" stroke-linecap="round"/>
  </g>

  <g id="occasional-to-steady-shadows">
    <ellipse cx="470" cy="778" rx="398" ry="8" fill="var(--sk-pale-border)" opacity="0.45"/>
    <ellipse cx="762" cy="779" rx="92" ry="7" fill="var(--sk-pale-border)" opacity="0.55"/>
    <ellipse cx="1143" cy="778" rx="138" ry="7" fill="var(--sk-pale-border)" opacity="0.55"/>
    <ellipse cx="1515" cy="778" rx="236" ry="7" fill="var(--sk-pale-border)" opacity="0.5"/>
    <ellipse cx="86" cy="778" rx="28" ry="5" fill="var(--sk-pale-border)" opacity="0.45"/>
  </g>

  <g id="occasional-to-steady-fence-left">
    <rect x="0" y="556" width="76" height="16" fill="var(--sk-pale-strong)" stroke="var(--sk-blue-line)" stroke-width="3"/>
    <rect x="0" y="698" width="76" height="16" fill="var(--sk-pale-strong)" stroke="var(--sk-blue-line)" stroke-width="3"/>
    <polygon points="8,504 20,486 32,504 32,776 8,776" fill="var(--sk-pale)" stroke="var(--sk-blue-line)" stroke-width="3" stroke-linejoin="round"/>
    <polygon points="40,512 52,494 64,512 64,776 40,776" fill="var(--sk-pale-strong)" stroke="var(--sk-blue-line)" stroke-width="3" stroke-linejoin="round"/>
    <circle cx="20" cy="564" r="2.2" fill="var(--sk-navy)"/>
    <circle cx="52" cy="564" r="2.2" fill="var(--sk-navy)"/>
    <circle cx="20" cy="706" r="2.2" fill="var(--sk-navy)"/>
    <circle cx="52" cy="706" r="2.2" fill="var(--sk-navy)"/>
    <line x1="20" y1="598" x2="20" y2="660" stroke="var(--sk-pale-border)" stroke-width="2" stroke-linecap="round"/>
    <line x1="52" y1="612" x2="52" y2="674" stroke="var(--sk-pale-border)" stroke-width="2" stroke-linecap="round"/>
  </g>

  <g id="occasional-to-steady-shed-wall">
    <rect x="72" y="424" width="796" height="352" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="4.5" stroke-linejoin="round"/>
    <rect x="104" y="424" width="732" height="34" fill="var(--sk-pale-strong)"/>
    <rect x="104" y="492" width="732" height="34" fill="var(--sk-pale-strong)"/>
    <rect x="104" y="560" width="732" height="34" fill="var(--sk-pale-strong)"/>
    <rect x="104" y="628" width="732" height="34" fill="var(--sk-pale-strong)"/>
    <rect x="104" y="696" width="732" height="34" fill="var(--sk-pale-strong)"/>
    <g stroke="var(--sk-blue-line)" stroke-width="2.4">
      <line x1="104" y1="458" x2="836" y2="458"/>
      <line x1="104" y1="492" x2="836" y2="492"/>
      <line x1="104" y1="526" x2="836" y2="526"/>
      <line x1="104" y1="560" x2="836" y2="560"/>
      <line x1="104" y1="594" x2="836" y2="594"/>
      <line x1="104" y1="628" x2="836" y2="628"/>
      <line x1="104" y1="662" x2="836" y2="662"/>
      <line x1="104" y1="696" x2="836" y2="696"/>
      <line x1="104" y1="730" x2="836" y2="730"/>
    </g>
    <g stroke="var(--sk-pale-border)" stroke-width="2" stroke-linecap="round">
      <line x1="138" y1="440" x2="210" y2="440"/>
      <line x1="695" y1="444" x2="778" y2="444"/>
      <line x1="680" y1="476" x2="740" y2="476"/>
      <line x1="126" y1="612" x2="188" y2="612"/>
      <line x1="210" y1="646" x2="275" y2="646"/>
      <line x1="142" y1="680" x2="232" y2="680"/>
      <line x1="176" y1="714" x2="288" y2="714"/>
      <line x1="670" y1="510" x2="718" y2="510"/>
      <line x1="786" y1="576" x2="824" y2="576"/>
    </g>
    <rect x="72" y="424" width="32" height="352" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="4" stroke-linejoin="round"/>
    <rect x="836" y="424" width="32" height="352" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="4" stroke-linejoin="round"/>
    <rect x="104" y="756" width="732" height="20" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="3.5" stroke-linejoin="round"/>
    <g fill="var(--sk-navy)">
      <circle cx="88" cy="446" r="2.6"/>
      <circle cx="88" cy="542" r="2.6"/>
      <circle cx="88" cy="642" r="2.6"/>
      <circle cx="88" cy="744" r="2.6"/>
      <circle cx="852" cy="446" r="2.6"/>
      <circle cx="852" cy="542" r="2.6"/>
      <circle cx="852" cy="642" r="2.6"/>
      <circle cx="852" cy="744" r="2.6"/>
    </g>
  </g>

  <g id="occasional-to-steady-shed-eave">
    <rect x="44" y="396" width="848" height="28" rx="4" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="4.5" stroke-linejoin="round"/>
    <rect x="44" y="416" width="848" height="10" fill="var(--sk-blue-deep)" stroke="var(--sk-navy)" stroke-width="2.5"/>
    <path d="M52 426 L68 446 L72 446 L72 426 Z" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="2.5" stroke-linejoin="round"/>
    <path d="M884 426 L868 446 L868 426 Z" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="2.5" stroke-linejoin="round"/>
    <rect x="150" y="426" width="22" height="14" rx="2" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="2.5"/>
    <rect x="330" y="426" width="22" height="14" rx="2" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="2.5"/>
    <rect x="510" y="426" width="22" height="14" rx="2" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="2.5"/>
    <rect x="690" y="426" width="22" height="14" rx="2" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="2.5"/>
    <g fill="var(--sk-pale)">
      <circle cx="96" cy="408" r="2.5"/>
      <circle cx="240" cy="408" r="2.5"/>
      <circle cx="420" cy="408" r="2.5"/>
      <circle cx="600" cy="408" r="2.5"/>
      <circle cx="780" cy="408" r="2.5"/>
    </g>
    <rect x="866" y="400" width="22" height="26" rx="3" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="2.5"/>
  </g>

  <g id="occasional-to-steady-wind-tag">
    <path d="M824 426 L824 438 C824 443 816 443 816 438" fill="none" stroke="var(--sk-navy)" stroke-width="3" stroke-linecap="round"/>
    <g id="occasional-to-steady-tag-swing" transform="translate(820 439)">
      <line x1="0" y1="0" x2="0" y2="18" stroke="var(--sk-navy)" stroke-width="2.5"/>
      <path d="M-8 18 L8 18 L11 54 L0 46 L-11 54 Z" fill="var(--sk-card)" stroke="var(--sk-blue-line)" stroke-width="2.8" stroke-linejoin="round"/>
      <line x1="-4" y1="26" x2="4" y2="26" stroke="var(--sk-pale-border)" stroke-width="2.2" stroke-linecap="round"/>
      <line x1="-5" y1="34" x2="5" y2="34" stroke="var(--sk-pale-border)" stroke-width="2.2" stroke-linecap="round"/>
    </g>
  </g>

  <g id="occasional-to-steady-wind" fill="none" stroke="var(--sk-pale-border)" stroke-width="3" stroke-linecap="round">
    <path id="occasional-to-steady-wind-1" d="M120 448 Q168 440 218 448 T306 446"/>
    <path id="occasional-to-steady-wind-2" d="M460 440 Q518 432 572 440 T666 438"/>
    <path id="occasional-to-steady-wind-3" d="M220 742 Q264 734 306 742"/>
  </g>

  <g id="occasional-to-steady-tools-left">
    <rect x="118" y="476" width="168" height="22" rx="4" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="3.2" stroke-linejoin="round"/>
    <circle cx="130" cy="487" r="3" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="1.8"/>
    <circle cx="274" cy="487" r="3" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="1.8"/>
    <path d="M150 490 C150 502 158 502 158 494" fill="none" stroke="var(--sk-navy)" stroke-width="3" stroke-linecap="round"/>
    <path d="M202 490 C202 502 210 502 210 494" fill="none" stroke="var(--sk-navy)" stroke-width="3" stroke-linecap="round"/>
    <path d="M254 490 C254 502 262 502 262 494" fill="none" stroke="var(--sk-navy)" stroke-width="3" stroke-linecap="round"/>
  </g>

  <g id="occasional-to-steady-trowel" transform="translate(154 496)">
    <rect x="-8" y="0" width="16" height="46" rx="7" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="3"/>
    <circle cx="0" cy="8" r="3.2" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="1.8"/>
    <rect x="-6" y="46" width="12" height="10" rx="2" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="2.5"/>
    <path d="M0 56 C16 56 20 82 0 110 C-20 82 -16 56 0 56 Z" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="3" stroke-linejoin="round"/>
    <line x1="0" y1="62" x2="0" y2="96" stroke="var(--sk-blue-line)" stroke-width="2.4" stroke-linecap="round"/>
  </g>

  <g id="occasional-to-steady-rake" transform="translate(206 496)">
    <rect x="-7" y="0" width="14" height="50" rx="6" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="3"/>
    <circle cx="0" cy="8" r="3" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="1.8"/>
    <rect x="-5" y="50" width="10" height="18" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="2.5"/>
    <rect x="-18" y="68" width="36" height="9" rx="3" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="2.8"/>
    <path d="M-13 77 L-15 106 M0 77 L0 108 M13 77 L15 106" fill="none" stroke="var(--sk-navy)" stroke-width="3.6" stroke-linecap="round"/>
  </g>

  <g id="occasional-to-steady-shears" transform="translate(258 496)">
    <circle cx="0" cy="6" r="4" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2"/>
    <path d="M-4 8 C-14 26 -14 48 -4 62 L2 58 C-4 44 -4 26 2 10 Z" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="2.6" stroke-linejoin="round"/>
    <path d="M4 8 C14 26 14 48 4 62 L-2 58 C4 44 4 26 -2 10 Z" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="2.6" stroke-linejoin="round"/>
    <circle cx="0" cy="63" r="6" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2.8"/>
    <path d="M-2 68 C-14 82 -10 102 -2 110 C2 96 4 82 2 68 Z" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2.6" stroke-linejoin="round"/>
    <path d="M2 68 C14 82 10 102 2 110 C-2 96 -4 82 -2 68 Z" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="2.6" stroke-linejoin="round"/>
  </g>

  <g id="occasional-to-steady-grass" transform="translate(82 776)">
    <polygon points="-24,-40 24,-40 18,0 -18,0" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="3.5" stroke-linejoin="round"/>
    <rect x="-27" y="-48" width="54" height="10" rx="3" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="3.2"/>
    <g id="occasional-to-steady-leaves" transform="translate(0 -48)">
      <path d="M-4 0 C-14 -16 -24 -22 -28 -36 C-14 -30 -6 -18 0 0 Z" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="2.8" stroke-linejoin="round"/>
      <path d="M0 0 C-4 -20 -2 -34 2 -48 C8 -32 8 -18 4 0 Z" fill="var(--sk-blue-line)" stroke="var(--sk-navy)" stroke-width="2.8" stroke-linejoin="round"/>
      <path d="M4 0 C14 -14 24 -20 30 -32 C16 -28 8 -16 2 0 Z" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="2.8" stroke-linejoin="round"/>
      <path d="M-12 0 C-22 -10 -32 -12 -36 -20 C-24 -18 -16 -10 -8 0 Z" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="2.4" stroke-linejoin="round"/>
    </g>
  </g>

  <g id="occasional-to-steady-window">
    <rect x="308" y="448" width="340" height="248" rx="6" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="4.5" stroke-linejoin="round"/>
    <rect x="330" y="468" width="296" height="208" fill="var(--sk-blue-deep)" stroke="var(--sk-navy)" stroke-width="3.5"/>
    <g clip-path="url(#occasional-to-steady-clip-window)">
      <rect x="338" y="476" width="132" height="90" fill="var(--sk-blue-band)"/>
      <rect x="486" y="476" width="132" height="90" fill="var(--sk-blue-band)"/>
      <rect x="338" y="582" width="132" height="86" fill="var(--sk-blue-band)"/>
      <rect x="486" y="582" width="132" height="86" fill="var(--sk-blue-band)"/>
      <line x1="354" y1="490" x2="394" y2="530" stroke="var(--sk-pale-border)" stroke-width="3" opacity="0.4" stroke-linecap="round"/>
      <line x1="504" y1="492" x2="540" y2="528" stroke="var(--sk-pale-border)" stroke-width="3" opacity="0.4" stroke-linecap="round"/>
      <line x1="504" y1="598" x2="546" y2="640" stroke="var(--sk-pale-border)" stroke-width="3" opacity="0.4" stroke-linecap="round"/>
      <rect x="470" y="468" width="16" height="208" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2.5"/>
      <rect x="330" y="566" width="296" height="16" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2.5"/>
    </g>
    <rect x="298" y="682" width="360" height="16" rx="4" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="4" stroke-linejoin="round"/>
    <circle cx="319" cy="459" r="2.6" fill="var(--sk-navy)"/>
    <circle cx="637" cy="459" r="2.6" fill="var(--sk-navy)"/>
  </g>

  <g id="occasional-to-steady-hinges-fixed">
    <rect x="314" y="498" width="20" height="32" rx="2" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="2.8"/>
    <circle cx="322" cy="507" r="2.4" fill="var(--sk-card)"/>
    <circle cx="322" cy="521" r="2.4" fill="var(--sk-card)"/>
    <rect x="314" y="614" width="20" height="32" rx="2" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="2.8"/>
    <circle cx="322" cy="623" r="2.4" fill="var(--sk-card)"/>
    <circle cx="322" cy="637" r="2.4" fill="var(--sk-card)"/>
    <rect x="628" y="624" width="16" height="28" rx="3" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="2.8"/>
    <circle cx="636" cy="638" r="4" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2"/>
  </g>

  <g id="occasional-to-steady-shutter">
    <rect x="338" y="472" width="280" height="202" rx="4" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="4.5" stroke-linejoin="round"/>
    <rect x="340" y="474" width="69" height="198" fill="var(--sk-pale)"/>
    <rect x="409" y="474" width="69" height="198" fill="var(--sk-pale-strong)"/>
    <rect x="478" y="474" width="69" height="198" fill="var(--sk-pale)"/>
    <rect x="547" y="474" width="69" height="198" fill="var(--sk-pale-strong)"/>
    <g stroke="var(--sk-navy)" stroke-width="2.8">
      <line x1="409" y1="472" x2="409" y2="674"/>
      <line x1="478" y1="472" x2="478" y2="674"/>
      <line x1="547" y1="472" x2="547" y2="674"/>
    </g>
    <g stroke="var(--sk-pale-border)" stroke-width="2" stroke-linecap="round">
      <line x1="364" y1="538" x2="364" y2="594"/>
      <line x1="436" y1="548" x2="436" y2="612"/>
      <line x1="510" y1="534" x2="510" y2="584"/>
      <line x1="578" y1="598" x2="578" y2="618"/>
    </g>
    <polygon points="362,620 564,516 588,516 386,620" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="3" stroke-linejoin="round"/>
    <rect x="340" y="498" width="276" height="32" rx="2" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="3.2" stroke-linejoin="round"/>
    <rect x="340" y="614" width="276" height="32" rx="2" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="3.2" stroke-linejoin="round"/>
    <g fill="var(--sk-navy)">
      <circle cx="362" cy="508" r="2.8"/><circle cx="388" cy="520" r="2.8"/>
      <circle cx="430" cy="508" r="2.8"/><circle cx="458" cy="520" r="2.8"/>
      <circle cx="502" cy="508" r="2.8"/><circle cx="526" cy="520" r="2.8"/>
      <circle cx="570" cy="508" r="2.8"/><circle cx="596" cy="520" r="2.8"/>
      <circle cx="362" cy="624" r="2.8"/><circle cx="388" cy="636" r="2.8"/>
      <circle cx="430" cy="624" r="2.8"/><circle cx="458" cy="636" r="2.8"/>
      <circle cx="502" cy="624" r="2.8"/><circle cx="526" cy="636" r="2.8"/>
      <circle cx="570" cy="624" r="2.8"/><circle cx="596" cy="636" r="2.8"/>
    </g>
    <path d="M334 506 L418 506 L430 514 L418 522 L334 522 Z" fill="var(--sk-blue-deep)" stroke="var(--sk-navy)" stroke-width="2.6" stroke-linejoin="round"/>
    <circle cx="354" cy="514" r="3" fill="var(--sk-card)"/>
    <circle cx="404" cy="514" r="3" fill="var(--sk-card)"/>
    <path d="M334 622 L418 622 L430 630 L418 638 L334 638 Z" fill="var(--sk-blue-deep)" stroke="var(--sk-navy)" stroke-width="2.6" stroke-linejoin="round"/>
    <circle cx="354" cy="630" r="3" fill="var(--sk-card)"/>
    <circle cx="404" cy="630" r="3" fill="var(--sk-card)"/>
    <rect x="330" y="498" width="9" height="32" rx="3" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2.6"/>
    <rect x="330" y="614" width="9" height="32" rx="3" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2.6"/>
    <rect id="occasional-to-steady-striker-pad" x="598" y="538" width="20" height="58" rx="4" fill="var(--sk-accent-soft)" stroke="var(--sk-accent)" stroke-width="3.2"/>
    <rect x="598" y="624" width="12" height="14" rx="2" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="2.5"/>
    <rect x="338" y="472" width="280" height="202" rx="4" fill="none" stroke="var(--sk-navy)" stroke-width="4.5" stroke-linejoin="round"/>
  </g>

  <g id="occasional-to-steady-latch" transform="translate(636 638)">
    <path d="M-38 -5 L6 -5 L6 5 L-38 5 L-42 12 L-48 12 L-46 -5 Z" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="2.8" stroke-linejoin="round"/>
    <circle cx="0" cy="0" r="3.5" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2"/>
  </g>

  <g id="occasional-to-steady-tray-left">
    <path d="M358 752 L358 776 L372 776 L372 752 Z" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="2.8"/>
    <path d="M584 752 L584 776 L598 776 L598 752 Z" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="2.8"/>
    <rect x="326" y="716" width="304" height="36" rx="4" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="3.5" stroke-linejoin="round"/>
    <rect x="334" y="724" width="288" height="22" rx="2" fill="var(--sk-pale)"/>
    <g id="occasional-to-steady-grains-left" clip-path="url(#occasional-to-steady-clip-tray-l)"></g>
    <rect x="326" y="736" width="304" height="16" rx="3" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="3.5" stroke-linejoin="round"/>
    <line x1="336" y1="744" x2="620" y2="744" stroke="var(--sk-pale-border)" stroke-width="2" stroke-linecap="round"/>
  </g>

  <g id="occasional-to-steady-mallet-stand">
    <rect x="676" y="758" width="174" height="18" rx="4" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="4" stroke-linejoin="round"/>
    <circle cx="690" cy="767" r="3" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="1.8"/>
    <circle cx="748" cy="767" r="3" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="1.8"/>
    <circle cx="806" cy="767" r="3" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="1.8"/>
    <circle cx="836" cy="767" r="3" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="1.8"/>
    <polygon points="694,758 710,708 710,758" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="3" stroke-linejoin="round"/>
    <rect x="706" y="644" width="24" height="114" rx="4" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="3.8" stroke-linejoin="round"/>
    <rect x="668" y="608" width="42" height="16" rx="3" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="3" stroke-linejoin="round"/>
    <rect x="668" y="604" width="10" height="24" rx="3" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="2.6"/>
    <circle cx="674" cy="616" r="3.4" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="1.8"/>
    <rect x="764" y="676" width="24" height="82" rx="4" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="3.8" stroke-linejoin="round"/>
    <rect x="758" y="668" width="36" height="40" rx="8" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="3.2"/>
  </g>

  <g id="occasional-to-steady-spring">
    <path id="occasional-to-steady-spring-path" d="M674 616 L682 616 L686 607 L692 625 L698 607 L704 625 L710 616 L718 616" fill="none" stroke="var(--sk-navy)" stroke-width="3" stroke-linecap="round" stroke-linejoin="round"/>
  </g>

  <g id="occasional-to-steady-cam" transform="translate(776 688)">
    <path id="occasional-to-steady-cam-path" d="M-55.6,0 C-55.6,-32 -28,-58 0,-56 C24,-54 44,-36 46,-10 C48,18 32,42 8,48 C-16,54 -34,42 -42,26 L-50,18 L-55.6,0 Z" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="4" stroke-linejoin="round"/>
    <circle cx="0" cy="0" r="20" fill="var(--sk-pale-strong)" stroke="var(--sk-blue-line)" stroke-width="2.6"/>
    <line x1="-18" y1="0" x2="-46" y2="0" stroke="var(--sk-pale-border)" stroke-width="3" stroke-linecap="round"/>
    <circle cx="-12" cy="-28" r="4" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="2"/>
    <circle cx="0" cy="0" r="8" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="3"/>
    <circle cx="0" cy="0" r="3" fill="var(--sk-card)"/>
  </g>

  <g id="occasional-to-steady-mallet-arm" transform="translate(718 656)">
    <rect x="-7" y="-134" width="14" height="172" rx="5" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="3.8" stroke-linejoin="round"/>
    <line x1="0" y1="-118" x2="0" y2="24" stroke="var(--sk-pale-border)" stroke-width="2" stroke-linecap="round"/>
    <circle cx="0" cy="-40" r="4.5" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="2.2"/>
    <circle cx="0" cy="36" r="7" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="3"/>
    <circle cx="0" cy="36" r="2.6" fill="var(--sk-navy)"/>
    <g transform="translate(0 -130) rotate(22)">
      <rect x="-28" y="-20" width="52" height="40" rx="6" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="4" stroke-linejoin="round"/>
      <rect x="-22" y="-18" width="10" height="36" fill="var(--sk-blue-deep)"/>
      <rect x="10" y="-18" width="10" height="36" fill="var(--sk-blue-deep)"/>
      <rect id="occasional-to-steady-mallet-pad" x="-38" y="-17" width="12" height="34" rx="4" fill="var(--sk-accent)" stroke="var(--sk-navy)" stroke-width="3.2"/>
    </g>
    <circle cx="0" cy="0" r="11" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="3.5"/>
    <circle cx="0" cy="0" r="4" fill="var(--sk-card)"/>
  </g>

  <g id="occasional-to-steady-knock-arcs" transform="translate(618 566)" opacity="0">
    <circle id="occasional-to-steady-knock-ring" cx="0" cy="0" r="26" fill="var(--sk-accent-soft)" opacity="0.7" stroke="var(--sk-accent)" stroke-width="4"/>
    <line x1="-18" y1="-28" x2="-36" y2="-52" stroke="var(--sk-accent)" stroke-width="5.5" stroke-linecap="round"/>
    <line x1="-30" y1="-4" x2="-58" y2="-8" stroke="var(--sk-accent)" stroke-width="5.5" stroke-linecap="round"/>
    <line x1="-22" y1="24" x2="-46" y2="44" stroke="var(--sk-accent)" stroke-width="5.5" stroke-linecap="round"/>
    <line x1="12" y1="-34" x2="22" y2="-58" stroke="var(--sk-accent)" stroke-width="5" stroke-linecap="round"/>
  </g>

  <g id="occasional-to-steady-wall-right">
    <rect x="1748" y="484" width="172" height="292" fill="var(--sk-pale)"/>
    <line x1="1748" y1="484" x2="1920" y2="484" stroke="var(--sk-pale-border)" stroke-width="3.5"/>
    <rect x="1748" y="758" width="172" height="18" fill="var(--sk-pale-strong)" stroke="var(--sk-pale-border)" stroke-width="2.5"/>
    <rect x="1858" y="484" width="16" height="292" fill="var(--sk-pale-strong)" stroke="var(--sk-blue-line)" stroke-width="3"/>
    <rect x="1853" y="544" width="26" height="10" rx="2" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="2.2"/>
    <rect x="1853" y="694" width="26" height="10" rx="2" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="2.2"/>
    <rect x="1758" y="514" width="90" height="20" rx="4" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="3"/>
    <path d="M1782 528 C1782 538 1790 538 1790 531" fill="none" stroke="var(--sk-navy)" stroke-width="2.8" stroke-linecap="round"/>
    <path d="M1824 528 C1824 538 1832 538 1832 531" fill="none" stroke="var(--sk-navy)" stroke-width="2.8" stroke-linecap="round"/>
  </g>

  <g id="occasional-to-steady-tools-right">
    <g transform="translate(1786 535)">
      <path d="M-8 0 L-8 14 A11 11 0 1 0 8 14 L8 0 L4 0 L4 12 L-4 12 L-4 0 Z" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2.8" stroke-linejoin="round"/>
      <rect x="-5" y="25" width="10" height="58" rx="3" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="2.8"/>
      <circle cx="0" cy="92" r="11" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2.8"/>
      <circle cx="0" cy="92" r="5" fill="var(--sk-pale)"/>
    </g>
    <g transform="translate(1828 535)">
      <rect x="-9" y="0" width="18" height="44" rx="7" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="2.8"/>
      <line x1="-3" y1="8" x2="-3" y2="36" stroke="var(--sk-pale-border)" stroke-width="2.2" stroke-linecap="round"/>
      <line x1="3" y1="8" x2="3" y2="36" stroke="var(--sk-pale-border)" stroke-width="2.2" stroke-linecap="round"/>
      <rect x="-6" y="44" width="12" height="9" rx="2" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2.4"/>
      <rect x="-3" y="53" width="6" height="46" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2.4"/>
      <polygon points="-5,99 5,99 3,108 -3,108" fill="var(--sk-blue-deep)" stroke="var(--sk-navy)" stroke-width="2"/>
    </g>
  </g>

  <g id="occasional-to-steady-dryer">
    <rect x="1024" y="760" width="28" height="16" rx="4" fill="var(--sk-blue-deep)" stroke="var(--sk-navy)" stroke-width="3.2"/>
    <rect x="1234" y="760" width="28" height="16" rx="4" fill="var(--sk-blue-deep)" stroke="var(--sk-navy)" stroke-width="3.2"/>
    <rect x="1008" y="478" width="270" height="282" rx="10" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="4.5" stroke-linejoin="round"/>
    <rect x="1010" y="480" width="266" height="14" rx="6" fill="var(--sk-pale-strong)"/>
    <line x1="1008" y1="496" x2="1278" y2="496" stroke="var(--sk-navy)" stroke-width="3.2"/>
    <line x1="1008" y1="544" x2="1278" y2="544" stroke="var(--sk-navy)" stroke-width="3.2"/>
    <rect x="1024" y="506" width="84" height="28" rx="4" fill="var(--sk-pale)" stroke="var(--sk-blue-line)" stroke-width="2.6"/>
    <line x1="1042" y1="516" x2="1090" y2="516" stroke="var(--sk-navy)" stroke-width="3" stroke-linecap="round"/>
    <circle cx="1166" cy="520" r="16" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="3"/>
    <circle cx="1166" cy="520" r="10" fill="var(--sk-card)" stroke="var(--sk-blue-line)" stroke-width="2"/>
    <line x1="1166" y1="520" x2="1174" y2="510" stroke="var(--sk-navy)" stroke-width="3" stroke-linecap="round"/>
    <g stroke="var(--sk-navy)" stroke-width="2">
      <line x1="1166" y1="499" x2="1166" y2="502"/>
      <line x1="1186" y1="520" x2="1183" y2="520"/>
      <line x1="1146" y1="520" x2="1149" y2="520"/>
    </g>
    <rect x="1198" y="512" width="16" height="16" rx="3" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="2.4"/>
    <rect x="1220" y="512" width="16" height="16" rx="3" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="2.4"/>
    <rect x="1242" y="510" width="22" height="20" rx="4" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="2.6"/>
    <circle cx="1132" cy="520" r="4" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="1.8"/>
    <rect x="1030" y="718" width="226" height="28" rx="4" fill="var(--sk-pale-strong)" stroke="var(--sk-blue-line)" stroke-width="2.6"/>
    <g stroke="var(--sk-navy)" stroke-width="2.5" stroke-linecap="round">
      <line x1="1044" y1="726" x2="1242" y2="726"/>
      <line x1="1044" y1="732" x2="1242" y2="732"/>
      <line x1="1044" y1="738" x2="1242" y2="738"/>
    </g>
    <rect x="1248" y="564" width="16" height="8" rx="2" fill="var(--sk-pale-strong)" stroke="var(--sk-blue-line)" stroke-width="2"/>
  </g>

  <g id="occasional-to-steady-dryer-door">
    <circle cx="1143" cy="624" r="76" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="4.5"/>
    <circle cx="1143" cy="624" r="62" fill="var(--sk-blue-deep)" stroke="var(--sk-navy)" stroke-width="3.2"/>
    <g clip-path="url(#occasional-to-steady-clip-drum)">
      <circle cx="1143" cy="624" r="56" fill="var(--sk-blue-band)"/>
      <g id="occasional-to-steady-drum" transform="translate(1143 624)">
        <circle cx="0" cy="0" r="48" fill="none" stroke="var(--sk-blue-deep)" stroke-width="2.5" stroke-dasharray="6 10"/>
        <rect x="-5" y="-52" width="10" height="24" rx="4" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="2.4"/>
        <rect x="-5" y="-52" width="10" height="24" rx="4" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="2.4" transform="rotate(120)"/>
        <rect x="-5" y="-52" width="10" height="24" rx="4" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="2.4" transform="rotate(240)"/>
        <g fill="var(--sk-blue-deep)">
          <circle cx="18" cy="-16" r="3"/><circle cx="-20" cy="-14" r="3"/><circle cx="2" cy="22" r="3"/>
          <circle cx="28" cy="8" r="3"/><circle cx="-28" cy="12" r="3"/><circle cx="-12" cy="-32" r="3"/>
          <circle cx="14" cy="30" r="3"/><circle cx="-18" cy="28" r="3"/>
        </g>
        <g id="occasional-to-steady-laundry-1">
          <path d="M-28 24 C-34 8 -14 0 -2 12 C8 22 -4 38 -28 24 Z" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2.6" stroke-linejoin="round"/>
        </g>
        <g id="occasional-to-steady-laundry-2">
          <path d="M6 12 C12 -6 34 -4 36 14 C38 30 14 34 6 12 Z" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="2.6" stroke-linejoin="round"/>
        </g>
        <g id="occasional-to-steady-laundry-3">
          <path d="M-14 -12 C-8 -28 16 -30 22 -14 C24 2 -12 4 -14 -12 Z" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="2.6" stroke-linejoin="round"/>
        </g>
      </g>
    </g>
    <circle cx="1143" cy="624" r="55" fill="none" stroke="var(--sk-navy)" stroke-width="3.5"/>
    <rect x="1062" y="600" width="16" height="48" rx="4" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="3"/>
    <line x1="1066" y1="624" x2="1074" y2="624" stroke="var(--sk-navy)" stroke-width="2.5"/>
    <rect x="1208" y="606" width="16" height="36" rx="4" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="3"/>
    <line x1="1216" y1="612" x2="1216" y2="636" stroke="var(--sk-blue-line)" stroke-width="2.4" stroke-linecap="round"/>
  </g>

  <g id="occasional-to-steady-drive-chassis">
    <rect x="1296" y="762" width="32" height="14" rx="3" fill="var(--sk-blue-deep)" stroke="var(--sk-navy)" stroke-width="3"/>
    <rect x="1696" y="762" width="32" height="14" rx="3" fill="var(--sk-blue-deep)" stroke="var(--sk-navy)" stroke-width="3"/>
    <rect x="1278" y="500" width="470" height="262" rx="8" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="4.5" stroke-linejoin="round"/>
    <rect x="1278" y="500" width="470" height="14" rx="4" fill="var(--sk-card)"/>
    <line x1="1278" y1="514" x2="1748" y2="514" stroke="var(--sk-navy)" stroke-width="2.5"/>
    <rect x="1294" y="528" width="150" height="214" rx="6" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="3.5"/>
    <rect x="1298" y="688" width="60" height="44" rx="5" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="3"/>
    <g stroke="var(--sk-navy)" stroke-width="2.2">
      <line x1="1306" y1="696" x2="1340" y2="696"/>
      <line x1="1306" y1="704" x2="1340" y2="704"/>
      <line x1="1306" y1="712" x2="1340" y2="712"/>
      <line x1="1306" y1="720" x2="1340" y2="720"/>
    </g>
    <rect x="1304" y="732" width="48" height="10" rx="2" fill="var(--sk-blue-deep)" stroke="var(--sk-navy)" stroke-width="2.2"/>
    <rect x="1444" y="576" width="10" height="44" rx="2" fill="var(--sk-blue-deep)" stroke="var(--sk-navy)" stroke-width="2.2"/>
    <g fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2">
      <circle cx="1286" cy="542" r="3.5"/><circle cx="1286" cy="642" r="3.5"/><circle cx="1286" cy="730" r="3.5"/>
      <circle cx="1738" cy="524" r="3.5"/><circle cx="1738" cy="638" r="3.5"/><circle cx="1738" cy="744" r="3.5"/>
    </g>
  </g>

  <g id="occasional-to-steady-belt-system">
    <path d="M1327.7 586.9 A38 38 0 1 1 1401.9 595.2 L1370.0 704.7 A18 18 0 1 1 1334.8 700.8 Z" fill="none" stroke="var(--sk-navy)" stroke-width="11" stroke-linejoin="round"/>
    <path id="occasional-to-steady-belt-tread" d="M1327.7 586.9 A38 38 0 1 1 1401.9 595.2 L1370.0 704.7 A18 18 0 1 1 1334.8 700.8 Z" fill="none" stroke="var(--sk-pale-border)" stroke-width="4" stroke-dasharray="12 14" stroke-linecap="butt"/>
    <g id="occasional-to-steady-pulley-motor" transform="translate(1352 706)">
      <circle cx="0" cy="0" r="18" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="3.5"/>
      <circle cx="0" cy="0" r="11" fill="var(--sk-pale-strong)" stroke="var(--sk-blue-line)" stroke-width="2"/>
      <line x1="-10" y1="0" x2="10" y2="0" stroke="var(--sk-navy)" stroke-width="2.6"/>
      <circle cx="0" cy="0" r="4.5" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="2"/>
    </g>
    <g id="occasional-to-steady-pulley-upper" transform="translate(1364 598)">
      <circle cx="0" cy="0" r="38" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="3.8"/>
      <circle cx="0" cy="0" r="31" fill="var(--sk-pale-strong)" stroke="var(--sk-blue-line)" stroke-width="2.4"/>
      <g stroke="var(--sk-navy)" stroke-width="3.5" stroke-linecap="round">
        <line x1="0" y1="-30" x2="0" y2="30"/>
        <line x1="-26" y1="-15" x2="26" y2="15"/>
        <line x1="-26" y1="15" x2="26" y2="-15"/>
      </g>
      <circle cx="11" cy="0" r="21" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="3.4"/>
      <path d="M11,-21 A21,21 0 0,1 11,21 Z" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="2.4"/>
      <circle cx="1" cy="-9" r="3" fill="var(--sk-card)"/>
      <circle cx="1" cy="9" r="3" fill="var(--sk-card)"/>
      <circle cx="0" cy="0" r="6" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2.8"/>
      <circle cx="11" cy="0" r="4.5" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2.4"/>
    </g>
  </g>

  <g id="occasional-to-steady-panel-frame">
    <rect x="1456" y="520" width="272" height="176" rx="6" fill="var(--sk-blue-deep)" stroke="var(--sk-navy)" stroke-width="3.5"/>
    <rect x="1468" y="532" width="248" height="152" rx="3" fill="var(--sk-blue-band)" opacity="0.55"/>
    <g stroke="var(--sk-pale-border)" stroke-width="2.2" fill="none">
      <circle cx="1486" cy="544" r="14"/>
      <circle cx="1698" cy="544" r="14"/>
      <circle cx="1486" cy="672" r="14"/>
      <circle cx="1698" cy="672" r="14"/>
    </g>
  </g>

  <g id="occasional-to-steady-shaker-link">
    <rect id="occasional-to-steady-shaker-rod" x="1396" y="592" width="70" height="12" rx="4" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="3.2"/>
    <circle id="occasional-to-steady-ecc-collar" cx="1375" cy="598" r="26" fill="none" stroke="var(--sk-navy)" stroke-width="4.5"/>
    <circle id="occasional-to-steady-rod-pin-l" cx="1401" cy="598" r="4.5" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2.4"/>
  </g>

  <g id="occasional-to-steady-panel">
    <rect x="1454" y="582" width="16" height="32" rx="3" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="3"/>
    <circle cx="1462" cy="598" r="4" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2"/>
    <rect x="1464" y="524" width="256" height="168" rx="6" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="4.5" stroke-linejoin="round"/>
    <rect x="1466" y="680" width="252" height="10" rx="3" fill="var(--sk-pale-strong)"/>
    <rect x="1466" y="526" width="252" height="8" rx="3" fill="var(--sk-pale)"/>
    <g fill="var(--sk-pale-strong)" stroke="var(--sk-blue-line)" stroke-width="2.4">
      <rect x="1518" y="556" width="60" height="10" rx="4"/>
      <rect x="1518" y="576" width="60" height="10" rx="4"/>
      <rect x="1518" y="596" width="60" height="10" rx="4"/>
      <rect x="1518" y="616" width="60" height="10" rx="4"/>
      <rect x="1604" y="556" width="60" height="10" rx="4"/>
      <rect x="1604" y="576" width="60" height="10" rx="4"/>
      <rect x="1604" y="596" width="60" height="10" rx="4"/>
      <rect x="1604" y="616" width="60" height="10" rx="4"/>
    </g>
    <rect x="1552" y="644" width="80" height="24" rx="4" fill="var(--sk-pale)" stroke="var(--sk-blue-line)" stroke-width="2.4"/>
    <circle cx="1561" cy="656" r="2.6" fill="var(--sk-navy)"/>
    <circle cx="1623" cy="656" r="2.6" fill="var(--sk-navy)"/>
    <line x1="1572" y1="656" x2="1612" y2="656" stroke="var(--sk-pale-border)" stroke-width="2.5" stroke-linecap="round"/>
    <path d="M1486 558 A14 14 0 0 1 1502 544" fill="none" stroke="var(--sk-pale-border)" stroke-width="2.2" stroke-linecap="round"/>
    <path d="M1682 672 A14 14 0 0 1 1698 656" fill="none" stroke="var(--sk-pale-border)" stroke-width="2.2" stroke-linecap="round"/>
  </g>

  <g id="occasional-to-steady-screws">
    <g id="occasional-to-steady-screw-1" transform="translate(1486 544)">
      <circle cx="0" cy="0" r="11" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="2.8"/>
      <circle cx="0" cy="0" r="7.5" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2.2"/>
      <line x1="-5" y1="-3" x2="5" y2="3" stroke="var(--sk-navy)" stroke-width="2.8" stroke-linecap="round"/>
    </g>
    <g id="occasional-to-steady-screw-2" transform="translate(1698 544)">
      <circle cx="2" cy="1" r="11" fill="var(--sk-blue-band)" opacity="0.28"/>
      <circle cx="0" cy="0" r="11" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="2.8"/>
      <circle cx="0" cy="0" r="7.5" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2.2"/>
      <line x1="-5" y1="2" x2="5" y2="-2" stroke="var(--sk-navy)" stroke-width="2.8" stroke-linecap="round"/>
    </g>
    <g id="occasional-to-steady-screw-3" transform="translate(1486 672)">
      <circle cx="-1" cy="2" r="11" fill="var(--sk-blue-band)" opacity="0.28"/>
      <circle cx="0" cy="0" r="11" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="2.8"/>
      <circle cx="0" cy="0" r="7.5" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2.2"/>
      <line x1="-2" y1="-5" x2="2" y2="5" stroke="var(--sk-navy)" stroke-width="2.8" stroke-linecap="round"/>
    </g>
    <g id="occasional-to-steady-screw-4" transform="translate(1698 672)">
      <circle cx="0" cy="0" r="11" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="2.8"/>
      <circle cx="0" cy="0" r="7.5" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2.2"/>
      <line x1="-5" y1="-4" x2="5" y2="4" stroke="var(--sk-navy)" stroke-width="2.8" stroke-linecap="round"/>
    </g>
  </g>

  <g id="occasional-to-steady-rattle-ticks" opacity="0" fill="none" stroke="var(--sk-blue-mid)" stroke-width="3.5" stroke-linecap="round">
    <path id="occasional-to-steady-tick-t1" d="M1540 508 L1568 508"/>
    <path id="occasional-to-steady-tick-t2" d="M1616 508 L1644 508"/>
    <path id="occasional-to-steady-tick-r1" d="M1732 560 Q1739 580 1732 600"/>
    <path id="occasional-to-steady-tick-r2" d="M1740 554 Q1748 580 1740 606"/>
    <path id="occasional-to-steady-tick-r3" d="M1732 624 Q1739 644 1732 664"/>
    <path id="occasional-to-steady-tick-r4" d="M1740 618 Q1748 644 1740 670"/>
  </g>

  <g id="occasional-to-steady-tray-right">
    <path d="M1486 752 L1486 762 L1500 762 L1500 752 Z" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="2.6"/>
    <path d="M1686 752 L1686 762 L1700 762 L1700 752 Z" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="2.6"/>
    <rect x="1456" y="716" width="274" height="36" rx="4" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="3.5" stroke-linejoin="round"/>
    <rect x="1464" y="724" width="258" height="22" rx="2" fill="var(--sk-pale)"/>
    <g id="occasional-to-steady-grains-right" clip-path="url(#occasional-to-steady-clip-tray-r)"></g>
    <rect x="1456" y="736" width="274" height="16" rx="3" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="3.5" stroke-linejoin="round"/>
    <line x1="1466" y1="744" x2="1720" y2="744" stroke="var(--sk-pale-border)" stroke-width="2" stroke-linecap="round"/>
  </g>

  <g id="occasional-to-steady-labels">
    <rect x="320" y="788" width="316" height="56" rx="12" fill="var(--sk-card)" stroke="var(--sk-pale-border)" stroke-width="2.8"/>
    <text x="478" y="830" text-anchor="middle" font-family="inherit" font-size="40" font-weight="650" fill="var(--sk-navy)">Single knock</text>
    <rect x="1212" y="788" width="416" height="56" rx="12" fill="var(--sk-card)" stroke="var(--sk-pale-border)" stroke-width="2.8"/>
    <text x="1420" y="830" text-anchor="middle" font-family="inherit" font-size="40" font-weight="650" fill="var(--sk-navy)">Continuous rattle</text>
  </g>
</svg>
`;

JavaScript
FILE: scene.js
Scene.register('occasional-to-steady', {
  setup(api) {
    const root = api.slide;
    const q = (id) => root.querySelector('#occasional-to-steady-' + id);

    this.NS = 'http://www.w3.org/2000/svg';
    this.el = {
      shutter: q('shutter'),
      latch: q('latch'),
      malletArm: q('mallet-arm'),
      cam: q('cam'),
      camPath: q('cam-path'),
      springPath: q('spring-path'),
      knockArcs: q('knock-arcs'),
      knockRing: q('knock-ring'),
      strikerPad: q('striker-pad'),
      tagSwing: q('tag-swing'),
      leaves: q('leaves'),
      wind1: q('wind-1'),
      wind2: q('wind-2'),
      wind3: q('wind-3'),
      grainsLeftGroup: q('grains-left'),
      grainsRightGroup: q('grains-right'),
      dryer: q('dryer'),
      drum: q('drum'),
      laundry1: q('laundry-1'),
      laundry2: q('laundry-2'),
      laundry3: q('laundry-3'),
      beltTread: q('belt-tread'),
      pulleyMotor: q('pulley-motor'),
      pulleyUpper: q('pulley-upper'),
      eccCollar: q('ecc-collar'),
      shakerRod: q('shaker-rod'),
      rodPinL: q('rod-pin-l'),
      panel: q('panel'),
      screw2: q('screw-2'),
      screw3: q('screw-3'),
      rattleTicks: q('rattle-ticks'),
      tickR1: q('tick-r1'),
      tickR2: q('tick-r2'),
      tickR3: q('tick-r3'),
      tickR4: q('tick-r4'),
    };

    // Physics constants shared across cam contour & motion
    this.PERIOD = 5.0;          // seconds per single-knock cycle
    this.DROP_START = 0.44;     // cam drop edge
    this.IMPACT_AT = 0.60;      // mallet hits shutter pad
    this.CATCH_AT = 1.05;       // cam rising ramp meets roller again
    this.PIVOT_X = 718;
    this.PIVOT_Y = 656;
    this.TAIL_LEN = 36;
    this.CAM_X = 776;
    this.CAM_Y = 688;
    this.ROLLER_R = 6;
    this.SPRING_AX = 674;
    this.SPRING_AY = 616;
    this.SPRING_PIN_LOCAL_Y = -40;

    // Build exact polar snail cam contour matching malletAngle(u)
    if (this.el.camPath) {
      const pts = [];
      const steps = 96;
      for (let i = 0; i < steps; i++) {
        const u = (i / steps) * this.PERIOD;
        const phi = (u / this.PERIOD) * Math.PI * 2;
        let r;
        if (u < this.DROP_START) {
          const s = u / this.DROP_START;
          const a = 5.5 + (12.0 - 5.5) * s;
          r = this._camRadiusForAngle(a);
        } else if (u < this.CATCH_AT) {
          r = 30.0; // recessed clearance sector during strike & rebound
        } else {
          const s = (u - this.CATCH_AT) / (this.PERIOD - this.CATCH_AT);
          const a = -23.0 + (5.5 - (-23.0)) * s;
          r = this._camRadiusForAngle(a);
        }
        const thetaLocal = Math.PI - phi;
        const px = +(Math.cos(thetaLocal) * r).toFixed(2);
        const py = +(Math.sin(thetaLocal) * r).toFixed(2);
        pts.push((i === 0 ? 'M' : 'L') + px + ' ' + py);
      }
      pts.push('Z');
      this.el.camPath.setAttribute('d', pts.join(' '));
    }

    // Build dust grains for both trays (24 each, deterministic layout)
    this.leftGrains = this._buildGrains(this.el.grainsLeftGroup, 344, 612, 740, 24, 1);
    this.rightGrains = this._buildGrains(this.el.grainsRightGroup, 1474, 1712, 740, 24, 2);

    this.currentStep = 1;
    this.stepBlendStart = 0;
    this.prevStep = 1;
    this.lastPadState = false;
    this.draw(api, 0, 0);
  },

  _camRadiusForAngle(deg) {
    const rad = (deg * Math.PI) / 180;
    const rx = this.PIVOT_X - this.TAIL_LEN * Math.sin(rad);
    const ry = this.PIVOT_Y + this.TAIL_LEN * Math.cos(rad);
    return Math.hypot(this.CAM_X - rx, this.CAM_Y - ry) - this.ROLLER_R;
  },

  _malletAngle(u) {
    // Returns mallet arm angle in degrees (negative = swung left toward shutter)
    if (u < this.DROP_START) {
      const s = u / this.DROP_START;
      return 5.5 + 6.5 * s;
    }
    if (u < this.IMPACT_AT) {
      const s = (u - this.DROP_START) / (this.IMPACT_AT - this.DROP_START);
      return 12.0 - 44.0 * (s * s);
    }
    if (u < this.CATCH_AT) {
      const tau = u - this.IMPACT_AT;
      // Elastic kick-back settling clear of the shutter at -23 deg
      return -23.0 - 9.0 * Math.exp(-5.5 * tau) * Math.cos(14.5 * tau);
    }
    const s = (u - this.CATCH_AT) / (this.PERIOD - this.CATCH_AT);
    return -23.0 + 28.5 * s;
  },

  _hash(n) {
    const x = Math.sin(n * 127.1 + 311.7) * 43758.5453123;
    return x - Math.floor(x);
  },

  _buildGrains(container, xMin, xMax, yBase, count, seed) {
    const grains = [];
    if (!container) return grains;
    while (container.firstChild) container.removeChild(container.firstChild);

    const colors = [
      'var(--sk-navy)',
      'var(--sk-blue-band)',
      'var(--sk-blue-mid)',
      'var(--sk-blue-line)',
    ];

    for (let i = 0; i < count; i++) {
      const r1 = this._hash(i + seed * 41);
      const r2 = this._hash(i * 3.1 + seed * 73);
      const r3 = this._hash(i * 5.7 + seed * 19);
      const x = xMin + (i / (count - 1)) * (xMax - xMin) + (r1 - 0.5) * 6;
      const y = yBase - (i % 3) * 3.2 - r2 * 2.5;
      const rad = 2.8 + r3 * 2.1;

      const node = document.createElementNS(this.NS, 'polygon');
      const sides = 5 + (i % 2);
      const poly = [];
      for (let k = 0; k < sides; k++) {
        const ang = (k / sides) * Math.PI * 2 + r1 * 1.4;
        const rr = rad * (0.78 + 0.32 * this._hash(i * 11 + k * 7 + seed));
        poly.push((Math.cos(ang) * rr).toFixed(1) + ',' + (Math.sin(ang) * rr).toFixed(1));
      }
      node.setAttribute('points', poly.join(' '));
      node.setAttribute('fill', colors[i % colors.length]);
      node.setAttribute('transform', 'translate(' + x.toFixed(1) + ' ' + y.toFixed(1) + ')');
      container.appendChild(node);

      grains.push({
        el: node,
        x0: x,
        y0: y,
        amp: 0.6 + r2 * 0.65,
        drift: (r1 - 0.5) * 14,
        phase: r3 * Math.PI * 2,
        speed: 4.8 + r2 * 3.8,
        delay: r1 * 0.045,
        spin: (r3 - 0.5) * 260,
      });
    }
    return grains;
  },

  _buildSpringPath(x1, y1, x2, y2, coils) {
    const dx = x2 - x1;
    const dy = y2 - y1;
    const len = Math.hypot(dx, dy) || 1;
    const ux = dx / len;
    const uy = dy / len;
    const nx = -uy;
    const ny = ux;
    const lead = 6;
    const usable = Math.max(8, len - lead * 2);
    const amp = 7.5;

    let d = 'M' + x1.toFixed(1) + ' ' + y1.toFixed(1);
    d += ' L' + (x1 + ux * lead).toFixed(1) + ' ' + (y1 + uy * lead).toFixed(1);
    for (let i = 0; i < coils; i++) {
      const f = (i + 0.5) / coils;
      const side = i % 2 === 0 ? -amp : amp;
      const px = x1 + ux * (lead + f * usable) + nx * side;
      const py = y1 + uy * (lead + f * usable) + ny * side;
      d += ' L' + px.toFixed(1) + ' ' + py.toFixed(1);
    }
    d += ' L' + (x2 - ux * lead).toFixed(1) + ' ' + (y2 - uy * lead).toFixed(1);
    d += ' L' + x2.toFixed(1) + ' ' + y2.toFixed(1);
    return d;
  },

  _smoothstep(edge0, edge1, x) {
    const t = Math.max(0, Math.min(1, (x - edge0) / (edge1 - edge0)));
    return t * t * (3 - 2 * t);
  },

  _leftGrainHop(tau, g) {
    // Ballistic knock-induced bounce sequence, fully settled between knocks
    if (tau < g.delay || tau > 1.75) return { dy: 0, dx: 0, rot: 0 };
    const t1 = tau - g.delay;
    const hPeak = 34 * g.amp;
    const b1Dur = 0.52 + 0.14 * g.amp;
    const b2Dur = b1Dur * 0.58;
    const b3Dur = b2Dur * 0.52;

    if (t1 < b1Dur) {
      const s = t1 / b1Dur;
      const dy = -4 * hPeak * s * (1 - s);
      return { dy, dx: g.drift * s * 0.65, rot: g.spin * s * 0.7 };
    }
    const t2 = t1 - b1Dur;
    if (t2 < b2Dur) {
      const s = t2 / b2Dur;
      const dy = -4 * (hPeak * 0.34) * s * (1 - s);
      return { dy, dx: g.drift * (0.65 + 0.25 * s), rot: g.spin * (0.7 + 0.22 * s) };
    }
    const t3 = t2 - b2Dur;
    if (t3 < b3Dur) {
      const s = t3 / b3Dur;
      const dy = -4 * (hPeak * 0.11) * s * (1 - s);
      return { dy, dx: g.drift * (0.9 + 0.1 * s), rot: g.spin * (0.92 + 0.08 * s) };
    }
    return { dy: 0, dx: g.drift, rot: g.spin };
  },

  step(n, api) {
    const next = Math.max(1, Math.min(2, n || 1));
    if (next !== this.currentStep) {
      this.prevStep = this.currentStep;
      this.currentStep = next;
      this.stepBlendStart = api && typeof api.stepStarted === 'number' ? api.stepStarted : 0;
    }
  },

  draw(api, t) {
    const el = this.el;
    if (!el.shutter) return;

    const u = ((t % this.PERIOD) + this.PERIOD) % this.PERIOD;
    // Time since most recent impact (handles wrap seamlessly)
    const tauImpact = u >= this.IMPACT_AT ? u - this.IMPACT_AT : u + (this.PERIOD - this.IMPACT_AT);

    // Smooth step 2 reveal factor (vibration marks & sustained emphasis)
    const stepStarted = api && typeof api.stepStarted === 'number' ? api.stepStarted : 0;
    const rawBlend = this._smoothstep(0, 0.55, t - stepStarted);
    const step2Factor = this.currentStep >= 2 ? rawBlend : (this.prevStep >= 2 ? 1 - rawBlend : 0);

    // ---- 1. LEFT: CAM, MALLET ARM, SPRING ----
    const camDeg = (u / this.PERIOD) * 360;
    el.cam.setAttribute('transform', 'translate(' + this.CAM_X + ' ' + this.CAM_Y + ') rotate(' + camDeg.toFixed(2) + ')');

    const malletDeg = this._malletAngle(u);
    el.malletArm.setAttribute('transform', 'translate(' + this.PIVOT_X + ' ' + this.PIVOT_Y + ') rotate(' + malletDeg.toFixed(2) + ')');

    // Spring stretches from wall anchor pin to moving pin on mallet handle
    const malletRad = (malletDeg * Math.PI) / 180;
    const pinX = this.PIVOT_X - this.SPRING_PIN_LOCAL_Y * Math.sin(malletRad);
    const pinY = this.PIVOT_Y + this.SPRING_PIN_LOCAL_Y * Math.cos(malletRad);
    el.springPath.setAttribute('d', this._buildSpringPath(this.SPRING_AX, this.SPRING_AY, pinX, pinY, 7));

    // ---- 2. LEFT: SHUTTER REBOUND, LATCH, IMPACT BURST ----
    let shutterRot = 0;
    let shutterDx = 0;
    let shutterDy = 0;
    let shutterSx = 1;
    let latchRot = 0;

    if (tauImpact < 1.85) {
      const env = Math.exp(-3.1 * tauImpact);
      const osc = Math.cos(13.8 * tauImpact);
      shutterRot = -5.6 * env * osc;
      shutterDx = -4.2 * env * Math.max(-0.3, osc);
      shutterDy = -2.2 * env * osc;
      // Brief hinged swing open revealing dark window gap
      const openWave = Math.max(0, Math.cos(9.2 * tauImpact)) * Math.exp(-2.8 * tauImpact);
      shutterSx = 1.0 - 0.12 * openWave;
      // Latch bar kicks sharply upward and clatters back
      latchRot = 38.0 * Math.exp(-4.6 * tauImpact) * Math.abs(Math.cos(11.0 * tauImpact));
    }
    el.shutter.setAttribute(
      'transform',
      'translate(334 572) translate(' + shutterDx.toFixed(2) + ' ' + shutterDy.toFixed(2) +
      ') rotate(' + shutterRot.toFixed(2) + ') scale(' + shutterSx.toFixed(3) + ' 1) translate(-334 -572)'
    );
    el.latch.setAttribute('transform', 'translate(636 638) rotate(' + latchRot.toFixed(2) + ')');

    // Orange knock shock arcs flare abruptly on impact, then disappear cleanly
    if (tauImpact < 0.56) {
      const s = tauImpact / 0.56;
      const op = Math.pow(1 - s, 1.5);
      const sc = 0.72 + 0.92 * Math.pow(s, 0.55);
      el.knockArcs.setAttribute('opacity', op.toFixed(3));
      el.knockArcs.setAttribute('transform', 'translate(618 566) scale(' + sc.toFixed(3) + ')');
      if (!this.lastPadState && tauImpact < 0.22) {
        el.strikerPad.setAttribute('fill', 'var(--sk-accent)');
        this.lastPadState = true;
      } else if (this.lastPadState && tauImpact >= 0.22) {
        el.strikerPad.setAttribute('fill', 'var(--sk-accent-soft)');
        this.lastPadState = false;
      }
    } else {
      el.knockArcs.setAttribute('opacity', '0');
      if (this.lastPadState) {
        el.strikerPad.setAttribute('fill', 'var(--sk-accent-soft)');
        this.lastPadState = false;
      }
    }

    // ---- 3. QUIET AMBIENT MOTION: WIND, TAG, LEAVES ----
    const windShift1 = ((t * 28) % 210) - 40;
    const windShift2 = ((t * 24 + 90) % 220) - 40;
    const windShift3 = ((t * 20 + 40) % 140) - 20;
    el.wind1.setAttribute('transform', 'translate(' + windShift1.toFixed(1) + ' ' + (Math.sin(t * 1.1) * 3).toFixed(1) + ')');
    el.wind1.setAttribute('opacity', (0.45 * Math.sin(Math.min(1, Math.max(0, (windShift1 + 40) / 210)) * Math.PI)).toFixed(2));
    el.wind2.setAttribute('transform', 'translate(' + windShift2.toFixed(1) + ' ' + (Math.cos(t * 0.9) * 3).toFixed(1) + ')');
    el.wind2.setAttribute('opacity', (0.42 * Math.sin(Math.min(1, Math.max(0, (windShift2 + 40) / 220)) * Math.PI)).toFixed(2));
    el.wind3.setAttribute('transform', 'translate(' + windShift3.toFixed(1) + ' 0)');
    el.wind3.setAttribute('opacity', (0.38 * Math.sin(Math.min(1, Math.max(0, (windShift3 + 20) / 140)) * Math.PI)).toFixed(2));

    const tagRot = 9 + Math.sin(t * 2.1) * 8 + Math.sin(t * 3.7) * 3;
    el.tagSwing.setAttribute('transform', 'translate(820 439) rotate(' + tagRot.toFixed(2) + ')');
    const leafRot = 2.5 + Math.sin(t * 1.7 + 0.6) * 4.5 + Math.cos(t * 2.9) * 1.8;
    el.leaves.setAttribute('transform', 'translate(0 -48) rotate(' + leafRot.toFixed(2) + ')');

    // ---- 4. LEFT DUST TRAY GRAINS (hop on knock, rest between strikes) ----
    for (let i = 0; i < this.leftGrains.length; i++) {
      const g = this.leftGrains[i];
      const hop = this._leftGrainHop(tauImpact, g);
      el.grainsLeftGroup.children[i].setAttribute(
        'transform',
        'translate(' + (g.x0 + hop.dx * 0.35).toFixed(1) + ' ' + (g.y0 + hop.dy).toFixed(1) +
        ') rotate(' + (hop.rot * 0.4).toFixed(1) + ')'
      );
    }

    // ---- 5. RIGHT: DRYER DRUM, MOTOR, BELT, ECCENTRIC WHEEL, SHAKER ROD ----
    const omegaUpper = 6.283; // 1.0 rev/s on eccentric pulley (6.3 shakes in one knock cycle!)
    const omegaMotor = omegaUpper * (38 / 18); // true no-slip belt ratio
    const thetaUpper = t * omegaUpper;
    const thetaMotor = t * omegaMotor;
    const upperDeg = (thetaUpper * 180) / Math.PI;
    const motorDeg = (thetaMotor * 180) / Math.PI;

    el.pulleyUpper.setAttribute('transform', 'translate(1364 598) rotate(' + upperDeg.toFixed(1) + ')');
    el.pulleyMotor.setAttribute('transform', 'translate(1352 706) rotate(' + motorDeg.toFixed(1) + ')');
    // Belt linear travel: v = omega * r
    const beltOffset = -(t * omegaUpper * 38) % 26;
    el.beltTread.setAttribute('stroke-dashoffset', beltOffset.toFixed(1));

    // Dryer subtle operational hum & spinning drum with tumbling laundry
    const dryerDy = Math.sin(t * 28.0) * 0.65;
    el.dryer.setAttribute('transform', 'translate(0 ' + dryerDy.toFixed(2) + ')');

    const drumDeg = (t * 68) % 360;
    el.drum.setAttribute('transform', 'translate(1143 624) rotate(' + drumDeg.toFixed(1) + ')');
    // Laundry tumbles gently inside drum
    const l1 = Math.sin(t * 1.9) * 14;
    const l2 = Math.cos(t * 2.3 + 1.0) * 16;
    const l3 = Math.sin(t * 2.7 + 2.1) * 14;
    el.laundry1.setAttribute('transform', 'rotate(' + l1.toFixed(1) + ')');
    el.laundry2.setAttribute('transform', 'rotate(' + l2.toFixed(1) + ')');
    el.laundry3.setAttribute('transform', 'rotate(' + l3.toFixed(1) + ')');

    // Off-center eccentric collar & pushrod driving loose sheet-metal panel
    const eccR = 11.0;
    const eccX = Math.cos(thetaUpper) * eccR;
    const eccY = Math.sin(thetaUpper) * eccR;
    el.eccCollar.setAttribute('cx', (1364 + eccX).toFixed(1));
    el.eccCollar.setAttribute('cy', (598 + eccY).toFixed(1));
    el.rodPinL.setAttribute('cx', (1390 + eccX).toFixed(1));
    el.rodPinL.setAttribute('cy', (598 + eccY * 0.25).toFixed(1));
    el.shakerRod.setAttribute('x', (1388 + eccX).toFixed(1));
    el.shakerRod.setAttribute('y', (592 + eccY * 0.22).toFixed(1));

    // ---- 6. RIGHT: LOOSE SHEET-METAL PANEL (relentless small rattles) ----
    const buzzA = Math.sin(t * 25.1);
    const buzzB = Math.cos(t * 37.7 + 0.8);
    const panelDx = eccX * 0.28 + buzzA * 2.1;
    const panelDy = eccY * 0.16 + buzzB * 1.6;
    const panelRot = Math.sin(t * 18.8 + 0.3) * 0.85 + eccY * 0.04;
    el.panel.setAttribute(
      'transform',
      'translate(1592 608) translate(' + panelDx.toFixed(2) + ' ' + panelDy.toFixed(2) +
      ') rotate(' + panelRot.toFixed(2) + ') translate(-1592 -608)'
    );

    // Two worn screws chatter softly in their loose holes
    el.screw2.setAttribute('transform', 'translate(1698 544) rotate(' + (Math.sin(t * 29.0) * 6).toFixed(1) + ')');
    el.screw3.setAttribute('transform', 'translate(1486 672) rotate(' + (Math.cos(t * 31.0) * 5).toFixed(1) + ')');

    // Step-2 textbook vibration lines highlight the continuous rattle while left rests
    el.rattleTicks.setAttribute('opacity', (step2Factor * (0.65 + 0.35 * Math.abs(Math.sin(t * 18.8)))).toFixed(2));
    const tickShift = Math.sin(t * 25.1) * 2.5;
    el.tickR1.setAttribute('transform', 'translate(' + tickShift.toFixed(1) + ' 0)');
    el.tickR2.setAttribute('transform', 'translate(' + (tickShift * 1.3).toFixed(1) + ' 0)');
    el.tickR3.setAttribute('transform', 'translate(' + (-tickShift).toFixed(1) + ' 0)');
    el.tickR4.setAttribute('transform', 'translate(' + (-tickShift * 1.3).toFixed(1) + ' 0)');

    // ---- 7. RIGHT DUST TRAY GRAINS (non-stop even bouncing) ----
    const energyGain = 1.0 + 0.18 * step2Factor;
    for (let i = 0; i < this.rightGrains.length; i++) {
      const g = this.rightGrains[i];
      const wave = Math.abs(Math.sin(t * g.speed + g.phase));
      const bounce = -Math.pow(wave, 0.72) * (9.5 + 10.5 * g.amp) * energyGain;
      const jitterX = Math.sin(t * (g.speed * 1.4) + g.phase * 2.1) * 2.6;
      const rot = Math.sin(t * g.speed + g.phase) * 42;
      el.grainsRightGroup.children[i].setAttribute(
        'transform',
        'translate(' + (g.x0 + jitterX).toFixed(1) + ' ' + (g.y0 + bounce).toFixed(1) +
        ') rotate(' + rot.toFixed(1) + ')'
      );
    }
  },

  dispose() {
    this.el = null;
    this.leftGrains = null;
    this.rightGrains = null;
  },
});

JSON
FILE: layout.json
{
  "p1": { "x": 108, "y": 252, "w": 720 },
  "remember": { "x": 918, "y": 248, "w": 884, "plate": true }
}
