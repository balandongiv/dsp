JavaScript
FILE: scene.svg.js
const ART = `
<svg id="why-motor-case-svg" viewBox="0 236 1920 628" width="1920" height="628" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="Schematic electric motor test rig with vibration and sound traces beside an eight-drawer cabinet">
  <defs>
    <clipPath id="why-motor-case-fan-clip">
      <rect x="220" y="556" width="54" height="116" rx="8"/>
    </clipPath>
    <clipPath id="why-motor-case-rotor-clip">
      <rect x="314" y="586" width="120" height="56" rx="3"/>
    </clipPath>
    <clipPath id="why-motor-case-shaft-clip">
      <rect x="222" y="603" width="602" height="22"/>
    </clipPath>
    <clipPath id="why-motor-case-coupling-clip">
      <rect x="520" y="576" width="22" height="76" rx="3"/>
    </clipPath>
    <clipPath id="why-motor-case-load-clip">
      <circle cx="742" cy="614" r="46"/>
    </clipPath>
    <clipPath id="why-motor-case-vib-screen-clip">
      <rect x="886" y="518" width="302" height="62" rx="6"/>
    </clipPath>
    <clipPath id="why-motor-case-snd-screen-clip">
      <rect x="886" y="616" width="302" height="62" rx="6"/>
    </clipPath>
    <clipPath id="why-motor-case-vib-reveal">
      <rect id="why-motor-case-vib-reveal-rect" x="886" y="518" width="140" height="62"/>
    </clipPath>
    <clipPath id="why-motor-case-snd-reveal">
      <rect id="why-motor-case-snd-reveal-rect" x="886" y="616" width="140" height="62"/>
    </clipPath>
    <clipPath id="why-motor-case-drawer-clip">
      <rect x="1340" y="554" width="218" height="148"/>
    </clipPath>
  </defs>

  <g id="why-motor-case-room">
    <rect x="0" y="758" width="1920" height="72" fill="var(--sk-pale)"/>
    <line x1="0" y1="758" x2="1920" y2="758" stroke="var(--sk-pale-border)" stroke-width="2.5"/>
    <line x1="0" y1="774" x2="1920" y2="774" stroke="var(--sk-pale-border)" stroke-width="1.5"/>
    <rect x="0" y="830" width="1920" height="34" fill="var(--sk-pale-strong)"/>
    <line x1="0" y1="830" x2="1920" y2="830" stroke="var(--sk-pale-border)" stroke-width="3"/>
    <line x1="1276" y1="758" x2="1276" y2="830" stroke="var(--sk-pale-border)" stroke-width="2"/>
    <line x1="360" y1="830" x2="310" y2="864" stroke="var(--sk-pale-border)" stroke-width="2"/>
    <line x1="784" y1="830" x2="776" y2="864" stroke="var(--sk-pale-border)" stroke-width="2"/>
    <line x1="1264" y1="830" x2="1274" y2="864" stroke="var(--sk-pale-border)" stroke-width="2"/>
    <line x1="1688" y1="830" x2="1736" y2="864" stroke="var(--sk-pale-border)" stroke-width="2"/>
  </g>

  <g id="why-motor-case-shadows">
    <ellipse cx="672" cy="841" rx="574" ry="9" fill="var(--sk-navy)" opacity="0.09"/>
    <ellipse cx="1566" cy="842" rx="262" ry="9" fill="var(--sk-navy)" opacity="0.1"/>
  </g>

  <g id="why-motor-case-bench-frame">
    <rect x="136" y="746" width="1072" height="16" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="3"/>
    <rect x="174" y="808" width="1002" height="12" fill="var(--sk-pale-strong)" stroke="var(--sk-blue-line)" stroke-width="2.5"/>
    <line x1="174" y1="813" x2="1176" y2="813" stroke="var(--sk-pale-border)" stroke-width="2"/>

    <rect x="140" y="746" width="34" height="82" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="4" stroke-linejoin="round"/>
    <rect x="140" y="746" width="12" height="82" fill="var(--sk-pale)"/>
    <polygon points="174,762 214,762 174,798" fill="var(--sk-pale)" stroke="var(--sk-blue-line)" stroke-width="2.5" stroke-linejoin="round"/>
    <circle cx="183" cy="770" r="2.6" fill="var(--sk-navy)"/>
    <circle cx="198" cy="770" r="2.6" fill="var(--sk-navy)"/>
    <circle cx="183" cy="784" r="2.6" fill="var(--sk-navy)"/>
    <rect x="134" y="822" width="46" height="8" rx="2" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="2.5"/>
    <rect x="128" y="830" width="58" height="9" rx="3" fill="var(--sk-blue-deep)" stroke="var(--sk-navy)" stroke-width="3"/>

    <rect x="768" y="746" width="32" height="82" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="4" stroke-linejoin="round"/>
    <rect x="768" y="746" width="11" height="82" fill="var(--sk-pale)"/>
    <polygon points="768,762 732,762 768,796" fill="var(--sk-pale)" stroke="var(--sk-blue-line)" stroke-width="2.5" stroke-linejoin="round"/>
    <polygon points="800,762 836,762 800,796" fill="var(--sk-pale)" stroke="var(--sk-blue-line)" stroke-width="2.5" stroke-linejoin="round"/>
    <circle cx="756" cy="771" r="2.5" fill="var(--sk-navy)"/>
    <circle cx="812" cy="771" r="2.5" fill="var(--sk-navy)"/>
    <rect x="762" y="822" width="44" height="8" rx="2" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="2.5"/>
    <rect x="756" y="830" width="56" height="9" rx="3" fill="var(--sk-blue-deep)" stroke="var(--sk-navy)" stroke-width="3"/>

    <rect x="1170" y="746" width="34" height="82" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="4" stroke-linejoin="round"/>
    <rect x="1170" y="746" width="12" height="82" fill="var(--sk-pale)"/>
    <polygon points="1170,762 1130,762 1170,798" fill="var(--sk-pale)" stroke="var(--sk-blue-line)" stroke-width="2.5" stroke-linejoin="round"/>
    <circle cx="1161" cy="770" r="2.6" fill="var(--sk-navy)"/>
    <circle cx="1146" cy="770" r="2.6" fill="var(--sk-navy)"/>
    <circle cx="1161" cy="784" r="2.6" fill="var(--sk-navy)"/>
    <rect x="1164" y="822" width="46" height="8" rx="2" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="2.5"/>
    <rect x="1158" y="830" width="58" height="9" rx="3" fill="var(--sk-blue-deep)" stroke="var(--sk-navy)" stroke-width="3"/>
  </g>

  <g id="why-motor-case-bench-top">
    <rect x="108" y="716" width="1128" height="30" rx="5" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="4.5" stroke-linejoin="round"/>
    <rect x="110" y="726" width="1124" height="18" rx="2" fill="var(--sk-pale-strong)"/>
    <line x1="112" y1="726" x2="1232" y2="726" stroke="var(--sk-blue-line)" stroke-width="2.5"/>
    <line x1="120" y1="734" x2="1224" y2="734" stroke="var(--sk-pale-border)" stroke-width="2"/>
    <rect x="108" y="716" width="1128" height="30" rx="5" fill="none" stroke="var(--sk-navy)" stroke-width="4.5"/>
    <circle cx="130" cy="735" r="3" fill="var(--sk-navy)"/>
    <circle cx="316" cy="735" r="3" fill="var(--sk-navy)"/>
    <circle cx="516" cy="735" r="3" fill="var(--sk-navy)"/>
    <circle cx="716" cy="735" r="3" fill="var(--sk-navy)"/>
    <circle cx="916" cy="735" r="3" fill="var(--sk-navy)"/>
    <circle cx="1116" cy="735" r="3" fill="var(--sk-navy)"/>
    <circle cx="1214" cy="735" r="3" fill="var(--sk-navy)"/>
  </g>

  <g id="why-motor-case-baseplate">
    <rect x="202" y="710" width="38" height="6" rx="2" fill="var(--sk-blue-deep)" stroke="var(--sk-navy)" stroke-width="2"/>
    <rect x="466" y="710" width="38" height="6" rx="2" fill="var(--sk-blue-deep)" stroke="var(--sk-navy)" stroke-width="2"/>
    <rect x="780" y="710" width="38" height="6" rx="2" fill="var(--sk-blue-deep)" stroke="var(--sk-navy)" stroke-width="2"/>
    <rect x="198" y="694" width="626" height="18" rx="4" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="4" stroke-linejoin="round"/>
    <rect x="202" y="696" width="618" height="7" fill="var(--sk-pale)"/>
    <line x1="202" y1="703" x2="820" y2="703" stroke="var(--sk-blue-line)" stroke-width="2"/>
    <rect x="218" y="688" width="12" height="6" rx="1" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="2"/>
    <rect x="288" y="688" width="12" height="6" rx="1" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="2"/>
    <rect x="448" y="688" width="12" height="6" rx="1" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="2"/>
    <rect x="572" y="688" width="12" height="6" rx="1" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="2"/>
    <rect x="652" y="688" width="12" height="6" rx="1" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="2"/>
    <rect x="794" y="688" width="12" height="6" rx="1" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="2"/>
  </g>

  <g id="why-motor-case-fan-shroud">
    <path d="M282 544 L240 544 C222 544 212 558 212 578 L212 650 C212 670 222 684 240 684 L282 684 Z" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="4" stroke-linejoin="round"/>
    <path d="M280 547 L240 547 C225 547 216 559 216 576 L216 614 L280 614 Z" fill="var(--sk-pale)"/>
    <rect x="220" y="556" width="54" height="116" rx="8" fill="var(--sk-blue-deep)"/>
  </g>

  <g id="why-motor-case-fan-blades" clip-path="url(#why-motor-case-fan-clip)">
    <rect x="234" y="598" width="26" height="32" rx="4" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="2"/>
    <rect id="why-motor-case-fan-b0" x="226" y="560" width="42" height="12" rx="4" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="2"/>
    <rect id="why-motor-case-fan-b1" x="226" y="582" width="42" height="12" rx="4" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="2"/>
    <rect id="why-motor-case-fan-b2" x="226" y="608" width="42" height="12" rx="4" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="2"/>
    <rect id="why-motor-case-fan-b3" x="226" y="632" width="42" height="12" rx="4" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="2"/>
    <rect id="why-motor-case-fan-b4" x="226" y="654" width="42" height="12" rx="4" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="2"/>
  </g>

  <g id="why-motor-case-fan-grille">
    <rect x="220" y="556" width="54" height="116" rx="8" fill="none" stroke="var(--sk-navy)" stroke-width="3"/>
    <line x1="220" y1="576" x2="274" y2="576" stroke="var(--sk-pale-strong)" stroke-width="4"/>
    <line x1="220" y1="595" x2="274" y2="595" stroke="var(--sk-pale-strong)" stroke-width="4"/>
    <line x1="220" y1="633" x2="274" y2="633" stroke="var(--sk-pale-strong)" stroke-width="4"/>
    <line x1="220" y1="652" x2="274" y2="652" stroke="var(--sk-pale-strong)" stroke-width="4"/>
    <circle cx="277" cy="554" r="3" fill="var(--sk-navy)"/>
    <circle cx="277" cy="674" r="3" fill="var(--sk-navy)"/>
  </g>

  <g id="why-motor-case-motor-body">
    <rect x="304" y="676" width="38" height="18" rx="3" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="3.5"/>
    <rect x="406" y="676" width="38" height="18" rx="3" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="3.5"/>
    <rect x="315" y="670" width="12" height="6" rx="1" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="2"/>
    <rect x="421" y="670" width="12" height="6" rx="1" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="2"/>

    <rect x="294" y="534" width="160" height="154" rx="10" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="4.5" stroke-linejoin="round"/>
    <path d="M282 544 L298 544 L298 684 L282 684 C276 684 274 676 274 666 L274 562 C274 552 276 544 282 544 Z" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="4"/>
    <path d="M450 544 L466 544 C474 544 478 552 478 564 L478 664 C478 676 474 684 466 684 L450 684 Z" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="4"/>
    <line x1="298" y1="543" x2="450" y2="543" stroke="var(--sk-blue-line)" stroke-width="2.5"/>
    <line x1="298" y1="551" x2="450" y2="551" stroke="var(--sk-pale-border)" stroke-width="2"/>
    <line x1="298" y1="676" x2="450" y2="676" stroke="var(--sk-blue-line)" stroke-width="2.5"/>
    <line x1="298" y1="683" x2="450" y2="683" stroke="var(--sk-pale-border)" stroke-width="2"/>
    <circle cx="286" cy="558" r="3" fill="var(--sk-navy)"/>
    <circle cx="286" cy="670" r="3" fill="var(--sk-navy)"/>
    <circle cx="464" cy="558" r="3" fill="var(--sk-navy)"/>
    <circle cx="464" cy="670" r="3" fill="var(--sk-navy)"/>

    <rect x="304" y="510" width="52" height="24" rx="4" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="3.5"/>
    <rect x="304" y="510" width="52" height="8" rx="2" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="2.5"/>
    <circle cx="312" cy="514" r="2" fill="var(--sk-navy)"/>
    <circle cx="348" cy="514" r="2" fill="var(--sk-navy)"/>
    <rect x="356" y="516" width="8" height="12" rx="2" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="2"/>

    <rect x="380" y="522" width="12" height="12" rx="2" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="2.5"/>
    <circle cx="386" cy="514" r="9" fill="none" stroke="var(--sk-navy)" stroke-width="3.5"/>
    <circle cx="386" cy="514" r="4" fill="var(--sk-card)"/>
  </g>

  <g id="why-motor-case-motor-cutaway">
    <rect x="304" y="555" width="140" height="118" rx="6" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="3.5"/>
    <rect x="308" y="559" width="132" height="12" fill="var(--sk-pale-strong)" stroke="var(--sk-blue-line)" stroke-width="2"/>
    <rect x="308" y="657" width="132" height="12" fill="var(--sk-pale-strong)" stroke="var(--sk-blue-line)" stroke-width="2"/>

    <rect x="322" y="571" width="14" height="12" fill="var(--sk-pale-strong)" stroke="var(--sk-blue-line)" stroke-width="1.8"/>
    <rect x="345" y="571" width="14" height="12" fill="var(--sk-pale-strong)" stroke="var(--sk-blue-line)" stroke-width="1.8"/>
    <rect x="368" y="571" width="14" height="12" fill="var(--sk-pale-strong)" stroke="var(--sk-blue-line)" stroke-width="1.8"/>
    <rect x="391" y="571" width="14" height="12" fill="var(--sk-pale-strong)" stroke="var(--sk-blue-line)" stroke-width="1.8"/>
    <rect x="414" y="571" width="14" height="12" fill="var(--sk-pale-strong)" stroke="var(--sk-blue-line)" stroke-width="1.8"/>

    <rect x="322" y="645" width="14" height="12" fill="var(--sk-pale-strong)" stroke="var(--sk-blue-line)" stroke-width="1.8"/>
    <rect x="345" y="645" width="14" height="12" fill="var(--sk-pale-strong)" stroke="var(--sk-blue-line)" stroke-width="1.8"/>
    <rect x="368" y="645" width="14" height="12" fill="var(--sk-pale-strong)" stroke="var(--sk-blue-line)" stroke-width="1.8"/>
    <rect x="391" y="645" width="14" height="12" fill="var(--sk-pale-strong)" stroke="var(--sk-blue-line)" stroke-width="1.8"/>
    <rect x="414" y="645" width="14" height="12" fill="var(--sk-pale-strong)" stroke="var(--sk-blue-line)" stroke-width="1.8"/>

    <path d="M312 581 C308 570 315 562 326 565 L422 565 C433 562 440 570 436 581" fill="none" stroke="var(--sk-blue-band)" stroke-width="6" stroke-linecap="round"/>
    <path d="M312 647 C308 658 315 666 326 663 L422 663 C433 666 440 658 436 647" fill="none" stroke="var(--sk-blue-band)" stroke-width="6" stroke-linecap="round"/>
    <rect x="336" y="571" width="9" height="10" rx="2" fill="var(--sk-blue-mid)"/>
    <rect x="359" y="571" width="9" height="10" rx="2" fill="var(--sk-blue-mid)"/>
    <rect x="382" y="571" width="9" height="10" rx="2" fill="var(--sk-blue-mid)"/>
    <rect x="405" y="571" width="9" height="10" rx="2" fill="var(--sk-blue-mid)"/>
    <rect x="336" y="647" width="9" height="10" rx="2" fill="var(--sk-blue-mid)"/>
    <rect x="359" y="647" width="9" height="10" rx="2" fill="var(--sk-blue-mid)"/>
    <rect x="382" y="647" width="9" height="10" rx="2" fill="var(--sk-blue-mid)"/>
    <rect x="405" y="647" width="9" height="10" rx="2" fill="var(--sk-blue-mid)"/>
  </g>

  <g id="why-motor-case-rotor">
    <rect x="314" y="586" width="120" height="56" rx="3" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="3"/>
    <rect x="314" y="586" width="10" height="56" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="2.5"/>
    <rect x="424" y="586" width="10" height="56" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="2.5"/>
    <g clip-path="url(#why-motor-case-rotor-clip)">
      <line id="why-motor-case-rbar-0" x1="324" y1="594" x2="424" y2="594" stroke="var(--sk-blue-mid)" stroke-width="5"/>
      <line id="why-motor-case-rbar-1" x1="324" y1="604" x2="424" y2="604" stroke="var(--sk-blue-mid)" stroke-width="5"/>
      <line id="why-motor-case-rbar-2" x1="324" y1="614" x2="424" y2="614" stroke="var(--sk-blue-mid)" stroke-width="5"/>
      <line id="why-motor-case-rbar-3" x1="324" y1="624" x2="424" y2="624" stroke="var(--sk-blue-mid)" stroke-width="5"/>
      <line id="why-motor-case-rbar-4" x1="324" y1="634" x2="424" y2="634" stroke="var(--sk-blue-mid)" stroke-width="5"/>
      <line id="why-motor-case-rbar-5" x1="324" y1="644" x2="424" y2="644" stroke="var(--sk-blue-mid)" stroke-width="5"/>
    </g>
  </g>

  <g id="why-motor-case-shaft">
    <rect x="476" y="603" width="212" height="22" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="3.5"/>
    <rect x="476" y="616" width="212" height="9" fill="var(--sk-pale-strong)"/>
    <rect x="804" y="605" width="20" height="18" rx="3" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="3.5"/>
    <rect x="804" y="616" width="20" height="6" fill="var(--sk-pale-strong)"/>
    <g clip-path="url(#why-motor-case-shaft-clip)">
      <g id="why-motor-case-shaft-keys">
        <rect x="480" y="606" width="16" height="4" rx="1" fill="var(--sk-blue-line)"/>
        <rect x="568" y="606" width="16" height="4" rx="1" fill="var(--sk-blue-line)"/>
        <rect x="658" y="606" width="16" height="4" rx="1" fill="var(--sk-blue-line)"/>
        <rect x="806" y="608" width="14" height="3.5" rx="1" fill="var(--sk-blue-line)"/>
      </g>
    </g>
    <rect x="478" y="596" width="10" height="36" rx="2" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="2.5"/>
  </g>

  <g id="why-motor-case-coupling">
    <rect x="498" y="576" width="22" height="76" rx="4" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="3.5"/>
    <rect x="498" y="576" width="22" height="24" rx="3" fill="var(--sk-pale)"/>
    <rect x="542" y="576" width="22" height="76" rx="4" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="3.5"/>
    <rect x="542" y="576" width="22" height="24" rx="3" fill="var(--sk-pale)"/>
    <rect x="520" y="576" width="22" height="76" rx="2" fill="var(--sk-blue-deep)" stroke="var(--sk-navy)" stroke-width="3"/>
    <g clip-path="url(#why-motor-case-coupling-clip)">
      <rect id="why-motor-case-ctooth-0" x="521" y="580" width="20" height="10" rx="2" fill="var(--sk-blue-mid)"/>
      <rect id="why-motor-case-ctooth-1" x="521" y="598" width="20" height="10" rx="2" fill="var(--sk-blue-band)"/>
      <rect id="why-motor-case-ctooth-2" x="521" y="616" width="20" height="10" rx="2" fill="var(--sk-blue-mid)"/>
      <rect id="why-motor-case-ctooth-3" x="521" y="634" width="20" height="10" rx="2" fill="var(--sk-blue-band)"/>
      <rect id="why-motor-case-ctooth-4" x="521" y="652" width="20" height="10" rx="2" fill="var(--sk-blue-mid)"/>
    </g>
    <circle cx="509" cy="586" r="3" fill="var(--sk-navy)"/>
    <circle cx="509" cy="642" r="3" fill="var(--sk-navy)"/>
    <circle cx="553" cy="586" r="3" fill="var(--sk-navy)"/>
    <circle cx="553" cy="642" r="3" fill="var(--sk-navy)"/>
  </g>

  <g id="why-motor-case-bearing-block">
    <path d="M582 694 L582 676 L592 672 L592 606 C592 586 604 574 620 574 C636 574 648 586 648 606 L648 672 L658 676 L658 694 Z" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="4" stroke-linejoin="round"/>
    <path d="M594 606 C594 588 606 576 620 576 C634 576 646 588 646 606 L646 614 L594 614 Z" fill="var(--sk-pale)"/>
    <line x1="592" y1="614" x2="648" y2="614" stroke="var(--sk-navy)" stroke-width="2.5"/>
    <rect x="615" y="562" width="10" height="12" rx="2" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="2.5"/>
    <rect x="617" y="556" width="6" height="6" rx="1" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="2"/>
    <rect x="598" y="582" width="7" height="7" rx="1" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="2"/>
    <rect x="635" y="582" width="7" height="7" rx="1" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="2"/>
    <circle cx="620" cy="614" r="22" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="3"/>
    <circle cx="620" cy="614" r="14" fill="var(--sk-pale)" stroke="var(--sk-blue-line)" stroke-width="2.5"/>
    <circle cx="620" cy="614" r="7" fill="var(--sk-blue-band)"/>
    <circle cx="620" cy="596" r="2.8" fill="var(--sk-blue-mid)"/>
    <circle cx="636" cy="606" r="2.8" fill="var(--sk-blue-mid)"/>
    <circle cx="636" cy="622" r="2.8" fill="var(--sk-blue-mid)"/>
    <circle cx="620" cy="632" r="2.8" fill="var(--sk-blue-mid)"/>
    <circle cx="604" cy="622" r="2.8" fill="var(--sk-blue-mid)"/>
    <circle cx="604" cy="606" r="2.8" fill="var(--sk-blue-mid)"/>
  </g>

  <g id="why-motor-case-load-unit">
    <rect x="692" y="676" width="26" height="18" rx="3" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="3.5"/>
    <rect x="766" y="676" width="26" height="18" rx="3" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="3.5"/>
    <rect x="680" y="544" width="124" height="140" rx="14" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="4.5" stroke-linejoin="round"/>
    <rect x="684" y="628" width="116" height="52" rx="8" fill="var(--sk-pale-strong)"/>
    <line x1="688" y1="556" x2="796" y2="556" stroke="var(--sk-blue-line)" stroke-width="2.5"/>
    <line x1="688" y1="672" x2="796" y2="672" stroke="var(--sk-blue-line)" stroke-width="2.5"/>
    <rect x="716" y="534" width="52" height="10" rx="3" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="3"/>
    <line x1="726" y1="538" x2="726" y2="544" stroke="var(--sk-navy)" stroke-width="2"/>
    <line x1="742" y1="538" x2="742" y2="544" stroke="var(--sk-navy)" stroke-width="2"/>
    <line x1="758" y1="538" x2="758" y2="544" stroke="var(--sk-navy)" stroke-width="2"/>
    <circle cx="742" cy="614" r="46" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="3.5"/>
    <g id="why-motor-case-load-wheel" clip-path="url(#why-motor-case-load-clip)">
      <circle cx="742" cy="614" r="39" fill="var(--sk-pale-strong)" stroke="var(--sk-blue-line)" stroke-width="3"/>
      <line x1="742" y1="575" x2="742" y2="653" stroke="var(--sk-blue-mid)" stroke-width="6"/>
      <line x1="703" y1="614" x2="781" y2="614" stroke="var(--sk-blue-mid)" stroke-width="6"/>
      <line x1="714" y1="586" x2="770" y2="642" stroke="var(--sk-blue-line)" stroke-width="4.5"/>
      <line x1="714" y1="642" x2="770" y2="586" stroke="var(--sk-blue-line)" stroke-width="4.5"/>
      <circle cx="742" cy="586" r="5" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2"/>
      <circle cx="742" cy="642" r="5" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2"/>
      <circle cx="714" cy="614" r="5" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2"/>
      <circle cx="770" cy="614" r="5" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2"/>
      <circle cx="742" cy="614" r="13" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="3"/>
      <rect x="739" y="601" width="6" height="8" rx="1" fill="var(--sk-card)"/>
    </g>
    <circle cx="691" cy="558" r="2.8" fill="var(--sk-navy)"/>
    <circle cx="793" cy="558" r="2.8" fill="var(--sk-navy)"/>
    <circle cx="691" cy="668" r="2.8" fill="var(--sk-navy)"/>
    <circle cx="793" cy="668" r="2.8" fill="var(--sk-navy)"/>
  </g>

  <g id="why-motor-case-rotation-arrow">
    <path d="M808 584 A32 32 0 0 1 834 614 A32 32 0 0 1 816 642" fill="none" stroke="var(--sk-navy)" stroke-width="3.5" stroke-linecap="round"/>
    <polygon points="810,646 824,644 816,633" fill="var(--sk-navy)"/>
  </g>

  <g id="why-motor-case-accelerometer">
    <rect x="424" y="527" width="20" height="7" rx="1" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="2.5"/>
    <rect x="426" y="509" width="16" height="18" rx="3" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="3"/>
    <rect x="426" y="516" width="16" height="5" fill="var(--sk-accent)"/>
    <rect x="430" y="500" width="8" height="9" rx="2" fill="var(--sk-blue-deep)" stroke="var(--sk-navy)" stroke-width="2"/>
  </g>

  <g id="why-motor-case-sound-waves">
    <path id="why-motor-case-wave-0" d="M312 528 A26 26 0 0 0 302 548" fill="none" stroke="var(--sk-blue-line)" stroke-width="3" stroke-linecap="round"/>
    <path id="why-motor-case-wave-1" d="M300 520 A38 38 0 0 0 288 548" fill="none" stroke="var(--sk-blue-line)" stroke-width="3" stroke-linecap="round"/>
    <path id="why-motor-case-wave-2" d="M288 512 A50 50 0 0 0 274 548" fill="none" stroke="var(--sk-blue-line)" stroke-width="3" stroke-linecap="round"/>
  </g>

  <g id="why-motor-case-mic-stand">
    <rect x="122" y="706" width="66" height="10" rx="4" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="3.5"/>
    <rect x="130" y="700" width="50" height="6" rx="2" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="2.5"/>
    <rect x="150" y="518" width="10" height="182" rx="2" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="3"/>
    <rect x="145" y="604" width="20" height="14" rx="3" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="2.5"/>
    <circle cx="155" cy="516" r="10" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="3"/>
    <circle cx="155" cy="516" r="4" fill="var(--sk-card)"/>
    <line x1="120" y1="523" x2="256" y2="498" stroke="var(--sk-navy)" stroke-width="8" stroke-linecap="round"/>
    <line x1="120" y1="523" x2="256" y2="498" stroke="var(--sk-pale)" stroke-width="3.5" stroke-linecap="round"/>
    <rect x="114" y="514" width="14" height="18" rx="4" fill="var(--sk-blue-deep)" stroke="var(--sk-navy)" stroke-width="2.5" transform="rotate(-10 121 523)"/>

    <g transform="translate(260 510) rotate(20)">
      <rect x="-12" y="-14" width="24" height="28" rx="12" fill="none" stroke="var(--sk-blue-line)" stroke-width="2.5"/>
      <rect x="-44" y="-8" width="54" height="16" rx="6" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="3"/>
      <rect x="-48" y="-6" width="8" height="12" rx="2" fill="var(--sk-blue-deep)" stroke="var(--sk-navy)" stroke-width="2"/>
      <ellipse cx="14" cy="0" rx="13" ry="12" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="3.5"/>
      <line x1="6" y1="-9" x2="6" y2="9" stroke="var(--sk-blue-line)" stroke-width="2"/>
      <line x1="13" y1="-11" x2="13" y2="11" stroke="var(--sk-blue-line)" stroke-width="2"/>
      <line x1="20" y1="-9" x2="20" y2="9" stroke="var(--sk-blue-line)" stroke-width="2"/>
      <line x1="3" y1="-4" x2="25" y2="-4" stroke="var(--sk-pale-border)" stroke-width="1.8"/>
      <line x1="3" y1="4" x2="25" y2="4" stroke="var(--sk-pale-border)" stroke-width="1.8"/>
      <rect x="2" y="-9" width="4" height="18" fill="var(--sk-accent)"/>
    </g>
  </g>

  <g id="why-motor-case-cables">
    <path id="why-motor-case-cable-vib" d="M434 500 C434 480 478 480 534 480 L784 480 C816 480 818 549 838 549" fill="none" stroke="var(--sk-navy)" stroke-width="4.5" stroke-linecap="round"/>
    <path d="M434 500 C434 480 478 480 534 480 L784 480 C816 480 818 549 838 549" fill="none" stroke="var(--sk-blue-line)" stroke-width="1.8" stroke-linecap="round"/>

    <path id="why-motor-case-cable-snd" d="M214 494 C180 492 167 516 167 556 L167 698 C167 724 176 729 204 729 L810 729 C826 729 828 708 828 674 C828 656 832 650 838 650" fill="none" stroke="var(--sk-navy)" stroke-width="4.5" stroke-linecap="round"/>
    <path d="M214 494 C180 492 167 516 167 556 L167 698 C167 724 176 729 204 729 L810 729 C826 729 828 708 828 674 C828 656 832 650 838 650" fill="none" stroke="var(--sk-blue-mid)" stroke-width="1.8" stroke-linecap="round"/>

    <rect x="148" y="566" width="22" height="6" rx="2" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="2"/>
    <rect x="148" y="658" width="22" height="6" rx="2" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="2"/>
    <rect x="348" y="724" width="14" height="10" rx="2" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="2"/>
    <rect x="548" y="724" width="14" height="10" rx="2" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="2"/>
    <rect x="748" y="724" width="14" height="10" rx="2" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="2"/>
    <circle id="why-motor-case-pulse-vib" cx="434" cy="500" r="5" fill="var(--sk-accent)" stroke="var(--sk-card)" stroke-width="1.5"/>
    <circle id="why-motor-case-pulse-snd" cx="214" cy="494" r="5" fill="var(--sk-accent)" stroke="var(--sk-card)" stroke-width="1.5"/>
  </g>

  <g id="why-motor-case-recorder">
    <rect x="874" y="708" width="28" height="8" rx="3" fill="var(--sk-blue-deep)" stroke="var(--sk-navy)" stroke-width="2.5"/>
    <rect x="1172" y="708" width="28" height="8" rx="3" fill="var(--sk-blue-deep)" stroke="var(--sk-navy)" stroke-width="2.5"/>
    <path d="M978 488 L986 478 L1088 478 L1096 488" fill="none" stroke="var(--sk-navy)" stroke-width="4" stroke-linejoin="round"/>
    <rect x="852" y="488" width="370" height="220" rx="16" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="4.5" stroke-linejoin="round"/>
    <rect x="854" y="490" width="366" height="14" rx="8" fill="var(--sk-pale)"/>
    <rect x="866" y="504" width="342" height="190" rx="10" fill="var(--sk-pale)" stroke="var(--sk-blue-line)" stroke-width="2.5"/>

    <rect x="838" y="541" width="14" height="16" rx="3" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="3"/>
    <rect x="838" y="642" width="14" height="16" rx="3" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="3"/>

    <rect x="886" y="518" width="302" height="62" rx="6" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="3"/>
    <line x1="886" y1="534" x2="1188" y2="534" stroke="var(--sk-pale)" stroke-width="2"/>
    <line x1="886" y1="549" x2="1188" y2="549" stroke="var(--sk-pale-border)" stroke-width="1.5" stroke-dasharray="6 6"/>
    <line x1="886" y1="564" x2="1188" y2="564" stroke="var(--sk-pale)" stroke-width="2"/>
    <line x1="961" y1="518" x2="961" y2="580" stroke="var(--sk-pale)" stroke-width="2"/>
    <line x1="1037" y1="518" x2="1037" y2="580" stroke="var(--sk-pale)" stroke-width="2"/>
    <line x1="1113" y1="518" x2="1113" y2="580" stroke="var(--sk-pale)" stroke-width="2"/>

    <rect x="886" y="616" width="302" height="62" rx="6" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="3"/>
    <line x1="886" y1="632" x2="1188" y2="632" stroke="var(--sk-pale)" stroke-width="2"/>
    <line x1="886" y1="647" x2="1188" y2="647" stroke="var(--sk-pale-border)" stroke-width="1.5" stroke-dasharray="6 6"/>
    <line x1="886" y1="662" x2="1188" y2="662" stroke="var(--sk-pale)" stroke-width="2"/>
    <line x1="961" y1="616" x2="961" y2="678" stroke="var(--sk-pale)" stroke-width="2"/>
    <line x1="1037" y1="616" x2="1037" y2="678" stroke="var(--sk-pale)" stroke-width="2"/>
    <line x1="1113" y1="616" x2="1113" y2="678" stroke="var(--sk-pale)" stroke-width="2"/>

    <circle cx="904" cy="598" r="9" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="2.5"/>
    <line x1="904" y1="598" x2="909" y2="592" stroke="var(--sk-navy)" stroke-width="2.5" stroke-linecap="round"/>
    <circle cx="932" cy="598" r="9" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="2.5"/>
    <line x1="932" y1="598" x2="928" y2="592" stroke="var(--sk-navy)" stroke-width="2.5" stroke-linecap="round"/>
    <rect x="960" y="593" width="26" height="10" rx="3" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="2"/>
    <rect x="963" y="595" width="11" height="6" rx="1" fill="var(--sk-pale)"/>
    <circle id="why-motor-case-led" cx="1174" cy="598" r="5" fill="var(--sk-accent)" stroke="var(--sk-navy)" stroke-width="2"/>

    <circle cx="876" cy="514" r="2.2" fill="var(--sk-navy)"/>
    <circle cx="1198" cy="514" r="2.2" fill="var(--sk-navy)"/>
    <circle cx="876" cy="684" r="2.2" fill="var(--sk-navy)"/>
    <circle cx="1198" cy="684" r="2.2" fill="var(--sk-navy)"/>
  </g>

  <g id="why-motor-case-traces">
    <line id="why-motor-case-cursor-sync" x1="1026" y1="580" x2="1026" y2="616" stroke="var(--sk-accent)" stroke-width="2.5" stroke-dasharray="5 5"/>
    <g clip-path="url(#why-motor-case-vib-screen-clip)">
      <path id="why-motor-case-vib-bg" d="M886 549 L906 537 L926 560 L946 542 L966 556 L986 530 L1006 566 L1026 540 L1046 559 L1066 533 L1086 563 L1106 539 L1126 557 L1146 531 L1166 567 L1188 549" fill="none" stroke="var(--sk-pale-border)" stroke-width="2.5" stroke-linejoin="round" stroke-linecap="round"/>
      <g clip-path="url(#why-motor-case-vib-reveal)">
        <path id="why-motor-case-vib-fg" d="M886 549 L906 537 L926 560 L946 542 L966 556 L986 530 L1006 566 L1026 540 L1046 559 L1066 533 L1086 563 L1106 539 L1126 557 L1146 531 L1166 567 L1188 549" fill="none" stroke="var(--sk-blue-mid)" stroke-width="3.5" stroke-linejoin="round" stroke-linecap="round"/>
      </g>
      <line id="why-motor-case-cursor-vib" x1="1026" y1="518" x2="1026" y2="580" stroke="var(--sk-accent)" stroke-width="3.5"/>
      <circle id="why-motor-case-dot-vib" cx="1026" cy="540" r="6" fill="var(--sk-accent)" stroke="var(--sk-card)" stroke-width="2"/>
    </g>

    <g clip-path="url(#why-motor-case-snd-screen-clip)">
      <path id="why-motor-case-snd-bg" d="M886 647 L904 640 L922 655 L940 628 L958 666 L976 641 L994 654 L1012 630 L1030 665 L1048 637 L1066 657 L1084 629 L1102 664 L1120 640 L1138 655 L1156 631 L1174 662 L1188 647" fill="none" stroke="var(--sk-pale-border)" stroke-width="2.5" stroke-linejoin="round" stroke-linecap="round"/>
      <g clip-path="url(#why-motor-case-snd-reveal)">
        <path id="why-motor-case-snd-fg" d="M886 647 L904 640 L922 655 L940 628 L958 666 L976 641 L994 654 L1012 630 L1030 665 L1048 637 L1066 657 L1084 629 L1102 664 L1120 640 L1138 655 L1156 631 L1174 662 L1188 647" fill="none" stroke="var(--sk-navy)" stroke-width="3.5" stroke-linejoin="round" stroke-linecap="round"/>
      </g>
      <line id="why-motor-case-cursor-snd" x1="1026" y1="616" x2="1026" y2="678" stroke="var(--sk-accent)" stroke-width="3.5"/>
      <circle id="why-motor-case-dot-snd" cx="1026" cy="660" r="6" fill="var(--sk-accent)" stroke="var(--sk-card)" stroke-width="2"/>
    </g>
  </g>

  <g id="why-motor-case-cabinet">
    <path d="M1332 820 L1368 820 L1362 838 L1338 838 Z" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="3.5" stroke-linejoin="round"/>
    <path d="M1764 820 L1800 820 L1794 838 L1770 838 Z" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="3.5" stroke-linejoin="round"/>
    <rect x="1316" y="810" width="500" height="14" rx="3" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="4"/>
    <line x1="1320" y1="816" x2="1812" y2="816" stroke="var(--sk-pale-border)" stroke-width="2"/>

    <rect x="1320" y="486" width="492" height="324" rx="6" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="4.5" stroke-linejoin="round"/>
    <rect x="1312" y="472" width="508" height="16" rx="4" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="4"/>
    <line x1="1316" y1="479" x2="1816" y2="479" stroke="var(--sk-pale)" stroke-width="2.5"/>

    <path d="M1332 508 C1344 504 1354 509 1362 507 M1772 512 C1782 508 1794 514 1802 510 M1332 530 C1342 533 1352 529 1360 532" fill="none" stroke="var(--sk-pale-border)" stroke-width="2" stroke-linecap="round"/>
    <rect x="1336" y="556" width="460" height="250" rx="4" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="3"/>
    <rect x="1560" y="556" width="12" height="250" fill="var(--sk-pale)" stroke="var(--sk-blue-line)" stroke-width="2"/>
    <circle cx="1329" cy="496" r="2.2" fill="var(--sk-navy)"/>
    <circle cx="1803" cy="496" r="2.2" fill="var(--sk-navy)"/>
    <circle cx="1329" cy="802" r="2.2" fill="var(--sk-navy)"/>
    <circle cx="1803" cy="802" r="2.2" fill="var(--sk-navy)"/>
  </g>

  <g id="why-motor-case-drawers">
    <g id="why-motor-case-drawer-r1c1">
      <rect x="1344" y="562" width="210" height="54" rx="4" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="3"/>
      <rect x="1352" y="569" width="194" height="40" rx="3" fill="var(--sk-pale-strong)" stroke="var(--sk-blue-line)" stroke-width="2"/>
      <path d="M1358 581 C1382 577 1404 584 1424 580 M1484 598 C1502 595 1524 600 1540 597" fill="none" stroke="var(--sk-pale-border)" stroke-width="1.8" stroke-linecap="round"/>
      <path d="M1426 588 L1472 588 C1472 601 1426 601 1426 588 Z" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="2.5" stroke-linejoin="round"/>
      <line x1="1434" y1="588" x2="1464" y2="588" stroke="var(--sk-card)" stroke-width="2"/>
      <rect x="1429" y="573" width="40" height="10" rx="2" fill="var(--sk-card)" stroke="var(--sk-blue-line)" stroke-width="2"/>
    </g>

    <g id="why-motor-case-drawer-r1c2">
      <rect x="1578" y="562" width="210" height="54" rx="4" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="3"/>
      <rect x="1586" y="569" width="194" height="40" rx="3" fill="var(--sk-pale-strong)" stroke="var(--sk-blue-line)" stroke-width="2"/>
      <path d="M1592 584 C1616 580 1638 586 1656 582 M1712 599 C1734 595 1756 601 1772 598" fill="none" stroke="var(--sk-pale-border)" stroke-width="1.8" stroke-linecap="round"/>
      <path d="M1660 588 L1706 588 C1706 601 1660 601 1660 588 Z" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="2.5" stroke-linejoin="round"/>
      <rect x="1663" y="573" width="40" height="10" rx="2" fill="var(--sk-card)" stroke="var(--sk-blue-line)" stroke-width="2"/>
      <rect x="1742" y="573" width="30" height="15" rx="3" fill="var(--sk-accent-soft)" stroke="var(--sk-accent)" stroke-width="3"/>
    </g>

    <g id="why-motor-case-drawer-r2c1">
      <rect x="1344" y="624" width="210" height="54" rx="4" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="3"/>
      <rect x="1352" y="631" width="194" height="40" rx="3" fill="var(--sk-pale-strong)" stroke="var(--sk-blue-line)" stroke-width="2"/>
      <path d="M1360 644 C1382 641 1406 647 1424 643 M1480 660 C1502 657 1524 662 1538 659" fill="none" stroke="var(--sk-pale-border)" stroke-width="1.8" stroke-linecap="round"/>
      <path d="M1426 650 L1472 650 C1472 663 1426 663 1426 650 Z" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="2.5" stroke-linejoin="round"/>
      <rect x="1429" y="635" width="40" height="10" rx="2" fill="var(--sk-card)" stroke="var(--sk-blue-line)" stroke-width="2"/>
      <rect x="1508" y="635" width="30" height="15" rx="3" fill="var(--sk-accent-soft)" stroke="var(--sk-accent)" stroke-width="3"/>
    </g>

    <g id="why-motor-case-drawer-r2c2">
      <rect x="1578" y="624" width="210" height="54" rx="4" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="3"/>
      <rect x="1586" y="631" width="194" height="40" rx="3" fill="var(--sk-pale-strong)" stroke="var(--sk-blue-line)" stroke-width="2"/>
      <path d="M1594 646 C1616 642 1640 648 1658 644 M1712 661 C1732 657 1756 662 1770 659" fill="none" stroke="var(--sk-pale-border)" stroke-width="1.8" stroke-linecap="round"/>
      <path d="M1660 650 L1706 650 C1706 663 1660 663 1660 650 Z" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="2.5" stroke-linejoin="round"/>
      <rect x="1663" y="635" width="40" height="10" rx="2" fill="var(--sk-card)" stroke="var(--sk-blue-line)" stroke-width="2"/>
      <rect x="1742" y="635" width="30" height="15" rx="3" fill="var(--sk-accent-soft)" stroke="var(--sk-accent)" stroke-width="3"/>
    </g>

    <g id="why-motor-case-drawer-r3c2">
      <rect x="1578" y="686" width="210" height="54" rx="4" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="3"/>
      <rect x="1586" y="693" width="194" height="40" rx="3" fill="var(--sk-pale-strong)" stroke="var(--sk-blue-line)" stroke-width="2"/>
      <path d="M1594 708 C1614 704 1638 710 1656 706 M1710 723 C1730 720 1754 724 1768 721" fill="none" stroke="var(--sk-pale-border)" stroke-width="1.8" stroke-linecap="round"/>
      <path d="M1660 712 L1706 712 C1706 725 1660 725 1660 712 Z" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="2.5" stroke-linejoin="round"/>
      <rect x="1663" y="697" width="40" height="10" rx="2" fill="var(--sk-card)" stroke="var(--sk-blue-line)" stroke-width="2"/>
      <rect x="1742" y="697" width="30" height="15" rx="3" fill="var(--sk-accent-soft)" stroke="var(--sk-accent)" stroke-width="3"/>
    </g>

    <g id="why-motor-case-drawer-r4c1">
      <rect x="1344" y="748" width="210" height="54" rx="4" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="3"/>
      <rect x="1352" y="755" width="194" height="40" rx="3" fill="var(--sk-pale-strong)" stroke="var(--sk-blue-line)" stroke-width="2"/>
      <path d="M1358 769 C1382 766 1404 771 1424 767 M1480 785 C1502 782 1524 787 1540 784" fill="none" stroke="var(--sk-pale-border)" stroke-width="1.8" stroke-linecap="round"/>
      <path d="M1426 774 L1472 774 C1472 787 1426 787 1426 774 Z" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="2.5" stroke-linejoin="round"/>
      <rect x="1429" y="759" width="40" height="10" rx="2" fill="var(--sk-card)" stroke="var(--sk-blue-line)" stroke-width="2"/>
      <rect x="1508" y="759" width="30" height="15" rx="3" fill="var(--sk-accent-soft)" stroke="var(--sk-accent)" stroke-width="3"/>
    </g>

    <g id="why-motor-case-drawer-r4c2">
      <rect x="1578" y="748" width="210" height="54" rx="4" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="3"/>
      <rect x="1586" y="755" width="194" height="40" rx="3" fill="var(--sk-pale-strong)" stroke="var(--sk-blue-line)" stroke-width="2"/>
      <path d="M1594 770 C1616 766 1640 772 1658 768 M1712 786 C1734 782 1756 787 1770 784" fill="none" stroke="var(--sk-pale-border)" stroke-width="1.8" stroke-linecap="round"/>
      <path d="M1660 774 L1706 774 C1706 787 1660 787 1660 774 Z" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="2.5" stroke-linejoin="round"/>
      <rect x="1663" y="759" width="40" height="10" rx="2" fill="var(--sk-card)" stroke="var(--sk-blue-line)" stroke-width="2"/>
      <rect x="1742" y="759" width="30" height="15" rx="3" fill="var(--sk-accent-soft)" stroke="var(--sk-accent)" stroke-width="3"/>
    </g>
  </g>

  <g id="why-motor-case-active-drawer">
    <rect x="1344" y="686" width="210" height="54" rx="3" fill="var(--sk-blue-deep)"/>
    <rect x="1347" y="688" width="7" height="50" fill="var(--sk-pale-border)"/>
    <rect x="1544" y="688" width="7" height="50" fill="var(--sk-pale-border)"/>

    <g clip-path="url(#why-motor-case-drawer-clip)">
      <g id="why-motor-case-drawer-sheet" opacity="0" style="display:none">
        <path d="M1356 698 L1356 592 C1356 586 1360 582 1366 582 L1484 582 L1502 600 L1502 698 Z" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="3.5" stroke-linejoin="round"/>
        <path d="M1484 582 L1484 600 L1502 600 Z" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="2.5" stroke-linejoin="round"/>
        <rect x="1370" y="596" width="26" height="9" rx="2" fill="var(--sk-accent-soft)" stroke="var(--sk-accent)" stroke-width="2"/>
        <line x1="1370" y1="622" x2="1488" y2="622" stroke="var(--sk-pale)" stroke-width="2"/>
        <line x1="1370" y1="642" x2="1488" y2="642" stroke="var(--sk-pale-border)" stroke-width="1.5" stroke-dasharray="5 5"/>
        <line x1="1370" y1="662" x2="1488" y2="662" stroke="var(--sk-pale)" stroke-width="2"/>
        <line x1="1370" y1="682" x2="1488" y2="682" stroke="var(--sk-pale)" stroke-width="2"/>
        <path id="why-motor-case-sheet-trace" d="M1370 642 L1382 630 L1394 654 L1406 634 L1418 650 L1430 626 L1442 660 L1454 635 L1466 649 L1478 632 L1488 642" fill="none" stroke="var(--sk-blue-mid)" stroke-width="3" stroke-linecap="round" stroke-linejoin="round"/>
        <circle id="why-motor-case-sheet-dot" cx="1370" cy="642" r="4.5" fill="var(--sk-accent)" stroke="var(--sk-card)" stroke-width="1.5"/>
      </g>
    </g>

    <rect id="why-motor-case-drawer-shadow" x="1346" y="741" width="206" height="10" rx="2" fill="var(--sk-navy)" opacity="0"/>
    <g id="why-motor-case-active-drawer-front">
      <rect x="1344" y="686" width="210" height="54" rx="4" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="3"/>
      <rect x="1352" y="693" width="194" height="40" rx="3" fill="var(--sk-pale-strong)" stroke="var(--sk-blue-line)" stroke-width="2"/>
      <path d="M1360 706 C1382 703 1404 709 1422 705 M1480 722 C1502 719 1524 724 1538 721" fill="none" stroke="var(--sk-pale-border)" stroke-width="1.8" stroke-linecap="round"/>
      <path d="M1426 712 L1472 712 C1472 725 1426 725 1426 712 Z" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="2.5" stroke-linejoin="round"/>
      <rect x="1429" y="697" width="40" height="10" rx="2" fill="var(--sk-card)" stroke="var(--sk-blue-line)" stroke-width="2"/>
      <rect x="1508" y="697" width="30" height="15" rx="3" fill="var(--sk-accent-soft)" stroke="var(--sk-accent)" stroke-width="3"/>
    </g>
  </g>

  <g id="why-motor-case-labels">
    <rect x="326" y="758" width="288" height="54" rx="10" fill="var(--sk-card)" stroke="var(--sk-pale-border)" stroke-width="2.5"/>
    <text x="470" y="799" text-anchor="middle" font-family="inherit" font-size="40" font-weight="650" fill="var(--sk-navy)">One test rig</text>

    <rect x="860" y="758" width="256" height="54" rx="10" fill="var(--sk-card)" stroke="var(--sk-pale-border)" stroke-width="2.5"/>
    <text x="988" y="799" text-anchor="middle" font-family="inherit" font-size="40" font-weight="650" fill="var(--sk-navy)">Schematic</text>

    <rect x="1362" y="492" width="408" height="54" rx="10" fill="var(--sk-card)" stroke="var(--sk-pale-border)" stroke-width="2.5"/>
    <text x="1566" y="533" text-anchor="middle" font-family="inherit" font-size="40" font-weight="650" fill="var(--sk-navy)">Seven fault kinds</text>
  </g>
</svg>
`;

JavaScript
FILE: scene.js
Scene.register('why-motor-case', {
  _els: null,
  _step: 1,
  _lastT: 0,
  _stepT0: 0,

  _vibY(u) {
    const env = 0.72 + 0.28 * Math.sin(2 * Math.PI * 2.0 * u - 0.5);
    const val = 13.5 * Math.sin(2 * Math.PI * 5.2 * u)
      + 6.5 * Math.sin(2 * Math.PI * 12.5 * u + 0.6)
      + 3.0 * Math.cos(2 * Math.PI * 19.0 * u);
    return 549 - val * env * 0.96;
  },

  _sndY(u) {
    const env = 0.56 + 0.44 * Math.pow(Math.abs(Math.sin(Math.PI * 2.5 * u + 0.25)), 0.85);
    const val = 16.0 * Math.sin(2 * Math.PI * 7.8 * u + 0.9)
      + 5.5 * Math.sin(2 * Math.PI * 3.1 * u);
    return 647 - val * env * 0.95;
  },

  _sheetY(u) {
    const env = 0.68 + 0.32 * Math.sin(2 * Math.PI * 1.6 * u - 0.2);
    const val = 13.0 * Math.sin(2 * Math.PI * 4.6 * u + 0.2)
      + 5.0 * Math.sin(2 * Math.PI * 10.2 * u + 1.1);
    return 642 - val * env;
  },

  _buildPath(fn, x0, x1, steps) {
    let d = '';
    for (let i = 0; i <= steps; i++) {
      const u = i / steps;
      const x = x0 + (x1 - x0) * u;
      const y = fn(u);
      d += (i === 0 ? 'M' : 'L') + x.toFixed(1) + ' ' + y.toFixed(1) + ' ';
    }
    return d.trim();
  },

  _easeOutCubic(x) {
    const c = Math.max(0, Math.min(1, x));
    return 1 - Math.pow(1 - c, 3);
  },

  _easeInOutQuad(x) {
    const c = Math.max(0, Math.min(1, x));
    return c < 0.5 ? 2 * c * c : 1 - Math.pow(-2 * c + 2, 2) / 2;
  },

  setup(api) {
    const s = api.slide;
    if (!s) return;
    const q = (id) => s.querySelector('#' + id);

    this._els = {
      fanBlades: [],
      rotorBars: [],
      couplingTeeth: [],
      shaftKeys: q('why-motor-case-shaft-keys'),
      loadWheel: q('why-motor-case-load-wheel'),
      accel: q('why-motor-case-accelerometer'),
      waves: [
        q('why-motor-case-wave-0'),
        q('why-motor-case-wave-1'),
        q('why-motor-case-wave-2'),
      ],
      pulseVib: q('why-motor-case-pulse-vib'),
      pulseSnd: q('why-motor-case-pulse-snd'),
      cableVib: q('why-motor-case-cable-vib'),
      cableSnd: q('why-motor-case-cable-snd'),
      vibReveal: q('why-motor-case-vib-reveal-rect'),
      sndReveal: q('why-motor-case-snd-reveal-rect'),
      vibBg: q('why-motor-case-vib-bg'),
      vibFg: q('why-motor-case-vib-fg'),
      sndBg: q('why-motor-case-snd-bg'),
      sndFg: q('why-motor-case-snd-fg'),
      cursorSync: q('why-motor-case-cursor-sync'),
      cursorVib: q('why-motor-case-cursor-vib'),
      cursorSnd: q('why-motor-case-cursor-snd'),
      dotVib: q('why-motor-case-dot-vib'),
      dotSnd: q('why-motor-case-dot-snd'),
      led: q('why-motor-case-led'),
      sheet: q('why-motor-case-drawer-sheet'),
      sheetTrace: q('why-motor-case-sheet-trace'),
      sheetDot: q('why-motor-case-sheet-dot'),
      drawerFront: q('why-motor-case-active-drawer-front'),
      drawerShadow: q('why-motor-case-drawer-shadow'),
    };

    for (let i = 0; i < 5; i++) {
      this._els.fanBlades.push(q('why-motor-case-fan-b' + i));
    }
    for (let i = 0; i < 6; i++) {
      this._els.rotorBars.push(q('why-motor-case-rbar-' + i));
    }
    for (let i = 0; i < 5; i++) {
      this._els.couplingTeeth.push(q('why-motor-case-ctooth-' + i));
    }

    const vibD = this._buildPath(this._vibY.bind(this), 886, 1188, 96);
    const sndD = this._buildPath(this._sndY.bind(this), 886, 1188, 96);
    const sheetD = this._buildPath(this._sheetY.bind(this), 1370, 1488, 56);

    if (this._els.vibBg) this._els.vibBg.setAttribute('d', vibD);
    if (this._els.vibFg) this._els.vibFg.setAttribute('d', vibD);
    if (this._els.sndBg) this._els.sndBg.setAttribute('d', sndD);
    if (this._els.sndFg) this._els.sndFg.setAttribute('d', sndD);
    if (this._els.sheetTrace) this._els.sheetTrace.setAttribute('d', sheetD);

    this._vibLen = this._els.cableVib && this._els.cableVib.getTotalLength
      ? this._els.cableVib.getTotalLength()
      : 0;
    this._sndLen = this._els.cableSnd && this._els.cableSnd.getTotalLength
      ? this._els.cableSnd.getTotalLength()
      : 0;

    this._step = 1;
    this._lastT = 0;
    this._stepT0 = 0;
    this._hideSheet();
  },

  _hideSheet() {
    if (!this._els) return;
    if (this._els.sheet) {
      this._els.sheet.style.display = 'none';
      this._els.sheet.setAttribute('opacity', '0');
      this._els.sheet.setAttribute('transform', 'translate(0 0)');
    }
    if (this._els.drawerFront) {
      this._els.drawerFront.setAttribute('transform', 'translate(0 0)');
    }
    if (this._els.drawerShadow) {
      this._els.drawerShadow.setAttribute('opacity', '0');
      this._els.drawerShadow.setAttribute('transform', 'translate(0 0)');
    }
  },

  step(n, api) {
    const target = Math.max(1, Math.min(2, Number(n) || 1));
    const enteringStep2 = target === 2 && this._step !== 2;
    this._step = target;

    if (enteringStep2) {
      this._stepT0 = typeof api.stepStarted === 'number' ? api.stepStarted : this._lastT;
    }

    if (target === 1) {
      this._hideSheet();
    }
  },

  draw(api, t, dt) {
    const el = this._els;
    if (!el) return;
    this._lastT = t;

    const omega = 2.4;
    const phase = omega * t;

    if (el.loadWheel) {
      const deg = (phase * 180 / Math.PI) % 360;
      el.loadWheel.setAttribute('transform', 'rotate(' + deg.toFixed(2) + ' 742 614)');
    }

    const fanCount = el.fanBlades.length;
    for (let i = 0; i < fanCount; i++) {
      const b = el.fanBlades[i];
      if (!b) continue;
      const a = phase + (i * 2 * Math.PI) / fanCount;
      const sinA = Math.sin(a);
      const cosA = Math.cos(a);
      const cy = 614 + sinA * 46;
      const h = 4 + Math.max(0, cosA) * 9;
      b.setAttribute('y', (cy - h * 0.5).toFixed(1));
      b.setAttribute('height', h.toFixed(1));
      b.setAttribute('opacity', (0.28 + Math.max(0, cosA) * 0.72).toFixed(2));
    }

    const barCount = el.rotorBars.length;
    for (let i = 0; i < barCount; i++) {
      const bar = el.rotorBars[i];
      if (!bar) continue;
      const a = phase + (i * 2 * Math.PI) / barCount;
      const sinA = Math.sin(a);
      const cosA = Math.cos(a);
      const y = 614 + sinA * 27;
      bar.setAttribute('y1', y.toFixed(1));
      bar.setAttribute('y2', y.toFixed(1));
      bar.setAttribute('opacity', (cosA > -0.2 ? 0.35 + 0.65 * Math.max(0, cosA) : 0.12).toFixed(2));
    }

    if (el.shaftKeys) {
      const ky = Math.sin(phase) * 6.5;
      const kOp = Math.cos(phase) > -0.15 ? 0.9 : 0.18;
      el.shaftKeys.setAttribute('transform', 'translate(0 ' + ky.toFixed(1) + ')');
      el.shaftKeys.setAttribute('opacity', kOp.toFixed(2));
    }

    const toothCount = el.couplingTeeth.length;
    for (let i = 0; i < toothCount; i++) {
      const th = el.couplingTeeth[i];
      if (!th) continue;
      const a = phase + (i * 2 * Math.PI) / toothCount;
      const y = 614 + Math.sin(a) * 32 - 5;
      const vis = Math.max(0, Math.cos(a));
      th.setAttribute('y', y.toFixed(1));
      th.setAttribute('opacity', (0.22 + vis * 0.78).toFixed(2));
    }

    if (el.accel) {
      const j = Math.sin(t * 23.0) * 0.7 + Math.sin(t * 37.0) * 0.3;
      el.accel.setAttribute('transform', 'translate(0 ' + j.toFixed(2) + ')');
    }

    for (let i = 0; i < el.waves.length; i++) {
      const w = el.waves[i];
      if (!w) continue;
      const wp = (t * 0.72 + i / 3) % 1;
      const dx = -wp * 18;
      const dy = -wp * 8;
      const op = Math.sin(wp * Math.PI) * 0.85;
      w.setAttribute('transform', 'translate(' + dx.toFixed(1) + ' ' + dy.toFixed(1) + ')');
      w.setAttribute('opacity', op.toFixed(2));
    }

    if (el.pulseVib && el.cableVib && this._vibLen > 0) {
      const p1 = (t * 0.42) % 1;
      const pt1 = el.cableVib.getPointAtLength(p1 * this._vibLen);
      el.pulseVib.setAttribute('cx', pt1.x.toFixed(1));
      el.pulseVib.setAttribute('cy', pt1.y.toFixed(1));
    }
    if (el.pulseSnd && el.cableSnd && this._sndLen > 0) {
      const p2 = (t * 0.34 + 0.3) % 1;
      const pt2 = el.cableSnd.getPointAtLength(p2 * this._sndLen);
      el.pulseSnd.setAttribute('cx', pt2.x.toFixed(1));
      el.pulseSnd.setAttribute('cy', pt2.y.toFixed(1));
    }

    const sweepPeriod = 6.2;
    const rawU = (t % sweepPeriod) / sweepPeriod;
    const u = Math.min(1, rawU / 0.96);
    const fadeOut = rawU > 0.96 ? 1 - (rawU - 0.96) / 0.04 : 1;
    const cx = 886 + 302 * u;
    const yV = this._vibY(u);
    const yS = this._sndY(u);

    if (el.vibReveal) el.vibReveal.setAttribute('width', (302 * u).toFixed(1));
    if (el.sndReveal) el.sndReveal.setAttribute('width', (302 * u).toFixed(1));

    if (el.cursorSync) {
      el.cursorSync.setAttribute('x1', cx.toFixed(1));
      el.cursorSync.setAttribute('x2', cx.toFixed(1));
      el.cursorSync.setAttribute('opacity', (0.75 * fadeOut).toFixed(2));
    }
    if (el.cursorVib) {
      el.cursorVib.setAttribute('x1', cx.toFixed(1));
      el.cursorVib.setAttribute('x2', cx.toFixed(1));
      el.cursorVib.setAttribute('opacity', fadeOut.toFixed(2));
    }
    if (el.cursorSnd) {
      el.cursorSnd.setAttribute('x1', cx.toFixed(1));
      el.cursorSnd.setAttribute('x2', cx.toFixed(1));
      el.cursorSnd.setAttribute('opacity', fadeOut.toFixed(2));
    }
    if (el.dotVib) {
      el.dotVib.setAttribute('cx', cx.toFixed(1));
      el.dotVib.setAttribute('cy', yV.toFixed(1));
      el.dotVib.setAttribute('opacity', fadeOut.toFixed(2));
    }
    if (el.dotSnd) {
      el.dotSnd.setAttribute('cx', cx.toFixed(1));
      el.dotSnd.setAttribute('cy', yS.toFixed(1));
      el.dotSnd.setAttribute('opacity', fadeOut.toFixed(2));
    }

    if (el.led) {
      const lp = 0.55 + 0.45 * Math.sin(t * 2.1);
      el.led.setAttribute('opacity', lp.toFixed(2));
    }

    if (this._step === 2 && el.sheet && el.drawerFront) {
      const started = typeof api.stepStarted === 'number' ? api.stepStarted : this._stepT0;
      const localT = Math.max(0, t - started);
      const cycle = 8.4;
      const ct = localT % cycle;

      let drawerDy = 0;
      if (ct < 0.9) {
        drawerDy = 11 * this._easeOutCubic(ct / 0.9);
      } else if (ct < 6.4) {
        drawerDy = 11;
      } else if (ct < 7.3) {
        drawerDy = 11 * (1 - this._easeInOutQuad((ct - 6.4) / 0.9));
      }

      let sheetLift = 0;
      if (ct >= 0.45 && ct < 1.85) {
        sheetLift = this._easeOutCubic((ct - 0.45) / 1.4);
      } else if (ct >= 1.85 && ct < 5.35) {
        sheetLift = 1 + 0.015 * Math.sin((ct - 1.85) * 2.1);
      } else if (ct >= 5.35 && ct < 6.65) {
        sheetLift = 1 - this._easeInOutQuad((ct - 5.35) / 1.3);
      }

      const sheetDy = (1 - sheetLift) * 116;
      const sheetVisible = ct >= 0.35 && ct < 6.75;

      el.drawerFront.setAttribute('transform', 'translate(0 ' + drawerDy.toFixed(1) + ')');
      if (el.drawerShadow) {
        el.drawerShadow.setAttribute('transform', 'translate(0 ' + drawerDy.toFixed(1) + ')');
        el.drawerShadow.setAttribute('opacity', (0.14 * (drawerDy / 11)).toFixed(2));
      }

      if (sheetVisible) {
        el.sheet.style.display = '';
        el.sheet.setAttribute('opacity', '1');
        el.sheet.setAttribute('transform', 'translate(0 ' + sheetDy.toFixed(1) + ')');
        if (el.sheetDot) {
          const su = Math.max(0, Math.min(1, (ct - 1.4) / 4.2));
          const sx = 1370 + 118 * su;
          const sy = this._sheetY(su);
          el.sheetDot.setAttribute('cx', sx.toFixed(1));
          el.sheetDot.setAttribute('cy', sy.toFixed(1));
        }
      } else {
        el.sheet.style.display = 'none';
        el.sheet.setAttribute('opacity', '0');
      }
    } else if (this._step !== 2) {
      this._hideSheet();
    }
  },

  dispose() {
    this._els = null;
  },
});

JSON
FILE: layout.json
{
  "p1": { "x": 108, "y": 248, "w": 896 },
  "p2": { "x": 1068, "y": 248, "w": 744 }
}
