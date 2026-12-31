JavaScript
FILE: scene.svg.js
const ART = `
<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 236 1920 640">
  <defs>
    <clipPath id="equal-noise-room-clip">
      <rect x="0" y="236" width="1920" height="640"/>
    </clipPath>
    <clipPath id="equal-noise-wave-clip-left">
      <rect x="498" y="562" width="266" height="168"/>
    </clipPath>
    <clipPath id="equal-noise-wave-clip-right">
      <rect x="1156" y="562" width="298" height="168"/>
    </clipPath>

    <g id="equal-noise-meter-unit">
      <ellipse cx="0" cy="2" rx="38" ry="5" fill="var(--sk-pale-border)" opacity="0.4"/>
      <path d="M-3 -46 L-29 0 M3 -46 L29 0 M0 -46 L0 0" fill="none" stroke="var(--sk-navy)" stroke-width="5" stroke-linecap="round" stroke-linejoin="round"/>
      <rect x="-36" y="-5" width="14" height="7" rx="3" fill="var(--sk-blue-deep)" stroke="var(--sk-navy)" stroke-width="2"/>
      <rect x="-7" y="-5" width="14" height="7" rx="3" fill="var(--sk-blue-deep)" stroke="var(--sk-navy)" stroke-width="2"/>
      <rect x="22" y="-5" width="14" height="7" rx="3" fill="var(--sk-blue-deep)" stroke="var(--sk-navy)" stroke-width="2"/>
      <rect x="-5" y="-128" width="10" height="82" rx="3" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="3.5"/>
      <rect x="-11" y="-88" width="22" height="10" rx="3" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="2.5"/>
      <rect x="-10" y="-54" width="20" height="12" rx="4" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="2.5"/>
      <rect x="-44" y="-200" width="88" height="74" rx="12" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="4.5"/>
      <rect x="-36" y="-140" width="72" height="10" rx="3" fill="var(--sk-pale)"/>
      <circle cx="-18" cy="-134" r="3.5" fill="var(--sk-blue-line)" stroke="var(--sk-navy)" stroke-width="1.8"/>
      <circle cx="0" cy="-134" r="3.5" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="1.8"/>
      <circle cx="18" cy="-134" r="3.5" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="1.8"/>
      <rect x="-34" y="-191" width="68" height="49" rx="6" fill="var(--sk-pale)" stroke="var(--sk-blue-line)" stroke-width="2.5"/>
      <rect x="-20" y="-186" width="40" height="4.2" rx="1.5" fill="var(--sk-card)" stroke="var(--sk-pale-border)" stroke-width="1.6"/>
      <rect x="-20" y="-180" width="40" height="4.2" rx="1.5" fill="var(--sk-card)" stroke="var(--sk-pale-border)" stroke-width="1.6"/>
      <rect x="-20" y="-174" width="40" height="4.2" rx="1.5" fill="var(--sk-card)" stroke="var(--sk-pale-border)" stroke-width="1.6"/>
      <rect x="-20" y="-168" width="40" height="4.2" rx="1.5" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="1.5"/>
      <rect x="-20" y="-162" width="40" height="4.2" rx="1.5" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="1.5"/>
      <rect x="-20" y="-156" width="40" height="4.2" rx="1.5" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="1.5"/>
      <rect x="-20" y="-150" width="40" height="4.2" rx="1.5" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="1.5"/>
      <line x1="-29" y1="-168" x2="-23" y2="-168" stroke="var(--sk-navy)" stroke-width="2.5" stroke-linecap="round"/>
      <line x1="23" y1="-168" x2="29" y2="-168" stroke="var(--sk-navy)" stroke-width="2.5" stroke-linecap="round"/>
      <path d="M-9 -200 L-5 -214 L5 -214 L9 -200 Z" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="3" stroke-linejoin="round"/>
      <circle cx="0" cy="-219" r="7.5" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="3"/>
      <line x1="-6" y1="-219" x2="6" y2="-219" stroke="var(--sk-blue-line)" stroke-width="1.8"/>
      <line x1="0" y1="-225" x2="0" y2="-213" stroke="var(--sk-blue-line)" stroke-width="1.8"/>
    </g>
  </defs>

  <g clip-path="url(#equal-noise-room-clip)">
    <g id="equal-noise-backdrop">
      <rect x="0" y="236" width="1920" height="128" fill="var(--sk-pale)"/>
      <rect x="0" y="364" width="1920" height="438" fill="var(--sk-pale)"/>
      <rect x="0" y="712" width="1920" height="90" fill="var(--sk-pale-strong)" opacity="0.55"/>
      <line x1="0" y1="364" x2="1920" y2="364" stroke="var(--sk-blue-line)" stroke-width="3.5"/>
      <line x1="0" y1="358" x2="1920" y2="358" stroke="var(--sk-pale-border)" stroke-width="2"/>
      <line x1="0" y1="712" x2="948" y2="712" stroke="var(--sk-pale-border)" stroke-width="2.5"/>
      <line x1="972" y1="712" x2="1920" y2="712" stroke="var(--sk-pale-border)" stroke-width="2.5"/>

      <path d="M220 562 V712 M440 562 V712 M660 562 V712 M1260 562 V712 M1480 562 V712 M1700 562 V712" fill="none" stroke="var(--sk-pale-border)" stroke-width="1.6"/>
      <rect x="0" y="236" width="32" height="566" fill="var(--sk-pale-strong)" stroke="var(--sk-blue-line)" stroke-width="3.5"/>
      <rect x="1888" y="236" width="32" height="566" fill="var(--sk-pale-strong)" stroke="var(--sk-blue-line)" stroke-width="3.5"/>
      <circle cx="16" cy="410" r="3" fill="var(--sk-navy)"/>
      <circle cx="16" cy="540" r="3" fill="var(--sk-navy)"/>
      <circle cx="16" cy="690" r="3" fill="var(--sk-navy)"/>
      <circle cx="1904" cy="410" r="3" fill="var(--sk-navy)"/>
      <circle cx="1904" cy="540" r="3" fill="var(--sk-navy)"/>
      <circle cx="1904" cy="690" r="3" fill="var(--sk-navy)"/>

      <rect x="944" y="668" width="32" height="134" fill="var(--sk-pale-strong)" stroke="var(--sk-blue-line)" stroke-width="3"/>
      <rect x="952" y="672" width="16" height="130" fill="var(--sk-pale)"/>

      <rect x="0" y="802" width="1920" height="74" fill="var(--sk-pale-strong)"/>
      <line x1="0" y1="802" x2="1920" y2="802" stroke="var(--sk-navy)" stroke-width="4.5"/>
      <line x1="0" y1="874" x2="1920" y2="874" stroke="var(--sk-pale-border)" stroke-width="2.5"/>
      <path d="M240 802 V874 M480 802 V874 M720 802 V874 M1200 802 V874 M1440 802 V874 M1680 802 V874" fill="none" stroke="var(--sk-pale-border)" stroke-width="2"/>
    </g>

    <g id="equal-noise-left-machine">
      <rect x="0" y="628" width="136" height="24" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="4"/>
      <line x1="0" y1="636" x2="136" y2="636" stroke="var(--sk-pale-border)" stroke-width="2"/>
      <rect x="40" y="618" width="12" height="44" rx="2" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="3"/>
      <rect x="118" y="618" width="12" height="44" rx="2" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="3"/>
      <circle cx="46" cy="626" r="2.2" fill="var(--sk-card)"/>
      <circle cx="46" cy="654" r="2.2" fill="var(--sk-card)"/>
      <circle cx="124" cy="626" r="2.2" fill="var(--sk-card)"/>
      <circle cx="124" cy="654" r="2.2" fill="var(--sk-card)"/>

      <rect x="74" y="722" width="24" height="32" rx="4" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="3"/>
      <circle cx="86" cy="738" r="4" fill="var(--sk-blue-line)"/>
      <path d="M180 584 V572 C180 564 170 564 162 564 H104 C92 564 86 572 86 584 V722" fill="none" stroke="var(--sk-navy)" stroke-width="3.5" stroke-linecap="round" stroke-linejoin="round"/>

      <rect x="118" y="786" width="380" height="16" rx="3" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="4"/>
      <circle cx="134" cy="794" r="3" fill="var(--sk-navy)"/>
      <circle cx="242" cy="794" r="3" fill="var(--sk-navy)"/>
      <circle cx="338" cy="794" r="3" fill="var(--sk-navy)"/>
      <circle cx="482" cy="794" r="3" fill="var(--sk-navy)"/>

      <path d="M150 682 H260 L272 786 H138 Z" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="4" stroke-linejoin="round"/>
      <rect x="174" y="704" width="62" height="54" rx="6" fill="var(--sk-pale)" stroke="var(--sk-blue-line)" stroke-width="2.5"/>
      <line x1="184" y1="718" x2="226" y2="718" stroke="var(--sk-pale-border)" stroke-width="2.5"/>
      <line x1="184" y1="728" x2="226" y2="728" stroke="var(--sk-pale-border)" stroke-width="2.5"/>
      <line x1="184" y1="738" x2="216" y2="738" stroke="var(--sk-pale-border)" stroke-width="2.5"/>

      <rect x="136" y="598" width="138" height="84" rx="10" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="4.5"/>
      <rect x="136" y="644" width="138" height="38" rx="6" fill="var(--sk-pale-strong)"/>
      <rect x="136" y="598" width="138" height="84" rx="10" fill="none" stroke="var(--sk-navy)" stroke-width="4.5"/>
      <path d="M154 610 H256 M154 620 H256 M154 630 H256 M154 640 H256 M154 650 H256 M154 660 H256 M154 670 H256" fill="none" stroke="var(--sk-blue-line)" stroke-width="2.6" stroke-linecap="round"/>
      <rect x="178" y="582" width="44" height="16" rx="4" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="3.5"/>
      <circle cx="145" cy="610" r="2.6" fill="var(--sk-navy)"/>
      <circle cx="145" cy="670" r="2.6" fill="var(--sk-navy)"/>
      <circle cx="265" cy="610" r="2.6" fill="var(--sk-navy)"/>
      <circle cx="265" cy="670" r="2.6" fill="var(--sk-navy)"/>

      <rect x="274" y="627" width="58" height="26" rx="3" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="3.5"/>
      <rect x="296" y="620" width="14" height="40" rx="3" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="3"/>
      <circle cx="303" cy="628" r="2" fill="var(--sk-card)"/>
      <circle cx="303" cy="652" r="2" fill="var(--sk-card)"/>

      <path d="M332 786 L346 672 H438 L452 786 Z" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="4" stroke-linejoin="round"/>
      <rect x="364" y="714" width="56" height="44" rx="5" fill="var(--sk-card)" stroke="var(--sk-blue-line)" stroke-width="2.5"/>
      <circle cx="380" cy="736" r="10" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="2.5"/>
      <line x1="380" y1="736" x2="386" y2="729" stroke="var(--sk-navy)" stroke-width="2.2" stroke-linecap="round"/>
      <rect x="400" y="723" width="10" height="26" rx="4" fill="var(--sk-pale)" stroke="var(--sk-blue-line)" stroke-width="2"/>
      <rect x="402" y="735" width="6" height="12" rx="2" fill="var(--sk-blue-mid)"/>

      <path d="M434 606 H496 V674 H434 Z" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="4" stroke-linejoin="round"/>
      <rect x="486" y="600" width="12" height="80" rx="3" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="3.5"/>
      <path d="M454 616 H480 M454 628 H480 M454 640 H480 M454 652 H480 M454 664 H480" fill="none" stroke="var(--sk-navy)" stroke-width="3" stroke-linecap="round"/>

      <circle cx="392" cy="640" r="56" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="4.5"/>
      <circle cx="392" cy="640" r="46" fill="var(--sk-card)" stroke="var(--sk-blue-line)" stroke-width="3"/>
      <g transform="translate(392, 640)">
        <g id="equal-noise-left-rotor">
          <circle cx="0" cy="0" r="39" fill="var(--sk-pale)" stroke="var(--sk-blue-mid)" stroke-width="3.5"/>
          <path d="M-8 -8 L-4 -36 A36 36 0 0 1 12 -34 L6 -6 Z" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="2.2" stroke-linejoin="round"/>
          <path d="M8 -6 L33 -19 A36 36 0 0 1 36 -3 L8 4 Z" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="2.2" stroke-linejoin="round"/>
          <path d="M8 4 L33 17 A36 36 0 0 1 22 30 L2 9 Z" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="2.2" stroke-linejoin="round"/>
          <path d="M2 9 L4 36 A36 36 0 0 1 -12 34 L-6 6 Z" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="2.2" stroke-linejoin="round"/>
          <path d="M-6 6 L-33 19 A36 36 0 0 1 -36 3 L-8 -4 Z" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="2.2" stroke-linejoin="round"/>
          <path d="M-8 -4 L-33 -17 A36 36 0 0 1 -22 -30 L-2 -9 Z" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="2.2" stroke-linejoin="round"/>
          <circle cx="0" cy="0" r="12" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="3"/>
          <polygon points="0,-6 5.2,-3 5.2,3 0,6 -5.2,3 -5.2,-3" fill="var(--sk-blue-deep)"/>
          <circle cx="0" cy="-31" r="2.2" fill="var(--sk-navy)"/>
          <circle cx="27" cy="-15.5" r="2.2" fill="var(--sk-navy)"/>
          <circle cx="27" cy="15.5" r="2.2" fill="var(--sk-navy)"/>
          <circle cx="0" cy="31" r="2.2" fill="var(--sk-navy)"/>
          <circle cx="-27" cy="15.5" r="2.2" fill="var(--sk-navy)"/>
          <circle cx="-27" cy="-15.5" r="2.2" fill="var(--sk-navy)"/>
        </g>
      </g>
      <circle cx="392" cy="590" r="2.4" fill="var(--sk-navy)"/>
      <circle cx="392" cy="690" r="2.4" fill="var(--sk-navy)"/>
      <circle cx="342" cy="640" r="2.4" fill="var(--sk-navy)"/>
    </g>

    <g id="equal-noise-left-waves" clip-path="url(#equal-noise-wave-clip-left)"></g>

    <g id="equal-noise-right-machine">
      <rect x="1784" y="628" width="136" height="24" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="4"/>
      <line x1="1784" y1="636" x2="1920" y2="636" stroke="var(--sk-pale-border)" stroke-width="2"/>
      <rect x="1790" y="618" width="12" height="44" rx="2" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="3"/>
      <rect x="1868" y="618" width="12" height="44" rx="2" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="3"/>
      <circle cx="1796" cy="626" r="2.2" fill="var(--sk-card)"/>
      <circle cx="1796" cy="654" r="2.2" fill="var(--sk-card)"/>
      <circle cx="1874" cy="626" r="2.2" fill="var(--sk-card)"/>
      <circle cx="1874" cy="654" r="2.2" fill="var(--sk-card)"/>

      <rect x="1822" y="722" width="24" height="32" rx="4" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="3"/>
      <circle cx="1834" cy="738" r="4" fill="var(--sk-blue-line)"/>
      <path d="M1722 584 V572 C1722 564 1732 564 1740 564 H1816 C1828 564 1834 572 1834 584 V722" fill="none" stroke="var(--sk-navy)" stroke-width="3.5" stroke-linecap="round" stroke-linejoin="round"/>

      <rect x="1420" y="786" width="380" height="16" rx="3" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="4"/>
      <circle cx="1436" cy="794" r="3" fill="var(--sk-navy)"/>
      <circle cx="1560" cy="794" r="3" fill="var(--sk-navy)"/>
      <circle cx="1676" cy="794" r="3" fill="var(--sk-navy)"/>
      <circle cx="1784" cy="794" r="3" fill="var(--sk-navy)"/>

      <path d="M1660 682 H1770 L1782 786 H1648 Z" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="4" stroke-linejoin="round"/>
      <rect x="1684" y="704" width="62" height="54" rx="6" fill="var(--sk-pale)" stroke="var(--sk-blue-line)" stroke-width="2.5"/>
      <line x1="1694" y1="718" x2="1736" y2="718" stroke="var(--sk-pale-border)" stroke-width="2.5"/>
      <line x1="1694" y1="728" x2="1736" y2="728" stroke="var(--sk-pale-border)" stroke-width="2.5"/>
      <line x1="1694" y1="738" x2="1726" y2="738" stroke="var(--sk-pale-border)" stroke-width="2.5"/>

      <rect x="1648" y="598" width="138" height="84" rx="10" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="4.5"/>
      <rect x="1648" y="644" width="138" height="38" rx="6" fill="var(--sk-pale-strong)"/>
      <rect x="1648" y="598" width="138" height="84" rx="10" fill="none" stroke="var(--sk-navy)" stroke-width="4.5"/>
      <path d="M1666 610 H1768 M1666 620 H1768 M1666 630 H1768 M1666 640 H1768 M1666 650 H1768 M1666 660 H1768 M1666 670 H1768" fill="none" stroke="var(--sk-blue-line)" stroke-width="2.6" stroke-linecap="round"/>
      <rect x="1700" y="582" width="44" height="16" rx="4" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="3.5"/>
      <circle cx="1657" cy="610" r="2.6" fill="var(--sk-navy)"/>
      <circle cx="1657" cy="670" r="2.6" fill="var(--sk-navy)"/>
      <circle cx="1777" cy="610" r="2.6" fill="var(--sk-navy)"/>
      <circle cx="1777" cy="670" r="2.6" fill="var(--sk-navy)"/>

      <rect x="1612" y="627" width="38" height="26" rx="3" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="3.5"/>
      <rect x="1622" y="620" width="14" height="40" rx="3" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="3"/>
      <circle cx="1629" cy="628" r="2" fill="var(--sk-card)"/>
      <circle cx="1629" cy="652" r="2" fill="var(--sk-card)"/>

      <path d="M1504 786 L1514 606 H1584 L1612 786 Z" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="4" stroke-linejoin="round"/>
      <rect x="1426" y="674" width="84" height="112" rx="4" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="4"/>
      <rect x="1434" y="688" width="68" height="84" rx="4" fill="var(--sk-pale-strong)" stroke="var(--sk-blue-line)" stroke-width="2.5"/>
      <rect x="1446" y="704" width="44" height="52" rx="4" fill="var(--sk-card)" stroke="var(--sk-blue-line)" stroke-width="2"/>
      <circle cx="1436" cy="779" r="2.4" fill="var(--sk-navy)"/>
      <circle cx="1500" cy="779" r="2.4" fill="var(--sk-navy)"/>
      <rect x="1432" y="665" width="68" height="9" rx="2" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="3"/>
      <rect id="equal-noise-impact-band" x="1432" y="664" width="68" height="6" rx="2" fill="var(--sk-accent)" opacity="0"/>

      <g id="equal-noise-hammer">
        <rect x="1459" y="590" width="14" height="22" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="3"/>
        <rect x="1436" y="608" width="60" height="25" rx="4" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="4"/>
        <rect x="1442" y="626" width="48" height="7" rx="1" fill="var(--sk-blue-deep)"/>
        <circle cx="1446" cy="617" r="2.2" fill="var(--sk-card)"/>
        <circle cx="1486" cy="617" r="2.2" fill="var(--sk-card)"/>
      </g>

      <rect x="1426" y="580" width="136" height="28" rx="6" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="4.5"/>
      <rect x="1444" y="588" width="44" height="12" rx="3" fill="var(--sk-pale-strong)" stroke="var(--sk-blue-line)" stroke-width="2"/>
      <circle cx="1436" cy="594" r="2.5" fill="var(--sk-navy)"/>
      <circle cx="1548" cy="594" r="2.5" fill="var(--sk-navy)"/>

      <rect x="1442" y="608" width="6" height="32" rx="2" fill="var(--sk-pale-strong)" stroke="var(--sk-blue-line)" stroke-width="2"/>
      <rect x="1484" y="608" width="6" height="32" rx="2" fill="var(--sk-pale-strong)" stroke="var(--sk-blue-line)" stroke-width="2"/>

      <circle cx="1574" cy="640" r="52" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="4.5"/>
      <circle cx="1574" cy="640" r="44" fill="var(--sk-card)" stroke="var(--sk-blue-line)" stroke-width="3"/>
      <g transform="translate(1574, 640)">
        <g id="equal-noise-right-rotor">
          <circle cx="0" cy="0" r="38" fill="none" stroke="var(--sk-blue-band)" stroke-width="9"/>
          <circle cx="0" cy="0" r="38" fill="none" stroke="var(--sk-navy)" stroke-width="2.5"/>
          <path d="M-34 0 H34 M-17 -29.4 L17 29.4 M-17 29.4 L17 -29.4" fill="none" stroke="var(--sk-blue-mid)" stroke-width="6.5" stroke-linecap="round"/>
          <circle cx="0" cy="0" r="12" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="3"/>
          <polygon points="0,-6 5.2,-3 5.2,3 0,6 -5.2,3 -5.2,-3" fill="var(--sk-blue-deep)"/>
          <circle cx="22" cy="0" r="5.5" fill="var(--sk-blue-deep)" stroke="var(--sk-navy)" stroke-width="2.2"/>
          <circle cx="0" cy="-38" r="2.2" fill="var(--sk-card)"/>
          <circle cx="33" cy="19" r="2.2" fill="var(--sk-card)"/>
          <circle cx="-33" cy="19" r="2.2" fill="var(--sk-card)"/>
        </g>
      </g>
      <circle cx="1574" cy="592" r="2.2" fill="var(--sk-navy)"/>
      <circle cx="1574" cy="688" r="2.2" fill="var(--sk-navy)"/>
      <circle cx="1622" cy="640" r="2.2" fill="var(--sk-navy)"/>

      <g transform="translate(1432, 665)">
        <g id="equal-noise-impact-flash" opacity="0">
          <polygon points="-2,0 -22,-18 -26,-9" fill="var(--sk-accent)"/>
          <polygon points="-2,0 -34,-2 -30,8" fill="var(--sk-accent)"/>
          <polygon points="-2,-2 -16,-30 -6,-26" fill="var(--sk-accent-soft)" stroke="var(--sk-accent)" stroke-width="2"/>
          <polygon points="-4,2 -18,16 -8,14" fill="var(--sk-accent-soft)" stroke="var(--sk-accent)" stroke-width="1.8"/>
        </g>
      </g>
    </g>

    <g id="equal-noise-right-hum-waves" clip-path="url(#equal-noise-wave-clip-right)"></g>
    <g id="equal-noise-impact-arcs" clip-path="url(#equal-noise-wave-clip-right)"></g>

    <g id="equal-noise-meters">
      <rect id="equal-noise-meter-left-ring" x="760" y="596" width="100" height="86" rx="16" fill="none" stroke="var(--sk-navy)" stroke-width="3.5" opacity="0.5"/>
      <use id="equal-noise-meter-left" href="#equal-noise-meter-unit" transform="translate(810, 802)"/>

      <rect id="equal-noise-meter-right-ring" x="1060" y="596" width="100" height="86" rx="16" fill="none" stroke="var(--sk-navy)" stroke-width="3.5" opacity="0.5"/>
      <use id="equal-noise-meter-right" href="#equal-noise-meter-unit" transform="translate(1110, 802)"/>
    </g>

    <g id="equal-noise-workers"></g>

    <g id="equal-noise-divider">
      <rect x="948" y="364" width="12" height="296" fill="var(--sk-pale-strong)"/>
      <rect x="960" y="364" width="12" height="296" fill="var(--sk-card)"/>
      <rect x="948" y="364" width="24" height="296" fill="none" stroke="var(--sk-navy)" stroke-width="4.5" stroke-linejoin="round"/>
      <rect x="936" y="654" width="48" height="16" rx="3" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="3.5"/>
      <circle cx="945" cy="662" r="2.2" fill="var(--sk-card)"/>
      <circle cx="975" cy="662" r="2.2" fill="var(--sk-card)"/>
    </g>

    <g id="equal-noise-shared-bracket">
      <path id="equal-noise-bracket-halo" d="M810 576 V566 Q810 562 816 562 H1104 Q1110 562 1110 566 V576" fill="none" stroke="var(--sk-card)" stroke-width="11" stroke-linecap="round" stroke-linejoin="round"/>
      <path id="equal-noise-bracket-line" d="M810 576 V566 Q810 562 816 562 H1104 Q1110 562 1110 566 V576" fill="none" stroke="var(--sk-navy)" stroke-width="4.5" stroke-linecap="round" stroke-linejoin="round"/>
      <rect x="942" y="553" width="36" height="18" rx="9" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="3"/>
      <line x1="951" y1="559" x2="969" y2="559" stroke="var(--sk-navy)" stroke-width="3.5" stroke-linecap="round"/>
      <line x1="951" y1="566" x2="969" y2="566" stroke="var(--sk-navy)" stroke-width="3.5" stroke-linecap="round"/>
    </g>

    <g id="equal-noise-labels">
      <rect x="342" y="814" width="296" height="44" rx="10" fill="var(--sk-card)" stroke="var(--sk-pale-border)" stroke-width="2.5"/>
      <text x="490" y="848" text-anchor="middle" font-family="inherit" font-weight="650" font-size="36" fill="var(--sk-navy)">Steady noise</text>

      <rect x="842" y="814" width="236" height="44" rx="10" fill="var(--sk-card)" stroke="var(--sk-pale-border)" stroke-width="2.5"/>
      <text x="960" y="848" text-anchor="middle" font-family="inherit" font-weight="650" font-size="36" fill="var(--sk-navy)">Schematic</text>

      <rect x="1220" y="814" width="420" height="44" rx="10" fill="var(--sk-card)" stroke="var(--sk-pale-border)" stroke-width="2.5"/>
      <text x="1430" y="848" text-anchor="middle" font-family="inherit" font-weight="650" font-size="36" fill="var(--sk-navy)">Noise with impacts</text>
    </g>
  </g>
</svg>
`;

JavaScript
FILE: scene.js
Scene.register('equal-noise', {
  _refs: null,
  _step: 1,
  _transitionStart: 0,
  _fromBracket: 0.9,
  _fromImpact: 0.78,
  _fromSteady: 0.86,
  _curBracket: 0.9,
  _curImpact: 0.78,
  _curSteady: 0.86,
  _lastT: 0,

  _targets(stepNum) {
    if (stepNum <= 1) return { bracket: 0.95, impact: 0.78, steady: 0.86 };
    if (stepNum === 2) return { bracket: 0.85, impact: 1.0, steady: 0.82 };
    return { bracket: 1.0, impact: 1.0, steady: 1.0 };
  },

  _smoothstep(v) {
    const x = v < 0 ? 0 : v > 1 ? 1 : v;
    return x * x * (3 - 2 * x);
  },

  _arcPath(ox, oy, dir, r, halfRad) {
    const c = Math.cos(halfRad);
    const s = Math.sin(halfRad);
    const x = (ox + dir * r * c).toFixed(1);
    const y1 = (oy - r * s).toFixed(1);
    const y2 = (oy + r * s).toFixed(1);
    const rf = r.toFixed(1);
    const sweep = dir > 0 ? 1 : 0;
    return 'M' + x + ' ' + y1 + ' A' + rf + ' ' + rf + ' 0 0 ' + sweep + ' ' + x + ' ' + y2;
  },

  _el(tag, attrs, parent) {
    const ns = 'http://www.w3.org/2000/svg';
    const node = document.createElementNS(ns, tag);
    if (attrs) {
      const keys = Object.keys(attrs);
      for (let i = 0; i < keys.length; i += 1) {
        node.setAttribute(keys[i], String(attrs[keys[i]]));
      }
    }
    if (parent) parent.appendChild(node);
    return node;
  },

  _buildWorker(parent, idx) {
    const coatPalette = [
      'var(--sk-blue-mid)',
      'var(--sk-blue-band)',
      'var(--sk-pale-strong)',
      'var(--sk-blue-mid)',
      'var(--sk-pale-strong)',
      'var(--sk-blue-band)',
    ];
    const trouserPalette = [
      'var(--sk-blue-deep)',
      'var(--sk-blue-deep)',
      'var(--sk-blue-band)',
      'var(--sk-blue-band)',
      'var(--sk-blue-deep)',
      'var(--sk-blue-deep)',
    ];
    const coat = coatPalette[idx % coatPalette.length];
    const trouser = trouserPalette[idx % trouserPalette.length];
    const lightCoat = coat === 'var(--sk-pale-strong)';
    const sleeveFill = lightCoat ? 'var(--sk-card)' : coat;
    const altHair = idx % 2 === 1;

    const root = this._el('g', null, parent);
    this._el('ellipse', {
      cx: 0, cy: 2, rx: 22, ry: 4.5,
      fill: 'var(--sk-pale-border)', opacity: 0.42,
    }, root);

    const backLegPivot = this._el('g', { transform: 'translate(-2, -44)' }, root);
    const backLeg = this._el('g', null, backLegPivot);
    this._el('rect', {
      x: -5.5, y: 0, width: 11, height: 36, rx: 4.5,
      fill: trouser, stroke: 'var(--sk-navy)', 'stroke-width': 2.5,
    }, backLeg);
    this._el('path', {
      d: 'M-6 33 H8 C12 33 14 36 14 40 V43 H-7 V36 Z',
      fill: 'var(--sk-navy)', stroke: 'var(--sk-navy)', 'stroke-width': 1.5, 'stroke-linejoin': 'round',
    }, backLeg);

    const backArmPivot = this._el('g', { transform: 'translate(2, -74)' }, root);
    const backArm = this._el('g', null, backArmPivot);
    this._el('rect', {
      x: -4.5, y: 0, width: 9, height: 27, rx: 4.5,
      fill: sleeveFill, stroke: 'var(--sk-navy)', 'stroke-width': 2.4,
    }, backArm);
    this._el('circle', {
      cx: 0, cy: 28, r: 4,
      fill: 'var(--sk-card)', stroke: 'var(--sk-navy)', 'stroke-width': 2,
    }, backArm);

    this._el('path', {
      d: 'M-11 -80 C-11 -84 11 -84 12 -78 L11 -42 H-11 Z',
      fill: coat, stroke: 'var(--sk-navy)', 'stroke-width': 3, 'stroke-linejoin': 'round',
    }, root);
    this._el('rect', {
      x: -10.5, y: -62, width: 21, height: 5.5,
      fill: 'var(--sk-pale-border)', opacity: 0.9,
    }, root);
    this._el('rect', {
      x: -11, y: -48, width: 22, height: 5, rx: 1.5,
      fill: 'var(--sk-navy)',
    }, root);
    this._el('rect', {
      x: -2, y: -48, width: 6, height: 5, rx: 1,
      fill: 'var(--sk-pale-strong)',
    }, root);
    this._el('rect', {
      x: 1, y: -74, width: 7, height: 7, rx: 1.5,
      fill: 'var(--sk-pale)', stroke: 'var(--sk-navy)', 'stroke-width': 1.8,
    }, root);

    const frontLegPivot = this._el('g', { transform: 'translate(2, -44)' }, root);
    const frontLeg = this._el('g', null, frontLegPivot);
    this._el('rect', {
      x: -5.5, y: 0, width: 11, height: 36, rx: 4.5,
      fill: trouser, stroke: 'var(--sk-navy)', 'stroke-width': 2.5,
    }, frontLeg);
    this._el('path', {
      d: 'M-6 33 H8 C12 33 14 36 14 40 V43 H-7 V36 Z',
      fill: 'var(--sk-navy)', stroke: 'var(--sk-navy)', 'stroke-width': 1.5, 'stroke-linejoin': 'round',
    }, frontLeg);

    this._el('rect', {
      x: -4, y: -88, width: 8, height: 9, rx: 2,
      fill: 'var(--sk-card)', stroke: 'var(--sk-navy)', 'stroke-width': 2.5,
    }, root);
    this._el('circle', {
      cx: 1, cy: -98, r: 12.2,
      fill: 'var(--sk-card)', stroke: 'var(--sk-navy)', 'stroke-width': 3,
    }, root);
    this._el('circle', { cx: 8, cy: -99, r: 1.6, fill: 'var(--sk-navy)' }, root);
    this._el('path', {
      d: 'M12.5 -98 L15 -96 L12.5 -94.5',
      fill: 'none', stroke: 'var(--sk-navy)', 'stroke-width': 2, 'stroke-linecap': 'round', 'stroke-linejoin': 'round',
    }, root);

    if (altHair) {
      this._el('path', {
        d: 'M-11 -99 C-12 -113 8 -114 11 -103 C5 -106 -4 -105 -8 -95 Z',
        fill: 'var(--sk-navy)',
      }, root);
      this._el('circle', {
        cx: -13, cy: -99, r: 5.5,
        fill: 'var(--sk-navy)',
      }, root);
    } else {
      this._el('path', {
        d: 'M-11 -99 C-12 -113 10 -114 12 -102 C6 -106 -5 -105 -9 -94 Z',
        fill: 'var(--sk-navy)',
      }, root);
    }

    this._el('path', {
      d: 'M-2 -111 C-9 -111 -10 -106 -4 -102',
      fill: 'none', stroke: 'var(--sk-navy)', 'stroke-width': 3.6, 'stroke-linecap': 'round',
    }, root);
    this._el('path', {
      d: 'M-2 -111 C1 -111 2 -108 1 -104',
      fill: 'none', stroke: 'var(--sk-navy)', 'stroke-width': 3.2, 'stroke-linecap': 'round',
    }, root);
    this._el('rect', {
      x: -7.5, y: -104.5, width: 10.5, height: 14.5, rx: 5.2,
      fill: 'var(--sk-blue-mid)', stroke: 'var(--sk-navy)', 'stroke-width': 2.6,
    }, root);
    this._el('rect', {
      x: -4.2, y: -100.5, width: 4, height: 6.5, rx: 2,
      fill: 'var(--sk-pale)',
    }, root);

    const frontArmPivot = this._el('g', { transform: 'translate(-1, -74)' }, root);
    const frontArm = this._el('g', null, frontArmPivot);
    this._el('rect', {
      x: -4.5, y: 0, width: 9, height: 27, rx: 4.5,
      fill: sleeveFill, stroke: 'var(--sk-navy)', 'stroke-width': 2.4,
    }, frontArm);
    this._el('circle', {
      cx: 0, cy: 28, r: 4,
      fill: 'var(--sk-card)', stroke: 'var(--sk-navy)', 'stroke-width': 2,
    }, frontArm);

    return { root, backLeg, frontLeg, backArm, frontArm };
  },

  setup(api) {
    const slide = api && api.slide;
    if (!slide) return;

    const leftWavesHost = slide.querySelector('#equal-noise-left-waves');
    const rightHumHost = slide.querySelector('#equal-noise-right-hum-waves');
    const impactArcsHost = slide.querySelector('#equal-noise-impact-arcs');
    const workersHost = slide.querySelector('#equal-noise-workers');

    if (leftWavesHost) leftWavesHost.innerHTML = '';
    if (rightHumHost) rightHumHost.innerHTML = '';
    if (impactArcsHost) impactArcsHost.innerHTML = '';
    if (workersHost) workersHost.innerHTML = '';

    const leftWaves = [];
    for (let i = 0; i < 5; i += 1) {
      leftWaves.push(this._el('path', {
        fill: 'none', stroke: 'var(--sk-blue-mid)',
        'stroke-width': 4, 'stroke-linecap': 'round', opacity: 0,
      }, leftWavesHost));
    }

    const rightHumWaves = [];
    for (let i = 0; i < 4; i += 1) {
      rightHumWaves.push(this._el('path', {
        fill: 'none', stroke: 'var(--sk-blue-line)',
        'stroke-width': 3.2, 'stroke-linecap': 'round', opacity: 0,
      }, rightHumHost));
    }

    const impactArcs = [];
    const impactWidths = [7, 5.2, 3.8];
    for (let i = 0; i < 3; i += 1) {
      impactArcs.push(this._el('path', {
        fill: 'none', stroke: 'var(--sk-accent)',
        'stroke-width': impactWidths[i], 'stroke-linecap': 'round', opacity: 0,
      }, impactArcsHost));
    }

    const workers = [];
    for (let i = 0; i < 6; i += 1) {
      workers.push(this._buildWorker(workersHost, i));
    }

    this._refs = {
      leftRotor: slide.querySelector('#equal-noise-left-rotor'),
      rightRotor: slide.querySelector('#equal-noise-right-rotor'),
      hammer: slide.querySelector('#equal-noise-hammer'),
      impactBand: slide.querySelector('#equal-noise-impact-band'),
      impactFlash: slide.querySelector('#equal-noise-impact-flash'),
      meterLeftRing: slide.querySelector('#equal-noise-meter-left-ring'),
      meterRightRing: slide.querySelector('#equal-noise-meter-right-ring'),
      bracketLine: slide.querySelector('#equal-noise-bracket-line'),
      leftWaves,
      rightHumWaves,
      impactArcs,
      workers,
      leftWavesHost,
      rightHumHost,
      impactArcsHost,
      workersHost,
    };

    this._step = 1;
    const init = this._targets(1);
    this._fromBracket = init.bracket;
    this._fromImpact = init.impact;
    this._fromSteady = init.steady;
    this._curBracket = init.bracket;
    this._curImpact = init.impact;
    this._curSteady = init.steady;
    this._transitionStart = 0;
    this._lastT = 0;
  },

  step(n, api) {
    const clamped = n < 1 ? 1 : n > 3 ? 3 : n;
    this._fromBracket = this._curBracket;
    this._fromImpact = this._curImpact;
    this._fromSteady = this._curSteady;
    this._step = clamped;
    this._transitionStart = (api && typeof api.stepStarted === 'number') ? api.stepStarted : this._lastT;
  },

  draw(api, t) {
    const r = this._refs;
    if (!r) return;
    this._lastT = t;

    const start = (api && typeof api.stepStarted === 'number') ? api.stepStarted : this._transitionStart;
    const ease = this._smoothstep((t - start) / 0.65);
    const tgt = this._targets(this._step);

    const bracketW = this._fromBracket + (tgt.bracket - this._fromBracket) * ease;
    const impactW = this._fromImpact + (tgt.impact - this._fromImpact) * ease;
    const steadyW = this._fromSteady + (tgt.steady - this._fromSteady) * ease;

    this._curBracket = bracketW;
    this._curImpact = impactW;
    this._curSteady = steadyW;

    if (r.bracketLine) {
      r.bracketLine.setAttribute('opacity', (0.65 + 0.35 * bracketW).toFixed(3));
      r.bracketLine.setAttribute('stroke-width', (3.6 + 1.4 * bracketW).toFixed(2));
    }
    const ringOpacity = (0.18 + 0.52 * bracketW).toFixed(3);
    if (r.meterLeftRing) r.meterLeftRing.setAttribute('opacity', ringOpacity);
    if (r.meterRightRing) r.meterRightRing.setAttribute('opacity', ringOpacity);

    const rotorDeg = (t * 116) % 360;
    if (r.leftRotor) r.leftRotor.setAttribute('transform', 'rotate(' + rotorDeg.toFixed(1) + ')');
    if (r.rightRotor) r.rightRotor.setAttribute('transform', 'rotate(' + (-rotorDeg).toFixed(1) + ')');

    const strikePeriod = 4.2;
    const strikePhaseShift = 2.1;
    const u = ((((t + strikePhaseShift) % strikePeriod) + strikePeriod) % strikePeriod) / strikePeriod;
    let hammerDy = 0;
    if (u >= 0.72 && u < 0.82) {
      const k = (u - 0.72) / 0.10;
      hammerDy = -8 * Math.sin(k * Math.PI * 0.5);
    } else if (u >= 0.82 && u < 0.855) {
      const k = (u - 0.82) / 0.035;
      hammerDy = -8 + 41 * (k * k);
    } else if (u >= 0.855 && u < 0.885) {
      const k = (u - 0.855) / 0.030;
      hammerDy = 33 - 4 * Math.sin(k * Math.PI);
    } else if (u >= 0.885) {
      const k = (u - 0.885) / 0.115;
      hammerDy = 33 * (1 - this._smoothstep(k));
    }
    if (r.hammer) r.hammer.setAttribute('transform', 'translate(0,' + hammerDy.toFixed(2) + ')');

    const strikeMoment = strikePeriod * 0.855;
    const sinceStrike = ((((t + strikePhaseShift - strikeMoment) % strikePeriod) + strikePeriod) % strikePeriod);

    if (r.impactFlash) {
      if (sinceStrike < 0.28) {
        const fk = sinceStrike / 0.28;
        const fScale = 0.45 + 0.85 * this._smoothstep(fk);
        const fOp = (1 - fk) * impactW;
        r.impactFlash.setAttribute('transform', 'scale(' + fScale.toFixed(2) + ')');
        r.impactFlash.setAttribute('opacity', fOp.toFixed(3));
      } else {
        r.impactFlash.setAttribute('opacity', '0');
      }
    }

    if (r.impactBand) {
      if (sinceStrike < 0.42) {
        r.impactBand.setAttribute('opacity', ((1 - sinceStrike / 0.42) * impactW).toFixed(3));
      } else {
        r.impactBand.setAttribute('opacity', '0');
      }
    }

    const leftCount = r.leftWaves.length;
    const leftMinR = 16;
    const leftMaxR = 250;
    const leftRange = leftMaxR - leftMinR;
    const leftSpeed = 0.34;
    for (let i = 0; i < leftCount; i += 1) {
      const p = (((t * leftSpeed + i / leftCount) % 1) + 1) % 1;
      const rad = leftMinR + p * leftRange;
      const fadeIn = p < 0.1 ? p / 0.1 : 1;
      const fadeOut = p > 0.78 ? (1 - p) / 0.22 : 1;
      const op = fadeIn * fadeOut * (0.45 + 0.45 * steadyW);
      r.leftWaves[i].setAttribute('d', this._arcPath(498, 640, 1, rad, 0.24));
      r.leftWaves[i].setAttribute('opacity', op.toFixed(3));
    }

    const rightCount = r.rightHumWaves.length;
    const rightMinR = 18;
    const rightMaxR = 254;
    const rightRange = rightMaxR - rightMinR;
    const rightSpeed = 0.34;
    for (let i = 0; i < rightCount; i += 1) {
      const p = (((t * rightSpeed + i / rightCount + 0.18) % 1) + 1) % 1;
      const rad = rightMinR + p * rightRange;
      const fadeIn = p < 0.1 ? p / 0.1 : 1;
      const fadeOut = p > 0.78 ? (1 - p) / 0.22 : 1;
      const op = fadeIn * fadeOut * 0.46;
      r.rightHumWaves[i].setAttribute('d', this._arcPath(1426, 640, -1, rad, 0.22));
      r.rightHumWaves[i].setAttribute('opacity', op.toFixed(3));
    }

    const impactDelays = [0, 0.10, 0.20];
    const impactTravel = 1.05;
    for (let i = 0; i < r.impactArcs.length; i += 1) {
      const age = sinceStrike - impactDelays[i];
      if (age >= 0 && age <= impactTravel) {
        const p = age / impactTravel;
        const rad = 22 + p * 252;
        const fadeOut = p > 0.68 ? (1 - p) / 0.32 : 1;
        const op = fadeOut * impactW * (1 - i * 0.12);
        r.impactArcs[i].setAttribute('d', this._arcPath(1432, 650, -1, rad, 0.27));
        r.impactArcs[i].setAttribute('opacity', op.toFixed(3));
      } else {
        r.impactArcs[i].setAttribute('opacity', '0');
      }
    }

    const corridorLeft = -120;
    const corridorSpan = 2160;
    const walkSpeed = 56;
    const strideOmega = 4.6;
    for (let i = 0; i < r.workers.length; i += 1) {
      const w = r.workers[i];
      const raw = (180 + i * 360 + t * walkSpeed - corridorLeft) % corridorSpan;
      const x = ((raw + corridorSpan) % corridorSpan) + corridorLeft;
      const phase = t * strideOmega + i * 1.15;
      const swing = Math.sin(phase);
      const bob = Math.abs(swing) * 2.6;
      const legDeg = swing * 25;
      const armDeg = swing * 19;

      w.root.setAttribute('transform', 'translate(' + x.toFixed(1) + ',' + (802 - bob).toFixed(1) + ')');
      w.frontLeg.setAttribute('transform', 'rotate(' + legDeg.toFixed(1) + ')');
      w.backLeg.setAttribute('transform', 'rotate(' + (-legDeg).toFixed(1) + ')');
      w.frontArm.setAttribute('transform', 'rotate(' + (-armDeg).toFixed(1) + ')');
      w.backArm.setAttribute('transform', 'rotate(' + armDeg.toFixed(1) + ')');
    }
  },

  dispose() {
    if (this._refs) {
      if (this._refs.leftWavesHost) this._refs.leftWavesHost.innerHTML = '';
      if (this._refs.rightHumHost) this._refs.rightHumHost.innerHTML = '';
      if (this._refs.impactArcsHost) this._refs.impactArcsHost.innerHTML = '';
      if (this._refs.workersHost) this._refs.workersHost.innerHTML = '';
    }
    this._refs = null;
  },
});

JSON
FILE: layout.json
{
  "p1": { "x": 108, "y": 244, "w": 1704, "plate": true },
  "p2": { "x": 108, "y": 378, "w": 822, "plate": true },
  "p3": { "x": 990, "y": 378, "w": 822, "plate": true }
}
