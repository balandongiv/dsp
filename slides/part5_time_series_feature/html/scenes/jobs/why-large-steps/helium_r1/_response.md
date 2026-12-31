JavaScript
FILE: scene.svg.js
const ART = `
<svg id="why-large-steps-svg" viewBox="0 236 1920 628" width="1920" height="628" xmlns="http://www.w3.org/2000/svg">
  <defs>
    <clipPath id="why-large-steps-clip-forearm">
      <path d="M22 -52 C-28 -78 -118 -88 -228 -86 C-338 -84 -448 -62 -542 -48 C-576 -43 -600 -42 -618 -42 L-618 42 C-600 42 -576 44 -542 52 C-448 72 -332 92 -218 89 C-114 86 -34 74 20 52 C52 38 66 18 66 0 C66 -18 52 -36 22 -52 Z"/>
    </clipPath>
    <clipPath id="why-large-steps-clip-screen">
      <rect x="160" y="654" width="372" height="160" rx="12"/>
    </clipPath>
  </defs>

  <g id="why-large-steps-ground-shadow">
    <ellipse cx="364" cy="840" rx="268" ry="10" fill="var(--sk-pale-strong)"/>
    <ellipse cx="364" cy="839" rx="218" ry="5" fill="var(--sk-pale-border)" opacity="0.55"/>
  </g>

  <g id="why-large-steps-sweep-guide">
    <path d="M1268.5 425.1 A615 615 0 0 0 1257.0 753.5" fill="none" stroke="var(--sk-pale-border)" stroke-width="3" stroke-dasharray="10 9" stroke-linecap="round"/>
    <path d="M1268.5 425.1 A615 615 0 0 0 1257.0 466.5" fill="none" stroke="var(--sk-blue-line)" stroke-width="4" stroke-linecap="round"/>
    <path d="M1248.4 711.5 A615 615 0 0 0 1257.0 753.5" fill="none" stroke="var(--sk-blue-line)" stroke-width="4" stroke-linecap="round"/>
    <polygon points="1268.5,425.1 1273.0,446.8 1253.8,440.9" fill="var(--sk-blue-line)" stroke="var(--sk-navy)" stroke-width="2" stroke-linejoin="round"/>
    <polygon points="1257.0,753.5 1262.1,732.0 1242.8,736.6" fill="var(--sk-blue-line)" stroke="var(--sk-navy)" stroke-width="2" stroke-linejoin="round"/>
    <line x1="1229" y1="505.2" x2="1267" y2="511.6" stroke="var(--sk-pale-border)" stroke-width="2.5" stroke-linecap="round"/>
    <line x1="1225" y1="670.6" x2="1261" y2="667.2" stroke="var(--sk-pale-border)" stroke-width="2.5" stroke-linecap="round"/>
    <path d="M1238 610 L1248 610" stroke="var(--sk-pale-border)" stroke-width="2.5" stroke-linecap="round"/>
  </g>

  <g id="why-large-steps-elbow-base">
    <path d="M1852 544 C1884 530 1916 516 1960 504 L1960 698 C1918 692 1882 686 1850 676 C1818 666 1798 640 1798 610 C1798 580 1818 558 1852 544 Z" fill="var(--sk-pale)"/>
    <path d="M1850 676 C1882 686 1918 692 1960 698 L1960 644 C1912 644 1874 646 1816 646 C1824 660 1835 670 1850 676 Z" fill="var(--sk-pale-strong)"/>
    <path d="M1872 560 C1896 550 1924 542 1956 534 M1868 656 C1896 664 1926 670 1956 674" fill="none" stroke="var(--sk-pale-border)" stroke-width="2.4" stroke-linecap="round"/>
    <path d="M1852 544 C1884 530 1916 516 1960 504 M1960 698 C1918 692 1882 686 1850 676" fill="none" stroke="var(--sk-navy)" stroke-width="4.5" stroke-linecap="round"/>
    <circle cx="1855" cy="610" r="26" fill="var(--sk-card)" stroke="var(--sk-blue-line)" stroke-width="3" opacity="0.6"/>
  </g>

  <g id="why-large-steps-arm-pivot" transform="translate(1855 610)">
    <g id="why-large-steps-wrist-joint" transform="translate(-615 0)">
      <g id="why-large-steps-finger-pinky" transform="translate(-148 32)">
        <g id="why-large-steps-pinky-p1" transform="rotate(-12)">
          <path d="M0 -10 L-48 -8.8 C-56 -8.8 -56 8.8 -48 8.8 L0 10 C8 10 8 -10 0 -10 Z" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="3.6" stroke-linejoin="round"/>
          <path d="M-2 3 L-47 2.8 L-47 7.6 L-2 8.4 Z" fill="var(--sk-pale-strong)"/>
          <line x1="-22" y1="-4.5" x2="-22" y2="4.5" stroke="var(--sk-pale-border)" stroke-width="2" stroke-linecap="round"/>
          <g id="why-large-steps-pinky-p2" transform="translate(-48 0) rotate(-18)">
            <path d="M0 -8.5 L-32 -7.6 C-39 -7.6 -39 7.6 -32 7.6 L0 8.5 C7 8.5 7 -8.5 0 -8.5 Z" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="3.4" stroke-linejoin="round"/>
            <path d="M-2 2.4 L-31 2.2 L-31 6.4 L-2 7.1 Z" fill="var(--sk-pale-strong)"/>
            <line x1="-15" y1="-3.5" x2="-15" y2="3.5" stroke="var(--sk-pale-border)" stroke-width="1.8" stroke-linecap="round"/>
            <g id="why-large-steps-pinky-p3" transform="translate(-32 0) rotate(-10)">
              <path d="M0 -7.5 L-22 -6.5 C-28 -5.5 -28 5.5 -22 6.5 L0 7.5 C6 7.5 6 -7.5 0 -7.5 Z" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="3.2" stroke-linejoin="round"/>
              <path d="M-12 -6 C-18 -6 -22 -4 -22 -1 L-12 -1 Z" fill="var(--sk-card)" stroke="var(--sk-blue-line)" stroke-width="1.8" stroke-linejoin="round"/>
            </g>
          </g>
        </g>
      </g>

      <g id="why-large-steps-finger-ring" transform="translate(-166 12)">
        <g id="why-large-steps-ring-p1" transform="rotate(-8)">
          <path d="M0 -11 L-62 -9.8 C-71 -9.8 -71 9.8 -62 9.8 L0 11 C9 11 9 -11 0 -11 Z" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="3.8" stroke-linejoin="round"/>
          <path d="M-2 3.2 L-61 2.8 L-61 8.5 L-2 9.4 Z" fill="var(--sk-pale-strong)"/>
          <line x1="-29" y1="-5" x2="-29" y2="5" stroke="var(--sk-pale-border)" stroke-width="2" stroke-linecap="round"/>
          <g id="why-large-steps-ring-p2" transform="translate(-62 0) rotate(-14)">
            <path d="M0 -9.5 L-40 -8.5 C-48 -8.5 -48 8.5 -40 8.5 L0 9.5 C8 9.5 8 -9.5 0 -9.5 Z" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="3.6" stroke-linejoin="round"/>
            <path d="M-2 2.8 L-39 2.4 L-39 7.2 L-2 8.1 Z" fill="var(--sk-pale-strong)"/>
            <line x1="-19" y1="-4" x2="-19" y2="4" stroke="var(--sk-pale-border)" stroke-width="1.9" stroke-linecap="round"/>
            <g id="why-large-steps-ring-p3" transform="translate(-40 0) rotate(-10)">
              <path d="M0 -8.5 L-26 -7.2 C-32 -6 -32 6 -26 7.2 L0 8.5 C7 8.5 7 -8.5 0 -8.5 Z" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="3.4" stroke-linejoin="round"/>
              <path d="M-14 -6.8 C-21 -6.8 -26 -4.5 -26 -1.2 L-14 -1.2 Z" fill="var(--sk-card)" stroke="var(--sk-blue-line)" stroke-width="1.9" stroke-linejoin="round"/>
            </g>
          </g>
        </g>
      </g>

      <g id="why-large-steps-finger-middle" transform="translate(-174 -10)">
        <g id="why-large-steps-middle-p1" transform="rotate(-6)">
          <path d="M0 -11.5 L-68 -10.2 C-77 -10.2 -77 10.2 -68 10.2 L0 11.5 C9.5 11.5 9.5 -11.5 0 -11.5 Z" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="4" stroke-linejoin="round"/>
          <path d="M-2 3.5 L-67 3 L-67 8.8 L-2 9.8 Z" fill="var(--sk-pale-strong)"/>
          <line x1="-32" y1="-5.2" x2="-32" y2="5.2" stroke="var(--sk-pale-border)" stroke-width="2.1" stroke-linecap="round"/>
          <g id="why-large-steps-middle-p2" transform="translate(-68 0) rotate(-12)">
            <path d="M0 -10 L-44 -9 C-52 -9 -52 9 -44 9 L0 10 C8.5 10 8.5 -10 0 -10 Z" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="3.8" stroke-linejoin="round"/>
            <path d="M-2 3 L-43 2.6 L-43 7.8 L-2 8.6 Z" fill="var(--sk-pale-strong)"/>
            <line x1="-21" y1="-4.2" x2="-21" y2="4.2" stroke="var(--sk-pale-border)" stroke-width="2" stroke-linecap="round"/>
            <g id="why-large-steps-middle-p3" transform="translate(-44 0) rotate(-8)">
              <path d="M0 -9 L-28 -7.8 C-34 -6.4 -34 6.4 -28 7.8 L0 9 C7.5 9 7.5 -9 0 -9 Z" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="3.6" stroke-linejoin="round"/>
              <path d="M-15 -7.2 C-23 -7.2 -28 -4.8 -28 -1.2 L-15 -1.2 Z" fill="var(--sk-card)" stroke="var(--sk-blue-line)" stroke-width="2" stroke-linejoin="round"/>
            </g>
          </g>
        </g>
      </g>

      <g id="why-large-steps-finger-index" transform="translate(-164 -30)">
        <g id="why-large-steps-index-p1" transform="rotate(-4)">
          <path d="M0 -11 L-60 -9.8 C-69 -9.8 -69 9.8 -60 9.8 L0 11 C9 11 9 -11 0 -11 Z" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="4" stroke-linejoin="round"/>
          <path d="M-2 3.2 L-59 2.8 L-59 8.5 L-2 9.4 Z" fill="var(--sk-pale-strong)"/>
          <line x1="-28" y1="-5" x2="-28" y2="5" stroke="var(--sk-pale-border)" stroke-width="2" stroke-linecap="round"/>
          <g id="why-large-steps-index-p2" transform="translate(-60 0) rotate(-10)">
            <path d="M0 -9.5 L-39 -8.6 C-47 -8.6 -47 8.6 -39 8.6 L0 9.5 C8 9.5 8 -9.5 0 -9.5 Z" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="3.8" stroke-linejoin="round"/>
            <path d="M-2 2.8 L-38 2.4 L-38 7.3 L-2 8.1 Z" fill="var(--sk-pale-strong)"/>
            <line x1="-18" y1="-4" x2="-18" y2="4" stroke="var(--sk-pale-border)" stroke-width="1.9" stroke-linecap="round"/>
            <g id="why-large-steps-index-p3" transform="translate(-39 0) rotate(-8)">
              <path d="M0 -8.5 L-26 -7.4 C-32 -6 -32 6 -26 7.4 L0 8.5 C7 8.5 7 -8.5 0 -8.5 Z" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="3.6" stroke-linejoin="round"/>
              <path d="M-14 -6.8 C-21 -6.8 -26 -4.6 -26 -1.2 L-14 -1.2 Z" fill="var(--sk-card)" stroke="var(--sk-blue-line)" stroke-width="1.9" stroke-linejoin="round"/>
            </g>
          </g>
        </g>
      </g>

      <g id="why-large-steps-palm">
        <path d="M12 -42 C-24 -44 -68 -52 -118 -46 C-144 -43 -164 -44 -176 -36 C-188 -24 -188 18 -172 34 C-156 50 -130 56 -96 54 C-56 52 -18 46 12 42 Z" fill="var(--sk-pale)"/>
        <path d="M-22 14 C-58 24 -116 28 -164 20 C-166 28 -168 32 -172 34 C-156 50 -130 56 -96 54 C-56 52 -18 46 12 42 L12 10 C0 10 -12 11 -22 14 Z" fill="var(--sk-pale-strong)"/>
        <path d="M-20 -36 C-56 -32 -106 -28 -148 -28 M-18 -12 C-58 -10 -116 -10 -160 -10 M-22 10 C-64 12 -118 12 -156 12 M-26 30 C-62 32 -108 32 -140 30" fill="none" stroke="var(--sk-pale-border)" stroke-width="2.2" stroke-linecap="round"/>
        <path d="M-126 -30 C-122 -12 -122 12 -128 28 M-96 -28 C-98 -10 -100 10 -96 26" fill="none" stroke="var(--sk-pale-border)" stroke-width="2" stroke-linecap="round" opacity="0.8"/>
        <circle cx="-164" cy="-30" r="4" fill="var(--sk-pale-strong)" stroke="var(--sk-pale-border)" stroke-width="1.8"/>
        <circle cx="-174" cy="-10" r="4" fill="var(--sk-pale-strong)" stroke="var(--sk-pale-border)" stroke-width="1.8"/>
        <circle cx="-166" cy="12" r="4" fill="var(--sk-pale-strong)" stroke="var(--sk-pale-border)" stroke-width="1.8"/>
        <circle cx="-148" cy="32" r="4" fill="var(--sk-pale-strong)" stroke="var(--sk-pale-border)" stroke-width="1.8"/>
        <path d="M12 -42 C-24 -44 -68 -52 -118 -46 C-144 -43 -164 -44 -176 -36 C-188 -24 -188 18 -172 34 C-156 50 -130 56 -96 54 C-56 52 -18 46 12 42" fill="none" stroke="var(--sk-navy)" stroke-width="4.5" stroke-linejoin="round" stroke-linecap="round"/>
        <path d="M-38 -36 C-62 -20 -88 -12 -102 -8 C-110 -6 -118 -14 -116 -24 C-114 -36 -96 -46 -68 -48 Z" fill="var(--sk-pale)" stroke="var(--sk-pale-border)" stroke-width="2"/>
      </g>

      <g id="why-large-steps-thumb" transform="translate(-58 -28)">
        <g id="why-large-steps-thumb-p1" transform="rotate(38)">
          <path d="M0 -13.5 L-52 -11.5 C-62 -11.5 -62 11.5 -52 11.5 L0 13.5 C11 13.5 11 -13.5 0 -13.5 Z" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="4" stroke-linejoin="round"/>
          <path d="M-2 3.8 L-51 3.4 L-51 9.8 L-2 11.4 Z" fill="var(--sk-pale-strong)"/>
          <line x1="-26" y1="-6" x2="-26" y2="5.5" stroke="var(--sk-pale-border)" stroke-width="2.2" stroke-linecap="round"/>
          <g id="why-large-steps-thumb-p2" transform="translate(-52 0) rotate(-14)">
            <path d="M0 -11.5 L-36 -9.8 C-44 -8.2 -44 8.2 -36 9.8 L0 11.5 C9.5 11.5 9.5 -11.5 0 -11.5 Z" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="3.8" stroke-linejoin="round"/>
            <path d="M-19 -9 C-29 -9 -36 -6 -36 -1.5 L-19 -1.5 Z" fill="var(--sk-card)" stroke="var(--sk-blue-line)" stroke-width="2.1" stroke-linejoin="round"/>
          </g>
        </g>
      </g>
    </g>

    <g id="why-large-steps-forearm-skin">
      <path d="M22 -52 C-28 -78 -118 -88 -228 -86 C-338 -84 -448 -62 -542 -48 C-576 -43 -600 -42 -618 -42 L-618 42 C-600 42 -576 44 -542 52 C-448 72 -332 92 -218 89 C-114 86 -34 74 20 52 C52 38 66 18 66 0 C66 -18 52 -36 22 -52 Z" fill="var(--sk-pale)"/>
      <path d="M20 52 C52 38 66 18 66 0 C40 16 -12 34 -112 44 C-232 56 -394 46 -542 28 L-618 22 L-618 42 C-600 42 -576 44 -542 52 C-448 72 -332 92 -218 89 C-114 86 -34 74 20 52 Z" fill="var(--sk-pale-strong)"/>
    </g>

    <g id="why-large-steps-muscle-bundles" clip-path="url(#why-large-steps-clip-forearm)">
      <path d="M-16 -44 C-92 -72 -184 -80 -286 -78 C-388 -76 -472 -58 -558 -40 L-624 -34 L-624 -24 C-552 -24 -470 -36 -372 -42 C-262 -48 -148 -46 -32 -32 Z" fill="var(--sk-pale-strong)" stroke="var(--sk-blue-line)" stroke-width="2.2" stroke-linejoin="round"/>
      <g id="why-large-steps-belly-ch1">
        <path d="M-38 -26 C-116 -48 -216 -56 -312 -46 C-402 -36 -484 -24 -562 -16 L-624 -12 L-624 -4 C-548 -4 -468 -8 -378 -10 C-278 -12 -164 -10 -46 -12 Z" fill="var(--sk-blue-mid)" opacity="0.22" stroke="var(--sk-blue-line)" stroke-width="2.4" stroke-linejoin="round"/>
        <path d="M-86 -28 C-178 -42 -268 -44 -362 -34 M-104 -20 C-192 -30 -282 -30 -374 -22 M-130 -14 C-214 -20 -296 -20 -382 -14" fill="none" stroke="var(--sk-blue-line)" stroke-width="1.8" stroke-linecap="round"/>
      </g>
      <path d="M-42 -8 C-138 -8 -248 -12 -346 -6 C-436 0 -512 4 -578 6 L-624 6 L-624 14 C-556 14 -478 16 -386 18 C-276 20 -158 14 -48 4 Z" fill="var(--sk-pale-strong)" stroke="var(--sk-pale-border)" stroke-width="2" stroke-linejoin="round"/>
      <g id="why-large-steps-belly-ch2">
        <path d="M-36 10 C-128 16 -232 16 -326 24 C-412 32 -492 34 -566 28 L-624 24 L-624 32 C-548 36 -466 44 -378 52 C-268 62 -152 54 -36 30 Z" fill="var(--sk-blue-mid)" opacity="0.22" stroke="var(--sk-blue-line)" stroke-width="2.4" stroke-linejoin="round"/>
        <path d="M-88 26 C-180 28 -276 30 -372 36 M-110 38 C-204 42 -294 42 -384 44 M-140 48 C-228 52 -310 52 -390 48" fill="none" stroke="var(--sk-blue-line)" stroke-width="1.8" stroke-linecap="round"/>
      </g>
      <path d="M-24 36 C-102 64 -202 82 -306 78 C-402 74 -486 58 -564 42 L-624 38 L-624 46 C-550 52 -466 68 -368 84 C-258 100 -132 92 -22 52 Z" fill="var(--sk-pale-strong)" stroke="var(--sk-blue-line)" stroke-width="2.2" stroke-linejoin="round"/>
      <path d="M-482 -26 C-532 -24 -578 -24 -624 -22 M-476 -8 C-526 -6 -576 -6 -624 -4 M-470 10 C-524 12 -576 12 -624 14 M-468 28 C-522 30 -574 30 -624 28" fill="none" stroke="var(--sk-card)" stroke-width="3.6" stroke-linecap="round"/>
      <path d="M-482 -26 C-532 -24 -578 -24 -624 -22 M-476 -8 C-526 -6 -576 -6 -624 -4 M-470 10 C-524 12 -576 12 -624 14 M-468 28 C-522 30 -574 30 -624 28" fill="none" stroke="var(--sk-blue-line)" stroke-width="1.4" stroke-linecap="round"/>
      <rect x="-606" y="-44" width="22" height="88" rx="6" fill="var(--sk-pale)" opacity="0.88" stroke="var(--sk-pale-border)" stroke-width="2" stroke-dasharray="5 4"/>
      <path d="M-18 -56 C-54 -40 -74 -18 -74 0 C-74 22 -52 44 -16 58" fill="none" stroke="var(--sk-pale-border)" stroke-width="2.4" stroke-linecap="round"/>
      <path d="M-76 -60 C-146 -68 -216 -72 -284 -68 M-112 64 C-188 70 -266 72 -346 66" fill="none" stroke="var(--sk-pale-border)" stroke-width="1.8" stroke-linecap="round"/>
    </g>

    <g id="why-large-steps-forearm-outline">
      <path d="M22 -52 C-28 -78 -118 -88 -228 -86 C-338 -84 -448 -62 -542 -48 C-576 -43 -600 -42 -618 -42 L-618 42 C-600 42 -576 44 -542 52 C-448 72 -332 92 -218 89 C-114 86 -34 74 20 52 C52 38 66 18 66 0 C66 -18 52 -36 22 -52 Z" fill="none" stroke="var(--sk-navy)" stroke-width="4.5" stroke-linejoin="round" stroke-linecap="round"/>
      <path d="M-18 -38 C-14 -14 -16 14 -20 38 M32 -28 C44 -12 44 12 30 28 M-586 -38 C-582 -12 -582 14 -586 38 M-598 -38 C-596 -10 -596 14 -598 38" fill="none" stroke="var(--sk-pale-border)" stroke-width="2.2" stroke-linecap="round"/>
      <circle cx="0" cy="0" r="8" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="3"/>
      <line x1="-14" y1="0" x2="14" y2="0" stroke="var(--sk-blue-line)" stroke-width="2" stroke-linecap="round"/>
      <line x1="0" y1="-14" x2="0" y2="14" stroke="var(--sk-blue-line)" stroke-width="2" stroke-linecap="round"/>
    </g>

    <g id="why-large-steps-sleeve-band">
      <rect x="-346" y="-92" width="164" height="14" rx="7" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="3.5"/>
      <rect x="-346" y="80" width="164" height="14" rx="7" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="3.5"/>
      <path d="M-352 -84 C-352 -89 -346 -92 -340 -92 L-190 -92 C-184 -92 -178 -89 -178 -84 L-178 86 C-178 91 -184 94 -190 94 L-340 94 C-346 94 -352 91 -352 86 Z" fill="var(--sk-card)"/>
      <path d="M-352 44 L-178 44 L-178 86 C-178 91 -184 94 -190 94 L-340 94 C-346 94 -352 91 -352 86 Z" fill="var(--sk-pale-strong)"/>
      <rect x="-352" y="-92" width="174" height="14" rx="5" fill="var(--sk-blue-band)"/>
      <rect x="-352" y="80" width="174" height="14" rx="5" fill="var(--sk-blue-band)"/>
      <path d="M-352 -84 C-352 -89 -346 -92 -340 -92 L-190 -92 C-184 -92 -178 -89 -178 -84 L-178 86 C-178 91 -184 94 -190 94 L-340 94 C-346 94 -352 91 -352 86 Z" fill="none" stroke="var(--sk-navy)" stroke-width="4.2" stroke-linejoin="round"/>
      <line x1="-344" y1="-72" x2="-186" y2="-72" stroke="var(--sk-pale-border)" stroke-width="2" stroke-dasharray="6 5"/>
      <line x1="-344" y1="74" x2="-186" y2="74" stroke="var(--sk-pale-border)" stroke-width="2" stroke-dasharray="6 5"/>
      <rect x="-296" y="-100" width="60" height="16" rx="6" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="3"/>
      <line x1="-284" y1="-92" x2="-248" y2="-92" stroke="var(--sk-blue-line)" stroke-width="2.2" stroke-linecap="round"/>

      <path d="M-306 -36 L-328 -36 L-328 92 M-306 36 L-306 92" fill="none" stroke="var(--sk-navy)" stroke-width="3" stroke-linecap="round" stroke-linejoin="round"/>

      <g id="why-large-steps-electrode-1" transform="translate(-302 -36)">
        <circle id="why-large-steps-elec1-pulse" cx="0" cy="0" r="24" fill="none" stroke="var(--sk-blue-mid)" stroke-width="4" opacity="0"/>
        <circle cx="0" cy="0" r="19" fill="var(--sk-blue-deep)" stroke="var(--sk-navy)" stroke-width="3"/>
        <circle cx="0" cy="0" r="13" fill="var(--sk-card)" stroke="var(--sk-blue-line)" stroke-width="2"/>
        <circle id="why-large-steps-elec1-dot" cx="0" cy="0" r="6.5" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="1.8"/>
        <rect x="-2" y="-23" width="4" height="5" rx="1.5" fill="var(--sk-navy)"/>
      </g>

      <g id="why-large-steps-electrode-2" transform="translate(-302 36)">
        <circle id="why-large-steps-elec2-pulse" cx="0" cy="0" r="24" fill="none" stroke="var(--sk-blue-mid)" stroke-width="4" opacity="0"/>
        <circle cx="0" cy="0" r="19" fill="var(--sk-blue-deep)" stroke="var(--sk-navy)" stroke-width="3"/>
        <circle cx="0" cy="0" r="13" fill="var(--sk-card)" stroke="var(--sk-blue-line)" stroke-width="2"/>
        <circle id="why-large-steps-elec2-dot" cx="0" cy="0" r="6.5" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="1.8"/>
        <rect x="-2" y="18" width="4" height="5" rx="1.5" fill="var(--sk-navy)"/>
      </g>

      <g id="why-large-steps-slot-empty-1" transform="translate(-226 -36)">
        <circle cx="0" cy="0" r="18" fill="var(--sk-pale)" stroke="var(--sk-blue-line)" stroke-width="3" stroke-dasharray="7 6"/>
        <circle cx="0" cy="0" r="3" fill="var(--sk-pale-border)"/>
      </g>

      <g id="why-large-steps-slot-empty-2" transform="translate(-226 36)">
        <circle cx="0" cy="0" r="18" fill="var(--sk-pale)" stroke="var(--sk-blue-line)" stroke-width="3" stroke-dasharray="7 6"/>
        <circle cx="0" cy="0" r="3" fill="var(--sk-pale-border)"/>
      </g>

      <rect x="-324" y="84" width="36" height="18" rx="6" fill="var(--sk-blue-deep)" stroke="var(--sk-navy)" stroke-width="3"/>
      <rect x="-318" y="99" width="8" height="10" rx="2.5" fill="var(--sk-blue-line)" stroke="var(--sk-navy)" stroke-width="2"/>
      <rect x="-302" y="99" width="8" height="10" rx="2.5" fill="var(--sk-navy)" stroke="var(--sk-navy)" stroke-width="2"/>
    </g>
  </g>

  <g id="why-large-steps-cables">
    <path id="why-large-steps-cable-2" d="M1552 710 C1548 776 1440 828 1100 828 C840 828 730 778 626 774" fill="none" stroke="var(--sk-navy)" stroke-width="5.5" stroke-linecap="round"/>
    <path id="why-large-steps-cable-1" d="M1538 708 C1532 768 1424 818 1094 818 C836 818 726 752 626 746" fill="none" stroke="var(--sk-blue-line)" stroke-width="5.5" stroke-linecap="round"/>
    <g id="why-large-steps-clip-0" transform="translate(1418 800)">
      <rect x="-7" y="-12" width="14" height="24" rx="4" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="2.6"/>
      <line x1="-7" y1="0" x2="7" y2="0" stroke="var(--sk-blue-line)" stroke-width="2"/>
    </g>
    <g id="why-large-steps-clip-1" transform="translate(1100 823)">
      <rect x="-7" y="-12" width="14" height="24" rx="4" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="2.6"/>
      <line x1="-7" y1="0" x2="7" y2="0" stroke="var(--sk-blue-line)" stroke-width="2"/>
    </g>
    <g id="why-large-steps-clip-2" transform="translate(796 792)">
      <rect x="-7" y="-12" width="14" height="24" rx="4" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="2.6"/>
      <line x1="-7" y1="0" x2="7" y2="0" stroke="var(--sk-blue-line)" stroke-width="2"/>
    </g>
  </g>

  <g id="why-large-steps-box-chassis">
    <rect x="136" y="828" width="52" height="12" rx="5" fill="var(--sk-blue-deep)" stroke="var(--sk-navy)" stroke-width="3.2"/>
    <rect x="538" y="828" width="52" height="12" rx="5" fill="var(--sk-blue-deep)" stroke="var(--sk-navy)" stroke-width="3.2"/>
    <rect x="148" y="626" width="38" height="12" rx="4" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="3"/>
    <rect x="155" y="621" width="14" height="8" rx="2.5" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="2.5"/>
    <rect x="612" y="726" width="22" height="68" rx="7" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="3.5"/>
    <rect x="620" y="737" width="16" height="18" rx="4" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="2.6"/>
    <rect x="620" y="765" width="16" height="18" rx="4" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="2.6"/>
    <rect x="108" y="636" width="508" height="196" rx="22" fill="var(--sk-card)"/>
    <path d="M108 796 L616 796 L616 810 C616 822 606 832 594 832 L130 832 C118 832 108 822 108 810 Z" fill="var(--sk-pale-strong)"/>
    <rect x="108" y="636" width="508" height="196" rx="22" fill="none" stroke="var(--sk-navy)" stroke-width="4.5"/>
    <rect x="118" y="646" width="488" height="176" rx="16" fill="none" stroke="var(--sk-pale-border)" stroke-width="2"/>
    <g id="why-large-steps-box-screws">
      <circle cx="128" cy="656" r="5" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="2"/>
      <line x1="125" y1="656" x2="131" y2="656" stroke="var(--sk-navy)" stroke-width="1.6"/>
      <circle cx="598" cy="656" r="5" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="2"/>
      <line x1="595" y1="656" x2="601" y2="656" stroke="var(--sk-navy)" stroke-width="1.6"/>
      <circle cx="128" cy="812" r="5" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="2"/>
      <line x1="125" y1="812" x2="131" y2="812" stroke="var(--sk-navy)" stroke-width="1.6"/>
      <circle cx="598" cy="812" r="5" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="2"/>
      <line x1="595" y1="812" x2="601" y2="812" stroke="var(--sk-navy)" stroke-width="1.6"/>
    </g>
  </g>

  <g id="why-large-steps-box-controls">
    <line x1="546" y1="656" x2="546" y2="812" stroke="var(--sk-pale-border)" stroke-width="2"/>
    <g id="why-large-steps-dial-ticks"></g>
    <circle cx="576" cy="692" r="18" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="3.2"/>
    <circle cx="576" cy="692" r="11" fill="var(--sk-card)" stroke="var(--sk-blue-line)" stroke-width="2"/>
    <line x1="576" y1="692" x2="584" y2="682" stroke="var(--sk-navy)" stroke-width="3.2" stroke-linecap="round"/>
    <rect x="559" y="728" width="34" height="5" rx="2.5" fill="var(--sk-blue-line)"/>
    <rect x="559" y="738" width="34" height="5" rx="2.5" fill="var(--sk-blue-line)"/>
    <rect x="559" y="748" width="34" height="5" rx="2.5" fill="var(--sk-blue-line)"/>
    <rect x="559" y="758" width="34" height="5" rx="2.5" fill="var(--sk-blue-line)"/>
    <rect x="560" y="776" width="32" height="14" rx="4" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="2.4"/>
    <rect x="560" y="796" width="32" height="14" rx="4" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="2.4"/>
  </g>

  <g id="why-large-steps-box-screen">
    <rect x="160" y="654" width="372" height="160" rx="12" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="3.5"/>
    <g id="why-large-steps-screen-grid" clip-path="url(#why-large-steps-clip-screen)">
      <line x1="160" y1="734" x2="532" y2="734" stroke="var(--sk-blue-line)" stroke-width="2.4"/>
      <line x1="164" y1="695" x2="528" y2="695" stroke="var(--sk-pale-border)" stroke-width="1.6"/>
      <line x1="164" y1="773" x2="528" y2="773" stroke="var(--sk-pale-border)" stroke-width="1.6"/>
      <line x1="206" y1="658" x2="206" y2="810" stroke="var(--sk-pale-border)" stroke-width="1.2" opacity="0.6"/>
      <line x1="258.5" y1="658" x2="258.5" y2="810" stroke="var(--sk-pale-border)" stroke-width="1.2" opacity="0.6"/>
      <line x1="311" y1="658" x2="311" y2="810" stroke="var(--sk-pale-border)" stroke-width="1.2" opacity="0.6"/>
      <line x1="363.5" y1="658" x2="363.5" y2="810" stroke="var(--sk-pale-border)" stroke-width="1.2" opacity="0.6"/>
      <line x1="416" y1="658" x2="416" y2="810" stroke="var(--sk-pale-border)" stroke-width="1.2" opacity="0.6"/>
      <line x1="468.5" y1="658" x2="468.5" y2="810" stroke="var(--sk-pale-border)" stroke-width="1.2" opacity="0.6"/>
    </g>

    <g id="why-large-steps-threshold-layer" opacity="0">
      <rect x="164" y="683" width="364" height="24" fill="var(--sk-card)" opacity="0.55"/>
      <line x1="164" y1="683" x2="528" y2="683" stroke="var(--sk-blue-line)" stroke-width="2.2" stroke-dasharray="8 6"/>
      <line x1="164" y1="707" x2="528" y2="707" stroke="var(--sk-blue-line)" stroke-width="2.2" stroke-dasharray="8 6"/>
      <rect x="164" y="761" width="364" height="24" fill="var(--sk-card)" opacity="0.55"/>
      <line x1="164" y1="761" x2="528" y2="761" stroke="var(--sk-blue-line)" stroke-width="2.2" stroke-dasharray="8 6"/>
      <line x1="164" y1="785" x2="528" y2="785" stroke="var(--sk-blue-line)" stroke-width="2.2" stroke-dasharray="8 6"/>
    </g>

    <g id="why-large-steps-trace-amber-highlights" opacity="0"></g>

    <g id="why-large-steps-traces-base">
      <path d="M171 697 H188.5 V689 H206 V703 H223.5 V691 H241 V701 H258.5 V685 H276 V721 H293.5 V669 H311 V705 H328.5 V689 H346 V703 H363.5 V685 H381 V699 H398.5 V687 H416 V723 H433.5 V669 H451 V705 H468.5 V691 H486 V703 H503.5 V689 H521 V697" fill="none" stroke="var(--sk-blue-line)" stroke-width="3.2" stroke-linejoin="round" stroke-linecap="round"/>
      <path d="M171 769 H188.5 V781 H206 V763 H223.5 V799 H241 V749 H258.5 V783 H276 V767 H293.5 V777 H311 V765 H328.5 V783 H346 V769 H363.5 V779 H381 V763 H398.5 V777 H416 V765 H433.5 V781 H451 V747 H468.5 V799 H486 V763 H503.5 V779 H521 V771" fill="none" stroke="var(--sk-blue-line)" stroke-width="3.2" stroke-linejoin="round" stroke-linecap="round"/>
    </g>

    <g id="why-large-steps-trace-amber-steps" opacity="0"></g>

    <g id="why-large-steps-cursor" transform="translate(171 0)">
      <line x1="0" y1="658" x2="0" y2="810" stroke="var(--sk-navy)" stroke-width="3" stroke-linecap="round"/>
      <polygon points="0,664 -7,654 7,654" fill="var(--sk-navy)"/>
      <polygon points="0,804 -7,814 7,814" fill="var(--sk-navy)"/>
      <circle cx="0" cy="695" r="4" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2.2"/>
      <circle cx="0" cy="773" r="4" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2.2"/>
    </g>

    <g id="why-large-steps-leds">
      <circle id="why-large-steps-led1-ring" cx="137" cy="695" r="13" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="2.5"/>
      <circle id="why-large-steps-led1-dot" cx="137" cy="695" r="7" fill="var(--sk-blue-mid)"/>
      <circle id="why-large-steps-led2-ring" cx="137" cy="773" r="13" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="2.5"/>
      <circle id="why-large-steps-led2-dot" cx="137" cy="773" r="7" fill="var(--sk-blue-mid)"/>
    </g>
  </g>

  <g id="why-large-steps-label-moving-arm">
    <line x1="1270" y1="356" x2="1270" y2="413" stroke="var(--sk-navy)" stroke-width="2.8" stroke-linecap="round"/>
    <circle cx="1270" cy="413" r="4" fill="var(--sk-navy)"/>
    <rect x="1140" y="296" width="264" height="60" rx="14" fill="var(--sk-card)" stroke="var(--sk-pale-border)" stroke-width="2.5"/>
    <text x="1272" y="340" text-anchor="middle" font-family="inherit" font-size="42" font-weight="650" fill="var(--sk-navy)">Moving arm</text>
  </g>

  <g id="why-large-steps-label-few-channels">
    <line id="why-large-steps-leader-few" x1="1604" y1="324" x2="1596" y2="504" stroke="var(--sk-navy)" stroke-width="2.8" stroke-linecap="round"/>
    <circle id="why-large-steps-leader-dot" cx="1596" cy="504" r="4.5" fill="var(--sk-navy)"/>
    <rect x="1456" y="264" width="316" height="60" rx="14" fill="var(--sk-card)" stroke="var(--sk-pale-border)" stroke-width="2.5"/>
    <text x="1614" y="308" text-anchor="middle" font-family="inherit" font-size="42" font-weight="650" fill="var(--sk-navy)">Few channels</text>
  </g>

  <g id="why-large-steps-label-schematic">
    <rect x="1572" y="782" width="236" height="54" rx="12" fill="var(--sk-card)" stroke="var(--sk-pale-border)" stroke-width="2.5"/>
    <text x="1690" y="822" text-anchor="middle" font-family="inherit" font-size="40" font-weight="650" fill="var(--sk-navy)">Schematic</text>
  </g>
</svg>
`;

JavaScript
FILE: scene.js
Scene.register('why-large-steps', (() => {
  const SVG_NS = 'http://www.w3.org/2000/svg';
  const PIVOT_X = 1855;
  const PIVOT_Y = 610;
  const X0 = 171;
  const DX = 17.5;
  const TRACE_SPAN = 350;
  const CURSOR_PERIOD = 5.2;
  const ARM_PERIOD = 9.0;
  const FLEX_PERIOD = 4.6;
  const BAND_HALF = 12;

  const CH1_OFFSETS = [2, -6, 8, -4, 6, -10, 26, -26, 10, -6, 8, -10, 4, -8, 28, -26, 10, -4, 8, -6, 2];
  const CH2_OFFSETS = [-4, 8, -10, 26, -24, 10, -6, 4, -8, 10, -4, 6, -10, 4, -8, 8, -26, 26, -10, 6, -2];

  const CH1_STEPS = [];
  const CH2_STEPS = [];
  for (let k = 0; k < CH1_OFFSETS.length - 1; k++) {
    if (Math.abs(CH1_OFFSETS[k + 1] - CH1_OFFSETS[k]) > BAND_HALF * 2) {
      CH1_STEPS.push({
        k,
        ch: 1,
        x: X0 + (k + 1) * DX,
        y1: 695 + CH1_OFFSETS[k],
        y2: 695 + CH1_OFFSETS[k + 1],
        notchY: 727,
      });
    }
    if (Math.abs(CH2_OFFSETS[k + 1] - CH2_OFFSETS[k]) > BAND_HALF * 2) {
      CH2_STEPS.push({
        k,
        ch: 2,
        x: X0 + (k + 1) * DX,
        y1: 773 + CH2_OFFSETS[k],
        y2: 773 + CH2_OFFSETS[k + 1],
        notchY: 805,
      });
    }
  }
  const ALL_LARGE = CH1_STEPS.concat(CH2_STEPS);

  let refs = null;
  let currentStep = 1;
  let stepStartedAt = 0;

  function el(tag, attrs, parent) {
    const node = document.createElementNS(SVG_NS, tag);
    for (const [k, v] of Object.entries(attrs)) {
      node.setAttribute(k, String(v));
    }
    if (parent) parent.appendChild(node);
    return node;
  }

  function clamp(v, lo, hi) {
    return v < lo ? lo : v > hi ? hi : v;
  }

  function smoothstep(u) {
    const x = clamp(u, 0, 1);
    return x * x * (3 - 2 * x);
  }

  function cubicPt(p0, p1, p2, p3, u) {
    const m = 1 - u;
    const m2 = m * m;
    const u2 = u * u;
    return {
      x: m2 * m * p0.x + 3 * m2 * u * p1.x + 3 * m * u2 * p2.x + u2 * u * p3.x,
      y: m2 * m * p0.y + 3 * m2 * u * p1.y + 3 * m * u2 * p2.y + u2 * u * p3.y,
      tx: 3 * m2 * (p1.x - p0.x) + 6 * m * u * (p2.x - p1.x) + 3 * u2 * (p3.x - p2.x),
      ty: 3 * m2 * (p1.y - p0.y) + 6 * m * u * (p2.y - p1.y) + 3 * u2 * (p3.y - p2.y),
    };
  }

  function setIfChanged(cache, key, node, attr, value) {
    if (cache[key] !== value) {
      cache[key] = value;
      node.setAttribute(attr, value);
    }
  }

  function buildDialTicks(container) {
    container.innerHTML = '';
    for (let i = 0; i < 7; i++) {
      const a = (-215 + i * 41.6) * Math.PI / 180;
      const x1 = (576 + 22 * Math.cos(a)).toFixed(1);
      const y1 = (692 + 22 * Math.sin(a)).toFixed(1);
      const x2 = (576 + 26.5 * Math.cos(a)).toFixed(1);
      const y2 = (692 + 26.5 * Math.sin(a)).toFixed(1);
      el('line', {
        x1, y1, x2, y2,
        stroke: 'var(--sk-pale-border)',
        'stroke-width': '2',
        'stroke-linecap': 'round',
      }, container);
    }
  }

  function buildAmberOverlays(hiLayer, stepLayer) {
    hiLayer.innerHTML = '';
    stepLayer.innerHTML = '';
    const items = [];
    for (let i = 0; i < ALL_LARGE.length; i++) {
      const st = ALL_LARGE[i];
      const top = Math.min(st.y1, st.y2);
      const h = Math.abs(st.y2 - st.y1);
      const hiG = el('g', { opacity: '0.28' }, hiLayer);
      el('rect', {
        x: (st.x - 6).toFixed(1),
        y: (top - 2).toFixed(1),
        width: '12',
        height: (h + 4).toFixed(1),
        rx: '3',
        fill: 'var(--sk-accent-soft)',
      }, hiG);

      const stG = el('g', { opacity: '0.28' }, stepLayer);
      el('line', {
        x1: st.x.toFixed(1),
        y1: st.y1.toFixed(1),
        x2: st.x.toFixed(1),
        y2: st.y2.toFixed(1),
        stroke: 'var(--sk-accent)',
        'stroke-width': '5.2',
        'stroke-linecap': 'round',
      }, stG);
      el('circle', {
        cx: st.x.toFixed(1),
        cy: st.y1.toFixed(1),
        r: '3.6',
        fill: 'var(--sk-accent)',
      }, stG);
      el('circle', {
        cx: st.x.toFixed(1),
        cy: st.y2.toFixed(1),
        r: '3.6',
        fill: 'var(--sk-accent)',
      }, stG);
      el('rect', {
        x: (st.x - 4).toFixed(1),
        y: (st.notchY - 2).toFixed(1),
        width: '8',
        height: '4.5',
        rx: '2',
        fill: 'var(--sk-accent)',
      }, stG);

      items.push({ ch: st.ch, x: st.x, hiG, stG, lastOp: '' });
    }
    return items;
  }

  return {
    setup(api) {
      const root = api.slide;
      const q = (id) => root.querySelector('#why-large-steps-' + id);

      const dialTicks = q('dial-ticks');
      const hiLayer = q('trace-amber-highlights');
      const stepLayer = q('trace-amber-steps');
      buildDialTicks(dialTicks);
      const amberItems = buildAmberOverlays(hiLayer, stepLayer);

      refs = {
        armPivot: q('arm-pivot'),
        wrist: q('wrist-joint'),
        belly1: q('belly-ch1'),
        belly2: q('belly-ch2'),
        fingers: [
          { p1: q('index-p1'), p2: q('index-p2'), p3: q('index-p3'), phase: 0.0, amp: 1.0, base: [-2, -8, -6] },
          { p1: q('middle-p1'), p2: q('middle-p2'), p3: q('middle-p3'), phase: 0.55, amp: 1.08, base: [-4, -10, -7] },
          { p1: q('ring-p1'), p2: q('ring-p2'), p3: q('ring-p3'), phase: 1.1, amp: 1.0, base: [-6, -12, -8] },
          { p1: q('pinky-p1'), p2: q('pinky-p2'), p3: q('pinky-p3'), phase: 1.65, amp: 0.85, base: [-8, -14, -8] },
        ],
        thumb1: q('thumb-p1'),
        thumb2: q('thumb-p2'),
        cable1: q('cable-1'),
        cable2: q('cable-2'),
        clips: [q('clip-0'), q('clip-1'), q('clip-2')],
        leaderLine: q('leader-few'),
        leaderDot: q('leader-dot'),
        thresholdLayer: q('threshold-layer'),
        hiLayer,
        stepLayer,
        amberItems,
        cursor: q('cursor'),
        led1Dot: q('led1-dot'),
        led2Dot: q('led2-dot'),
        elec1Dot: q('elec1-dot'),
        elec2Dot: q('elec2-dot'),
        elec1Pulse: q('elec1-pulse'),
        elec2Pulse: q('elec2-pulse'),
        cache: {},
      };

      currentStep = 1;
      stepStartedAt = 0;
    },

    step(n, api) {
      currentStep = n < 1 ? 1 : n > 2 ? 2 : n;
      stepStartedAt = api && typeof api.stepStarted === 'number' ? api.stepStarted : 0;
    },

    draw(api, t) {
      if (!refs) return;
      const cache = refs.cache;
      const stepT = Math.max(0, t - (typeof api.stepStarted === 'number' ? api.stepStarted : stepStartedAt));
      const s2Mix = currentStep >= 2 ? smoothstep(stepT / 0.55) : 0;

      // 1. Gentle forearm sweep around the elbow pivot (-5.5 to +9.5 deg)
      const armDeg = 2.0 + 7.5 * Math.sin((t * Math.PI * 2) / ARM_PERIOD - 0.35);
      const armRad = (armDeg * Math.PI) / 180;
      const cA = Math.cos(armRad);
      const sA = Math.sin(armRad);
      refs.armPivot.setAttribute(
        'transform',
        `translate(${PIVOT_X} ${PIVOT_Y}) rotate(${armDeg.toFixed(3)})`
      );

      // Subtle wrist follow-through lagging slightly behind the elbow arc
      const wristDeg = -2.2 * Math.sin((t * Math.PI * 2) / ARM_PERIOD - 1.0);
      refs.wrist.setAttribute('transform', `translate(-615 0) rotate(${wristDeg.toFixed(3)})`);

      // 2. Sequential finger flexion wave (independent rhythm from the sweep)
      const wFlex = (t * Math.PI * 2) / FLEX_PERIOD;
      let flexSum = 0;
      for (let i = 0; i < refs.fingers.length; i++) {
        const f = refs.fingers[i];
        const raw = 0.5 - 0.5 * Math.cos(wFlex - f.phase);
        const curl = raw * raw * (3 - 2 * raw) * f.amp;
        flexSum += curl;
        const a1 = f.base[0] - 26 * curl;
        const a2 = f.base[1] - 32 * curl;
        const a3 = f.base[2] - 21 * curl;
        f.p1.setAttribute('transform', `rotate(${a1.toFixed(2)})`);
        const p2Off = i === 0 ? -60 : i === 1 ? -68 : i === 2 ? -62 : -48;
        const p3Off = i === 0 ? -39 : i === 1 ? -44 : i === 2 ? -40 : -32;
        f.p2.setAttribute('transform', `translate(${p2Off} 0) rotate(${a2.toFixed(2)})`);
        f.p3.setAttribute('transform', `translate(${p3Off} 0) rotate(${a3.toFixed(2)})`);
      }

      // Gentle thumb opposition tracking the wave
      const thumbCurl = 0.5 - 0.5 * Math.cos(wFlex - 0.35);
      refs.thumb1.setAttribute('transform', `rotate(${(38 - 11 * thumbCurl).toFixed(2)})`);
      refs.thumb2.setAttribute('transform', `translate(-52 0) rotate(${(-14 - 14 * thumbCurl).toFixed(2)})`);

      // Subtle contraction bulge in the two forearm muscle bellies
      const bScale1 = 1 + 0.055 * (flexSum / 4);
      const bScale2 = 1 + 0.07 * (0.5 - 0.5 * Math.cos(wFlex - 1.1));
      refs.belly1.setAttribute('transform', `translate(0 -26) scale(1 ${bScale1.toFixed(3)}) translate(0 26)`);
      refs.belly2.setAttribute('transform', `translate(0 30) scale(1 ${bScale2.toFixed(3)}) translate(0 -30)`);

      // 3. Dynamic leader tracking the moving top edge of the electrode sleeve
      const topX = -265;
      const topY = -92;
      const lX = PIVOT_X + topX * cA - topY * sA;
      const lY = PIVOT_Y + topX * sA + topY * cA;
      refs.leaderLine.setAttribute('x2', lX.toFixed(1));
      refs.leaderLine.setAttribute('y2', (lY - 2).toFixed(1));
      refs.leaderDot.setAttribute('cx', lX.toFixed(1));
      refs.leaderDot.setAttribute('cy', (lY - 2).toFixed(1));

      // 4. Twin cable pair flexing dynamically from sleeve boot into box jacks
      const bootX = -304;
      const bootY = 98;
      const sx1 = PIVOT_X + (bootX - 8) * cA - bootY * sA;
      const sy1 = PIVOT_Y + (bootX - 8) * sA + bootY * cA;
      const sx2 = PIVOT_X + (bootX + 8) * cA - bootY * sA;
      const sy2 = PIVOT_Y + (bootX + 8) * sA + bootY * cA;

      const sway = 2.6 * Math.sin(t * 1.9);
      const sag = (sy1 - 650) * 0.14;
      const p0a = { x: sx1, y: sy1 };
      const p1a = { x: sx1 - sA * 68 - 22, y: sy1 + cA * 68 };
      const mA = { x: 1094 + sway * 1.8, y: 814 + sag + sway * 0.4 };
      const p2a = { x: 1320, y: 816 + sag * 0.6 };
      const p3a = { x: 868, y: 812 + sag * 0.35 };
      const p4a = { x: 730, y: 760 };
      const endA = { x: 626, y: 746 };

      const p0b = { x: sx2, y: sy2 };
      const p1b = { x: sx2 - sA * 76 - 16, y: sy2 + cA * 76 };
      const mB = { x: 1100 + sway * 1.8, y: 825 + sag + sway * 0.4 };
      const p2b = { x: 1338, y: 827 + sag * 0.6 };
      const p3b = { x: 874, y: 823 + sag * 0.35 };
      const p4b = { x: 736, y: 780 };
      const endB = { x: 626, y: 774 };

      refs.cable1.setAttribute(
        'd',
        `M${p0a.x.toFixed(1)} ${p0a.y.toFixed(1)} C${p1a.x.toFixed(1)} ${p1a.y.toFixed(1)} ${p2a.x.toFixed(1)} ${p2a.y.toFixed(1)} ${mA.x.toFixed(1)} ${mA.y.toFixed(1)} C${p3a.x.toFixed(1)} ${p3a.y.toFixed(1)} ${p4a.x.toFixed(1)} ${p4a.y.toFixed(1)} ${endA.x} ${endA.y}`
      );
      refs.cable2.setAttribute(
        'd',
        `M${p0b.x.toFixed(1)} ${p0b.y.toFixed(1)} C${p1b.x.toFixed(1)} ${p1b.y.toFixed(1)} ${p2b.x.toFixed(1)} ${p2b.y.toFixed(1)} ${mB.x.toFixed(1)} ${mB.y.toFixed(1)} C${p3b.x.toFixed(1)} ${p3b.y.toFixed(1)} ${p4b.x.toFixed(1)} ${p4b.y.toFixed(1)} ${endB.x} ${endB.y}`
      );

      // Update the 3 molded clips sitting along the twin cable centerline
      const clipSpec = [
        { seg: 0, u: 0.45 },
        { seg: 0, u: 0.99 },
        { seg: 1, u: 0.56 },
      ];
      for (let i = 0; i < clipSpec.length; i++) {
        const sp = clipSpec[i];
        const ptA = sp.seg === 0
          ? cubicPt(p0a, p1a, p2a, mA, sp.u)
          : cubicPt(mA, p3a, p4a, endA, sp.u);
        const ptB = sp.seg === 0
          ? cubicPt(p0b, p1b, p2b, mB, sp.u)
          : cubicPt(mB, p3b, p4b, endB, sp.u);
        const cx = (ptA.x + ptB.x) * 0.5;
        const cy = (ptA.y + ptB.y) * 0.5;
        const ang = (Math.atan2(ptA.ty + ptB.ty, ptA.tx + ptB.tx) * 180) / Math.PI;
        refs.clips[i].setAttribute(
          'transform',
          `translate(${cx.toFixed(1)} ${cy.toFixed(1)}) rotate(${ang.toFixed(1)})`
        );
      }

      // 5. Running cursor across both unscaled traces
      const uCur = ((t % CURSOR_PERIOD) + CURSOR_PERIOD) % CURSOR_PERIOD / CURSOR_PERIOD;
      const curX = X0 + uCur * TRACE_SPAN;
      refs.cursor.setAttribute('transform', `translate(${curX.toFixed(1)} 0)`);

      // Step 2 reveals dashed threshold band & amber step markers cleanly
      const s2Str = s2Mix.toFixed(3);
      setIfChanged(cache, 's2Layer', refs.thresholdLayer, 'opacity', s2Str);
      setIfChanged(cache, 's2Hi', refs.hiLayer, 'opacity', s2Str);
      setIfChanged(cache, 's2St', refs.stepLayer, 'opacity', s2Str);

      let hit1 = 0;
      let hit2 = 0;
      if (s2Mix > 0.005) {
        for (let i = 0; i < refs.amberItems.length; i++) {
          const item = refs.amberItems[i];
          const passed = curX >= item.x - 4;
          const dist = Math.abs(curX - item.x);
          if (dist < 22) {
            const p = 1 - dist / 22;
            if (item.ch === 1) hit1 = Math.max(hit1, p);
            else hit2 = Math.max(hit2, p);
          }
          const op = passed ? '1' : '0.32';
          if (item.lastOp !== op) {
            item.lastOp = op;
            item.stG.setAttribute('opacity', op);
            item.hiG.setAttribute('opacity', passed ? '0.9' : '0.22');
          }
        }
      }

      // Quiet idle pulse for Step 1, amber trigger flash when crossing large steps in Step 2
      const idle1 = 0.25 + 0.2 * Math.sin(t * 2.2);
      const idle2 = 0.25 + 0.2 * Math.sin(t * 2.2 + 1.4);
      const hot1 = s2Mix * hit1;
      const hot2 = s2Mix * hit2;

      setIfChanged(cache, 'l1Fill', refs.led1Dot, 'fill', hot1 > 0.2 ? 'var(--sk-accent)' : 'var(--sk-blue-mid)');
      setIfChanged(cache, 'l2Fill', refs.led2Dot, 'fill', hot2 > 0.2 ? 'var(--sk-accent)' : 'var(--sk-blue-mid)');
      setIfChanged(cache, 'e1Fill', refs.elec1Dot, 'fill', hot1 > 0.2 ? 'var(--sk-accent)' : 'var(--sk-blue-mid)');
      setIfChanged(cache, 'e2Fill', refs.elec2Dot, 'fill', hot2 > 0.2 ? 'var(--sk-accent)' : 'var(--sk-blue-mid)');

      setIfChanged(cache, 'e1Strk', refs.elec1Pulse, 'stroke', hot1 > 0.15 ? 'var(--sk-accent)' : 'var(--sk-blue-mid)');
      setIfChanged(cache, 'e2Strk', refs.elec2Pulse, 'stroke', hot2 > 0.15 ? 'var(--sk-accent)' : 'var(--sk-blue-mid)');
      refs.elec1Pulse.setAttribute('r', (22 + 7 * (hot1 > 0.15 ? hot1 : idle1 * 0.45)).toFixed(1));
      refs.elec1Pulse.setAttribute('opacity', (hot1 > 0.15 ? hot1 * 0.95 : idle1 * 0.55).toFixed(2));
      refs.elec2Pulse.setAttribute('r', (22 + 7 * (hot2 > 0.15 ? hot2 : idle2 * 0.45)).toFixed(1));
      refs.elec2Pulse.setAttribute('opacity', (hot2 > 0.15 ? hot2 * 0.95 : idle2 * 0.55).toFixed(2));
    },

    dispose() {
      refs = null;
    },
  };
})());

JSON
FILE: layout.json
{
  "p1": { "x": 108, "y": 256, "w": 820 },
  "p2": { "x": 108, "y": 442, "w": 780 }
}
