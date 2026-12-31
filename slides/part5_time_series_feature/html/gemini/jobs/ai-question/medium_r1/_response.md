JavaScript
FILE: scene.svg.js
const ART = `
<svg viewBox="0 236 1920 640" width="1920" height="640" xmlns="http://www.w3.org/2000/svg">
  <defs>
    <clipPath id="ai-question-strip-clip">
      <rect x="401" y="380" width="598" height="96" rx="10"/>
    </clipPath>
    <clipPath id="ai-question-window-clip">
      <rect x="1009" y="376" width="225" height="104" rx="8"/>
    </clipPath>
    <clipPath id="ai-question-entry-clip">
      <rect x="0" y="502" width="234" height="52"/>
    </clipPath>
    <clipPath id="ai-question-exit-clip">
      <rect x="1364" y="476" width="556" height="52"/>
    </clipPath>

    <!-- Reusable bolt head -->
    <g id="ai-question-bolt">
      <circle cx="0" cy="0" r="4.5" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2"/>
      <line x1="-3" y1="-2" x2="3" y2="2" stroke="var(--sk-navy)" stroke-width="1.8" stroke-linecap="round"/>
    </g>

    <!-- Reusable side-view engine silhouette (origin at bottom-center mounting feet) -->
    <g id="ai-question-engine-body">
      <!-- Exhaust nozzle (right) -->
      <path d="M24 -38 L44 -32 L44 -14 L24 -8 Z" fill="var(--sk-blue-deep)" stroke="var(--sk-navy)" stroke-width="3.5" stroke-linejoin="round"/>
      <!-- Main cylindrical casing -->
      <rect x="-24" y="-44" width="50" height="40" rx="8" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="4" stroke-linejoin="round"/>
      <!-- Lower casing shade face -->
      <path d="M-22 -18 L24 -18 L24 -8 C24 -5 21 -4 18 -4 L-18 -4 C-21 -4 -22 -5 -22 -8 Z" fill="var(--sk-pale-strong)"/>
      <!-- Intake cowling (left) -->
      <path d="M-24 -42 L-38 -36 C-42 -34 -44 -30 -44 -24 C-44 -18 -42 -14 -38 -12 L-24 -6 Z" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="4" stroke-linejoin="round"/>
      <!-- Spinner nose cone -->
      <path d="M-40 -29 L-49 -24 L-40 -19 Z" fill="var(--sk-navy)"/>
      <!-- Cooling fins on casing -->
      <line x1="-12" y1="-41" x2="-12" y2="-7" stroke="var(--sk-blue-line)" stroke-width="2.5" stroke-linecap="round"/>
      <line x1="-2" y1="-41" x2="-2" y2="-7" stroke="var(--sk-blue-line)" stroke-width="2.5" stroke-linecap="round"/>
      <line x1="8" y1="-41" x2="8" y2="-7" stroke="var(--sk-blue-line)" stroke-width="2.5" stroke-linecap="round"/>
      <line x1="18" y1="-41" x2="18" y2="-7" stroke="var(--sk-blue-line)" stroke-width="2.5" stroke-linecap="round"/>
      <!-- Top fuel manifold pipe -->
      <path d="M-14 -44 L-14 -51 L14 -51 L14 -44" fill="none" stroke="var(--sk-navy)" stroke-width="3" stroke-linecap="round" stroke-linejoin="round"/>
      <rect x="-5" y="-54" width="10" height="6" rx="2" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2"/>
      <!-- Mounting feet -->
      <rect x="-18" y="-4" width="12" height="6" rx="2" fill="var(--sk-blue-line)" stroke="var(--sk-navy)" stroke-width="2.5"/>
      <rect x="6" y="-4" width="12" height="6" rx="2" fill="var(--sk-blue-line)" stroke="var(--sk-navy)" stroke-width="2.5"/>
    </g>
  </defs>

  <!-- ==================== ROAD NETWORK: FORK IN THE ROAD ==================== -->
  <g id="ai-question-roads">
    <!-- Left incoming roadbed (x: 0..240, y: 502..554) -->
    <rect x="0" y="502" width="242" height="52" fill="var(--sk-pale)"/>
    <line x1="0" y1="502" x2="236" y2="502" stroke="var(--sk-blue-line)" stroke-width="4.5"/>
    <line x1="0" y1="554" x2="236" y2="554" stroke="var(--sk-blue-line)" stroke-width="4.5"/>
    <line x1="8" y1="528" x2="230" y2="528" stroke="var(--sk-pale-border)" stroke-width="2.5" stroke-dasharray="16 14" stroke-linecap="round"/>

    <!-- Upper branch fork curve (left) -->
    <g id="ai-question-road-upper">
      <path d="M296 512 C340 512, 344 428, 400 428" fill="none" stroke="var(--sk-pale)" stroke-width="44" stroke-linecap="butt"/>
      <path d="M296 490 C328 490, 336 406, 400 406" fill="none" stroke="var(--sk-blue-line)" stroke-width="4.5" stroke-linecap="round"/>
      <path d="M296 534 C354 534, 356 450, 400 450" fill="none" stroke="var(--sk-blue-line)" stroke-width="4.5" stroke-linecap="round"/>
      <path d="M300 512 C340 512, 344 428, 396 428" fill="none" stroke="var(--sk-pale-border)" stroke-width="2.5" stroke-dasharray="12 12" stroke-linecap="round"/>
    </g>

    <!-- Lower branch fork curve (left) & straight bed under lower instruments -->
    <g id="ai-question-road-lower">
      <path d="M296 544 C340 544, 342 628, 392 628 L1264 628" fill="none" stroke="var(--sk-pale)" stroke-width="44" stroke-linecap="butt"/>
      <path d="M296 522 C354 522, 354 606, 392 606 L1264 606" fill="none" stroke="var(--sk-blue-line)" stroke-width="4.5" stroke-linecap="round"/>
      <path d="M296 566 C328 566, 334 650, 392 650 L1264 650" fill="none" stroke="var(--sk-blue-line)" stroke-width="4.5" stroke-linecap="round"/>
      <path d="M300 544 C340 544, 342 628, 392 628" fill="none" stroke="var(--sk-pale-border)" stroke-width="2.5" stroke-dasharray="12 12" stroke-linecap="round"/>
    </g>

    <!-- Rejoining curves & merged right road (x: 1240..1920) -->
    <g id="ai-question-road-rejoin">
      <!-- Upper rejoin curve -->
      <path d="M1236 428 C1288 428, 1288 492, 1326 492" fill="none" stroke="var(--sk-pale)" stroke-width="40"/>
      <path d="M1236 408 C1298 408, 1296 472, 1326 472" fill="none" stroke="var(--sk-blue-line)" stroke-width="4.5" stroke-linecap="round"/>
      <path d="M1236 448 C1278 448, 1280 512, 1326 512" fill="none" stroke="var(--sk-blue-line)" stroke-width="4.5" stroke-linecap="round"/>
      <path d="M1240 428 C1288 428, 1288 492, 1324 492" fill="none" stroke="var(--sk-pale-border)" stroke-width="2.5" stroke-dasharray="12 12" stroke-linecap="round"/>

      <!-- Lower rejoin curve -->
      <path d="M1260 628 C1296 628, 1292 512, 1326 512" fill="none" stroke="var(--sk-pale)" stroke-width="40"/>
      <path d="M1260 608 C1284 608, 1282 492, 1326 492" fill="none" stroke="var(--sk-blue-line)" stroke-width="4.5" stroke-linecap="round"/>
      <path d="M1260 648 C1308 648, 1304 532, 
