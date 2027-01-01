const ART = `
<svg id="shuffle-motor-svg" xmlns="http://www.w3.org/2000/svg" viewBox="0 236 1920 628" width="1920" height="628">
  <defs>
    <clipPath id="shuffle-motor-clip-early">
      <rect x="474" y="256" width="1154" height="108"/>
    </clipPath>
    <clipPath id="shuffle-motor-clip-shuf">
      <rect x="474" y="450" width="1154" height="108"/>
    </clipPath>
    <g id="shuffle-motor-ball-shape">
      <circle cx="0" cy="0" r="12.5" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="3"/>
      <path d="M -7.5 7.5 A 10.6 10.6 0 0 0 7.5 -7.5 A 13.6 13.6 0 0 1 -7.5 7.5 Z" fill="var(--sk-pale-strong)"/>
      <circle cx="-4" cy="-4" r="2.6" fill="var(--sk-card)"/>
    </g>
    <g id="shuffle-motor-bolt-hex">
      <rect x="-11" y="-6" width="22" height="6" rx="1.5" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="2.5"/>
      <rect x="-8" y="-16" width="16" height="10" rx="2" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="2.5"/>
      <line x1="-2.5" y1="-16" x2="-2.5" y2="-6" stroke="var(--sk-navy)" stroke-width="2"/>
      <line x1="2.5" y1="-16" x2="2.5" y2="-6" stroke="var(--sk-navy)" stroke-width="2"/>
    </g>
  </defs>

  <g transform="translate(0 36)">
  <g id="shuffle-motor-bench">
    <rect x="0" y="256" width="1920" height="108" fill="var(--sk-pale)"/>
    <rect x="0" y="450" width="1920" height="108" fill="var(--sk-pale)"/>
    <line x1="0" y1="534" x2="342" y2="534" stroke="var(--sk-pale-border)" stroke-width="3" stroke-linecap="round"/>
    <line x1="0" y1="544" x2="96" y2="544" stroke="var(--sk-pale-border)" stroke-width="2" stroke-linecap="round"/>
    <line x1="474" y1="256" x2="1920" y2="256" stroke="var(--sk-pale-strong)" stroke-width="2"/>
    <line x1="474" y1="364" x2="1920" y2="364" stroke="var(--sk-pale-strong)" stroke-width="2"/>
    <line x1="474" y1="450" x2="1920" y2="450" stroke="var(--sk-pale-strong)" stroke-width="2"/>
    <line x1="474" y1="558" x2="1920" y2="558" stroke="var(--sk-pale-strong)" stroke-width="2"/>
  </g>

  <path id="shuffle-motor-cable" d="M 214 502 L 214 506 Q 214 509 221 509 L 274 509 Q 282 509 286 503 L 292 498 L 312 498 Q 326 498 326 484 L 326 421 Q 326 407 340 407 L 446 407 Q 459 407 459 393 L 459 324 Q 459 310 468 310" fill="none" stroke="var(--sk-blue-line)" stroke-width="4" stroke-linecap="round" stroke-linejoin="round"/>
  <circle id="shuffle-motor-cable-pulse" cx="214" cy="500" r="6.5" fill="var(--sk-accent)" stroke="var(--sk-card)" stroke-width="2" opacity="0"/>

  <g id="shuffle-motor-bearing">
    <ellipse id="shuffle-motor-bearing-shadow" cx="214" cy="542" rx="126" ry="10" fill="var(--sk-pale-strong)"/>

    <g id="shuffle-motor-bearing-legs">
      <path d="M 122 408 L 116 514 L 166 514 L 166 452 Q 140 434 122 408 Z" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="4" stroke-linejoin="round"/>
      <line x1="143" y1="440" x2="139" y2="514" stroke="var(--sk-pale-border)" stroke-width="2.5"/>
      <path d="M 306 408 L 312 514 L 262 514 L 262 452 Q 288 434 306 408 Z" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="4" stroke-linejoin="round"/>
      <line x1="285" y1="440" x2="289" y2="514" stroke="var(--sk-pale-border)" stroke-width="2.5"/>
      <rect x="307" y="492" width="8" height="12" rx="2" fill="var(--sk-blue-deep)" stroke="var(--sk-navy)" stroke-width="2"/>
    </g>

    <g id="shuffle-motor-bearing-base">
      <rect x="108" y="514" width="212" height="20" rx="4" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="4" stroke-linejoin="round"/>
      <rect x="111" y="525" width="206" height="6" rx="1.5" fill="var(--sk-pale-strong)"/>
      <use href="#shuffle-motor-bolt-hex" x="132" y="514"/>
      <use href="#shuffle-motor-bolt-hex" x="296" y="514"/>
    </g>

    <g id="shuffle-motor-sensor">
      <rect x="197" y="462" width="34" height="12" rx="2" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="3"/>
      <line x1="206" y1="462" x2="206" y2="474" stroke="var(--sk-navy)" stroke-width="2"/>
      <line x1="222" y1="462" x2="222" y2="474" stroke="var(--sk-navy)" stroke-width="2"/>
      <rect x="201" y="474" width="26" height="20" rx="3" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="3"/>
      <line x1="201" y1="489" x2="227" y2="489" stroke="var(--sk-pale-border)" stroke-width="2"/>
      <rect id="shuffle-motor-sensor-led" x="209" y="479" width="10" height="5.5" rx="2" fill="var(--sk-pale-border)" stroke="var(--sk-navy)" stroke-width="1.5"/>
      <rect x="208" y="494" width="12" height="9" rx="2" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="2.5"/>
    </g>

    <circle cx="214" cy="360" r="85" fill="var(--sk-card)"/>

    <g id="shuffle-motor-outer-race">
      <path d="M 214 256 A 104 104 0 1 1 214 464 A 104 104 0 1 1 214 256 Z M 228.8 443.7 A 85 85 0 1 0 199.2 443.7 L 206.5 452 L 214 455.5 L 221.5 452 Z" fill="var(--sk-pale)" fill-rule="evenodd" stroke="var(--sk-navy)" stroke-width="4.5" stroke-linejoin="round"/>
      <path d="M 214 263 A 97 97 0 1 1 214 457 A 97 97 0 1 1 214 263 Z" fill="none" stroke="var(--sk-pale-border)" stroke-width="2"/>
      <circle cx="281.2" cy="427.2" r="3" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="2"/>
      <circle cx="146.8" cy="427.2" r="3" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="2"/>
      <circle cx="146.8" cy="292.8" r="3" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="2"/>
      <circle cx="281.2" cy="292.8" r="3" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="2"/>

      <g id="shuffle-motor-notch-mark">
        <path d="M 199.2 443.7 L 206.5 452 L 214 455.5 L 221.5 452 L 228.8 443.7 L 214 445 Z" fill="var(--sk-accent-soft)"/>
        <path d="M 199.2 443.7 L 206.5 452 L 214 455.5 L 221.5 452 L 228.8 443.7" fill="none" stroke="var(--sk-accent)" stroke-width="4" stroke-linecap="round" stroke-linejoin="round"/>
      </g>
    </g>

    <g id="shuffle-motor-cage-group" transform="rotate(0 214 360)">
      <circle cx="214" cy="360" r="72" fill="none" stroke="var(--sk-blue-mid)" stroke-width="11"/>
      <circle cx="214" cy="360" r="77.5" fill="none" stroke="var(--sk-navy)" stroke-width="2.5"/>
      <circle cx="214" cy="360" r="66.5" fill="none" stroke="var(--sk-navy)" stroke-width="2.5"/>

      <circle cx="280.5" cy="387.6" r="2.8" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="1.8"/>
      <circle cx="241.6" cy="426.5" r="2.8" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="1.8"/>
      <circle cx="186.4" cy="426.5" r="2.8" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="1.8"/>
      <circle cx="147.5" cy="387.6" r="2.8" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="1.8"/>
      <circle cx="147.5" cy="332.4" r="2.8" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="1.8"/>
      <circle cx="186.4" cy="293.5" r="2.8" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="1.8"/>
      <circle cx="241.6" cy="293.5" r="2.8" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="1.8"/>
      <circle cx="280.5" cy="332.4" r="2.8" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="1.8"/>

      <g id="shuffle-motor-ball-0" transform="translate(286 360)"><use href="#shuffle-motor-ball-shape"/></g>
      <g id="shuffle-motor-ball-1" transform="translate(264.9 410.9)"><use href="#shuffle-motor-ball-shape"/></g>
      <g id="shuffle-motor-ball-2" transform="translate(214 432)"><use href="#shuffle-motor-ball-shape"/></g>
      <g id="shuffle-motor-ball-3" transform="translate(163.1 410.9)"><use href="#shuffle-motor-ball-shape"/></g>
      <g id="shuffle-motor-ball-4" transform="translate(142 360)"><use href="#shuffle-motor-ball-shape"/></g>
      <g id="shuffle-motor-ball-5" transform="translate(163.1 309.1)"><use href="#shuffle-motor-ball-shape"/></g>
      <g id="shuffle-motor-ball-6" transform="translate(214 288)"><use href="#shuffle-motor-ball-shape"/></g>
      <g id="shuffle-motor-ball-7" transform="translate(264.9 309.1)"><use href="#shuffle-motor-ball-shape"/></g>
    </g>

    <g id="shuffle-motor-shaft-group" transform="rotate(0 214 360)">
      <circle cx="214" cy="360" r="59.5" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="4"/>
      <circle cx="214" cy="360" r="51" fill="none" stroke="var(--sk-pale-border)" stroke-width="2"/>
      <circle cx="214" cy="360" r="41" fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="4"/>
      <circle cx="214" cy="360" r="26" fill="var(--sk-card)" stroke="var(--sk-pale-border)" stroke-width="2"/>
      <line x1="214" y1="386" x2="214" y2="401" stroke="var(--sk-blue-line)" stroke-width="3"/>
      <line x1="173" y1="360" x2="188" y2="360" stroke="var(--sk-pale-border)" stroke-width="2.5"/>
      <line x1="240" y1="360" x2="255" y2="360" stroke="var(--sk-pale-border)" stroke-width="2.5"/>
      <circle cx="214" cy="360" r="5.5" fill="var(--sk-navy)"/>
      <g id="shuffle-motor-shaft-key">
        <rect x="206" y="311" width="16" height="19" rx="1.5" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="3" stroke-linejoin="round"/>
        <line x1="206" y1="319.5" x2="222" y2="319.5" stroke="var(--sk-navy)" stroke-width="2"/>
      </g>
    </g>

    <g id="shuffle-motor-notch-pulse" opacity="0">
      <circle id="shuffle-motor-impact-ring" cx="214" cy="445" r="18" fill="none" stroke="var(--sk-accent)" stroke-width="4"/>
      <path d="M 192 436 A 24 24 0 0 0 236 436" fill="none" stroke="var(--sk-accent)" stroke-width="3.5" stroke-linecap="round"/>
    </g>

    <g id="shuffle-motor-rot-arrow">
      <path d="M 166.2 257.6 A 113 113 0 0 1 258 255.8" fill="none" stroke="var(--sk-blue-line)" stroke-width="3.5" stroke-linecap="round"/>
      <polygon points="268,261 255,248.5 251.5,263" fill="var(--sk-blue-line)"/>
    </g>
  </g>

  <g id="shuffle-motor-stats-brackets">
    <rect x="584" y="364" width="12" height="86" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="3"/>
    <rect x="1506" y="364" width="12" height="86" fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="3"/>
  </g>

  <g id="shuffle-motor-early-scope">
    <rect x="474" y="256" width="1154" height="108" fill="var(--sk-card)"/>
    <line x1="1051" y1="256" x2="1051" y2="364" stroke="var(--sk-pale-strong)" stroke-width="2"/>
    <line x1="474" y1="310" x2="1628" y2="310" stroke="var(--sk-pale-border)" stroke-width="2.5"/>
    <g clip-path="url(#shuffle-motor-clip-early)">
      <rect id="shuffle-motor-early-window" x="474" y="256" width="0" height="108" fill="var(--sk-accent-soft)"/>
      <g id="shuffle-motor-early-stream">
        <path id="shuffle-motor-early-trace" d="" fill="var(--sk-blue-mid)"/>
      </g>
      <path id="shuffle-motor-early-burst-hi" d="" fill="none" stroke="var(--sk-accent)" stroke-width="2.8" stroke-linejoin="round" stroke-linecap="round"/>
      <g id="shuffle-motor-early-dots"></g>
    </g>
    <rect x="474" y="256" width="1154" height="108" rx="3" fill="none" stroke="var(--sk-navy)" stroke-width="4"/>
    <rect x="466" y="303" width="8" height="14" rx="2" fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="2.5"/>
    <line x1="466" y1="256" x2="474" y2="256" stroke="var(--sk-navy)" stroke-width="3"/>
    <line x1="466" y1="364" x2="474" y2="364" stroke="var(--sk-navy)" stroke-width="3"/>
  </g>

  <g id="shuffle-motor-shuf-scope">
    <rect x="474" y="450" width="1154" height="108" fill="var(--sk-card)"/>
    <line x1="1051" y1="450" x2="1051" y2="558" stroke="var(--sk-pale-strong)" stroke-width="2"/>
    <line x1="474" y1="504" x2="1628" y2="504" stroke="var(--sk-pale-border)" stroke-width="2.5"/>
    <g clip-path="url(#shuffle-motor-clip-shuf)">
      <g id="shuffle-motor-shuf-stream">
        <path id="shuffle-motor-shuf-trace" d="" fill="var(--sk-blue-band)"/>
      </g>
      <g id="shuffle-motor-shuf-dots"></g>
    </g>
    <rect x="474" y="450" width="1154" height="108" rx="3" fill="none" stroke="var(--sk-navy)" stroke-width="4"/>
    <line x1="466" y1="450" x2="474" y2="450" stroke="var(--sk-navy)" stroke-width="3"/>
    <line x1="466" y1="504" x2="474" y2="504" stroke="var(--sk-navy)" stroke-width="3"/>
    <line x1="466" y1="558" x2="474" y2="558" stroke="var(--sk-navy)" stroke-width="3"/>
    <line x1="474" y1="558" x2="474" y2="568" stroke="var(--sk-navy)" stroke-width="3"/>
    <line x1="1051" y1="558" x2="1051" y2="568" stroke="var(--sk-navy)" stroke-width="3"/>
    <line x1="1628" y1="558" x2="1628" y2="568" stroke="var(--sk-navy)" stroke-width="3"/>
  </g>

  <g id="shuffle-motor-height-guides"></g>
  <g id="shuffle-motor-flight-paths"></g>
  <g id="shuffle-motor-flyers"></g>
  <g id="shuffle-motor-sample-tags"></g>

  <g id="shuffle-motor-stats-plate">
    <rect x="544" y="376" width="1014" height="62" rx="12" fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="4"/>
    <rect id="shuffle-motor-stats-hi" x="544" y="376" width="1014" height="62" rx="12" fill="none" stroke="var(--sk-accent)" stroke-width="4.5" opacity="0"/>
    <line x1="958" y1="388" x2="958" y2="426" stroke="var(--sk-pale-border)" stroke-width="2.5" stroke-linecap="round"/>
    <line x1="1144" y1="388" x2="1144" y2="426" stroke="var(--sk-pale-border)" stroke-width="2.5" stroke-linecap="round"/>
    <text x="682" y="421" font-family="inherit" font-size="40" font-weight="650" fill="var(--sk-navy)" text-anchor="end">RMS</text>
    <text id="shuffle-motor-stat-rms" x="705" y="423" font-family="inherit" font-size="48" font-weight="650" fill="var(--sk-navy)" text-anchor="start">–</text>
    <text x="1013" y="421" font-family="inherit" font-size="40" font-weight="650" fill="var(--sk-navy)" text-anchor="end">K</text>
    <text id="shuffle-motor-stat-kurt" x="1038" y="423" font-family="inherit" font-size="48" font-weight="650" fill="var(--sk-navy)" text-anchor="start">–</text>
    <text x="1401" y="421" font-family="inherit" font-size="40" font-weight="650" fill="var(--sk-navy)" text-anchor="end">crest factor</text>
    <text id="shuffle-motor-stat-cf" x="1425" y="423" font-family="inherit" font-size="48" font-weight="650" fill="var(--sk-navy)" text-anchor="start">–</text>
  </g>

  <g id="shuffle-motor-label-accel">
    <rect x="323" y="232" width="56" height="365" rx="8" fill="#f2f6fb"/>
    <text transform="translate(362 413) rotate(-90)" font-family="inherit" font-size="40" font-weight="650" fill="var(--sk-navy)" text-anchor="middle">Acceleration m/s²</text>
  </g>

  <g id="shuffle-motor-y-ticks">
    <text x="454" y="270" font-family="inherit" font-size="40" font-weight="650" fill="var(--sk-navy)" text-anchor="end">18</text>
    <text x="454" y="324" font-family="inherit" font-size="40" font-weight="650" fill="var(--sk-navy)" text-anchor="end">0</text>
    <text x="454" y="378" font-family="inherit" font-size="40" font-weight="650" fill="var(--sk-navy)" text-anchor="end">–18</text>
    <text x="454" y="464" font-family="inherit" font-size="40" font-weight="650" fill="var(--sk-navy)" text-anchor="end">18</text>
    <text x="454" y="518" font-family="inherit" font-size="40" font-weight="650" fill="var(--sk-navy)" text-anchor="end">0</text>
    <text x="454" y="572" font-family="inherit" font-size="40" font-weight="650" fill="var(--sk-navy)" text-anchor="end">–18</text>
  </g>

  <g id="shuffle-motor-x-ticks">
    <text x="474" y="594" font-family="inherit" font-size="40" font-weight="650" fill="var(--sk-navy)" text-anchor="middle">0</text>
    <text x="1051" y="594" font-family="inherit" font-size="40" font-weight="650" fill="var(--sk-navy)" text-anchor="middle">0.5</text>
    <text x="1628" y="594" font-family="inherit" font-size="40" font-weight="650" fill="var(--sk-navy)" text-anchor="middle">1</text>
  </g>

  <g id="shuffle-motor-label-early">
    <rect x="1646" y="286" width="118" height="48" rx="8" fill="var(--sk-card)"/>
    <text x="1705" y="324" font-family="inherit" font-size="40" font-weight="650" fill="var(--sk-navy)" text-anchor="middle">Early</text>
  </g>

  <g id="shuffle-motor-label-shuf">
    <rect x="1646" y="480" width="166" height="48" rx="8" fill="var(--sk-card)"/>
    <text x="1727" y="518" font-family="inherit" font-size="40" font-weight="650" fill="var(--sk-navy)" text-anchor="middle">Shuffled</text>
  </g>

  <g id="shuffle-motor-label-time">
    <text x="1660" y="594" font-family="inherit" font-size="40" font-weight="650" fill="var(--sk-navy)" text-anchor="start">Time s</text>
  </g>


  </g>
</svg>
`;
