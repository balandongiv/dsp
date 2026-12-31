(() => {
  'use strict';

  // In topic order. The house supplies the outer SVG and its stroke styles.
  window.TopicIcons = Object.freeze([
    '<path d="M10 68Q20 40 30 68T50 68T70 68T90 68T110 68 M30 36V27H70V36"/>',
    '<path d="M9 59C17 42 21 76 29 57S40 72 48 60 M52 60H60L70 34M60 60L70 86' +
      ' M72 34Q82 13 91 34T111 34 M72 86Q77 70 82 86T92 86T102 86T112 86"/>',
    '<path d="M13 91H107 M21 91v10m19-10v10m20-10v10m20-10v10m19-10v10 M40 89V24m40 65V54"/>',
    '<rect x="13" y="43" width="94" height="34" rx="5"/>' +
      '<circle cx="28" cy="60" r="3"/><circle cx="44" cy="60" r="3"/><circle cx="60" cy="60" r="3"/>' +
      '<circle cx="76" cy="60" r="3"/><circle cx="92" cy="60" r="3"/>',
    '<path d="M11 83C30 83 36 26 60 26S90 83 109 83"/>' +
      '<path stroke-dasharray="5 4" d="M11 83Q18 70 25 83T39 83T53 83T67 83T81 83T95 83T109 83"/>',
    '<circle cx="39" cy="60" r="26"/><circle cx="39" cy="60" r="12"/>' +
      '<path d="M39 49v12m-25 36h50m10-12h38M93 84V47m-6 7 6-7 6 7"/>',
    '<path d="M20 21H103V100H20Z M48 21V100M76 21V100M20 47H103M20 74H103"/>' +
      '<path stroke-width="5" d="M26 87H42m40-52h15"/>',
  ]);
})();
