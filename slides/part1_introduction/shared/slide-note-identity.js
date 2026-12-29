/* Shared slide-note v2 label; no timers, observers, navigation or lecture state. */
(() => {
  'use strict';

  function label(root) {
    if (!root) {
      return;
    }
    const existing = Array.from(root.children)
      .filter(child => child.classList.contains('slide-fp-label'));
    const fp = root.getAttribute('data-slide-fp') || '';
    if (!/^[a-f0-9]{6}$/.test(fp) || document.documentElement.hasAttribute('data-slide-note-export')) {
      existing.forEach(child => child.remove());
      return;
    }
    const span = existing.shift() || document.createElement('span');
    existing.forEach(child => child.remove());
    span.className = 'slide-fp-label';
    span.setAttribute('aria-hidden', 'true');
    span.textContent = fp.slice(0, 4);
    if (span.parentElement !== root) {
      root.append(span);
    }
  }

  window.SlideNoteIdentity = Object.freeze({ label });
})();
