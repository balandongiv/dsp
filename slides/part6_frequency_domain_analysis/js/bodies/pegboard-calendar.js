Scene.register('pegboard-calendar', (() => {
  let parts, step, previous;
  // Use the slide clock for continuous mechanical motion. Step time controls
  // only the new demonstration. Direct entry and backwards navigation use
  // the same geometry as a completed earlier step.
  function place(id, x, y, rotation) {
    const translation = 'translate(' + x + ' ' + y + ')';
    set(id, 'transform', translation + ' rotate(' + rotation + ')');
  }
  function ease(fraction) {
    const u = clamp(fraction);
    return u * u * (3 - 2 * u);
  }
  function scaleFrom(id, x, y, width, height) {
    const origin = 'translate(' + x + ' ' + y + ')';
    const scale = 'scale(' + width + ' ' + height + ')';
    const back = 'translate(' + (-x) + ' ' + (-y) + ')';
    set(id, 'transform', origin + ' ' + scale + ' ' + back);
  }
  const clamp = x => Math.min(1, Math.max(0, x));
  const set = (id, key, value) => parts[id].setAttribute(key, value);
  const move = (id, x, y) => set(id, 'transform', 'translate(' + x + ' ' + y + ')');
  const show = (id, value) => set(id, 'opacity', value);
  const rotate = (id, angle, x, y) => set(id, 'transform', 'rotate(' + angle + ' ' + x + ' ' + y + ')');
  return {
    setup(api) {
      parts = {};
      for (const id of 'blueTile orangeTile sleeve forearm hand tail leaf0 leaf1 leaf2 leaf3 leaf4 head'.split(' ')) {
        parts[id] = api.slide.querySelector('#pegboard-calendar-' + id);
      }
      step = 0;
      previous = 0;
      for (const [id, element] of Object.entries(parts)) {
        if (!element) throw new Error('Missing scene part ' + id);
      }

    },
    step(n) {
      if (n === step) return;
      previous = step || n;
      step = n;
    },
    draw(api, t) {
      const elapsed = Math.max(0, t - api.stepStarted);
      const progress = (n, duration) => step < n ? 0 : previous >= n || step > n ? 1 : clamp(elapsed / duration);

      // The two time slots share a fixed column pitch. Both tiles travel
      // one pitch in one second. Their small opposing arcs keep their
      // row identities visible while they pass in the middle.
      const earlier = 1260;
      const later = 1570;
      const pitch = later - earlier;
      const delay = step === 2 ? .55 : 0;
      const travel = clamp(elapsed - delay);
      const phase = step === 1 ? travel : 1 - travel;
      const detour = step === 2 ? Math.sin(Math.PI * travel) * 13 : 0;
      const blueX = later - pitch * phase;
      const orangeX = earlier + pitch * phase;
      const blueY = 504 - detour;
      const orangeY = 635 + detour;
      move('blueTile', blueX, blueY);
      move('orangeTile', orangeX, orangeY);

      // Hold the contact point against the right edge of the blue tile.
      // After the placement, the wrist withdraws into a resting pose.
      // Step two starts with the hand where it ended the first placement.
      // Approach the tile before starting the one-second exchange.
      const approach = step === 2 ? 1 - ease(elapsed / .55) : 0;
      const withdrawal = Math.max(approach, ease((elapsed - 1 - delay) / .65));
      const reachX = blueX + 156;
      const reachY = blueY + 4;
      const wristX = reachX + (1745 - reachX) * withdrawal;
      const wristY = reachY + (682 - reachY) * withdrawal;
      const shoulderX = 1822;
      const shoulderY = 557;
      // Keep the elbow below the heading and clear of the lower tile.
      // The rolled sleeve pivots at the shoulder as the forearm extends.
      const elbowX = 1684 + 82 * clamp((wristX - 1416) / 330);
      const elbowY = 554 + 66 * withdrawal;
      const upper = Math.atan2(elbowY - shoulderY, elbowX - shoulderX);
      const lower = Math.atan2(wristY - elbowY, wristX - elbowX);

      // Rotate and scale each sleeve segment along the joint line. The
      // cuff remains attached to the elbow when the hand moves back.
      const sleeveLength = Math.hypot(elbowX - shoulderX, elbowY - shoulderY);
      const forearmLength = Math.hypot(wristX - elbowX, wristY - elbowY);
      const sleeveAngle = upper * 180 / Math.PI;
      const forearmAngle = lower * 180 / Math.PI;
      const sleeveTransform = 'translate(' + shoulderX + ' ' + shoulderY + ') ' +
        'rotate(' + sleeveAngle + ') scale(' + sleeveLength / 110 + ' 1)';
      const forearmTransform = 'translate(' + elbowX + ' ' + elbowY + ') ' +
        'rotate(' + forearmAngle + ') scale(' + forearmLength / 151 + ' 1)';
      set('sleeve', 'transform', sleeveTransform);
      set('forearm', 'transform', forearmTransform);

      // Finger contact is wider than the peg head. A slight hand rotation
      // follows the detour without moving either tile off its assigned rail.
      const tilt = -detour * .4;
      place('hand', wristX, wristY, tilt);

      // The cat's tail flicks at its own rhythm. The leaves pivot gently
      // about the rim of the pot and the person follows the moving tile.
      const tailAngle = 9 * Math.sin(2.4 * t) + 4 * Math.sin(3.1 * t);
      place('tail', 954, 825, tailAngle);
      for (let i = 0; i < 5; i++) {
        const tilt = -63 + 32 * i + 2 * Math.sin(t * 1.3 + i * .7);
        place('leaf' + i, 184, 574, tilt);
      }
      const nod = 3 * Math.sin(t * 1.5) + 4 * (1 - withdrawal);
      rotate('head', nod, 1851, 455);

    },
    dispose() {
      parts = null;
    }
  };
})());
