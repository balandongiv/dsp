Scene.register('nearby-addresses', (() => {
  const TAU = Math.PI * 2;
  const SWEEP_SECONDS = 1;
  const START_X = -1500;
  const colors = ['blue', 'amber'];
  const clamp = p => Math.max(0, Math.min(p, 1));
  const ease = p => {
    const x = clamp(p);
    return x * x * (3 - 2 * x);
  };
  const lerp = (a, b, p) => a + (b - a) * p;
  const sheetState = { coarse: [START_X, 0], fine: [START_X, 0] };
  let el;
  let current;
  let enteredAt;
  let fromCoarse;
  let fromFine;
  const set = (id, key, value) => el[id].setAttribute(key, value);
  const transform = (id, x, y, angle = 0) => {
    set(id, 'transform', 'translate(' + x + ' ' + y + ') rotate(' + angle + ')');
  };

  function drawSheet(id, elapsed, enabled, origin, t) {
    const landing = ease(elapsed / SWEEP_SECONDS);
    const dx = enabled ? lerp(origin[0], 0, landing) : origin[0];
    const alpha = enabled ? lerp(origin[1], 1, ease(elapsed / 0.18)) : origin[1];
    sheetState[id] = [dx, alpha];
    transform(id, dx, 0);
    set(id, 'opacity', alpha);

    // The paper stops over the street. The reader continues scanning the fixed marks.
    const scan = ((t / 2.8) % 1 + 1) % 1;
    transform(id + '-cursor', 621 + 535 * scan, 0);
    set(id + '-cursor', 'opacity', landing * ease(Math.min(scan, 1 - scan) * 8) * 0.66);
    const flutter = (1 - landing) * Math.sin(TAU * elapsed * 2) * 12;
    set(id + '-fold', 'transform', 'rotate(' + flutter + ' 1586 401)');
  }

  function drawMaps(elapsed, t) {
    if (current === 1) {
      drawSheet('coarse', elapsed, true, fromCoarse, t);
      sheetState.fine = [START_X, 0];
      set('fine', 'opacity', 0);
      return;
    }

    // Keep the coarse sheet behind the fine sheet until the latter reaches its stop.
    const arrival = ease((elapsed - 0.72) / 0.28);
    const old = [lerp(fromCoarse[0], 0, ease(elapsed * 2)), fromCoarse[1] * (1 - arrival)];
    drawSheet('coarse', elapsed, false, old, t);
    drawSheet('fine', elapsed, true, fromFine, t);
  }

  function drawTags(elapsed, t) {
    set('fine-addresses', 'opacity', Number(current === 2));
    if (current !== 2) return;
    for (const [i, key] of colors.entries()) {
      const elapsedDrop = elapsed - 1.10 - i * 0.14;
      const slide = ease(elapsedDrop / 0.72);
      const settle = Math.max(0, elapsedDrop - 0.56);
      const x = i === 0 ? 683 : 1090;
      const top = 513;
      const length = slide * 227;
      const sway = Math.sin(13 * settle) * Math.exp(-4 * settle) * 6;
      const endX = x + sway;
      const endY = top + length;
      const shoulder = lerp(x, endX, 0.38);
      const d = 'M' + x + ' ' + top + ' Q' + shoulder + ' ' + (top + length * 0.6) +
        ' ' + endX + ' ' + (endY + 11);
      set(key + '-string', 'd', d);
      set(key + '-string', 'opacity', ease(elapsedDrop / 0.17));
      transform(key + '-tag', endX, endY, sway * -0.72);
      set(key + '-tag', 'opacity', ease(elapsedDrop / 0.22));
    }
  }

  // Use a planted translation during stance, then lift the shoe for the return stroke.
  function drawLeg(id, phase, hipOffset, bob) {
    const planted = phase < 0.62;
    const p = planted ? phase / 0.62 : (phase - 0.62) / 0.38;
    const ankleX = planted ? lerp(26, -24, p) : lerp(-24, 26, ease(p));
    const ankleY = 52 - bob - (planted ? 0 : 14 * Math.sin(Math.PI * p));
    const legLength = Math.hypot(ankleX - hipOffset, ankleY);
    const angle = Math.atan2(hipOffset - ankleX, ankleY) * 180 / Math.PI;
    set(id, 'transform', 'translate(' + hipOffset + ' 0) rotate(' + angle + ') scale(1 ' + legLength / 55 + ')');
    const boot = id + '-boot';
    transform(boot, 0, 55, -angle + (planted ? 0 : 14 * Math.sin(TAU * p)));
  }

  function drawWalker(t) {
    const route = (t / 6.4) % 2;
    const outbound = route <= 1;
    const walking = outbound ? route : 2 - route;
    const x = 1460 + 301 * walking;
    const phase = (t / 1.03) % 1;
    const bob = 2 * Math.sin(2 * TAU * phase);
    const facing = outbound ? 1 : -1;
    set('walker', 'transform', 'translate(' + x + ' ' + (742 + bob) + ') scale(' + facing + ' 1)');
    transform('walker-shadow', x, 808);
    drawLeg('back-leg', (phase + 0.5) % 1, 2, bob);
    drawLeg('front-leg', phase, -3, bob);
    transform('rear-arm', 6, -55, -25 * Math.cos(TAU * phase));
    transform('front-arm', -10, -57, 26 * Math.cos(TAU * phase));
  }

  return {
    setup(api) {
      const ids = ['coarse', 'coarse-cursor', 'coarse-fold', 'fine', 'fine-cursor', 'fine-fold',
        'fine-addresses', 'walker', 'walker-shadow', 'back-leg', 'back-leg-boot',
        'front-leg', 'front-leg-boot', 'rear-arm', 'front-arm'];
      for (const key of colors) ids.push(key + '-string', key + '-tag');
      el = Object.fromEntries(ids.map(id => [id, api.slide.querySelector('#nearby-addresses-' + id)]));
      current = 1;
      enteredAt = 0;
      sheetState.coarse = [START_X, 0];
      sheetState.fine = [START_X, 0];
      fromCoarse = sheetState.coarse;
      fromFine = sheetState.fine;
    },

    step(n, api) {
      enteredAt = api.stepStarted || 0;
      fromCoarse = n === 1 && current === 2 ? [START_X, 0] : sheetState.coarse;
      fromFine = sheetState.fine;
      current = n;
    },

    draw(api, t) {
      const elapsed = Math.max(0, t - enteredAt);
      drawMaps(elapsed, t);
      drawTags(elapsed, t);
      drawWalker(t);
    },

    dispose() {
      el = null;
    },
  };
})());
