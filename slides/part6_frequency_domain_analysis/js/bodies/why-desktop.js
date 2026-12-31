Scene.register('why-desktop', (() => {
  let parts;
  let step;
  const clamp = value => Math.max(0, Math.min(1, value));
  function ease(value) {
    const u = clamp(value);
    return u * u * (3 - 2 * u);
  }

  function attr(key, name, value) {
    parts[key].setAttribute(name, value);
  }

  function move(key, x, y = 0) {
    attr(key, 'transform', 'translate(' + x + ' ' + y + ')');
  }

  function show(key, opacity) {
    attr(key, 'opacity', opacity);
  }

  return {
    setup(api) {
      parts = {};
      for (const key of 'fan leaf limit queue transfer card0 roller0 card1 roller1 card2 roller2 card3 roller3 card4 roller4 card5 roller5 card6 roller6 card7 roller7 card8 roller8 card9 roller9 card10 roller10 card11 roller11 work0 work1 work2 work3 work4 work5 work6 work7 work8 wait0 wait1 wait2'.split(' ')) {
        parts[key] = api.slide.querySelector('#why-desktop-' + key);
      }
      step = 1;
    },

    step(n) {
      step = n;
    },

    draw(api, t) {
      const elapsed = Math.max(0, t - api.stepStarted);
      // The cooling fan runs independently of the sample and block paths.
      const angle = 225 * t;
      attr('fan', 'transform', 'rotate(' + angle + ' 1648 386)');
      const longer = step >= 2;
      const shuttling = step >= 3;
      const length = longer ? 12 : 4;
      const speed = 172;
      const pitch = 100;
      const span = pitch * length;
      const travel = speed * t;
      const intake = 1126;
      const beltHeight = 630;

      // Cards enter at the left and disappear beneath the intake lip.
      // The belt speed is identical for the short and long lists.
      for (let i = 0; i < 12; i++) {
        const card = 'card' + i;
        const roller = 'roller' + i;
        const center = 38 + pitch * i;
        const rotation = travel * 180 / (Math.PI * 23);
        attr(roller, 'transform', 'rotate(' + rotation + ' ' + center + ' 748)');
        const position = (travel + i * pitch) % span;
        const x = longer ? intake - span + position : (travel + i * pitch) % 1200 - 74;
        const edge = clamp((intake - x) / 70);
        const arriving = clamp((x + 70) / 70);
        const entry = longer && i >= 4 && !shuttling ? ease(elapsed / 0.7) : 1;
        show(card, i < length ? edge * arriving * entry : 0);
        move(card, x, beltHeight);
      }

      // The first layer stays on the tray. Each subsequent layer
      // lands above the last, with the top row left partially filled.
      const shortCount = 3;
      const total = longer ? 9 : shortCount;
      for (let i = 0; i < 9; i++) {
        const key = 'work' + i;
        const row = Math.floor(i / 3);
        const column = i % 3;
        const destinationX = 1187 + column * 46;
        const destinationY = 727 - row * 34;
        const previous = longer && i < shortCount;
        const ready = shuttling || previous;
        const index = longer ? i - shortCount : i;
        const age = elapsed - index * 0.38;
        const progress = ready ? 1 : clamp(age / 0.63);
        const slide = ease(progress);
        const height = 616 + (destinationY - 616) * progress * progress;
        const x = 1178 + (destinationX - 1178) * slide;
        const y = height - 12 * Math.sin(Math.PI * progress);
        const visibility = ready ? 1 : ease(age / 0.14);
        show(key, i < total ? visibility : 0);
        move(key, x, y);
      }

      // The queue starts after the larger list has arrived.
      const threshold = longer ? 1 : 0;
      const queueAge = shuttling ? 6 : elapsed - 2.4;
      show('limit', threshold);
      show('queue', threshold);
      for (let i = 0; i < 3; i++) {
        const key = 'wait' + i;
        const age = queueAge - i * 0.42;
        const destination = 1478 - i * 41;
        const progress = ease(age / 0.6);
        const height = 705 + 20 * Math.sin(Math.PI * progress);
        const x = 1378 + (destination - 1378) * progress;
        move(key, x, height);
        show(key, ease(age / 0.2));
      }

      // Open the narrow gate before the block crosses the threshold.
      // The same path is traversed in both directions.
      const journey = elapsed % 3.6;
      const forward = ease((journey - 0.32) / 1.2);
      const backward = ease((journey - 2.1) / 1.2);
      const distance = forward - backward;
      const approach = ease((journey - 0.1) / 0.4);
      const departure = ease((journey - 3.1) / 0.4);
      const opening = shuttling ? approach - departure : 0;
      const gateHeight = 51 * opening;
      move('leaf', 0, -gateHeight);
      const start = 1402;
      const finish = 1628;
      const shuttleX = start + (finish - start) * distance;
      const shuttleY = 671;
      move('transfer', shuttleX, shuttleY);
      show('transfer', shuttling ? 1 : 0);

      // Keep the queue aligned with the gate while the leading block moves.
      if (shuttling) {
        const gap = ease(distance / 0.35);
        for (let i = 0; i < 3; i++) {
          const rest = 1478 - i * 41;
          const x = rest + 4 * gap;
          const y = 705 - 3 * gap;
          move('wait' + i, x, y);
        }
      }
    },

    dispose() {
      parts = null;
    },
  };
})());
