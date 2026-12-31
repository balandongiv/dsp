Scene.register('why-clock-dft', (() => {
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
      for (const key of 'trace chute hand wheel drive pinion balance release bead record gates left right unit crank values pointer sample0 sample1 sample2 sample3 sample4 sample5 sample6 sample7 sample8 sample9 sample10 sample11 sample12 sample13 sample14 sample15 sample16 sample17 bar0 bar1 bar2 bar3 bar4 bar5'.split(' ')) {
        parts[key] = api.slide.querySelector('#why-clock-dft-' + key);
      }
      step = 1;
    },

    step(n) {
      step = n;
    },

    draw(api, t) {
      const elapsed = Math.max(0, t - api.stepStarted);
      // The dial and gear train use the same clock even across step changes.
      const turn = t * 90;
      function rotate(key, angle, x, y) {
        attr(key, 'transform', 'rotate(' + angle + ' ' + x + ' ' + y + ')');
      }

      function wheel(key, x, y, angle) {
        attr(key, 'transform', 'translate(' + x + ' ' + y + ') rotate(' + angle + ')');
      }

      rotate('hand', turn, 154, 448);
      wheel('wheel', 88, 639, -turn / 4);
      wheel('drive', 212, 677, turn * 19 / 48);
      wheel('pinion', 302, 641, -turn * 19 / 48);
      wheel('balance', 385, 626, 64 * Math.sin(t * 8));

      // One release per illustrated tick. Follow the bends in the chute.
      const tick = (t * 3) % 1;
      const route = [
        [410, 419], [430, 431], [444, 455], [474, 541],
        [504, 628], [520, 650], [548, 666], [620, 680], [1034, 680], [1034, 713],
      ];
      const positions = [0, 0.08, 0.12, 0.26, 0.42, 0.48, 0.54, 0.61, 0.94, 1];
      let segment = 0;
      while (segment < positions.length - 2 && tick > positions[segment + 1]) {
        segment++;
      }
      const fraction = (tick - positions[segment]) / (positions[segment + 1] - positions[segment]);
      const from = route[segment];
      const to = route[segment + 1];
      const beadX = from[0] + fraction * (to[0] - from[0]);
      const beadY = from[1] + fraction * (to[1] - from[1]);
      move('bead', beadX, beadY);

      rotate('release', 35 * Math.sin(tick * Math.PI), 408, 419);

      const collecting = step >= 2;
      const final = step >= 3;
      const age = final ? 5 : elapsed;
      const closing = collecting ? ease(age / 0.85) : 0;
      show('bead', 1 - closing);
      show('chute', 1 - closing);
      const transfer = collecting ? ease((age - 0.85) / 1.5) : 0;
      const left = 576 + 64 * closing;
      const right = 1060 - 40 * closing;
      show('gates', collecting ? 1 : 0);
      move('left', left - 640);
      move('right', right - 1020);
      show('unit', collecting ? ease(age / 0.6) : 0);
      show('values', collecting ? ease((age - 1.6) / 0.6) : 0);
      rotate('crank', collecting ? 360 * transfer : 0, 1269, 726);

      // The live strip moves left. At closure the captured segment stops,
      // then the samples move in sequence towards the input opening.
      const spacing = 28;
      const live = t * 84;
      const start = api.stepStarted * 84;
      const offset = collecting ? start : live;
      for (let i = 0; i < 18; i++) {
        const key = 'sample' + i;
        const distance = (i * spacing - offset % spacing + 504) % 504;
        const x = 552 + distance;
        const y = 728 + 31 * Math.sin((x + offset) * 0.029);
        const inside = x > left + 14 && x < right - 14;
        const delay = (right - x) / 600;
        const feed = collecting ? ease((age - 0.85 - delay) / 0.83) : 0;
        const sampleX = x + (1110 - x) * feed;
        const sampleY = y + (724 - y) * feed;
        move(key, sampleX, sampleY);
        const outline = parts.trace.children[i];
        outline.setAttribute('cx', x);
        outline.setAttribute('cy', y);
        outline.setAttribute('opacity', inside ? feed : 0);
        const fade = collecting && !inside ? 1 - closing : 1;
        show(key, fade * (1 - ease((feed - 0.8) / 0.2)));
      }

      // Equal stems mark the tested positions without suggesting amplitudes.
      for (let i = 0; i < 6; i++) {
        const growth = collecting ? ease((age - 2.2 - i * 0.28) / 0.46) : 0;
        const key = 'bar' + i;
        attr(key, 'transform', 'translate(0 771) scale(1 ' + growth + ') translate(0 -771)');
        show(key, growth);
      }

      // The pointer pauses only over a stem. It reverses at the end
      // of the ruler so the next hop is always to a neighbouring position.
      const cycle = elapsed / 0.74;
      const position = Math.floor(cycle) % 10;
      const previous = position <= 5 ? position : 10 - position;
      const next = position < 5 ? previous + 1 : previous - 1;
      const hop = ease((cycle % 1 - 0.42) / 0.58);
      const horizontal = previous + (next - previous) * hop;
      const vertical = 677 - 22 * Math.sin(hop * Math.PI);
      show('pointer', final ? 1 : 0);
      move('pointer', 1408 + horizontal * 56, vertical);
      for (let i = 0; i < 6; i++) {
        const selected = final && Math.abs(i - horizontal) < 0.05;
        const color = selected ? 'var(--sk-accent)' : 'var(--sk-blue-mid)';
        parts['bar' + i].firstElementChild.setAttribute('fill', color);
        parts['bar' + i].lastElementChild.setAttribute('fill', color);
      }
    },

    dispose() {
      parts = null;
    },
  };
})());
