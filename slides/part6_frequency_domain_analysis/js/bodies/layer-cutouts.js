Scene.register('layer-cutouts', (() => {
  const left = 226;
  const right = 1186;
  const middle = 485;
  const amplitude = 110;
  const orders = [1, 3, 5];
  const samples = 960;
  const clamp = value => Math.max(0, Math.min(1, value));

  // Two periods share the same vertical registration mark. Each new
  // boundary is computed from the signed terms, including the troughs.
  function ordinate(index, fraction) {
    const phase = 4 * Math.PI * fraction;
    let total = 0;
    for (let k = 0; k <= index; k++) {
      const n = orders[k];
      total += Math.sin(n * phase) / n;
    }
    return middle - amplitude * 4 / Math.PI * total;
  }

  function outline(index) {
    const points = [];
    for (let i = 0; i <= samples; i++) {
      const fraction = i / samples;
      const y = ordinate(index, fraction);
      points.push((left + i) + ' ' + y.toFixed(2));
    }
    return points;
  }

  function paper(index, upper, lower) {
    // A strip crosses its previous edge wherever the contribution is zero.
    // Closing against the previous contour draws both signs without clipping
    // away the parts that lower the edge.
    const bottom = index === 0 ? ['1186 650', '226 650'] : lower.slice().reverse();
    return 'M' + upper.concat(bottom).join('L') + 'Z';
  }

  let parts;
  let step = 1;

  function translate(element, x, y) {
    element.setAttribute('transform', 'translate(' + x + ' ' + y + ')');
  }

  function placeHands(elapsed, progress) {
    const release = clamp((elapsed - 1) / 0.55);
    const reach = 1 - release;
    const lift = 96 * (1 - progress);
    const settle = 8 * Math.sin(Math.PI * release);
    const y = lift + 45 + 10 * release + settle;
    const x = -42 * release;
    parts.hands[0].setAttribute('transform', 'translate(' + x + ' ' + y + ')');
    parts.hands[1].setAttribute('transform', 'translate(' + (1412 - x) + ' ' + y + ') scale(-1 1)');
    // The fingers follow the edge during placement and withdraw after contact.
    parts.hands.forEach(hand => {
      hand.setAttribute('opacity', 0.94 + 0.06 * reach);
    });
  }

  function showLayer(item, index, active, progress) {
    const visible = index <= active;
    const offset = index === active ? 150 * (1 - progress) : 0;
    const opacity = visible ? 1 : 0;
    item.sheet.setAttribute('opacity', opacity);
    item.edge.setAttribute('opacity', visible ? (index === active ? 1 : 0.52) : 0);
    item.guide.setAttribute('opacity', index === active ? 1 : 0);
    translate(item.sheet, 0, offset);
    translate(item.edge, 0, offset);
    translate(item.guide, 0, offset);
    if (item.tag) {
      item.tag.setAttribute('opacity', opacity);
    }
  }

  function traceEdge(active, elapsed, progress) {
    const time = Math.max(0, elapsed - 1);
    const position = time / 4 % 1;
    const x = left + position * (right - left);
    const current = ordinate(active, position);
    const previous = ordinate(active - 1, position);
    const gap = previous - current;
    const lift = 150 * (1 - progress);
    const visible = clamp(time * 6) * Math.min(1, position * 36, (1 - position) * 36);
    translate(parts.trace, x, current + lift);
    translate(parts.mark, x, previous);
    parts.trace.setAttribute('opacity', visible);
    parts.mark.setAttribute('opacity', active === 0 ? 0 : visible);
    parts.delta.setAttribute('d', 'M0 0V' + gap);
    parts.delta.setAttribute('opacity', active === 0 ? 0 : 1);
    // The reference point stays on the old edge while the new edge travels
    // above and below it. The segment reverses with the sign of the change.
    parts.notch.setAttribute('opacity', active === 0 ? 0 : visible);
    translate(parts.notch, x, previous);
    parts.notchLine.setAttribute('d', 'M-9 0H9');
  }

  return {
    setup(api) {
      const find = id => api.slide.querySelector('#layer-cutouts-' + id);
      const contours = orders.map((_, index) => outline(index));
      parts = {
        hands: [find('hand0'), find('hand1')],
        mark: find('mark'),
        notch: find('notch'),
        notchLine: find('notch').querySelector('path'),
        trace: find('trace'),
        delta: find('trace').querySelector('path'),
        layers: orders.map((_, index) => {
          const sheet = find('paper' + index);
          const edge = find('edge' + index);
          const guide = find('guide' + index);
          const tag = find('tag' + index);
          const boundary = contours[index];
          sheet.querySelector('path').setAttribute('d', paper(index, boundary, contours[index - 1]));
          edge.querySelector('path').setAttribute('d', 'M' + boundary.join('L'));
          return { sheet, edge, guide, tag };
        })
      };
    },

    step(n) {
      step = n;
    },

    draw(api, t) {
      const elapsed = Math.max(0, t - api.stepStarted);
      const active = step - 1;
      const progress = clamp(elapsed);
      parts.layers.forEach((item, index) => showLayer(item, index, active, progress));
      placeHands(elapsed, progress);
      traceEdge(active, elapsed, progress);
    },

    dispose() {
      parts = null;
    }
  };
})());
