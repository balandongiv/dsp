Scene.register('why-lab-motor', (() => {
  const motion = globalThis.matchMedia?.('(prefers-reduced-motion: reduce)');
  const tau = 2 * Math.PI;
  const axisY = 691;
  const discs = [{ x: 945, radius: 100 }, { x: 1315, radius: 96 }];
  const panelXs = [1038, 1430];
  const tokenRoutes = [
    { fromX: 755, fromY: 577, toX: 1220, toY: 369 },
    { fromX: 1527, fromY: 602, toX: 1612, toY: 369 },
  ];
  const clamp = value => Math.min(1, Math.max(0, value));
  const ease = value => {
    const f = clamp(value);
    return f * f * (3 - 2 * f);
  };
  const number = value => value.toFixed(2);
  const pair = (x, y) => number(x) + ' ' + number(y);
  const lerp = (left, right, progress) => left + (right - left) * progress;
  const opacity = (element, amount) => element.setAttribute('opacity', number(amount));
  const translate = (element, x, y) => element.setAttribute('transform', 'translate(' + pair(x, y) + ')');

  let parts;
  let step = 1;
  let previousStep = 0;

  function turnRotor(t) {
    // View the painted mark from the near end. All rotating parts share one screen revolution.
    const angle = tau * t;
    discs.forEach(({ x, radius }, index) => {
      parts.holes[index].forEach((hole, holeIndex) => {
        const phase = angle + holeIndex * tau / 8;
        hole.setAttribute('cx', number(x + 24 * Math.cos(phase)));
        hole.setAttribute('cy', number(axisY + (radius - 17) * Math.sin(phase)));
      });
      const paintAngle = angle - Math.PI / 3;
      const inner = pair(x + 28 * Math.cos(paintAngle), axisY + (radius - 15) * Math.sin(paintAngle));
      const outer = pair(x + 36 * Math.cos(paintAngle), axisY + (radius - 2) * Math.sin(paintAngle));
      parts.paint[index].setAttribute('d', 'M' + inner + ' L' + outer);
    });

    // The flexible coupling rotates on the same axis. The stripe disappears around its back.
    const markY = axisY + 26 * Math.sin(angle);
    parts.stripe.setAttribute('d', 'M563 ' + number(markY) + 'h19 M639 ' + number(markY) + 'h23');
    opacity(parts.stripe, clamp(3 * Math.cos(angle)));
  }

  function showSpeedBadge(age) {
    const ready = step >= 2 || previousStep > 0 ? 1 : ease(age / 0.93);
    const x = lerp(510, 571, ready);
    const y = lerp(638, 574, ready);
    translate(parts.badge, x, y);
    opacity(parts.badge, 1);
    parts.badgeWire.setAttribute('d', 'M416 626 Q' + pair(482, y + 75) +
      ' ' + pair(x - 31, y + 62));
  }

  function showConditions(t, age) {
    const available = step >= 2;
    const open = previousStep >= 2 ? 1 : ease(age / 0.35);
    opacity(parts.leads, available ? open : 0);
    parts.panels.forEach((panel, index) => {
      opacity(panel, available ? open : 0);

      // The tabs carry only a visual distinction between comparison lanes.
      // Their arrival adds no spectrum, severity, or numeric outcome.
      const route = tokenRoutes[index];
      const progress = previousStep >= 2 ? 1 : ease((age - index * 0.18) / 0.95);
      const x = lerp(route.fromX, route.toX, progress);
      const y = lerp(route.fromY, route.toY, progress) - 23 * Math.sin(Math.PI * progress);
      translate(parts.tokens[index], x, y);
      opacity(parts.tokens[index], available ? open : 0);

      const pulse = parts.pulses[index];
      pulse.setAttribute('stroke-dashoffset', number(-110 * t));
      opacity(pulse, available ? open * 0.68 : 0);
    });
  }

  function showMultiplePositions(age) {
    opacity(parts.caption, step >= 3 ? ease(age / 0.35) : 0);
    parts.guides.forEach((guides, lane) => {
      guides.forEach(({ group, line }, index) => {
        const growth = step >= 3 ? ease((age - 0.18 * index) / 0.52) : 0;
        const x = panelXs[lane] + 85 + 96 * index;
        // Equal-height dashed locators are alignment references rather than amplitude bars.
        line.setAttribute('d', 'M' + x + ' 468v-' + number(56 * growth));
        opacity(group, growth);
      });
    });
  }

  return {
    setup(api) {
      const find = suffix => api.slide.querySelector('#why-lab-motor-' + suffix);
      const lanes = ['a', 'b'];
      parts = {
        holes: lanes.map(lane => Array.from({ length: 8 }, (_, index) => find('hole-' + lane + '-' + index))),
        paint: lanes.map(lane => find('paint-' + lane)),
        stripe: find('coupler-stripe'),
        badge: find('rpm-badge'),
        badgeWire: find('badge-wire'),
        leads: find('sensor-leads'),
        panels: lanes.map(lane => find('panel-' + lane)),
        tokens: lanes.map(lane => find('annotation-' + lane)),
        pulses: [find('pulse-left'), find('pulse-right')],
        caption: find('multiple-caption'),
        guides: lanes.map(lane => Array.from({ length: 3 }, (_, index) => {
          const suffix = lane + '-' + index;
          return { group: find('guide-' + suffix), line: find('guide-line-' + suffix) };
        })),
      };
      parts.pulses.forEach(pulse => pulse.setAttribute('stroke-dasharray', '13 97'));
      step = 1;
      previousStep = 0;
    },

    step(next) {
      if (next === step) return;
      previousStep = step;
      step = next;
    },

    draw(api, t) {
      if (!parts) return;
      const age = motion?.matches ? 20 : Math.max(0, t - (api.stepStarted ?? 0));
      turnRotor(t);
      showSpeedBadge(age);
      showConditions(t, age);
      showMultiplePositions(age);
    },

    dispose() {
      parts = null;
    },
  };
})());
