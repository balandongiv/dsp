Scene.register('equal-noise', (() => {
  const NS = 'http://www.w3.org/2000/svg';
  const SPEED = 67;
  const STRIDE = 74;
  const WALK_MIN = -55;
  const WALK_MAX = 1975;
  const FLOOR = 850;
  const THIGH = 28;
  const SHIN = 24;
  const SVG_WORKER = `
<g data-part="far-leg">
<path d="M0 -10Q-10 15 -10 29L-10 34H10L10 1Z"
  fill="var(--sk-blue-deep)" stroke="var(--sk-navy)" stroke-width="3.5" />
<g data-part="far-shin" transform="translate(0 28)">
<path d="M-10 -4H10L8 25H-8Z"
  fill="var(--sk-blue-deep)" stroke="var(--sk-navy)" stroke-width="3.5" />
<g data-part="far-shoe" transform="translate(0 24)">
<path d="M-8 -3H8L14 1Q20 2 19 9H-10Z"
  fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="3" />
<path d="M-9 7H18"
  fill="none" stroke="var(--sk-pale-border)" stroke-width="2" />
</g></g></g>
<g data-part="near-leg">
<path d="M-11 -9Q-12 14 -10 29L-9 34H10L11 3Z"
  fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="3.5" />
<path d="M-6 3Q4 7 6 3M2 16L3 27"
  fill="none" stroke="var(--sk-pale-border)" stroke-width="2" />
<g data-part="near-shin" transform="translate(0 28)">
<path d="M-10 -5H10L8 26H-8Z"
  fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="3.5" />
<path d="M-6 18H7"
  fill="none" stroke="var(--sk-pale-border)" stroke-width="2" />
<g data-part="near-shoe" transform="translate(0 24)">
<path d="M-8 -4H8L14 1Q21 2 20 9H-10Z"
  fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="3" />
<path d="M-10 7H19M7 0L13 2"
  fill="none" stroke="var(--sk-pale-border)" stroke-width="2" />
</g></g></g>
<g data-part="body">
<g data-part="far-arm" transform="translate(8 -42)">
<path d="M-8 -3H8L7 17H-8Z"
  fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="3" />
<g data-part="far-forearm" transform="translate(0 14)">
<path d="M-6 -3H6L6 19Q5 24 1 25Q-5 24 -5 19Z"
  fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="3" />
</g></g>
<path d="M-10 -68H6L11 -54L-11 -51Z"
  fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="3" />
<path d="M-17 -54Q-6 -61 8 -57L19 -43L13 -29L13 -4Q6 1 -18 -4L-20 -35Z"
  fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="4" />
<path d="M-19 -24L-15 -9H12M-8 -51L-4 -40L3 -54"
  fill="none" stroke="var(--sk-blue-line)" stroke-width="2" />
<path d="M4 -32H12V-23H4Z"
  fill="var(--sk-pale)" stroke="var(--sk-blue-line)" stroke-width="2" />
<rect x="-18" y="-8" width="31" height="7" rx="2"
  fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="2" />
<rect x="2" y="-7" width="7" height="5" rx="1"
  fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2" />
<g data-part="near-arm" transform="translate(-11 -43)">
<path d="M-8 -6Q-1 -11 8 -4L8 17H-8Z"
  fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="3" />
<path d="M-7 11H7"
  fill="none" stroke="var(--sk-blue-line)" stroke-width="2" />
<g data-part="near-forearm" transform="translate(0 14)">
<path d="M-6 -1H6L6 17Q9 21 5 25Q0 29 -5 25L-7 21Z"
  fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="3" />
<path d="M-1 18Q-2 22 2 23"
  fill="none" stroke="var(--sk-blue-line)" stroke-width="2" />
</g></g>
<g data-part="head" transform="translate(0 -77)">
<path d="M-17 -8Q-17 -30 1 -30Q17 -29 20 -13L20 -7L26 0Q26 3 19 4L17 10Q15 15 10 17L-4 13L-13 5Z"
  fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="3.5" />
<path d="M-16 3Q-23 -10 -17 -21Q-12 -30 1 -31Q15 -31 20 -19L19 -14L11 -20L5 -14L-5 -14L-9 3Z"
  fill="var(--sk-blue-deep)" stroke="var(--sk-navy)" stroke-width="3" />
<path d="M-14 -20Q-4 -26 9 -24M15 -1L21 -1"
  fill="none" stroke="var(--sk-blue-line)" stroke-width="2" />
<path d="M12 -10L17 -10M13 8Q16 9 19 7"
  fill="none" stroke="var(--sk-navy)" stroke-width="2" />
<circle cx="15" cy="-6" r="1.6"
  fill="var(--sk-navy)" stroke="none" />
<path d="M-18 -2Q-23 -29 1 -34Q15 -35 21 -21"
  fill="none" stroke="var(--sk-blue-line)" stroke-width="4.5" />
<rect x="-21" y="-12" width="15" height="23" rx="6"
  fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="3" />
<rect x="-19" y="-7" width="7" height="13" rx="3"
  fill="var(--sk-blue-mid)" stroke="var(--sk-pale-border)" stroke-width="2" />
</g></g>
`;

  let workers;
  let machines;
  let emphasis;

  const clamp = (value, min, max) => Math.max(min, Math.min(max, value));
  const phase = (value, period) => ((value % period) + period) % period;
  const degrees = angle => angle * 180 / Math.PI;

  function get(slide, name) {
    return slide.querySelector('#equal-noise-' + name);
  }

  function buildWorker(host, index, offset) {
    const parser = new DOMParser();
    const svg = '<svg xmlns="' + NS + '">' + SVG_WORKER + '</svg>';
    const model = parser.parseFromString(svg, 'image/svg+xml').documentElement;
    const figure = document.createElementNS(NS, 'g');
    figure.id = 'equal-noise-worker-' + index;
    figure.append(...Array.from(model.children));
    const parts = Object.fromEntries(Array.from(figure.querySelectorAll('[data-part]'), (part) => {
      return [part.getAttribute('data-part'), part];
    }));
    host.append(figure);
    return {figure, parts, offset};
  }

  function rotate(part, angle, x, y) {
    part.setAttribute('transform', 'translate(' + x + ' ' + y + ') rotate(' + angle + ')');
  }

  function articulateLeg(parts, side, cycle, hipY) {
    // A planted heel travels backward in body coordinates at the speed of the advancing hip.
    const stance = 0.61;
    const length = STRIDE * stance / 2;
    const planted = cycle <= stance;
    const swing = clamp((cycle - stance) / (1 - stance), 0, 1);
    const footX = planted ? length - STRIDE * cycle : -length * Math.cos(Math.PI * swing);
    const lift = planted ? 0 : 13 * Math.sin(Math.PI * swing) ** 2;
    const ankleY = FLOOR - hipY - 9 - lift;
    const reach = clamp(Math.hypot(footX, ankleY), Math.abs(THIGH - SHIN) + 0.5, THIGH + SHIN - 0.5);
    const upper = Math.atan2(-footX, ankleY) -
      Math.acos((THIGH * THIGH + reach * reach - SHIN * SHIN) / (2 * THIGH * reach));
    const knee = Math.PI - Math.acos((THIGH * THIGH + SHIN * SHIN - reach * reach) / (2 * THIGH * SHIN));
    const toe = planted ? 0 : -11 * Math.sin(2 * Math.PI * swing);
    rotate(parts[side + '-leg'], degrees(upper), 0, 0);
    rotate(parts[side + '-shin'], degrees(knee), 0, THIGH);
    rotate(parts[side + '-shoe'], toe - degrees(upper + knee), 0, SHIN);
  }

  function walk(worker, t) {
    const travel = phase(t * SPEED + worker.offset, WALK_MAX - WALK_MIN);
    const x = WALK_MIN + travel;
    const cycle = phase(travel, STRIDE) / STRIDE;
    const hips = FLOOR - 55 - 1.7 * Math.cos(4 * Math.PI * cycle);
    const shoulder = Math.cos(2 * Math.PI * cycle);
    const {figure, parts} = worker;
    figure.setAttribute('transform', 'translate(' + x + ' ' + hips + ')');
    articulateLeg(parts, 'near', cycle, hips);
    articulateLeg(parts, 'far', phase(cycle + 0.5, 1), hips);
    rotate(parts['near-arm'], -25 * shoulder, -11, -43);
    rotate(parts['far-arm'], 22 * shoulder, 8, -42);
    rotate(parts['near-forearm'], -16 - 9 * shoulder, 0, 14);
    rotate(parts['far-forearm'], -14 + 8 * shoulder, 0, 14);
    rotate(parts.body, 1.6 + 1.6 * shoulder, 0, 0);
    rotate(parts.head, -1.3 * shoulder, 0, -77);
  }

  function sound(arcs, t, gain) {
    for (let i = 0; i < arcs.length; i += 1) {
      const wave = phase(t * 0.88 - i * 0.23, 1);
      arcs[i].setAttribute('opacity', gain * (0.18 + 0.58 * Math.sin(Math.PI * wave) ** 2));
      arcs[i].setAttribute('transform', 'translate(' + (wave * 9) + ' 0)');
    }
  }

  function smooth(value) {
    const x = clamp(value, 0, 1);
    return x * x * (3 - 2 * x);
  }

  return {
    setup(api) {
      const slide = api.slide;
      const host = get(slide, 'workers');
      host.replaceChildren();
      workers = [buildWorker(host, 1, 340), buildWorker(host, 2, 1260)];
      machines = {
        steady: get(slide, 'steady-rotor'),
        press: get(slide, 'press-rotor'),
        ram: get(slide, 'press-ram'),
        impact: get(slide, 'impact-waves'),
        leftSound: [0, 1, 2].map(i => get(slide, 'steady-sound-arc-' + i)),
        rightSound: [0, 1, 2].map(i => get(slide, 'press-sound-arc-' + i)),
        bracket: get(slide, 'match-bracket'),
      };
      emphasis = 1;
    },

    step(n) {
      emphasis = n;
    },

    draw(api, t) {
      workers.forEach(worker => walk(worker, t));
      machines.steady.setAttribute('transform', 'rotate(' + (t * 168) + ' 206 587)');
      machines.press.setAttribute('transform', 'rotate(' + (t * 132 + 37) + ' 206 587)');

      // The ram strikes once per schematic cycle. Meter bars stay fixed for the matched comparison.
      const stroke = phase(t + 0.45, 5.6);
      const down = smooth((stroke - 4.20) / 0.15);
      const release = smooth((stroke - 4.38) / 0.43);
      const contact = down * (1 - release);
      machines.ram.setAttribute('transform', 'translate(0 ' + (contact * 6) + ')');
      const elapsed = stroke - 4.35;
      const packet = elapsed >= 0 && elapsed <= 0.68 ? (1 - elapsed / 0.68) ** 2 : 0;
      machines.impact.setAttribute('opacity', packet);
      machines.impact.setAttribute('transform', 'translate(' + (clamp(elapsed, 0, 0.68) * 35) + ' 0)');

      const blend = smooth((t - api.stepStarted) / 0.42);
      const comparison = emphasis === 2 ? 0.73 + 0.27 * blend : 0.84;
      machines.bracket.setAttribute('opacity', comparison);
      sound(machines.leftSound, t, 0.83);
      sound(machines.rightSound, t + 0.31, 0.83 * (1 - packet * 0.66));
    },

    dispose() {
      workers = null;
      machines = null;
      emphasis = 1;
    },
  };
})());
