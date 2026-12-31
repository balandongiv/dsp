Scene.register('why-window-trade', (() => {
  let nodes;
  let step;
  let previous;
  let started;
  const clamp = x => Math.max(0, Math.min(1, x));
  const ease = x => clamp(x) ** 2 * (3 - 2 * clamp(x));
  const set = (name, key, value) => nodes[name].setAttribute(key, value);
  const move = (name, x, y) => set(name, "transform", `translate(${x} ${y})`);
  const show = (name, value) => set(name, "opacity", value);

  return {
    setup(api) {
      nodes = {};
      for (const node of api.slide.querySelectorAll('[id^="why-window-trade-"]')) {
        nodes[node.id.slice(17)] = node;
      }
      step = 1;
      previous = 0;
      started = {};
    },
    step(n) {
      step = n;
    },
    draw(api, t) {
      const elapsed = Math.max(0, t - api.stepStarted);
      // A continuous Hann response centred on the test frequency.
      // The horizontal coordinate spans the two first zeros.
      const center = 1256;
      const halfSpan = 556;
      const pixelsPerBin = halfSpan / 2;
      const foot = 836;
      const top = 340;
      const height = foot - top;
      const level = foot - height / 2;
      const sinc = x => Math.abs(x) < 1e-8 ? 1 : Math.sin(Math.PI * x) / (Math.PI * x);
      const power = x => {
        const amplitude = sinc(x) + 0.5 * (sinc(x - 1) + sinc(x + 1));
        return amplitude * amplitude;
      };
      const yAt = bin => foot - height * power(bin);
      const xAt = bin => center + pixelsPerBin * bin;
      const crossing = y => {
        let low = 0;
        let high = 2;
        for (let i = 0; i < 32; i++) {
          const mid = (low + high) / 2;
          if (yAt(mid) < y) {
            low = mid;
          } else {
            high = mid;
          }
        }
        return (low + high) / 2;
      };

      // Draw the profile from left to right, including the moving endpoint.
      // A jump to the measurement step shows the complete profile immediately.
      const progress = step === 1 ? clamp(elapsed / 2) : 1;
      const finalBin = -2 + 4 * progress;
      const points = [];
      const snowline = [];
      const divisions = 400;
      for (let i = 0; i <= divisions; i++) {
        const bin = -2 + (finalBin + 2) * i / divisions;
        const x = xAt(bin);
        const y = yAt(bin);
        const xy = x.toFixed(2) + " " + y.toFixed(2);
        points.push((i === 0 ? "M" : "L") + xy);
        if (y <= level) {
          snowline.push(xy);
        }
      }
      const ridge = points.join(" ");
      const last = xAt(finalBin);
      const outline = ridge + " L" + last + " " + foot + " H700 Z";
      nodes.mountain.firstElementChild.setAttribute("d", outline);
      nodes.ridge.firstElementChild.setAttribute("d", ridge);
      const cap = snowline.length > 1 && step > 1
        ? "M" + snowline.join(" L") + " V" + level + " H" + xAt(-crossing(level)) + " Z"
        : "M700 836";
      nodes.snow.firstElementChild.setAttribute("d", cap);
      show("summit", ease((progress - 0.5) * 6));

      // The clouds follow independent wind speeds, outside the text area.
      const drift = [
        [26, 0.21, 0.2],
        [46, 0.14, 1.8],
        [35, 0.18, 3.1]
      ];
      drift.forEach(([span, speed, phase], i) => {
        const horizontal = span * Math.sin(t * speed + phase);
        const vertical = 3 * Math.sin(t * speed * 0.8 + phase);
        move("cloud" + i, horizontal, vertical);
      });

      // Once the guide reaches half power, the tape extends to the
      // actual intersections. The printed width is the reported rounding.
      const measuring = step > 1;
      const down = step === 2 ? ease(elapsed / 1.3) : 1;
      const spread = step === 2 ? ease((elapsed - 1.3) / 1.4) : 1;
      const guideY = top + (level - top) * down;
      const halfWidth = pixelsPerBin * crossing(level);
      const left = center - halfWidth;
      const right = center + halfWidth;
      const tapeLeft = center - halfWidth * spread;
      const tapeRight = center + halfWidth * spread;
      show("gauge", measuring ? 1 : 0);
      move("guide", 0, guideY - level);
      show("guide", measuring ? (step === 3 ? 1 : ease(elapsed / 0.2)) : 0);
      show("tape", spread);
      show("width", ease((spread - 0.75) / 0.25));
      const sway = 2.5 * Math.sin(t * 5.4) + 1.2 * Math.sin(t * 8.1);
      show("ticks", spread);
      for (let i = 0; i < nodes.ticks.children.length; i++) {
        const fraction = i / (nodes.ticks.children.length - 1);
        const x = tapeLeft + (tapeRight - tapeLeft) * fraction;
        const y = level + 2 * sway * fraction * (1 - fraction);
        const mark = nodes.ticks.children[i];
        mark.setAttribute("d", `M${x} ${y - 3} v${i % 4 === 0 ? 7 : 4}`);
      }
      const cord = `M${tapeLeft} ${level} Q${center} ${level + sway} ${tapeRight} ${level}`;
      for (const strand of nodes.tape.children) {
        strand.setAttribute("d", cord);
      }

      // Keep each glove fixed to its own crossing. The team leans
      // slightly into the tape while the helmets and sleeves move.
      for (let i = 0; i < 2; i++) {
        const side = i === 0 ? 1 : -1;
        const hand = i === 0 ? left : right;
        const breathing = Math.sin(t * 1.85 + i * 1.3);
        const tug = Math.sin(t * 5.4 + 0.25 * i);
        const person = "climber" + i;
        show(person, measuring ? ease((down - 0.55) / 0.45) : 0);
        set(person, "transform", `translate(${hand} ${level}) scale(${side} 1)`);
        move("head" + i, 0.7 * breathing, -1.6 * breathing);
        set("arm" + i, "transform", `rotate(${1.2 * tug} 0 0)`);
        move("jacket" + i, 0, -0.9 * breathing);
      }
      const emphasis = step === 3 ? ease(elapsed / 1.3) : 0;
      const offset = 14 + 18 * emphasis;
      const bracketY = level - offset;
      const bracket = nodes.bracket.children;
      show("bracket", spread);
      bracket[0].setAttribute("d",
        `M${tapeLeft} ${bracketY} V${level} M${tapeRight} ${bracketY} V${level} M${tapeLeft} ${bracketY} H${tapeRight}`);
      bracket[1].setAttribute("d",
        `M${tapeLeft} ${bracketY} l22 -10 v20 Z M${tapeRight} ${bracketY} l-22 -10 v20 Z`);
    },
    dispose() {
      nodes = null;
    }
  };
})());

