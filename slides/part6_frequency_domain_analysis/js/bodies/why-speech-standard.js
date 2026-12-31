Scene.register('why-speech-standard', (() => {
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
      for (const node of api.slide.querySelectorAll('[id^="why-speech-standard-"]')) {
        nodes[node.id.slice(20)] = node;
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
      const open = 0.5 + 0.32 * Math.sin(5 * t) + 0.18 * Math.sin(9 * t);
      const blink = 1 - 0.96 * Math.exp(-(((t % 4.3 - 2.1) / 0.085) ** 2));
      set("eye", "transform", `translate(0 444) scale(1 ${blink}) translate(0 -444)`);
      set("jaw", "transform", `rotate(${open * 8} 164 535)`);
      move("lip", 0, -open * 3);
      move("voice", 0, 3 * Math.sin(5 * t));

      // The trace scrolls left. A capture keeps its own phase while the feed continues.
      const sample = x => 58 * Math.sin(x * 0.094) * (0.72 + 0.25 * Math.cos(x * 0.032))
        + 15 * Math.sin(x * 0.19);
      const weight = u => 0.54 - 0.46 * Math.cos(2 * Math.PI * u);
      const path = (left, width, count, value) => {
        let result = "";
        for (let i = 0; i <= count; i++) {
          const u = i / count;
          result += (i ? "L" : "M") + (left + width * u).toFixed(2) + " " + value(u).toFixed(2);
        }
        return result;
      };
      const line = (name, d) => nodes[name].firstElementChild.setAttribute("d", d);
      line("trace", path(490, 1430, 715, u => 682 + 65 * ease((1430 * u - 640) / 80)
        + sample(1430 * u + t * 128)));

      const age = step === 1 ? 0 : elapsed;
      const release = step === 3 && previous === 2 ? 1 - ease(age / 0.55) : 0;
      const lower = Math.max(release, ease((age - 0.55) / 1.5));
      const capture = step > 1 ? api.stepStarted : t;
      const phase = 120 + capture * 128;
      show("tag", step > 1 ? 1 : 0);
      show("template", step > 1 ? ease(age / 0.4) : 0);
      move("curve", 0, 116 * lower);
      move("bridge", 0, 116 * lower);
      line("curve", path(610, 520, 100, u => 570 - 76 * weight(u)));
      for (let i = 0; i < 2; i++) {
        move("slider" + i, 0, lower * 116);
        move("clamp" + i, (i ? -1 : 1) * 12 * ease(age / 0.4), 0);
      }
      // The first impression stays on the output rail. On a direct jump,
      // use the immediately preceding interval for the first impression.
      const transition = step === 3 && previous === 2 ? ease(elapsed / 0.55) : 1;
      const oldPhase = 120 + (started[2] ?? capture - 520 / 128) * 128;
      const gateWeight = lower + (1 - transition) * (1 - lower);
      const gatePhase = oldPhase + (phase - oldPhase) * transition;
      show("held", step > 1 ? 1 : 0);
      // Outside the gate the signal remains in motion. Inside it the
      // captured line replaces the live trace as the clamps close.
      show("trace", step > 1 ? 0.25 : 1);
      
      
      const lipLift = open * 3;
      const hinge = 164;
      const jawOpening = 8 * open;
      const radians = jawOpening * Math.PI / 180;
      const tipX = hinge + (379 - hinge) * Math.cos(radians) - 30 * Math.sin(radians);
      const tipY = 535 + (379 - hinge) * Math.sin(radians) + 30 * Math.cos(radians);
      const gap = tipY - 554 + lipLift;
      // The lower edge follows the rotated jaw at the lip tip.
      // Recalculate it from the pivot so the opening closes with the jaw.
      const lowerEdge = Math.max(558, tipY - 3);
      const corner = 338;
      const cornerY = 559 + gap * 0.4;
      nodes.profile.children[2].setAttribute("d",
        `M328 559 Q359 538 384 550 L${tipX} ${lowerEdge} L${corner} ${cornerY} Z`);
      
      
      // The guide rods stop at the gate. The two ends retain
      // the nonzero edge weight of the Hamming window.
      const distance = 116 * lower;
      const rise = 76;
      const center = 870;
      const left = 610;
      const right = 1130;
      const base = 570 + distance;
      const shoulder = base - rise * weight(0);
      const peak = base - rise * weight(0.5);
      const stem = nodes.name.lastElementChild;
      stem.setAttribute("d", `M${center} 338 V365 M${center} 430 V${peak - 5}`);
      const bridge = nodes.bridge.children[1];
      bridge.setAttribute("d", `M${left} ${shoulder - distance} V482 M${right} ${shoulder - distance} V482`);
      show("name", step > 1 ? 1 : 0);
      line("held", path(610, 520, 260, u => 682 + sample(gatePhase + 520 * u)
        * (1 - gateWeight + gateWeight * weight(u))));
      for (let i = 0; i < 2; i++) {
        const time = step === 3 && i === 0 ? 4 : age;
        const frameStart = i === 0 ? (started[2] ?? capture - 520 / 128) : capture;
        const savedPhase = 120 + frameStart * 128;
        const progress = ease((time - 2.05) / 1.2);
        show("output" + i, step >= 2 + i ? progress : 0);
        const outputX = 734 + progress * (i ? 486 : 788);
        set("output" + i, "transform", `translate(${outputX} 211) scale(1 0.78)`);
        line("piece" + i, path(10, 256, 160, u => 682 + sample(savedPhase + 520 * u) * weight(u) * 0.72));
        line("copy" + i, path(10, 256, 80, u => 682 - 56 * weight(u)));
      }
    },
    dispose() {
      nodes = null;
    }
  };
})());

