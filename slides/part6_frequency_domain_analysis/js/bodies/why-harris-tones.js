Scene.register('why-harris-tones', (() => {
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
      for (const node of api.slide.querySelectorAll('[id^="why-harris-tones-"]')) {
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
      // Each track travels across the same screen in three seconds.
      // The cursor follows a fixed point of the travelling record.
      const screenWidth = 242;
      const origin = 805;
      const run = (t / 3) % 1;
      const cursorX = screenWidth * run;
      const timeOffset = t / 3;
      const strongTone = x => Math.sin(2 * Math.PI * 10.5 * x);
      const weakTone = x => 0.01 * Math.sin(2 * Math.PI * 16 * x);
      const envelope = x => 0.54 - 0.46 * Math.cos(2 * Math.PI * x);
      const soft = step === 3 ? ease(elapsed / 2.6) : 0;
      const leakage = step >= 2 ? ease(elapsed / 1.7) : 0;
      const response = step === 3 ? 1 : leakage;
      const edgeWeight = x => 1 + soft * (envelope(x) - 1);
      const line = (group, path) => {
        nodes[group].firstElementChild.setAttribute("d", path);
      };

      // Keep the weak channel at the same amplitude scale as the strong one.
      // The orange trace is fine enough to show its small excursions.
      const channel = (name, start, width, baseline, gain, input) => {
        const points = [];
        const divisions = 360;
        for (let i = 0; i <= divisions; i++) {
          const fraction = i / divisions;
          const x = start + fraction * width;
          const y = baseline - gain * input(fraction);
          points.push((i === 0 ? "M" : "L") + x.toFixed(2) + " " + y.toFixed(2));
        }
        line(name, points.join(" "));
      };
      const strong = x => strongTone(x - timeOffset);
      const weak = x => weakTone(x - timeOffset);
      const mixed = x => (strong(x) + weak(x)) * edgeWeight(x);
      channel("strong", origin, screenWidth, 588, 28, strong);
      channel("weak", origin, screenWidth, 659, 28, weak);
      channel("sum", origin, screenWidth, 742, 38, mixed);
      channel("meter", 78, 222, 606, 20, strong);
      channel("smallmeter", 422, 116, 714, 20, weak);

      // Sample the same position on both input tracks and their sum.
      move("cursor", cursorX, 0);
      const cursor = nodes.cursor.children;
      cursor[1].setAttribute("cy", 588 - 28 * strong(run));
      cursor[2].setAttribute("cy", 659 - 28 * weak(run));
      cursor[3].setAttribute("cy", 742 - 38 * mixed(run));
      const edgeFade = Math.min(1, run * 25, (1 - run) * 25);
      show("cursor", edgeFade);

      // Dial indicators follow the instantaneous generator outputs.
      const bigAngle = -35 + 36 * Math.sin(t * 2.1);
      const smallAngle = -90 + 12 * Math.sin(t * 3.2);
      set("bigneedle", "transform", `rotate(${bigAngle})`);
      set("littleneedle", "transform", `rotate(${smallAngle})`);

      // The two bin positions are fixed to the ruler. Only the height
      // of the leakage changes. These are schematic display coordinates.
      const peak = 1324;
      const target = 1616;
      const pixelPerBin = (target - peak) / (16 - 10.5);
      const baseline = 738;
      const start = 1104;
      const end = 1920;
      const mainHeight = 398;
      const sinc = x => Math.abs(x) < 1e-8 ? 1 : Math.sin(Math.PI * x) / (Math.PI * x);
      const rectangular = x => Math.abs(sinc(x));
      const tapered = x => Math.abs(0.54 * sinc(x) + 0.23 * (sinc(x - 1) + sinc(x + 1)));
      const tide = x => 0.92 + 0.08 * Math.cos(t * 2.5 - x * 1.1);
      const trace = [];
      const upper = [];
      const span = end - start;
      for (let offset = 0; offset <= span; offset += 2) {
        const x = start + offset;
        const bin = (x - peak) / pixelPerBin;
        const hard = rectangular(bin);
        const smooth = tapered(bin) / 0.54;
        const ripple = tide(bin);
        const floor = 0.18 * (1 - soft) * Math.min(1, Math.abs(bin) / 2);
        const height = mainHeight * ((1 - soft) * hard + soft * smooth);
        const level = response * (height + mainHeight * floor * ripple);
        const y = baseline - level;
        const vertex = (offset === 0 ? "M" : "L") + x + " " + y.toFixed(2);
        trace.push(vertex);
        const surface = Math.min(baseline, y + 10 * Math.abs(Math.sin(bin * 2.3)));
        upper.push((offset === 0 ? "M" : "L") + x + " " + surface.toFixed(2));
      }
      line("sea", trace.join(" ") + "L1920 738 L1104 738 Z");
      line("crest", upper.join(" "));
      show("spectrum", step === 1 ? 0 : 1);
      show("flag", step === 2 ? ease((elapsed - 1.65) / 0.2) : 1);
      const uncover = ease((soft - 0.45) / 0.55);
      move("flag", 0, 10 * (1 - uncover));
      // The flag stays behind the filled profile. The ruler always
      // remains on top so its marks do not shift as the tide recedes.
      const marker = nodes.flag.firstElementChild;
      marker.setAttribute("d", `M${target} ${baseline - 10 * (1 - uncover)} V678`);
    },
    dispose() {
      nodes = null;
    }
  };
})());

