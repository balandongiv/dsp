(() => {
  'use strict';

  const d = DspKit;
  const [base, extra] = d.Records.A.parts;
  const switchName = 'Add 8 Hz';
  const timeAxes = {x: [0, 1, [0, 0.5, 1], 'Time (s)'], y: [-3, 3, [-3, 0, 3], 'Reading (units)']};
  const rateAxes = {x: [0, 10, [0, 3, 8, 10], 'Frequency (Hz)'], y: [0, 2, [0, 1, 2], 'Size (units)']};

  Scene.register('add-eight-hz', {
    controls: [{type: 'choice', label: switchName, options: ['Off', 'On'], value: 'Off'}],
    step(stage, api) {
      api.setValue(switchName, stage === 2 ? 'On' : 'Off');
      api.switchedAt = 0;
      api.manualSwitch = false;
    },
    change(api) {
      api.switchedAt = api.since;
      api.manualSwitch = true;
    },
    draw(api, t) {
      const s = api.surface;
      if (!s) return;
      const {ctx: c, label: l, w, h} = s;
      const narrow = w < 600;
      const margin = l * 0.32;
      const width = narrow ? w - 2 * margin : (w - 3 * margin) / 2;
      const footer = l * 2.35;
      const height = narrow ? (h - footer - 2 * margin) / 2 : h - footer - margin;
      const box = {x: margin, y: margin, w: width, h: height};
      const right = narrow ? {...box, y: height + 2 * margin} : {...box, x: 2 * margin + width};
      d.card(s, box);
      d.card(s, right);
      const time = d.axes(s, box, timeAxes);
      const rate = d.axes(s, right, rateAxes);
      const cursor = d.loop(t, 4) / 4;
      const on = api.values[switchName] === 'On';
      const p = d.ramp(api.since, api.switchedAt, 1.1);
      const gain = on ? p : api.stage >= 3 || api.manualSwitch ? 1 - p : 0;
      const resolution = 1;
      const widthPx = l * 0.11;
      d.trace(s, time, base, cursor, {tip: gain === 0, width: widthPx, resolution});
      if (gain > 0) {
        d.trace(s, time, extra, cursor, {
          color: 'orange', dash: d.DASH, alpha: gain, tip: false, width: widthPx, resolution,
        });
        d.trace(s, time, t => base(t) + gain * extra(t), cursor, {color: 'ink', width: widthPx * 1.2, resolution});
      }
      const blue = api.stage === 1 ? d.ramp(api.since, 0, 4) : 1;
      function stem(f, size, color, dashed) {
        if (!size) return;
        const x = rate.X(f);
        const y = rate.Y(size);
        c.beginPath();
        c.moveTo(x, rate.Y(0));
        c.lineTo(x, y);
        c.strokeStyle = color;
        c.lineWidth = widthPx * 1.25;
        c.setLineDash(dashed ? d.DASH : []);
        c.stroke();
        c.setLineDash([]);
        c.beginPath();
        c.arc(x, y, widthPx * 1.45, 0, Math.PI * 2);
        c.fillStyle = color;
        c.fill();
        const tx = x + (dashed ? -1 : 1) * l * 1.65;
        const ty = rate.Y(2) + l * (dashed ? 2.15 : 0.75);
        d.plate(s, f + ' Hz', tx, ty, {color, alpha: size / (dashed ? extra(0) : base(0))});
      }
      stem(3, base(0) * blue, s.blue, false);
      stem(8, extra(0) * gain, s.orange, true);
      const cy = h - footer / 2;
      const cx = w / 2 - l * 4.65;
      d.card(s, {x: cx - 2.15 * l, y: cy - l, w: l * 4.3, h: l * 2}, {fill: 'deep'});
      function cone(x, amplitude, active, color) {
        function circle(radius, fill) {
          c.beginPath();
          c.arc(x, cy, radius * l, 0, Math.PI * 2);
          c.fillStyle = fill;
          c.fill();
          c.strokeStyle = s.line;
          c.lineWidth = l * 0.055;
          c.stroke();
        }
        circle(0.84, s.pale);
        circle(0.56 + active * amplitude * 0.14, s.card);
        c.save();
        c.globalAlpha = active;
        circle(0.56 + active * amplitude * 0.14, color);
        c.restore();
        circle(0.22, s.deep);
      }
      cone(cx - l, base(cursor) / base(0), 1, s.mid);
      cone(cx + l, extra(cursor) / extra(0), gain, s.orange);
      d.plate(s, 'Slowed playback', w / 2 + 2.5 * l, cy);
    },
  });
})();
