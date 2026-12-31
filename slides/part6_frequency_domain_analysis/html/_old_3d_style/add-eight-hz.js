(() => {
  'use strict';

  const d = DspKit;
  const [base, extra] = d.Records.A.parts;
  const switchName = 'Add 8 Hz';
  const lines = [{x: 3, y: 2, tag: '3 Hz'}, {x: 8, y: 1, tag: '8 Hz', color: 'orange', dash: d.DASH}];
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
      const margin = s.label * 0.22;
      const width = (s.w - 3 * margin) / 2;
      const footer = s.label * 1.5;
      const box = {x: margin, y: margin, w: width, h: s.h - footer - margin};
      const time = d.axes(s, box, timeAxes);
      const rate = d.axes(s, {...box, x: 2 * margin + width}, rateAxes);
      const cursor = d.loop(t, 4) / 4;
      const on = api.values[switchName] === 'On';
      const p = d.ramp(api.since, api.switchedAt, 0.6);
      const gain = on ? p : api.stage >= 3 || api.manualSwitch ? 1 - p : 0;
      const resolution = 0.5;
      d.trace(s, time, base, cursor, {tip: gain === 0, resolution});
      if (gain > 0) {
        d.trace(s, time, extra, cursor, {color: 'orange', dash: d.DASH, alpha: gain, tip: false, resolution});
        d.trace(s, time, t => base(t) + gain * extra(t), cursor, {color: 'ink', resolution});
      }
      const blue = api.stage === 1 ? d.ramp(api.since, 0, 4) : 1;
      d.stems(s, rate, lines, {growth: i => i === 0 ? blue : gain});
      const foot = {x: margin, y: s.h - footer, w: width, h: footer};
      d.shaft(s, {...foot, w: footer}, 6 * Math.PI * t / 4);
      d.label(s, foot, 'Slowed playback', foot.x + footer, foot.y + footer / 2, {align: 'left'});
    },
  });
})();
