(() => {
  'use strict';

  const kit = MotionKit;
  const {record, sampleSlots, smooth, blend, robust} = kit.b05s;
  const sets = [Signals.D, Signals.Dspike];
  const summaries = sets.map(values => ({...kit.features(values), ...robust(values)}));
  const keys = ['mad', 'iqr', 'rms', 'sd'];

  record('robust-before-after', scene => {
    const {ctx, art, time, settled, age, line, dash, dot, label, stem, card, protect} = scene;
    const clock = time + (settled ? 3 : 0);
    const acquired = clock >= 2.64;
    const amount = smooth((age(1) - 1.9) / 1.6);
    const axis = 801;
    const y = v => 191 - v * 5.85;
    card(0, 0, 1704, 337);
    for (const v of [-2, 0, 10, 20]) {
      const barY = y(v);
      line(26, barY, 774, barY, v === 0 ? art.navy : art.border, v === 0 ? 5 : 3);
      line(914, barY, 1670, barY, v === 0 ? art.navy : art.border, v === 0 ? 5 : 3);
      if (v !== 0) label(String(v).replace('-', '−'), 829, barY, {align: 'left'});
    }
    line(axis, y(20), axis, y(-2), art.navy);
    label('D', 72, 27, {size: 54});
    label('Edited D', 922, 27, {size: 54, align: 'left'});
    label('Acceleration m/s²', 746, 27, {align: 'right'});
    label('Sample index', 1459, 27, {align: 'right'});
    for (const [j, values] of sets.entries()) {
      const left = j ? 925 : 41;
      const scan = sampleSlots(8, left, left + 737, clock, (i, x, fill) => {
        if (!fill) return;
        const changed = j === 1 && i === 6;
        const value = changed ? blend(sets[0][i], values[i], amount) : values[i];
        stem(x, y(0), y(value * smooth(fill)), changed);
        if (changed) label('7', x, 27);
      });
      line(scan, y(-2) + 6, scan, y(-2) + 17, art.mid);

      for (const [index, key] of keys.entries()) {
        const x = left + index * 191;
        const fill = age(2) >= 0 ? smooth(age(2) / .85) : 0;
        const current = summaries[j][key];
        const robustKey = index < 2;
        const ready = acquired && (j === 0 || amount >= 1 || robustKey) && (robustKey || fill >= 1);
        const baseline = 253;
        const barStart = x + 126;
        const barWidth = 51;
        label(key.toUpperCase(), x + 7, baseline, {align: 'left'});
        line(barStart, baseline, barStart + barWidth, baseline, art.border);
        if (ready || acquired && !robustKey && fill > 0) {
          const value = robustKey ? current : blend(summaries[0][key], current, j && amount >= 1 ? fill : 0);
          const mark = barStart + barWidth * value / 8;
          if (robustKey) {
            line(mark, baseline - 10, mark, baseline + 10, art.band, 7);
          } else {
            line(barStart, baseline, mark, baseline, j ? art.accent : art.line, 10);
          }
        }
        const digits = robustKey ? 1 : 2;
        if (ready || robustKey || fill > 0) {
          label(ready ? current.toFixed(digits) : '–', x + 88, 309, {size: 56});
        }
      }
    }
    dash(852, 224, 852, 325, art.border, 3);
    ctx.lineCap = 'butt';
    protect([0, 0, 1704, 339]);
  });
})();
