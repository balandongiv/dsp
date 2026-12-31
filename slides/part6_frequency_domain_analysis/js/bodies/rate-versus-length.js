// composition: A fixed frequency scale expands its filled range above a magnified bin ruler.
(() => {
  'use strict';

  const d = DspKit;
  const fs = d.Records.E.fs;
  const short = d.Records.E.seconds;
  const long = 4 * short;
  const rateName = 'Sampling rate';
  const durationName = 'Duration';
  const rates = [String(fs), String(2 * fs)];
  const durations = [String(short), String(long)];

  Scene.register('rate-versus-length', {
    controls: [
      {type: 'choice', label: rateName, options: rates, value: rates[0]},
      {type: 'choice', label: durationName, options: durations, value: durations[0]},
    ],
    step(stage, api) {
      api.setValue(rateName, rates[stage === 2 ? 1 : 0]);
      api.setValue(durationName, durations[stage === 3 ? 1 : 0]);
    },
    draw({surface: s, stage, since, values}, t) {
      const {ctx, label: l, w, h} = s;
      const frame = {x: 0, y: 0, w, h};
      const rate = Number(values[rateName]);
      const duration = Number(values[durationName]);
      const edge = rate / 2;
      const spacing = 1 / duration;
      const count = rate * duration;
      const left = .97 * l;
      const width = w - 2 * left;
      const x = p => left + width * p;
      const y = p => h * p;
      const label = (value, px, py, color) => d.label(s, frame, value, x(px), y(py), {color});
      const line = (x1, y1, x2, y2, color, weight) => {
        ctx.strokeStyle = color;
        ctx.lineWidth = weight * l;
        ctx.beginPath();
        ctx.moveTo(x1, y1);
        ctx.lineTo(x2, y2);
        ctx.stroke();
      };

      label(rate + ' samples/s', .23, .074, 'blue');
      label(duration + ' s', .77, .074, 'blue');
      label('Range edge', .23, .18);
      label(edge + ' Hz', .77, .18, 'blue');

      const rangeBase = y(.337);
      const rangeTop = y(.242);
      const edgeX = x(edge / fs);
      const previous = stage === 2 && edge === fs ? .5 : 0;
      const reach = previous + (edge / fs - previous) * d.ramp(since, 0, .83);
      d.card(s, {x: left, y: rangeTop, w: width, h: rangeBase - rangeTop}, {fill: 'card', line: 'edge'});
      ctx.fillStyle = s.pale;
      ctx.fillRect(left, rangeTop, edgeX - left, rangeBase - rangeTop);
      ctx.fillStyle = s.mid;
      ctx.fillRect(left, rangeTop, x(reach) - left, .16 * l);
      line(left, rangeBase, x(1), rangeBase, s.deep, .09);
      line(edgeX, rangeTop, edgeX, rangeBase, s.deep, .115);
      for (let i = 0; i <= 4; i++) {
        const px = x(i / 4);
        line(px, rangeBase, px, rangeBase - .39 * l, i <= edge * 4 / fs ? s.deep : s.steel, .065);
        label(i * fs / 4, i / 4, .411);
      }
      label('Frequency (Hz)', .5, .512);

      label('Bin spacing', .23, .616);
      label(spacing + ' Hz', .77, .616, 'blue');
      const binBase = y(.745);
      const binTop = y(.675);
      const binCount = long * duration;
      const detail = d.ramp(since, .12, .68);
      ctx.fillStyle = s.card;
      ctx.fillRect(left, binTop, width, binBase - binTop);
      ctx.fillStyle = s.pale;
      ctx.fillRect(left, binTop, width / binCount, binBase - binTop);
      line(left, binBase, x(1), binBase, s.deep, .09);
      for (let i = 0; i <= binCount; i++) {
        const major = i % duration === 0;
        const px = x(i / binCount);
        const height = (binBase - binTop) * (major ? 1 : .23 + .53 * detail);
        line(px, binBase, px, binBase - height, major ? s.deep : s.line, major ? .085 : .063);
      }
      for (const value of [0, long / 2, long]) label(value, value / long, .814);

      const cursor = d.loop(t, duration) / long;
      const stripEnd = duration / long;
      const stripY = y(.871);
      const stripHeight = .21 * l;
      ctx.fillStyle = s.pale;
      ctx.fillRect(left, stripY, width * stripEnd, stripHeight);
      const samplePitch = width * stripEnd / count;
      const stride = Math.max(1, Math.ceil(.09 * l / samplePitch));
      for (let i = 0; i < count; i += stride) {
        const px = left + (i + .5) * samplePitch;
        const height = rate === fs || i % (2 * stride) === 0 ? stripHeight : .12 * l;
        line(px, stripY + stripHeight, px, stripY + stripHeight - height, s.line, .035);
      }
      line(x(cursor), stripY - .075 * l, x(cursor), stripY + stripHeight, s.orange, .1);
      label('Sample count', .16, .954);
      label(count, .45, .954, 'blue');
      label('Slowed playback', .78, .954);
    },
  });
})();
