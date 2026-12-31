// composition: A travelling sampler prints a wave and magnifies one ten-dot interval.
(() => {
  'use strict';

  const d = DspKit;
  const record = d.Records.E;
  const frequency = record.frequencies[0];
  const signal = d.tone(frequency, 1, -Math.PI / 2);
  const samples = record.samples(frequency);
  const count = samples.length;
  const rate = count / record.seconds;
  const groupSize = 10;

  function drawWave(s, x, y, start, end, steps, color, width) {
    const {ctx} = s;
    ctx.strokeStyle = color;
    ctx.lineWidth = width;
    ctx.beginPath();
    for (let i = 0; i <= steps; i++) {
      const time = start + (end - start) * i / steps;
      if (i === 0) ctx.moveTo(x(time), y(signal(time)));
      else ctx.lineTo(x(time), y(signal(time)));
    }
    ctx.stroke();
  }

  function drawSamples(s, x, y, first, last, recorded, radius) {
    const {ctx} = s;
    for (let i = first; i < last; i++) {
      ctx.fillStyle = i < recorded ? s.blue : s.card;
      ctx.strokeStyle = i < recorded ? s.card : s.steel;
      ctx.lineWidth = radius * .42;
      ctx.beginPath();
      ctx.arc(x(i / rate), y(samples[i]), radius, 0, 2 * Math.PI);
      ctx.fill();
      ctx.stroke();
    }
  }

  Scene.register('sampling-rate', {
    draw({surface: s, stage, since}, t) {
      const {ctx, w, h, label: l} = s;
      const box = {x: .55 * l, y: .45 * l, w: w - 1.1 * l, h: h - .9 * l};
      const x = time => 1.2 * l + (w - 2.4 * l) * time / record.seconds;
      const y = value => h * (.345 - .123 * value);
      const solving = stage >= 2;
      const phase = d.loop(t, 3) / 3;
      const acquired = solving ? count : Math.min(count, Math.floor(since / 3 * count) + 1);
      const cursor = solving || since >= 3 ? phase * record.seconds : since / 3 * record.seconds;
      const first = Math.min(count - groupSize, Math.floor(cursor * rate / groupSize) * groupSize);
      const start = first / rate;
      const end = (first + groupSize) / rate;
      const frameLeft = x(start - .38 / rate);
      const frameRight = x(end - .38 / rate);
      const frameTop = y(1) - .32 * l;
      const frameBottom = y(-1) + .32 * l;
      const zoom = {x: w * .14, y: h * .537, w: w * .72, h: h * .219};
      const zoomX = time => zoom.x + .75 * l + (zoom.w - 1.5 * l) * (time - start) / (end - start);
      const zoomY = value => h * (.691 - .055 * value);

      d.card(s, box);
      d.label(s, box, 'Time (s)', w / 2, .101 * h);
      d.label(s, box, '0', x(0), .099 * h);
      d.label(s, box, String(record.seconds), x(record.seconds), .099 * h);
      d.bracket(s, box, x(0), x(record.seconds), .155 * h);

      ctx.fillStyle = s.pale;
      ctx.fillRect(frameLeft, frameTop, frameRight - frameLeft, frameBottom - frameTop);
      drawWave(s, x, y, 0, record.seconds, 200, s.steel, .11 * l);
      drawSamples(s, x, y, 0, count, acquired, Math.min(.14 * l, (x(end) - x(start)) / 27));
      ctx.strokeStyle = s.line;
      ctx.lineWidth = .075 * l;
      ctx.strokeRect(frameLeft, frameTop, frameRight - frameLeft, frameBottom - frameTop);
      ctx.beginPath();
      ctx.moveTo(frameLeft, frameBottom);
      ctx.lineTo(zoom.x, zoom.y);
      ctx.moveTo(frameRight, frameBottom);
      ctx.lineTo(zoom.x + zoom.w, zoom.y);
      ctx.stroke();

      d.card(s, zoom, {fill: 'pale', line: 'line'});
      drawWave(s, zoomX, zoomY, start, end, 32, s.steel, .10 * l);
      drawSamples(s, zoomX, zoomY, first, first + groupSize, acquired, .18 * l);

      ctx.fillStyle = s.soft;
      ctx.strokeStyle = s.orange;
      ctx.lineWidth = .09 * l;
      ctx.beginPath();
      ctx.arc(x(cursor), y(signal(cursor)), .19 * l, 0, 2 * Math.PI);
      ctx.fill();
      ctx.stroke();

      d.label(s, box, 'Sample dots', w * .328, h * .582);
      d.label(s, box, 'Slowed playback', w * .667, h * .582);
      const move = solving ? d.ramp(since, 0, .9) : 0;
      const row = h * .81;
      if (acquired === count) d.label(s, box, String(count), w * (.275 + .10 * move), row, {color: 'blue'});
      d.label(s, box, record.seconds + ' s', w * (.729 - .104 * move), row);
      if (move > .65) d.label(s, box, '÷', w / 2, row);
      if (solving && since >= 1.15) {
        const panel = {x: w * .235, y: h - 1.98 * l, w: w * .53, h: 1.26 * l};
        d.card(s, panel, {fill: 'pale', line: 'line'});
        d.label(s, panel, rate + ' samples/s', w / 2, panel.y + panel.h / 2, {color: 'blue'});
      }
    },
  });
})();
