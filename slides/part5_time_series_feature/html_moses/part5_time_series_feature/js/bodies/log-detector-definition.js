(() => {
  'use strict';

  const {record, smooth, blend} = MotionKit.b05s;
  const input = [1, 4];
  const logs = input.map(Math.log);
  const middle = (logs[0] + logs[1]) / 2;
  const result = Math.exp(middle);

  record('log-detector-definition', scene => {
    const {art, time, age, step, line, dash, dot, label, card, protect} = scene;
    const a = 178;
    const b = 400;
    const high = v => 108 + (v - .5) * 196;
    const low = v => 108 + (v - Math.log(.5)) * 528;
    const down = smooth(age(1) / 1.5);
    const merge = smooth(age(2) / 1.25);
    const up = smooth((age(2) - 1.3) / 1.1);
    card(0, 104, 1704, 352);
    label('Magnitude m/s²', 1646, 132, {align: 'right'});
    label('Log scale', 1646, 439, {align: 'right'});
    line(high(.5), a, high(8), a);
    line(low(Math.log(.5)), b, low(Math.log(8)), b);
    for (let v = .5; v <= 8; v += .5) {
      const x = high(v);
      line(x, a, x, a + 13, art.line);
      if ([.5, 1, 2, 4, 6, 8].includes(v)) label(String(v), x, 137);
    }
    for (const [v, name] of [[Math.log(.5), '−0.693'], [0, '0'], [middle, '0.693'], [logs[1], '1.386']]) {
      line(low(v), b, low(v), b + 12, art.line);
      label(name, low(v), 440, {size: v === middle ? 56 : 40});
    }
    for (const [i, v] of input.entries()) {
      const x = high(v);
      const target = low(logs[i]);
      const ray = Math.max(.04, down);
      line(x, a, blend(x, target, ray), blend(a, b, ray), art.line);
      dot(x, a, art.line, 11);
      if (down >= 1) dot(blend(target, low(middle), merge), b - 24, art.accent, 15);
    }
    if (up > 0) {
      const x = low(middle);
      const y = blend(b, a, up);
      dash(x, b, blend(x, high(result), up), y, art.accent);
      dot(blend(x, high(result), up), y, art.accent, 14);
    }
    if (step === 3 && up >= 1) {
      const p = (time % 3) / 3;
      const forward = p < .67;
      const i = Number(p >= .33 && p < .67);
      const t = forward ? (p % .33) / .33 : (p - .67) / .33;
      const from = forward ? high(input[i]) : low(middle);
      const to = forward ? low(logs[i]) : high(result);
      dot(blend(from, to, t), blend(forward ? a : b, forward ? b : a, t), art.accent, 9);
    } else if (down >= 1 && age(2) < 0) {
      const p = (time % 2) / 2;
      dot(blend(high(input[0]), low(logs[0]), p), blend(a, b, p), art.accent, 9);
      dot(blend(high(input[1]), low(logs[1]), p), blend(a, b, p), art.accent, 9);
    }
    protect([0, 103, 1704, 463]);
  });
})();
