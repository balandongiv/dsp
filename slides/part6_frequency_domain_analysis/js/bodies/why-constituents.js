Scene.register('why-constituents', (() => {
  const start = 550;
  const firstStop = 950;
  const end = 1918;
  const center = 555;
  const period = 2;
  const rate = 150;
  const tau = Math.PI * 2;
  const names = [
    'water', 'level', 'float', 'wire', 'return', 'wheel', 'gear', 'pinion',
    'feed', 'carriage', 'arm', 'pen', 'trace', 'ruler', 'flags', 'day-15',
    'day-29', 'tracks', 'slow', 'fast'
  ];

  let parts;
  let step;
  let entry;


  function clamp(value) {
    return Math.max(0, Math.min(1, value));
  }

  function ease(value) {
    const u = clamp(value);
    return u * u * (3 - 2 * u);
  }

  function set(name, attribute, value) {
    parts[name].setAttribute(attribute, value);
  }

  function move(name, x, y) {
    set(name, 'transform', `translate(${x} ${y})`);
  }

  function rotate(name, angle, x, y) {
    set(name, 'transform', `rotate(${angle} ${x} ${y})`);
  }

  // Drawing offsets in pixels only. Both components share a two-second repeat.
  function component(time, index) {
    const phase = tau * time / period;
    return index === 0 ? -27 * Math.sin(phase) : -9 * Math.sin(2 * phase);
  }

  function displacement(time) {
    return component(time, 0) + component(time, 1);
  }

  // With the first step held, the strip scrolls under the pen.
  // At the next step the existing strip stays in place as the tip advances.
  function introductory(time) {
    return Math.min(firstStop, start + time * rate);
  }

  function recordingTime(x) {
    return entry.time + (x - entry.x) / rate;
  }

  function drawGauge(time, x) {
    const offset = displacement(time);
    move('water', 0, offset);
    move('level', 0, offset);
    move('float', 290, 742 + offset);
    set('wire', 'd', `M290 401V${683 + offset}`);
    set('return', 'd', `M350 401V${477 - offset}`);
    rotate('wheel', -offset * 180 / (30 * Math.PI), 320, 401);
    move('carriage', 0, -offset);
    const y = center - offset;
    // The support rail clears the ink. Only the short vertical stylus
    // crosses the paper, and the nib meets the most recent sample.
    const tip = Math.min(2030, x + Math.max(0, time - recordingTime(end)) * rate);
    const railY = 490;
    const rail = `M454 ${544 - offset}H465V${railY}H${tip - 49}V${y}`;
    set('arm', 'd', rail);
    move('pen', tip, y);
    const turn = (step === 1 ? time * rate : entry.time * rate + x - entry.x) * 180 / (Math.PI * 52);
    rotate('gear', turn, 411, 424);
    rotate('pinion', -turn * 24 / 17, 454, 435);
    move('feed', (turn * Math.PI * 52 / 180) % 18, 0);
  }

  function drawRecord(x, time) {
    let path = `M${start} ${center - displacement(recordingTime(start))}`;
    for (let pos = start + 3; pos < x; pos += 3) {
      const at = recordingTime(pos);
      const y = center - displacement(at);
      path += `L${pos} ${y.toFixed(2)}`;
    }
    const tipTime = x === end ? recordingTime(end) : time;
    set('trace', 'd', path + `L${x} ${center - displacement(tipTime)}`);
  }

  // The two copies initially coincide with the finished ink. Interpolate
  // each point toward its component as the two baselines move apart.
  // A shared shift in time lets their different phases advance naturally.
  function drawWaves(elapsed) {
    const progress = ease(elapsed / 1.65);
    set('tracks', 'opacity', ease((elapsed - 0.6) / 0.9));
    for (const [index, name] of ['slow', 'fast'].entries()) {
      const base = center + (index === 0 ? 183 : 256) * progress;
      const shift = Math.max(0, elapsed - 1.3);
      let path = '';
      for (let x = 936; x <= 1918; x += 3) {
        const recorded = recordingTime(Math.min(x, end));
        const phase = recorded + (x - Math.min(x, end)) / rate - shift;
        const whole = displacement(phase);
        const part = component(phase, index);
        const y = base - (whole + (part - whole) * progress);
        path += `${x === 936 ? 'M' : 'L'}${x} ${y.toFixed(2)}`;
      }
      set(name, 'd', path);
      set(name, 'opacity', ease(elapsed / 0.3));
    }
  }

  return {
    setup(api) {
      parts = Object.fromEntries(names.map(name => [
        name, api.slide.querySelector('#why-constituents-' + name)
      ]));
      step = 1;
      entry = { x: firstStop, time: 0 };

    },

    step(n, api) {
      const time = api.stepStarted || 0;
      if (n === 2 && step === 1) {
        entry = { x: introductory(time), time };
      }
      if (n === 3 && step === 1) {
        entry = { x: start, time: 0 };
      }
      if (n === 1) entry = { x: firstStop, time: 0 };

      step = n;
    },

    draw(api, t) {
      if (!parts) return;
      const elapsed = Math.max(0, t - (api.stepStarted || 0));
      const x = step === 1 ? introductory(t) : Math.min(end, entry.x + rate * (t - entry.time));
      if (step === 1) entry = { x, time: t };
      drawGauge(t, x);
      drawRecord(x, t);
      set('flags', 'opacity', step >= 2 ? 1 : 0);
      set('ruler', 'opacity', step >= 2 ? 1 : 0);
      for (const day of [15, 29]) {
        const distance = x - (start + 40 * day);
        set('day-' + day, 'opacity', step >= 2 ? ease((distance + 60) / 60) : 0);
      }
      if (step === 3 && x >= end) {
        const finish = entry.time + (end - entry.x) / rate;
        drawWaves(Math.min(elapsed, t - finish));
      } else {
        for (const name of ['slow', 'fast', 'tracks']) set(name, 'opacity', 0);
      }
    },

    dispose() {
      parts = null;
    }
  };
})());

