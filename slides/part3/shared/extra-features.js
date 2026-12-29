(() => {
  'use strict';
  const slide = document.querySelector('.extension-slide');
  const { slideId, feature, scene } = slide.dataset;
  const blue = '#14578d', amber = '#9a480a';
  const mean = values => values.reduce((sum, x) => sum + x, 0) / values.length;
  const rms = values => Math.sqrt(mean(values.map(x => x * x)));
  const variance = values => {
    const center = mean(values);
    return mean(values.map(x => (x - center) ** 2));
  };
  const diff = values => values.slice(1).map((x, i) => x - values[i]);
  const fixed = x => Number.isFinite(x) ? x.toFixed(2) : 'undefined';
  function quantile(values, p) {
    const sorted = [...values].sort((a, b) => a - b);
    const pos = p * (sorted.length - 1);
    return sorted[Math.floor(pos)] * (1 - pos % 1) + sorted[Math.ceil(pos)] * (pos % 1);
  }
  const mobility = values => Math.sqrt(variance(diff(values)) / variance(values));

  const ordinalPattern = (values, i) =>
    [0, 1, 2].sort((a, b) => values[i + a] - values[i + b] || a - b).join('');

  function ordinalEntropy(values) {
    const counts = new Map();
    for (let i = 0; i < values.length - 2; i++) {
      const pattern = ordinalPattern(values, i);
      counts.set(pattern, (counts.get(pattern) || 0) + 1);
    }
    return -[...counts.values()].reduce((sum, count) => {
      const p = count / (values.length - 2);
      return sum + p * Math.log(p);
    }, 0) / Math.log(6);
  }

  function compareLag(a, b) {
    const ma = mean(a), mb = mean(b);
    const covariance = mean(a.map((x, i) => (x - ma) * (b[i] - mb)));
    return covariance / Math.sqrt(variance(a) * variance(b));
  }

  function makeNoise() {
    let seed = 41231;
    return () => {
      seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0;
      return seed / 4294967296;
    };
  }
  const random = makeNoise();
  const windowSize = 96, travel = 192, length = windowSize + travel;
  const indices = Array.from({length}, (_, i) => i);
  const sine = (n, period) => Math.sin(2 * Math.PI * n / period);
  const noise = indices.map(() => random() * 2 - 1);
  const vibration = indices.map(n => .65 * sine(n, 24) + .12 * noise[n]);
  const ringdown = indices.map(n => {
    const age = ((n - 38) % 72 + 72) % 72;
    return Math.exp(-age / 5) * Math.cos(age * 1.6);
  });
  const emg = indices.map(n => (.17 + .83 * Math.max(0, sine(n, 80))) * noise[n]);
  const pattern = indices.map(n => [.05, .65, .96, .31, -.18, -.87, -.56, -.31][n % 8] + .001 * noise[n]);
  const periodic = n => .78 * sine(n, 24) + .23 * sine(n, 8);

  const configs = {
    'robust-spread': {
      slider: [0, 6, .1, 4], limits: [-7, 7],
      build: amount => [vibration, vibration.map((x, n) => x + (n === 52 ? amount : 0))],
      metrics(x) {
        const median = quantile(x, .5);
        const mad = quantile(x.map(v => Math.abs(v - median)), .5);
        return 'RMS ' + fixed(rms(x)) + ' · MAD ' + fixed(mad) + ' · IQR ' + fixed(quantile(x, .75) - quantile(x, .25));
      },
      flags: (_, start, amount) => amount > 0 ? [52 - start] : []
    },
    tkeo: {
      slider: [0, 3, .1, 2], limits: [-4.5, 4.5],
      build: amount => [vibration, vibration.map((x, i) => x + amount * ringdown[i])],
      energy: x => x.slice(1, -1).map((v, i) => v ** 2 - x[i] * x[i + 2]),
      metrics(x) {
        const values = this.energy(x);
        return 'Peak Ψ ' + fixed(Math.max(...values)) + ' · RMS Ψ ' + fixed(rms(values));
      },
      flags(x) {
        const values = this.energy(x);
        const peak = Math.max(...values);
        return [values.indexOf(peak) + 1];
      }
    },
    hjorth: {
      slider: [0, 1.5, .05, .8], limits: [-1.7, 1.7],
      build: amount => [
        indices.map(n => sine(n, 24)),
        indices.map(n => (sine(n, 24) + amount * sine(n, 6)) / Math.sqrt(1 + amount ** 2))
      ],
      metrics(x) {
        const mob = mobility(x);
        return 'Activity ' + fixed(variance(x)) + ' · Mobility ' + fixed(mob) + ' · Complexity ' + fixed(mobility(diff(x)) / mob);
      }
    },
    'derivative-activity': {
      slider: [0, .8, .025, .2], limits: [-1.2, 2.5],
      build: () => [emg, emg.map(x => x + 1.2)],
      metrics(x, threshold) {
        const slopes = diff(x);
        const strong = slopes.map(s => Math.abs(s) > 1e-12 && Math.abs(s) + 1e-12 >= threshold);
        const reversals = slopes.filter((s, i) => i && strong[i] && strong[i - 1] && s * slopes[i - 1] < 0);
        return 'WL ' + fixed(slopes.reduce((sum, v) => sum + Math.abs(v), 0)) + ' · SSC ' + reversals.length +
          ' · WAMP ' + slopes.filter(v => Math.abs(v) + 1e-12 >= threshold).length;
      },
      flags: (x, _, threshold) => diff(x).flatMap((v, i) => Math.abs(v) + 1e-12 >= threshold ? [i + 1] : [])
    },
    entropy: {
      slider: [0, 1, .05, 1], limits: [-1.2, 1.2],
      build(amount) {
        // Shuffle inside the displayed window so each comparison has identical sample magnitudes.
        return (start) => {
          const original = pattern.slice(start, start + windowSize);
          const shuffled = [...original], next = makeNoise();
          for (let i = shuffled.length - 1; i > 0; i--) {
            const j = Math.floor(next() * (i + 1));
            if (next() < amount) [shuffled[i], shuffled[j]] = [shuffled[j], shuffled[i]];
          }
          return [original, shuffled];
        };
      },
      metrics: x => 'Permutation H ' + fixed(ordinalEntropy(x)),
      flags: (_, start) => {
        const first = (start * 2) % (windowSize - 2);
        return [first, first + 1, first + 2];
      }
    },
    autocorrelation: {
      slider: [0, 48, 1, 24], limits: [-1.2, 1.2],
      build: lag => [indices.map(periodic), indices.map(n => periodic(n - lag))],
      metrics(x) {
        const magnitudes = x.map(Math.abs);
        return 'MAV ' + fixed(mean(magnitudes)) +
          ' · LOG ' + fixed(Math.exp(mean(magnitudes.map(m => Math.log(Math.max(m, .01))))));
      }
    }
  };

  function plot(canvas, samples, limits, color, markers, overlay, bars = false) {
    Slide.fitCanvas(canvas);
    const ctx = canvas.getContext('2d');
    const w = canvas.width, h = canvas.height;
    const scale = w / Math.max(1, canvas.clientWidth);
    const fontSize = Math.max(12, Math.min(24, canvas.clientWidth / 36)) * scale;
    const left = fontSize * 2.5, right = w - 8 * scale, pad = fontSize * .65;
    const x = n => left + n * (right - left) / (samples.length - 1);
    const y = v => pad + (limits[1] - v) * (h - pad * 2) / (limits[1] - limits[0]);
    ctx.clearRect(0, 0, w, h);
    ctx.font = fontSize + 'px system-ui';
    ctx.textBaseline = 'middle';
    [limits[1], 0, limits[0]].forEach(value => {
      ctx.beginPath();
      ctx.moveTo(left, y(value));
      ctx.lineTo(right, y(value));
      ctx.strokeStyle = value === 0 ? '#8093a8' : '#d7e3ed';
      ctx.stroke();
      ctx.fillStyle = '#334155';
      ctx.fillText(Number(value.toPrecision(2)).toString(), 2 * scale, y(value));
    });
    function line(values, stroke, dashed) {
      ctx.beginPath();
      values.forEach((v, i) => {
        const at = bars ? left + (i + .435) * (right - left) / values.length : x(i);
        if (i) ctx.lineTo(at, y(v));
        else ctx.moveTo(at, y(v));
      });
      ctx.strokeStyle = stroke;
      ctx.lineWidth = (dashed ? 1 : 2) * scale;
      ctx.setLineDash(dashed ? [4 * scale, 3 * scale] : []);
      ctx.stroke();
      ctx.setLineDash([]);
    }
    if (bars) {
      ctx.fillStyle = color;
      const step = (right - left) / samples.length;
      samples.forEach((v, i) => ctx.fillRect(left + i * step, y(v), step * .87, y(0) - y(v)));
    } else {
      line(samples, color, false);
    }
    if (overlay) line(overlay, blue, true);
    ctx.fillStyle = amber;
    markers.filter(i => i >= 0 && i < samples.length).forEach(i => {
      ctx.beginPath();
      ctx.arc(x(i), y(samples[i]), 3 * scale, 0, 2 * Math.PI);
      ctx.fill();
    });
  }


  function histogram(values, low, high, bins = 22) {
    const counts = Array(bins).fill(0);
    values.forEach(v => {
      const i = Math.floor((v - low) / (high - low) * bins);
      if (i >= 0 && i < bins) counts[i]++;
    });
    return counts.map(count => count / values.length);
  }

  function kurtosis(values) {
    const center = mean(values), spread = variance(values);
    return mean(values.map(x => (x - center) ** 4)) / spread ** 2;
  }

  const gaussianRandom = makeNoise();
  const gaussian = indices.map(() => Math.sqrt(-2 * Math.log(Math.max(1e-12, gaussianRandom()))) *
    Math.cos(2 * Math.PI * gaussianRandom()));
  configs.kurtosis = {
    limits: [-9, 9],
    build: fault => [gaussian, gaussian.map((x, i) => fault ? .42 * x + 7 * ringdown[i] : x)],
    metrics: x => 'K ' + fixed(kurtosis(x)) + ' · Excess ' + fixed(kurtosis(x) - 3) +
      ' · Crest ' + fixed(Math.max(...x.map(Math.abs)) / rms(x)),
    flags(x) {
      const center = mean(x), limit = 3 * Math.sqrt(variance(x));
      return x.flatMap((v, i) => Math.abs(v - center) > limit ? [i] : []);
    }
  };

  const diagnostics = {
    'robust-spread': {
      distribution: 'Amplitude distribution', history: 'Rolling RMS and MAD',
      observe: x => rms(x),
      reference(x) {
        const median = quantile(x, .5);
        return quantile(x.map(v => Math.abs(v - median)), .5);
      }
    },
    tkeo: {
      distribution: 'Instantaneous Ψ[n]', history: 'Rolling peak Ψ',
      observe: x => Math.max(...configs.tkeo.energy(x))
    },
    hjorth: {
      distribution: 'First difference Δx', history: 'Rolling mobility',
      observe: mobility
    },
    'derivative-activity': {
      distribution: 'Adjacent steps |Δx|', history: 'Rolling WAMP',
      observe: (x, threshold) => diff(x).filter(v => Math.abs(v) + 1e-12 >= threshold).length
    },
    entropy: {
      distribution: 'Ordinal patterns', history: 'Rolling permutation H',
      observe: ordinalEntropy
    },
    autocorrelation: {
      distribution: 'Amplitude distribution', history: 'Correlation by lag (0–48)'
    },
    kurtosis: {
      distribution: 'Standardized amplitudes', history: 'Rolling raw K',
      observe: kurtosis
    }
  };

  function studioDistribution(samples, limits) {
    if (feature === 'tkeo') return configs.tkeo.energy(samples);
    if (feature === 'hjorth') return diff(samples);
    if (feature === 'derivative-activity') return diff(samples).map(Math.abs);
    if (feature === 'entropy') {
      const keys = ['012', '021', '102', '120', '201', '210'];
      const counts = keys.map(() => 0);
      for (let i = 0; i < samples.length - 2; i++) {
        counts[keys.indexOf(ordinalPattern(samples, i))]++;
      }
      return counts.map(count => count / (samples.length - 2));
    }
    if (feature === 'kurtosis') {
      const center = mean(samples), sd = Math.sqrt(variance(samples));
      return histogram(samples.map(x => (x - center) / sd), -5, 5);
    }
    return histogram(samples, ...limits);
  }

  function demoAmount(config, progress) {
    const [min, max, step] = config.slider;
    const rise = Math.max(0, Math.min(1, (progress - .12) / .58));
    const fraction = feature === 'autocorrelation' ? rise * .5 : rise;
    const level = feature === 'derivative-activity' ? 1 - fraction : fraction;
    return Number((min + Math.round((max - min) * level / step) * step).toFixed(4));
  }

  function waveform() {
    const [trace, distribution, history] = slide.querySelectorAll('canvas');
    const illustration = slide.querySelector('.studio-source svg');
    const metrics = slide.querySelector('.studio-metrics');
    const parameter = slide.querySelector('#parameter');
    const baseline = slide.querySelector('.studio-overlay input');
    const speed = slide.querySelector('#speed');
    const automatic = slide.querySelector('.studio-auto input');
    const value = slide.querySelector('.parameter-value');
    const config = configs[feature], diagnostic = diagnostics[feature];
    if (['kurtosis', 'tkeo', 'hjorth', 'entropy'].includes(feature)) {
      illustration.setAttribute('viewBox', '255 0 330 306');
    }
    if (config.slider) {
      const [min, max, step, initial] = config.slider;
      Object.assign(parameter, {min, max, step, value: initial});
    }
    slide.querySelector('.studio-distribution').textContent = diagnostic.distribution;
    slide.querySelector('.studio-history').textContent = diagnostic.history;
    let cursor = 0, lastTime = -1, previousStart, previousAmount, data, injection = -1, force = true;
    let previousWidth, previousHeight;
    let repaint = () => {};
    const markDirty = () => { force = true; repaint(); };
    function useManualValue() {
      if (automatic) automatic.checked = false;
      markDirty();
    }
    parameter.addEventListener('input', useManualValue);
    parameter.addEventListener('change', useManualValue);
    automatic?.addEventListener('change', markDirty);
    baseline.addEventListener('change', markDirty);
    slide.querySelector('.studio-inject')?.addEventListener('click', () => {
      injection = previousStart + windowSize - 1;
      markDirty();
    });

    Slide.start(slideId, {
      seconds: 16,
      loop: true,
      playOnReturn: true,
      still: 11,
      draw(t, _, dt) {
        const extent = feature === 'robust-spread' ? 48 : travel;
        if (!dt && t !== lastTime) {
          cursor = t / 16 * extent;
          injection = -1;
        }
        if (dt) {
          const next = cursor + dt * extent / 16 * Number(speed?.value || 1);
          if (next >= extent) injection = -1;
          cursor = next % extent;
        }
        lastTime = t;
        const start = Math.min(extent, Math.floor(cursor));
        if (automatic?.checked) parameter.value = demoAmount(config, start / extent);
        const amount = Number(parameter.value);
        repaint = () => this.draw(t, slide, 0);
        if (!force && start === previousStart && amount === previousAmount &&
            trace.clientWidth === previousWidth && trace.clientHeight === previousHeight) return;
        if (amount !== previousAmount) data = config.build(amount);
        previousStart = start;
        previousAmount = amount;
        previousWidth = trace.clientWidth;
        previousHeight = trace.clientHeight;
        force = false;
        if (value) value.textContent = parameter.value;

        function windowAt(at) {
          const level = automatic?.checked ? demoAmount(config, at / extent) : amount;
          const source = level === amount ? data : config.build(level);
          const pair = typeof source === 'function' ? source(at) :
            source.map(samples => samples.slice(at, at + windowSize));
          if (injection >= 0) {
            pair[1] = pair[1].map((v, i) => {
              const age = at + i - injection;
              return age < 0 ? v : v + 8 * (-.55) ** age;
            });
          }
          return { pair, level };
        }
        const { pair: [reference, active] } = windowAt(start);
        const end = start + active.length - 1;
        const markers = config.flags?.(active, start, amount) || [];
        if (feature === 'kurtosis' || feature === 'tkeo') {
          illustration.innerHTML = bearing(end, amount > 0, injection);
        } else if (feature === 'entropy') {
          illustration.innerHTML = ordinalScene(active, markers[0]);
        } else if (feature === 'hjorth') {
          illustration.innerHTML = phasors(end, amount);
        } else {
          illustration.innerHTML = analogies[feature](feature === 'autocorrelation' ? amount / 12 : (end / 12) % 8);
        }
        const limits = feature === 'robust-spread' ? [-1, Math.max(1, Math.ceil(amount + .8))] :
          feature === 'kurtosis' && injection >= 0 ? [-15, 15] : config.limits;
        plot(trace, active, limits, amber, markers, baseline.checked ? reference : null);
        metrics.textContent = feature === 'autocorrelation' ?
          'ρ ' + fixed(compareLag(reference, active)) + ' · ' + config.metrics(reference) :
          config.metrics(active, amount);

        const currentDist = studioDistribution(active, limits);
        const baselineDist = studioDistribution(reference, limits);
        const signed = feature === 'tkeo' || feature === 'hjorth';
        const distributionMin = signed ? Math.min(0, ...currentDist, ...baselineDist) : 0;
        const distributionMax = Math.max(.01, ...currentDist, ...baselineDist);
        const distLimits = feature === 'entropy' ? [0, .5] :
          [distributionMin * 1.1, distributionMax * 1.1];
        plot(distribution, currentDist, distLimits, amber, [], baseline.checked ? baselineDist : null, !signed);

        if (feature === 'autocorrelation') {
          const curve = Array.from({length: 49}, (_, lag) =>
            compareLag(reference, reference.map((_, i) => periodic(start + i - lag))));
          plot(history, curve, [-1, 1], amber, [amount]);
        } else {
          const historyPairs = Array.from({length: 24}, (_, i) => windowAt(Math.max(0, start - (23 - i) * 3)));
          const activeHistory = historyPairs.map(({pair: [, a], level}) => diagnostic.observe(a, level));
          const baselineHistory = historyPairs.map(({pair: [r, a], level}) => diagnostic.reference ?
            diagnostic.reference(a) : diagnostic.observe(r, level));
          const showReference = baseline.checked || !!diagnostic.reference;
          const historyLimits = feature === 'derivative-activity' ? [0, windowSize - 1] :
            feature === 'entropy' ? [0, 1] :
            [0, Math.max(feature === 'kurtosis' ? 6 : .25, ...activeHistory, ...baselineHistory) * 1.1];
          plot(history, activeHistory, historyLimits, amber, [], showReference ? baselineHistory : null);
        }
      }
    });
  }

  const rect = (x, y, w, h, color, radius = 6) =>
    '<rect x="' + x + '" y="' + y + '" width="' + w + '" height="' + h + '" rx="' + radius + '" fill="' + color + '"/>';
  const label = (x, y, words) => '<text x="' + x + '" y="' + y +
    '" text-anchor="middle" fill="#17324d" font-size="26" font-family="system-ui" font-weight="650">' + words + '</text>';
  const circle = (x, y, r, fill) => '<circle cx="' + x + '" cy="' + y + '" r="' + r + '" fill="' + fill + '"/>';
  const route = (points, color, width) => '<polyline points="' + points +
    '" fill="none" stroke="' + color + '" stroke-width="' + width + '" stroke-linecap="round" stroke-linejoin="round"/>';
  const pale = '#d8e7f4';

  function ordinalScene(samples, start) {
    const pattern = ordinalPattern(samples, start);
    const heights = [samples[start], samples[start + 1], samples[start + 2]];
    const positions = [323, 420, 517];
    const points = heights.map((value, i) => [positions[i], 141 - value * 80]);
    return label(420, 30, 'Three marked samples') +
      route('282,141 558,141', '#a6b8c9', 2) +
      route(points.map(p => p.join(',')).join(' '), amber, 5) +
      points.map(([x, y]) => circle(x, y, 9, amber)).join('') +
      positions.map((x, i) => label(x, 251, 'n+' + i)).join('') +
      label(420, 290, 'Low to high: ' + pattern.split('').join(' → '));
  }

  function phasors(sample, amount) {
    function component(cx, radius, period, color, name) {
      const a = sample * 2 * Math.PI / period;
      const stopX = cx + radius * Math.cos(a), stopY = 143 - radius * Math.sin(a);
      return '<circle cx="' + cx + '" cy="143" r="58" fill="none" stroke="#a6b8c9" stroke-width="3"/>' +
        route(cx + ',143 ' + stopX + ',' + stopY, color, 5) + circle(stopX, stopY, 7, color) + label(cx, 243, name);
    }
    const norm = Math.sqrt(1 + amount ** 2);
    return label(420, 38, 'Two sine components') +
      component(335, 62 / norm, 24, blue, 'Slow') +
      component(505, 62 * amount / norm, 6, amber, 'Fast') +
      label(420, 291, 'Matched signal variance');
  }

  function bearing(sample, fault, injection) {
    const age = ((sample - 38) % 72 + 72) % 72;
    const angle = Math.PI / 2 + age * (2 * Math.PI / 8) / 72;
    const shaft = sample * .047;
    const cx = 420, cy = 142;
    const pulse = fault ? Math.exp(-age / 6) : 0;
    const manual = injection >= 0 ? Math.exp(-Math.max(0, sample - injection) / 6) : 0;
    const flash = Math.max(pulse, manual);
    let art = '<defs><linearGradient id="race" x2="1" y2="1"><stop stop-color="#8299b2"/><stop offset=".55" stop-color="#334b63"/><stop offset="1" stop-color="#69839e"/></linearGradient><radialGradient id="steel" cx=".33" cy=".29"><stop stop-color="#f8fafc"/><stop offset=".46" stop-color="#b7c8d9"/><stop offset="1" stop-color="#465f79"/></radialGradient></defs>';
    art += circle(cx, cy, 122, 'url(#race)') + circle(cx, cy, 99, '#e6eef6');
    art += '<circle cx="420" cy="142" r="77" fill="none" stroke="#63798f" stroke-width="3" stroke-dasharray="8 7" transform="rotate(' + (angle * 180 / Math.PI) + ' 420 142)"/>';
    for (let i = 0; i < 8; i++) {
      const a = angle + i * Math.PI / 4;
      art += circle(cx + 77 * Math.cos(a), cy + 77 * Math.sin(a), 18, 'url(#steel)');
    }
    art += circle(cx, cy, 54, 'url(#race)') + circle(cx, cy, 35, '#223b56') +
      '<path d="M399 142H441" stroke="#a9defe" stroke-width="6" stroke-linecap="round" transform="rotate(' + shaft * 180 / Math.PI + ' 420 142)"/>';
    if (fault) art += '<path d="M406 240l7 11 5-4 7 8 9-15z" fill="#ad2145"/>';
    if (flash > .03) {
      art += '<circle cx="420" cy="240" r="' + (9 + 47 * (1 - flash)) +
        '" fill="none" stroke="#b45309" stroke-width="5" opacity="' + flash + '"/>';
    }
    return art + label(420, 294, fault ? 'Outer race spall' : 'Healthy bearing');
  }

  const analogies = {
    kurtosis(t) {
      const ocean = Array.from({length: 80}, (_, i) =>
        (45 + i * 4.4) + ',' + (154 + 23 * sine(i - t * 16, 28))).join(' ');
      const turn = 35 * Math.sin(Math.PI * (t % 2.5) / 2.5);
      const hit = (t % 2.5) < .24;
      return route(ocean, blue, 6) + label(220, 250, 'Calm ocean swell') +
        rect(550, 201, 202, 14, pale) +
        '<g transform="rotate(' + (-turn) + ' 558 155)">' + rect(558, 148, 135, 15, blue) +
        rect(676, 116, 41, 85, amber) + '</g>' +
        (hit ? circle(696, 202, 14, '#d4952b') : '') + label(652, 250, 'Hammer strike');
    },

    'robust-spread'(t) {
      const shift = t * 56;
      const boxes = Array.from({length: 13}, (_, i) => {
        const x = (i * 76 + shift) % 988 - 74;
        const tall = i === 5;
        const h = tall ? 126 : 38 + i % 3 * 7;
        return rect(x, 211 - h, tall ? 67 : 46, h, tall ? amber : blue);
      });
      return label(420, 43, 'The conveyor belt') + rect(0, 211, 840, 28, pale) +
        boxes.join('') + label(420, 280, 'Typical parcels and one oversized parcel');
    },
    tkeo(t) {
      const age = t % 3;
      const offset = 24 * Math.exp(-1.6 * age) * Math.sin(26 * age);
      const hammerX = 277 + 48 * Math.max(0, 1 - age * 6);
      return label(420, 42, 'Strike and ring-down') + rect(hammerX - 107, 129, 117, 17, blue) +
        rect(hammerX - 14, 109, 31, 57, blue) +
        '<g transform="rotate(' + offset + ' 420 67)"><path d="M366 175 Q390 144 390 114 Q390 77 420 77 Q450 77 450 114 Q450 144 474 175Z" fill="#b66a12"/>' +
        circle(420, 181, 10, amber) + '</g>' +
        [0, 1, 2].map(i => {
          const radius = 32 + 38 * (age + i * .5);
          return '<circle cx="443" cy="140" r="' + radius + '" fill="none" stroke="#9a480a" stroke-width="3" opacity="' +
            (.44 * Math.exp(-1.6 * (age + i * .5))) + '"/>';
        }).join('') + label(420, 275, 'The oscillation decays after each strike');
    },
    hjorth(t) {
      return [[220, .55, blue, 'Steady swing'], [620, .9, amber, 'Driven swing']].map(([x, rate, color, name], i) => {
        const angle = 26 * sine(t * rate, 1) + i * 8 * sine(t, .44);
        return rect(x - 135, 47, 270, 10, pale) +
          '<g transform="rotate(' + angle + ' ' + x + ' 53)">' +
          rect(x - 3, 54, 6, 133, color) + circle(x, 194, 31, color) + '</g>' +
          label(x, 267, name);
      }).join('');
    },
    'derivative-activity'(t) {
      const paths = [[130, 122, 136, 119, 129, 122, 130], [215, 150, 230, 160, 236, 146, 214]];
      const phase = (t / 8) * 6;
      return paths.map((ys, i) => {
        const x = n => 79 + 110 * n;
        const j = Math.min(5, Math.floor(phase)), f = Math.min(1, phase - j);
        return route(ys.map((y, n) => x(n) + ',' + y).join(' '), i ? amber : blue, 6) +
          circle(x(j + f), ys[j] + f * (ys[j + 1] - ys[j]), 12, i ? amber : blue);
      }).join('') + label(420, 53, 'Same horizontal span, different travel') +
        label(420, 280, 'The jagged route adds longer steps');
    },
    entropy(t) {
      const beat = Math.floor(t * 3) % 6;
      return [[1, 2, 3, 4, 1, 2, 3, 4], [1, 4, 2, 4, 3, 1, 2, 3]].map((steps, row) => {
        const y = 90 + row * 143;
        return label(420, y - 61, row ? 'Shuffled' : 'Repeating') + steps.map((strength, i) =>
          rect(90 + i * 86, y - strength * 12, 56, strength * 15, i >= beat && i < beat + 3 ? amber : blue)
        ).join('');
      }).join('');
    },
    autocorrelation(t) {
      const lag = (t / 8) * 200;
      const marks = (y, offset, color) => Array.from({length: 7}, (_, i) =>
        rect(38 + i * 100 + offset, y, 29, 39, color)).join('');
      return label(420, 43, 'Fixed stencil') + marks(62, 0, blue) +
        label(420, 160, 'Sliding copy') + marks(183, lag, amber) +
        label(420, 275, 'Shift: ' + (lag / 100).toFixed(1) + ' repeats');
    }
  };

  if (scene === 'why') Slide.start(slideId);
  if (scene === 'signal') waveform();
  if (scene === 'analogy') {
    const svg = slide.querySelector('svg');
    Slide.start(slideId, {
      seconds: 8,
      loop: true,
      playOnReturn: true,
      still: 4,
      draw: t => { svg.innerHTML = analogies[feature](t); }
    });
  }
})();
