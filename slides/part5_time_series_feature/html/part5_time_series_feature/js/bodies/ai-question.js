(() => {
  const prefix = '#ai-question-';
  const packetSpeed = 112;
  const period = 345;
  const waveformSpeed = 48;
  const spinSpeed = 108;
  const stagingPeriod = 5.5;

  let ui;
  let stage = 0;
  let stageStarted = 0;
  let rankStarted = null;

  // These are screen offsets in a repeating schematic stroke. The trace has no
  // axes or quantities, and the dashed continuation shares its phase with the
  // live stroke. The engine report has its own fixed scale in the drawing.
  const sampleShape = [
    [0, 0], [16, -3], [33, -9], [49, -7], [62, 1], [78, 9],
    [96, 5], [114, -3], [133, 0], [148, 7], [160, 4], [173, -13],
    [184, -22], [196, -14], [207, 4], [221, 14], [237, 9], [253, -4],
    [269, -10], [285, -5], [299, 5], [313, 8], [330, 3], [345, 0],
  ];

  function tracePath(left, right, baseline, offset) {
    const first = Math.floor((left + offset) / period) * period - offset;
    const pieces = [];
    for (let at = first - period; at <= right + period; at += period) {
      sampleShape.forEach(([dx, dy], index) => {
        if (index === 0 && pieces.length > 0) {
          return;
        }
        pieces.push((pieces.length ? 'L' : 'M') + (at + dx) + ' ' + (baseline + dy));
      });
    }
    return pieces.join(' ');
  }

  function packet(node, route, age, phase, travel) {
    const run = (age * packetSpeed + phase) % travel;
    let remaining = run;
    for (let i = 1; i < route.length; i++) {
      const [x0, y0] = route[i - 1];
      const [x1, y1] = route[i];
      const length = Math.hypot(x1 - x0, y1 - y0);
      if (remaining <= length) {
        const u = remaining / length;
        node.setAttribute('cx', x0 + u * (x1 - x0));
        node.setAttribute('cy', y0 + u * (y1 - y0));
        node.setAttribute('opacity', Math.min(1, run / 22, (travel - run) / 22));
        return;
      }
      remaining -= length;
    }
    node.setAttribute('opacity', 0);
  }

  function measure(route) {
    return route.slice(1).reduce((total, point, i) => total
      + Math.hypot(point[0] - route[i][0], point[1] - route[i][1]), 0);
  }

  const entryRoute = [[515, 427], [589, 427]];
  const upperRoute = [[589, 427], [622, 423], [646, 405], [696, 361], [721, 352], [1036, 352]];
  const lowerRoute = [[589, 427], [622, 431], [648, 451], [701, 500], [731, 517],
    [751, 520], [935, 520], [951, 527], [956, 548], [956, 582]];
  const entryLength = measure(entryRoute);
  const upperLength = measure(upperRoute);
  const lowerLength = measure(lowerRoute);

  const spots = [[765, 732], [974, 706], [1184, 744]];
  // A schematic exchange of positions. The three machines remain separate as
  // they cross, with temporary lift into the open space over the risers.
  const sequences = [
    [0, 1, 2], [1, 0, 2], [2, 0, 1], [2, 1, 0], [1, 2, 0], [0, 2, 1], [0, 1, 2],
  ];
  const smooth = (u) => u * u * (3 - 2 * u);

  function stageEngines(age) {
    const cycle = Math.floor(age / stagingPeriod) % (sequences.length - 1);
    const fraction = (age % stagingPeriod) / stagingPeriod;
    const u = smooth(Math.min(1, Math.max(0, (fraction - 0.51) / 0.35)));

    ui.engines.forEach((engine, i) => {
      const from = sequences[cycle][i];
      const to = sequences[cycle + 1][i];
      const [x, y] = spots[from];
      const [tx, ty] = spots[to];
      const excursion = to === from ? 0 : (to > from ? 112 : 0);
      const lift = Math.sin(Math.PI * u) * excursion;
      engine.setAttribute('transform',
        'translate(' + (x + (tx - x) * u) + ' ' + (y + (ty - y) * u - lift) + ') scale(.84)');
      ui.rotors[i].setAttribute('transform', 'rotate(' + (age * spinSpeed + i * 36) + ' 16 -45)');
    });
  }

  function reveal(node, visible) {
    node.setAttribute('visibility', visible ? 'visible' : 'hidden');
  }

  Scene.register('ai-question', {
    setup(api) {
      const get = (name) => api.slide.querySelector(prefix + name);
      const names = ['first-engine', 'second-engine', 'third-engine'];
      ui = {
        input: get('input-trace'),
        forecast: get('forecast-trace'),
        extension: get('forecast-dashes'),
        forecastGroup: get('forecast-region'),
        rankingGroup: get('ranking-region'),
        rejoinGroup: get('rejoin-region'),
        later: ['risk-name', 'schematic-name', 'ranking-scale', 'sample-low'].map(get),
        inPacket: get('sample-in'),
        upperPacket: get('sample-top'),
        lowerPacket: get('sample-low'),
        engines: names.map(get),
        rotors: names.map((name) => get(name + '-rotor')),
      };
      stage = 0;
      stageStarted = 0;
      rankStarted = null;
    },

    step(n, api) {
      if (n === stage) {
        return;
      }
      stage = n;
      stageStarted = api.stepStarted;
      if (n >= 2 && rankStarted === null) {
        rankStarted = stageStarted;
      }
      reveal(ui.forecastGroup, n >= 1);
      reveal(ui.rankingGroup, n >= 1); // the waiting podium stands there, pale, from the first step
      ui.rankingGroup.setAttribute('opacity', n >= 2 ? 1 : 0.35);
      ui.later.forEach((node) => node.setAttribute('visibility', n >= 2 ? 'inherit' : 'hidden'));
      reveal(ui.rejoinGroup, n >= 4);
    },

    draw(api, t) {
      const offset = t * waveformSpeed % period;
      ui.input.setAttribute('d', tracePath(115, 507, 427, offset));
      if (stage >= 1) {
        const forecastPath = tracePath(1044, 1732, 352, offset);
        ui.forecast.setAttribute('d', forecastPath);
        ui.extension.setAttribute('d', forecastPath);
        packet(ui.inPacket, entryRoute, t, 0, entryLength);
        packet(ui.upperPacket, upperRoute, t, 30, upperLength);
      }
      if (stage === 1) stageEngines(0);
      if (stage >= 2) {
        packet(ui.lowerPacket, lowerRoute, t, 58, lowerLength);
        stageEngines(Math.max(0, t - rankStarted));
      }
      if (stage >= 4) {
        ui.rejoinGroup.setAttribute('opacity', Math.min(1, (t - stageStarted) / 0.45));
      }
    },

    dispose() {
      ui = null;
    },
  });
})();
