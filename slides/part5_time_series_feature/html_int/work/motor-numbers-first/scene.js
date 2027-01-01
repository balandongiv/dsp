(function () {
  'use strict';

  var SLIDE_ID = 'motor-numbers-first';
  var SVG_NS = 'http://www.w3.org/2000/svg';

  var WIN_X0 = 408;
  var WIN_W = 1390;
  var VISIBLE_SAMPLES = 900;
  var PX_PER_SAMPLE = WIN_W / VISIBLE_SAMPLES;
  var SCROLL_PX_PER_SEC = 280;
  var ROLLER_RADIUS = 14;

  var Y_LIMIT = 19;
  var Y_SCALE = 32 / 18;
  var ROW_CY = [458, 548, 638];
  var COL_X = [935, 1285, 1635];
  var BRACKET_X0 = 416;
  var PULSE_CYCLE = 8.0;

  var state = null;

  function idxToX(i) {
    return WIN_X0 + i * PX_PER_SAMPLE;
  }

  function valToY(cy, v) {
    var clamped = v < -Y_LIMIT ? -Y_LIMIT : (v > Y_LIMIT ? Y_LIMIT : v);
    return cy - clamped * Y_SCALE;
  }

  function computeFeatures(arr) {
    if (!arr || !arr.length) return null;
    var n = arr.length;
    var sum = 0;
    var sumSq = 0;
    var peak = 0;
    for (var i = 0; i < n; i++) {
      var v = arr[i];
      sum += v;
      sumSq += v * v;
      var av = v < 0 ? -v : v;
      if (av > peak) peak = av;
    }
    var mean = sum / n;
    var rms = Math.sqrt(sumSq / n);
    var m2 = 0;
    var m4 = 0;
    for (var j = 0; j < n; j++) {
      var d = arr[j] - mean;
      var d2 = d * d;
      m2 += d2;
      m4 += d2 * d2;
    }
    m2 /= n;
    m4 /= n;
    var k = m2 > 0 ? m4 / (m2 * m2) : 0;
    var cf = rms > 0 ? peak / rms : 0;
    return {
      rms: rms,
      k: k,
      cf: cf,
      values: [
        rms.toFixed(2),
        Math.abs(k - 3) < 0.5 ? k.toFixed(2) : k.toFixed(1),
        cf.toFixed(1)
      ]
    };
  }

  function buildTracePath(arr, cy) {
    if (!arr || !arr.length) return { d: '', recordW: WIN_W };
    var n = arr.length;
    var recordW = idxToX(n) - WIN_X0;
    var totalW = recordW + WIN_W;
    var colW = 3;
    var parts = [];
    for (var px = 0; px <= totalW; px += colW) {
      var s0 = Math.floor(px / PX_PER_SAMPLE);
      var s1 = Math.floor((px + colW) / PX_PER_SAMPLE);
      if (s1 <= s0) s1 = s0 + 1;
      var minV = Infinity;
      var maxV = -Infinity;
      for (var s = s0; s < s1; s++) {
        var v = arr[s % n];
        if (v < minV) minV = v;
        if (v > maxV) maxV = v;
      }
      var x = (WIN_X0 + px).toFixed(1);
      var yTop = valToY(cy, maxV).toFixed(1);
      var yBot = valToY(cy, minV).toFixed(1);
      parts.push((px === 0 ? 'M' : 'L') + x + ' ' + yTop + 'L' + x + ' ' + yBot);
    }
    return { d: '', parts: parts, recordW: recordW };
  }

  function buildGrid(group, cy) {
    if (!group) return;
    while (group.firstChild) group.removeChild(group.firstChild);
    var divisions = 10;
    var y1 = cy - 36;
    var y2 = cy + 36;
    for (var i = 1; i < divisions; i++) {
      var x = WIN_X0 + (WIN_W * i) / divisions;
      var line = document.createElementNS(SVG_NS, 'line');
      line.setAttribute('x1', x.toFixed(1));
      line.setAttribute('y1', String(y1));
      line.setAttribute('x2', x.toFixed(1));
      line.setAttribute('y2', String(y2));
      line.setAttribute('stroke', 'var(--sk-pale-border)');
      line.setAttribute('stroke-width', '1.5');
      line.setAttribute('opacity', '0.5');
      group.appendChild(line);
    }
  }

  function easeOutCubic(u) {
    var inv = 1 - u;
    return 1 - inv * inv * inv;
  }

  function setTextIfChanged(cell, text) {
    if (cell.lastText !== text) {
      cell.lastText = text;
      if (cell.val) cell.val.textContent = text;
    }
  }

  function setAttrIfChanged(cache, key, el, attr, val) {
    if (!el) return;
    if (cache[key] !== val) {
      cache[key] = val;
      el.setAttribute(attr, val);
    }
  }

  function updateFlapCell(cell, targetText, revealMode, elapsed, delay) {
    // revealMode: 0 = hidden ('–'), 1 = animating flip in, 2 = settled
    if (revealMode === 0) {
      setTextIfChanged(cell, '–');
      setAttrIfChanged(cell, 'leafOp', cell.leaf, 'opacity', '0');
      return;
    }
    if (revealMode === 2) {
      setTextIfChanged(cell, targetText);
      setAttrIfChanged(cell, 'leafOp', cell.leaf, 'opacity', '0');
      return;
    }

    var localT = elapsed - delay;
    var clicks = 3;
    var clickDur = 0.15;
    var totalDur = clicks * clickDur;

    if (localT <= 0) {
      setTextIfChanged(cell, '–');
      setAttrIfChanged(cell, 'leafOp', cell.leaf, 'opacity', '0');
      return;
    }

    if (localT >= totalDur) {
      setTextIfChanged(cell, targetText);
      setAttrIfChanged(cell, 'leafOp', cell.leaf, 'opacity', '0');
      return;
    }

    var clickIdx = Math.floor(localT / clickDur);
    var u = (localT - clickIdx * clickDur) / clickDur;
    var sy = Math.cos(u * Math.PI);
    var shown = (clickIdx === clicks - 1 && u >= 0.5) ? targetText : '–';
    setTextIfChanged(cell, shown);

    var op = (clickIdx === clicks - 1 && u > 0.85)
      ? ((1 - u) / 0.15).toFixed(2)
      : '0.95';
    setAttrIfChanged(cell, 'leafOp', cell.leaf, 'opacity', op);
    if (cell.leaf) {
      cell.leaf.setAttribute('transform', 'scale(1 ' + sy.toFixed(3) + ')');
    }
  }

  Scene.register(SLIDE_ID, {
    setup: function (api) {
      var root = api.slide;
      var q = function (suffix) {
        return root.querySelector('#' + SLIDE_ID + '-' + suffix);
      };

      var records = [null, null, null];
      if (typeof Signals !== 'undefined' && Signals) {
        records[0] = Signals.healthy || null;
        records[1] = Signals.early || null;
        records[2] = Signals.clipped || null;
      }

      var rows = [];
      for (var r = 0; r < 3; r++) {
        var rNum = r + 1;
        var grid = q('r' + rNum + '-grid');
        buildGrid(grid, ROW_CY[r]);

        var trace = q('trace-' + rNum);
        var built = buildTracePath(records[r], ROW_CY[r]);
        if (trace && built.d) {
          trace.setAttribute('d', built.d);
        }

        var feat = computeFeatures(records[r]);
        var cells = [];
        for (var c = 0; c < 3; c++) {
          var cNum = c + 1;
          cells.push({
            val: q('r' + rNum + '-c' + cNum + '-val'),
            leaf: q('r' + rNum + '-c' + cNum + '-leaf'),
            hi: q('r' + rNum + '-c' + cNum + '-hi'),
            lastText: '–',
            leafOp: '0',
            hiOp: '0'
          });
        }

        rows.push({
          trace: trace,
          recordW: built.recordW, parts: built.parts, block: -1,
          bracket: q('r' + rNum + '-bracket'),
          lamp: q('r' + rNum + '-lamp'),
          roller: q('r' + rNum + '-roller'),
          pulses: [
            q('r' + rNum + '-pulse-1'),
            q('r' + rNum + '-pulse-2'),
            q('r' + rNum + '-pulse-3')
          ],
          cells: cells,
          values: feat ? feat.values : ['–', '–', '–'],
          bracketStroke: '',
          lampFill: '',
          traceOp: ''
        });
      }

      state = {
        step: 1,
        rows: rows
      };
    },

    step: function (n, api) {
      if (!state) return;
      state.step = n;
    },

    draw: function (api, t, dt) {
      if (!state) return;

      var step = state.step;
      var stepStarted = typeof api.stepStarted === 'number' ? api.stepStarted : 0;
      var elapsed = Math.max(0, t - stepStarted);
      var rows = state.rows;

      // 1. Continuous synchronized trace streaming and roller rotation
      var wheelDeg = -((t * SCROLL_PX_PER_SEC) / ROLLER_RADIUS) * (180 / Math.PI);
      var wheelTf = 'rotate(' + (wheelDeg % 360).toFixed(1) + ')';

      for (var r = 0; r < 3; r++) {
        var row = rows[r];
        if (row.trace && row.recordW > 0) {
          var offset = (t * SCROLL_PX_PER_SEC) % row.recordW;
          var block = Math.floor(offset / 300); // only the visible part is drawn: a new piece every 300 px
          if (block !== row.block) {
            row.block = block;
            row.trace.setAttribute('d', row.parts.slice(block * 100, block * 100 + Math.ceil((WIN_W + 300) / 3) + 2).join('').replace(/^L/, 'M'));
          }
          row.trace.setAttribute('transform', 'translate(' + (-offset).toFixed(2) + ' 0)');
        }
        if (row.roller) {
          row.roller.setAttribute('transform', wheelTf);
        }

        // Subtle waveform visibility emphasis in Step 3 & 4 for row 3
        var traceOp = (r === 2 && step >= 3) ? '0.62' : '0.45';
        setAttrIfChanged(row, 'traceOp', row.trace, 'opacity', traceOp);

        // Lamp and bracket color per step
        var lampFill = 'var(--sk-blue-mid)';
        var bracketStroke = 'var(--sk-blue-line)';
        if (step === 2) {
          if (r === 1) {
            lampFill = 'var(--sk-accent)';
            bracketStroke = 'var(--sk-accent)';
          } else if (r === 2) {
            lampFill = 'var(--sk-pale-border)';
          }
        } else if (step >= 3 && r === 2) {
          lampFill = 'var(--sk-accent)';
          bracketStroke = 'var(--sk-accent)';
        }
        setAttrIfChanged(row, 'lampFill', row.lamp, 'fill', lampFill);
        setAttrIfChanged(row, 'bracketStroke', row.bracket, 'stroke', bracketStroke);
      }

      // 2. Bracket feed pulses travelling from left edge into the three readout columns
      var cycleU = (t % PULSE_CYCLE) / PULSE_CYCLE;
      for (var pr = 0; pr < 3; pr++) {
        var pRow = rows[pr];
        var rowActive = (step === 1) || (step === 4) || (step === 2 && pr < 2) || (step === 3 && pr === 2);
        var rowOffset = pr * 0.04;
        for (var pc = 0; pc < 3; pc++) {
          var pulseEl = pRow.pulses[pc];
          if (!pulseEl) continue;
          if (!rowActive) {
            pulseEl.setAttribute('opacity', '0');
            continue;
          }
          var startU = rowOffset + pc * 0.07;
          var travelDur = 0.34;
          var localU = (cycleU - startU) / travelDur;
          if (localU < 0 || localU > 1.25) {
            pulseEl.setAttribute('opacity', '0');
          } else if (localU <= 1) {
            var eased = easeOutCubic(localU);
            var px = BRACKET_X0 + (COL_X[pc] - BRACKET_X0) * eased;
            var op = localU < 0.12 ? localU / 0.12 : 0.92;
            pulseEl.setAttribute('cx', px.toFixed(1));
            pulseEl.setAttribute('opacity', op.toFixed(2));
          } else {
            // Brief settle and fade at the readout column
            var fade = 1 - (localU - 1) / 0.25;
            pulseEl.setAttribute('cx', String(COL_X[pc]));
            pulseEl.setAttribute('opacity', Math.max(0, fade * 0.92).toFixed(2));
          }
        }
      }

      // 3. Split-flap mechanical readouts and focused orange highlights
      for (var fr = 0; fr < 3; fr++) {
        var fRow = rows[fr];
        var mode = 0;
        var baseDelay = 0;

        if (fr < 2) {
          if (step === 1) {
            mode = 0;
          } else if (step === 2) {
            mode = 1;
            baseDelay = fr === 0 ? 0.06 : 0.34;
          } else {
            mode = 2;
          }
        } else {
          if (step < 3) {
            mode = 0;
          } else if (step === 3) {
            mode = 1;
            baseDelay = 0.08;
          } else {
            mode = 2;
          }
        }

        for (var fc = 0; fc < 3; fc++) {
          var cell = fRow.cells[fc];
          var delay = baseDelay + fc * 0.16;
          updateFlapCell(cell, fRow.values[fc], mode, elapsed, delay);

          // Highlight only the one key comparison at the current step
          var hiOp = '0';
          if (step === 2 && fr === 1 && (fc === 1 || fc === 2)) {
            var ready2 = elapsed - (delay + 0.42);
            if (ready2 > 0) {
              hiOp = Math.min(1, ready2 / 0.28).toFixed(2);
            }
          } else if (step === 3 && fr === 2 && (fc === 1 || fc === 2)) {
            var ready3 = elapsed - (delay + 0.42);
            if (ready3 > 0) {
              hiOp = Math.min(1, ready3 / 0.28).toFixed(2);
            }
          } else if (step === 4 && fr === 2 && (fc === 1 || fc === 2)) {
            var breath = 0.78 + 0.22 * Math.sin((t * 2 * Math.PI) / PULSE_CYCLE);
            hiOp = breath.toFixed(2);
          }
          setAttrIfChanged(cell, 'hiOp', cell.hi, 'opacity', hiOp);
        }
      }
    },

    dispose: function () {
      state = null;
    }
  });
})();
