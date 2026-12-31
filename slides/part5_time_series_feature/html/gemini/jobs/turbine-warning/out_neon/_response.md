JavaScript
FILE: scene.js
Scene.register('turbine-warning', (function () {
  var NS = 'http://www.w3.org/2000/svg';
  var TWO_PI = Math.PI * 2;
  var OMEGA = TWO_PI / 4.0; // Steady 4.0 s per revolution (clockwise from above)
  var WOBBLE_AMP = 5.5;     // Schematic radial oscillation (+/-5.5 px => 11 px p-p)
  var SHAFT_X = 1548;

  var state = {
    step: 1,
    rotorGroup: null,
    shaftGroup: null,
    runnerGroup: null,
    shaftStripe: null,
    limitLine: null,
    limitDot: null,
    overrunBar: null,
    excessBracket: null,
    wobbleIndicator: null,
    exciterNotches: [],
    rotorPoles: [],
    flangeBolts: [],
    runnerBlades: [],
    intakeArrows: [],
    voluteLeftArrows: [],
    voluteRightArrows: [],
    draftArrows: [],
    visCache: {}
  };

  function el(tag, attrs, parent) {
    var node = document.createElementNS(NS, tag);
    for (var k in attrs) {
      if (Object.prototype.hasOwnProperty.call(attrs, k)) {
        node.setAttribute(k, String(attrs[k]));
      }
    }
    if (parent) parent.appendChild(node);
    return node;
  }

  function clearGroup(node) {
    if (!node) return;
    while (node.firstChild) node.removeChild(node.firstChild);
  }

  function clamp01(v) {
    return v < 0 ? 0 : v > 1 ? 1 : v;
  }

  function smooth01(v) {
    var x = clamp01(v);
    return x * x * (3 - 2 * x);
  }

  function setVis(key, node, visible) {
    var val = visible ? 'visible' : 'hidden';
    if (state.visCache[key] !== val) {
      state.visCache[key] = val;
      node.setAttribute('visibility', val);
    }
  }

  function quadPoint(p0, p1, p2, u) {
    var inv = 1 - u;
    var x = inv * inv * p0[0] + 2 * inv * u * p1[0] + u * u * p2[0];
    var y = inv * inv * p0[1] + 2 * inv * u * p1[1] + u * u * p2[1];
    var dx = 2 * inv * (p1[0] - p0[0]) + 2 * u * (p2[0] - p1[0]);
    var dy = 2 * inv * (p1[1] - p0[1]) + 2 * u * (p2[1] - p1[1]);
    return { x: x, y: y, deg: Math.atan2(dy, dx) * (180 / Math.PI) };
  }

  // Draft tube lane definitions: quadratic elbow + straight horizontal exit to x=1928
  var DRAFT_LANES = [
    { p0: [1580, 720], p1: [1580, 794], p2: [1648, 794], exitX: 1928, curveFrac: 0.34, speed: 0.21 },
    { p0: [1548, 720], p1: [1548, 816], p2: [1632, 816], exitX: 1928, curveFrac: 0.36, speed: 0.25 },
    { p0: [1516, 720], p1: [1516, 838], p2: [1616, 838], exitX: 1928, curveFrac: 0.39, speed: 0.19 }
  ];

  return {
    setup: function (api) {
      var slide = api.slide;
      state.visCache = {};
      state.rotorGroup = slide.querySelector('#turbine-warning-rotor-group');
      state.shaftGroup = slide.querySelector('#turbine-warning-shaft-group');
      state.runnerGroup = slide.querySelector('#turbine-warning-runner-group');
      state.shaftStripe = slide.querySelector('#turbine-warning-shaft-stripe');
      state.limitLine = slide.querySelector('#turbine-warning-limit-line');
      state.limitDot = slide.querySelector('#turbine-warning-limit-dot');
      state.overrunBar = slide.querySelector('#turbine-warning-overrun-bar');
      state.excessBracket = slide.querySelector('#turbine-warning-excess-bracket');
      state.wobbleIndicator = slide.querySelector('#turbine-warning-wobble-indicator');

      var i;
      // 1. Exciter louver notches (6 around drum)
      var exciterBox = slide.querySelector('#turbine-warning-exciter-notches');
      clearGroup(exciterBox);
      state.exciterNotches = [];
      for (i = 0; i < 6; i++) {
        state.exciterNotches.push(el('rect', {
          x: -5, y: 263, width: 10, height: 19, rx: 2,
          fill: 'var(--sk-pale-strong)'
        }, exciterBox));
      }

      // 2. Generator rotor salient poles (8 around circumference)
      var poleBox = slide.querySelector('#turbine-warning-rotor-poles');
      clearGroup(poleBox);
      state.rotorPoles = [];
      for (i = 0; i < 8; i++) {
        state.rotorPoles.push(el('rect', {
          x: -10, y: 340, width: 20, height: 78, rx: 2,
          fill: 'var(--sk-pale-strong)',
          stroke: 'var(--sk-navy)',
          'stroke-width': 2
        }, poleBox));
      }

      // 3. Shaft coupling flange bolts (6 around flange)
      var boltBox = slide.querySelector('#turbine-warning-flange-bolts');
      clearGroup(boltBox);
      state.flangeBolts = [];
      for (i = 0; i < 6; i++) {
        state.flangeBolts.push(el('circle', {
          cx: 0, cy: 494, r: 3.1,
          fill: 'var(--sk-navy)'
        }, boltBox));
      }

      // 4. Francis runner curved blades (10 around circumference)
      var bladeBox = slide.querySelector('#turbine-warning-runner-blades');
      clearGroup(bladeBox);
      state.runnerBlades = [];
      for (i = 0; i < 10; i++) {
        state.runnerBlades.push(el('path', {
          d: 'M-5 642 Q-11 666 1 690 H9 Q-3 666 3 642 Z',
          fill: 'var(--sk-pale)',
          stroke: 'var(--sk-navy)',
          'stroke-width': 2.5,
          'stroke-linejoin': 'round'
        }, bladeBox));
      }

      // 5. Water intake & volute streamlines
      var flowInBox = slide.querySelector('#turbine-warning-flow-in');
      clearGroup(flowInBox);
      state.intakeArrows = [];
      var inConfigs = [
        { y: 642, offset: 0.0, speed: 52 },
        { y: 642, offset: 0.52, speed: 52 },
        { y: 660, offset: 0.28, speed: 62 },
        { y: 678, offset: 0.12, speed: 46 },
        { y: 678, offset: 0.64, speed: 46 }
      ];
      for (i = 0; i < inConfigs.length; i++) {
        var inNode = el('path', {
          d: 'M-15 0 H9 M2 -6 L9 0 L2 6'
        }, flowInBox);
        state.intakeArrows.push({ node: inNode, cfg: inConfigs[i] });
      }

      state.voluteLeftArrows = [];
      for (i = 0; i < 2; i++) {
        var vl = el('path', {
          d: 'M-18 -14 A22 20 0 0 1 12 -18'
        }, flowInBox);
        state.voluteLeftArrows.push({ node: vl, offset: i * Math.PI });
      }

      state.voluteRightArrows = [];
      for (i = 0; i < 2; i++) {
        var vr = el('path', {
          d: 'M-12 -10 A15 15 0 0 1 10 -12'
        }, flowInBox);
        state.voluteRightArrows.push({ node: vr, offset: i * Math.PI + 0.6 });
      }

      // 6. Draft tube elbow & tailrace discharge arrows (2 per lane = 6 total)
      var flowOutBox = slide.querySelector('#turbine-warning-flow-out');
      clearGroup(flowOutBox);
      state.draftArrows = [];
      for (i = 0; i < DRAFT_LANES.length; i++) {
        for (var j = 0; j < 2; j++) {
          var dn = el('path', {
            d: 'M-16 0 H12 M4 -6.5 L12 0 L4 6.5'
          }, flowOutBox);
          state.draftArrows.push({
            node: dn,
            lane: DRAFT_LANES[i],
            offset: j * 0.5 + i * 0.17
          });
        }
      }
    },

    step: function (n) {
      var parsed = Number(n);
      if (!isNaN(parsed) && parsed >= 1) {
        state.step = Math.min(3, Math.round(parsed));
      } else {
        state.step = 1;
      }
    },

    draw: function (api, t) {
      var time = (typeof t === 'number' && !isNaN(t)) ? t : 0;
      var stepStart = (api && typeof api.stepStarted === 'number') ? api.stepStarted : 0;
      var stepElapsed = Math.max(0, time - stepStart);
      var theta = time * OMEGA;

      // Schematic 1x synchronous lateral shaft wobble
      var wobbleX = WOBBLE_AMP * Math.sin(theta);

      if (state.rotorGroup) {
        state.rotorGroup.setAttribute('transform', 'translate(' + (SHAFT_X + wobbleX * 0.2).toFixed(2) + ' 0)');
      }
      if (state.shaftGroup) {
        state.shaftGroup.setAttribute('transform', 'translate(' + (SHAFT_X + wobbleX).toFixed(2) + ' 0)');
      }
      if (state.runnerGroup) {
        state.runnerGroup.setAttribute('transform', 'translate(' + (SHAFT_X + wobbleX * 0.5).toFixed(2) + ' 0)');
      }

      var i, phi, cosP, sinP, px, sx;

      // 1. Exciter cap notches (front moves right -> left: dx = -R * sin(phi))
      for (i = 0; i < state.exciterNotches.length; i++) {
        phi = theta + i * (TWO_PI / 6);
        cosP = Math.cos(phi);
        if (cosP > 0.04) {
          sinP = Math.sin(phi);
          px = -49 * sinP;
          sx = Math.max(0.15, cosP);
          setVis('e' + i, state.exciterNotches[i], true);
          state.exciterNotches[i].setAttribute('transform', 'translate(' + px.toFixed(2) + ' 0) scale(' + sx.toFixed(3) + ' 1)');
        } else {
          setVis('e' + i, state.exciterNotches[i], false);
        }
      }

      // 2. Rotor salient poles (front moves right -> left)
      for (i = 0; i < state.rotorPoles.length; i++) {
        phi = theta + i * (TWO_PI / 8);
        cosP = Math.cos(phi);
        if (cosP > 0.04) {
          sinP = Math.sin(phi);
          px = -78 * sinP;
          sx = Math.max(0.15, cosP);
          setVis('p' + i, state.rotorPoles[i], true);
          state.rotorPoles[i].setAttribute('transform', 'translate(' + px.toFixed(2) + ' 0) scale(' + sx.toFixed(3) + ' 1)');
        } else {
          setVis('p' + i, state.rotorPoles[i], false);
        }
      }

      // 3. Shaft keyway stripe
      if (state.shaftStripe) {
        cosP = Math.cos(theta);
        if (cosP > 0.04) {
          px = -20 * Math.sin(theta);
          sx = Math.max(0.2, cosP);
          setVis('ss', state.shaftStripe, true);
          state.shaftStripe.setAttribute('transform', 'translate(' + px.toFixed(2) + ' 0) scale(' + sx.toFixed(3) + ' 1)');
        } else {
          setVis('ss', state.shaftStripe, false);
        }
      }

      // 4. Shaft flange bolts
      for (i = 0; i < state.flangeBolts.length; i++) {
        phi = theta + i * (TWO_PI / 6);
        cosP = Math.cos(phi);
        if (cosP > 0.06) {
          px = -33 * Math.sin(phi);
          setVis('fb' + i, state.flangeBolts[i], true);
          state.flangeBolts[i].setAttribute('transform', 'translate(' + px.toFixed(2) + ' 0)');
        } else {
          setVis('fb' + i, state.flangeBolts[i], false);
        }
      }

      // 5. Francis runner curved blades
      for (i = 0; i < state.runnerBlades.length; i++) {
        phi = theta + i * (TWO_PI / 10);
        cosP = Math.cos(phi);
        if (cosP > 0.04) {
          sinP = Math.sin(phi);
          px = -57 * sinP;
          sx = Math.max(0.2, cosP);
          setVis('rb' + i, state.runnerBlades[i], true);
          state.runnerBlades[i].setAttribute('transform', 'translate(' + px.toFixed(2) + ' 0) scale(' + sx.toFixed(3) + ' 1)');
        } else {
          setVis('rb' + i, state.runnerBlades[i], false);
        }
      }

      // 6. Intake water flow (independent steady speeds)
      for (i = 0; i < state.intakeArrows.length; i++) {
        var ia = state.intakeArrows[i];
        var prog = (ia.cfg.offset + (time * ia.cfg.speed) / 188) % 1;
        var ix = 1252 + prog * 188;
        ia.node.setAttribute('transform', 'translate(' + ix.toFixed(1) + ' ' + ia.cfg.y + ')');
      }

      // Spiral case volute swirls (own natural rhythms)
      for (i = 0; i < state.voluteLeftArrows.length; i++) {
        var degL = ((time * 58) + state.voluteLeftArrows[i].offset * (180 / Math.PI)) % 360;
        state.voluteLeftArrows[i].node.setAttribute('transform', 'translate(1404 660) rotate(' + degL.toFixed(1) + ')');
      }
      for (i = 0; i < state.voluteRightArrows.length; i++) {
        var degR = ((-time * 66) + state.voluteRightArrows[i].offset * (180 / Math.PI)) % 360;
        state.voluteRightArrows[i].node.setAttribute('transform', 'translate(1674 660) rotate(' + degR.toFixed(1) + ')');
      }

      // Draft tube curved elbow + straight exit water flow
      for (i = 0; i < state.draftArrows.length; i++) {
        var da = state.draftArrows[i];
        var lane = da.lane;
        var s = (da.offset + time * lane.speed) % 1;
        var pt;
        if (s < lane.curveFrac) {
          pt = quadPoint(lane.p0, lane.p1, lane.p2, s / lane.curveFrac);
        } else {
          var tail = (s - lane.curveFrac) / (1 - lane.curveFrac);
          pt = {
            x: lane.p2[0] + tail * (lane.exitX - lane.p2[0]),
            y: lane.p2[1],
            deg: 0
          };
        }
        da.node.setAttribute('transform', 'translate(' + pt.x.toFixed(1) + ' ' + pt.y.toFixed(1) + ') rotate(' + pt.deg.toFixed(1) + ')');
      }

      // 7. Smooth, restrained step-linked emphasis on the fixed threshold & overrun
      var ease = smooth01(stepElapsed / 0.55);
      var breathe = 0.5 + 0.5 * Math.sin(time * 2.1);

      if (state.step === 1) {
        if (state.limitLine) state.limitLine.setAttribute('stroke-width', '3');
        if (state.limitDot) state.limitDot.setAttribute('r', '5');
        if (state.excessBracket) state.excessBracket.setAttribute('opacity', '0.50');
        if (state.wobbleIndicator) state.wobbleIndicator.setAttribute('opacity', (0.82 + 0.14 * breathe).toFixed(2));
      } else if (state.step === 2) {
        if (state.limitLine) state.limitLine.setAttribute('stroke-width', (3 + ease * 1.2).toFixed(2));
        if (state.limitDot) state.limitDot.setAttribute('r', (5 + ease * 2).toFixed(2));
        if (state.excessBracket) state.excessBracket.setAttribute('opacity', (0.50 + ease * 0.45 * (0.8 + 0.2 * breathe)).toFixed(2));
        if (state.wobbleIndicator) state.wobbleIndicator.setAttribute('opacity', (0.88 + 0.12 * breathe).toFixed(2));
      } else {
        if (state.limitLine) state.limitLine.setAttribute('stroke-width', '4.2');
        if (state.limitDot) state.limitDot.setAttribute('r', '6.5');
        if (state.excessBracket) state.excessBracket.setAttribute('opacity', (0.85 + 0.15 * breathe).toFixed(2));
        if (state.wobbleIndicator) state.wobbleIndicator.setAttribute('opacity', (0.85 + 0.15 * breathe).toFixed(2));
      }
    },

    dispose: function () {
      state.rotorGroup = null;
      state.shaftGroup = null;
      state.runnerGroup = null;
      state.shaftStripe = null;
      state.limitLine = null;
      state.limitDot = null;
      state.overrunBar = null;
      state.excessBracket = null;
      state.wobbleIndicator = null;
      state.exciterNotches = [];
      state.rotorPoles = [];
      state.flangeBolts = [];
      state.runnerBlades = [];
      state.intakeArrows = [];
      state.voluteLeftArrows = [];
      state.voluteRightArrows = [];
      state.draftArrows = [];
      state.visCache = {};
    }
  };
})());

JSON
FILE: layout.json
{
  "p1": { "x": 108, "y": 258, "w": 704 },
  "p2": { "x": 108, "y": 500, "w": 704 },
  "p3": { "x": 108, "y": 688, "w": 704 }
}
