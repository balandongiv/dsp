Scene.register('why-preprocessing', (function () {
  var NS = 'http://www.w3.org/2000/svg';
  var DEG = Math.PI / 180;

  // Walker base coordinates & segment lengths (matching scene.svg.js)
  var WALKER_X = 1005;
  var WALKER_Y = 558;
  var SHOULDER_X = -2;
  var SHOULDER_Y = -134;
  var UPPER_ARM_LEN = 86;
  var WRIST_OFFSET_Y = 68;
  var HIP_SENSOR_X = -20;
  var HIP_SENSOR_Y = -8;

  // Inset centers & radii
  var HIP_INSET_X = 812;
  var HIP_INSET_Y = 560;
  var HIP_INSET_R = 64;
  var WRIST_INSET_X = 1228;
  var WRIST_INSET_Y = 475;
  var WRIST_INSET_R = 68;

  // Repeating world cycle width for seamless park glide
  var LOOP_W = 2400;
  var WALK_SPEED = 152; // px/sec ground contact speed

  var state = {
    step: 1,
    stepStarted: 0,
    els: null,
    midProps: null,
    farTrees: null,
    clouds: null,
    fencePosts: null,
    pathMarks: null
  };

  function el(tag, attrs) {
    var node = document.createElementNS(NS, tag);
    for (var k in attrs) {
      if (Object.prototype.hasOwnProperty.call(attrs, k)) {
        node.setAttribute(k, attrs[k]);
      }
    }
    return node;
  }

  function clamp(v, lo, hi) {
    return v < lo ? lo : v > hi ? hi : v;
  }

  function easeOutCubic(u) {
    var inv = 1 - clamp(u, 0, 1);
    return 1 - inv * inv * inv;
  }

  function wrapX(baseX, offset, span, margin) {
    var total = span + margin * 2;
    var x = ((baseX - offset + margin) % total + total) % total - margin;
    return x;
  }

  // Build an SVG sector path from straight-down (0 deg) to sensorAngleDeg around (cx, cy)
  function buildAngleWedge(cx, cy, r, angleDeg) {
    if (Math.abs(angleDeg) < 1.2) {
      return '';
    }
    // Straight down is (cx, cy + r)
    // In SVG rotation by angleDeg, vector (0, r) rotates to (-r * sin(a), r * cos(a))
    var rad = angleDeg * DEG;
    var ex = cx - r * Math.sin(rad);
    var ey = cy + r * Math.cos(rad);
    var sweep = angleDeg > 0 ? 1 : 0;
    return (
      'M ' + cx.toFixed(1) + ' ' + cy.toFixed(1) +
      ' L ' + cx.toFixed(1) + ' ' + (cy + r).toFixed(1) +
      ' A ' + r + ' ' + r + ' 0 0 ' + sweep + ' ' +
      ex.toFixed(1) + ' ' + ey.toFixed(1) + ' Z'
    );
  }

  // Compute leader line endpoint on the inset circle boundary facing (tx, ty)
  function circleEdgePoint(cx, cy, r, tx, ty) {
    var dx = tx - cx;
    var dy = ty - cy;
    var dist = Math.hypot(dx, dy) || 1;
    return {
      x: cx + (dx / dist) * r,
      y: cy + (dy / dist) * r
    };
  }

  return {
    setup: function (api) {
      var s = api.slide;
      function q(id) {
        return s.querySelector('#why-preprocessing-' + id);
      }

      state.step = 1;
      state.stepStarted = 0;

      state.els = {
        walkerRoot: q('walker-root'),
        shadowEllipse: q('shadow-ellipse'),
        torso: q('torso'),
        head: q('head'),
        frontLeg: q('front-leg'),
        frontShin: q('front-shin'),
        frontShoe: q('front-shoe'),
        backLeg: q('back-leg'),
        backShin: q('back-shin'),
        backShoe: q('back-shoe'),
        frontArm: q('front-arm'),
        frontForearm: q('front-forearm'),
        backArm: q('back-arm'),
        backForearm: q('back-forearm'),
        hipLeader: q('hip-leader'),
        hipAnchor: q('hip-anchor'),
        hipInsetBox: q('hip-inset-box'),
        hipAngleArc: q('hip-angle-arc'),
        wristLeader: q('wrist-leader'),
        wristAnchor: q('wrist-anchor'),
        wristInsetBox: q('wrist-inset-box'),
        wristAngleArc: q('wrist-angle-arc'),
        wristStep3Ring: q('wrist-step3-ring'),
        ruler: q('ruler')
      };

      // Midground park props gliding at walking speed
      state.midProps = [
        { node: q('tree-a'), baseX: 460, y: 752, swayAmp: 1.4, swayFreq: 0.9 },
        { node: q('tree-b'), baseX: 1620, y: 752, swayAmp: 1.2, swayFreq: 0.78 },
        { node: q('bench'), baseX: 880, y: 752, swayAmp: 0, swayFreq: 0 },
        { node: q('lamp-a'), baseX: 1240, y: 752, swayAmp: 0, swayFreq: 0 },
        { node: q('lamp-b'), baseX: 180, y: 752, swayAmp: 0, swayFreq: 0 },
        { node: q('shrub-a'), baseX: 655, y: 752, swayAmp: 0.8, swayFreq: 1.1 },
        { node: q('shrub-b'), baseX: 1960, y: 752, swayAmp: 0.8, swayFreq: 1.0 }
      ];

      // Far parallax trees
      state.farTrees = [
        { node: q('far-tree-1'), baseX: 180, y: 688 },
        { node: q('far-tree-2'), baseX: 740, y: 684 },
        { node: q('far-tree-3'), baseX: 1310, y: 682 },
        { node: q('far-tree-4'), baseX: 1880, y: 686 }
      ];

      // Slow drifting clouds
      state.clouds = [
        { node: q('cloud-1'), baseX: 260, y: 286, speed: 12 },
        { node: q('cloud-2'), baseX: 940, y: 272, speed: 9 },
        { node: q('cloud-3'), baseX: 1580, y: 294, speed: 14 }
      ];

      // Build repeating park fence posts once
      var fenceGroup = q('fence-posts');
      state.fencePosts = [];
      if (fenceGroup) {
        fenceGroup.textContent = '';
        var postSpacing = 120;
        var postCount = Math.ceil(2160 / postSpacing);
        for (var i = 0; i < postCount; i++) {
          var post = el('g', {});
          post.appendChild(el('rect', {
            x: '-4', y: '708', width: '8', height: '42', rx: '2',
            fill: 'var(--sk-pale-strong)', stroke: 'var(--sk-pale-border)', 'stroke-width': '2'
          }));
          post.appendChild(el('rect', {
            x: '-6', y: '704', width: '12', height: '5', rx: '2',
            fill: 'var(--sk-pale-border)'
          }));
          fenceGroup.appendChild(post);
          state.fencePosts.push({ node: post, baseX: i * postSpacing });
        }
      }

      // Build repeating path paving stone seams once
      var pathGroup = q('path-marks');
      state.pathMarks = [];
      if (pathGroup) {
        pathGroup.textContent = '';
        var seamSpacing = 160;
        var seamCount = Math.ceil(2240 / seamSpacing);
        for (var j = 0; j < seamCount; j++) {
          var seam = el('g', {});
          seam.appendChild(el('line', {
            x1: '0', y1: '762', x2: '-14', y2: '844',
            stroke: 'var(--sk-pale-border)', 'stroke-width': '2.2'
          }));
          seam.appendChild(el('line', {
            x1: '36', y1: '798', x2: '72', y2: '798',
            stroke: 'var(--sk-pale-border)', 'stroke-width': '2', 'stroke-linecap': 'round'
          }));
          if (j % 2 === 0) {
            seam.appendChild(el('circle', {
              cx: '98', cy: '822', r: '2.5',
              fill: 'var(--sk-pale-border)'
            }));
          }
          pathGroup.appendChild(seam);
          state.pathMarks.push({ node: seam, baseX: j * seamSpacing });
        }
      }

      // Build crisp 0-40% ruler ticks once (8 px per 1%, 0%=800, 40%=480)
      var ticksGroup = q('ruler-ticks');
      if (ticksGroup) {
        ticksGroup.textContent = '';
        for (var pct = 0; pct <= 40; pct += 2) {
          var y = 800 - pct * 8;
          var isMajor = pct % 10 === 0;
          var x1 = isMajor ? 1438 : 1438;
          var x2 = isMajor ? 1456 : 1448;
          ticksGroup.appendChild(el('line', {
            x1: String(x1),
            y1: String(y),
            x2: String(x2),
            y2: String(y),
            stroke: isMajor ? 'var(--sk-navy)' : 'var(--sk-blue-line)',
            'stroke-width': isMajor ? '2.8' : '1.8',
            'stroke-linecap': 'round'
          }));
        }
      }
    },

    step: function (n, api) {
      state.step = n;
      state.stepStarted = (api && typeof api.stepStarted === 'number') ? api.stepStarted : 0;
    },

    draw: function (api, t) {
      var els = state.els;
      if (!els) return;

      // 1. Quiet motion: slow drifting clouds
      for (var c = 0; c < state.clouds.length; c++) {
        var cl = state.clouds[c];
        if (!cl.node) continue;
        var cx = wrapX(cl.baseX, t * cl.speed, 1920, 120);
        cl.node.setAttribute('transform', 'translate(' + cx.toFixed(1) + ' ' + cl.y + ')');
      }

      // 2. Consequence: park parallax & ground-matched path glide
      var groundDist = t * WALK_SPEED;
      var farDist = t * (WALK_SPEED * 0.34);

      for (var f = 0; f < state.farTrees.length; f++) {
        var ft = state.farTrees[f];
        if (!ft.node) continue;
        var fx = wrapX(ft.baseX, farDist, 2100, 120);
        ft.node.setAttribute('transform', 'translate(' + fx.toFixed(1) + ' ' + ft.y + ')');
      }

      var fenceSpan = state.fencePosts.length * 120;
      for (var fp = 0; fp < state.fencePosts.length; fp++) {
        var post = state.fencePosts[fp];
        var px = ((post.baseX - groundDist * 0.82) % fenceSpan + fenceSpan) % fenceSpan - 60;
        post.node.setAttribute('transform', 'translate(' + px.toFixed(1) + ' 0)');
      }

      for (var m = 0; m < state.midProps.length; m++) {
        var prop = state.midProps[m];
        if (!prop.node) continue;
        var mx = wrapX(prop.baseX, groundDist * 0.88, LOOP_W, 180);
        if (prop.swayAmp > 0) {
          var sway = Math.sin(t * prop.swayFreq + m * 1.7) * prop.swayAmp;
          prop.node.setAttribute(
            'transform',
            'translate(' + mx.toFixed(1) + ' ' + prop.y + ') rotate(' + sway.toFixed(2) + ')'
          );
        } else {
          prop.node.setAttribute('transform', 'translate(' + mx.toFixed(1) + ' ' + prop.y + ')');
        }
      }

      var seamSpan = state.pathMarks.length * 160;
      for (var pm = 0; pm < state.pathMarks.length; pm++) {
        var mark = state.pathMarks[pm];
        var sx = ((mark.baseX - groundDist) % seamSpan + seamSpan) % seamSpan - 80;
        mark.node.setAttribute('transform', 'translate(' + sx.toFixed(1) + ' 0)');
      }

      // 3. Main movement: natural bipedal stride + exact limb-coupled sensors
      var omega = 2 * Math.PI * 0.82; // 0.82 full strides/sec
      var phase = t * omega;
      var phaseBack = phase + Math.PI;

      // Vertical walking bob (double frequency)
      var bobY = -Math.abs(Math.sin(phase)) * 9 + 4;
      var rootY = WALKER_Y + bobY;

      // Hip/pelvis rock in the sagittal/coronal stride cycle (+/- 11 deg)
      var hipRockDeg = Math.sin(phase) * 11.0;
      var headNodDeg = -hipRockDeg * 0.45 + Math.sin(phase * 2) * 1.2;

      // Legs (negative angle = forward/right in SVG)
      var fThigh = -Math.sin(phase) * 24 - 2;
      var fSwing = Math.max(0, Math.cos(phase - 0.35));
      var fKnee = 5 + fSwing * 38;
      var fAnkle = -fThigh * 0.42 - fKnee * 0.42 + Math.sin(phase - 0.6) * 8;

      var bThigh = -Math.sin(phaseBack) * 24 - 2;
      var bSwing = Math.max(0, Math.cos(phaseBack - 0.35));
      var bKnee = 5 + bSwing * 38;
      var bAnkle = -bThigh * 0.42 - bKnee * 0.42 + Math.sin(phaseBack - 0.6) * 8;

      // Arms swing in opposite phase to same-side leg
      // Front upper arm swings from -26 deg (forward) to +30 deg (back)
      var fUpperArm = Math.sin(phase) * 28 + 2;
      // Front elbow bends forward (negative angle in SVG): -44 deg forward, -14 deg back
      var fForearmRel = -29 + Math.sin(phase) * 15;
      var fWristTotalDeg = fUpperArm + fForearmRel;

      var bUpperArm = Math.sin(phaseBack) * 28 + 2;
      var bForearmRel = -29 + Math.sin(phaseBack) * 15;

      // Apply walker transforms
      els.walkerRoot.setAttribute('transform', 'translate(' + WALKER_X + ' ' + rootY.toFixed(1) + ')');
      var shadowRx = 78 + Math.abs(Math.sin(phase)) * 18;
      els.shadowEllipse.setAttribute('rx', shadowRx.toFixed(1));

      els.torso.setAttribute('transform', 'rotate(' + hipRockDeg.toFixed(2) + ')');
      els.head.setAttribute('transform', 'translate(4 -166) rotate(' + headNodDeg.toFixed(2) + ')');

      els.frontLeg.setAttribute('transform', 'translate(2 0) rotate(' + fThigh.toFixed(2) + ')');
      els.frontShin.setAttribute('transform', 'translate(0 114) rotate(' + fKnee.toFixed(2) + ')');
      els.frontShoe.setAttribute('transform', 'translate(0 114) rotate(' + fAnkle.toFixed(2) + ')');

      els.backLeg.setAttribute('transform', 'translate(-2 0) rotate(' + bThigh.toFixed(2) + ')');
      els.backShin.setAttribute('transform', 'translate(0 114) rotate(' + bKnee.toFixed(2) + ')');
      els.backShoe.setAttribute('transform', 'translate(0 114) rotate(' + bAnkle.toFixed(2) + ')');

      els.frontArm.setAttribute('transform', 'translate(' + SHOULDER_X + ' ' + SHOULDER_Y + ') rotate(' + fUpperArm.toFixed(2) + ')');
      els.frontForearm.setAttribute('transform', 'translate(0 ' + UPPER_ARM_LEN + ') rotate(' + fForearmRel.toFixed(2) + ')');

      els.backArm.setAttribute('transform', 'translate(2 -134) rotate(' + bUpperArm.toFixed(2) + ')');
      els.backForearm.setAttribute('transform', 'translate(0 84) rotate(' + bForearmRel.toFixed(2) + ')');

      // 4. Exact forward kinematics for Hip & Wrist sensor world positions -> live leader lines
      var hipRad = hipRockDeg * DEG;
      var hipWorldX = WALKER_X + (HIP_SENSOR_X * Math.cos(hipRad) - HIP_SENSOR_Y * Math.sin(hipRad));
      var hipWorldY = rootY + (HIP_SENSOR_X * Math.sin(hipRad) + HIP_SENSOR_Y * Math.cos(hipRad));

      var hipEdge = circleEdgePoint(HIP_INSET_X, HIP_INSET_Y, HIP_INSET_R, hipWorldX, hipWorldY);
      els.hipLeader.setAttribute('x1', hipWorldX.toFixed(1));
      els.hipLeader.setAttribute('y1', hipWorldY.toFixed(1));
      els.hipLeader.setAttribute('x2', hipEdge.x.toFixed(1));
      els.hipLeader.setAttribute('y2', hipEdge.y.toFixed(1));
      els.hipAnchor.setAttribute('cx', hipWorldX.toFixed(1));
      els.hipAnchor.setAttribute('cy', hipWorldY.toFixed(1));

      var uaRad = fUpperArm * DEG;
      var elbowX = WALKER_X + SHOULDER_X - UPPER_ARM_LEN * Math.sin(uaRad);
      var elbowY = rootY + SHOULDER_Y + UPPER_ARM_LEN * Math.cos(uaRad);
      var faRad = fWristTotalDeg * DEG;
      var wristWorldX = elbowX - WRIST_OFFSET_Y * Math.sin(faRad);
      var wristWorldY = elbowY + WRIST_OFFSET_Y * Math.cos(faRad);

      var wristEdge = circleEdgePoint(WRIST_INSET_X, WRIST_INSET_Y, WRIST_INSET_R, wristWorldX, wristWorldY);
      els.wristLeader.setAttribute('x1', wristWorldX.toFixed(1));
      els.wristLeader.setAttribute('y1', wristWorldY.toFixed(1));
      els.wristLeader.setAttribute('x2', wristEdge.x.toFixed(1));
      els.wristLeader.setAttribute('y2', wristEdge.y.toFixed(1));
      els.wristAnchor.setAttribute('cx', wristWorldX.toFixed(1));
      els.wristAnchor.setAttribute('cy', wristWorldY.toFixed(1));

      // 5. Enlarged Inset Boxes turn 1:1 with their limbs while Plumbs stay straight down
      els.hipInsetBox.setAttribute(
        'transform',
        'translate(' + HIP_INSET_X + ' ' + HIP_INSET_Y + ') rotate(' + hipRockDeg.toFixed(2) + ')'
      );
      els.hipAngleArc.setAttribute('d', buildAngleWedge(HIP_INSET_X, HIP_INSET_Y, 44, hipRockDeg));

      els.wristInsetBox.setAttribute(
        'transform',
        'translate(' + WRIST_INSET_X + ' ' + WRIST_INSET_Y + ') rotate(' + fWristTotalDeg.toFixed(2) + ')'
      );
      els.wristAngleArc.setAttribute('d', buildAngleWedge(WRIST_INSET_X, WRIST_INSET_Y, 48, fWristTotalDeg));

      // 6. Step-driven state (pure function of t and step)
      var elapsed = Math.max(0, t - state.stepStarted);

      if (state.step < 2) {
        // Step 1: ruler strictly invisible
        els.ruler.setAttribute('visibility', 'hidden');
        els.ruler.setAttribute('opacity', '0');
        els.wristStep3Ring.setAttribute('opacity', '0');
      } else if (state.step === 2) {
        // Step 2: ruler smoothly reveals at true 0-40% heights
        var u2 = easeOutCubic(elapsed / 0.55);
        var slideY = (1 - u2) * 16;
        els.ruler.setAttribute('visibility', 'visible');
        els.ruler.setAttribute('opacity', u2.toFixed(3));
        els.ruler.setAttribute('transform', 'translate(0 ' + slideY.toFixed(1) + ')');
        els.wristStep3Ring.setAttribute('opacity', '0');
      } else {
        // Step 3: ruler stays steady; wrist inset subtly pulses to focus attention on reference angle
        els.ruler.setAttribute('visibility', 'visible');
        els.ruler.setAttribute('opacity', '1');
        els.ruler.setAttribute('transform', 'translate(0 0)');
        var u3 = easeOutCubic(elapsed / 0.45);
        var pulse = 0.45 + 0.45 * Math.sin(phase * 1.0);
        var ringR = 74 + 4 * Math.sin(phase * 1.0);
        els.wristStep3Ring.setAttribute('opacity', (u3 * pulse).toFixed(3));
        els.wristStep3Ring.setAttribute('r', ringR.toFixed(1));
      }
    },

    dispose: function () {
      state.els = null;
      state.midProps = null;
      state.farTrees = null;
      state.clouds = null;
      state.fencePosts = null;
      state.pathMarks = null;
    }
  };
})());
