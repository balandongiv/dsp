(() => {
  const prefix = '#walking-out-and-back-';
  const start = 420;
  const finish = 1500;
  const distance = finish - start;
  const speed = 178;
  const crossingTime = distance / speed;
  const turningTime = 0.42;
  const oneWay = crossingTime + turningTime;
  const ground = 824;
  const torsoY = 486;
  const stride = 250;
  const stance = 0.59;

  let parts;
  let clockOrigin;
  let hasStarted;

  function motion(seconds) {
    const half = Math.floor(seconds / oneWay);
    const elapsed = seconds - half * oneWay;
    const outgoing = half % 2 === 0;
    const onTurn = elapsed >= crossingTime;
    const walked = Math.min(distance, elapsed * speed);
    const direction = outgoing ? 1 : -1;
    return {
      x: (outgoing ? start : finish) + direction * walked,
      direction,
      traveled: half * distance + walked,
      turn: onTurn ? (elapsed - crossingTime) / turningTime : 0,
      half,
    };
  }

  function ankle(phase) {
    const reach = stride * stance / 2;
    if (phase < stance) {
      // Relative speed is exactly the negative of the walker's speed. The world
      // coordinate of the loaded ankle therefore remains fixed until toe-off.
      return { x: reach - phase * stride, up: 0, angle: 0 };
    }

    const u = (phase - stance) / (1 - stance);
    const eased = u * u * (3 - 2 * u);
    const lift = Math.sin(Math.PI * u);
    // The endpoint tangent matches the stance velocity at lift-off and strike.
    const continuation = -stride * (1 - stance) * u * (1 - u) * (1 - 2 * u);
    return { x: -reach + 2 * reach * eased + continuation, up: 49 * lift ** 2,
      angle: -18 * Math.sin(2 * Math.PI * u) };
  }

  function poseLeg(leg, foot, bob, xHip) {
    const hipY = 135;
    const ankleY = ground - torsoY - bob - 15 - foot.up;
    const ankleX = foot.x;
    const dx = ankleX - xHip;
    const dy = ankleY - hipY;
    const length = Math.hypot(dx, dy);
    // Equal-length upper and lower leg. The knee is the forward intersection
    // of the two segment-length circles, with extra flexion in the swing.
    const segment = 99;
    const joint = Math.sqrt(Math.max(0, segment ** 2 - length ** 2 / 4));
    const kneeX = (xHip + ankleX) / 2 + joint * dy / length;
    const kneeY = (hipY + ankleY) / 2 - joint * dx / length;
    const hipLeft = xHip - 25;
    const hipRight = xHip + 23;
    const cuffX = ankleX - 2;
    const cuffY = ankleY - 10;
    const outline = 'M' + hipLeft + ' ' + hipY
      + ' Q' + (kneeX - 21) + ' ' + (kneeY - 30) + ' ' + (kneeX - 23) + ' ' + (kneeY + 4)
      + ' L' + (cuffX - 17) + ' ' + cuffY + ' Q' + cuffX + ' ' + (cuffY + 8)
      + ' ' + (cuffX + 15) + ' ' + (cuffY + 1)
      + ' Q' + (kneeX + 20) + ' ' + (kneeY + 34) + ' ' + (kneeX + 19) + ' ' + (kneeY - 4)
      + ' L' + hipRight + ' ' + hipY + ' Z';
    leg.shape.setAttribute('d', outline);
    leg.crease.setAttribute('d', 'M' + (xHip + 6) + ' 172 Q' + (kneeX + 1) + ' ' + kneeY
      + ' ' + (cuffX + 4) + ' ' + (cuffY - 7));
    leg.cuff.setAttribute('d', 'M' + (cuffX - 16) + ' ' + (cuffY - 4) + ' Q' + cuffX
      + ' ' + (cuffY + 2) + ' ' + (cuffX + 15) + ' ' + (cuffY - 3));
    leg.shoe.setAttribute('transform', 'translate(' + ankleX + ' ' + ankleY
      + ') rotate(' + foot.angle + ')');
  }

  function trace(printSet, laidDistance, returning) {
    // The route keeps both contributions until the slide is reopened. A jump
    // straight to the remember step also exposes the completed first pass.
    printSet.forEach((print, i) => {
      const mark = 36 + i * 125;
      const alpha = Math.max(0, Math.min(1, (laidDistance - mark + 12) / 24));
      print.setAttribute('opacity', alpha * (returning ? 0.9 : 0.86));
    });
  }

  Scene.register('walking-out-and-back', {
    setup(api) {
      const get = (suffix) => api.slide.querySelector(prefix + suffix);
      const leg = (n) => ({
        shape: get(n + '-shape'),
        crease: get(n + '-crease'),
        cuff: get(n + '-cuff'),
        shoe: get(n + '-shoe'),
      });
      parts = {
        walker: get('walker'),
        shadow: get('walker-shadow'),
        near: leg('near-leg'),
        far: leg('far-leg'),
        nearArm: get('near-arm'),
        farArm: get('far-arm'),
        head: get('head'),
        cord: get('cord'),
        reel: get('reel-drum'),
        counter: get('counter-wheel'),
        out: Array.from({ length: 9 }, (_, i) => get('out-print-' + i)),
        back: Array.from({ length: 9 }, (_, i) => get('back-print-' + i)),
      };
      clockOrigin = 0;
      hasStarted = false;
    },

    step(n, api) {
      if (n < 1) {
        hasStarted = false;
        return;
      }
      if (!hasStarted) {
        clockOrigin = api.stepStarted - (n >= 2 ? 2 * oneWay : 0);
        hasStarted = true;
      }
    },

    draw(api, t) {
      const m = motion(hasStarted ? Math.max(0, t - clockOrigin) : 0);
      const travelPhase = m.traveled / stride;
      const phase = travelPhase % 1;
      const swing = hasStarted ? Math.sin(2 * Math.PI * (phase - 0.27)) : 0;
      const bob = 4 * Math.cos(4 * Math.PI * phase);
      const facing = m.direction * Math.cos(Math.PI * m.turn);
      const turnWidth = (Math.sign(facing) || 1) * Math.max(0.12, Math.abs(facing));
      const torso = torsoY + bob;

      parts.walker.setAttribute('transform', 'translate(' + m.x + ' ' + torso + ') scale(' + turnWidth + ' 1)');
      parts.shadow.setAttribute('transform', 'translate(' + m.x + ' 0) scale('
        + (0.78 + 0.22 * Math.abs(facing)) + ' 1)');
      poseLeg(parts.near, ankle(phase), bob, 1);
      poseLeg(parts.far, ankle((phase + 0.5) % 1), bob, -10);
      parts.nearArm.setAttribute('transform', 'translate(-15 13) rotate(' + -25 * swing + ')');
      parts.farArm.setAttribute('transform', 'translate(19 16) rotate(' + 23 * swing + ')');
      parts.head.setAttribute('transform', 'rotate(' + (swing * 1.8 + Math.sin(t * 1.6) * 0.8) + ' 1 -38)');

      // The reel represents extension from the start. A fresh turn on the hip
      // is counted in the same local direction no matter where the walker faces.
      const extension = m.x - start;
      const tieX = m.x - 27 * turnWidth;
      const tieY = torso + 133;
      const sag = Math.min(64, Math.abs(tieX - 441) * 0.13);
      parts.cord.setAttribute('d', 'M441 741 Q' + (441 + tieX) / 2 + ' '
        + ((741 + tieY) / 2 + sag) + ' ' + tieX + ' ' + tieY);
      parts.reel.setAttribute('transform', 'rotate(' + extension * 180 / (Math.PI * 20) + ' 419 738)');
      parts.counter.setAttribute('transform', 'rotate(' + travelPhase * 360 + ' 10 134)');

      trace(parts.out, Math.min(distance, m.traveled), false);
      trace(parts.back, Math.max(0, Math.min(distance, m.traveled - distance)), true);
    },

    dispose() {
      parts = null;
    },
  });
})();
