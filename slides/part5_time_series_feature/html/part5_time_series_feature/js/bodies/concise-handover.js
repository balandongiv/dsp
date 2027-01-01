Scene.register('concise-handover', {
  _el: {},
  _step: 1,
  _curStep: 1,
  _turnEnterT: null,
  _callForceFull: false,

  setup(api) {
    const s = api.slide;
    const q = (id) => s.querySelector('#concise-handover-' + id);

    // Build repeated architectural counter panels once in setup
    const panelGroup = q('counter-panels');
    if (panelGroup && panelGroup.children.length === 0) {
      const ns = 'http://www.w3.org/2000/svg';
      const mk = (tag, attrs) => {
        const el = document.createElementNS(ns, tag);
        for (const [k, v] of Object.entries(attrs)) el.setAttribute(k, v);
        return el;
      };
      for (let i = 0; i < 8; i++) {
        const x = 18 + i * 238;
        panelGroup.appendChild(mk('rect', {
          x, y: 668, width: 214, height: 114, rx: 6,
          fill: 'var(--sk-pale)', stroke: 'var(--sk-blue-line)', 'stroke-width': 2.5
        }));
        panelGroup.appendChild(mk('rect', {
          x: x + 12, y: 680, width: 190, height: 90, rx: 4,
          fill: 'none', stroke: 'var(--sk-pale-border)', 'stroke-width': 2
        }));
        // Subtle corner molding rivets
        [[x + 12, 680], [x + 202, 680], [x + 12, 770], [x + 202, 770]].forEach(([rx, ry]) => {
          panelGroup.appendChild(mk('circle', {
            cx: rx, cy: ry, r: 2.2, fill: 'var(--sk-blue-line)'
          }));
        });
      }
    }

    // Build hotel room key rack hooks, rings, fobs, and one blank tucked note once in setup
    const keyGroup = q('key-items');
    if (keyGroup && keyGroup.children.length === 0) {
      const ns = 'http://www.w3.org/2000/svg';
      const mk = (tag, attrs) => {
        const el = document.createElementNS(ns, tag);
        for (const [k, v] of Object.entries(attrs)) el.setAttribute(k, v);
        return el;
      };
      const emptySlots = new Set(['0-2', '1-4', '2-1']);
      const envelopeSlot = '1-4';
      for (let r = 0; r < 3; r++) {
        for (let c = 0; c < 5; c++) {
          const cx = 1056 + c * 57.6 + 28.8;
          const topY = 482 + r * 43 + 8;
          // Hook pin
          keyGroup.appendChild(mk('circle', {
            cx, cy: topY + 6, r: 2.6, fill: 'var(--sk-navy)'
          }));
          const keyId = r + '-' + c;
          if (!emptySlots.has(keyId)) {
            // Key ring & diamond fob
            keyGroup.appendChild(mk('circle', {
              cx, cy: topY + 12, r: 4.2, fill: 'none', stroke: 'var(--sk-navy)', 'stroke-width': 1.8
            }));
            const tagFill = (r + c) % 3 === 0 ? 'var(--sk-blue-mid)' : 'var(--sk-blue-band)';
            keyGroup.appendChild(mk('path', {
              d: `M${cx} ${topY + 16} L${cx + 8} ${topY + 25} L${cx} ${topY + 34} L${cx - 8} ${topY + 25} Z`,
              fill: tagFill, stroke: 'var(--sk-navy)', 'stroke-width': 1.8, 'stroke-linejoin': 'round'
            }));
            keyGroup.appendChild(mk('circle', {
              cx, cy: topY + 22, r: 1.8, fill: 'var(--sk-pale)'
            }));
          } else if (keyId === envelopeSlot) {
            // Small white folded envelope tucked into one cubby
            keyGroup.appendChild(mk('rect', {
              x: cx - 18, y: topY + 14, width: 36, height: 18, rx: 2,
              fill: 'var(--sk-card)', stroke: 'var(--sk-navy)', 'stroke-width': 1.8
            }));
            keyGroup.appendChild(mk('path', {
              d: `M${cx - 18} ${topY + 14} L${cx} ${topY + 24} L${cx + 18} ${topY + 14}`,
              fill: 'none', stroke: 'var(--sk-pale-border)', 'stroke-width': 1.6
            }));
          }
        }
      }
    }

    // Cache all animated element references
    this._el = {
      cloud1: q('cloud-1'),
      cloud2: q('cloud-2'),
      clockHour: q('clock-hour'),
      clockMin: q('clock-min'),
      clockSec: q('clock-sec'),
      fronds: q('plant-fronds'),
      tag: q('trolley-tag'),

      recBody: q('rec-body'),
      recHead: q('rec-head'),
      recEyes: q('rec-eyes'),
      recUL: q('rec-ul'),
      recFL: q('rec-fl'),
      recUR: q('rec-ur'),
      recFR: q('rec-fr'),

      leaf: q('turning-leaf'),
      leafBody: q('leaf-body'),
      leafLines: q('leaf-lines'),
      ribbon: q('notebook-ribbon'),

      phoneLed: q('phone-led'),
      phoneCord: q('phone-cord'),
      handset: q('phone-handset'),
      callArcs: q('call-arcs'),
      arc1: q('arc-1'),
      arc2: q('arc-2'),
      arc3: q('arc-3'),
      labelCall: q('label-call'),

      wShadow: q('w-shadow-el'),
      wUpper: q('w-upper'),
      wHead: q('w-head'),
      wEye: q('w-eye'),
      wTB: q('w-tb'),
      wSB: q('w-sb'),
      wFootB: q('w-foot-b'),
      wTF: q('w-tf'),
      wSF: q('w-sf'),
      wFootF: q('w-foot-f'),
      wUB: q('w-ub'),
      wFB: q('w-fb'),
      wUF: q('w-uf'),
      wFF: q('w-ff'),
      shortNote: q('short-note'),
    };

    this._step = 1;
    this._curStep = 1;
    this._callForceFull = false;
    this._turnEnterT = null;
  },

  step(n, api) {
    this._step = n;
    this._curStep = n;
    // Jumping straight to step 2 (at opening or later) ensures handset is already lifted cleanly
    if (n >= 2) {
      if ((api.stepStarted || 0) < 0.05) {
        this._callForceFull = true;
      }
      this._turnEnterT = api.stepStarted || 0;
    } else {
      this._turnEnterT = null;
      if ((api.stepStarted || 0) < 0.05) {
        this._callForceFull = false;
      }
    }
  },

  _clamp(v, a, b) {
    return v < a ? a : v > b ? b : v;
  },

  _smooth(v) {
    const c = this._clamp(v, 0, 1);
    return c * c * (3 - 2 * c);
  },

  _lerp(a, b, t) {
    return a + (b - a) * t;
  },

  _solveIK(sx, sy, tx, ty, L1, L2, bendDir) {
    const dx = tx - sx;
    const dy = ty - sy;
    const raw = Math.hypot(dx, dy) || 0.001;
    const d = this._clamp(raw, Math.abs(L1 - L2) + 0.5, L1 + L2 - 0.5);
    const ux = dx / raw;
    const uy = dy / raw;
    const px = uy * bendDir;
    const py = -ux * bendDir;
    const a = (L1 * L1 - L2 * L2 + d * d) / (2 * d);
    const h = Math.sqrt(Math.max(0, L1 * L1 - a * a));
    return {
      kx: sx + ux * a + px * h,
      ky: sy + uy * a + py * h,
      ex: sx + ux * d,
      ey: sy + uy * d,
    };
  },

  _placeLimb(el, x1, y1, x2, y2) {
    const deg = (Math.atan2(y2 - y1, x2 - x1) * 180) / Math.PI;
    el.setAttribute('transform', `translate(${x1.toFixed(1)} ${y1.toFixed(1)}) rotate(${deg.toFixed(1)})`);
  },

  _blinkScale(t, period, offset) {
    const p = (t + offset) % period;
    if (p > period - 0.16) {
      const q = (p - (period - 0.16)) / 0.16;
      return Math.max(0.12, Math.abs(q * 2 - 1));
    }
    return 1;
  },

  // Natural gait with truly planted stance feet along floorY = 810 (ankle height; sole sits on 824)
  _walkerFootState(progress, dist, numSteps, startX, dir) {
    // progress in [0, 1]; each foot alternates stance (planted!) and swing
    const stepF = progress * numSteps;
    const halfIdx = Math.floor(stepF);
    const f = stepF - halfIdx; // 0..1 within current step
    const stepLen = dist / numSteps;

    const footPos = (isRight) => {
      const isSwinging = (halfIdx % 2 === 0) ? isRight : !isRight;
      if (!isSwinging) {
        // Stance foot: planted at exact floor coordinate
        const stanceWorldIdx = halfIdx;
        const x = startX + dir * Math.min(dist, Math.max(0, (stanceWorldIdx - 0.5) * stepLen));
        return { x, y: 810, ang: 0 };
      }
      // Swing foot: arcs forward from previous stance to next stance
      const fromIdx = halfIdx - 1.5;
      const toIdx = halfIdx + 0.5;
      const u = this._smooth(f);
      const x0 = startX + dir * Math.min(dist, Math.max(0, fromIdx * stepLen));
      const x1 = startX + dir * Math.min(dist, Math.max(0, toIdx * stepLen));
      const x = this._lerp(x0, x1, u);
      const lift = Math.sin(f * Math.PI);
      const y = 810 - 22 * lift;
      const ang = dir * Math.sin((f - 0.5) * Math.PI) * 14;
      return { x, y, ang };
    };

    const bob = -7.5 * Math.abs(Math.sin(stepF * Math.PI));
    return {
      left: footPos(false),
      right: footPos(true),
      bob,
      stepF,
    };
  },

  _buildCordPath(x0, y0, x1, y1, coils, amp, sag) {
    const dx = x1 - x0;
    const dy = y1 - y0;
    const len = Math.hypot(dx, dy) || 1;
    const nx = -dy / len;
    const ny = dx / len;
    let d = `M${x0.toFixed(1)} ${y0.toFixed(1)}`;
    const steps = coils * 2;
    for (let i = 1; i <= steps; i++) {
      const u0 = (i - 0.5) / steps;
      const u1 = i / steps;
      const side = (i % 2 === 1) ? 1 : -1;
      const sag0 = sag * Math.sin(u0 * Math.PI);
      const sag1 = sag * Math.sin(u1 * Math.PI);
      const cx = x0 + dx * u0 + nx * side * amp;
      const cy = y0 + dy * u0 + sag0 + ny * side * amp;
      const ex = x0 + dx * u1;
      const ey = y0 + dy * u1 + sag1;
      d += ` Q${cx.toFixed(1)} ${cy.toFixed(1)} ${ex.toFixed(1)} ${ey.toFixed(1)}`;
    }
    return d;
  },

  draw(api, t) {
    const E = this._el;
    if (!E.clockSec) return;

    const step = this._step;
    const sinceStep = Math.max(0, t - (api.stepStarted || 0));

    // ---- 1. Quiet Ambient Motions (always alive) ----
    const c1x = ((t * 5.2) % 420) - 100;
    const c2x = ((t * 3.1 + 180) % 440) - 110;
    E.cloud1.setAttribute('transform', `translate(${c1x.toFixed(1)} 0)`);
    E.cloud2.setAttribute('transform', `translate(${c2x.toFixed(1)} 0)`);

    // Wall clock without digits (quiet steady tick)
    const secDeg = (t * 6) % 360;
    const minDeg = 60 + t * 0.1;
    const hourDeg = -35 + t * 0.008;
    E.clockSec.setAttribute('transform', `rotate(${secDeg.toFixed(1)})`);
    E.clockMin.setAttribute('transform', `rotate(${minDeg.toFixed(2)})`);
    E.clockHour.setAttribute('transform', `rotate(${hourDeg.toFixed(2)})`);

    // Potted plant gentle indoor breeze
    const plantDeg = Math.sin(t * 1.15) * 0.9;
    E.fronds.setAttribute('transform', `rotate(${plantDeg.toFixed(2)} 1474 718)`);

    // Luggage trolley tag subtle micro-swing
    const tagDeg = Math.sin(t * 1.7 + 0.8) * 2.1;
    E.tag.setAttribute('transform', `translate(1704 612) rotate(${tagDeg.toFixed(2)})`);

    // ---- 2. Walker Loop (T = 11.0 s, starts at x = 210 on t = 0 so hero is in frame!) ----
    const T_LOOP = 11.0;
    const u = (t + 2.0) % T_LOOP; // at t = 0 -> u = 2.0 (mid-walk in front of night window!)
    const X_START = -68;
    const X_DESK = 502;
    const DIST = X_DESK - X_START; // 570 px

    let bodyX = X_DESK;
    let hipY = 636;
    let facing = 1; // +1 right, -1 left
    let torsoDeg = 0;
    let headDeg = 0;
    let footL = { x: 468, y: 810, ang: 0 };
    let footR = { x: 522, y: 810, ang: 0 };
    let carryNote = true;
    let handTarget = { x: 560, y: 582 }; // world coords of front hand wrist
    let backHandTarget = { x: 486, y: 586 };
    let noteOnDesk = false;
    let noteAlpha = 1;
    let noteDeskX = 696;
    let noteDeskY = 608;
    let noteRot = -8;

    if (u < 4.0) {
      // Approach walk with planted feet
      const p = u / 4.0;
      bodyX = this._lerp(X_START, X_DESK, p);
      const gait = this._walkerFootState(p, DIST, 6, X_START, 1);
      hipY = 636 + gait.bob;
      footL = gait.left;
      footR = gait.right;
      torsoDeg = 3.5;
      headDeg = Math.sin(gait.stepF * Math.PI) * 1.6;
      const swing = Math.sin(gait.stepF * Math.PI);
      // Front arm holds Short note steadily forward
      handTarget = { x: bodyX + 94 + swing * 4, y: hipY - 56 + swing * 3 };
      // Back arm swings naturally opposite front leg
      backHandTarget = { x: bodyX - 8 - swing * 42, y: hipY - 38 + Math.abs(swing) * 8 };
      noteRot = -9 + swing * 2.5;
    } else if (u < 5.0) {
      // Plant feet, lean forward, lay Short note cleanly onto counter at (696, 608)
      const q = (u - 4.0) / 1.0; // 0..1
      const reach = q < 0.72 ? this._smooth(q / 0.72) : 1 - this._smooth((q - 0.72) / 0.28);
      bodyX = X_DESK;
      hipY = 636;
      torsoDeg = this._lerp(3.5, 9.5, reach);
      headDeg = this._lerp(0, 7, reach);
      footL = { x: 468, y: 810, ang: 0 };
      footR = { x: 522, y: 810, ang: 0 };

      const wristX = this._lerp(bodyX + 94, 656, reach);
      const wristY = this._lerp(580, 596, reach);
      handTarget = { x: wristX, y: wristY };
      backHandTarget = { x: bodyX - 18, y: hipY - 24 };

      if (q >= 0.72) {
        carryNote = false;
        noteOnDesk = true;
        // Subtle gentle landing settle
        const settle = Math.min(1, (q - 0.72) / 0.14);
        noteDeskX = 696;
        noteDeskY = this._lerp(600, 608, this._smooth(settle));
        noteRot = 0;
      } else {
        noteRot = this._lerp(-9, 0, reach);
      }
    } else if (u < 6.0) {
      // Withdraw arm, courteous nod, then smoothly turn to face left
      const q = (u - 5.0) / 1.0;
      bodyX = X_DESK;
      hipY = 636;
      footL = { x: 468, y: 810, ang: 0 };
      footR = { x: 522, y: 810, ang: 0 };
      const nod = Math.sin(this._clamp(q / 0.45, 0, 1) * Math.PI) * 8;
      torsoDeg = 0;
      headDeg = nod;
      if (q > 0.55) {
        const turnP = this._smooth((q - 0.55) / 0.45);
        facing = this._lerp(1, -1, turnP);
        if (Math.abs(facing) < 0.08) facing = facing >= 0 ? 0.08 : -0.08;
      }
      handTarget = { x: bodyX + 36 * Math.sign(facing), y: 614 };
      backHandTarget = { x: bodyX - 24 * Math.sign(facing), y: 612 };
      carryNote = false;
      noteOnDesk = true;
      noteDeskX = 696;
      noteDeskY = 608;
      noteRot = 0;
    } else if (u < 10.2) {
      // Walk back left with planted feet (no card in hand!)
      const p = (u - 6.0) / 4.2;
      facing = -1;
      bodyX = this._lerp(X_DESK, X_START, p);
      const gait = this._walkerFootState(p, DIST, 6, X_DESK, -1);
      hipY = 636 + gait.bob;
      footL = gait.left;
      footR = gait.right;
      torsoDeg = -3.0;
      headDeg = -Math.sin(gait.stepF * Math.PI) * 1.4;
      const swing = Math.sin(gait.stepF * Math.PI);
      handTarget = { x: bodyX - 18 - swing * 44, y: hipY - 30 + Math.abs(swing) * 8 };
      backHandTarget = { x: bodyX + 18 + swing * 44, y: hipY - 30 + Math.abs(swing) * 8 };
      carryNote = false;
      noteOnDesk = true;
      // Smoothly tuck previous note toward the ledger right before next cycle
      if (u > 9.0) {
        const tuck = this._smooth((u - 9.0) / 0.85);
        noteDeskX = this._lerp(696, 764, tuck);
        noteDeskY = 608;
        noteAlpha = 1 - tuck;
      } else {
        noteDeskX = 696;
        noteDeskY = 608;
      }
      noteRot = 0;
    } else {
      // Off-left edge resetting with next slip ready
      bodyX = X_START;
      hipY = 636;
      facing = 1;
      footL = { x: X_START - 24, y: 810, ang: 0 };
      footR = { x: X_START + 24, y: 810, ang: 0 };
      handTarget = { x: bodyX + 94, y: hipY - 56 };
      backHandTarget = { x: bodyX - 12, y: hipY - 38 };
      carryNote = true;
      noteOnDesk = false;
    }

    // Apply walker torso, head, shadow, eyes
    const sFace = facing < 0 ? -1 : 1;
    const absScaleX = Math.max(0.08, Math.abs(facing));
    E.wShadow.setAttribute('cx', bodyX.toFixed(1));
    E.wShadow.setAttribute('rx', (48 + Math.abs(footR.x - footL.x) * 0.22).toFixed(1));

    E.wUpper.setAttribute('transform', `translate(${bodyX.toFixed(1)} ${hipY.toFixed(1)}) rotate(${torsoDeg.toFixed(1)}) scale(${(sFace * absScaleX).toFixed(3)} 1)`);
    E.wHead.setAttribute('transform', `translate(2 -162) rotate(${(headDeg * sFace).toFixed(1)})`);
    const wBlink = this._blinkScale(t, 4.6, 1.3);
    E.wEye.setAttribute('transform', `translate(14 -36) scale(1 ${wBlink.toFixed(2)}) translate(-14 36)`);

    // Apply walker leg IK (thigh L1=94, shin L2=94)
    const hipL = bodyX - 10 * sFace;
    const hipR = bodyX + 10 * sFace;
    const kneeBend = sFace;
    const ikL = this._solveIK(hipL, hipY, footL.x, footL.y, 94, 94, kneeBend);
    const ikR = this._solveIK(hipR, hipY, footR.x, footR.y, 94, 94, kneeBend);
    this._placeLimb(E.wTB, hipL, hipY, ikL.kx, ikL.ky);
    this._placeLimb(E.wSB, ikL.kx, ikL.ky, ikL.ex, ikL.ey);
    E.wFootB.setAttribute('transform', `translate(${ikL.ex.toFixed(1)} ${ikL.ey.toFixed(1)}) rotate(${footL.ang.toFixed(1)}) scale(${sFace} 1)`);

    this._placeLimb(E.wTF, hipR, hipY, ikR.kx, ikR.ky);
    this._placeLimb(E.wSF, ikR.kx, ikR.ky, ikR.ex, ikR.ey);
    E.wFootF.setAttribute('transform', `translate(${ikR.ex.toFixed(1)} ${ikR.ey.toFixed(1)}) rotate(${footR.ang.toFixed(1)}) scale(${sFace} 1)`);

    // Apply walker arm IK (shoulder shifts with torso lean!)
    const tRad = (torsoDeg * Math.PI) / 180;
    const shX = bodyX + Math.sin(tRad) * 140;
    const shY = hipY - Math.cos(tRad) * 140;
    const armBend = -sFace;
    const ikAF = this._solveIK(shX, shY, handTarget.x, handTarget.y, 86, 82, armBend);
    const ikAB = this._solveIK(shX, shY, backHandTarget.x, backHandTarget.y, 84, 80, armBend);
    this._placeLimb(E.wUB, shX, shY, ikAB.kx, ikAB.ky);
    this._placeLimb(E.wFB, ikAB.kx, ikAB.ky, ikAB.ex, ikAB.ey);
    this._placeLimb(E.wUF, shX, shY, ikAF.kx, ikAF.ky);
    this._placeLimb(E.wFF, ikAF.kx, ikAF.ky, ikAF.ex, ikAF.ey);

    // Position the ONE hero Short note (either gripped in walker's front hand OR resting flat on counter)
    if (carryNote) {
      const fDeg = (Math.atan2(ikAF.ey - ikAF.ky, ikAF.ex - ikAF.kx) * 180) / Math.PI;
      const nx = ikAF.ex + Math.cos((fDeg * Math.PI) / 180) * 32;
      const ny = ikAF.ey + Math.sin((fDeg * Math.PI) / 180) * 32 - 8;
      E.shortNote.setAttribute('transform', `translate(${nx.toFixed(1)} ${ny.toFixed(1)}) rotate(${noteRot.toFixed(1)})`);
      E.shortNote.setAttribute('opacity', '1');
    } else if (noteOnDesk) {
      E.shortNote.setAttribute('transform', `translate(${noteDeskX.toFixed(1)} ${noteDeskY.toFixed(1)}) rotate(${noteRot.toFixed(1)})`);
      E.shortNote.setAttribute('opacity', noteAlpha.toFixed(2));
    }

    // ---- 3. Receptionist Breathing, Head Gaze & Handset Call Lift ----
    const breathY = Math.sin(t * 1.75) * 1.8;
    E.recBody.setAttribute('transform', `translate(0 ${breathY.toFixed(2)})`);

    // Call lifts smoothly right as the Short note lands (t = 2.6..4.1 s) — or immediately if jumped to Step 2
    const callLift = (this._callForceFull || step >= 2)
      ? Math.max(this._smooth((t - 2.6) / 1.15), step >= 2 ? this._smooth(sinceStep / 0.55) : 0, this._callForceFull ? 1 : 0)
      : this._smooth((t - 2.6) / 1.15);

    // Receptionist's right arm (viewer-right) lifts handset along an outward curved arc to her ear
    const cradleX = 1116;
    const cradleY = 544;
    const earX = 918;
    const earY = 432;
    const arcX = 1094;
    const arcY = 468;
    const m = 1 - callLift;
    const hx = m * m * cradleX + 2 * m * callLift * arcX + callLift * callLift * earX;
    const hy = m * m * cradleY + 2 * m * callLift * arcY + callLift * callLift * earY;
    const hRot = callLift * 124; // tilts earpiece snugly onto ear, mouthpiece near chin
    const talkNod = callLift > 0.9 ? Math.sin(t * 2.2) * 2.4 : 0;

    // Gentle micro sway when holding call
    const finalHx = hx + (callLift > 0.9 ? Math.sin(t * 2.2) * 1.5 : 0);
    const finalHy = hy + breathY + (callLift > 0.9 ? Math.cos(t * 1.8) * 1.4 : 0);
    E.handset.setAttribute('transform', `translate(${finalHx.toFixed(1)} ${finalHy.toFixed(1)}) rotate(${hRot.toFixed(1)})`);

    // Dynamic coiled phone cord from phone base jack (1056, 593) to bottom mouthpiece end of handset
    const hRad = (hRot * Math.PI) / 180;
    const cordEndX = finalHx + Math.cos(hRad) * 38;
    const cordEndY = finalHy + Math.sin(hRad) * 38 + 4;
    const cordSag = this._lerp(18, 44, callLift) + Math.sin(t * 2.5) * 2.5 * callLift;
    E.phoneCord.setAttribute('d', this._buildCordPath(1056, 593, cordEndX, cordEndY, 11, 7.5, cordSag));

    // Receptionist RIGHT arm IK (viewer-right side: shoulder 948, 492+breathY)
    const gripX = finalHx - Math.sin(hRad) * 10 + callLift * 26;
    const gripY = finalHy + Math.cos(hRad) * 10;
    const rShX = 948;
    const rShY = 492 + breathY;
    const ikRR = this._solveIK(rShX, rShY, gripX, gripY, 96, 90, -1);
    this._placeLimb(E.recUR, rShX, rShY, ikRR.kx, ikRR.ky);
    this._placeLimb(E.recFR, ikRR.kx, ikRR.ky, ikRR.ex, ikRR.ey);

    // Call orange indicator LED, acoustic arcs & label
    const callReady = this._smooth((callLift - 0.65) / 0.35);
    E.labelCall.setAttribute('opacity', callReady.toFixed(2));
    E.callArcs.setAttribute('opacity', callReady.toFixed(2));
    if (callReady > 0.02) {
      const pulse = (t * 1.4) % 1;
      E.arc1.setAttribute('opacity', (0.35 + 0.65 * Math.sin(pulse * Math.PI)).toFixed(2));
      E.arc2.setAttribute('opacity', (0.28 + 0.72 * Math.sin(((pulse + 0.72) % 1) * Math.PI)).toFixed(2));
      E.arc3.setAttribute('opacity', (0.22 + 0.78 * Math.sin(((pulse + 0.44) % 1) * Math.PI)).toFixed(2));
      E.phoneLed.setAttribute('fill', pulse < 0.62 ? 'var(--sk-accent)' : 'var(--sk-accent-soft)');
    } else {
      E.phoneLed.setAttribute('fill', 'var(--sk-pale-border)');
    }

    // ---- 4. Step 2: Turning Pages in the Large Notebook ----
    const turnBlend = step >= 2 ? this._smooth(sinceStep / 0.6) : 0;

    // Head tilts toward Short note on Step 1, then gently down onto Large notebook on Step 2
    let lookTilt = -3 + talkNod; // slightly left toward approaching colleague
    if (u >= 3.8 && u <= 5.4 && step === 1) lookTilt = -6;
    const headAngle = this._lerp(lookTilt, 4.5 + talkNod * 0.6, turnBlend);
    E.recHead.setAttribute('transform', `translate(885 456) rotate(${headAngle.toFixed(1)})`);
    const rBlink = this._blinkScale(t, 4.1, 0.4);
    E.recEyes.setAttribute('transform', `translate(0 -41) scale(1 ${rBlink.toFixed(2)}) translate(0 41)`);

    // Left arm (viewer-left, shoulder 822, 492+breathY) rests calmly in Step 1, turns pages in Step 2
    const lShX = 822;
    const lShY = 492 + breathY;
    let handLX = 804;
    let handLY = 588 + breathY;
    let ribbonDeg = Math.sin(t * 1.3) * 2.5;

    if (turnBlend > 0.01) {
      // Rhythmic continuous page turn loop (2.6 s per page)
      const pt = ((sinceStep % 2.6) / 2.6);
      let leafP = 0; // 0 = flat right, 1 = flat left
      let tx = 804;
      let ty = 588;

      if (pt < 0.22) {
        // Reach across toward right page margin
        const q = this._smooth(pt / 0.22);
        tx = this._lerp(828, 962, q);
        ty = this._lerp(572, 574, q);
        leafP = 0;
      } else if (pt < 0.72) {
        // Lift and turn sheet across spine from right to left
        const q = this._smooth((pt - 0.22) / 0.50);
        leafP = q;
        const th = q * Math.PI;
        tx = 895 + Math.cos(th) * 68;
        ty = 574 - Math.sin(th) * 44;
        ribbonDeg += Math.sin(th) * 11;
      } else if (pt < 0.88) {
        // Settle page flat on left stack
        tx = 828;
        ty = 574;
        leafP = 1;
      } else {
        // Relax back toward next sheet grab
        const q = this._smooth((pt - 0.88) / 0.12);
        tx = this._lerp(828, 840, q);
        ty = this._lerp(574, 572, q);
        leafP = 0;
      }

      handLX = this._lerp(handLX, tx, turnBlend);
      handLY = this._lerp(handLY, ty, turnBlend);

      // Draw curved turning sheet with matching curved ruled lines
      if (pt >= 0.22 && pt < 0.86) {
        const theta = leafP * Math.PI;
        const topX = 895 + Math.cos(theta) * 108;
        const topY = 550 - Math.sin(theta) * 44;
        const botX = 895 + Math.cos(theta) * 112;
        const botY = 588 - Math.sin(theta) * 24;
        const ctrlLift = Math.sin(theta) * 26;
        const topCx = (895 + topX) * 0.5;
        const topCy = (562 + topY) * 0.5 - ctrlLift;
        const botCx = (895 + botX) * 0.5;
        const botCy = (594 + botY) * 0.5 - ctrlLift * 0.55;

        E.leaf.setAttribute('opacity', turnBlend.toFixed(2));
        E.leafBody.setAttribute('fill', leafP < 0.5 ? 'var(--sk-card)' : 'var(--sk-pale)');
        E.leafBody.setAttribute(
          'd',
          `M895 594 Q${botCx.toFixed(1)} ${botCy.toFixed(1)} ${botX.toFixed(1)} ${botY.toFixed(1)} L${topX.toFixed(1)} ${topY.toFixed(1)} Q${topCx.toFixed(1)} ${topCy.toFixed(1)} 895 562 Z`
        );
        // 4 curved ruled lines across turning sheet
        let ld = '';
        for (let k = 1; k <= 4; k++) {
          const frac = k / 5;
          const sy = 562 + (594 - 562) * frac;
          const ey = topY + (botY - topY) * frac;
          const ex = topX + (botX - topX) * frac;
          const cy = topCy + (botCy - topCy) * frac;
          const cx = topCx + (botCx - topCx) * frac;
          ld += ` M895 ${sy.toFixed(1)} Q${cx.toFixed(1)} ${cy.toFixed(1)} ${ex.toFixed(1)} ${ey.toFixed(1)}`;
        }
        E.leafLines.setAttribute('d', ld);
      } else {
        E.leaf.setAttribute('opacity', '0');
      }
    } else {
      E.leaf.setAttribute('opacity', '0');
    }

    E.ribbon.setAttribute('transform', `translate(895 594) rotate(${ribbonDeg.toFixed(1)})`);

    const ikRL = this._solveIK(lShX, lShY, handLX, handLY, 92, 88, -1);
    this._placeLimb(E.recUL, lShX, lShY, ikRL.kx, ikRL.ky);
    this._placeLimb(E.recFL, ikRL.kx, ikRL.ky, ikRL.ex, ikRL.ey);
  },

  dispose() {
    this._el = {};
  },
});
