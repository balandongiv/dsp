Scene.register('cups-and-balls', (function () {
  'use strict';

  const SVG_NS = 'http://www.w3.org/2000/svg';
  const RAD2DEG = 180 / Math.PI;
  const DEG2RAD = Math.PI / 180;

  // Geometry constants matching scene.svg.js
  const BALL_R = 17;
  const CUP_X = [760, 1030, 1300, 1570];
  const CUP_FLOOR_Y = 761;
  const TRAP_Y = 786;
  const TROUGH_Y = 784;

  // Main descending rail
  const RAIL_X0 = 738;
  const RAIL_Y0 = 464; // ball center y on top of rail at x=738 (switch-1 pivot at 482)
  const RAIL_SLOPE = 26 / 270;
  const SWITCH_PIVOTS = [
    { x: 738, y: 482 },
    { x: 1008, y: 508 },
    { x: 1278, y: 534 }
  ];
  const SWITCH_OPEN_DEG = 60;

  // Turning gate & pawl
  const GATE_CX = 760;
  const GATE_CY = 396;
  const PAWL_CX = 804;
  const PAWL_CY = 388;

  // Lift tower chain geometry
  const LIFT_X = 595;
  const LIFT_TOP_Y = 304;
  const LIFT_BOT_Y = 764;
  const LIFT_H = LIFT_BOT_Y - LIFT_TOP_Y; // 460
  const R_SP = 17;
  const HALF_ARC = Math.PI * R_SP;
  const Q_ARC = HALF_ARC * 0.5;
  const L_CHAIN = 2 * LIFT_H + 2 * Math.PI * R_SP;
  const NUM_LINKS = 30;
  const NUM_BUCKETS = 10;
  const LINK_PITCH = L_CHAIN / NUM_LINKS;
  const BUCKET_PITCH = L_CHAIN / NUM_BUCKETS;
  const V_CHAIN = 186; // px/s continuous steady speed
  const T_BUCKET = BUCKET_PITCH / V_CHAIN;
  const S_DISCHARGE = Q_ARC + LIFT_H + HALF_ARC * 0.78;
  const T_LIFT_RIDE = S_DISCHARGE / V_CHAIN;
  const T_CHUTE_TO_HOPPER = 0.42;

  // Crank drive
  const CRANK_X = 550;
  const CRANK_Y = 718;

  // Hopper queue slots (hexagonal close-packed, touching, bottom-to-top)
  const HEX_DY = BALL_R * Math.sqrt(3); // ~29.445
  const HOPPER_SLOTS = [
    { x: 760, y: 346 },
    { x: 743, y: 346 - HEX_DY },
    { x: 777, y: 346 - HEX_DY },
    { x: 760, y: 346 - 2 * HEX_DY },
    { x: 726, y: 346 - 2 * HEX_DY },
    { x: 794, y: 346 - 2 * HEX_DY },
    { x: 743, y: 346 - 3 * HEX_DY },
    { x: 777, y: 346 - 3 * HEX_DY }
  ];

  // Even distribution rest positions (2 per cup, touching, exact SVG rest coords)
  const EVEN_POS = [
    { x: 743, y: CUP_FLOOR_Y, cup: 0 },
    { x: 777, y: CUP_FLOOR_Y, cup: 0 },
    { x: 1013, y: CUP_FLOOR_Y, cup: 1 },
    { x: 1047, y: CUP_FLOOR_Y, cup: 1 },
    { x: 1283, y: CUP_FLOOR_Y, cup: 2 },
    { x: 1317, y: CUP_FLOOR_Y, cup: 2 },
    { x: 1553, y: CUP_FLOOR_Y, cup: 3 },
    { x: 1587, y: CUP_FLOOR_Y, cup: 3 }
  ];

  // Concentrated rest positions in Cup 3 (cx=1300, 8 balls hexagonal close-packed)
  const CONC_SLOTS = [
    { x: 1266, y: CUP_FLOOR_Y, cup: 2 },
    { x: 1334, y: CUP_FLOOR_Y, cup: 2 },
    { x: 1300, y: CUP_FLOOR_Y, cup: 2 },
    { x: 1283, y: CUP_FLOOR_Y - HEX_DY, cup: 2 },
    { x: 1317, y: CUP_FLOOR_Y - HEX_DY, cup: 2 },
    { x: 1249, y: CUP_FLOOR_Y - HEX_DY, cup: 2 },
    { x: 1351, y: CUP_FLOOR_Y - HEX_DY, cup: 2 },
    { x: 1300, y: CUP_FLOOR_Y - 2 * HEX_DY, cup: 2 }
  ];

  // Release order for even distribution (round-robin across cups 1..4, twice)
  const EVEN_RELEASE_ORDER = [0, 2, 4, 6, 1, 3, 5, 7];
  // Release order for concentrated distribution (left-to-right drain order)
  const CONC_RELEASE_ORDER = [0, 1, 2, 3, 4, 5, 6, 7];
  // Drain order from Cup 3 (bottom row first, then middle, then top)
  const CONC_DRAIN_ORDER = [0, 2, 1, 3, 4, 5, 6, 7];

  // Rail kinematics
  const RAIL_V0 = 365;
  const RAIL_ACC = 145;
  const GRAVITY = 1580;
  const TROUGH_SPEED = 430;
  const BEAT_EVEN = 0.62;
  const BEAT_CONC = 0.56;

  // Step 3 replay loop timings
  // Clock rate for the existing drain, lift and chute paths.
  const TRANSFER_RATE = 2.8;
  const STEP3_HALF_A = 22.4;
  const STEP3_CYCLE = 42.0;

  // State & cached DOM references
  let currentStep = 1;
  let els = null;
  let previousStepStart = null;
  let driveStart = 0;
  let driveTime = 0;

  // Math helpers
  function clamp(v, lo, hi) {
    return v < lo ? lo : (v > hi ? hi : v);
  }

  function lerp(a, b, u) {
    return a + (b - a) * u;
  }

  function mod(a, n) {
    return ((a % n) + n) % n;
  }

  function smoothstep(u) {
    const c = clamp(u, 0, 1);
    return c * c * (3 - 2 * c);
  }

  function easeOutCubic(u) {
    const c = clamp(u, 0, 1);
    const inv = 1 - c;
    return 1 - inv * inv * inv;
  }

  function easeOutBack(u) {
    const c = clamp(u, 0, 1);
    const s = 1.15;
    const t = c - 1;
    return 1 + (s + 1) * t * t * t + s * t * t;
  }

  function quadBezier(p0, p1, p2, u) {
    const c = clamp(u, 0, 1);
    const m = 1 - c;
    return m * m * p0 + 2 * m * c * p1 + c * c * p2;
  }

  function svgEl(tag, attrs) {
    const el = document.createElementNS(SVG_NS, tag);
    for (const k in attrs) {
      el.setAttribute(k, String(attrs[k]));
    }
    return el;
  }

  // Time to travel dx along the inclined rail
  function railTimeForDist(dx) {
    if (dx <= 0) return 0;
    return (-RAIL_V0 + Math.sqrt(RAIL_V0 * RAIL_V0 + 2 * RAIL_ACC * dx)) / RAIL_ACC;
  }

  // Precomputed rail travel times to each cup chute
  const RAIL_DX = CUP_X.map(cx => cx - RAIL_X0);
  const RAIL_TIME = RAIL_DX.map(dx => railTimeForDist(dx));

  // Stadium loop point & tangent angle (clockwise: bottom -> left UP -> top -> right DOWN)
  function chainPoint(sRaw) {
    const s = mod(sRaw, L_CHAIN);
    const s1 = Q_ARC;
    const s2 = s1 + LIFT_H;
    const s3 = s2 + HALF_ARC;
    const s4 = s3 + LIFT_H;

    let x, y, deg;
    if (s < s1) {
      const a = Math.PI * 0.5 + s / R_SP;
      x = LIFT_X + R_SP * Math.cos(a);
      y = LIFT_BOT_Y + R_SP * Math.sin(a);
      deg = a * RAD2DEG + 90;
    } else if (s < s2) {
      x = LIFT_X - R_SP;
      y = LIFT_BOT_Y - (s - s1);
      deg = 270;
    } else if (s < s3) {
      const a = Math.PI + (s - s2) / R_SP;
      x = LIFT_X + R_SP * Math.cos(a);
      y = LIFT_TOP_Y + R_SP * Math.sin(a);
      deg = a * RAD2DEG + 90;
    } else if (s < s4) {
      x = LIFT_X + R_SP;
      y = LIFT_TOP_Y + (s - s3);
      deg = 90;
    } else {
      const a = (s - s4) / R_SP;
      x = LIFT_X + R_SP * Math.cos(a);
      y = LIFT_BOT_Y + R_SP * Math.sin(a);
      deg = a * RAD2DEG + 90;
    }

    const normRad = (deg - 90) * DEG2RAD;
    return {
      x: x,
      y: y,
      deg: deg,
      nx: Math.cos(normRad),
      ny: Math.sin(normRad)
    };
  }

  // Evaluate a ball's position and spin after release from the turning gate (u >= 0)
  function evalReleaseJourney(u, targetPos, spinOffset) {
    const cupIdx = targetPos.cup;
    const chuteX = CUP_X[cupIdx];
    const tGate = 0.24;
    const tElbow = 0.12;
    const tRailStart = tGate + tElbow;
    const tRailDur = RAIL_TIME[cupIdx];
    const tDropStart = tRailStart + tRailDur;
    const yChuteTop = RAIL_Y0 + RAIL_DX[cupIdx] * RAIL_SLOPE;
    const dropDist = Math.max(20, targetPos.y - yChuteTop);
    const tFall = Math.sqrt((2 * dropDist) / GRAVITY);
    const tLand = tDropStart + tFall;
    const tBounce = 0.28;

    let x, y, spin;

    if (u < tGate) {
      const f = smoothstep(u / tGate);
      x = quadBezier(760, 734, 726, f);
      y = quadBezier(346, 396, 444, f);
      spin = spinOffset - f * 85;
    } else if (u < tRailStart) {
      const f = (u - tGate) / tElbow;
      x = quadBezier(726, 728, RAIL_X0, f);
      y = quadBezier(444, 462, RAIL_Y0, f);
      spin = spinOffset - 85 + f * 70;
    } else if (u < tDropStart) {
      const dt = u - tRailStart;
      const dist = RAIL_V0 * dt + 0.5 * RAIL_ACC * dt * dt;
      x = RAIL_X0 + dist;
      y = RAIL_Y0 + dist * RAIL_SLOPE;
      spin = spinOffset - 15 + (dist / BALL_R) * RAD2DEG;
    } else if (u < tLand) {
      const dt = u - tDropStart;
      const fFall = dt / tFall;
      y = yChuteTop + 0.5 * GRAVITY * dt * dt;
      // Stay centered inside chute until clearing cup rim (y=644), then ease to slot x
      const xGuide = y > 640 ? smoothstep((y - 640) / Math.max(20, targetPos.y - 640)) : 0;
      x = lerp(chuteX, targetPos.x, xGuide);
      const railSpin = (RAIL_DX[cupIdx] / BALL_R) * RAD2DEG;
      spin = spinOffset - 15 + railSpin + fFall * 55;
    } else if (u < tLand + tBounce) {
      const fb = (u - tLand) / tBounce;
      // Damped double-bounce settle
      const bounceH = Math.abs(Math.sin(fb * Math.PI * 2)) * (1 - fb) * 11;
      x = targetPos.x;
      y = targetPos.y - bounceH;
      const railSpin = (RAIL_DX[cupIdx] / BALL_R) * RAD2DEG;
      spin = spinOffset - 15 + railSpin + 55 + (targetPos.x - chuteX) * 1.4 * easeOutCubic(fb);
    } else {
      x = targetPos.x;
      y = targetPos.y;
      const railSpin = (RAIL_DX[cupIdx] / BALL_R) * RAD2DEG;
      spin = spinOffset - 15 + railSpin + 55 + (targetPos.x - chuteX) * 1.4;
    }

    return { x: x, y: y, spin: spin };
  }

  // Evaluate a smooth hopper slot position for fractional queue index qFloat
  function evalHopperSlot(qFloat) {
    const q = clamp(qFloat, 0, HOPPER_SLOTS.length - 1);
    const i0 = Math.floor(q);
    const i1 = Math.min(HOPPER_SLOTS.length - 1, i0 + 1);
    const f = smoothstep(q - i0);
    return {
      x: lerp(HOPPER_SLOTS[i0].x, HOPPER_SLOTS[i1].x, f),
      y: lerp(HOPPER_SLOTS[i0].y, HOPPER_SLOTS[i1].y, f)
    };
  }

  // Evaluate a full Drain -> Trough -> Lift -> Hopper -> Rail -> Cup cycle
  function evalTransferCycle(t, tStart, config, outState) {
    const {
      fromPositions,   // array[8] indexed by ballId -> {x, y, cup}
      toPositions,     // array[8] indexed by ballId -> {x, y, cup}
      drainOrder,      // array[8] of ballIds in order of entering lift
      releaseOrder,    // array[8] of ballIds in order of leaving hopper (same as drainOrder for FIFO)
      beat,            // seconds between gate releases
      tWait,           // minimum seconds before first bucket pickup
      isConcentrated,  // boolean: true if routing all to Cup 3
      switchBaseMode   // 'even' or 'conc'
    } = config;

    // Snap first pickup to an exact passing lift bucket at s=0
    const minS = (tStart + tWait) * V_CHAIN;
    const firstBucketIdx = Math.ceil(minS / BUCKET_PITCH);
    const tPickup0 = (firstBucketIdx * BUCKET_PITCH) / V_CHAIN;

    const tHopperIn0 = tPickup0 + T_LIFT_RIDE + T_CHUTE_TO_HOPPER;
    const tRelease0 = tHopperIn0 + 0.62;

    // Compute how many balls have been released from the hopper (smooth float)
    let releasedFloat = 0;
    let gateDeg = 0;
    let pawlDeg = 0;

    for (let k = 0; k < 8; k++) {
      const tRel = tRelease0 + k * beat;
      const uRel = t - tRel;
      if (uRel > 0) {
        releasedFloat += clamp(uRel / 0.24, 0, 1);
        const adv = easeOutBack(clamp(uRel / 0.32, 0, 1));
        gateDeg += 60 * adv;
        if (uRel < 0.30) {
          const pk = uRel < 0.16 ? smoothstep(uRel / 0.16) : 1 - smoothstep((uRel - 0.16) / 0.14);
          pawlDeg = Math.min(pawlDeg, -22 * pk);
        }
      }
    }

    // Track trapdoor open windows per cup
    const trapOpen = [0, 0, 0, 0];
    const cupDropMin = [Infinity, Infinity, Infinity, Infinity];
    const cupDropMax = [-Infinity, -Infinity, -Infinity, -Infinity];

    // Precompute per-ball drop timings
    const tDrops = new Array(8);
    const tPickups = new Array(8);
    for (let k = 0; k < 8; k++) {
      const ballId = drainOrder[k];
      const src = fromPositions[ballId];
      const tPick = tPickup0 + k * T_BUCKET;
      const tTrough = Math.max(0.15, (src.x - LIFT_X) / TROUGH_SPEED);
      const tDrop = tPick - tTrough - 0.22;
      tPickups[k] = tPick;
      tDrops[k] = tDrop;
      if (tDrop < cupDropMin[src.cup]) cupDropMin[src.cup] = tDrop;
      if (tDrop > cupDropMax[src.cup]) cupDropMax[src.cup] = tDrop;
    }

    for (let c = 0; c < 4; c++) {
      if (cupDropMin[c] < Infinity) {
        const openStart = cupDropMin[c] - 0.16;
        const closeStart = cupDropMax[c] + 0.28;
        if (t >= openStart && t < closeStart) {
          trapOpen[c] = smoothstep((t - openStart) / 0.18);
        } else if (t >= closeStart) {
          trapOpen[c] = 1 - smoothstep((t - closeStart) / 0.24);
        }
      }
    }

    // Position all 8 balls
    for (let k = 0; k < 8; k++) {
      const ballId = drainOrder[k];
      const src = fromPositions[ballId];
      const dst = toPositions[ballId];
      const tDrop = tDrops[k];
      const tPick = tPickups[k];
      const tDisch = tPick + T_LIFT_RIDE;
      const tHopIn = tDisch + T_CHUTE_TO_HOPPER;
      const tRel = tRelease0 + k * beat;

      let x, y, spin;

      if (t < tDrop) {
        // Waiting in source cup; if draining from Cup 3, upper balls settle down slightly?
        // Keep steady until their turn to drop through the trapdoor
        x = src.x;
        y = src.y;
        spin = ballId * 37;
      } else if (t < tDrop + 0.22) {
        // Dropping through cup trapdoor into under-cup return trough
        const f = (t - tDrop) / 0.22;
        const fDrop = f * f;
        x = lerp(src.x, CUP_X[src.cup], smoothstep(f));
        y = lerp(src.y, TROUGH_Y, fDrop);
        spin = ballId * 37 - f * 25;
      } else if (t < tPick) {
        // Rolling left along under-cup return trough into lift intake boot
        const dt = t - (tDrop + 0.22);
        const dur = Math.max(0.01, tPick - (tDrop + 0.22));
        const f = dt / dur;
        const startX = CUP_X[src.cup];
        x = lerp(startX, LIFT_X, f);
        // Gentle dip up into bottom bucket at very end
        const liftScoop = f > 0.88 ? smoothstep((f - 0.88) / 0.12) : 0;
        y = lerp(TROUGH_Y, LIFT_BOT_Y + R_SP + 10, liftScoop);
        spin = ballId * 37 - 25 - ((startX - x) / BALL_R) * RAD2DEG;
      } else if (t < tDisch) {
        // Riding inside the exact synchronized lift bucket
        const s = (t - tPick) * V_CHAIN;
        const pt = chainPoint(s);
        x = pt.x + pt.nx * 10;
        y = pt.y + pt.ny * 10;
        spin = ballId * 37 - 180 + pt.deg;
      } else if (t < tHopIn) {
        // Tipping over top discharge chute into hopper
        const f = (t - tDisch) / T_CHUTE_TO_HOPPER;
        const ptEnd = chainPoint(S_DISCHARGE);
        const startX = ptEnd.x + ptEnd.nx * 10;
        const startY = ptEnd.y + ptEnd.ny * 10;
        const qSlot = evalHopperSlot(k - releasedFloat);
        x = quadBezier(startX, 686, qSlot.x, smoothstep(f));
        y = quadBezier(startY, 272, qSlot.y, smoothstep(f));
        spin = ballId * 37 + f * 160;
      } else if (t < tRel) {
        // Queued in hopper, settling smoothly downward as earlier balls exit
        const qSlot = evalHopperSlot(k - releasedFloat);
        x = qSlot.x;
        y = qSlot.y;
        spin = ballId * 37 + 160 + (k - releasedFloat) * 12;
      } else {
        // Released from turning gate -> rail -> drop chute -> target cup
        const res = evalReleaseJourney(t - tRel, dst, ballId * 37 + 160);
        x = res.x;
        y = res.y;
        spin = res.spin;
      }

      outState.balls[ballId] = { x: x, y: y, spin: spin };
    }

    // Compute switch angles
    const sw = [0, 0, 0];
    if (switchBaseMode === 'conc') {
      // In Step 2 / concentrated phase: Switch 1 & 2 stay closed, Switch 3 swings open early
      const swOpen = smoothstep((t - (tStart + 0.25)) / 0.45);
      sw[0] = 0;
      sw[1] = 0;
      sw[2] = SWITCH_OPEN_DEG * swOpen;
    } else {
      // Dynamic switches for even distribution: open briefly for each ball targeting cup 0, 1, or 2
      for (let k = 0; k < 8; k++) {
        const ballId = drainOrder[k];
        const targetCup = toPositions[ballId].cup;
        if (targetCup < 3) {
          const tCross = tRelease0 + k * beat + 0.36 + RAIL_TIME[targetCup];
          const winOpen = 1 - smoothstep(Math.abs(t - tCross) - 0.14 > 0 ? (Math.abs(t - tCross) - 0.14) / 0.16 : 0);
          if (winOpen > sw[targetCup]) sw[targetCup] = winOpen;
        }
      }
      sw[0] *= SWITCH_OPEN_DEG;
      sw[1] *= SWITCH_OPEN_DEG;
      sw[2] *= SWITCH_OPEN_DEG;
    }

    outState.gateDeg = gateDeg;
    outState.pawlDeg = pawlDeg;
    outState.switches = sw;
    outState.traps = trapOpen;
    outState.tRelease0 = tRelease0;
  }

  // Evaluate Step 1: all 8 balls start in hopper and roll 2 per cup
  function evalStep1(elapsed, outState) {
    const tRelease0 = 0.45;
    let releasedFloat = 0;
    let gateDeg = 0;
    let pawlDeg = 0;

    for (let k = 0; k < 8; k++) {
      const tRel = tRelease0 + k * BEAT_EVEN;
      const uRel = elapsed - tRel;
      if (uRel > 0) {
        releasedFloat += clamp(uRel / 0.24, 0, 1);
        gateDeg += 60 * easeOutBack(clamp(uRel / 0.32, 0, 1));
        if (uRel < 0.30) {
          const pk = uRel < 0.16 ? smoothstep(uRel / 0.16) : 1 - smoothstep((uRel - 0.16) / 0.14);
          pawlDeg = Math.min(pawlDeg, -22 * pk);
        }
      }
    }

    const sw = [0, 0, 0];

    for (let k = 0; k < 8; k++) {
      const ballId = EVEN_RELEASE_ORDER[k];
      const dst = EVEN_POS[ballId];
      const tRel = tRelease0 + k * BEAT_EVEN;
      const uRel = elapsed - tRel;

      if (uRel < 0) {
        const qSlot = evalHopperSlot(k - releasedFloat);
        outState.balls[ballId] = {
          x: qSlot.x,
          y: qSlot.y,
          spin: ballId * 37 + (k - releasedFloat) * 14
        };
      } else {
        outState.balls[ballId] = evalReleaseJourney(uRel, dst, ballId * 37);
      }

      if (dst.cup < 3) {
        const tCross = tRel + 0.36 + RAIL_TIME[dst.cup];
        const distT = Math.abs(elapsed - tCross);
        const winOpen = distT <= 0.14 ? 1 : (distT < 0.30 ? 1 - smoothstep((distT - 0.14) / 0.16) : 0);
        if (winOpen > sw[dst.cup]) sw[dst.cup] = winOpen;
      }
    }

    outState.gateDeg = gateDeg;
    outState.pawlDeg = pawlDeg;
    outState.switches = [sw[0] * SWITCH_OPEN_DEG, sw[1] * SWITCH_OPEN_DEG, sw[2] * SWITCH_OPEN_DEG];
    outState.traps = [0, 0, 0, 0];
    outState.cup3Highlight = 0;
  }

  // Build mapping arrays for concentrated & even targets
  const CONC_BY_BALL = new Array(8);
  for (let i = 0; i < 8; i++) {
    CONC_BY_BALL[CONC_RELEASE_ORDER[i]] = CONC_SLOTS[i];
  }

  // Even targets ordered so draining from Cup 3 distributes round-robin into EVEN_POS
  const EVEN_FROM_CONC_BY_BALL = new Array(8);
  for (let k = 0; k < 8; k++) {
    const ballId = CONC_DRAIN_ORDER[k];
    const targetBallSlot = EVEN_RELEASE_ORDER[k];
    EVEN_FROM_CONC_BY_BALL[ballId] = EVEN_POS[targetBallSlot];
  }

  // Reverse drain order from EVEN_FROM_CONC_BY_BALL left-to-right by x
  const EVEN_FROM_CONC_DRAIN_ORDER = [0, 1, 2, 3, 4, 5, 6, 7].sort(
    (a, b) => EVEN_FROM_CONC_BY_BALL[a].x - EVEN_FROM_CONC_BY_BALL[b].x
  );
  const CONC_FROM_EVEN_BY_BALL = new Array(8);
  for (let k = 0; k < 8; k++) {
    CONC_FROM_EVEN_BY_BALL[EVEN_FROM_CONC_DRAIN_ORDER[k]] = CONC_SLOTS[k];
  }

  // Build repeated lift chain links and buckets in setup
  function buildLiftChain(linksGroup, bucketsGroup) {
    linksGroup.textContent = '';
    bucketsGroup.textContent = '';

    const linkEls = [];
    for (let i = 0; i < NUM_LINKS; i++) {
      const g = svgEl('g', { id: 'cups-and-balls-link-' + i });
      g.appendChild(svgEl('rect', {
        x: -11, y: -4.5, width: 22, height: 9, rx: 4.5,
        fill: 'var(--sk-pale-strong)',
        stroke: 'var(--sk-navy)',
        'stroke-width': 2.4
      }));
      g.appendChild(svgEl('circle', { cx: -6.5, cy: 0, r: 2, fill: 'var(--sk-navy)' }));
      g.appendChild(svgEl('circle', { cx: 6.5, cy: 0, r: 2, fill: 'var(--sk-navy)' }));
      linksGroup.appendChild(g);
      linkEls.push(g);
    }

    const bucketEls = [];
    for (let i = 0; i < NUM_BUCKETS; i++) {
      const g = svgEl('g', { id: 'cups-and-balls-bucket-' + i });
      g.appendChild(svgEl('path', {
        d: 'M-14,-1 L12,-1 L15,-20 L-11,-22 Z',
        fill: 'var(--sk-blue-mid)',
        stroke: 'var(--sk-navy)',
        'stroke-width': 2.6,
        'stroke-linejoin': 'round'
      }));
      g.appendChild(svgEl('line', {
        x1: -9, y1: -17, x2: 12, y2: -15.5,
        stroke: 'var(--sk-pale)',
        'stroke-width': 2.4,
        'stroke-linecap': 'round'
      }));
      g.appendChild(svgEl('circle', {
        cx: 0, cy: -1, r: 2.8,
        fill: 'var(--sk-pale)',
        stroke: 'var(--sk-navy)',
        'stroke-width': 2
      }));
      bucketsGroup.appendChild(g);
      bucketEls.push(g);
    }

    return { linkEls: linkEls, bucketEls: bucketEls };
  }

  return {
    setup(api) {
      const root = api.slide;
      const q = sel => root.querySelector(sel);

      const linksGroup = q('#cups-and-balls-lift-links');
      const bucketsGroup = q('#cups-and-balls-lift-buckets');
      const chain = (linksGroup && bucketsGroup)
        ? buildLiftChain(linksGroup, bucketsGroup)
        : { linkEls: [], bucketEls: [] };

      const balls = [];
      const ballSpins = [];
      for (let i = 0; i < 8; i++) {
        balls.push(q('#cups-and-balls-ball-' + i));
        ballSpins.push(q('#cups-and-balls-ball-' + i + '-spin'));
      }

      els = {
        sprocketTop: q('#cups-and-balls-lift-sprocket-top'),
        sprocketBot: q('#cups-and-balls-lift-sprocket-bottom'),
        crank: q('#cups-and-balls-crank-drive'),
        gate: q('#cups-and-balls-gate'),
        pawl: q('#cups-and-balls-pawl'),
        switches: [
          q('#cups-and-balls-switch-1'),
          q('#cups-and-balls-switch-2'),
          q('#cups-and-balls-switch-3')
        ],
        traps: [
          q('#cups-and-balls-trap-1'),
          q('#cups-and-balls-trap-2'),
          q('#cups-and-balls-trap-3'),
          q('#cups-and-balls-trap-4')
        ],
        balls: balls,
        ballSpins: ballSpins,
        cup3Highlight: q('#cups-and-balls-cup3-highlight'),
        linksGroup: linksGroup,
        bucketsGroup: bucketsGroup,
        linkEls: chain.linkEls,
        bucketEls: chain.bucketEls
      };

      currentStep = 1;
      previousStepStart = null;
      driveStart = 0;
      driveTime = 0;
    },

    step(n) {
      currentStep = n;
      previousStepStart = null;
    },

    draw(api, t, dt) {
      if (!els) return;

      const realStart = api.stepStarted || 0;
      const realElapsed = Math.max(0, t - realStart);
      if (previousStepStart !== realStart) {
        previousStepStart = realStart;
        driveStart = currentStep === 1 ? 0 : driveTime;
      }
      const elapsed = realElapsed * (currentStep === 1 ? 1 : TRANSFER_RATE);
      const tStart = driveStart;
      t = driveStart + elapsed;
      driveTime = t;

      // 1. Quiet continuous motion: lift chain, sprockets & mechanical crank drive
      const chainDist = t * V_CHAIN;
      const sprocketDeg = (chainDist / R_SP) * RAD2DEG;
      const crankDeg = sprocketDeg * 0.5;

      if (els.sprocketTop) {
        els.sprocketTop.setAttribute('transform', 'translate(' + LIFT_X + ' ' + LIFT_TOP_Y + ') rotate(' + sprocketDeg.toFixed(1) + ')');
      }
      if (els.sprocketBot) {
        els.sprocketBot.setAttribute('transform', 'translate(' + LIFT_X + ' ' + LIFT_BOT_Y + ') rotate(' + sprocketDeg.toFixed(1) + ')');
      }
      if (els.crank) {
        els.crank.setAttribute('transform', 'translate(' + CRANK_X + ' ' + CRANK_Y + ') rotate(' + crankDeg.toFixed(1) + ')');
      }

      for (let i = 0; i < els.linkEls.length; i++) {
        const pt = chainPoint(chainDist + i * LINK_PITCH);
        els.linkEls[i].setAttribute('transform', 'translate(' + pt.x.toFixed(1) + ' ' + pt.y.toFixed(1) + ') rotate(' + pt.deg.toFixed(1) + ')');
      }
      for (let i = 0; i < els.bucketEls.length; i++) {
        const pt = chainPoint(chainDist + i * BUCKET_PITCH);
        els.bucketEls[i].setAttribute('transform', 'translate(' + pt.x.toFixed(1) + ' ' + pt.y.toFixed(1) + ') rotate(' + pt.deg.toFixed(1) + ')');
      }

      // 2. Step-dependent ball & mechanism state
      const state = {
        balls: new Array(8),
        gateDeg: 0,
        pawlDeg: 0,
        switches: [0, 0, 0],
        traps: [0, 0, 0, 0],
        cup3Highlight: 0
      };

      if (currentStep <= 1) {
        evalStep1(elapsed, state);
      } else if (currentStep === 2) {
        evalTransferCycle(t, tStart, {
          fromPositions: EVEN_POS,
          toPositions: CONC_BY_BALL,
          drainOrder: CONC_RELEASE_ORDER,
          releaseOrder: CONC_RELEASE_ORDER,
          beat: BEAT_CONC,
          tWait: 0.72,
          isConcentrated: true,
          switchBaseMode: 'conc'
        }, state);

        // Cup 3 accent highlight fades in smoothly in Step 2 and breathes gently
        const fade = smoothstep((elapsed - 0.35) / 0.65);
        state.cup3Highlight = fade * (0.82 + 0.18 * Math.sin(t * 2.6));
      } else {
        // Step 3: Continuous replay comparing even (2-2-2-2) and concentrated (0-0-8-0)
        const cycleIdx = Math.floor(elapsed / STEP3_CYCLE);
        const cycleT = elapsed - cycleIdx * STEP3_CYCLE;
        const cycleStartT = tStart + cycleIdx * STEP3_CYCLE;

        if (cycleT < STEP3_HALF_A) {
          // Half A: Drain Cup 3 -> Lift -> Redistribute evenly (2 per cup)
          evalTransferCycle(t, cycleStartT, {
            fromPositions: CONC_BY_BALL,
            toPositions: EVEN_FROM_CONC_BY_BALL,
            drainOrder: CONC_DRAIN_ORDER,
            releaseOrder: CONC_DRAIN_ORDER,
            beat: BEAT_EVEN,
            tWait: 1.85,
            isConcentrated: false,
            switchBaseMode: 'even'
          }, state);

          // Hold Switch 3 open briefly at start of cycleT before closing cleanly
          if (cycleT < 0.6) {
            const closeBlend = 1 - smoothstep(cycleT / 0.6);
            state.switches[2] = Math.max(state.switches[2], SWITCH_OPEN_DEG * closeBlend);
          }

          // Fade Cup 3 highlight out as Cup 3 drains
          const fadeOut = 1 - smoothstep((cycleT - 0.4) / 1.1);
          state.cup3Highlight = fadeOut * (0.82 + 0.18 * Math.sin(t * 2.6));
        } else {
          // Half B: Drain all 4 cups -> Lift -> Concentrate into Cup 3
          const halfBStartT = cycleStartT + STEP3_HALF_A;
          const halfBT = cycleT - STEP3_HALF_A;
          evalTransferCycle(t, halfBStartT, {
            fromPositions: EVEN_FROM_CONC_BY_BALL,
            toPositions: CONC_FROM_EVEN_BY_BALL,
            drainOrder: EVEN_FROM_CONC_DRAIN_ORDER,
            releaseOrder: EVEN_FROM_CONC_DRAIN_ORDER,
            beat: BEAT_CONC,
            tWait: 0.72,
            isConcentrated: true,
            switchBaseMode: 'conc'
          }, state);

          // Fade Cup 3 highlight back in as balls converge into Cup 3
          const fadeIn = smoothstep((halfBT - 4.8) / 1.2);
          state.cup3Highlight = fadeIn * (0.82 + 0.18 * Math.sin(t * 2.6));
        }
      }

      // 3. Apply transforms & attributes
      if (els.gate) {
        els.gate.setAttribute('transform', 'translate(' + GATE_CX + ' ' + GATE_CY + ') rotate(' + state.gateDeg.toFixed(1) + ')');
      }
      if (els.pawl) {
        els.pawl.setAttribute('transform', 'translate(' + PAWL_CX + ' ' + PAWL_CY + ') rotate(' + state.pawlDeg.toFixed(1) + ')');
      }

      for (let i = 0; i < 3; i++) {
        const swEl = els.switches[i];
        if (swEl) {
          const pv = SWITCH_PIVOTS[i];
          swEl.setAttribute('transform', 'translate(' + pv.x + ' ' + pv.y + ') rotate(' + state.switches[i].toFixed(1) + ')');
        }
      }

      for (let i = 0; i < 4; i++) {
        const trEl = els.traps[i];
        if (trEl) {
          const hingeX = CUP_X[i] - 34;
          const deg = (state.traps[i] * 64).toFixed(1);
          trEl.setAttribute('transform', 'rotate(' + deg + ' ' + hingeX + ' ' + TRAP_Y + ')');
        }
      }

      for (let i = 0; i < 8; i++) {
        const b = state.balls[i];
        if (!b) continue;
        if (els.balls[i]) {
          els.balls[i].setAttribute('transform', 'translate(' + b.x.toFixed(1) + ' ' + b.y.toFixed(1) + ')');
        }
        if (els.ballSpins[i]) {
          els.ballSpins[i].setAttribute('transform', 'rotate(' + b.spin.toFixed(1) + ')');
        }
      }

      if (els.cup3Highlight) {
        els.cup3Highlight.setAttribute('opacity', state.cup3Highlight.toFixed(3));
        if (state.cup3Highlight > 0.005) {
          const dashOff = (-(t * 26) % 20).toFixed(1);
          els.cup3Highlight.setAttribute('stroke-dashoffset', dashOff);
        }
      }
    },

    dispose() {
      if (els) {
        if (els.linksGroup) els.linksGroup.textContent = '';
        if (els.bucketsGroup) els.bucketsGroup.textContent = '';
      }
      els = null;
    }
  };
})());
