Scene.register('mixed-up-sentence', {
  setup(api) {
    const root = api.slide;
    const q = (id) => root.querySelector('#mixed-up-sentence-' + id);

    this.stepNum = 1;

    // Scene elements
    this.el = {
      canopyMid: q('tree-canopy-mid'),
      canopyFront: q('tree-canopy-front'),
      ropePath: q('rope-path'),
      pulleyL: q('pulley-left'),
      pulleyR: q('pulley-right'),

      // Fence signs
      signOrig: q('sign-original'),
      signOrigPlate: q('sign-original-plate'),
      signOrigBoltL: q('sign-original-bolt-l'),
      signOrigBoltR: q('sign-original-bolt-r'),
      signOrigTab: q('sign-original-tab'),

      signReord: q('sign-reordered'),
      signReordPlate: q('sign-reordered-plate'),
      signReordBoltL: q('sign-reordered-bolt-l'),
      signReordBoltR: q('sign-reordered-bolt-r'),
      signReordTab: q('sign-reordered-tab'),

      // Step 2 trackers
      step2Trackers: q('step2-trackers'),
      trackerLeft: q('tracker-left'),
      trackerRight: q('tracker-right'),

      // Word tiles
      tileDog: q('tile-dog'),
      tileDogInner: q('tile-dog-inner'),
      pegDogL: q('peg-dog-l'),
      pegDogR: q('peg-dog-r'),

      tileChases: q('tile-chases'),

      tileCat: q('tile-cat'),
      tileCatInner: q('tile-cat-inner'),
      pegCatL: q('peg-cat-l'),
      pegCatR: q('peg-cat-r'),

      // Dog rig
      dog: q('dog'),
      dogShadow: q('dog-shadow'),
      dogBodyRig: q('dog-body-rig'),
      dogHead: q('dog-head'),
      dogEar: q('dog-ear'),
      dogTail: q('dog-tail'),
      dogLegFL: q('dog-leg-fl'),
      dogLegFR: q('dog-leg-fr'),
      dogLegBL: q('dog-leg-bl'),
      dogLegBR: q('dog-leg-br'),

      // Cat rig
      cat: q('cat'),
      catShadow: q('cat-shadow'),
      catBodyRig: q('cat-body-rig'),
      catHead: q('cat-head'),
      catTail: q('cat-tail'),
      catLegFL: q('cat-leg-fl'),
      catLegFR: q('cat-leg-fr'),
      catLegBL: q('cat-leg-bl'),
      catLegBR: q('cat-leg-br'),

      // Ambient details
      dust: [q('dust-0'), q('dust-1'), q('dust-2'), q('dust-3')],
      grass: [
        q('grass-1'), q('grass-2'), q('grass-3'),
        q('grass-4'), q('grass-5'), q('grass-6'),
      ],
      leaf1: q('leaf-1'),
      leaf2: q('leaf-2'),
    };

    // Track last sign/tile highlight state to avoid redundant attribute writes
    this.lastActiveMode = -1;
  },

  step(n, api) {
    this.stepNum = n;
  },

  draw(api, t, dt) {
    const el = this.el;
    if (!el || !el.dog) return;

    // ------------------------------------------------------------------
    // 1. Cycle choreography (12 s total: 6 s DOG CHASES CAT, 6 s CAT CHASES DOG)
    // ------------------------------------------------------------------
    const CYCLE = 12.0;
    const HALF = 6.0;
    const SWAP_DUR = 0.9;
    const u = ((t % CYCLE) + CYCLE) % CYCLE;
    const isPhaseB = u >= HALF;
    const phaseTime = isPhaseB ? (u - HALF) : u; // 0 .. 6.0
    const p = phaseTime / HALF;                  // 0 .. 1.0

    // Lead animal runs left-to-right from x = -180 to x = 2420; chaser follows 380 px behind
    const leadX = -180 + p * 2600;
    const followX = leadX - 380;

    // In Phase A (Original order: DOG CHASES CAT), Cat leads and Dog follows.
    // In Phase B (Reordered words: CAT CHASES DOG), Dog leads and Cat follows.
    const catX = isPhaseB ? followX : leadX;
    const dogX = isPhaseB ? leadX : followX;

    // ------------------------------------------------------------------
    // 2. Washing line catenary & breeze sway
    // ------------------------------------------------------------------
    const xL = 274;
    const xR = 1636;
    const xMid = 955;
    const halfSpan = (xR - xL) * 0.5;
    const yAnchor = 462;
    const sag = 24 + Math.sin(t * 1.45) * 3.2;

    const ropeY = (x) => {
      const nx = (x - xMid) / halfSpan;
      return yAnchor + sag * (1 - nx * nx);
    };

    const ctrlY = yAnchor + sag * 2;
    el.ropePath.setAttribute('d', `M${xL} ${yAnchor} Q${xMid} ${ctrlY.toFixed(1)} ${xR} ${yAnchor}`);

    // Subtle pulley rotation responding to rope sway
    const pulleyAngle = Math.sin(t * 1.45) * 8;
    el.pulleyL.setAttribute('transform', `translate(274 468) rotate(${pulleyAngle.toFixed(1)})`);
    el.pulleyR.setAttribute('transform', `translate(1636 468) rotate(${(-pulleyAngle).toFixed(1)})`);

    // ------------------------------------------------------------------
    // 3. Wooden word tiles (DOG, CHASES, CAT) & smooth swap on washing line
    // ------------------------------------------------------------------
    const X_LEFT = 670;
    const X_RIGHT = 1240;

    // swapProgress: 0 = DOG left / CAT right, 1 = CAT left / DOG right
    let swapProgress = isPhaseB ? 1 : 0;
    let swapVel = 0;
    let arcFactor = 0;

    if (u >= HALF - SWAP_DUR && u < HALF) {
      // Transitioning from Phase A -> Phase B
      const s = (u - (HALF - SWAP_DUR)) / SWAP_DUR;
      swapProgress = s * s * (3 - 2 * s);
      swapVel = 6 * s * (1 - s); // positive rightward for DOG
      arcFactor = Math.sin(Math.PI * s);
    } else if (u >= CYCLE - SWAP_DUR) {
      // Transitioning from Phase B -> Phase A
      const s = (u - (CYCLE - SWAP_DUR)) / SWAP_DUR;
      swapProgress = 1 - (s * s * (3 - 2 * s));
      swapVel = -6 * s * (1 - s); // negative leftward for DOG
      arcFactor = Math.sin(Math.PI * s);
    }

    const dogTileX = X_LEFT + (X_RIGHT - X_LEFT) * swapProgress;
    const catTileX = X_RIGHT - (X_RIGHT - X_LEFT) * swapProgress;

    // Slight vertical clearance arc during the cross-over so tiles glide cleanly past each other
    const dogTileY = ropeY(dogTileX) + arcFactor * (swapVel >= 0 ? 10 : -5);
    const catTileY = ropeY(catTileX) + arcFactor * (swapVel >= 0 ? -5 : 10);
    const chasesTileY = ropeY(xMid);

    // Gentle pendulum sway in the breeze + inertia tilt during swap
    const dogTileRot = Math.sin(t * 2.1 + 0.4) * 1.8 - swapVel * 7.5;
    const chasesTileRot = Math.sin(t * 1.85 + 1.6) * 1.5;
    const catTileRot = Math.sin(t * 2.25 + 2.8) * 1.8 + swapVel * 7.5;

    el.tileDog.setAttribute('transform', `translate(${dogTileX.toFixed(1)} ${dogTileY.toFixed(1)}) rotate(${dogTileRot.toFixed(2)})`);
    el.tileChases.setAttribute('transform', `translate(${xMid} ${chasesTileY.toFixed(1)}) rotate(${chasesTileRot.toFixed(2)})`);
    el.tileCat.setAttribute('transform', `translate(${catTileX.toFixed(1)} ${catTileY.toFixed(1)}) rotate(${catTileRot.toFixed(2)})`);

    // ------------------------------------------------------------------
    // 4. Fence sign & active chaser tile highlighting
    // ------------------------------------------------------------------
    const activeMode = swapProgress >= 0.5 ? 1 : 0; // 0 = Original order, 1 = Reordered words

    if (activeMode !== this.lastActiveMode) {
      this.lastActiveMode = activeMode;
      const origOn = activeMode === 0;

      // Original order sign
      el.signOrigPlate.setAttribute('fill', origOn ? 'var(--sk-accent-soft)' : 'var(--sk-card)');
      el.signOrigPlate.setAttribute('stroke', origOn ? 'var(--sk-accent)' : 'var(--sk-blue-line)');
      el.signOrigPlate.setAttribute('stroke-width', origOn ? '5' : '3.5');
      el.signOrigBoltL.setAttribute('fill', origOn ? 'var(--sk-accent)' : 'var(--sk-pale-strong)');
      el.signOrigBoltR.setAttribute('fill', origOn ? 'var(--sk-accent)' : 'var(--sk-pale-strong)');
      el.signOrigTab.setAttribute('opacity', origOn ? '1' : '0');
      el.signOrig.setAttribute('opacity', origOn ? '1' : '0.58');

      // Reordered words sign
      el.signReordPlate.setAttribute('fill', origOn ? 'var(--sk-card)' : 'var(--sk-accent-soft)');
      el.signReordPlate.setAttribute('stroke', origOn ? 'var(--sk-blue-line)' : 'var(--sk-accent)');
      el.signReordPlate.setAttribute('stroke-width', origOn ? '3.5' : '5');
      el.signReordBoltL.setAttribute('fill', origOn ? 'var(--sk-pale-strong)' : 'var(--sk-accent)');
      el.signReordBoltR.setAttribute('fill', origOn ? 'var(--sk-pale-strong)' : 'var(--sk-accent)');
      el.signReordTab.setAttribute('opacity', origOn ? '0' : '1');
      el.signReord.setAttribute('opacity', origOn ? '0.58' : '1');

      // Highlight the leftmost tile (who is chasing) with accent-soft
      el.tileDogInner.setAttribute('fill', origOn ? 'var(--sk-accent-soft)' : 'var(--sk-pale)');
      el.tileDogInner.setAttribute('stroke', origOn ? 'var(--sk-accent)' : 'var(--sk-pale-border)');
      el.pegDogL.setAttribute('fill', origOn ? 'var(--sk-accent-soft)' : 'var(--sk-pale-strong)');
      el.pegDogR.setAttribute('fill', origOn ? 'var(--sk-accent-soft)' : 'var(--sk-pale-strong)');

      el.tileCatInner.setAttribute('fill', origOn ? 'var(--sk-pale)' : 'var(--sk-accent-soft)');
      el.tileCatInner.setAttribute('stroke', origOn ? 'var(--sk-pale-border)' : 'var(--sk-accent)');
      el.pegCatL.setAttribute('fill', origOn ? 'var(--sk-pale-strong)' : 'var(--sk-accent-soft)');
      el.pegCatR.setAttribute('fill', origOn ? 'var(--sk-pale-strong)' : 'var(--sk-accent-soft)');
    }

    // Gentle pulse on active sign scale
    const activePulse = 1 + Math.sin(t * 3.2) * 0.012;
    if (activeMode === 0) {
      el.signOrig.setAttribute('transform', `translate(465 612) scale(${activePulse.toFixed(4)})`);
      el.signReord.setAttribute('transform', 'translate(1435 612) scale(1)');
    } else {
      el.signOrig.setAttribute('transform', 'translate(465 612) scale(1)');
      el.signReord.setAttribute('transform', `translate(1435 612) scale(${activePulse.toFixed(4)})`);
    }

    // ------------------------------------------------------------------
    // 5. Step 2 tracking bars (hidden in Step 1, smooth fade-in in Step 2)
    // ------------------------------------------------------------------
    if (this.stepNum >= 2) {
      const elapsed = Math.max(0, t - (api.stepStarted || 0));
      const alpha = Math.min(1, elapsed / 0.45);
      el.step2Trackers.setAttribute('opacity', alpha.toFixed(3));

      const leftY = ropeY(X_LEFT) + 86 + Math.sin(t * 4.5) * 1.8;
      const rightY = ropeY(X_RIGHT) + 86 + Math.sin(t * 4.5 + 1.5) * 1.8;
      el.trackerLeft.setAttribute('transform', `translate(${X_LEFT} ${leftY.toFixed(1)})`);
      el.trackerRight.setAttribute('transform', `translate(${X_RIGHT} ${rightY.toFixed(1)})`);
    } else {
      el.step2Trackers.setAttribute('opacity', '0');
    }

    // ------------------------------------------------------------------
    // 6. Articulated Dog running gait
    // ------------------------------------------------------------------
    const phDog = t * 11.2;
    const dogBob = -Math.abs(Math.cos(phDog)) * 10;
    const dogPitch = Math.cos(phDog) * 6.5;
    const dogHeadRot = -dogPitch * 0.6 + Math.sin(phDog) * 2.5;
    const dogEarRot = -10 + Math.sin(phDog - 1.1) * 17;
    const dogTailRot = Math.sin(phDog * 0.9 - 0.8) * 14;

    const dogFR = Math.sin(phDog) * 42;
    const dogFL = Math.sin(phDog + 0.62) * 40;
    const dogBR = -Math.sin(phDog - 0.35) * 44;
    const dogBL = -Math.sin(phDog + 0.28) * 42;

    el.dog.setAttribute('transform', `translate(${dogX.toFixed(1)} 768)`);
    el.dogBodyRig.setAttribute('transform', `translate(0 ${dogBob.toFixed(1)}) rotate(${dogPitch.toFixed(2)})`);
    el.dogHead.setAttribute('transform', `translate(78 -24) rotate(${dogHeadRot.toFixed(2)})`);
    el.dogEar.setAttribute('transform', `translate(10 -18) rotate(${dogEarRot.toFixed(2)})`);
    el.dogTail.setAttribute('transform', `translate(-88 -14) rotate(${dogTailRot.toFixed(2)})`);
    el.dogLegFR.setAttribute('transform', `translate(62 12) rotate(${dogFR.toFixed(1)})`);
    el.dogLegFL.setAttribute('transform', `translate(54 12) rotate(${dogFL.toFixed(1)})`);
    el.dogLegBR.setAttribute('transform', `translate(-58 12) rotate(${dogBR.toFixed(1)})`);
    el.dogLegBL.setAttribute('transform', `translate(-66 10) rotate(${dogBL.toFixed(1)})`);
    el.dogShadow.setAttribute('rx', (96 - Math.abs(Math.cos(phDog)) * 12).toFixed(1));

    // ------------------------------------------------------------------
    // 7. Articulated Cat running gait (quicker, sleeker feline bound)
    // ------------------------------------------------------------------
    const phCat = t * 13.0 + 1.1;
    const catBob = -Math.abs(Math.cos(phCat)) * 12;
    const catPitch = Math.cos(phCat) * 8.0;
    const catHeadRot = -catPitch * 0.72 + Math.sin(phCat) * 2.0;
    const catTailRot = Math.sin(phCat * 0.85 - 0.6) * 16;

    const catFR = Math.sin(phCat) * 48;
    const catFL = Math.sin(phCat + 0.55) * 46;
    const catBR = -Math.sin(phCat - 0.30) * 50;
    const catBL = -Math.sin(phCat + 0.25) * 48;

    el.cat.setAttribute('transform', `translate(${catX.toFixed(1)} 772)`);
    el.catBodyRig.setAttribute('transform', `translate(0 ${catBob.toFixed(1)}) rotate(${catPitch.toFixed(2)})`);
    el.catHead.setAttribute('transform', `translate(74 -18) rotate(${catHeadRot.toFixed(2)})`);
    el.catTail.setAttribute('transform', `translate(-78 -10) rotate(${catTailRot.toFixed(2)})`);
    el.catLegFR.setAttribute('transform', `translate(58 10) rotate(${catFR.toFixed(1)})`);
    el.catLegFL.setAttribute('transform', `translate(52 10) rotate(${catFL.toFixed(1)})`);
    el.catLegBR.setAttribute('transform', `translate(-52 10) rotate(${catBR.toFixed(1)})`);
    el.catLegBL.setAttribute('transform', `translate(-60 10) rotate(${catBL.toFixed(1)})`);
    el.catShadow.setAttribute('rx', (88 - Math.abs(Math.cos(phCat)) * 13).toFixed(1));

    // ------------------------------------------------------------------
    // 8. Paw dust puffs trailing behind both animals
    // ------------------------------------------------------------------
    for (let i = 0; i < 4; i++) {
      const puff = el.dust[i];
      const anchorX = i < 2 ? dogX : catX;
      const offsetPhase = ((t * 2.6 + i * 0.47) % 1);
      const px = anchorX - 74 - offsetPhase * 68;
      const py = 834 - offsetPhase * 16;
      const op = (anchorX > -40 && anchorX < 2040) ? (1 - offsetPhase) * 0.65 : 0;
      const sc = 0.6 + offsetPhase * 0.7;
      puff.setAttribute('cx', px.toFixed(1));
      puff.setAttribute('cy', py.toFixed(1));
      puff.setAttribute('rx', (13 * sc).toFixed(1));
      puff.setAttribute('ry', (5.5 * sc).toFixed(1));
      puff.setAttribute('opacity', op.toFixed(2));
    }

    // ------------------------------------------------------------------
    // 9. Quiet ambient motion: tree canopy, grass tufts, drifting leaves
    // ------------------------------------------------------------------
    const treeSway1 = Math.sin(t * 0.85) * 1.4;
    const treeSway2 = Math.sin(t * 1.15 + 0.9) * 1.9;
    el.canopyMid.setAttribute('transform', `rotate(${treeSway1.toFixed(2)} 1828 490)`);
    el.canopyFront.setAttribute('transform', `rotate(${treeSway2.toFixed(2)} 1828 500)`);

    const grassX = [102, 310, 760, 1160, 1540, 1840];
    const grassY = [742, 744, 742, 744, 742, 756];
    for (let i = 0; i < el.grass.length; i++) {
      const sway = Math.sin(t * 1.7 + i * 1.15) * 5.5;
      el.grass[i].setAttribute('transform', `translate(${grassX[i]} ${grassY[i]}) skewX(${sway.toFixed(1)})`);
    }

    // Two drifting leaves looping gently down from the tree canopy
    const lf1 = (t * 0.14) % 1;
    const lx1 = 1730 - lf1 * 110 + Math.sin(lf1 * Math.PI * 3) * 18;
    const ly1 = 495 + lf1 * 230;
    const lr1 = lf1 * 160 + Math.sin(t * 2.2) * 20;
    const lo1 = Math.sin(lf1 * Math.PI) * 0.85;
    el.leaf1.setAttribute('transform', `translate(${lx1.toFixed(1)} ${ly1.toFixed(1)}) rotate(${lr1.toFixed(1)})`);
    el.leaf1.setAttribute('opacity', lo1.toFixed(2));

    const lf2 = ((t * 0.11) + 0.52) % 1;
    const lx2 = 1785 - lf2 * 95 + Math.cos(lf2 * Math.PI * 3) * 16;
    const ly2 = 505 + lf2 * 220;
    const lr2 = -lf2 * 140 + Math.cos(t * 1.9) * 18;
    const lo2 = Math.sin(lf2 * Math.PI) * 0.85;
    el.leaf2.setAttribute('transform', `translate(${lx2.toFixed(1)} ${ly2.toFixed(1)}) rotate(${lr2.toFixed(1)})`);
    el.leaf2.setAttribute('opacity', lo2.toFixed(2));
  },

  dispose() {
    this.el = null;
  },
});
