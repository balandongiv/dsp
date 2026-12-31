Scene.register('why-fixed', (() => {
  const FIRST_RAIL = 800;
  const EPOCH_WIDTH = 328;
  const EPOCH_COUNT = 3;
  const SCAN_SECONDS = 3.45;
  const SHADE_START = 12;
  const SHADE_SPANS = [208, 193, 223];
  const STRIP_REST = 0.34;
  const FULL_STRIP_SECONDS = EPOCH_COUNT * SCAN_SECONDS + STRIP_REST;
  const TAU = Math.PI * 2;

  let parts;
  let currentStep = 1;

  function clamp(value) {
    return Math.max(0, Math.min(value, 1));
  }

  function smooth(value) {
    const progress = clamp(value);
    return progress * progress * (3 - 2 * progress);
  }

  function setOpacity(element, opacity) {
    element.setAttribute('opacity', opacity.toFixed(3));
  }

  // Follow absolute playback time. Advancing the slide leaves the cursor at the
  // same place on the paper, including when the lecturer pauses mid-epoch.
  function scanPosition(t) {
    const phase = Math.max(0, t) % FULL_STRIP_SECONDS;
    const distance = Math.min(EPOCH_COUNT, phase / SCAN_SECONDS) * EPOCH_WIDTH;
    return { phase, distance };
  }

  function drawSleeper(t) {
    // Stretch around the mattress line so the quilt stays attached to the bed.
    const breathing = Math.sin(t * TAU / 4.7);
    const scale = 1 + 0.032 * breathing;
    const anchoredY = 710 * (1 - scale);
    parts.breathing.setAttribute('transform',
      'translate(0 ' + anchoredY.toFixed(2) + ') scale(1 ' + scale.toFixed(4) + ')');
    // A quiet repeated packet goes from the electrode lead towards the recorder.
    parts.lead.setAttribute('stroke-dashoffset', (-((t * 165) % 858)).toFixed(2));
  }

  // The recorded line is monotonic along the paper, so binary search its
  // arc length for the location directly beneath the cursor.
  function traceY(x, index) {
    const trace = parts.epochs[index].trace;
    let low = 0;
    let high = parts.epochs[index].traceLength;
    const origin = trace.getPointAtLength(0);
    const end = trace.getPointAtLength(high);
    if (x <= origin.x) return origin.y;
    if (x >= end.x) return end.y;
    for (let pass = 0; pass < 9; pass += 1) {
      const mid = (low + high) / 2;
      const point = trace.getPointAtLength(mid);
      if (point.x < x) low = mid;
      else high = mid;
    }
    return trace.getPointAtLength((low + high) / 2).y;
  }

  function drawCursor(scan) {
    const x = FIRST_RAIL + scan.distance;
    const index = Math.min(EPOCH_COUNT - 1, Math.floor(scan.distance / EPOCH_WIDTH));
    parts.cursorDot.setAttribute('cy', traceY(x, index).toFixed(2));
    const fadeIn = smooth(scan.phase / 0.12);
    const fadeOut = smooth((FULL_STRIP_SECONDS - scan.phase) / 0.22);
    setOpacity(parts.cursor, fadeIn * fadeOut);
    parts.cursor.setAttribute('transform', 'translate(' + x.toFixed(2) + ' 0)');
  }

  function drawEpoch(epoch, index, scan, reveal) {
    const left = FIRST_RAIL + index * EPOCH_WIDTH;
    const scanned = Math.min(EPOCH_WIDTH, scan.distance - index * EPOCH_WIDTH);
    const amount = Math.max(0, Math.min(SHADE_SPANS[index], scanned - SHADE_START));
    const showing = currentStep >= 2 && (index === 0 || currentStep === 3);
    const movingX = left + SHADE_START + amount;
    epoch.fill.setAttribute('width', amount.toFixed(2));
    epoch.edge.setAttribute('d', 'M' + (left + SHADE_START) + ' 429H' + movingX.toFixed(2));
    const sweepFade = smooth((FULL_STRIP_SECONDS - scan.phase) / 0.18);
    setOpacity(epoch.shade, showing ? reveal * sweepFade : 0);

    // A mark is issued at the closing rail only if the interval contained a
    // majority. The shade grows with the scan rather than preceding it.
    const decidingX = index * EPOCH_WIDTH + EPOCH_WIDTH;
    const elapsed = (scan.phase - decidingX / EPOCH_WIDTH * SCAN_SECONDS);
    const majority = amount > EPOCH_WIDTH / 2;
    const committed = showing && majority && elapsed >= 0;
    const drop = clamp(elapsed / 0.28);
    const land = 19 * drop * drop;
    const settle = 2.7 * Math.sin(Math.PI * smooth((elapsed - 0.28) / 0.19));
    const offset = land - settle;
    epoch.card.setAttribute('transform', 'translate(0 ' + offset.toFixed(2) + ')');
    const keep = smooth((FULL_STRIP_SECONDS - scan.phase) / 0.23);
    setOpacity(epoch.card, committed ? reveal * keep * smooth(elapsed / 0.11) : 0);
  }

  return {
    setup(api) {
      const find = name => api.slide.querySelector('#why-fixed-' + name);
      parts = {
        breathing: find('breathing'),
        lead: find('lead-flow'),
        cursor: find('cursor'),
        cursorDot: find('cursor-dot'),
        epochs: Array.from({ length: EPOCH_COUNT }, (_, index) => ({
          trace: find('trace-' + index),
          traceLength: find('trace-' + index).getTotalLength(),
          shade: find('majority-' + index),
          fill: find('fill-' + index),
          edge: find('edge-' + index),
          card: find('card-' + index),
        })),
      };
      currentStep = 1;
    },

    step(n) {
      currentStep = Math.max(1, Math.min(n, 3));
    },

    draw(api, t) {
      if (!parts) return;
      const scan = scanPosition(t);
      const reveal = smooth((t - (api.stepStarted ?? 0)) / 0.24);
      drawSleeper(t);
      for (const [index, epoch] of parts.epochs.entries()) {
        drawEpoch(epoch, index, scan, reveal);
      }
      drawCursor(scan);
    },

    dispose() {
      parts = null;
    },
  };
})());
