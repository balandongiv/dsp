Scene.register('why-pulsar', (() => {
  const star = { x: 1537, y: 339 };
  const receiver = { x: 1360, y: 675 };
  const secondsPerTurn = 2;
  const intervalBetweenSweeps = secondsPerTurn / 2;
  const angleToDish = Math.atan2(receiver.y - star.y, receiver.x - star.x) * 180 / Math.PI;
  const firstCrossing = angleToDish / 360 * secondsPerTurn;
  const cableTravel = 0.43;
  const plot = { left: 151, right: 755, base: 773, peakX: 518 };
  const points = 121;
  let currentStep = 1;
  let parts;
  let cable;
  let cableLength;

  function clamp(value) {
    return Math.min(1, Math.max(0, value));
  }

  function smooth(value) {
    const unit = clamp(value);
    return unit * unit * (3 - 2 * unit);
  }

  function gaussian(distance, width) {
    const scaled = distance / width;
    return Math.exp(-0.5 * scaled * scaled);
  }

  function phaseSinceCrossing(time) {
    const elapsed = time - firstCrossing;
    return ((elapsed % intervalBetweenSweeps) + intervalBetweenSweeps) % intervalBetweenSweeps;
  }

  function numberOfArrivals(time) {
    const elapsed = time - firstCrossing - cableTravel;
    return Math.max(0, 1 + Math.floor(elapsed / intervalBetweenSweeps));
  }

  function noiseAt(x, time, search) {
    const fine = 5 * Math.sin(x * 0.143 + time * 4.3) + 4 * Math.cos(x * 0.32 - time * 2.9);
    const middle = 4 * Math.sin(x * 0.067 - time * 3.7);
    if (search === 0) {
      return fine + middle;
    }

    // Vary heights at different unnumbered positions. The background is
    // a schematic and no tick represents a reported frequency bin.
    const locations = [200, 271, 348, 406, 584, 639, 704];
    let transients = 0;
    for (let i = 0; i < locations.length; i++) {
      const envelope = Math.max(0, Math.sin(time * (2.2 + 0.19 * i) + i * 2.4));
      transients += 39 * envelope ** 3 * gaussian(x - locations[i], 5.2 + i % 3);
    }
    return fine + middle + search * transients;
  }

  function weakSignal(x, time) {
    // Read the recent sweep history from right to left. A return cannot enter
    // the plot before it has reached the dish and traversed the drawn lead.
    const readTime = time - (plot.right - x) / 225 - cableTravel;
    const arrivalPhase = phaseSinceCrossing(readTime);
    const lead = Math.min(arrivalPhase, intervalBetweenSweeps - arrivalPhase);
    return readTime >= firstCrossing ? 15 * gaussian(lead, 0.027) : 0;
  }

  function drawPlot(time, age) {
    const showsSpectrum = currentStep >= 2;
    const switchIn = showsSpectrum ? smooth(age / 0.48) : 0;
    const entered = time - age;
    const arrivals = numberOfArrivals(time) - numberOfArrivals(entered);
    const tally = currentStep === 3 ? 1 : clamp(arrivals / 4);
    const sinceArrival = phaseSinceCrossing(time - cableTravel);
    const arriving = currentStep === 2 ? smooth(sinceArrival / 0.28) : 1;
    const height = showsSpectrum ? 108 * Math.max(0, tally - (1 - arriving) / 4) : 0;
    const jumps = currentStep === 3 ? smooth(age / 0.75) : 0;
    let signal = '';
    let candidate = '';

    for (let i = 0; i < points; i++) {
      const regularX = plot.left + (plot.right - plot.left) * i / (points - 1);
      const x = Math.abs(regularX - plot.peakX) < 2.6 ? plot.peakX : regularX;
      const background = noiseAt(x, time, jumps);
      const pulse = (1 - switchIn) * weakSignal(x, time);
      const peak = gaussian(x - plot.peakX, 8.5) * height;
      const localNoise = 1 - smooth(height / 35) * gaussian(x - plot.peakX, 13);
      const floor = plot.base - background * localNoise - pulse;
      signal += (i ? 'L' : 'M') + x.toFixed(1) + ' ' + (floor - peak).toFixed(1);
      if (Math.abs(x - plot.peakX) <= 17) {
        candidate += (candidate ? 'L' : 'M') + x.toFixed(1) + ' ' + (floor - peak).toFixed(1);
      }
    }

    parts.signal.setAttribute('d', signal);
    parts.candidate.setAttribute('d', candidate);
    parts.candidate.parentElement.setAttribute('opacity', smooth(height / 35));
    parts.guide.setAttribute('transform', 'translate(' + plot.peakX + ' 0)');
    parts.guide.setAttribute('opacity', 0.54 * smooth(height / 85));
  }

  function drawReceiver(time) {
    const elapsed = phaseSinceCrossing(time);
    const reached = time >= firstCrossing;
    const ring = parts.receiverRing;
    const wave = clamp(elapsed / 0.38);
    ring.setAttribute('r', 10 + 32 * wave);
    ring.parentElement.setAttribute('opacity', reached ? (1 - wave) * 0.9 : 0);
    const travel = clamp(elapsed / cableTravel);
    const length = cable.getTotalLength();
    cable.setAttribute('stroke', 'var(--sk-accent)');
    cable.setAttribute('stroke-dasharray', '25 ' + length);
    cable.setAttribute('stroke-dashoffset', -length * travel);
    cable.setAttribute('opacity', reached && travel < 1 ? Math.sin(Math.PI * travel) : 0);
  }

  return {
    setup(api) {
      const find = (name) => api.slide.querySelector('#why-pulsar-' + name);
      parts = {
        beams: find('beams'),
        star: find('star'),
        bands: find('bands'),
        receiverRing: find('receiver-ring').firstElementChild,
        signal: find('signal').firstElementChild,
        candidate: find('candidate').firstElementChild,
        guide: find('peak-guide'),
        rate: find('rate'),
        palm: find('right-palm-crown')
      };
      parts.guide.firstElementChild.setAttribute('stroke-dasharray', '6 7');
      cable = find('signal-cable').lastElementChild;
      cableLength = cable.getTotalLength();
      cable.setAttribute('stroke', 'var(--sk-accent)');
      currentStep = 1;
    },

    step(n) {
      currentStep = n;
    },

    draw(api, time) {
      const age = Math.max(0, time - (api.stepStarted ?? 0));
      const angle = 360 * (time % secondsPerTurn) / secondsPerTurn;
      const position = 'translate(' + star.x + ' ' + star.y + ')';
      parts.beams.setAttribute('transform', position + ' rotate(' + angle + ')');
      parts.bands.setAttribute('transform', 'rotate(' + angle + ')');
      parts.palm.setAttribute('transform', 'rotate(' + (2.5 * Math.sin(time * 1.1)) + ' 10 -83)');
      parts.rate.setAttribute('opacity', currentStep >= 2 ? currentStep === 2 ? smooth(age / 0.53) : 1 : 0);
      drawReceiver(time);
      drawPlot(time, age);
    },

    dispose() {
      parts = null;
      cable = null;
    }
  };
})());
