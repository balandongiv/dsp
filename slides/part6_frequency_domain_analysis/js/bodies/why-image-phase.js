Scene.register('why-image-phase', (() => {

  let parts, step, previous, started;
  // Each stage has its own local clock. A direct jump completes earlier
  // stages instantly. A repeated step notification leaves its clock alone.
  function phase(stage, elapsed, delay, duration) {
    if (step < stage) return 0;
    if (step > stage) return 1;
    return ease((elapsed - delay) / duration);
  }

  function translate(id, x, y) {
    move(id, 'translate(' + x + ' ' + y + ')');
  }

  function around(id, x, y, angle) {
    move(id, 'rotate(' + angle + ' ' + x + ' ' + y + ')');
  }

  function scale(id, sx, sy) {
    move(id, 'scale(' + sx + ' ' + sy + ')');
  }

  function opacity(id, value) {
    set(id, 'opacity', ramp(value));
  }
  const set = (id, key, value) => parts[id].setAttribute(key, value);
  const move = (id, value) => set(id, 'transform', value);
  const show = (id, yes) => set(id, 'visibility', yes ? 'visible' : 'hidden');
  const ramp = x => Math.min(1, Math.max(0, x));
  const ease = x => ramp(x) ** 2 * (3 - 2 * ramp(x));
  return {
    setup(api) {
      parts = {};
      step = 0;
      previous = 0;
      started = 0;
      for (const el of api.slide.querySelectorAll('[id^="why-image-phase-"]')) {
        parts[el.id.slice('why-image-phase-'.length)] = el;
      }
    },
    step(n, api) {
      if (step === n) return;
      previous = step;
      started = api.stepStarted;
      step = n;
    },
    draw(api, t) {
      const elapsed = Math.max(0, t - started);

      // The four sheets have separate angular drives. Their opacity
      // stays fixed through both alignment and displacement.
      const alignment = phase(2, elapsed, 0, 1.6);
      const displacement = phase(3, elapsed, 0, 1.15);
      // Half a cycle takes the sheets away from their stops.
      // The other half returns them along the same mechanical path.
      // The phase of the drive is local to the third cue.
      const cycle = step === 3 ? Math.sin(Math.PI * elapsed / 3) ** 2 : 0;
      const shift = cycle * displacement;
      // The caption refers to the paper's example, while the
      // schematic tag belongs to the gallery frame throughout.
      show('count', step >= 2);
      opacity('count', alignment);
      // The two background sheets carry fine horizontal and vertical
      // rulings. The heavy vertical stroke belongs to the third sheet.
      // The fourth sheet carries both arms of the letter. Their ends
      // overlap the vertical stroke when the stops coincide.
      function slideSheet(number, offset, vertical) {
        // Each spindle drives a sheet through a single axis. Turn
        // the knob by the same signed distance as its sheet travels.
        const sheet = 'plane' + number;
        const knob = 'dial' + number;
        const dx = vertical ? 0 : offset;
        const dy = vertical ? offset : 0;
        translate(sheet, dx, dy);
        around(knob, 0, 0, offset * 1.6);
      }

      function registrationOffset(index, distance, amplitude) {
        // A small residual movement of the fine rulings is confined
        // to the background. The two heavy sheets stop exactly at
        // their common origin when the letter is in registration.
        const fineRuling = index < 2;
        const residual = fineRuling ? 5 * Math.sin(t * amplitude) : 0;
        const freeTravel = distance * (1 - alignment);
        const registeredTravel = residual * alignment;
        return freeTravel + registeredTravel;
      }

      const speeds = [1.2, 1.7, 2.1, 1.45];
      const travel = [126, 86, 140, 96];
      const direction = [1, -1, -1, 1];
      for (let i = 0; i < 4; i++) {
        const offset = Math.sin(t * speeds[i] + i) * travel[i];
        // A sheet starts wherever its drive was when the key was
        // pressed. The offset decays continuously to the registration
        // point, so the frame is stable when the count is read.
        const registered = registrationOffset(i, offset, speeds[i]);
        const separation = shift * travel[i] * direction[i];
        const distance = registered + separation;
        slideSheet(i, distance, i % 2 === 1);
        opacity('plane' + i, i < 2 ? .58 : .94);
      }
      // The onlooker's shoulders move about the waist. The head turns
      // more slowly, and the bag hangs from the near shoulder.
      // The shoulder and upper arm share a pivot at the waist.
      // Keep the feet planted and the bag strap anchored at the
      // shoulder while the visitor follows the moving sheets.
      const breath = Math.sin(t * 1.4);
      const gaze = Math.sin(t * 1.2);
      around('body', 0, 649, .8 * breath);
      around('hair', -5, 435, 2 * gaze);
      // The bag is attached to the visitor's shoulder, so its
      // small lag is measured relative to the moving torso.
      const follow = Math.sin(t * 1.4 - .4);
      
      around('bag', -35, 470, .8 * follow);

    },
    dispose() {
      parts = null;
    }
  };
})());
