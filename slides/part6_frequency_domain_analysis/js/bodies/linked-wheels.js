Scene.register('linked-wheels', (() => {
  let parts;
  let shown = 0, step = 1, carried = 1;   // carried: seconds of rolling already done when step two begins

  return {
    setup(api) {
      const names = 'blue orange chain largelamp smalllamp'.split(' ');
      parts = Object.fromEntries(names.map(name => [
        name, api.slide.querySelector('#linked-wheels-' + name)
      ]));
    },

    step(n, api) {
      if (n === 2) carried = step === 1 && shown > 0 ? shown : 1;
      step = n;
    },

    draw(api, t, dt) {
      // The pitch circles share one chain speed. The smaller sprocket
      // has half the radius and therefore turns through twice the angle.
      const period = 2;
      const largeRadius = 210;
      const smallRadius = largeRadius / 2;
      const baseX = 430;
      const otherX = 1050;
      const centreY = 545;
      const separation = otherX - baseX;
      const halfTurn = period / 2;
      const start = api.stepStarted || 0;
      const elapsed = Math.max(0, t - start);

      // Step one holds at the half turn. Step two resumes from that exact
      // orientation, including on direct entry or when replayed backwards.
      // Later in step one the chain rolls back and forth so that the half turn is seen again.
      const ease = x => x * x * (3 - 2 * x), beat = (elapsed + 2.5) % 7;
      const swing = beat < 1 ? ease(beat) : beat < 3.5 ? 1 : beat < 4.5 ? 1 - ease(beat - 3.5) : 0;
      const time = step === 1 ? (elapsed < 1 ? halfTurn * ease(elapsed) : halfTurn * swing) : carried + elapsed;
      shown = step === 1 ? time : 0;
      const revolutions = time / period;
      const blueAngle = 360 * revolutions;
      const orangeAngle = 2 * blueAngle;
      const blueCentre = 'translate(' + baseX + ' ' + centreY + ')';
      const orangeCentre = 'translate(' + otherX + ' ' + centreY + ')';
      parts.blue.setAttribute('transform', blueCentre + ' rotate(' + blueAngle + ')');
      parts.orange.setAttribute('transform', orangeCentre + ' rotate(' + orangeAngle + ')');

      // The two straight runs are common exterior tangents. Their ends
      // meet the arcs with the same tangent, so each link turns smoothly.
      const tilt = Math.asin((largeRadius - smallRadius) / separation);
      const sine = Math.sin(tilt);
      const cosine = Math.cos(tilt);
      const straight = separation * cosine;
      const smallArc = smallRadius * (Math.PI - 2 * tilt);
      const largeArc = largeRadius * (Math.PI + 2 * tilt);
      const length = 2 * straight + smallArc + largeArc;
      const topX = baseX + largeRadius * sine;
      const topY = centreY - largeRadius * cosine;
      const bottomX = otherX + smallRadius * sine;
      const bottomY = centreY + smallRadius * cosine;
      const speed = 2 * Math.PI * largeRadius / period;
      const displacement = speed * time;
      const links = parts.chain.children;
      const pitch = length / links.length;

      // Measure clockwise from the top tangent of the large sprocket.
      // The return run is traversed from the smaller wheel back to the larger.
      function pointAt(distance) {
        let position = ((distance % length) + length) % length;
        if (position < straight) {
          return {
            x: topX + position * cosine,
            y: topY + position * sine,
            angle: tilt
          };
        }
        position -= straight;
        if (position < smallArc) {
          const angle = tilt + position / smallRadius;
          return {
            x: otherX + smallRadius * Math.sin(angle),
            y: centreY - smallRadius * Math.cos(angle),
            angle
          };
        }
        position -= smallArc;
        if (position < straight) {
          return {
            x: bottomX - position * cosine,
            y: bottomY + position * sine,
            angle: Math.PI - tilt
          };
        }
        position -= straight;
        const angle = Math.PI - tilt + position / largeRadius;
        return {
          x: baseX + largeRadius * Math.sin(angle),
          y: centreY - largeRadius * Math.cos(angle),
          angle
        };
      }

      // Align each plate with the chord between its two pin centres.
      // This keeps the joints together on the tighter orange bend.
      for (let index = 0; index < links.length; index++) {
        const distance = displacement + index * pitch;
        const first = pointAt(distance - pitch / 2);
        const last = pointAt(distance + pitch / 2);
        const dx = last.x - first.x;
        const dy = last.y - first.y;
        const angle = Math.atan2(dy, dx) * 180 / Math.PI;
        const x = (first.x + last.x) / 2;
        const y = (first.y + last.y) / 2;
        const span = Math.hypot(dx, dy);
        const translation = 'translate(' + x + ' ' + y + ')';
        const rotation = ' rotate(' + angle + ')';
        const stretch = ' scale(' + span / 32 + ' 1)';
        links[index].setAttribute('transform', translation + rotation + stretch);
      }

      // Only a joint return can light the lamps. The short flash is
      // centred on the crossing, including subsequent complete turns.
      const nearestReturn = Math.round(revolutions);
      const distanceToReturn = Math.abs(revolutions - nearestReturn);
      const afterFirstTurn = step === 2 && nearestReturn >= 1;
      const flash = afterFirstTurn ? Math.max(0, 1 - distanceToReturn / 0.045) : 0;
      const lamps = [parts.largelamp, parts.smalllamp];
      for (const lamp of lamps) {
        const lens = lamp.firstElementChild;
        lens.setAttribute('fill', flash > 0 ? 'var(--sk-accent)' : 'var(--sk-card)');
        lens.setAttribute('r', 17 + 3 * flash);
        lens.setAttribute('stroke', flash > 0 ? 'var(--sk-accent)' : 'var(--sk-navy)');
      }
    },

    dispose() {
      parts = null;
      step = 1;
    },
  };
})());
