Scene.register('wheel-shadow', (() => {
  let parts;
  let step = 1;

  return {
    setup(api) {
      const names = 'rotor bead shadow projection trace feed carriage rollerlines link pen'.split(' ');
      parts = Object.fromEntries(names.map(name => [
        name, api.slide.querySelector('#wheel-shadow-' + name)
      ]));
    },

    step(n, api) {
      step = n;
    },

    draw(api, t, dt) {
      const secondsPerTurn = 2;
      const radius = 235;
      const centreX = 530;
      const centreY = 530;
      const feedSpeed = 240;
      const penX = 1230;
      const paperEnd = 1854;
      const radiansPerSecond = 2 * Math.PI / secondsPerTurn;
      const angle = radiansPerSecond * t;
      const height = centreY - radius * Math.cos(angle);
      const x = centreX + radius * Math.sin(angle);
      parts.rotor.setAttribute('transform', 'translate(530 530) rotate(' + 180 * t + ')');
      parts.bead.setAttribute('transform', 'rotate(' + 180 * t + ' 530 530)');
      parts.shadow.setAttribute('transform', 'translate(0 ' + (height - 530) + ')');
      parts.projection.firstElementChild.setAttribute('d', 'M' + x + ' ' + height + 'H1110');

      // Paper carries previous heights away from the pen.
      // Build the visible strip from the time at which each point passed the nib.
      // The paper travels to the right, so the newest sample sits at its left edge.
      const distancePerTurn = secondsPerTurn * feedSpeed;
      const availablePaper = paperEnd - penX;
      const writtenDistance = Math.min(availablePaper, Math.max(0, t * feedSpeed));
      const phaseAtDistance = distance => angle - 2 * Math.PI * distance / distancePerTurn;
      const heightAtDistance = distance => centreY - radius * Math.cos(phaseAtDistance(distance));

      // Cubic segments follow the analytic slope at each end. The last segment
      // stops exactly at the edge of the written portion, even between frames.
      const slopeAtDistance = distance => {
        const phase = phaseAtDistance(distance);
        return -radius * Math.sin(phase) * radiansPerSecond / feedSpeed;
      };
      const commands = ['M', penX, height];
      const segmentWidth = distancePerTurn / 32;
      for (let start = 0; start < writtenDistance; start += segmentWidth) {
        const finish = Math.min(start + segmentWidth, writtenDistance);
        const handle = (finish - start) / 3;
        const yStart = heightAtDistance(start);
        const yFinish = heightAtDistance(finish);
        commands.push(
          'C', penX + start + handle, yStart + handle * slopeAtDistance(start),
          penX + finish - handle, yFinish - handle * slopeAtDistance(finish),
          penX + finish, yFinish
        );
      }
      parts.trace.firstElementChild.setAttribute('d', commands.join(' '));

      // The ruler is full scale. The recorder has a shorter writing area,
      // so the linkage maps the same displacement onto the paper's centre.
      const paperScale = 0.61;
      const paperOrigin = 310;
      const paperCentre = paperOrigin + paperScale * centreY;
      const penHeight = paperCentre + paperScale * (height - centreY);
      const penOffset = penHeight - centreY;
      parts.pen.setAttribute('transform', 'translate(0 ' + penOffset + ')');
      parts.carriage.setAttribute('transform', 'translate(0 ' + (height - centreY) + ')');
      parts.link.firstElementChild.setAttribute('d', 'M1188 ' + height + 'L' + penX + ' ' + penHeight);

      // Each perforation advances with the strip. Wrap by one hole spacing
      // so the next hole takes the previous one's place without a jump.
      const pitch = 40;
      const feedOffset = (t * feedSpeed) % pitch;
      const paperTransform = 'translate(' + feedOffset + ' ' + paperOrigin + ') scale(1 ' + paperScale + ')';
      parts.feed.setAttribute('transform', paperTransform);
      const rollerPhase = t * feedSpeed / 27;
      const ribs = parts.rollerlines.children;
      for (let index = 0; index < ribs.length; index++) {
        const theta = rollerPhase + index * Math.PI * 2 / ribs.length;
        const offset = Math.sin(theta) * 22;
        const rib = ribs[index];
        rib.setAttribute('d', 'M' + (1881 + offset) + ' 318V742');
        rib.setAttribute('opacity', Math.max(0, Math.cos(theta)));
      }
      // Keep the projection continuous when the lecturer advances or rewinds.
      const elapsed = Math.max(0, t - (api.stepStarted || 0));
      const fraction = Math.min(1, elapsed / 0.45);
      const blend = fraction * fraction * (3 - 2 * fraction);
      const emphasis = step === 1 ? 1 : 1 - 0.25 * blend;
      parts.projection.setAttribute('opacity', emphasis);
      // The arrowhead widens near each reversal, where the vertical speed
      // approaches zero while the rim still travels at a constant speed.
      const verticalSpeed = radius * radiansPerSecond * Math.sin(angle);
      const maximumSpeed = radius * radiansPerSecond;
      const velocityFraction = Math.abs(verticalSpeed) / maximumSpeed;
      const velocity = velocityFraction;
      const pointer = parts.shadow.children[2];
      pointer.setAttribute('stroke-width', step === 1 ? 2 : 2 + 2 * (1 - velocity) * blend);
    },

    dispose() {
      parts = null;
      step = 1;
    },
  };
})());
