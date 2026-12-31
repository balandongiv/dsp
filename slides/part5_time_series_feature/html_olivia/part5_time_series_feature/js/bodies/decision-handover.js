(() => {
  'use strict';
  const kit = MotionKit;
  kit.wideScene('decision-handover', ({ctx, art, text, stroke, stage, time, elapsed, sheet, protect, state}) => {
    state.started ??= stage === 1 ? time - elapsed : time - 2.6;
    const handover = Math.max(0, time - state.started);
    const travelling = kit.clamp(handover / 2.6, 0, 1);
    kit.profilePerson(ctx, art, 323, 596, 480, {reach: 135 - 40 * travelling});
    kit.profilePerson(ctx, art, 1605, 596, 480, {face: -1, reach: 46 + 99 * travelling, coat: true});
    kit.rounded(ctx, 428, 444, 1063, 32, 7, art.band, art.navy);
    for (const x of [476, 1417]) {
      kit.rounded(ctx, x, 470, 25, 126, 4, art.strong, art.navy);
    }
    kit.rounded(ctx, 441, 358, 1038, 79, 10, art.card, art.line);
    stroke(452, 397, 1468, 397, art.border, 3);
    const value = kit.motorTrace(ctx, art, {left: 454, right: 1466, y: 396, amplitude: 21, time, dots: true});
    const start = 470;
    const dock = 661;
    const tray = start + (dock - start) * travelling;
    kit.rounded(ctx, tray - 21, 326, 838, 18, 7, art.band, art.navy);
    const cards = [
      ['Number', 0, 157],
      ['Window settings', 174, 291],
      ['Original waveform', 482, 331],
    ];
    for (const [i, [name, dx, width]] of cards.entries()) {
      const arrive = kit.clamp((handover - i * .39) / .61, 0, 1);
      if (arrive === 0) continue;
      const x = tray + dx;
      const y = 244 + 77 * (1 - arrive);
      kit.rounded(ctx, x, y, width, 76, 8, i === 0 ? art.accentSoft : art.card,
        i === 0 ? art.accent : art.line);
      text(name, x + width / 2, y + 24, i === 0 ? 37 : 34);
      if (i === 0) kit.rounded(ctx, x + 49, y + 57, 49, 7, 3, art.accentInk);
      if (i === 1) kit.window(sheet, x + 42, x + width - 42, y + 59);
      if (i === 2) {
        const start = 822;
        const sourceTime = Math.max(0, state.started + .78);
        const delay = (sourceTime - time) * 110;
        kit.shape(ctx, p => {
          p.moveTo(x + 14, y + 59 + (value(start - delay) - 396) / 2);
          for (let dx = 14; dx < width - 14; dx += 4) {
            p.lineTo(x + dx, y + 59 + (value(start + dx - 14 - delay) - 396) / 2);
          }
        }, {stroke: art.mid, width: 4});
      }
    }
    if (stage >= 2) {
      const scan = 474 + 978 * kit.mod(elapsed / 3.5, 1);
      stroke(scan, 367, scan, 426, art.accentInk, 5);
      kit.circle(ctx, scan, 367, 7, {fill: art.accent});
    }
    protect([252, 107, 1683, 601]);
  });
})();

