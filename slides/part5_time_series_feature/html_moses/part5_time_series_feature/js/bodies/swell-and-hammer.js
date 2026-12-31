(() => {
  'use strict';

  const kit = MotionKit;
  const period = 4.25;
  const hitTime = 0.66;
  let scene;
  let captions;
  let captionKey;
  let layers;
  const waveNumber = 0.036;
  const waveRate = 4.7;
  const swellPeriod = 2 * Math.PI / waveRate;
  const paperSpeed = 45;
  const penX = 400;
  const paperLeft = 17;
  const wave = (x, t) => {
    const phase = x * waveNumber - t * waveRate;
    return 157 + 17 * Math.sin(phase) + 7 * Math.sin(2 * phase + 0.55);
  };
  const hitAge = t => kit.mod(t + 0.14, period) - hitTime;
  const buoyX = t => 246 + Math.sin(t * waveRate) * 8;
  const buoyY = t => wave(buoyX(t), t) - 2;
  const pressAt = age => age > 0 && age < Math.PI / 12 ? Math.sin(age * 12) * Math.exp(-age * 5.4) : 0;
  const pressPeak = Math.atan2(12, 5.4) / 12;
  const peakMark = hitTime - 0.14 + pressPeak;

  function layer(w, h, draw) {
    const canvas = document.createElement('canvas');
    canvas.width = w;
    canvas.height = h;
    draw(canvas.getContext('2d'));
    return canvas;
  }


  function sea(ctx, t, art) {
    ctx.save();
    kit.shape(ctx, p => {
      p.moveTo(0, 270);
      for (let x = 0; x <= 440; x += 8) p.lineTo(x, wave(x, t));
      p.lineTo(440, 270);
      p.closePath();
    }, {fill: art.mid, stroke: art.line, width: 4});
    kit.shape(ctx, p => {
      p.moveTo(440, 112);
      p.lineTo(400, 123);
      p.quadraticCurveTo(366, 144, 352, 183);
      p.quadraticCurveTo(342, 216, 310, 270);
      p.lineTo(440, 270);
      p.closePath();
    }, {fill: art.strong, stroke: art.line, width: 4});
    const x = buoyX(t);
    const y = buoyY(t);
    kit.shape(ctx, p => {
      p.moveTo(x - 31, y - 13);
      p.lineTo(x + 31, y - 13);
      p.lineTo(x + 21, y + 6);
      p.lineTo(x - 21, y + 6);
      p.closePath();
    }, {fill: art.band, stroke: art.navy, width: 4});
    kit.block(ctx, art, x - 14, y - 29, 28, 16);
    const tip = 105 + (157 - y) * 0.55;
    kit.shape(ctx, p => {
      p.moveTo(x, y - 29);
      p.lineTo(x, y - 42);
      p.lineTo(363, 105);
      p.lineTo(428, tip);
      p.lineTo(428, tip + 108);
    }, {stroke: art.navy, width: 5});
    kit.circle(ctx, 363, 105, 8, {fill: art.card, stroke: art.navy, width: 4});
    kit.block(ctx, art, 418, tip + 102, 18, 19);
    ctx.restore();
    ctx.strokeStyle = art.navy;
    ctx.lineWidth = 4;
    kit.line(ctx, 428, tip + 120, 428, 270);
  }

  function hammerBase(ctx, art) {
    kit.shape(ctx, p => {
      p.moveTo(15, 231);
      p.lineTo(425, 231);
    }, {stroke: art.line, width: 3});
    kit.block(ctx, art, 317, 100, 58, 126);
    kit.block(ctx, art, 290, 208, 114, 22);
    kit.block(ctx, art, 88, 218, 125, 13);
  }

  function hammer(ctx, t, art) {
    const phase = kit.mod(t + 0.14, period);
    const age = phase - hitTime;
    const downswing = 1 - (phase / hitTime) ** 2;
    const lifted = age >= 0 ? kit.clamp((age - 0.18) / 1.62, 0, 1) : 0;
    const bounce = age >= 0 ? 0.29 * Math.sin(age * 12) * Math.exp(-age * 6) : 0;
    const angle = 0.43 * (age < 0 ? downswing : lifted * lifted * (3 - 2 * lifted)) + bounce;
    const press = 36 * pressAt(age);
    if (!layers.land) ctx.drawImage(layers.base, 0, 0);
    ctx.beginPath();
    for (const x of [108, 186]) {
      ctx.moveTo(x, 220);
      for (let j = 1; j <= 8; j++) {
        ctx.lineTo(x + ((j % 2) ? 7 : -7), 221 - j * (58 - press) / 8);
      }
    }
    ctx.lineWidth = 5;
    ctx.strokeStyle = art.line;
    ctx.stroke();
    kit.block(ctx, art, 82, 156 + press, 138, 24, {event: age >= 0 && age < 0.26});
    ctx.strokeStyle = art.navy;
    ctx.lineWidth = 5;
    kit.line(ctx, 218, 170 + press, 275, 170 + press);
    kit.line(ctx, 275, 170 + press, 275, 270);

    ctx.save();
    ctx.translate(346, 123);
    ctx.rotate(angle);
    kit.hammer(ctx, art);
    ctx.restore();
    kit.circle(ctx, 346, 123, 11, {fill: art.card, stroke: art.navy, width: 5});

    if (age >= 0 && age < 0.49) {
      ctx.globalAlpha = 1 - age / 0.49;
      ctx.strokeStyle = art.accent;
      ctx.lineWidth = 4.5;
      ctx.lineCap = 'round';
      for (const [x, dir] of [[112, -1], [151, -0.45], [188, 0.62], [206, 1]]) {
        const at = x + dir * age * 86;
        const y = 151 - 83 * age + 100 * age ** 2;
        kit.line(ctx, at, y, at + dir * 10, y - 11);
      }
      ctx.lineCap = 'butt';
      ctx.globalAlpha = 1;
    }
  }

  function mark(t, large) {
    if (!large) return kit.clamp((182 - buoyY(t)) / 47, 0, 1) * 0.4;
    return 0.03 + 0.94 * pressAt(hitAge(t)) / pressAt(pressPeak);
  }

  function paperGrid(ctx, art) {
    ctx.lineWidth = 1.4;
    ctx.strokeStyle = art.border;
    ctx.beginPath();
    for (let x = 0; x < 433; x += 27) {
      ctx.moveTo(x, 0);
      ctx.lineTo(x, 88);
    }
    for (let y = 16; y < 88; y += 17) {
      ctx.moveTo(0, y);
      ctx.lineTo(433, y);
    }
    ctx.stroke();
  }

  const paperY = (t, large) => 16 + mark(t, large) * 84;

  function paperTrace(large, art, width = penX - paperLeft) {
    const length = (large ? period : swellPeriod) * paperSpeed;

    const canvas = layer(Math.ceil(width + length + 8), 112, ctx => {
      ctx.strokeStyle = large ? art.accent : art.line;
      ctx.lineWidth = 5.6;
      ctx.lineJoin = 'round';
      ctx.beginPath();
      for (let x = 0; x <= ctx.canvas.width; x++) {
        const y = paperY((x - width) / paperSpeed, large);
        if (x === 0) ctx.moveTo(x, y);
        else ctx.lineTo(x, y);
      }
      ctx.stroke();
    });
    return {canvas, width, length};
  }

  function paper(ctx, t, large, art) {
    const gridOffset = kit.mod(t * paperSpeed, 27);
    ctx.drawImage(layers.paperGrid, gridOffset, 0, 404, 88, 17, 12, 404, 88);
    const trace = large ? layers.hammerTrace : layers.swellTrace;
    const scroll = kit.mod(t * paperSpeed, trace.length);
    ctx.drawImage(trace.canvas, scroll, 0, trace.width, 112, paperLeft, 0, trace.width, 112);
    const at = paperY(t, large);
    ctx.strokeStyle = art.navy;
    ctx.lineWidth = 5;
    kit.line(ctx, 432, 0, 419, at - 10);
    kit.line(ctx, 419, at - 10, penX, at);
    ctx.fillStyle = large ? art.accent : art.line;
    kit.dot(ctx, penX, at, 7);
  }

  function scale(ctx, t, large, art) {
    const age = large ? hitAge(t) - 0.27 : kit.mod(t + 0.15, 0.68);
    const duration = large ? 0.36 : 0.45;
    const load = large ? mark(peakMark, true) ** 4 : mark(t - age, false) ** 4;
    const down = large ? 48 : 6;
    const release = large ? kit.clamp((age - 2.3) / 0.6, 0, 1) : kit.clamp((age - 0.58) / 0.1, 0, 1);
    const pan = 144 + down * kit.clamp((age - duration) / 0.14, 0, 1) * (1 - release);
    kit.block(ctx, art, 12, 251, 186, 17);
    kit.scalePan(ctx, art, 6, pan, 198, 12, 251);
    if (!large) {
      for (let i = 0; i < 5; i++) {
        const height = 11 + 800 * mark(t - 0.3 - i * 0.13, false) ** 4;
        kit.block(ctx, art, 17 + i * 29, pan - height, 23, height);
      }
    }
    if (age < 0 || (large && age >= 2.9)) return;
    const width = 21 + 102 * load;
    const height = 12 + 52 * load;
    const fall = kit.clamp(age / duration, 0, 1) ** 2;
    const start = height + (large ? 58 : 72);
    const bottom = start + (pan - start) * fall;
    const center = large ? 105 : 177;
    kit.block(ctx, art, center - width / 2, bottom - height, width, height, {event: large});
  }

  function coast(s, t, showScale) {
    const {ctx, w, h, art} = s;
    const u = w / 1920;
    const ground = h / u - 146;
    if (!layers.land) {
      layers.land = layer(1920, 479, c => {
        c.translate(1380, 0);
        c.scale(1.23, 1.23);
        hammerBase(c, art);
        c.resetTransform();
        c.translate(0, 333);
        c.fillStyle = art.strong;
        c.fillRect(0, 0, 1920, 146);
        kit.paperStrip(c, art, 0, 0, 1920, 144);
        c.strokeStyle = art.border;
        c.lineWidth = 1.5;
        for (let x = 0; x < 1920; x += 36) kit.line(c, x, 0, x, 144);
        for (let y = 22; y < 144; y += 22) kit.line(c, 0, y, 1920, y);
        c.strokeStyle = art.navy;
        c.lineWidth = 4;
        kit.line(c, 0, 0, 1920, 0);
      });
      layers.waves = paperTrace(false, art, 526);
      layers.hits = paperTrace(true, art, 690);
    }
    ctx.save();
    ctx.scale(u, u);
    ctx.translate(0, ground);
    ctx.drawImage(layers.land, 0, -333);
    const place = (x, factor, draw) => {
      ctx.save();
      ctx.translate(x, -270 * factor);
      ctx.scale(factor, factor);
      draw();
      ctx.restore();
    };
    place(0, 1.6, () => sea(ctx, t, art));
    place(1380, 1.23, () => hammer(ctx, t, art));
    if (showScale) {
      place(725, 1.32, () => scale(ctx, t, false, art));
      place(1040, 1.32, () => scale(ctx, t, true, art));
    }
    for (const large of [false, true]) {
      const trace = large ? layers.hits : layers.waves;
      const start = large ? 704 : 0;
      const tip = start + trace.width * 1.3;
      const arm = large ? 1380 + 275 * 1.23 : 428 * 1.6;
      const y = paperY(t, large) * 1.3;
      const scroll = kit.mod(t * paperSpeed, trace.length);
      ctx.drawImage(trace.canvas, scroll, 0, trace.width, 112, start, 0, trace.width * 1.3, 145.6);
      ctx.strokeStyle = art.navy;
      ctx.lineWidth = 5;
      kit.line(ctx, arm, 0, tip, y);
      ctx.fillStyle = large ? art.accent : art.line;
      kit.dot(ctx, tip, y, 9);
    }
    ctx.restore();
  }

  function landscape(s, x, y, width, height, t, large, showScale) {
    const {ctx, art} = s;
    const factor = Math.min(width / 668, height / 382);
    const base = y + height - factor * 112;
    const left = x + (width - 668 * factor) / 2;
    const main = left + (large ? 228 : 0) * factor;
    ctx.save();
    ctx.translate(main, base - 270 * factor);
    ctx.scale(factor, factor);
    if (large) hammer(ctx, t, art);
    else sea(ctx, t, art);
    ctx.translate(large ? -224 : 450, 0);
    if (showScale) scale(ctx, t, large, art);
    ctx.restore();

    ctx.save();
    ctx.translate(x, base);
    ctx.scale(factor, factor);
    const length = width / factor;
    kit.paperStrip(ctx, art, 1, 0, length - 2, 108);
    const offset = (length - 668) / 2 + (large ? 228 : 0);
    ctx.translate(offset, 0);
    paper(ctx, t, large, art);
    ctx.restore();
    ctx.strokeStyle = art.navy;
    ctx.lineWidth = 4 * factor;
    kit.line(ctx, x, base, x + width, base);
  }

  Scene.register('swell-and-hammer', {
    setup({panel}) {
      scene = kit.surface(panel.querySelector('[data-scene]'));
      captions = kit.surface(panel.querySelector('[data-captions]'));
      captionKey = '';
      layers = null;
    },
    step(n, api) {
      api.stage = n;
    },
    draw(api, t) {
      if (!scene.measure()) return;
      const {w, h, art, label: size} = scene;
      if (!layers) {
        layers = {
          base: layer(440, 270, ctx => hammerBase(ctx, art)),
          paperGrid: layer(433, 88, ctx => paperGrid(ctx, art)),
          swellTrace: paperTrace(false, art),
          hammerTrace: paperTrace(true, art),
        };
      }

      if (!api.reading()) {
        scene.canvas.dataset.importantRegions = '[[0,0.31,0.36,1],[0.37,0.35,0.70,1],[0.76,0.18,1,1]]';
        if (captionKey !== w && captions.measure()) {
          captionKey = w;
          kit.label(captions, 'Small pushes', w * 0.056, h * 0.30);
          kit.label(captions, 'Large hits', w * 0.82, h * 0.093);
        }
        coast(scene, t, api.stage > 1);
        return;
      }
      const gap = size * 0.52;
      const stacked = api.reading() && w < 600;
      const width = stacked ? w : w / 2;
      const height = stacked ? (h - gap) / 2 : h;
      const key = [w, h, scene.px].join('|');
      if (key !== captionKey && captions.measure()) {
        captionKey = key;
        kit.label(captions, 'Small pushes', 1, size * 0.53, {size: size * 0.96});
        const rightX = stacked ? 1 : width + 1;
        const rightY = (stacked ? height + gap : 0) + size * 0.53;
        kit.label(captions, 'Large hits', rightX, rightY, {size: size * 0.96});
      }

      for (let i = 0; i < 2; i++) {
        const x = stacked ? 0 : i * width;
        const y = stacked ? i * (height + gap) : 0;
        const sky = size * 1.12;
        landscape(scene, x, y + sky, width, height - sky, t, i === 1, api.stage > 1);
      }
    },
    dispose() {
      scene = captions = layers = null;
    },
  });
})();
