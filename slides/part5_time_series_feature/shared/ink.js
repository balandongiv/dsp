/* Ink: sharp vector drawing on a canvas with WebGPU, or with Canvas 2D when there is no WebGPU. No image files.
   const ink = await Ink.open(canvas);   once, in setup
   ink.begin(1774, 840);                 every draw: size of the drawing in units, fitted into the canvas
   ink.shape(shape, look, place)         filled outline; shape = Ink.shape([[x,y, x,y, ...], ...]) or one layer of Ink.art
   ink.art(layers, place, look)          all layers of a traced picture, in order
   ink.line(line, look, place)           line = Ink.line([x,y, x,y, ...])
   ink.dots(dots, look, place)           dots = Ink.dots([x,y,radius, ...])
   ink.end();
   look:  { color, alpha, fade: 0..1 with paper: '#fff', clip: [x,y,w,h] in drawing units,
            gradient: [x0, color, x1, color, x2, color], width, from: 0..1, to: 0..1, dash: [on, off], count }
   place: Ink.at(x, y, scale, turn in degrees, centreX, centreY): the centre of the source lands on x, y.
   Make shapes, lines and dots once, outside draw. */
(() => {
  'use strict';
  const art = {}, UNIFORM = 256, MAX = 1200;
  const hex = (c) => { const h = c.length === 4 ? c.replace(/\w/g, '$&$&') : c; return [1, 3, 5].map((i) => parseInt(h.slice(i, i + 2), 16) / 255); };
  const colours = new Map(), rgb = (c) => { if (!colours.has(c)) colours.set(c, hex(c)); return colours.get(c); };
  const css = (c, a) => `rgba(${c.map((v) => Math.round(v * 255)).join()},${a})`;
  function shape(rings) {
    let box = [1e9, 1e9, -1e9, -1e9];
    rings.forEach((r) => { for (let i = 0; i < r.length; i += 2) box = [Math.min(box[0], r[i]), Math.min(box[1], r[i + 1]), Math.max(box[2], r[i]), Math.max(box[3], r[i + 1])]; });
    return { rings, box };
  }
  /* Traced data: rings separated by ";", whole numbers in tenths of a source pixel, first point absolute, then steps. */
  function decode(text) {
    return shape(text.split(';').map((ring) => { const n = ring.match(/-?\d+/g), out = new Array(n.length); let x = 0, y = 0; for (let i = 0; i < n.length; i += 2) { x += +n[i]; y += +n[i + 1]; out[i] = x / 10; out[i + 1] = y / 10; } return out; }));
  }
  function add(id, pictures) { art[id] = Object.fromEntries(Object.entries(pictures).map(([name, layers]) => [name, layers.map(([color, d]) => Object.assign(decode(d), { color }))])); }
  function line(points) {
    const s = [0]; for (let i = 2; i < points.length; i += 2) s.push(s[s.length - 1] + Math.hypot(points[i] - points[i - 2], points[i + 1] - points[i - 1]));
    return { points, s, length: s[s.length - 1] };
  }
  const dots = (list) => ({ list, n: list.length / 3 });
  const at = (x, y, scale = 1, turn = 0, cx = 0, cy = 0) => { const r = turn * Math.PI / 180, c = Math.cos(r) * scale, s = Math.sin(r) * scale; return [c, s, -s, c, x - c * cx + s * cy, y - s * cx - c * cy]; };
  const HOME = [1, 0, 0, 1, 0, 0];
  const mixed = (c, look) => { const v = rgb(c), k = look.fade; if (k === undefined || k >= 1) return v; const p = rgb(look.paper || '#ffffff'); return v.map((n, i) => p[i] + (n - p[i]) * Math.max(0, k)); };

  const CODE = `
  struct U { m: vec4f, e: vec4f, c0: vec4f, c1: vec4f, c2: vec4f, g: vec4f, box: vec4f, k: vec4f, d: vec4f };
  @group(0) @binding(0) var<uniform> u: U;
  fn place(p: vec2f) -> vec4f { return vec4f(u.m.x * p.x + u.m.z * p.y + u.e.x, u.m.y * p.x + u.m.w * p.y + u.e.y, 0.0, 1.0); }
  const Q = array<vec2f, 6>(vec2f(0, 0), vec2f(1, 0), vec2f(0, 1), vec2f(0, 1), vec2f(1, 0), vec2f(1, 1));
  struct V { @builtin(position) at: vec4f, @location(0) p: vec2f, @location(1) @interpolate(flat) q: vec4f, @location(2) @interpolate(flat) r: vec2f };
  @vertex fn fan(@location(0) p: vec2f) -> @builtin(position) vec4f { return place(p); }
  @fragment fn none() -> @location(0) vec4f { return vec4f(0.0); }
  @vertex fn cover(@builtin(vertex_index) i: u32) -> V { let p = mix(u.box.xy, u.box.zw, Q[i]); return V(place(p), p, vec4f(0.0), vec2f(0.0)); }
  fn ink(x: f32) -> vec4f {
    if (u.g.w < 0.5) { return u.c0; }
    if (x < u.g.y) { return mix(u.c0, u.c1, clamp((x - u.g.x) / (u.g.y - u.g.x), 0.0, 1.0)); }
    return mix(u.c1, u.c2, clamp((x - u.g.y) / (u.g.z - u.g.y), 0.0, 1.0));
  }
  @fragment fn paint(v: V) -> @location(0) vec4f { return ink(v.p.x); }
  @vertex fn dot(@builtin(vertex_index) i: u32, @location(0) d: vec3f) -> V { let r = d.z * u.k.x + u.k.w; let o = (Q[i] * 2.0 - 1.0) * r; return V(place(d.xy + o), o, vec4f(0.0), vec2f(d.z * u.k.x, 0.0)); }
  @fragment fn round(v: V) -> @location(0) vec4f { let a = clamp((v.r.x - length(v.p)) / u.k.w + 0.5, 0.0, 1.0); return u.c0 * a; }
  @vertex fn seg(@builtin(vertex_index) i: u32, @location(0) a: vec4f, @location(1) s: vec2f) -> V {
    let along = normalize(a.zw - a.xy + vec2f(1e-6, 0.0)); let side = vec2f(-along.y, along.x); let w = u.k.x * 0.5 + u.k.w; let c = Q[i] * 2.0 - 1.0;
    let p = select(a.xy - along * w, a.zw + along * w, c.x > 0.0) + side * c.y * w;
    return V(place(p), p, a, s);
  }
  @fragment fn stroke(v: V) -> @location(0) vec4f {
    let ab = v.q.zw - v.q.xy; let len = v.r.y - v.r.x;
    let lo = clamp((u.k.y - v.r.x) / max(len, 1e-5), 0.0, 1.0); let hi = clamp((u.k.z - v.r.x) / max(len, 1e-5), 0.0, 1.0);
    if (u.k.z <= v.r.x || u.k.y >= v.r.y) { discard; }
    let h = clamp(dot2(v.p - v.q.xy, ab) / max(dot2(ab, ab), 1e-6), lo, hi);
    if (u.d.x > 0.0 && (v.r.x + h * len) % (u.d.x + u.d.y) > u.d.x) { discard; }
    let a = clamp((u.k.x * 0.5 - length(v.p - v.q.xy - ab * h)) / u.k.w + 0.5, 0.0, 1.0);
    return u.c0 * a;
  }
  fn dot2(a: vec2f, b: vec2f) -> f32 { return a.x * b.x + a.y * b.y; }`;

  async function openGpu(canvas) {
    const adapter = navigator.gpu ? await navigator.gpu.requestAdapter().catch(() => null) : null;
    const device = adapter ? await adapter.requestDevice().catch(() => null) : null;
    if (!device) return null;
    const context = canvas.getContext('webgpu'), format = navigator.gpu.getPreferredCanvasFormat();
    context.configure({ device, format, alphaMode: 'premultiplied' });
    const module = device.createShaderModule({ code: CODE });
    const bindLayout = device.createBindGroupLayout({ entries: [{ binding: 0, visibility: 3, buffer: { type: 'uniform', hasDynamicOffset: true, minBindingSize: 144 } }] });
    const layout = device.createPipelineLayout({ bindGroupLayouts: [bindLayout] });
    const blend = { color: { srcFactor: 'one', dstFactor: 'one-minus-src-alpha' }, alpha: { srcFactor: 'one', dstFactor: 'one-minus-src-alpha' } };
    const make = (vs, fs, buffers, face, writeMask = 15) => device.createRenderPipeline({ layout, vertex: { module, entryPoint: vs, buffers }, fragment: { module, entryPoint: fs, targets: [{ format, blend, writeMask }] },
      primitive: { topology: 'triangle-list' }, multisample: { count: 4 }, depthStencil: { format: 'stencil8', stencilFront: face, stencilBack: face } });
    const keep = { compare: 'always', passOp: 'keep' }, attr = (shaderLocation, offset, f) => ({ shaderLocation, offset, format: f });
    const pipes = {
      fan: make('fan', 'none', [{ arrayStride: 8, attributes: [attr(0, 0, 'float32x2')] }], { compare: 'always', passOp: 'invert' }, 0),
      cover: make('cover', 'paint', [], { compare: 'not-equal', passOp: 'zero', failOp: 'zero' }),
      dots: make('dot', 'round', [{ arrayStride: 12, stepMode: 'instance', attributes: [attr(0, 0, 'float32x3')] }], keep),
      line: make('seg', 'stroke', [{ arrayStride: 24, stepMode: 'instance', attributes: [attr(0, 0, 'float32x4'), attr(1, 16, 'float32x2')] }], keep),
    };
    const uniforms = device.createBuffer({ size: UNIFORM * MAX, usage: 72 }), values = new Float32Array(UNIFORM / 4 * MAX);
    const group = device.createBindGroup({ layout: bindLayout, entries: [{ binding: 0, resource: { buffer: uniforms, size: 144 } }] });
    const cache = new WeakMap(), upload = (data, usage) => { const b = device.createBuffer({ size: Math.max(16, data.byteLength), usage: usage | 8 }); device.queue.writeBuffer(b, 0, data); return b; };
    function buffers(kind, o) {
      if (cache.has(o)) return cache.get(o);
      let made;
      if (kind === 'shape') {
        const index = []; let base = 0;
        o.rings.forEach((r) => { const n = r.length / 2; for (let i = 1; i < n - 1; i++) index.push(base, base + i, base + i + 1); base += n; });
        made = { v: upload(new Float32Array(o.rings.flat()), 32), i: upload(new Uint32Array(index), 16), n: index.length };
      } else if (kind === 'dots') made = { v: upload(new Float32Array(o.list), 32), n: o.n };
      else { const d = []; for (let i = 0; i < o.s.length - 1; i++) d.push(o.points[2 * i], o.points[2 * i + 1], o.points[2 * i + 2], o.points[2 * i + 3], o.s[i], o.s[i + 1]); made = { v: upload(new Float32Array(d), 32), n: o.s.length - 1 }; }
      cache.set(o, made); return made;
    }
    let colour = null, stencil = null, encoder, pass, used, fit, W, H;
    return {
      kind: 'webgpu', destroy: () => device.destroy(),
      begin(f) {
        fit = f; W = canvas.width; H = canvas.height; used = 0;
        if (!colour || colour.width !== W || colour.height !== H) {
          if (colour) { colour.destroy(); stencil.destroy(); }
          colour = device.createTexture({ size: [W, H], sampleCount: 4, format, usage: 16 }); stencil = device.createTexture({ size: [W, H], sampleCount: 4, format: 'stencil8', usage: 16 });
        }
        encoder = device.createCommandEncoder();
        pass = encoder.beginRenderPass({ colorAttachments: [{ view: colour.createView(), resolveTarget: context.getCurrentTexture().createView(), clearValue: [0, 0, 0, 0], loadOp: 'clear', storeOp: 'discard' }],
          depthStencilAttachment: { view: stencil.createView(), stencilClearValue: 0, stencilLoadOp: 'clear', stencilStoreOp: 'discard' } });
      },
      draw(kind, o, look, m) {
        if (used >= MAX) return;
        const b = buffers(kind, o), at = used++ * UNIFORM, u = at / 4, [s, ox, oy] = fit, a = look.alpha === undefined ? 1 : look.alpha, ink = (c) => [...mixed(c, look).map((v) => v * a), a];
        const px = 1 / (s * Math.hypot(m[0], m[1])), g = look.gradient;
        values.set([m[0] * s * 2 / W, -m[1] * s * 2 / H, m[2] * s * 2 / W, -m[3] * s * 2 / H, (m[4] * s + ox) * 2 / W - 1, 1 - (m[5] * s + oy) * 2 / H, 0, 0], u);
        values.set(ink(g ? g[1] : look.color || o.color), u + 8);
        if (g) { values.set(ink(g[3]), u + 12); values.set(ink(g[5]), u + 16); }
        values.set(g ? [g[0], g[2], g[4], 1] : [0, 0, 0, 0], u + 20);
        if (o.box) values.set(o.box, u + 24);
        values.set([kind === 'line' ? look.width || 1 : look.size === undefined ? 1 : look.size, (look.from || 0) * (o.length || 0), (look.to === undefined ? 1 : look.to) * (o.length || 0), px, look.dash ? look.dash[0] : 0, look.dash ? look.dash[1] : 0, 0, 0], u + 28);
        const c = look.clip, x = c ? Math.min(W, Math.max(0, Math.round(c[0] * s + ox))) : 0, y = c ? Math.min(H, Math.max(0, Math.round(c[1] * s + oy))) : 0;
        const w = c ? Math.min(W - x, Math.max(0, Math.round((c[0] + c[2]) * s + ox) - x)) : W, h = c ? Math.min(H - y, Math.max(0, Math.round((c[1] + c[3]) * s + oy) - y)) : H;
        if (!w || !h || (look.count !== undefined && look.count < .5)) return;
        pass.setScissorRect(x, y, w, h); pass.setBindGroup(0, group, [at]);
        if (kind === 'shape') {
          pass.setPipeline(pipes.fan); pass.setVertexBuffer(0, b.v); pass.setIndexBuffer(b.i, 'uint32'); pass.setStencilReference(0); pass.drawIndexed(b.n);
          pass.setPipeline(pipes.cover); pass.draw(6);
        } else { pass.setPipeline(pipes[kind]); pass.setVertexBuffer(0, b.v); pass.draw(6, look.count === undefined ? b.n : Math.min(b.n, Math.max(0, Math.round(look.count)))); }
      },
      end() { pass.end(); device.queue.writeBuffer(uniforms, 0, values, 0, Math.max(1, used) * UNIFORM / 4); device.queue.submit([encoder.finish()]); },
    };
  }

  function open2d(canvas) {
    const pen = canvas.getContext('2d'), cache = new WeakMap(); let fit;
    const path = (o) => { if (!cache.has(o)) { const p = new Path2D(); o.rings.forEach((r) => { p.moveTo(r[0], r[1]); for (let i = 2; i < r.length; i += 2) p.lineTo(r[i], r[i + 1]); p.closePath(); }); cache.set(o, p); } return cache.get(o); };
    return {
      kind: 'canvas', destroy() {},
      begin(f) { fit = f; pen.setTransform(1, 0, 0, 1, 0, 0); pen.clearRect(0, 0, canvas.width, canvas.height); },
      draw(kind, o, look, m) {
        const [s, ox, oy] = fit, a = look.alpha === undefined ? 1 : look.alpha, g = look.gradient;
        pen.save(); pen.setTransform(s, 0, 0, s, ox, oy);
        if (look.clip) { pen.beginPath(); pen.rect(...look.clip); pen.clip(); }
        pen.transform(...m);
        let paint = css(mixed(g ? g[1] : look.color || o.color, look), a);
        if (g) { paint = pen.createLinearGradient(g[0], 0, g[4], 0); [[0, 1], [(g[2] - g[0]) / (g[4] - g[0]), 3], [1, 5]].forEach(([p, i]) => paint.addColorStop(p, css(mixed(g[i], look), a))); }
        pen.fillStyle = pen.strokeStyle = paint;
        if (kind === 'shape') pen.fill(path(o), 'evenodd');
        else if (kind === 'dots') { const n = look.count === undefined ? o.n : Math.min(o.n, Math.max(0, Math.round(look.count))), k = look.size === undefined ? 1 : look.size; for (let i = 0; i < n; i++) { pen.beginPath(); pen.arc(o.list[3 * i], o.list[3 * i + 1], o.list[3 * i + 2] * k, 0, 7); pen.fill(); } }
        else {
          const lo = (look.from || 0) * o.length, hi = (look.to === undefined ? 1 : look.to) * o.length; if (hi <= lo) { pen.restore(); return; }
          pen.lineWidth = look.width || 1; pen.lineJoin = 'round'; pen.lineCap = look.dash ? 'butt' : 'round'; if (look.dash) { pen.setLineDash(look.dash); pen.lineDashOffset = lo; }
          const on = (i, d) => { const k = (d - o.s[i]) / (o.s[i + 1] - o.s[i] || 1); return [o.points[2 * i] + (o.points[2 * i + 2] - o.points[2 * i]) * k, o.points[2 * i + 1] + (o.points[2 * i + 3] - o.points[2 * i + 1]) * k]; };
          pen.beginPath(); let started = false;
          for (let i = 0; i < o.s.length - 1; i++) { if (o.s[i + 1] <= lo || o.s[i] >= hi) continue; if (!started) { pen.moveTo(...on(i, Math.max(lo, o.s[i]))); started = true; } pen.lineTo(...on(i, Math.min(hi, o.s[i + 1]))); }
          pen.stroke();
        }
        pen.restore();
      },
      end() {},
    };
  }

  async function open(canvas) {
    const tool = (await openGpu(canvas)) || open2d(canvas);
    canvas.dataset.ink = tool.kind;
    const api = {
      kind: tool.kind, destroy: tool.destroy, end: tool.end,
      begin(w, h) { const s = Math.min(canvas.width / w, canvas.height / h); tool.begin([s, (canvas.width - w * s) / 2, (canvas.height - h * s) / 2]); },
      shape: (o, look = {}, place = HOME) => tool.draw('shape', o, look, place),
      line: (o, look = {}, place = HOME) => tool.draw('line', o, look, place),
      dots: (o, look = {}, place = HOME) => tool.draw('dots', o, look, place),
      art: (layers, place = HOME, look = {}) => layers.forEach((l) => tool.draw('shape', l, { ...look, color: l.color }, place)),
    };
    return api;
  }
  window.Ink = { open, add, art, shape, line, dots, at };
})();
