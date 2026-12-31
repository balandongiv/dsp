// composition: Paired rotating hands project their vertical positions into two cosine strips.
Scene.register('where-cycle-starts', {
  draw(api, t) {
    const s = api.surface;
    const d = DspKit;
    const {l, w, h, label} = G12.frame(s, false);
    const lane = (h-l)/2;
    const r = Math.min(w*0.14, lane/2-1.55*l);
    const x = r+1.25*l;
    const start = 2*x+0.6*l;
    const p = t%2/2;
    const tau = 2*Math.PI;
    const offset = api.stage === 1 ? 0 : tau/4*d.ramp(api.since, 0, 1);
    const c = s.ctx;
    for (const i of [0,1]) {
      const y = (i+0.5)*lane+1.1*l;
      const color = i ? s.orange : s.blue;
      const angle = p*tau + i*offset;
      const fn = u => Math.cos(tau*u+i*offset);
      label(i ? 'Shifted cosine' : 'Reference cosine', w/2, y-r-0.85*l, color);
      const row = G12.plot(s, start, y, w-start-1.3*l, r, 1, fn, color, p, t>=2);
      const hand = (a, ink, dash) => {
        c.beginPath();
        c.moveTo(x,y);
        c.lineTo(x+r*Math.sin(a),y-r*Math.cos(a));
        c.strokeStyle = ink;
        c.lineWidth = l*0.14;
        c.setLineDash(dash);
        c.stroke();
      };
      c.save();
      c.beginPath();
      c.arc(x,y,r,0,tau);
      c.fillStyle = s.pale;
      c.fill();
      c.strokeStyle = s.line;
      c.lineWidth = l*0.07;
      c.stroke();
      hand(0,s.steel,[]);
      if (i && api.stage === 3) {
        c.beginPath();
        c.arc(x,y,r*0.55,-tau/4,offset-tau/4);
        c.strokeStyle = color;
        c.stroke();
        hand(offset,color,d.DASH);
      }
      hand(angle,color,i ? d.DASH : []);
      c.beginPath();
      c.arc(x+r*Math.sin(angle),y-r*Math.cos(angle),0.26*l,0,tau);
      c.fillStyle = color;
      c.fill();
      c.restore();
      row.line((x+r*Math.sin(angle)-start)/(row.X(1)-start),fn(p),p,fn(p),s.steel,d.DASH);
      row.dot(0,fn(0),color);
    }
  },
});
