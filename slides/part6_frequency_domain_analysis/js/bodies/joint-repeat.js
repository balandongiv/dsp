// composition: Stacked crests stamp two tracks between shared vertical boundaries.
(() => {
  const d = DspKit;
  const a = d.Records.A;
  const spectrum = d.amplitude(a.samples,a.fs);
  const rates = Array.from(spectrum.freqs).filter((f,i) => spectrum.values[i]>.5);
  Scene.register('joint-repeat', {
    draw(api,t) {
      const s = api.surface;
      const {w,h,label:l,ctx:c} = s;
      const box = {x:0,y:0,w,h};
      const left = 7.7*l;
      const right = w-1.3*l;
      const X = u => left+(right-left)*u/a.seconds;
      const p = d.loop(t,4)/4;
      const done = api.stage>1 || t>=4;
      const height = (h-4.95*l)/2;
      const radius = height/2;
      const top = l;
      const lower = top+height+.8*l;
      const line = (x,y,u,v,color,width) => {
        c.beginPath();
        c.moveTo(x,y);
        c.lineTo(u,v);
        c.strokeStyle = color;
        c.lineWidth = width;
        c.stroke();
      };
      const dot = (x,y,color,r) => {
        c.beginPath();
        c.arc(x,y,r,0,Math.PI*2);
        c.fillStyle = color;
        c.fill();
      };
      d.card(s,{x:.2*l,y:.2*l,w:w-.4*l,h:h-.4*l});
      const end = api.stage>1 ? d.ramp(api.since,0,4) : 0;
      if (api.stage>1) {
        line(left,top,left,lower,s.deep,.15*l);
        line(X(end),top,X(end),lower,s.deep,.15*l);
      }
      c.setLineDash(d.DASH);
      line(X(p),top,X(p),lower+height,s.steel,.06*l);
      c.setLineDash([]);
      a.parts.forEach((fn,i) => {
        const color = i ? s.orange : s.blue;
        const y = (i ? lower : top)+radius;
        const Y = u => y-radius*fn(u)/fn(0);
        const name = (i ? 'Orange ' : 'Blue ')+rates[i]+' Hz';
        d.label(s,box,name,left/2,y,{color});
        line(left,y,right,y,s.grid,.06*l);
        const trace = (fraction,stroke) => {
          const steps = Math.max(1,Math.ceil((right-left)*fraction));
          c.beginPath();
          for (let j=0; j<=steps; j++) {
            const u = a.seconds*fraction*j/steps;
            c.lineTo(X(u),Y(u));
          }
          c.strokeStyle = stroke;
          c.lineWidth = .12*l;
          c.stroke();
        };
        if (done) trace(1,s.edge);
        trace(p,color);
        for (let k=0; k<=rates[i]*a.seconds; k++) {
          const u = k/rates[i];
          if (done || u<=p*a.seconds) dot(X(u),Y(u),color,.2*l);
        }
        dot(X(p),Y(p*a.seconds),color,.31*l);
      });
      for (const u of [0,a.seconds/2,a.seconds]) {
        d.label(s,box,String(u),X(u),h-2.25*l);
      }
      d.label(s,box,'Time (s)',X(a.seconds/2),h-.85*l);
      d.label(s,box,'Slowed playback',left/2,h-.9*l);
    }
  });
})();
