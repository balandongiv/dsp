// composition: A large clock stamps a numbered ruler above a growing equation.
(() => {
  const d = DspKit;
  const a = d.Records.A;
  const spectrum = d.amplitude(a.samples, a.fs);
  const rate = spectrum.freqs.find((f, i) => spectrum.values[i] > .5);
  const count = rate * a.seconds;
  Scene.register('cycles-per-second', {
    draw(api, t) {
      const s = api.surface;
      const {w, h, label: l, ctx: c} = s;
      const narrow = w < 22*l;
      const box = {x: 0, y: 0, w, h};
      const x = w*(narrow ? .24 : .22);
      const y = h*(narrow ? .42 : .54);
      const r = Math.min(x-l, y-2*l, h*(narrow ? .29 : .4));
      const left = x*2+l;
      const right = w-l;
      const span = right-left;
      const row = h*(narrow ? .22 : .28);
      const rail = h*(narrow ? .45 : .49);
      const bottom = h*(narrow ? .87 : .84);
      const mid = (left+right)/2;
      const p = d.loop(t, count);
      const angle = p*2*Math.PI;
      const line = (u,v,U,V,color,width) => {
        c.beginPath();
        c.moveTo(u,v);
        c.lineTo(U,V);
        c.strokeStyle = color;
        c.lineWidth = width;
        c.stroke();
      };
      d.label(s,box,'Blue clock',x,l);
      c.lineCap = 'round';
      c.beginPath();
      c.arc(x,y,r,0,2*Math.PI);
      c.fillStyle = s.card;
      c.fill();
      c.strokeStyle = s.line;
      c.lineWidth = .08*l;
      c.stroke();
      for (let i=0; i<12; i++) {
        const u = Math.sin(i*Math.PI/6);
        const v = -Math.cos(i*Math.PI/6);
        line(x+u*r*.82,y+v*r*.82,x+u*r*.94,y+v*r*.94,s.deep,.12*l);
      }
      line(x,y,x+r*.78*Math.sin(angle),y-r*.78*Math.cos(angle),s.blue,.25*l);
      line(x,y,x,y,s.deep,.43*l);
      line(left,rail,right,rail,s.ink,.07*l);
      for (let i=0; i<=count; i++) {
        const X = left+span*i/count;
        line(X,rail-.24*l,X,rail+.24*l,s.ink,.08*l);
        if (!i || (api.stage===1 && t<i)) continue;
        const drop = d.ramp(d.loop(t-i,count),0,.3);
        if (api.stage>1 || t-i>=.3) d.plate(s,String(i),X-l*.55,row,{color:'blue'});
        if (t>=i && drop<1) {
          const u = x+(X-x)*drop;
          const v = y-r+(rail-y+r)*drop;
          line(u,v,u,v,s.mid,.54*l);
        }
      }
      const cursor = left+span*p/count;
      line(left,rail,cursor,rail,s.blue,.16*l);
      line(cursor,rail-.4*l,cursor,rail+.4*l,s.deep,.18*l);
      const time = a.seconds+' s';
      const timeY = rail+1.45*l;
      if (api.stage===1 || api.since>.6) d.label(s,box,time,mid,timeY);
      if (api.stage===1) return;
      const start = narrow ? l : left;
      const width = right-start;
      d.card(s,{x:start,y:bottom-l,w:width,h:2*l});
      const slot = f => start+width*f;
      const age = api.stage===2 ? api.since : 20;
      const fly = d.ramp(age,.65,.8);
      const timeFly = d.ramp(age,0,.6);
      if (fly>0) {
        const transfer = d.ramp(age,.65,.4);
        const settle = d.ramp(age,1.05,.4);
        const u = right-.55*l+(slot(.1)-right+.55*l)*transfer;
        d.label(s,box,String(count),u,row+(bottom-row)*settle);
      }
      if (fly===1) d.label(s,box,'÷',slot(.25),bottom);
      d.label(s,box,time,mid+(slot(.41)-mid)*timeFly,timeY+(bottom-timeY)*timeFly);
      if (fly===1) {
        d.label(s,box,'=',slot(.59),bottom);
        d.plate(s,rate+' Hz',slot(.81),bottom,{color:'blue'});
      }
    }
  });
})();
