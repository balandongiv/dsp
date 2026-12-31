// composition: A turning hand opens successive gaps above a longer comparison span.
(() => {
  const d = DspKit;
  const a = d.Records.A;
  const spectrum = d.amplitude(a.samples,a.fs);
  const rates = Array.from(spectrum.freqs).filter((f,i) => spectrum.values[i] > .5);
  const n = rates[1]*a.seconds;
  const blue = rates[0]*a.seconds;
  Scene.register('seconds-per-cycle', {
    draw(api,t) {
      const s = api.surface;
      const {w,h,label:l,ctx:c} = s;
      const box = {x:0,y:0,w,h};
      const left = 1.5*l;
      const X = p => left+(w-2*left)*p;
      const label = (v,x,y) => d.label(s,box,v,x,y);
      const p = d.loop(t,2)/2;
      const fixed = api.stage>1 || t>=2;
      const row = h*.32;
      const rail = h*.43;
      const gap = h*.55;
      const bottom = h*.89;
      const r = Math.min(h*.118,2*l);
      const cx = w*.25;
      const cy = h*.16;
      const angle = p*n*2*Math.PI;
      label('Orange clock',w*.61,cy);
      c.beginPath();
      c.arc(cx,cy,r,0,2*Math.PI);
      c.fillStyle = s.card;
      c.fill();
      c.strokeStyle = s.line;
      c.lineWidth = .08*l;
      c.stroke();
      c.beginPath();
      c.moveTo(cx,cy);
      c.lineTo(cx+r*.85*Math.sin(angle),cy-r*.85*Math.cos(angle));
      c.strokeStyle = s.orange;
      c.lineWidth = .18*l;
      c.stroke();
      c.fillStyle = s.deep;
      c.fillRect(cx-.12*l,cy-.12*l,.24*l,.24*l);
      c.fillRect(left,rail,X(1)-left,.08*l);
      for (let i=0; i<=n; i++) {
        const x = X(i/n);
        c.fillStyle = s.ink;
        c.fillRect(x-.04*l,rail-.22*l,.08*l,.44*l);
        if (fixed || i<=n*p) {
          c.fillStyle = s.orange;
          c.fillRect(x-.25*l,row-.25*l,.5*l,.5*l);
        }
      }
      label('0',left,gap);
      if (api.stage===1 || api.since>.7) label(a.seconds+' s',X(1),gap);
      const index = Math.floor(p*n);
      const bracket = (from,to,y,color) => {
        c.strokeStyle = color;
        c.lineWidth = .13*l;
        c.beginPath();
        c.moveTo(from,y-.32*l);
        c.lineTo(from,y);
        c.lineTo(to,y);
        c.lineTo(to,y-.32*l);
        c.stroke();
      };
      const start = X(index/n);
      const end = X((index+1)/n);
      bracket(start,fixed ? end : X(p),gap,s.orange);
      if (api.stage===1) {
        label(String(fixed ? n : index),w/2,bottom);
        return;
      }
      const age = api.stage===3 ? 20 : api.since;
      const fly = d.ramp(age,0,.7);
      const q = d.ramp(age,1.2,.6);
      const result = a.seconds/n+' s';
      const target = Math.max(3.5*l,Math.min(w-3.5*l,(start+end)/2));
      if (fly>0) label(a.seconds+' s',X(1)+(w*.18-X(1))*fly,gap+(bottom-gap)*fly);
      if (age>=1.2) label('÷',w*.33,bottom);
      if (age>=.7) d.flyNumber(s,n,{x:w/2,y:bottom},{x:w*.43,y:bottom},d.ramp(age,.7,.5),box);
      if (age>=1.2) {
        label('=',w*.54,bottom);
        if (q===1) label(result,w*.76,bottom);
        d.plate(s,result,w*.76+(target-w*.76)*q,bottom+(h*.665-bottom)*q,{color:'orange'});
      }
      if (api.stage===3) {
        const k = Math.floor(p*blue);
        bracket(X(k/blue),X((k+1)/blue),h*.78,s.blue);
      }
    }
  });
})();
