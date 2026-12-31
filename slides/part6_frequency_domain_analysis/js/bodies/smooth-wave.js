// composition: A turning bead projects its height onto a synchronized recording beside the wheel.
(() => {
  const d = DspKit;
  const a = d.Records.A;
  const spectrum = d.amplitude(a.samples, a.fs);
  const rates = Array.from(spectrum.freqs).filter((f, i) => spectrum.values[i] > .5);
  const wave = a.parts[0];
  const rate = rates[0];
  const axes = {
    x:[0,a.seconds,[0,.5,1],'Time (s)'],
    y:[-2,2,2,'Reading (units)']
  };
  Scene.register('smooth-wave', {
    draw(api,t) {
      const s = api.surface;
      const {w,h,label:l,ctx:c} = s;
      const width = Math.min(w*.31,h*.48);
      const height = Math.min(h-2.5*l,width*.84+3*l);
      const box = {x:width,y:(h-height)/2,w:w-width-l*.5,h:height};
      const chart = d.axes(s,box,axes);
      const {X,Y} = chart;
      const p = d.loop(t,rate*a.seconds)/rate;
      const x = width*.5;
      const y = Y(0);
      const radius = Y(0)-Y(2);
      const angle = 2*Math.PI*rate*p;
      const bx = x+radius*Math.sin(angle);
      const by = y-radius*Math.cos(angle);
      const top = {x:0,y:0,w,h:2*l};
      d.label(s,top,'Slowed playback',w/2,l);
      c.save();
      c.strokeStyle = s.line;
      c.lineWidth = l*.08;
      c.fillStyle = s.card;
      c.beginPath();
      c.arc(x,y,radius,0,2*Math.PI);
      c.fill();
      c.stroke();
      c.beginPath();
      c.moveTo(x,y);
      c.lineTo(bx,by);
      c.stroke();
      c.strokeStyle = s.ink;
      c.setLineDash(d.DASH);
      c.beginPath();
      c.moveTo(x-radius,y);
      c.lineTo(X(a.seconds),y);
      c.moveTo(bx,by);
      c.lineTo(X(p),Y(wave(p)));
      c.stroke();
      c.restore();
      c.fillStyle = s.blue;
      c.beginPath();
      c.arc(bx,by,l*.37,0,2*Math.PI);
      c.fill();
      c.fillStyle = s.deep;
      c.beginPath();
      c.arc(x,y,l*.18,0,2*Math.PI);
      c.fill();
      if (t >= rate*a.seconds || api.stage > 1) {
        d.trace(s,chart,wave,a.seconds,{tip:false,alpha:.32,resolution:.5});
      }
      d.trace(s,chart,wave,p,{width:l*.14,resolution:.5});
      if (api.stage >= 2) {
        const count = Math.floor(p*rate);
        const row = y+radius+l;
        for (let i=0; i<rate*a.seconds; i++) {
          const cx = x+(i-1)*l;
          c.fillStyle = i < count ? s.blue : s.edge;
          c.beginPath();
          c.arc(cx,row,l*.28,0,2*Math.PI);
          c.fill();
        }
      }
      if (api.stage === 3) {
        c.fillStyle = s.blue;
        c.fillRect(X(0)-l*.2,Y(wave(p))-l*.22,l*.4,l*.44);
      }
    }
  });
})();
