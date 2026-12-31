// composition: A moving pen stretches two coordinate guides across a full-width recording.
(() => {
  const d = DspKit;
  const a = d.Records.A;
  const spectrum = d.amplitude(a.samples, a.fs);
  const rates = Array.from(spectrum.freqs).filter((f, i) => spectrum.values[i] > .5);
  const wave = a.parts[0];
  const duration = rates[0]*a.seconds;
  const axes = {
    x:[0,a.seconds,4,'Time (s)'],
    y:[-2,2,2,'Reading (units)']
  };
  Scene.register('read-time', {
    draw(api,t) {
      const s = api.surface;
      const {w,h,label:l,ctx:c} = s;
      const box = {x:l*.5,y:2.5*l,w:w-l,h:h-3*l};
      d.card(s,box);
      const chart = d.axes(s,box,axes);
      const {X,Y} = chart;
      const p = d.loop(t,duration)/rates[0];
      const x = X(p);
      const y = Y(wave(p));
      if (t >= duration || api.stage > 1) {
        d.trace(s,chart,wave,a.seconds,{alpha:.32,tip:false});
      }
      d.trace(s,chart,wave,p,{width:l*.14});
      c.save();
      c.strokeStyle = s.ink;
      c.lineWidth = l*.07;
      c.setLineDash(d.DASH);
      c.beginPath();
      c.moveTo(x,Y(-2));
      c.lineTo(x,y);
      if (api.stage === 3) c.lineTo(X(0),y);
      c.stroke();
      c.restore();
      const top = {x:0,y:0,w,h:2.5*l};
      if (api.stage < 3) {
        d.label(s,top,'Slowed playback',w/2,l);
      } else {
        d.label(s,top,'Slowed playback',l,l,{align:'left'});
        d.label(s,top,p.toFixed(2)+' s',w*.63,l,{color:'blue'});
        d.label(s,top,wave(p).toFixed(2),w-l,l,{align:'right',color:'blue'});
      }
      if (api.stage >= 2) {
        const end = api.stage === 2 && api.since < duration ? X(api.since/rates[0]) : X(a.seconds);
        d.bracket(s,top,X(0),end,2.1*l);
      }
    }
  });
})();
