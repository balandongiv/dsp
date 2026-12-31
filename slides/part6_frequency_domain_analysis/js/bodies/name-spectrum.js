// composition: Two travelling strips drop patterned swatches onto a shared frequency scale.
(() => {
  const d = DspKit;
  const a = d.Records.A;
  const spectrum = d.amplitude(a.samples, a.fs);
  const rates = Array.from(spectrum.freqs).filter((f, i) => spectrum.values[i] > .5);
  const lines = rates.map((x,i) => ({
    x,
    y:spectrum.values[spectrum.freqs.indexOf(x)],
    color:i ? 'orange' : 'blue',
    dash:i ? d.DASH : undefined
  }));
  const axes = {
    x:[0,10,[0,...rates,10],'Frequency (Hz)'],
    y:[0,2,2,'Size (units)']
  };
  Scene.register('name-spectrum', {
    draw(api,t) {
      const s = api.surface;
      const {w,h,label:l,ctx:c} = s;
      const height = h*.35;
      const box = {x:l*.5,y:height,w:w-l,h:h-height-l*.5};
      d.card(s,box);
      const chart = d.axes(s,box,axes);
      const p = d.loop(t,1)*a.seconds;
      const age = api.stage === 1 ? t : 2;
      const q = d.ramp(age,1,.8);
      const growth = api.stage === 2 ? d.ramp(api.since,0,1.2) : 0;
      for (const [i,line] of lines.entries()) {
        const row = {x:l,y:height*(i*.5+.06),w:w-2*l,h:height*.39};
        const X = v => row.x+row.w*v/a.seconds;
        const Y = v => row.y+row.h*(.5-v/5);
        const strip = {X,Y,plot:row,x0:0,x1:a.seconds};
        d.card(s,row);
        c.fillStyle = s.grid;
        c.fillRect(row.x,Y(0),row.w,1);
        const style = {color:line.color,dash:line.dash,width:l*.12,resolution:.4};
        if (age >= 1) d.trace(s,strip,a.parts[i],a.seconds,{...style,alpha:.32,tip:false});
        d.trace(s,strip,a.parts[i],p,style);
        if (age < 1) continue;
        const target = chart.X(line.x);
        const x = X(a.seconds)+(target-X(a.seconds))*q;
        const y = Y(0)+(chart.Y(0)-Y(0))*q;
        c.fillStyle = s[line.color];
        c.fillRect(x-l*.47,y-l*.14,l*.94,l*.28);
        if (i) {
          c.fillStyle = s.card;
          c.fillRect(x-l*.08,y-l*.14,l*.16,l*.28);
        }
      }
      if (api.stage === 2) {
        d.stems(s,chart,lines,{growth});
        for (const line of lines) {
          const x = chart.X(line.x);
          const y = chart.Y(line.y*growth);
          c.fillStyle = s[line.color];
          c.beginPath();
          c.arc(x,y,l*.23,0,Math.PI*2);
          c.fill();
          if (growth === 1) {
            d.plate(s,String(Math.round(line.y)),x+1.3*l,y+l*.65,{color:line.color});
          }
        }
      }
    }
  });
})();
