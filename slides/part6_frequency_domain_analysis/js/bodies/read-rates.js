// composition: A crest counter carries its rate from a waveform to a growing stem.
(() => {
  const d = DspKit;
  const a = d.Records.A;
  const spectrum = d.amplitude(a.samples, a.fs);
  const rates = Array.from(spectrum.freqs).filter((f, i) => spectrum.values[i] > .5);
  const rate = rates[0];
  const size = spectrum.values[spectrum.freqs.indexOf(rate)];
  const axes = {
    x:[0,10,[0,rate,6,10],'Frequency (Hz)'],
    y:[0,2,2,'Size (units)']
  };
  Scene.register('read-rates', {
    draw(api,t) {
      const s = api.surface;
      const {w,h,label:l,ctx:c} = s;
      const wide = w > h*1.6;
      const width = wide ? w*.42 : w;
      const height = wide ? h : h*.4;
      const box = {x:wide ? width : 0,y:wide ? 0 : height,w:wide ? w-width : w,h:wide ? h : h-height};
      const chart = d.axes(s,box,axes);
      const row = {x:l,y:2.4*l,w:width-2*l,h:height-4.5*l};
      const X = v => row.x+row.w*v/a.seconds;
      const Y = v => row.y+row.h*(.5-v/5);
      const inset = {X,Y,plot:row,x0:0,x1:a.seconds};
      const p = d.loop(t,rate*a.seconds)/rate;
      const age = api.stage === 1 ? t : 5;
      d.card(s,row);
      d.label(s,{x:0,y:0,w:width,h:height},'Slowed playback',width/2,l);
      c.fillStyle = s.grid;
      c.fillRect(X(0),Y(0),row.w,1);
      if (age >= rate*a.seconds) d.trace(s,inset,a.parts[0],a.seconds,{tip:false,alpha:.35});
      d.trace(s,inset,a.parts[0],p,{width:l*.14,resolution:.5});
      for (let i=1; i<=rate*a.seconds; i++) {
        if (i > age) break;
        c.fillStyle = s.blue;
        c.fillRect(X(i/rate)-l*.13,row.y-l*.42,l*.26,l*.26);
      }
      const count = Math.floor(p*rate);
      const y = height-1.1*l;
      const x = width*.25;
      d.label(s,{x:0,y:0,w:width,h:height},String(count),x,y);
      const q = d.ramp(age,rate*a.seconds,1);
      const target = chart.X(rate);
      const base = chart.Y(0);
      if (age >= rate*a.seconds) {
        const start = width*.73;
        const tagY = base-l*.45;
        if (q < 1) {
          d.plate(s,rate+' Hz',start+(target-start)*q,y+(tagY-y)*q,{color:'blue'});
        } else {
          c.fillStyle = s.blue;
          c.fillRect(target-l*.45,base-l*.16,l*.9,l*.16);
        }
      }
      if (api.stage === 2) {
        const growth = d.ramp(api.since,0,1.4);
        d.stems(s,chart,[{x:rate,y:size}],{growth});
        const tip = chart.Y(size*growth);
        c.fillStyle = s.blue;
        c.beginPath();
        c.arc(target,tip,l*.25,0,Math.PI*2);
        c.fill();
      }
    }
  });
})();
