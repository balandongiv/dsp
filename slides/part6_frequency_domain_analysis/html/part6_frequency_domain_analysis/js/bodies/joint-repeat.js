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
      const left = 6.8*l;
      const right = w-1.3*l;
      const X = u => left+(right-left)*u/a.seconds;
      const p = d.loop(t,4)/4;
      const done = api.stage>1 || t>=4;
      const height = (h-4.6*l)/2;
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
      d.card(s,{x:.2*l,y: