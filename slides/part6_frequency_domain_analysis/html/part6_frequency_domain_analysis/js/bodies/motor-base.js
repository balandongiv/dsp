// composition: A side-on finned motor sends its speed to a conversion strip.
Scene.register('motor-base', {
  draw(api,t) {
    const d = DspKit;
    const s = api.surface;
    const {w,h,label:l,ctx:c} = s;
    const rpm = d.Records.K.rpm;
    const narrow = w<22*l;
    const box = {x:0,y:0,w,h};
    const unit = Math.min(w*(narrow ? .077 : .044),h*(narrow ? .089 : .13));
    const x = w*(narrow ? .39 : .24);
    const y = h*(narrow ? .39 : .53);
    const u = narrow ? w/2 : w*.76;
    const v = narrow ? h*.87 : h*.55;
    const width = narrow ? w-2*l : w*.45;
    const rect = (a,b,m,n,fill) => {
      c.beginPath();
      c.roundRect(x+a*unit,y+b*unit,m*unit,n*unit,.13*unit);
      c.fillStyle = fill;
      c.fill();
      c.strokeStyle = s.line;
      c.lineWidth = .07*l;
      c.stroke();
    };
    for (const foot of [-3.8,.6]) {
      rect(foot,1.4,1.25,1.25,s.deep);
      rect(foot-.45,2.45,2.15,.38,s.pale);
      rect(foot+.4,2.34,.45,.18,s.mid);
    }
    rect(-4.6,-1.75,1.1,3.5,s.pale);
    rect(-3.9,-2.1,5.9,4.2,s.pale);
    rect(-3.6,-3.15,2.25,1.05,s.card);
    rect(-3.8,-3.35,2.65,.28,s.pale);
    rect(-3.28,-2.85,.23,.23,s.deep);
    rect(-1.95,-2.85,.23,.23,s.deep);
    for (let i=0; i<8; i++) {
      rect(-3.65,-1.83+i*.49,4.65,.22,i%2 ? s.card : s.mid);
    }
    rect(1.15,-2.22,.94,4.44,s.card);
    rect(2.09,-.68,1.9,1.36,s.pale);
    rect(2.38,-.83,.35,1.66,s.mid);
    const shaft = x+4*unit;
    const r = unit*1.36;
    d.shaft(s,{x:shaft-r,y:y-r,w:2*r,h:2*r},t*2*Math.PI);
    d.label(s,box,'Motor shaft',shaft,y-r-l);
    d.label(s,box,'Slowed playback',x,y+2.83*unit+l);
    d.card(s,{x:u-width/2,y:v-l,w:width,h:2*l});
    const slot = f => u+width*(f-.5);
    const second = api.stage>=2;
    const p = second ? 1 : d.ramp(api.since,1,.9);
    const q = second ? d.ramp(api.since,0,.8) : 0;
    const result = second ? d.ramp(api.since,1,1) : 0;
    const top = narrow ? l : h*.14;
    const origin = narrow ? w-2.6*l : x;
    const turns = rpm.toLocaleString('en-US');
    d.label(s,box,turns,origin+(slot(.17)-origin)*p,top+(v-top)*p,{color:'blue'});
    if (!second) return;
    d.label(s,box,'÷',slot(.35),v);
    d.label(s,box,'60',slot(.48),v+1.6*l*(1-q));
    if (q<1) return;
    d.label(s,box,'=',slot(.61),v);
    const hz = rpm/60+' Hz';
    d.label(s,box,hz,slot(.81),v,{color:'orange'});
    if (result>0) {
      const tag = narrow ? w-2.6*l : shaft;
      const base = narrow ? y+2.2*unit : y+r+1.4*l;
      d.plate(s,hz,slot(.81)+(tag-slot(.81))*result,v+(base-v)*result,{color:'orange'});
    }
  },
});
