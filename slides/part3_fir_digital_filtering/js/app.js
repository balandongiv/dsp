const dspStage=document.getElementById('stage');
dspStage.classList.add('dsp_lesson');
dspStage.innerHTML='<div class="dsp_lesson__topics">'+SLIDE_HTML.join('')+'</div>';

  // ==================== NAVIGATION & JUMP MENU ====================
  const slides = document.querySelectorAll('.dsp_lesson__topic');
  const totalSlides = slides.length;
  const topicPosition = key => Array.from(slides).findIndex(slide => slide.dataset.topic === key) + 1;
  document.querySelectorAll('[data-reference]').forEach(ref => {
    ref.textContent = topicPosition(ref.dataset.reference);
  });
  let currentSlide = 0;

  const slideTitles = [
    "Welcome & 6-Part Roadmap",
    "Why Learn FIR? (Daily Life)",
    "Symbol Decoder: x[n] & x[n-k]",
    "Symbol Decoder: bk=1/N & Σ",
    "Difference Equation in Action",
    "Impulse Response h[n]",
    "Meet z⁻¹ (Waiting Room)",
    "Direct Form: 3 Lego Blocks",
    "Direct Form Live + Signal",
    "Part 1 Recap",
    "What Is BIBO Stability?",
    "Why FIR Is Inherently Stable",
    "System Function H(z)",
    "Poles (Z-Plane Stability)",
    "Zeros (Noise Muters)",
    "Part 2 Checkpoint",
    "Why Linear Phase Matters",
    "Constant Group Delay M/2",
    "Mirror Symmetry h[n]=h[M-n]",
    "How Symmetry Gives Linear Phase",
    "Bonus: Half the Multipliers",
    "Anti-Symmetry h[n]=-h[M-n]",
    "What Is a Magnitude Constraint?",
    "The 4 Types & Their Purpose",
    "Type I (All-Purpose Filter)",
    "Type II (LPF/BPF, Zero at π)",
    "Type III (Diff/Hilbert, 0 & π)",
    "Type IV (Diff/HPF, Zero at 0)",
    "Live 4-Type Comparator",
    "Part 4 Cheat Sheet",
    "Ideal Brick-Wall Lowpass",
    "Chopping & Gibbs Ripples",
    "Smooth Windows (Hann/Hamm/Black)",
    "Trade-Off: Transition vs. Stopband",
    "Worked Example (M=4, L=5)",
    "Windowing Cheat Sheet",
    "FIR vs. IIR Showdown",
    "Engineering Decision Lab",
    "Complete 5-Outcome Summary",
    "Final 6-Question Mastery Quiz"
  ];

  const jumpSel = document.getElementById('jumpSel');
  slideTitles.forEach((t, i) => {
    const opt = document.createElement('option');
    opt.value = i; opt.textContent = t;
    jumpSel.appendChild(opt);
  });

  function goToSlide(idx) { if(idx>=0 && idx<totalSlides) window.SeamlessDeck.go(idx+1); }
  function activateSource(idx) {
    if (idx < 0 || idx >= totalSlides) return;
    slides[currentSlide].classList.remove('dsp_lesson__topic--active');
    currentSlide = idx;
    slides[currentSlide].classList.add('dsp_lesson__topic--active');
    document.getElementById('slideCounter').textContent = `${currentSlide + 1} / ${totalSlides}`;
    document.getElementById('progressFill').style.width = `${((currentSlide + 1) / totalSlides) * 100}%`;
    jumpSel.value = currentSlide;
    setTimeout(redrawCurrent, 25);
  }
  function nextSlide() { goToSlide(currentSlide + 1); }
  function prevSlide() { goToSlide(currentSlide - 1); }

  document.addEventListener('keydown', e => {


  });

  function changeVal(id, delta, cb) {
    const el = document.getElementById(id);
    const mn = parseFloat(el.min), mx = parseFloat(el.max), cur = parseFloat(el.value);
    const nxt = Math.round(Math.max(mn, Math.min(mx, cur + delta)) * 100) / 100;
    if (nxt !== cur) { el.value = nxt; cb(); }
  }

  function setupCanvas(canvas) {
    if (!canvas) return null;
    const dpr = window.devicePixelRatio || 1;
    const rect = canvas.getBoundingClientRect();
    if (rect.width === 0 || rect.height === 0) return null;
    canvas.width = rect.width * dpr;
    canvas.height = rect.height * dpr;
    const ctx = canvas.getContext('2d');
    ctx.scale(dpr, dpr);
    return { ctx, w: rect.width, h: rect.height };
  }
  // ==================== REAL-LIFE DENOISING ====================
  let p2Phase = 0;
  function updateP2() {
    const N = parseInt(document.getElementById('p2N').value, 10);
    document.getElementById('p2Badge').textContent = `N = ${N}`;
    document.getElementById('p2EqMain').innerHTML = N === 1 ? `Clean Reading = Raw Shaky Sensor (Filter OFF)` : `Clean Reading = Average of Last <strong>${N}</strong> Sensor Readings`;
    document.getElementById('p2EqSub').innerHTML = N === 1 ? `Click + to watch jagged wrist noise vanish!` : `Each sample gets an equal 1/${N} (${(100/N).toFixed(0)}%) weight.`;
    const msgs = ['','<strong>N = 1:</strong> Filter OFF—green wave shakes wildly.','<strong>N = 2:</strong> Light cleanup—fast jitters shrink.','<strong>N = 3:</strong> Much cleaner—true wave emerges.','<strong>N = 4:</strong> Very smooth—most static gone.','<strong>N = 5:</strong> Ultra-clean smartwatch display!','<strong>N = 6:</strong> Super smooth, with a slight time lag.'];
    document.getElementById('p2LifeEffect').innerHTML = msgs[N];
    drawP2();
  }
  function drawP2() {
    const res = setupCanvas(document.getElementById('canvasP2')); if (!res) return;
    const { ctx, w, h } = res; const N = parseInt(document.getElementById('p2N').value, 10);
    ctx.clearRect(0,0,w,h);
    const pts = 70, raw = [];
    for (let i=0;i<pts;i++){ const t=(i+p2Phase)*0.18; raw.push(Math.sin(t)*0.7 + 0.32*Math.sin(t*7.3) + 0.18*Math.cos(t*13.1)); }
    const filt = raw.map((_,i)=>{ let s=0; for(let k=0;k<N;k++) s+=raw[Math.max(0,i-k)]; return s/N; });
    const midY=h*0.54, amp=h*0.34, padX=18, sx=(w-padX*2)/(pts-1);
    ctx.fillStyle='#415975'; ctx.font='bold 11px sans-serif'; ctx.fillText('Blue (faded) = Raw Noisy Sensor  |  Green (bold) = FIR Filtered Output', 14, 18);
    ctx.strokeStyle='#b6cbe1'; ctx.beginPath(); ctx.moveTo(padX,midY); ctx.lineTo(w-padX,midY); ctx.stroke();
    ctx.strokeStyle='rgba(56,189,248,0.42)'; ctx.lineWidth=1.8; ctx.beginPath();
    raw.forEach((v,i)=>{ const x=padX+i*sx,y=midY-v*amp; i===0?ctx.moveTo(x,y):ctx.lineTo(x,y); }); ctx.stroke();
    ctx.strokeStyle='#00694e'; ctx.lineWidth=3; ctx.beginPath();
    filt.forEach((v,i)=>{ const x=padX+i*sx,y=midY-v*amp; i===0?ctx.moveTo(x,y):ctx.lineTo(x,y); }); ctx.stroke();
    document.getElementById('p2Caption').innerHTML = `<span>Filter Length N = ${N}</span><span>Noise Reduction: ${N===1?'0%':Math.round((1-1/Math.sqrt(N))*100)+'% smoother'}</span>`;
  }

  // ==================== CONVEYOR BELT ====================
  let p3Playing=true, p3Tick=5, p3Last=0;
  const p3Stream=[2,4,6,8,5,9,3,7,4,6,8,2,5,9,4,7];
  function toggleP3(){ p3Playing=!p3Playing; document.getElementById('p3PlayBtn').textContent=p3Playing?'Pause':'Play'; }
  function updateP3(){
    const N=parseInt(document.getElementById('p3N').value,10);
    document.getElementById('p3Badge').textContent=`N = ${N}`;
    const list=Array.from({length:N},(_,k)=>k===0?'x[n]':`x[n&minus;${k}]`);
    document.getElementById('p3EqMain').innerHTML=`Remembered Cups: ${list.join(' , ')}`;
    document.getElementById('p3EqSub').innerHTML=N===1?'Only NOW (0 past cups).':`NOW (x[n]) + ${N-1} past cup${N>2?'s':''}.`;
    document.getElementById('p3DynWindow').innerHTML=`<strong>Right now (N = ${N}):</strong> Memory window holds <span class="dsp_lesson__parameter">${list.join(', ')}</span>.`;
    document.getElementById('p3DynEffect').innerHTML=N===1?'<strong>Memory:</strong> Zero memory.':'<strong>Memory:</strong> Remembers <strong>'+(N-1)+' tick'+(N>2?'s':'')+'</strong> into the past.';
    drawP3();
  }
  function drawP3(){
    const res=setupCanvas(document.getElementById('canvasP3')); if(!res)return;
    const {ctx,w,h}=res, N=parseInt(document.getElementById('p3N').value,10);
    ctx.clearRect(0,0,w,h);
    const beltY=h*0.62; ctx.fillStyle='#f5f9fe'; ctx.strokeStyle='#7994ae'; ctx.lineWidth=2;
    ctx.fillRect(16,beltY,w-32,16); ctx.strokeRect(16,beltY,w-32,16);
    const slots=7, m=56, gap=(w-m*2)/(slots-1), nowI=5;
    const bL=m+(nowI-(N-1))*gap-30, bR=m+nowI*gap+30;
    ctx.fillStyle='rgba(251,191,36,0.14)'; ctx.strokeStyle='#894800'; ctx.fillRect(bL,24,bR-bL,beltY-18); ctx.strokeRect(bL,24,bR-bL,beltY-18);
    ctx.fillStyle='#894800'; ctx.font='bold 11px sans-serif'; ctx.fillText(`Memory (N=${N})`, bL+6, 39);
    let act=[];
    for(let s=0;s<slots;s++){
      const k=nowI-s, cx=m+s*gap, val=p3Stream[(p3Tick-k+p3Stream.length*10)%p3Stream.length], inW=k>=0&&k<N;
      if(inW) act.push({k,val});
      ctx.fillStyle=inW?'#ffffff':'#e9f3ff'; ctx.strokeStyle=k===0?'#00694e':(inW?'#894800':'#b6cbe1'); ctx.lineWidth=inW?2.4:1.4;
      ctx.fillRect(cx-21,beltY-48,42,44); ctx.strokeRect(cx-21,beltY-48,42,44);
      ctx.fillStyle=inW?'#12304f':'#516781'; ctx.font='bold 16px monospace'; ctx.fillText(val,cx-5,beltY-20);
      ctx.fillStyle=k===0?'#00694e':(inW?'#894800':'#516781'); ctx.font='bold 10.5px monospace';
      ctx.fillText(k===0?'x[n]':(k>0?`x[n-${k}]`:'next'),cx-16,beltY+32);
    }
    act.sort((a,b)=>a.k-b.k);
    document.getElementById('p3Caption').innerHTML=`<span>Tick n=${p3Tick}</span><span>Active: ${act.map(o=>(o.k===0?'x[n]':'x[n-'+o.k+']')+'='+o.val).join(', ')}</span>`;
  }

  // ==================== bk & SIGMA ====================
  let p4Pour=0;
  function updateP4(){
    const N=parseInt(document.getElementById('p4N').value,10), pct=(100/N).toFixed(0);
    document.getElementById('p4Badge').textContent=`N = ${N}`;
    const terms=Array.from({length:N},(_,k)=>{ const t=k===0?'x[n]':`x[n&minus;${k}]`; return N===1?t:`<span class="equation__fraction"><span class="equation__numerator">1</span><span class="equation__denominator">${N}</span></span>${t}`; });
    document.getElementById('p4EqMain').innerHTML=`y[n] = &Sigma;<sub>k=0</sub><sup>${N-1}</sup> b<sub>k</sub>x[n&minus;k] = ${terms.join(' + ')}`;
    document.getElementById('p4EqSub').innerHTML=`Equal share: b<sub>k</sub> = 1/${N} (${pct}% each) &rArr; Total = 100%`;
    document.getElementById('p4DynWeights').innerHTML=`<strong>Right now (N = ${N}):</strong> Each cup gets <span class="dsp_lesson__parameter">b<sub>k</sub> = 1/${N} (${pct}%)</span>.`;
    document.getElementById('p4DynEffect').innerHTML=`<strong>Fair Average:</strong> ${N} shares of 1/${N} always sum to <strong>1.0</strong>.`;
    drawP4();
  }
  function drawP4(){
    const res=setupCanvas(document.getElementById('canvasP4')); if(!res)return;
    const {ctx,w,h}=res, N=parseInt(document.getElementById('p4N').value,10);
    ctx.clearRect(0,0,w,h);
    const cupY=26, cupH=40, bowlY=h-52, bowlX=w/2, gap=Math.min(108,(w-90)/Math.max(1,N)), startX=w/2-((N-1)*gap)/2;
    for(let k=0;k<N;k++){
      const cx=startX+k*gap;
      ctx.strokeStyle='rgba(251,191,36,0.45)'; ctx.lineWidth=Math.max(2,9/N);
      ctx.beginPath(); ctx.moveTo(cx,cupY+cupH); ctx.quadraticCurveTo(cx,(cupY+cupH+bowlY)/2,bowlX,bowlY); ctx.stroke();
      const t=(p4Pour+k*0.17)%1, dx=(1-t)*(1-t)*cx+2*(1-t)*t*cx+t*t*bowlX, dy=(1-t)*(1-t)*(cupY+cupH)+2*(1-t)*t*((cupY+cupH+bowlY)/2)+t*t*bowlY;
      ctx.fillStyle='#894800'; ctx.beginPath(); ctx.arc(dx,dy,4,0,Math.PI*2); ctx.fill();
      ctx.fillStyle='#f5f9fe'; ctx.strokeStyle='#155ea5'; ctx.lineWidth=2; ctx.fillRect(cx-29,cupY,58,cupH); ctx.strokeRect(cx-29,cupY,58,cupH);
      const fh=(cupH-4)/N; ctx.fillStyle='rgba(251,191,36,0.35)'; ctx.fillRect(cx-27,cupY+cupH-2-fh,54,fh);
      ctx.fillStyle='#12304f'; ctx.font='bold 11px monospace'; ctx.fillText(k===0?'x[n]':`x[n-${k}]`,cx-20,cupY+16);
      ctx.fillStyle='#894800'; ctx.fillText(N===1?'× 1':`× 1/${N}`,cx-16,cupY+32);
    }
    ctx.fillStyle='#d6f5ed'; ctx.strokeStyle='#00694e'; ctx.lineWidth=2.5;
    ctx.beginPath(); ctx.arc(bowlX,bowlY,38,0,Math.PI,false); ctx.closePath(); ctx.fill(); ctx.stroke();
    ctx.fillStyle='#00694e'; ctx.font='bold 14px sans-serif'; ctx.fillText('Σ = y[n]',bowlX-29,bowlY+22);
    document.getElementById('p4Caption').innerHTML=`<span>Each share = 1/${N} (${(100/N).toFixed(0)}%)</span><span>Total = ${N}/${N} = 1.00</span>`;
  }

  // ==================== DIFFERENCE EQUATION ====================
  let p5Playing=true, p5CurN=6, p5Last=0;
  const p5Len=18, p5In=Array.from({length:p5Len},(_,n)=>(n>=4&&n<=10)?1:0);
  function toggleP5(){ p5Playing=!p5Playing; document.getElementById('p5PlayBtn').textContent=p5Playing?'Pause':'Play'; }
  function stepP5(){ p5Playing=false; document.getElementById('p5PlayBtn').textContent='Play'; p5CurN=(p5CurN+1)%p5Len; drawP5(); }
  function updateP5(){
    const N=parseInt(document.getElementById('p5N').value,10);
    document.getElementById('p5Badge').textContent=`N = ${N}`; document.getElementById('p5EqN').textContent=N;
    const terms=Array.from({length:N},(_,k)=>k===0?'x[n]':`x[n&minus;${k}]`);
    document.getElementById('p5EqMain').innerHTML=N===1?'y[n] = x[n]':`y[n] = <span class="equation__fraction"><span class="equation__numerator">1</span><span class="equation__denominator">${N}</span></span> (${terms.join(' + ')})`;
    document.getElementById('p5EqSub').innerHTML=`Order M = ${N-1} | Averaging ${N} consecutive samples`;
    document.getElementById('p5DynWindow').innerHTML=`<strong>Active Window (N = ${N}):</strong> Yellow box grabs <strong>${N} sample${N>1?'s':''}</strong>: <span class="dsp_lesson__parameter">${terms.join(', ')}</span>.`;
    document.getElementById('p5DynWeights').innerHTML=`<strong>Weight:</strong> b<sub>k</sub> = 1/${N} (${(100/N).toFixed(0)}%).`;
    const eff=['','<strong>Effect (N=1):</strong> Zero smoothing—exact sharp jump.','<strong>Effect (N=2):</strong> Gentle 2-step climb (0.5, 1.0).','<strong>Effect (N=3):</strong> 3-step smooth edge (0.33, 0.67, 1.0).','<strong>Effect (N=4):</strong> Strong 4-step smoothing (0.25/step).','<strong>Effect (N=5):</strong> Heavy 5-step smoothing.','<strong>Effect (N=6):</strong> Maximum 6-step ramp smoothing.'];
    document.getElementById('p5DynEffect').innerHTML=eff[N];
    drawP5();
  }
  function drawP5(){
    const res=setupCanvas(document.getElementById('canvasP5')); if(!res)return;
    const {ctx,w,h}=res, N=parseInt(document.getElementById('p5N').value,10);
    const y=p5In.map((_,n)=>{ let s=0; for(let k=0;k<N;k++) if(n-k>=0) s+=p5In[n-k]; return s/N; });
    ctx.clearRect(0,0,w,h);
    const padL=36, padR=16, sx=(w-padL-padR)/(p5Len-1), yT=h*0.40, yB=h*0.86, amp=h*0.25;
    ctx.fillStyle='#415975'; ctx.font='bold 11px sans-serif'; ctx.fillText(`Input x[n] (Yellow Window = ${N})`,padL,16); ctx.fillText('Output y[n]',padL,h*0.56);
    ctx.strokeStyle='#b6cbe1'; [yT,yB].forEach(ay=>{ ctx.beginPath(); ctx.moveTo(padL-6,ay); ctx.lineTo(w-padR+6,ay); ctx.stroke(); });
    const wx1=padL+Math.max(0,p5CurN-(N-1))*sx-9, wx2=padL+p5CurN*sx+9;
    ctx.fillStyle='rgba(251,191,36,0.16)'; ctx.strokeStyle='#894800'; ctx.fillRect(wx1,22,wx2-wx1,yT-16); ctx.strokeRect(wx1,22,wx2-wx1,yT-16);
    for(let n=0;n<p5Len;n++){
      const px=padL+n*sx, py=yT-p5In[n]*amp, inW=n>=p5CurN-(N-1)&&n<=p5CurN;
      ctx.strokeStyle=inW?'#894800':'#155ea5'; ctx.fillStyle=ctx.strokeStyle; ctx.lineWidth=inW?2.5:1.6;
      ctx.beginPath(); ctx.moveTo(px,yT); ctx.lineTo(px,py); ctx.stroke(); ctx.beginPath(); ctx.arc(px,py,inW?4.5:3,0,Math.PI*2); ctx.fill();
      const py2=yB-y[n]*amp, isC=n===p5CurN;
      ctx.globalAlpha=n<=p5CurN?1:0.25; ctx.strokeStyle=isC?'#894800':'#00694e'; ctx.fillStyle=ctx.strokeStyle; ctx.lineWidth=isC?3:2;
      ctx.beginPath(); ctx.moveTo(px,yB); ctx.lineTo(px,py2); ctx.stroke(); ctx.beginPath(); ctx.arc(px,py2,isC?5:3.2,0,Math.PI*2); ctx.fill();
      ctx.globalAlpha=1; ctx.fillStyle='#516781'; ctx.font='9.5px monospace'; ctx.fillText(n,px-3,h-4);
    }
    const vals=Array.from({length:N},(_,k)=>(p5CurN-k>=0?p5In[p5CurN-k]:0));
    document.getElementById('p5Caption').innerHTML=`<span>n=${p5CurN}</span><span>y[${p5CurN}] = (${vals.join('+')})/${N} = <strong style="color:#894800">${y[p5CurN].toFixed(2)}</strong></span>`;
  }

  // ==================== IMPULSE RESPONSE ====================
  let p6Prog=1, p6Anim=false;
  function fireP6(){ p6Prog=0; p6Anim=true; }
  function updateP6(replay){
    const N=parseInt(document.getElementById('p6N').value,10);
    document.getElementById('p6Badge').textContent=`N = ${N}`; document.getElementById('p6EqN').textContent=N;
    const dt=Array.from({length:N},(_,k)=>k===0?'&delta;[n]':`&delta;[n&minus;${k}]`);
    document.getElementById('p6EqMain').innerHTML=N===1?'h[n] = &delta;[n]':`h[n] = <span class="equation__fraction"><span class="equation__numerator">1</span><span class="equation__denominator">${N}</span></span> (${dt.join(' + ')})`;
    document.getElementById('p6EqSub').innerHTML=`Non-zero for 0 &le; n &le; ${N-1}, then 0 forever.`;
    document.getElementById('p6DynEchoes').innerHTML=`<strong>Right now (N = ${N}):</strong> 1 clap gives <strong>${N} echo${N>1?'es':''}</strong> of height 1/${N}, stopping dead at n = ${N}.`;
    document.getElementById('p6DynEffect').innerHTML=`<strong>BIBO Sum:</strong> &Sigma;|h[n]| = ${N} &times; (1/${N}) = <strong>1.0 &lt; &infin;</strong>.`;
    if(replay) fireP6(); else drawP6();
  }
  function drawP6(){
    const res=setupCanvas(document.getElementById('canvasP6')); if(!res)return;
    const {ctx,w,h}=res, N=parseInt(document.getElementById('p6N').value,10);
    ctx.clearRect(0,0,w,h);
    const axisY=h*0.72, maxH=h*0.44, midX=w*0.28;
    ctx.fillStyle='#415975'; ctx.font='bold 11px sans-serif'; ctx.fillText('Clap δ[n]',14,19); ctx.fillText(`Echo h[n] (N=${N})`,midX+32,19);
    ctx.strokeStyle='#b6cbe1'; ctx.beginPath(); ctx.moveTo(14,axisY); ctx.lineTo(midX-22,axisY); ctx.stroke();
    const dx=14+(midX-36)*0.42;
    ctx.strokeStyle='#155ea5'; ctx.fillStyle='#155ea5'; ctx.lineWidth=3;
    ctx.beginPath(); ctx.moveTo(dx,axisY); ctx.lineTo(dx,axisY-maxH); ctx.stroke(); ctx.beginPath(); ctx.arc(dx,axisY-maxH,5,0,Math.PI*2); ctx.fill();
    const bx=midX-18, by=axisY-36; ctx.fillStyle='#f5f9fe'; ctx.strokeStyle='#155ea5'; ctx.lineWidth=1.8;
    ctx.fillRect(bx,by,42,32); ctx.strokeRect(bx,by,42,32); ctx.fillStyle='#12304f'; ctx.font='bold 11px sans-serif'; ctx.fillText('FIR',bx+11,by+20);
    if(p6Prog<0.35){ ctx.fillStyle='#894800'; ctx.beginPath(); ctx.arc(dx+(bx+42-dx)*(p6Prog/0.35),axisY-20,5,0,Math.PI*2); ctx.fill(); }
    const rS=midX+46, rE=w-18, tot=9, sx=(rE-rS-10)/(tot-1);
    ctx.strokeStyle='#b6cbe1'; ctx.beginPath(); ctx.moveTo(rS-10,axisY); ctx.lineTo(rE,axisY); ctx.stroke();
    ctx.fillStyle='rgba(52,211,153,0.1)'; ctx.strokeStyle='rgba(52,211,153,0.45)'; ctx.fillRect(rS-11,32,(N-1)*sx+22,axisY-26); ctx.strokeRect(rS-11,32,(N-1)*sx+22,axisY-26);
    const rev=p6Prog>=1?tot:Math.floor(((p6Prog-0.25)/0.75)*tot);
    for(let n=0;n<tot;n++){
      const px=rS+n*sx, nz=n<N, py=axisY-(nz?1/N:0)*maxH;
      if(n<=rev){
        ctx.strokeStyle=nz?'#00694e':'#516781'; ctx.fillStyle=ctx.strokeStyle; ctx.lineWidth=nz?2.8:1.4;
        ctx.beginPath(); ctx.moveTo(px,axisY); ctx.lineTo(px,py); ctx.stroke(); ctx.beginPath(); ctx.arc(px,py,nz?4.6:3,0,Math.PI*2); ctx.fill();
        if(nz){ ctx.fillStyle='#12304f'; ctx.font='10px monospace'; ctx.fillText(N===1?'1':`1/${N}`,px-8,py-8); }
      }
      ctx.fillStyle='#415975'; ctx.font='10px monospace'; ctx.fillText(n,px-3,axisY+16);
    }
    document.getElementById('p6Caption').innerHTML=`<span>Finite echoes: ${N}</span><span>Stops dead at n=${N}</span>`;
  }

  // ==================== MEET z^-1 ONLY ====================
  let p7Pos=0;
  function updateP7(){
    const N=parseInt(document.getElementById('p7N').value,10), M=N-1;
    document.getElementById('p7Badge').textContent=`N = ${N}`; document.getElementById('p7EqN').textContent=N;
    document.getElementById('p7EqMain').innerHTML=M===0?'0 Waiting Rooms (Delay = 0)':`${M} Waiting Room${M>1?'s':''} &rArr; <span style="color:#894800">z<sup>&minus;${M}</sup></span> ("Wait ${M} tick${M>1?'s':''}")`;
    document.getElementById('p7EqSub').innerHTML=M===0?'Instant pass-through.':'Output is x[n&minus;'+M+'].';
    document.getElementById('p7DynChain').innerHTML=M===0?'<strong>N = 1:</strong> 0 waiting rooms.':'<strong>N = '+N+':</strong> Chained <strong>'+M+'</strong> z<sup>&minus;1</sup> waiting rooms &rArr; delay = <strong>'+M+' tick'+(M>1?'s':'')+'</strong>.';
    document.getElementById('p7DynEffect').innerHTML='<strong>Takeaway:</strong> z<sup>&minus;k</sup> literally just means "delayed by k ticks".';
    drawP7();
  }
  function drawP7(){
    const res=setupCanvas(document.getElementById('canvasP7')); if(!res)return;
    const {ctx,w,h}=res, M=parseInt(document.getElementById('p7N').value,10)-1;
    ctx.clearRect(0,0,w,h);
    const midY=h*0.52, lX=60, rX=w-64;
    ctx.strokeStyle='#516781'; ctx.lineWidth=3; ctx.beginPath(); ctx.moveTo(lX,midY); ctx.lineTo(rX,midY); ctx.stroke();
    ctx.fillStyle='#155ea5'; ctx.font='bold 12px monospace'; ctx.fillText('x[n]',16,midY+4);
    ctx.fillStyle='#00694e'; ctx.fillText(M===0?'x[n]':`x[n-${M}]`,rX+8,midY+4);
    if(M>0){
      const span=rX-lX-36, step=span/M;
      for(let i=0;i<M;i++){
        const cx=lX+18+step*(i+0.5), bw=Math.min(68,step*0.65);
        ctx.fillStyle='#f5f9fe'; ctx.strokeStyle='#155ea5'; ctx.lineWidth=2.2;
        ctx.fillRect(cx-bw/2,midY-24,bw,48); ctx.strokeRect(cx-bw/2,midY-24,bw,48);
        ctx.fillStyle='#12304f'; ctx.font='bold 15px serif'; ctx.fillText('z⁻¹',cx-11,midY+3);
        ctx.fillStyle='#894800'; ctx.font='bold 10.5px monospace'; ctx.fillText(`-${i+1}s`,cx-10,midY-31);
      }
    }
    ctx.fillStyle='#894800'; ctx.beginPath(); ctx.arc(lX+(rX-lX)*p7Pos,midY,7.5,0,Math.PI*2); ctx.fill();
    document.getElementById('p7Caption').innerHTML=`<span>Waiting rooms: ${M}</span><span>Delay Sticker: ${M===0?'1':'z⁻'+M}</span>`;
  }

  // ==================== DIRECT FORM + LIVE TIME-SERIES ====================
  let p9Playing=true, p9Clock=0, p9Phase=0, p9Raw=[];
  const p9HL=52;
  function p9Sig(n){ const t=n*0.22; return Math.sin(t)*0.68+0.30*Math.sin(t*7.3)+0.17*Math.cos(t*13.1); }
  function initP9(){ p9Raw=[]; for(let i=p9HL-1;i>=0;i--) p9Raw.push(p9Sig(p9Clock-i)); }
  function toggleP9(){ p9Playing=!p9Playing; document.getElementById('p9PlayBtn').textContent=p9Playing?'Pause':'Play'; }
  function stepP9(){ p9Playing=false; document.getElementById('p9PlayBtn').textContent='Play'; advP9(); drawP9(); }
  function advP9(){ p9Clock++; p9Raw.push(p9Sig(p9Clock)); if(p9Raw.length>p9HL) p9Raw.shift(); p9Phase=0; }
  function updateP9(rst){
    const N=parseInt(document.getElementById('p9N').value,10), M=N-1;
    document.getElementById('p9Badge').textContent=`N = ${N}`; document.getElementById('p9EqN').textContent=N;
    const t=Array.from({length:N},(_,k)=>k===0?'b<sub>0</sub>x[n]':`b<sub>${k}</sub>x[n&minus;${k}]`);
    document.getElementById('p9EqMain').innerHTML=`y[n] = ${t.join(' + ')}`;
    document.getElementById('p9EqSub').innerHTML=`Hardware: <strong style="color:#155ea5">${M} Delays</strong> | <strong style="color:#894800">${N} Multipliers</strong> | <strong style="color:#00694e">${M} Adders</strong>`;
    document.getElementById('p9DynParts').innerHTML=`<strong>Blocks (N = ${N}):</strong> ${M} z<sup>&minus;1</sup> boxes, ${N} multipliers, ${M} adders.`;
    document.getElementById('p9DynEffect').innerHTML=M===0?'<strong>Signal (N=1):</strong> Green curve copies every blue jitter.':'<strong>Signal (N='+N+'):</strong> Green output is <strong>'+Math.round((1-1/Math.sqrt(N))*100)+'% smoother</strong>!';
    if(rst||p9Raw.length===0) initP9();
    drawP9();
  }
  function drawP9(){
    const res=setupCanvas(document.getElementById('canvasP9')); if(!res)return;
    const {ctx,w,h}=res, N=parseInt(document.getElementById('p9N').value,10), wt=1/N;
    if(p9Raw.length===0) initP9();
    ctx.clearRect(0,0,w,h);
    const lI=p9Raw.length-1, regs=Array.from({length:N},(_,k)=>p9Raw[Math.max(0,lI-k)]), yNow=regs.reduce((a,v)=>a+v*wt,0);
    const splitY=h*0.58, topY=splitY*0.28, multY=splitY*0.58, sumY=splitY*0.85;
    const lM=82, rM=105, avW=Math.max(110,w-lM-rM), gap=N===1?0:Math.min(118,avW/(N-1));
    const sX=N===1?w*0.46:lM+(avW-gap*(N-1))/2, tapX=Array.from({length:N},(_,i)=>sX+i*gap);

    ctx.fillStyle='#155ea5'; ctx.font='bold 10.5px monospace'; ctx.fillText(`x[n]=${regs[0].toFixed(2)}`,8,topY+4);
    ctx.strokeStyle='#516781'; ctx.lineWidth=2; ctx.beginPath(); ctx.moveTo(sX-22,topY); ctx.lineTo(tapX[N-1],topY); ctx.stroke();
    for(let i=0;i<N-1;i++){
      const mx=(tapX[i]+tapX[i+1])/2, bw=Math.min(34,gap*0.45);
      ctx.fillStyle='#f5f9fe'; ctx.strokeStyle='#155ea5'; ctx.lineWidth=1.8; ctx.fillRect(mx-bw/2,topY-11,bw,22); ctx.strokeRect(mx-bw/2,topY-11,bw,22);
      ctx.fillStyle='#12304f'; ctx.font='bold 11px serif'; ctx.fillText('z⁻¹',mx-9,topY+4);
      ctx.fillStyle='#155ea5'; ctx.beginPath(); ctx.arc(tapX[i]+(tapX[i+1]-tapX[i])*p9Phase,topY,3,0,Math.PI*2); ctx.fill();
    }
    for(let i=0;i<N;i++){
      const tx=tapX[i];
      ctx.fillStyle='#155ea5'; ctx.beginPath(); ctx.arc(tx,topY,3.6,0,Math.PI*2); ctx.fill();
      ctx.fillStyle='#344e69'; ctx.font='9.5px monospace'; ctx.fillText(regs[i].toFixed(2),tx-13,topY-13);
      ctx.strokeStyle='#516781'; ctx.lineWidth=1.8; ctx.beginPath(); ctx.moveTo(tx,topY); ctx.lineTo(tx,sumY); ctx.stroke();
      ctx.fillStyle='#894800'; ctx.beginPath(); ctx.arc(tx,topY+(sumY-topY)*p9Phase,3,0,Math.PI*2); ctx.fill();
      ctx.fillStyle='#ffffff'; ctx.strokeStyle='#894800'; ctx.beginPath(); ctx.arc(tx,multY,13,0,Math.PI*2); ctx.fill(); ctx.stroke();
      ctx.fillStyle='#894800'; ctx.font='bold 9px monospace'; ctx.fillText(N===1?'×1':`×1/${N}`,tx-(N===1?6:10),multY+3);
    }
    ctx.strokeStyle='#00694e'; ctx.lineWidth=2; ctx.beginPath(); ctx.moveTo(tapX[0],sumY); ctx.lineTo(tapX[N-1]+40,sumY); ctx.stroke();
    for(let i=1;i<N;i++){
      const tx=tapX[i]; ctx.fillStyle='#ffffff'; ctx.strokeStyle='#00694e'; ctx.beginPath(); ctx.arc(tx,sumY,9.5,0,Math.PI*2); ctx.fill(); ctx.stroke();
      ctx.fillStyle='#00694e'; ctx.font='bold 12px sans-serif'; ctx.fillText('+',tx-3.8,sumY+4);
    }
    ctx.fillStyle='#00694e'; ctx.font='bold 11px monospace'; ctx.fillText(`y[n]=${yNow.toFixed(2)}`,tapX[N-1]+10,sumY-9);

    ctx.strokeStyle='#b6cbe1'; ctx.setLineDash([4,4]); ctx.beginPath(); ctx.moveTo(10,splitY); ctx.lineTo(w-10,splitY); ctx.stroke(); ctx.setLineDash([]);
    const tsT=splitY+16, tsB=h-8, tsM=(tsT+tsB)/2, tsA=(tsB-tsT)*0.42, pX=16, sx=(w-pX*2)/(p9Raw.length-1);
    ctx.fillStyle='#415975'; ctx.font='bold 10px sans-serif'; ctx.fillText('Blue (faded) = Raw x[n]  |  Green (bold) = Filtered y[n]',12,splitY+12);
    const fH=p9Raw.map((_,idx)=>{ let s=0; for(let k=0;k<N;k++) s+=p9Raw[Math.max(0,idx-k)]; return s/N; });
    ctx.fillStyle='rgba(251,191,36,0.14)'; ctx.fillRect(pX+Math.max(0,lI-(N-1))*sx-2,tsT,(N-1)*sx+5,tsB-tsT);
    ctx.strokeStyle='rgba(56,189,248,0.45)'; ctx.lineWidth=1.5; ctx.beginPath();
    p9Raw.forEach((v,i)=>{ const x=pX+i*sx,y=tsM-v*tsA; i===0?ctx.moveTo(x,y):ctx.lineTo(x,y); }); ctx.stroke();
    ctx.strokeStyle='#00694e'; ctx.lineWidth=2.5; ctx.beginPath();
    fH.forEach((v,i)=>{ const x=pX+i*sx,y=tsM-v*tsA; i===0?ctx.moveTo(x,y):ctx.lineTo(x,y); }); ctx.stroke();
    document.getElementById('p9Caption').innerHTML=`<span>Clock n=${p9Clock} | x[n]=${regs[0].toFixed(2)}</span><span>y[n] = <strong style="color:#00694e">${yNow.toFixed(2)}</strong></span>`;
  }

  // ==================== BIBO SAFE VS EXPLODING ====================
  let p11Mode='fir', p11Step=0, p11Last=0;
  function setP11Mode(m){
    p11Mode=m; p11Step=0;
    document.getElementById('p11BtnFir').className=m==='fir'?'experiment__action experiment__action--primary':'experiment__action';
    document.getElementById('p11BtnIir').className=m==='iir'?'experiment__action experiment__action--risk':'experiment__action';
    updateP11Text(); drawP11();
  }
  function resetP11(){ p11Step=0; drawP11(); }
  function updateP11Text(){
    if(p11Mode==='fir'){
      document.getElementById('p11EqMain').innerHTML=`y[n] = 0.5x[n] + 0.5x[n&minus;1] &nbsp;(No Feedback!)`;
      document.getElementById('p11EqSub').innerHTML=`Bounded Input |x[n]| &le; 1 &rArr; Bounded Output |y[n]| &le; 1 (SAFE!)`;
      document.getElementById('p11StabMsg').innerHTML=`<strong>FIR Mode:</strong> Even forever, the green output stays calmly inside the safe bounds!`;
    } else {
      document.getElementById('p11EqMain').innerHTML=`y[n] = x[n] + <span style="color:#b42332">1.18 &middot; y[n&minus;1]</span> &nbsp;(Unstable Feedback!)`;
      document.getElementById('p11EqSub').innerHTML=`Bounded Input |x[n]| &le; 1 &rArr; Output shoots to &infin; (EXPLODES!)`;
      document.getElementById('p11StabMsg').innerHTML=`<strong>Unstable Mode:</strong> Feeding output back with gain 1.18 makes it blow past the danger ceiling!`;
    }
  }
  function drawP11(){
    const res=setupCanvas(document.getElementById('canvasP11')); if(!res)return;
    const {ctx,w,h}=res; ctx.clearRect(0,0,w,h);
    const N=22, padL=36, padR=18, sx=(w-padL-padR)/(N-1), baseY=h*0.82, maxH=h*0.66;
    const yVals=[];
    for(let n=0;n<N;n++){
      const x=(n>=2&&n<=6)?1.0:0.0;
      if(p11Mode==='fir'){ const xm1=(n-1>=2&&n-1<=6)?1.0:0.0; yVals.push(0.5*x+0.5*xm1); }
      else { const prev=n>0?yVals[n-1]:0; yVals.push(x+1.18*prev); }
    }
    // Safe ceiling line at y = 1.5
    const ceilY=baseY-(1.5/8)*maxH;
    ctx.strokeStyle='rgba(52,211,153,0.4)'; ctx.setLineDash([4,4]); ctx.beginPath(); ctx.moveTo(padL,ceilY); ctx.lineTo(w-padR,ceilY); ctx.stroke(); ctx.setLineDash([]);
    ctx.fillStyle='#415975'; ctx.font='10.5px sans-serif'; ctx.fillText('Safe Bound (|y| ≤ 1.5)',padL+4,ceilY-5);
    ctx.strokeStyle='#b6cbe1'; ctx.beginPath(); ctx.moveTo(padL,baseY); ctx.lineTo(w-padR,baseY); ctx.stroke();
    const showN=Math.min(N,p11Step+1);
    for(let n=0;n<showN;n++){
      const px=padL+n*sx, v=Math.min(8,yVals[n]), py=baseY-(v/8)*maxH;
      const bad=yVals[n]>1.5;
      ctx.strokeStyle=bad?'#b42332':'#00694e'; ctx.fillStyle=ctx.strokeStyle; ctx.lineWidth=2.6;
      ctx.beginPath(); ctx.moveTo(px,baseY); ctx.lineTo(px,py); ctx.stroke();
      ctx.beginPath(); ctx.arc(px,py,4.2,0,Math.PI*2); ctx.fill();
    }
    const cur=yVals[Math.max(0,showN-1)];
    document.getElementById('p11Caption').innerHTML=`<span>Step n=${showN-1}</span><span>Output y[${showN-1}] = ${cur.toFixed(2)} (${cur>1.5?'UNSTABLE / EXPLODING!':'BOUNDED / SAFE'})</span>`;
  }

  // ==================== FINITE-SUM BIBO PROOF ====================
  function updateP12(){
    const N=parseInt(document.getElementById('p12N').value,10), G=parseFloat(document.getElementById('p12G').value);
    document.getElementById('p12Badge').textContent=`N = ${N}`; document.getElementById('p12GVal').textContent=G.toFixed(1);
    const sum=(N*G).toFixed(1);
    document.getElementById('p12EqMain').innerHTML=`&Sigma;<sub>n=0</sub><sup>${N-1}</sup> |h[n]| = ${N} &times; ${G.toFixed(1)} = <strong style="color:#00694e">${sum} &lt; &infin;</strong>`;
    document.getElementById('p12EqSub').innerHTML=`Finite number of taps (${N}) &times; finite height (${G.toFixed(1)}) is ALWAYS finite!`;
    document.getElementById('p12DynProof').innerHTML=`<strong>Current Proof (N=${N}, G=${G.toFixed(1)}):</strong> Adding ${N} bars of height ${G.toFixed(1)} gives <strong>${sum}</strong>—never &infin;!`;
    document.getElementById('p12DynBound').innerHTML=`<strong>Output Guarantee:</strong> If input |x[n]| &le; 1, output |y[n]| can NEVER exceed <strong>${sum}</strong>.`;
    drawP12();
  }
  function drawP12(){
    const res=setupCanvas(document.getElementById('canvasP12')); if(!res)return;
    const {ctx,w,h}=res, N=parseInt(document.getElementById('p12N').value,10), G=parseFloat(document.getElementById('p12G').value);
    ctx.clearRect(0,0,w,h);
    const baseY=h*0.78, maxH=h*0.56, padL=40, padR=30, sx=(w-padL-padR)/7;
    ctx.fillStyle='#415975'; ctx.font='bold 11px sans-serif'; ctx.fillText(`Absolute Impulse Response |h[n]| (Finite Area = ${(N*G).toFixed(1)})`,padL,20);
    ctx.strokeStyle='#b6cbe1'; ctx.beginPath(); ctx.moveTo(padL,baseY); ctx.lineTo(w-padR,baseY); ctx.stroke();
    for(let n=0;n<8;n++){
      const px=padL+n*sx+16, nz=n<N, bh=nz?(G/3.0)*maxH:0;
      ctx.fillStyle=nz?'rgba(52,211,153,0.45)':'#f5f9fe'; ctx.strokeStyle=nz?'#00694e':'#7994ae'; ctx.lineWidth=2;
      if(nz){ ctx.fillRect(px-14,baseY-bh,28,bh); ctx.strokeRect(px-14,baseY-bh,28,bh); ctx.fillStyle='#12304f'; ctx.font='10.5px monospace'; ctx.fillText(G.toFixed(1),px-10,baseY-bh-6); }
      else { ctx.beginPath(); ctx.arc(px,baseY,3.5,0,Math.PI*2); ctx.fill(); }
      ctx.fillStyle='#415975'; ctx.font='10.5px monospace'; ctx.fillText(`n=${n}`,px-10,baseY+16);
    }
    document.getElementById('p12Caption').innerHTML=`<span>Total Area Σ|h[n]| = ${(N*G).toFixed(1)}</span><span>BIBO Status: 100% STABLE</span>`;
  }

  // ==================== H(z) ====================
  let p13Glow=0;
  function updateP13(){
    const N=parseInt(document.getElementById('p13N').value,10);
    document.getElementById('p13Badge').textContent=`N = ${N}`; document.getElementById('p13EqN').textContent=N;
    const zt=Array.from({length:N},(_,k)=>k===0?'1':(k===1?'z<sup>&minus;1</sup>':`z<sup>&minus;${k}</sup>`));
    document.getElementById('p13EqMain').innerHTML=N===1?'H(z) = 1':`H(z) = <span class="equation__fraction"><span class="equation__numerator">1</span><span class="equation__denominator">${N}</span></span> (${zt.join(' + ')})`;
    document.getElementById('p13EqSub').innerHTML=`Clean polynomial with ${N} term${N>1?'s':''}.`;
    document.getElementById('p13DynSwap').innerHTML=`<strong>Right now (N=${N}):</strong> Delay tags are <span class="dsp_lesson__parameter">${zt.join(', ')}</span>.`;
    document.getElementById('p13DynEffect').innerHTML=`<strong>Why Useful:</strong> No feedback means no denominator polynomial—just ${N} simple terms!`;
    drawP13();
  }
  function drawP13(){
    const res=setupCanvas(document.getElementById('canvasP13')); if(!res)return;
    const {ctx,w,h}=res, N=parseInt(document.getElementById('p13N').value,10);
    ctx.clearRect(0,0,w,h);
    const gap=Math.min(122,(w-48)/Math.max(1,N)), sX=w/2-((N-1)*gap)/2, tY=30, bY=h*0.64, bw=Math.min(88,gap-12), act=Math.floor(p13Glow)%N;
    ctx.fillStyle='#415975'; ctx.font='bold 11px sans-serif'; ctx.fillText('Time Term',14,18); ctx.fillText('Z-Domain Term in H(z)',14,h*0.58);
    for(let k=0;k<N;k++){
      const cx=sX+k*gap, lit=k===act;
      ctx.fillStyle=lit?'#dcecfb':'#f5f9fe'; ctx.strokeStyle=lit?'#155ea5':'#7994ae'; ctx.lineWidth=lit?2.2:1.4;
      ctx.fillRect(cx-bw/2,tY,bw,40); ctx.strokeRect(cx-bw/2,tY,bw,40);
      ctx.fillStyle='#12304f'; ctx.font='bold 11.5px monospace'; ctx.fillText(k===0?'x[n]':`x[n-${k}]`,cx-20,tY+24);
      ctx.strokeStyle=lit?'#894800':'#7994ae'; ctx.beginPath(); ctx.moveTo(cx,tY+44); ctx.lineTo(cx,bY-6); ctx.stroke();
      ctx.fillStyle=lit?'#fff3ce':'#f5f9fe'; ctx.strokeStyle=lit?'#894800':'#7994ae'; ctx.fillRect(cx-bw/2,bY,bw,40); ctx.strokeRect(cx-bw/2,bY,bw,40);
      ctx.fillStyle='#894800'; ctx.font='bold 12.5px serif'; const zL=k===0?'1':`z⁻${k}`;
      ctx.fillText(N===1?zL:`(1/${N})${zL}`,cx-(N===1?4:22),bY+24);
    }
    document.getElementById('p13Caption').innerHTML=`<span>Tap k=${act}</span><span>${act===0?'x[n] → 1':'x[n-'+act+'] → z⁻'+act}</span>`;
  }

  // ==================== POLES ONLY ====================
  let p14Pulse=0;
  function updateP14(){
    const N=parseInt(document.getElementById('p14N').value,10), M=N-1;
    document.getElementById('p14Badge').textContent=`N = ${N}`;
    document.getElementById('p14EqMain').innerHTML=M===0?'H(z) = 1 (No denominator z)':`H(z) = <span class="equation__fraction"><span class="equation__numerator">(top terms)</span><span class="equation__denominator" style="color:#b42332;font-weight:bold;">${M===1?'z':'z<sup>'+M+'</sup>'}</span></span>`;
    document.getElementById('p14EqSub').innerHTML=M===0?'0 poles.':`Bottom = 0 &rArr; ${M} pole${M>1?'s':''} at z = 0!`;
    document.getElementById('p14DynPoles').innerHTML=M===0?'<strong>N = 1:</strong> 0 poles.':'<strong>N = '+N+':</strong> All <span class="dsp_lesson__warning_term">'+M+' pole'+(M>1?'s':'')+'</span> trapped safely at z = 0.';
    document.getElementById('p14DynEffect').innerHTML='<strong>Verdict:</strong> Inside |z|=1 forever &rArr; 100% Stable!';
    drawP14();
  }
  function drawP14(){
    const res=setupCanvas(document.getElementById('canvasP14')); if(!res)return;
    const {ctx,w,h}=res, M=parseInt(document.getElementById('p14N').value,10)-1;
    ctx.clearRect(0,0,w,h);
    const cx=w/2, cy=h*0.52, R=Math.min(w*0.32,h*0.36);
    ctx.fillStyle='rgba(52,211,153,0.1)'; ctx.beginPath(); ctx.arc(cx,cy,R,0,Math.PI*2); ctx.fill();
    ctx.strokeStyle='#00694e'; ctx.lineWidth=2; ctx.setLineDash([5,5]); ctx.beginPath(); ctx.arc(cx,cy,R,0,Math.PI*2); ctx.stroke(); ctx.setLineDash([]);
    ctx.strokeStyle='#b6cbe1'; ctx.lineWidth=1; ctx.beginPath(); ctx.moveTo(cx-R*1.4,cy); ctx.lineTo(cx+R*1.4,cy); ctx.moveTo(cx,cy-R*1.2); ctx.lineTo(cx,cy+R*1.2); ctx.stroke();
    if(M>0){
      ctx.strokeStyle='rgba(248,113,113,0.45)'; ctx.lineWidth=2; ctx.beginPath(); ctx.arc(cx,cy,14+4*Math.sin(p14Pulse),0,Math.PI*2); ctx.stroke();
      ctx.strokeStyle='#b42332'; ctx.lineWidth=3.2; ctx.beginPath(); ctx.moveTo(cx-7,cy-7); ctx.lineTo(cx+7,cy+7); ctx.moveTo(cx+7,cy-7); ctx.lineTo(cx-7,cy+7); ctx.stroke();
      ctx.fillStyle='#12304f'; ctx.font='bold 12px sans-serif'; ctx.fillText(`${M} Pole${M>1?'s':''} at z=0`,cx+16,cy-8);
    }
    document.getElementById('p14Caption').innerHTML=`<span>Poles inside fence: ${M}/${M}</span><span>GUARANTEED STABLE</span>`;
  }

  // ==================== ZEROS ONLY ====================
  let p15Sweep=0;
  function updateP15(){
    const N=parseInt(document.getElementById('p15N').value,10), M=N-1;
    document.getElementById('p15Badge').textContent=`N = ${N}`;
    if(M===0){ document.getElementById('p15EqMain').innerHTML='Top = 1 (No zeros)'; document.getElementById('p15EqSub').innerHTML='0 Mute Buttons.'; }
    else {
      const pos=Array.from({length:N},(_,i)=>{ const p=M-i; return p===0?'1':(p===1?'z':`z<sup>${p}</sup>`); });
      document.getElementById('p15EqMain').innerHTML=`Top = <span style="color:#894800">${pos.join(' + ')}</span> = 0`;
      document.getElementById('p15EqSub').innerHTML=`${M} Mute Button${M>1?'s':''} every ${(360/N).toFixed(0)}&deg; around dial!`;
    }
    document.getElementById('p15DynZeros').innerHTML=M===0?'<strong>N = 1:</strong> 0 zeros.':'<strong>N = '+N+':</strong> <span class="dsp_lesson__parameter">'+M+' yellow mute button'+(M>1?'s':'')+'</span> around the frequency dial.';
    document.getElementById('p15DynEffect').innerHTML=M===0?'All pitches pass.':'Bass (0&deg;) passes; '+M+' high-buzz pitches are muted!';
    drawP15();
  }
  function drawP15(){
    const res=setupCanvas(document.getElementById('canvasP15')); if(!res)return;
    const {ctx,w,h}=res, N=parseInt(document.getElementById('p15N').value,10), M=N-1;
    ctx.clearRect(0,0,w,h);
    const cx=w/2, cy=h*0.52, R=Math.min(w*0.32,h*0.35);
    ctx.strokeStyle='#516781'; ctx.lineWidth=2; ctx.beginPath(); ctx.arc(cx,cy,R,0,Math.PI*2); ctx.stroke();
    ctx.fillStyle='#00694e'; ctx.font='bold 11px sans-serif'; ctx.fillText('0° (Bass PASS)',cx+R+8,cy+4);
    ctx.fillStyle='#155ea5'; ctx.beginPath(); ctx.arc(cx+R*Math.cos(p15Sweep),cy-R*Math.sin(p15Sweep),4.5,0,Math.PI*2); ctx.fill();
    for(let k=1;k<N;k++){
      const th=(2*Math.PI*k)/N, zx=cx+R*Math.cos(th), zy=cy-R*Math.sin(th);
      ctx.fillStyle='#ffffff'; ctx.strokeStyle='#894800'; ctx.lineWidth=3; ctx.beginPath(); ctx.arc(zx,zy,6.5,0,Math.PI*2); ctx.fill(); ctx.stroke();
      ctx.fillStyle='#743800'; ctx.font='10.5px monospace'; ctx.fillText(`${Math.round(360*k/N)}°`,cx+(R+20)*Math.cos(th)-12,cy-(R+20)*Math.sin(th)+4);
    }
    document.getElementById('p15Caption').innerHTML=`<span>Bass (0°) passes</span><span>Active Zeros (Muters): ${M}</span>`;
  }

  // ==================== LINEAR VS NONLINEAR PHASE ====================
  let p17Mode='lin', p17T=0;
  function setP17Mode(m){
    p17Mode=m;
    document.getElementById('p17LinBtn').className=m==='lin'?'experiment__action experiment__action--primary':'experiment__action';
    document.getElementById('p17NonBtn').className=m==='non'?'experiment__action experiment__action--risk':'experiment__action';
    updateP17(); drawP17();
  }
  function updateP17(){
    if(p17Mode==='lin'){
      document.getElementById('p17EqMain').innerHTML=`Slow Wave delayed by <strong>2.0s</strong> + Fast Wave delayed by <strong>2.0s</strong>`;
      document.getElementById('p17EqSub').innerHTML=`Equal delay &rArr; Output wave has the EXACT same flat-top shape!`;
      document.getElementById('p17Msg').innerHTML=`<strong>Linear Phase:</strong> Both frequencies march in lockstep—zero shape distortion!`;
    } else {
      document.getElementById('p17EqMain').innerHTML=`Slow Wave delayed by <strong>2.0s</strong> + Fast Wave delayed by <span style="color:#b42332"><strong>4.2s</strong></span>`;
      document.getElementById('p17EqSub').innerHTML=`Unequal delay &rArr; Output wave turns lopsided and spiky!`;
      document.getElementById('p17Msg').innerHTML=`<strong>Nonlinear Phase:</strong> Fast wave lags behind, distorting the original pulse shape!`;
    }
  }
  function drawP17(){
    const res=setupCanvas(document.getElementById('canvasP17')); if(!res)return;
    const {ctx,w,h}=res; ctx.clearRect(0,0,w,h);
    const pts=120, padX=18, sx=(w-padX*2)/(pts-1), topM=h*0.28, botM=h*0.75, amp=h*0.16;
    ctx.fillStyle='#415975'; ctx.font='bold 11px sans-serif';
    ctx.fillText('Original Input Signal (Square-like Pulse = sin(t) + ⅓sin(3t))',14,17);
    ctx.fillText(p17Mode==='lin'?'Filtered Output: LINEAR PHASE (Identical Shape, Just Shifted!)':'Filtered Output: NONLINEAR PHASE (Shape Distorted!)',14,h*0.54);
    ctx.strokeStyle='#b6cbe1'; [topM,botM].forEach(y=>{ ctx.beginPath(); ctx.moveTo(padX,y); ctx.lineTo(w-padX,y); ctx.stroke(); });
    // Input
    ctx.strokeStyle='#155ea5'; ctx.lineWidth=2.4; ctx.beginPath();
    for(let i=0;i<pts;i++){ const x=(i/pts)*Math.PI*4 - p17T; const v=Math.sin(x)+0.33*Math.sin(3*x); i===0?ctx.moveTo(padX+i*sx,topM-v*amp):ctx.lineTo(padX+i*sx,topM-v*amp); }
    ctx.stroke();
    // Output
    ctx.strokeStyle=p17Mode==='lin'?'#00694e':'#b42332'; ctx.lineWidth=2.8; ctx.beginPath();
    const d1=1.2, d2=p17Mode==='lin'?1.2:2.6;
    for(let i=0;i<pts;i++){ const x=(i/pts)*Math.PI*4 - p17T; const v=Math.sin(x-d1)+0.33*Math.sin(3*(x-d2)); i===0?ctx.moveTo(padX+i*sx,botM-v*amp):ctx.lineTo(padX+i*sx,botM-v*amp); }
    ctx.stroke();
    document.getElementById('p17Caption').innerHTML=p17Mode==='lin'?'<span>Phase: Linear (Slope = Constant)</span><span>Shape Distortion: 0% (Preserved!)</span>':'<span>Phase: Nonlinear</span><span>Shape Distortion: HIGH (Scrambled!)</span>';
  }

  // ==================== GROUP DELAY M/2 ====================
  function updateP18(){
    const N=parseInt(document.getElementById('p18N').value,10), M=N-1, gd=(M/2).toFixed(1);
    document.getElementById('p18Badge').textContent=`N = ${N}`; document.getElementById('p18EqN').textContent=N;
    document.getElementById('p18EqMain').innerHTML=`&ang;H(e<sup>j&omega;</sup>) = &minus;${gd}&omega; &nbsp;&rArr;&nbsp; &tau;<sub>g</sub>(&omega;) = &minus;d&ang;H/d&omega; = <strong style="color:#00694e">${gd} samples</strong>`;
    document.getElementById('p18EqSub').innerHTML=`Order M = ${M} | Constant across ALL frequencies 0 &le; &omega; &le; &pi;!`;
    document.getElementById('p18DynDelay').innerHTML=`<strong>Right now (N = ${N}, M = ${M}):</strong> Every frequency waits exactly <strong>${gd} clock ticks</strong>.`;
    document.getElementById('p18DynEffect').innerHTML=M%2===0?`<strong>Integer Delay:</strong> Even order M=${M} gives a clean whole-sample delay (${M/2}).`:`<strong>Half-Sample Delay:</strong> Odd order M=${M} gives a half-sample delay (${gd}).`;
    drawP18();
  }
  function drawP18(){
    const res=setupCanvas(document.getElementById('canvasP18')); if(!res)return;
    const {ctx,w,h}=res, M=parseInt(document.getElementById('p18N').value,10)-1, gd=M/2;
    ctx.clearRect(0,0,w,h);
    // Left: Phase line -gd*w, Right: Flat Group Delay bar
    const lX=44, lW=w*0.42, rX=w*0.56, rW=w*0.38, topY=30, botY=h-28;
    ctx.fillStyle='#415975'; ctx.font='bold 11px sans-serif';
    ctx.fillText('Phase ∠H(eʲω) = −(M/2)ω (Straight Line!)',lX,18);
    ctx.fillText('Group Delay τg(ω) = M/2 (Flat!)',rX,18);
    // Left axes
    ctx.strokeStyle='#b6cbe1'; ctx.beginPath(); ctx.moveTo(lX,topY); ctx.lineTo(lX+lW,topY); ctx.moveTo(lX,topY); ctx.lineTo(lX,botY); ctx.stroke();
    ctx.strokeStyle='#155ea5'; ctx.lineWidth=3; ctx.beginPath(); ctx.moveTo(lX,topY); ctx.lineTo(lX+lW,topY+(gd/4)*(botY-topY)); ctx.stroke();
    // Right axes
    ctx.strokeStyle='#b6cbe1'; ctx.lineWidth=1; ctx.beginPath(); ctx.moveTo(rX,topY); ctx.lineTo(rX,botY); ctx.lineTo(rX+rW,botY); ctx.stroke();
    const gy=botY-(gd/4)*(botY-topY);
    ctx.strokeStyle='#00694e'; ctx.lineWidth=3.5; ctx.beginPath(); ctx.moveTo(rX,gy); ctx.lineTo(rX+rW,gy); ctx.stroke();
    ctx.fillStyle='#00694e'; ctx.font='bold 12px monospace'; ctx.fillText(`τg = ${gd.toFixed(1)}`,rX+10,gy-8);
    ctx.fillStyle='#415975'; ctx.font='10px monospace';
    ctx.fillText('0',lX,botY+14); ctx.fillText('π',lX+lW-4,botY+14);
    ctx.fillText('0',rX,botY+14); ctx.fillText('π',rX+rW-4,botY+14);
    document.getElementById('p18Caption').innerHTML=`<span>Slope = −${gd.toFixed(1)}</span><span>Constant Group Delay = ${gd.toFixed(1)} samples</span>`;
  }

  // ==================== MIRROR SYMMETRY ====================
  function updateP19(){
    const N=parseInt(document.getElementById('p19N').value,10), M=N-1;
    document.getElementById('p19Badge').textContent=`N = ${N}`;
    const pairs=[]; for(let k=0;k<Math.floor(N/2);k++) pairs.push(`h[${k}]=h[${M-k}]`);
    document.getElementById('p19EqMain').innerHTML=`Symmetric Pairs: ${pairs.join(' , &nbsp; ')}${N%2===1?` &nbsp;|&nbsp; Center: h[${M/2}]`:''}`;
    document.getElementById('p19EqSub').innerHTML=`Mirror axis sits at n = M/2 = ${(M/2).toFixed(1)}`;
    document.getElementById('p19DynPairs').innerHTML=`<strong>Mirror Pairs (N=${N}):</strong> <span class="dsp_lesson__parameter">${pairs.join(', ')}</span>.`;
    document.getElementById('p19DynCenter').innerHTML=N%2===1?`<strong>Odd Length (L=${N}):</strong> Has a middle tap right on the mirror at n = ${M/2}!`:`<strong>Even Length (L=${N}):</strong> Mirror sits right between n = ${Math.floor(M/2)} and n = ${Math.ceil(M/2)}.`;
    drawP19();
  }
  function drawP19(){
    const res=setupCanvas(document.getElementById('canvasP19')); if(!res)return;
    const {ctx,w,h}=res, N=parseInt(document.getElementById('p19N').value,10), M=N-1;
    ctx.clearRect(0,0,w,h);
    const padL=54, padR=54, sx=(w-padL-padR)/Math.max(1,M), baseY=h*0.76, maxH=h*0.48;
    const cols=['#155ea5','#00694e','#894800','#6935a0'];
    // Mirror dashed line
    const mirX=padL+(M/2)*sx;
    ctx.strokeStyle='#b42332'; ctx.lineWidth=2; ctx.setLineDash([5,5]); ctx.beginPath(); ctx.moveTo(mirX,24); ctx.lineTo(mirX,baseY+10); ctx.stroke(); ctx.setLineDash([]);
    ctx.fillStyle='#b42332'; ctx.font='bold 11px sans-serif'; ctx.fillText(`Mirror (M/2 = ${(M/2).toFixed(1)})`,mirX-46,18);
    ctx.strokeStyle='#b6cbe1'; ctx.lineWidth=1; ctx.beginPath(); ctx.moveTo(padL-16,baseY); ctx.lineTo(w-padR+16,baseY); ctx.stroke();
    for(let n=0;n<N;n++){
      const dist=Math.abs(n-M/2), val=1.0 - 0.22*dist, px=padL+n*sx, py=baseY-val*maxH;
      const pairIdx=Math.min(n,M-n);
      ctx.strokeStyle=cols[pairIdx%cols.length]; ctx.fillStyle=ctx.strokeStyle; ctx.lineWidth=3.2;
      ctx.beginPath(); ctx.moveTo(px,baseY); ctx.lineTo(px,py); ctx.stroke();
      ctx.beginPath(); ctx.arc(px,py,5.5,0,Math.PI*2); ctx.fill();
      ctx.fillStyle='#344e69'; ctx.font='11px monospace'; ctx.fillText(`h[${n}]`,px-12,baseY+18);
    }
    document.getElementById('p19Caption').innerHTML=`<span>Matching colors = equal tap weights!</span><span>Mirror Axis = ${(M/2).toFixed(1)}</span>`;
  }

  // ==================== HOW SYMMETRY GIVES LINEAR PHASE ====================
  let p20Ang=0.7;
  function updateP20(){
    const N=parseInt(document.getElementById('p20N').value,10), M=N-1, gd=(M/2).toFixed(1);
    document.getElementById('p20Badge').textContent=`N = ${N}`;
    const terms=[];
    for(let k=0;k<Math.floor(N/2);k++) terms.push(`2h[${k}]cos(${(M/2-k).toFixed(1)}&omega;)`);
    if(N%2===1) terms.push(`h[${M/2}]`);
    document.getElementById('p20EqMain').innerHTML=`H(e<sup>j&omega;</sup>) = <span style="color:#894800">e<sup>&minus;j${gd}&omega;</sup></span> &middot; [ <span style="color:#00694e">${terms.join(' + ')}</span> ]`;
    document.getElementById('p20EqSub').innerHTML=`Yellow = Pure Linear Phase (&minus;${gd}&omega;) &nbsp;|&nbsp; Green = 100% Real Amplitude A(&omega;)`;
    document.getElementById('p20DynForm').innerHTML=`<strong>Factored Out (N=${N}):</strong> Pull out <span class="dsp_lesson__parameter">e<sup>&minus;j${gd}&omega;</sup></span> &rarr; ${Math.floor(N/2)} cosine pair${Math.floor(N/2)>1?'s':''} remain.`;
    document.getElementById('p20DynEffect').innerHTML=`<strong>Result:</strong> Imaginary parts cancel to 0 &rArr; Exact Linear Phase!`;
    drawP20();
  }
  function drawP20(){
    const res=setupCanvas(document.getElementById('canvasP20')); if(!res)return;
    const {ctx,w,h}=res; ctx.clearRect(0,0,w,h);
    const cx=w*0.36, cy=h*0.52, R=Math.min(w*0.22,h*0.34);
    ctx.fillStyle='#415975'; ctx.font='bold 11px sans-serif';
    ctx.fillText('Complex Plane: Mirror Pair Vectors Cancel Vertically!',14,18);
    ctx.strokeStyle='#b6cbe1'; ctx.beginPath(); ctx.moveTo(cx-R*1.2,cy); ctx.lineTo(w-20,cy); ctx.moveTo(cx,cy-R*1.2); ctx.lineTo(cx,cy+R*1.2); ctx.stroke();
    const x1=cx+R*Math.cos(p20Ang), y1=cy-R*Math.sin(p20Ang), y2=cy+R*Math.sin(p20Ang);
    // +theta vector
    ctx.strokeStyle='#155ea5'; ctx.lineWidth=2.6; ctx.beginPath(); ctx.moveTo(cx,cy); ctx.lineTo(x1,y1); ctx.stroke();
    ctx.fillStyle='#155ea5'; ctx.font='11px monospace'; ctx.fillText('e^(+jθ)',x1+6,y1);
    // -theta vector
    ctx.strokeStyle='#894800'; ctx.beginPath(); ctx.moveTo(cx,cy); ctx.lineTo(x1,y2); ctx.stroke();
    ctx.fillStyle='#894800'; ctx.fillText('e^(-jθ)',x1+6,y2+8);
    // Sum = pure real!
    const sumX=cx+2*R*Math.cos(p20Ang);
    ctx.strokeStyle='#00694e'; ctx.lineWidth=4; ctx.beginPath(); ctx.moveTo(cx,cy); ctx.lineTo(sumX,cy); ctx.stroke();
    ctx.fillStyle='#00694e'; ctx.font='bold 12px monospace'; ctx.fillText('SUM = 2cos(θ) (100% REAL!)',Math.max(cx+10,sumX-60),cy-10);
    document.getElementById('p20Caption').innerHTML=`<span>Upward (+j sin θ) + Downward (−j sin θ) = 0</span><span>Pure Real Cosine → Linear Phase!</span>`;
  }

  // ==================== HALF THE MULTIPLIERS ====================
  function updateP21(){
    const N=parseInt(document.getElementById('p21N').value,10), M=N-1, folded=Math.ceil(N/2);
    document.getElementById('p21Badge').textContent=`N = ${N}`;
    const terms=[];
    for(let k=0;k<Math.floor(N/2);k++) terms.push(`h[${k}](x[n&minus;${k}]+x[n&minus;${M-k}])`);
    if(N%2===1) terms.push(`h[${M/2}]x[n&minus;${M/2}]`);
    document.getElementById('p21EqMain').innerHTML=`y[n] = ${terms.join(' + ')}`;
    document.getElementById('p21EqSub').innerHTML=`Direct Form: ${N} mults &nbsp;&rarr;&nbsp; Folded Form: <strong style="color:#00694e">${folded} mults</strong> (Saved ${N-folded}!)`;
    document.getElementById('p21DynSave').innerHTML=`<strong>Multiplier Savings (N=${N}):</strong> Drops from <strong>${N}</strong> down to <strong>${folded}</strong> (${Math.round((1-folded/N)*100)}% fewer!).`;
    document.getElementById('p21DynEffect').innerHTML=`<strong>Same Output, Less Power:</strong> Mathematically identical to Direct Form, using way less chip energy!`;
    drawP21();
  }
  function drawP21(){
    const res=setupCanvas(document.getElementById('canvasP21')); if(!res)return;
    const {ctx,w,h}=res, N=parseInt(document.getElementById('p21N').value,10), folded=Math.ceil(N/2);
    ctx.clearRect(0,0,w,h);
    const barW=84, baseY=h*0.80, maxH=h*0.56;
    const h1=(N/8)*maxH, h2=(folded/8)*maxH;
    const x1=w*0.30, x2=w*0.66;
    ctx.fillStyle='rgba(248,113,113,0.4)'; ctx.strokeStyle='#b42332'; ctx.lineWidth=2.5;
    ctx.fillRect(x1-barW/2,baseY-h1,barW,h1); ctx.strokeRect(x1-barW/2,baseY-h1,barW,h1);
    ctx.fillStyle='#12304f'; ctx.font='bold 15px monospace'; ctx.fillText(`${N}`,x1-6,baseY-h1-10);
    ctx.fillStyle='#344e69'; ctx.font='bold 12px sans-serif'; ctx.fillText('Direct Form',x1-34,baseY+20);

    ctx.fillStyle='rgba(52,211,153,0.45)'; ctx.strokeStyle='#00694e';
    ctx.fillRect(x2-barW/2,baseY-h2,barW,h2); ctx.strokeRect(x2-barW/2,baseY-h2,barW,h2);
    ctx.fillStyle='#12304f'; ctx.font='bold 15px monospace'; ctx.fillText(`${folded}`,x2-6,baseY-h2-10);
    ctx.fillStyle='#00694e'; ctx.font='bold 12px sans-serif'; ctx.fillText('Folded Symmetric',x2-52,baseY+20);
    document.getElementById('p21Caption').innerHTML=`<span>Direct Multipliers: ${N}</span><span>Folded Multipliers: ${folded} (${Math.round((1-folded/N)*100)}% saved!)</span>`;
  }

  // ==================== ANTI-SYMMETRY ====================
  function updateP22(){
    const N=parseInt(document.getElementById('p22N').value,10), M=N-1;
    document.getElementById('p22Badge').textContent=`N = ${N}`;
    const pairs=[]; for(let k=0;k<Math.floor(N/2);k++) pairs.push(`h[${k}]=&minus;h[${M-k}]`);
    document.getElementById('p22EqMain').innerHTML=`Anti-Symmetric: ${pairs.join(' , ')}${N%2===1?` &nbsp;|&nbsp; <strong style="color:#b42332">h[${M/2}] = 0</strong>`:''}`;
    document.getElementById('p22EqSub').innerHTML=`Group delay is STILL constant: &tau;<sub>g</sub> = ${(M/2).toFixed(1)} samples (+ 90&deg; phase shift).`;
    document.getElementById('p22DynCenter').innerHTML=N%2===1?`<strong>Odd Length (N=${N}):</strong> Center tap h[${M/2}] MUST equal <strong>0</strong>!`:`<strong>Even Length (N=${N}):</strong> Every tap has an exact negative twin across the mirror.`;
    document.getElementById('p22DynEffect').innerHTML=`<strong>DC Cancellation:</strong> Sum of all taps = 0 &rArr; DC (&omega;=0) is ALWAYS blocked!`;
    drawP22();
  }
  function drawP22(){
    const res=setupCanvas(document.getElementById('canvasP22')); if(!res)return;
    const {ctx,w,h}=res, N=parseInt(document.getElementById('p22N').value,10), M=N-1;
    ctx.clearRect(0,0,w,h);
    const padL=54, padR=54, sx=(w-padL-padR)/Math.max(1,M), midY=h*0.52, maxH=h*0.34;
    const mirX=padL+(M/2)*sx;
    ctx.strokeStyle='#b42332'; ctx.setLineDash([5,5]); ctx.beginPath(); ctx.moveTo(mirX,20); ctx.lineTo(mirX,h-20); ctx.stroke(); ctx.setLineDash([]);
    ctx.strokeStyle='#b6cbe1'; ctx.beginPath(); ctx.moveTo(padL-16,midY); ctx.lineTo(w-padR+16,midY); ctx.stroke();
    for(let n=0;n<N;n++){
      const px=padL+n*sx;
      let val=0;
      if(N%2===1 && n===M/2) val=0;
      else val = n < M/2 ? (0.45 + 0.5*(1 - Math.abs(n-M/2)/(M/2))) : -(0.45 + 0.5*(1 - Math.abs(n-M/2)/(M/2)));
      const py=midY-val*maxH;
      ctx.strokeStyle=val>0?'#155ea5':(val<0?'#894800':'#b42332'); ctx.fillStyle=ctx.strokeStyle; ctx.lineWidth=3;
      ctx.beginPath(); ctx.moveTo(px,midY); ctx.lineTo(px,py); ctx.stroke();
      ctx.beginPath(); ctx.arc(px,py,5.2,0,Math.PI*2); ctx.fill();
      ctx.fillStyle='#344e69'; ctx.font='10.5px monospace'; ctx.fillText(`h[${n}]`,px-12,val>=0?midY+16:midY-8);
    }
    document.getElementById('p22Caption').innerHTML=`<span>Right half = negative mirror of left half</span><span>Sum Σh[n] = 0 (Blocks DC!)</span>`;
  }


  // ==================== MAGNITUDE RESPONSE CONSTRAINTS (EQUALIZER KNOBS) ====================
  let p23Lock = 'none';
  function setP23Lock(mode) {
    p23Lock = mode;
    ['None','Pi','0','Both'].forEach(k => {
      const id = 'p23Btn' + k;
      const m = k === 'None' ? 'none' : (k === 'Pi' ? 'pi' : (k === '0' ? 'zero' : 'both'));
      document.getElementById(id).className = (m === mode) ? (m === 'both' ? 'experiment__action experiment__action--risk' : 'experiment__action experiment__action--primary') : 'experiment__action';
    });
    const info = {
      none: { eq: 'Both Equalizer Knobs FREE! (Type I)', sub: '|H(eʲ⁰)| can be anything & |H(eʲπ)| can be anything', d: '<strong>Free Knobs:</strong> You can boost Bass (0) OR Highs (π) freely.', e: '<strong>What You Can Build:</strong> Lowpass, Highpass, Bandpass, AND Bandstop!' },
      pi: { eq: 'Right Knob (ω = π) LOCKED at 0! (Type II)', sub: 'High-frequency volume is mathematically glued to 0', d: '<strong>Locked Highs:</strong> Bass (0) is free, but Highs (π) are stuck at 0.', e: '<strong>What You Can Build:</strong> Lowpass & Bandpass ONLY (Highpass is impossible!).' },
      zero: { eq: 'Left Knob (ω = 0) LOCKED at 0! (Type IV)', sub: 'DC / Bass volume is mathematically glued to 0', d: '<strong>Locked Bass:</strong> Bass (0) is stuck at 0, but Highs (π) stay free.', e: '<strong>What You Can Build:</strong> Highpass, Differentiators & Hilbert (Lowpass is impossible!).' },
      both: { eq: 'BOTH Knobs (ω = 0 & π) LOCKED at 0! (Type III)', sub: 'Only middle frequencies can pass through', d: '<strong>Both Ends Locked:</strong> Both Bass (0) and Highs (π) are glued to 0.', e: '<strong>What You Can Build:</strong> Mid-band Differentiators & 90° Hilbert Transformers.' }
    }[mode];
    document.getElementById('p23EqMain').textContent = info.eq;
    document.getElementById('p23EqSub').textContent = info.sub;
    document.getElementById('p23DynKnob').innerHTML = info.d;
    document.getElementById('p23DynEffect').innerHTML = info.e;
    drawP23();
  }
  function drawP23() {
    const res = setupCanvas(document.getElementById('canvasP23')); if (!res) return;
    const { ctx, w, h } = res; ctx.clearRect(0, 0, w, h);
    const bars = [
      { lbl: 'ω = 0\n(Bass/DC)', locked: p23Lock === 'zero' || p23Lock === 'both', val: 0.85 },
      { lbl: 'ω = π/4', locked: false, val: 0.72 },
      { lbl: 'ω = π/2\n(Mid)', locked: false, val: 0.90 },
      { lbl: 'ω = 3π/4', locked: false, val: 0.72 },
      { lbl: 'ω = π\n(High Buzz)', locked: p23Lock === 'pi' || p23Lock === 'both', val: 0.85 }
    ];
    const baseY = h * 0.76, maxH = h * 0.54, padX = 56, gap = (w - padX * 2) / (bars.length - 1);
    ctx.fillStyle = '#415975'; ctx.font = 'bold 11px sans-serif';
    ctx.fillText('Music Equalizer View of Magnitude Response |H(eʲω)|', 16, 19);
    ctx.strokeStyle = '#b6cbe1'; ctx.beginPath(); ctx.moveTo(24, baseY); ctx.lineTo(w - 24, baseY); ctx.stroke();
    bars.forEach((b, i) => {
      const cx = padX + i * gap, bh = b.locked ? 6 : b.val * maxH;
      // Track slot
      ctx.fillStyle = '#f5f9fe'; ctx.fillRect(cx - 8, baseY - maxH, 16, maxH);
      // Active bar
      ctx.fillStyle = b.locked ? '#b42332' : '#00694e';
      ctx.fillRect(cx - 12, baseY - bh, 24, bh);
      // Knob cap
      ctx.fillStyle = b.locked ? '#922530' : '#12304f';
      ctx.beginPath(); ctx.arc(cx, baseY - bh, 9, 0, Math.PI * 2); ctx.fill();
      if (b.locked) {
        ctx.fillStyle = '#b42332'; ctx.font = 'bold 11px sans-serif';
        ctx.fillText('LOCKED 0', cx - 28, baseY - maxH - 8);
      }
      ctx.fillStyle = '#344e69'; ctx.font = '10.5px monospace';
      b.lbl.split('\n').forEach((line, li) => ctx.fillText(line, cx - 24, baseY + 16 + li * 13));
    });
    document.getElementById('p23Caption').innerHTML = `<span>Green Knob = Free to adjust</span><span style="color:#b42332">Red Knob = Mathematically glued to 0</span>`;
  }

  // ==================== TYPES I, II, III, IV ====================
  function makeTypeTaps(type, M){
    const L=M+1, h=[];
    if(type===1||type===2){
      for(let n=0;n<L;n++){ const d=Math.abs(n-M/2); h.push(1.0 - 0.18*d); }
      const s=h.reduce((a,b)=>a+b,0); return h.map(v=>v/s);
    } else {
      for(let n=0;n<L;n++){
        if(type===3 && n===M/2) h.push(0);
        else { const d=Math.abs(n-M/2); h.push((n<M/2?1:-1)*(1.0/(d+0.5))); }
      }
      const mx=Math.max(...h.map(Math.abs)); return h.map(v=>v/(mx*1.6));
    }
  }
  function drawTypePlot(canvasId, type, M){
    const res=setupCanvas(document.getElementById(canvasId)); if(!res)return;
    const {ctx,w,h}=res, taps=makeTypeTaps(type,M), L=M+1;
    ctx.clearRect(0,0,w,h);
    const lX=22, lW=w*0.38, midY=h*0.56, sAmp=h*0.30;
    ctx.fillStyle='#415975'; ctx.font='bold 11px sans-serif';
    ctx.fillText(`Impulse h[n] (L=${L}, M=${M})`,lX,18);
    ctx.fillText('Magnitude |H(eʲω)| (Equalizer Curve)',w*0.48,18);
    ctx.strokeStyle='#b6cbe1'; ctx.beginPath(); ctx.moveTo(lX,midY); ctx.lineTo(lX+lW,midY); ctx.stroke();
    const sx=lW/Math.max(1,M);
    taps.forEach((v,n)=>{
      const px=lX+n*sx, py=midY-v*sAmp*1.7;
      ctx.strokeStyle=v>=0?'#155ea5':'#894800'; ctx.fillStyle=ctx.strokeStyle; ctx.lineWidth=2.6;
      ctx.beginPath(); ctx.moveTo(px,midY); ctx.lineTo(px,py); ctx.stroke();
      ctx.beginPath(); ctx.arc(px,py,4.2,0,Math.PI*2); ctx.fill();
      ctx.fillStyle='#415975'; ctx.font='9.5px monospace'; ctx.fillText(n,px-3,h-8);
    });
    const gX=w*0.48, gW=w*0.48, gT=30, gB=h-24, gH=gB-gT;
    ctx.strokeStyle='#b6cbe1'; ctx.lineWidth=1; ctx.beginPath(); ctx.moveTo(gX,gT); ctx.lineTo(gX,gB); ctx.lineTo(gX+gW,gB); ctx.stroke();
    const Np=100, mags=[]; let mxM=0.1;
    for(let i=0;i<=Np;i++){
      const om=(i/Np)*Math.PI; let re=0, im=0;
      taps.forEach((v,k)=>{ re+=v*Math.cos(om*k); im-=v*Math.sin(om*k); });
      const m=Math.hypot(re,im); if(m>mxM) mxM=m; mags.push(m);
    }
    ctx.strokeStyle='#00694e'; ctx.lineWidth=2.8; ctx.beginPath();
    mags.forEach((m,i)=>{ const px=gX+(i/Np)*gW, py=gB-(m/(mxM*1.12))*gH; i===0?ctx.moveTo(px,py):ctx.lineTo(px,py); }); ctx.stroke();
    function markZero(xPos, lbl){
      ctx.fillStyle='#b42332'; ctx.beginPath(); ctx.arc(xPos,gB,6,0,Math.PI*2); ctx.fill();
      ctx.font='bold 10px sans-serif'; ctx.fillText(lbl, xPos-(lbl.includes('π')?60:4), gB-10);
    }
    if(type===2) markZero(gX+gW,'LOCKED 0 (π)');
    if(type===3){ markZero(gX,'LOCKED 0 (0)'); markZero(gX+gW,'LOCKED 0 (π)'); }
    if(type===4) markZero(gX,'LOCKED 0 (0)');
    ctx.fillStyle='#415975'; ctx.font='10px monospace';
    ctx.fillText('0',gX-3,gB+14); ctx.fillText('π/2',gX+gW/2-8,gB+14); ctx.fillText('π',gX+gW-4,gB+14);
  }
  function updateP25(){
    const M=parseInt(document.getElementById('p25M').value,10);
    document.getElementById('p25Badge').textContent=`M = ${M}`;
    document.getElementById('p25EqMain').innerHTML=`A(&omega;) = h[${M/2}] + &Sigma;<sub>k=1</sub><sup>${M/2}</sup> 2h[${M/2}-k]cos(k&omega;)`;
    document.getElementById('p25EqSub').innerHTML=`Length L = ${M+1} (Odd) | Integer Delay = ${M/2} samples`;
    document.getElementById('p25DynInfo').innerHTML=`<strong>Type I (M=${M}, L=${M+1}):</strong> Both Bass (&omega;=0) and Highs (&omega;=&pi;) are unlocked.`;
    document.getElementById('p25DynEffect').innerHTML=`<strong>Purpose:</strong> Universal choice for LPF, HPF, BPF, and BSF!`;
    drawTypePlot('canvasP25',1,M);
    document.getElementById('p25Caption').innerHTML=`<span>Type I (M=${M})</span><span>Locked Knobs: NONE ✓</span>`;
  }
  function updateP26(){
    const M=parseInt(document.getElementById('p26M').value,10);
    document.getElementById('p26Badge').textContent=`M = ${M}`;
    document.getElementById('p26EqMain').innerHTML=`A(&omega;) = &Sigma;<sub>k=1</sub><sup>${(M+1)/2}</sup> b<sub>k</sub> cos((k&minus;&frac12;)&omega;) &rArr; <strong style="color:#b42332">A(&pi;) = 0</strong>`;
    document.getElementById('p26EqSub').innerHTML=`Length L = ${M+1} (Even) | Half-Int Delay = ${(M/2).toFixed(1)} samples`;
    document.getElementById('p26DynInfo').innerHTML=`<strong>Type II (M=${M}, L=${M+1}):</strong> Passes Bass, locked to 0 at &omega;=&pi;.`;
    document.getElementById('p26DynWarn').innerHTML=`<strong>Constraint:</strong> Cannot build Highpass (HPF) or Bandstop (BSF)!`;
    drawTypePlot('canvasP26',2,M);
    document.getElementById('p26Caption').innerHTML=`<span>Type II (M=${M})</span><span style="color:#b42332">Locked Knob at ω = π!</span>`;
  }
  function updateP27(){
    const M=parseInt(document.getElementById('p27M').value,10);
    document.getElementById('p27Badge').textContent=`M = ${M}`;
    document.getElementById('p27EqMain').innerHTML=`A(&omega;) = &Sigma;<sub>k=1</sub><sup>${M/2}</sup> c<sub>k</sub> sin(k&omega;) &rArr; <strong style="color:#b42332">A(0) = A(&pi;) = 0</strong>`;
    document.getElementById('p27EqSub').innerHTML=`Length L = ${M+1} (Odd) | Center tap h[${M/2}] = 0 | Delay = ${M/2}`;
    document.getElementById('p27DynInfo').innerHTML=`<strong>Type III (M=${M}, L=${M+1}):</strong> Center tap h[${M/2}] = 0; 90&deg; phase shift.`;
    document.getElementById('p27DynWarn').innerHTML=`<strong>Constraint:</strong> Both &omega;=0 and &omega;=&pi; locked at 0 &rarr; Mid-band Hilbert/Diff only!`;
    drawTypePlot('canvasP27',3,M);
    document.getElementById('p27Caption').innerHTML=`<span>Type III (M=${M})</span><span style="color:#b42332">Locked Knobs at ω = 0 &amp; π!</span>`;
  }
  function updateP28(){
    const M=parseInt(document.getElementById('p28M').value,10);
    document.getElementById('p28Badge').textContent=`M = ${M}`;
    document.getElementById('p28EqMain').innerHTML=`A(&omega;) = &Sigma;<sub>k=1</sub><sup>${(M+1)/2}</sup> d<sub>k</sub> sin((k&minus;&frac12;)&omega;) &rArr; <strong style="color:#b42332">A(0) = 0</strong>`;
    document.getElementById('p28EqSub').innerHTML=`Length L = ${M+1} (Even) | Half-Int Delay = ${(M/2).toFixed(1)} samples`;
    document.getElementById('p28DynInfo').innerHTML=`<strong>Type IV (M=${M}, L=${M+1}):</strong> Locked at &omega;=0, wide open at &omega;=&pi;!`;
    document.getElementById('p28DynEffect').innerHTML=`<strong>Purpose:</strong> Full-band Differentiators, Edge Detectors, Hilbert &amp; HPF!`;
    drawTypePlot('canvasP28',4,M);
    document.getElementById('p28Caption').innerHTML=`<span>Type IV (M=${M})</span><span style="color:#b42332">Locked Knob at ω = 0 only!</span>`;
  }

  let cmpType=1;
  function setCmpType(t){
    cmpType=t;
    [1,2,3,4].forEach(i=>document.getElementById('cmpBtn'+i).className=i===t?'experiment__action experiment__action--primary':'experiment__action');
    const info={
      1:{M:4, eq:'Type I: Symmetric, Even M=4 (L=5)', sub:'Integer group delay τg = 2.0', p:'<strong>Purpose:</strong> All-purpose Swiss Army knife filter.', z:'<strong>Locked Knobs:</strong> NONE!', app:'<strong>Builds:</strong> LPF, HPF, BPF, BSF.'},
      2:{M:3, eq:'Type II: Symmetric, Odd M=3 (L=4)', sub:'Half-integer group delay τg = 1.5', p:'<strong>Purpose:</strong> Even-tap LPF/BPF & half-sample shifter.', z:'<strong>Locked Knob:</strong> ω = π glued to 0!', app:'<strong>Builds:</strong> LPF, BPF only (NO HPF/BSF).'},
      3:{M:4, eq:'Type III: Anti-Symmetric, Even M=4 (L=5)', sub:'Integer delay τg = 2.0 | h[2] = 0', p:'<strong>Purpose:</strong> Mid-band 90° Hilbert shifter & differentiator.', z:'<strong>Locked Knobs:</strong> BOTH ω = 0 & π glued to 0!', app:'<strong>Builds:</strong> Mid-band Differentiators, Hilbert.'},
      4:{M:3, eq:'Type IV: Anti-Symmetric, Odd M=3 (L=4)', sub:'Half-integer delay τg = 1.5', p:'<strong>Purpose:</strong> Full-band differentiator, edge detector & HPF.', z:'<strong>Locked Knob:</strong> ω = 0 glued to 0!', app:'<strong>Builds:</strong> Full-band Diff, Hilbert, HPF.'}
    }[t];
    document.getElementById('cmpEqMain').textContent=info.eq;
    document.getElementById('cmpEqSub').textContent=info.sub;
    document.getElementById('cmpPurpose').innerHTML=info.p;
    document.getElementById('cmpZeros').innerHTML=info.z;
    document.getElementById('cmpApps').innerHTML=info.app;
    drawTypePlot('canvasP29',t,info.M);
    document.getElementById('cmpCaption').innerHTML=`<span>Comparing Type ${['','I','II','III','IV'][t]}</span><span>Red dot = Locked Volume Knob</span>`;
  }

  // ==================== PART 5: WINDOWING DESIGN () ====================
  function idealSinc(n, M, wc) {
    const x = n - M / 2;
    if (Math.abs(x) < 1e-9) return wc / Math.PI;
    return Math.sin(wc * x) / (Math.PI * x);
  }
  function winVal(type, n, N) {
    if (type === 'rect') return 1.0;
    const r = n / (N - 1);
    if (type === 'hann') return 0.5 - 0.5 * Math.cos(2 * Math.PI * r);
    if (type === 'hamm') return 0.54 - 0.46 * Math.cos(2 * Math.PI * r);
    return 0.42 - 0.5 * Math.cos(2 * Math.PI * r) + 0.08 * Math.cos(4 * Math.PI * r);
  }

  // Ideal Brick Wall
  function updateP31() {
    const wcPi = parseFloat(document.getElementById('p31Wc').value);
    document.getElementById('p31Badge').innerHTML = `&omega;c = ${wcPi.toFixed(1)}&pi;`;
    document.getElementById('p31EqMain').innerHTML = `h<sub>d</sub>[n] = sin(${wcPi.toFixed(1)}&pi; &middot; n) / (&pi; &middot; n) &nbsp;&nbsp;(Center h<sub>d</sub>[0] = ${wcPi.toFixed(1)})`;
    document.getElementById('p31EqSub').innerHTML = `Stretches forever (−∞ < n < +∞) — impossible to build without chopping!`;
    document.getElementById('p31DynCutoff').innerHTML = `<strong>Cutoff &omega;<sub>c</sub> = ${wcPi.toFixed(1)}&pi;:</strong> Passes all frequencies from 0 to ${wcPi.toFixed(1)}&pi;, kills everything above ${wcPi.toFixed(1)}&pi;.`;
    document.getElementById('p31DynEffect').innerHTML = wcPi < 0.4 ? `<strong>Narrow Passband:</strong> Sinc center peak is shorter (${wcPi.toFixed(1)}) and wider.` : (wcPi > 0.6 ? `<strong>Wide Passband:</strong> Sinc center peak is taller (${wcPi.toFixed(1)}) and narrower.` : `<strong>Half-Band Cutoff (0.5&pi;):</strong> Clean balanced sinc wave!`);
    drawP31();
  }
  function drawP31() {
    const res = setupCanvas(document.getElementById('canvasP31')); if (!res) return;
    const { ctx, w, h } = res, wcPi = parseFloat(document.getElementById('p31Wc').value), wc = wcPi * Math.PI;
    ctx.clearRect(0, 0, w, h);
    // Left: Ideal Brick Wall |Hd|, Right: Infinite sinc hd[n]
    const gX = 24, gW = w * 0.36, gT = 30, gB = h - 24, gH = gB - gT;
    ctx.fillStyle = '#415975'; ctx.font = 'bold 11px sans-serif';
    ctx.fillText('Dream Brick Wall |Hd(eʲω)|', gX, 18);
    ctx.fillText('Result: Infinite Sinc hd[n] (Never Ends!)', w * 0.46, 18);
    ctx.strokeStyle = '#b6cbe1'; ctx.beginPath(); ctx.moveTo(gX, gT); ctx.lineTo(gX, gB); ctx.lineTo(gX + gW, gB); ctx.stroke();
    const cutX = gX + wcPi * gW, topY = gT + 14;
    ctx.fillStyle = 'rgba(52,211,153,0.18)'; ctx.fillRect(gX, topY, cutX - gX, gB - topY);
    ctx.strokeStyle = '#00694e'; ctx.lineWidth = 3;
    ctx.beginPath(); ctx.moveTo(gX, topY); ctx.lineTo(cutX, topY); ctx.lineTo(cutX, gB); ctx.lineTo(gX + gW, gB); ctx.stroke();
    ctx.fillStyle = '#415975'; ctx.font = '10px monospace'; ctx.fillText('0', gX, gB + 14); ctx.fillText('ωc', cutX - 6, gB + 14); ctx.fillText('π', gX + gW - 4, gB + 14);

    // Right: sinc for n = -10..10
    const sX = w * 0.46, sW = w * 0.50, midY = h * 0.68, amp = h * 0.44;
    ctx.strokeStyle = '#b6cbe1'; ctx.lineWidth = 1; ctx.beginPath(); ctx.moveTo(sX, midY); ctx.lineTo(sX + sW, midY); ctx.stroke();
    for (let n = -10; n <= 10; n++) {
      const px = sX + ((n + 10) / 20) * sW, v = idealSinc(n + 10, 20, wc), py = midY - v * amp;
      ctx.strokeStyle = Math.abs(n) > 6 ? 'rgba(248,113,113,0.55)' : '#155ea5'; ctx.fillStyle = ctx.strokeStyle; ctx.lineWidth = 2;
      ctx.beginPath(); ctx.moveTo(px, midY); ctx.lineTo(px, py); ctx.stroke();
      ctx.beginPath(); ctx.arc(px, py, 3, 0, Math.PI * 2); ctx.fill();
    }
    ctx.fillStyle = '#b42332'; ctx.font = 'bold 10px sans-serif'; ctx.fillText('← goes to -∞', sX, h - 8); ctx.fillText('goes to +∞ →', sX + sW - 72, h - 8);
    document.getElementById('p31Caption').innerHTML = `<span>Brick-wall cutoff = ${wcPi.toFixed(1)}π</span><span>Infinite tails → must chop with a Window!</span>`;
  }

  // Rectangular Chop & Gibbs Phenomenon
  function updateP32() {
    const N = parseInt(document.getElementById('p32N').value, 10), M = N - 1;
    document.getElementById('p32Badge').textContent = `N = ${N}`;
    document.getElementById('p32EqMain').innerHTML = `h[n] = h<sub>d</sub>[n] for 0 &le; n &le; ${M} &nbsp;|&nbsp; Order M = ${M}`;
    document.getElementById('p32EqSub').innerHTML = `Sharp scissor cut (Rectangular Window) at length N = ${N}`;
    document.getElementById('p32DynN').innerHTML = `<strong>Current Length (N = ${N}):</strong> Transition cliff width &Delta;&omega; &approx; ${(1.8 / N).toFixed(2)}&pi; (gets steeper as N grows!).`;
    document.getElementById('p32DynGibbs').innerHTML = `<strong>Gibbs Phenomenon:</strong> Notice the ~9% overshoot ripples near &omega;<sub>c</sub>—even at N = ${N}, the ripple height stays stuck!`;
    drawP32();
  }
  function drawP32() {
    const res = setupCanvas(document.getElementById('canvasP32')); if (!res) return;
    const { ctx, w, h } = res, N = parseInt(document.getElementById('p32N').value, 10), M = N - 1, wc = 0.5 * Math.PI;
    ctx.clearRect(0, 0, w, h);
    const taps = Array.from({ length: N }, (_, n) => idealSinc(n, M, wc));
    const gX = 38, gW = w - 58, gT = 28, gB = h - 26, gH = gB - gT;
    ctx.fillStyle = '#415975'; ctx.font = 'bold 11px sans-serif';
    ctx.fillText('Dashed = Ideal Brick Wall  |  Green = Chopped FIR Magnitude |H(eʲω)| (Linear Scale)', gX, 17);
    ctx.strokeStyle = '#b6cbe1'; ctx.beginPath(); ctx.moveTo(gX, gT); ctx.lineTo(gX, gB); ctx.lineTo(gX + gW, gB); ctx.stroke();
    // Ideal dashed brick wall
    const y1 = gB - (1.0 / 1.25) * gH, midX = gX + gW * 0.5;
    ctx.strokeStyle = 'rgba(148,163,184,0.5)'; ctx.setLineDash([5, 4]); ctx.lineWidth = 1.6;
    ctx.beginPath(); ctx.moveTo(gX, y1); ctx.lineTo(midX, y1); ctx.lineTo(midX, gB); ctx.lineTo(gX + gW, gB); ctx.stroke(); ctx.setLineDash([]);
    // Actual |H(e^jw)|
    ctx.strokeStyle = '#00694e'; ctx.lineWidth = 2.6; ctx.beginPath();
    const Np = 180;
    for (let i = 0; i <= Np; i++) {
      const om = (i / Np) * Math.PI; let re = 0, im = 0;
      taps.forEach((v, k) => { re += v * Math.cos(om * k); im -= v * Math.sin(om * k); });
      const mag = Math.hypot(re, im), px = gX + (i / Np) * gW, py = gB - (mag / 1.25) * gH;
      i === 0 ? ctx.moveTo(px, py) : ctx.lineTo(px, py);
    }
    ctx.stroke();
    // Gibbs callout
    ctx.fillStyle = '#b42332'; ctx.font = 'bold 10.5px sans-serif'; ctx.fillText('~9% Gibbs Ripples!', midX - 108, y1 - 12);
    ctx.fillStyle = '#415975'; ctx.font = '10px monospace'; ctx.fillText('0', gX, gB + 14); ctx.fillText('ωc = 0.5π', midX - 24, gB + 14); ctx.fillText('π', gX + gW - 4, gB + 14);
    document.getElementById('p32Caption').innerHTML = `<span>Taps N = ${N} (Cliff narrows!)</span><span style="color:#b42332">Gibbs Ripple Peak: STILL ~9% (−21 dB)</span>`;
  }

  // Smooth Window Shapes
  let p33Win = 'rect';
  function setP33Win(wType) {
    p33Win = wType;
    const N = parseInt(document.getElementById('p33N').value, 10), M = N - 1;
    document.getElementById('p33Badge').textContent = `N = ${N}`;
    document.getElementById('p33EqN').textContent = N;
    document.getElementById('p33EqM').textContent = M;
    ['Rect','Hann','Hamm','Black'].forEach(k => {
      const m = k.toLowerCase();
      document.getElementById('w33Btn' + k).className = (m === wType) ? 'experiment__action experiment__action--primary' : 'experiment__action';
    });
    const info = {
      rect: { eq: 'w[n] = 1  (Abrupt Scissor Cut)', sub: `Drops straight from 1 to 0 at n = 0 and n = ${M} → Causes loud Gibbs ripples`, d: `<strong>Rectangular (N = ${N}):</strong> Keeps 100% of all ${N} taps equally, then chops abruptly.`, e: '<strong>Result:</strong> Sharpest cliff, worst stopband ripples (−21 dB).' },
      hann: { eq: `w[n] = 0.5 − 0.5 cos(2πn / ${M})`, sub: 'Smooth cosine bell touching 0 at both ends', d: `<strong>Hanning (N = ${N}):</strong> Gently fades all ${N} taps down to 0 at both ends.`, e: '<strong>Result:</strong> Cuts stopband noise down to −44 dB!' },
      hamm: { eq: `w[n] = 0.54 − 0.46 cos(2πn / ${M})`, sub: 'Optimized bell (leaves tiny 0.08 pedestal to cancel first sidelobe!)', d: `<strong>Hamming (N = ${N}):</strong> Specifically tuned to cancel the biggest Gibbs ripple!`, e: '<strong>Result:</strong> Very quiet −53 dB floor with moderate cliff width!' },
      black: { eq: `w[n] = 0.42 − 0.5 cos(2πn/${M}) + 0.08 cos(4πn/${M})`, sub: 'Extra-smooth double-cosine bell', d: `<strong>Blackman (N = ${N}):</strong> Ultra-gentle fade to zero across ${N} taps.`, e: '<strong>Result:</strong> Ultra-quiet −74 dB noise floor, at the cost of a wider cliff!' }
    }[wType];
    document.getElementById('p33EqMain').textContent = info.eq;
    document.getElementById('p33EqSub').textContent = info.sub;
    document.getElementById('p33DynWin').innerHTML = info.d;
    document.getElementById('p33DynEffect').innerHTML = info.e;
    drawP33();
  }
  function drawP33() {
    const res = setupCanvas(document.getElementById('canvasP33')); if (!res) return;
    const { ctx, w, h } = res, N = parseInt(document.getElementById('p33N').value, 10), M = N - 1, wc = 0.5 * Math.PI;
    ctx.clearRect(0, 0, w, h);
    const padL = 36, padR = 24, sx = (w - padL - padR) / M;
    const yT = h * 0.42, ampT = h * 0.28, yB = h * 0.80, ampB = h * 0.28;
    ctx.fillStyle = '#415975'; ctx.font = 'bold 11px sans-serif';
    ctx.fillText('Window Shape w[n] (Bell Taper)', padL, 17);
    ctx.fillText('Final Windowed Filter h[n] = hd[n] · w[n]', padL, h * 0.54);
    ctx.strokeStyle = '#b6cbe1'; [yT, yB].forEach(ay => { ctx.beginPath(); ctx.moveTo(padL - 8, ay); ctx.lineTo(w - padR + 8, ay); ctx.stroke(); });
    for (let n = 0; n < N; n++) {
      const px = padL + n * sx, wv = winVal(p33Win, n, N), hv = idealSinc(n, M, wc) * wv;
      ctx.strokeStyle = '#894800'; ctx.fillStyle = '#894800'; ctx.lineWidth = 2.2;
      ctx.beginPath(); ctx.moveTo(px, yT); ctx.lineTo(px, yT - wv * ampT); ctx.stroke();
      ctx.beginPath(); ctx.arc(px, yT - wv * ampT, 3.2, 0, Math.PI * 2); ctx.fill();
      ctx.strokeStyle = '#00694e'; ctx.fillStyle = '#00694e';
      ctx.beginPath(); ctx.moveTo(px, yB); ctx.lineTo(px, yB - hv * ampB * 1.6); ctx.stroke();
      ctx.beginPath(); ctx.arc(px, yB - hv * ampB * 1.6, 3.2, 0, Math.PI * 2); ctx.fill();
    }
    document.getElementById('p33Caption').innerHTML = `<span>Window: ${p33Win.toUpperCase()}</span><span>Notice edges taper smoothly to 0!</span>`;
  }

  // Trade-Off Lab (dB Plot!)
  function updateP34() {
    const N = parseInt(document.getElementById('p34N').value, 10), wType = document.getElementById('p34Win').value;
    document.getElementById('p34Badge').textContent = `N = ${N}`;
    const specs = {
      rect: { name: 'Rectangular', c: 1.8, att: -21 },
      hann: { name: 'Hanning', c: 6.2, att: -44 },
      hamm: { name: 'Hamming', c: 6.6, att: -53 },
      black: { name: 'Blackman', c: 11.0, att: -74 }
    }[wType];
    const tbw = (specs.c / N).toFixed(2);
    document.getElementById('p34EqMain').innerHTML = `Transition Width &Delta;&omega; &approx; <strong style="color:#894800">${tbw}&pi;</strong> &nbsp;|&nbsp; Stopband Floor &approx; <strong style="color:#00694e">${specs.att} dB</strong>`;
    document.getElementById('p34EqSub').innerHTML = `Window: ${specs.name} | Length N = ${N} (Order M = ${N - 1})`;
    document.getElementById('p34DynTrade').innerHTML = `<strong>Current Trade-Off (${specs.name}, N=${N}):</strong> Transition width = <strong>${tbw}&pi;</strong>; stopband noise crushed to <strong>${specs.att} dB</strong>.`;
    document.getElementById('p34DynFix').innerHTML = N < 25 ? `<strong>Tip:</strong> Click <strong>+</strong> to increase N—watch the cliff get narrower while keeping the ${specs.att} dB quiet floor!` : `<strong>Sharp &amp; Quiet!</strong> Larger N (${N}) delivers a much steeper drop-off!`;
    drawP34();
  }
  function drawP34() {
    const res = setupCanvas(document.getElementById('canvasP34')); if (!res) return;
    const { ctx, w, h } = res, N = parseInt(document.getElementById('p34N').value, 10), M = N - 1, wType = document.getElementById('p34Win').value, wc = 0.5 * Math.PI;
    ctx.clearRect(0, 0, w, h);
    const taps = Array.from({ length: N }, (_, n) => idealSinc(n, M, wc) * winVal(wType, n, N));
    const gX = 46, gW = w - 64, gT = 26, gB = h - 26, gH = gB - gT;
    ctx.fillStyle = '#415975'; ctx.font = 'bold 11px sans-serif';
    ctx.fillText('Magnitude Response in dB: 20 log₁₀ |H(eʲω)| (0 dB down to −90 dB)', gX, 16);
    // Horizontal dB grid lines
    [0, -20, -40, -60, -80].forEach(db => {
      const y = gT + (-db / 90) * gH;
      ctx.strokeStyle = '#e5effa'; ctx.lineWidth = 1; ctx.beginPath(); ctx.moveTo(gX, y); ctx.lineTo(gX + gW, y); ctx.stroke();
      ctx.fillStyle = '#516781'; ctx.font = '9.5px monospace'; ctx.fillText(`${db}dB`, 6, y + 3);
    });
    // Cutoff vertical guide
    const cutX = gX + gW * 0.5;
    ctx.strokeStyle = 'rgba(251,191,36,0.4)'; ctx.setLineDash([4, 4]); ctx.beginPath(); ctx.moveTo(cutX, gT); ctx.lineTo(cutX, gB); ctx.stroke(); ctx.setLineDash([]);
    // Plot dB curve
    ctx.strokeStyle = '#00694e'; ctx.lineWidth = 2.6; ctx.beginPath();
    const Np = 200;
    for (let i = 0; i <= Np; i++) {
      const om = (i / Np) * Math.PI; let re = 0, im = 0;
      taps.forEach((v, k) => { re += v * Math.cos(om * k); im -= v * Math.sin(om * k); });
      const db = Math.max(-90, 20 * Math.log10(Math.max(1e-5, Math.hypot(re, im))));
      const px = gX + (i / Np) * gW, py = gT + (-db / 90) * gH;
      i === 0 ? ctx.moveTo(px, py) : ctx.lineTo(px, py);
    }
    ctx.stroke();
    ctx.fillStyle = '#415975'; ctx.font = '10px monospace'; ctx.fillText('0', gX, gB + 14); ctx.fillText('ωc=0.5π', cutX - 20, gB + 14); ctx.fillText('π', gX + gW - 4, gB + 14);
    document.getElementById('p34Caption').innerHTML = `<span>Lower stopband curve = quieter noise!</span><span>Steeper drop at 0.5π = narrower transition band!</span>`;
  }

  // Worked Example (M=4, L=5, wc=pi/2)
  let p35Win = 'rect';
  function setP35Win(wType) {
    p35Win = wType;
    document.getElementById('p35BtnRect').className = wType === 'rect' ? 'experiment__action experiment__action--primary' : 'experiment__action';
    document.getElementById('p35BtnHamm').className = wType === 'hamm' ? 'experiment__action experiment__action--primary' : 'experiment__action';
    const tbody = document.getElementById('p35Tbody');
    tbody.innerHTML = '';
    const taps = [];
    for (let n = 0; n < 5; n++) {
      const hd = idealSinc(n, 4, Math.PI / 2);
      const wv = winVal(wType, n, 5);
      const hn = hd * wv;
      taps.push(hn);
      tbody.innerHTML += `<tr><td><strong>${n}</strong></td><td>${hd.toFixed(3)}</td><td>${wv.toFixed(3)}</td><td><strong style="color:#00694e">${hn.toFixed(3)}</strong></td></tr>`;
    }
    drawP35(taps);
    document.getElementById('p35Caption').innerHTML = `<span>Symmetric: h[0]=h[4], h[1]=h[3]</span><span>Group Delay τg = 2 samples</span>`;
  }
  function drawP35(taps) {
    const res = setupCanvas(document.getElementById('canvasP35')); if (!res) return;
    const { ctx, w, h } = res; ctx.clearRect(0, 0, w, h);
    const gX = 36, gW = w - 54, gT = 18, gB = h - 22, gH = gB - gT;
    ctx.strokeStyle = '#b6cbe1'; ctx.beginPath(); ctx.moveTo(gX, gT); ctx.lineTo(gX, gB); ctx.lineTo(gX + gW, gB); ctx.stroke();
    ctx.strokeStyle = '#155ea5'; ctx.lineWidth = 2.6; ctx.beginPath();
    const Np = 100;
    for (let i = 0; i <= Np; i++) {
      const om = (i / Np) * Math.PI; let re = 0, im = 0;
      taps.forEach((v, k) => { re += v * Math.cos(om * k); im -= v * Math.sin(om * k); });
      const mag = Math.hypot(re, im), px = gX + (i / Np) * gW, py = gB - (mag / 1.2) * gH;
      i === 0 ? ctx.moveTo(px, py) : ctx.lineTo(px, py);
    }
    ctx.stroke();
    ctx.fillStyle = '#415975'; ctx.font = '10px monospace'; ctx.fillText('0', gX, gB + 13); ctx.fillText('π/2', gX + gW / 2 - 8, gB + 13); ctx.fillText('π', gX + gW - 4, gB + 13);
  }

  // ==================== PART 6: FIR VS IIR () ====================
  let p37View = 'fir';
  function setP37View(v) {
    p37View = v;
    document.getElementById('p37BtnFir').className = v === 'fir' ? 'experiment__action experiment__action--primary' : 'experiment__action';
    document.getElementById('p37BtnIir').className = v === 'iir' ? 'experiment__action experiment__action--primary' : 'experiment__action';
    updateP37();
  }
  function updateP37() {
    const lvl = parseInt(document.getElementById('p37Sharp').value, 10);
    const firM = [0, 10, 20, 34, 54, 80][lvl];
    const iirM = [0, 2, 3, 4, 6, 8][lvl];
    document.getElementById('p37Badge').textContent = `Lvl ${lvl}/5`;
    document.getElementById('p37LvlTxt').textContent = lvl;
    if (p37View === 'fir') {
      document.getElementById('p37EqMain').innerHTML = `FIR: Needs <strong>Order M = ${firM}</strong> (${firM + 1} taps) &rarr; <strong style="color:#00694e">Flat Delay (${firM/2} samples)!</strong>`;
      document.getElementById('p37EqSub').innerHTML = `Compare with IIR: IIR only needs Order M = ${iirM} for this same cutoff sharpness!`;
    } else {
      document.getElementById('p37EqMain').innerHTML = `IIR: Only <strong>Order M = ${iirM}</strong> (~${2*iirM+1} mults) &rarr; <strong style="color:#b42332">Curved Delay Spike!</strong>`;
      document.getElementById('p37EqSub').innerHTML = `Compare with FIR: FIR needs Order M = ${firM} (${Math.round((firM+1)/(2*iirM+1))}× more multiplies!), but has zero phase distortion.`;
    }
    drawP37();
  }
  function drawP37() {
    const res = setupCanvas(document.getElementById('canvasP37')); if (!res) return;
    const { ctx, w, h } = res, lvl = parseInt(document.getElementById('p37Sharp').value, 10);
    const firM = [0, 10, 20, 34, 54, 80][lvl];
    const iirM = [0, 2, 3, 4, 6, 8][lvl];
    ctx.clearRect(0, 0, w, h);
    const gX = 44, gW = w - 62, gT = 28, gB = h - 26, gH = gB - gT;
    ctx.fillStyle = '#415975'; ctx.font = 'bold 11px sans-serif';
    ctx.fillText(p37View === 'fir' ? `FIR Group Delay τg(ω): Perfectly Flat at ${firM/2} Samples (Zero Shape Distortion!)` : `IIR Group Delay τg(ω): Sharp Phase Spike Near ωc (Warps Waveform Shape!)`, gX, 17);
    ctx.strokeStyle = '#b6cbe1'; ctx.beginPath(); ctx.moveTo(gX, gT); ctx.lineTo(gX, gB); ctx.lineTo(gX + gW, gB); ctx.stroke();
    ctx.strokeStyle = p37View === 'fir' ? '#00694e' : '#894800'; ctx.lineWidth = 3; ctx.beginPath();
    const Np = 120;
    for (let i = 0; i <= Np; i++) {
      const r = i / Np, px = gX + r * gW;
      const firNorm = 0.15 + (firM / 80) * 0.72;
      const iirPeak = 0.25 + (lvl / 5) * 0.68;
      let val = p37View === 'fir' ? firNorm : (0.12 + iirPeak * Math.exp(-Math.pow((r - 0.48) / (0.14 - lvl * 0.015), 2)));
      const py = gB - val * gH;
      i === 0 ? ctx.moveTo(px, py) : ctx.lineTo(px, py);
    }
    ctx.stroke();
    ctx.fillStyle = '#415975'; ctx.font = '10px monospace'; ctx.fillText('0', gX, gB + 14); ctx.fillText('ωc', gX + gW * 0.48 - 6, gB + 14); ctx.fillText('π', gX + gW - 4, gB + 14);
    document.getElementById('p37Caption').innerHTML = p37View === 'fir' ? `<span>FIR Order M = ${firM} | Linear Phase ✓</span><span>Always BIBO Stable ✓</span>` : `<span>IIR Order M = ${iirM} | Ultra-Low Power ✓</span><span style="color:#894800">Nonlinear Phase Spike!</span>`;
  }

  function checkScen(btn, sid, ok) {
    btn.parentElement.querySelectorAll('.knowledge_check__answer').forEach(b => b.classList.remove('knowledge_check__answer--correct', 'knowledge_check__answer--incorrect'));
    btn.classList.add(ok ? 'knowledge_check__answer--correct' : 'knowledge_check__answer--incorrect');
    const fb = document.getElementById('fb-' + sid);
    fb.style.color = ok ? '#00694e' : '#b42332';
    const msgs = {
      s1: ok ? 'Spot on! Medical ECG requires exact linear phase so the QRS heartbeat shape is never distorted.' : 'Careful! IIR nonlinear phase can warp the ECG QRS spike and mislead doctors—pick FIR!',
      s2: ok ? 'Exactly right! IIR gives sharp filtering with very few multipliers, saving years of coin-cell battery.' : 'FIR would need too many multipliers and drain the tiny battery—IIR wins when phase doesn’t matter!',
      s3: ok ? 'Correct! FIR guarantees exact linear phase and zero quantization limit cycles.' : 'IIR has nonlinear phase and can suffer from quantization limit cycles—FIR is safer here!',
      s4: ok ? 'Great call! IIR achieves razor-sharp cutoffs with minimal delay (latency) and tiny chip memory.' : 'A sharp low-frequency FIR filter needs a huge N (long latency)—IIR is ideal for ultra-low latency!'
    };
    fb.textContent = msgs[sid];
  }

  // ==================== QUIZZES ====================
  function checkQuiz(btn, qid, ok){
    btn.parentElement.querySelectorAll('.knowledge_check__answer').forEach(b=>b.classList.remove('knowledge_check__answer--correct','knowledge_check__answer--incorrect'));
    btn.classList.add(ok?'knowledge_check__answer--correct':'knowledge_check__answer--incorrect');
    const fb=document.getElementById('fb-'+qid); fb.style.color=ok?'#00694e':'#b42332';
    if(qid==='c1') fb.textContent=ok?'Correct! Finite h[n] and all poles at z=0 guarantee BIBO stability.':'Remember FIR has no feedback and all poles sit safely at z=0!';
    if(qid==='c2') fb.textContent=ok?'Spot on! A zero on the unit circle mutes that frequency to 0.':'Hint: Zeros on the unit circle act as Frequency Mute Buttons!';
  }

  const finalAns = {};
  function checkFinal(btn, qid, ok) {
    btn.parentElement.querySelectorAll('.knowledge_check__answer').forEach(b => b.classList.remove('knowledge_check__answer--correct', 'knowledge_check__answer--incorrect'));
    btn.classList.add(ok ? 'knowledge_check__answer--correct' : 'knowledge_check__answer--incorrect');
    finalAns[qid] = ok;
    const score = Object.values(finalAns).filter(Boolean).length;
    document.getElementById('finalScore').textContent = `Score: ${score} / 6`;
    const fb = document.getElementById('fb-' + qid); fb.style.color = ok ? '#00694e' : '#b42332';
    const msgs = {
      f1: ok ? 'Correct! N−1=4 delays, N=5 mults, N−1=4 adders.' : 'Remember: Delays = N−1, Mults = N, Adders = N−1.',
      f2: ok ? 'Correct! Both time & Z-plane proofs guarantee stability.' : 'Hint: FIR has zero output feedback!',
      f3: ok ? 'Correct! τg = M/2 = 6/2 = 3 samples.' : 'Remember: τg = M/2 = (L−1)/2.',
      f4: ok ? 'Correct! Type II locks ω = π at 0.' : 'Hint: Type I has no locked knobs!',
      f5: ok ? 'Correct! Classic windowing trade-off.' : 'Smoother windows quiet the floor (−74 dB) but widen the cliff!',
      f6: ok ? 'Correct! FIR preserves waveform shape.' : 'Hint: ECG needs exact linear phase!'
    };
    fb.textContent = msgs[qid];
  }

  // ==================== REDRAW & MASTER LOOP ====================
  function redrawCurrent(){
    const map = {
      1:drawP2, 2:drawP3, 3:drawP4, 4:drawP5, 5:drawP6, 6:drawP7, 8:drawP9,
      10:drawP11, 11:drawP12, 12:drawP13, 13:drawP14, 14:drawP15,
      16:drawP17, 17:drawP18, 18:drawP19, 19:drawP20, 20:drawP21, 21:drawP22,
      22:drawP23, 24:updateP25, 25:updateP26, 26:updateP27, 27:updateP28, 28:()=>setCmpType(cmpType),
      30:drawP31, 31:drawP32, 32:drawP33, 33:drawP34, 34:()=>setP35Win(p35Win), 36:drawP37
    };
    if(map[currentSlide]) map[currentSlide]();
  }

  function loop(ts){
    if(currentSlide===1){ p2Phase+=0.14; drawP2(); }
    if(currentSlide===2 && p3Playing && ts-p3Last>1200){ p3Last=ts; p3Tick++; drawP3(); }
    if(currentSlide===3){ p4Pour=(p4Pour+0.012)%1; drawP4(); }
    if(currentSlide===4 && p5Playing && ts-p5Last>900){ p5Last=ts; p5CurN=(p5CurN+1)%p5Len; drawP5(); }
    if(currentSlide===5 && p6Anim){ p6Prog+=0.022; if(p6Prog>=1){p6Prog=1;p6Anim=false;} drawP6(); }
    if(currentSlide===6){ p7Pos=(p7Pos+0.008)%1; drawP7(); }
    if(currentSlide===8 && p9Playing){ p9Phase+=0.032; if(p9Phase>=1) advP9(); drawP9(); }
    if(currentSlide===10 && ts-p11Last>260){ p11Last=ts; p11Step=(p11Step+1)%22; drawP11(); }
    if(currentSlide===12){ p13Glow+=0.02; drawP13(); }
    if(currentSlide===13){ p14Pulse+=0.06; drawP14(); }
    if(currentSlide===14){ p15Sweep=(p15Sweep+0.015)%(Math.PI*2); drawP15(); }
    if(currentSlide===16){ p17T+=0.03; drawP17(); }
    if(currentSlide===19){ p20Ang=0.3+0.9*(0.5+0.5*Math.sin(ts*0.0012)); drawP20(); }
    requestAnimationFrame(loop);
  }

  // Initialize all interactive pages
  updateP2(); updateP3(); updateP4(); updateP5(); updateP6(false); updateP7();
  updateP9(true); updateP11Text(); updateP12(); updateP13(); updateP14(); updateP15();
  updateP17(); updateP18(); updateP19(); updateP20(); updateP21(); updateP22();
  setP23Lock('none'); updateP25(); updateP26(); updateP27(); updateP28(); setCmpType(1);
  updateP31(); updateP32(); setP33Win('rect'); updateP34(); setP35Win('rect'); setP37View('fir');

  window.addEventListener('resize', redrawCurrent);
  requestAnimationFrame(loop);

;(()=>{
 const titles=SLIDE_DATA.map(s=>s.focus);
 const frame=LectureFrame.mount({labels:titles,fingerprints:SLIDE_DATA.map(s=>s.slide_fp)});
 const name=document.title;
 window.SeamlessApp={total:titles.length,titles,
 captureInitialPreviews(){return Array.from(slides,s=>{
   const p=dspStage.cloneNode(false);p.removeAttribute('id');
   const deck=document.createElement('div');deck.className='dsp_lesson__topics';p.append(deck);
   const copy=s.cloneNode(true);copy.classList.add('dsp_lesson__topic--active');deck.append(copy);
   p.querySelectorAll('[id]').forEach(el=>el.removeAttribute('id'));
   return p;
 })},
 syncRoute(){
   const i=frame.index(),s=SLIDE_DATA[i];
   frame.update(i,{heading:SLIDE_HEADINGS[i],docTitle:name+' — '+(i+1)});
   document.body.dataset.slide=i+1;
   dspStage.dataset.slideId=s.slide_id;dspStage.dataset.slideFp=s.slide_fp;
   activateSource(i);
 }};
})();

  // D48: CSS may ellipsize a long frame title on compact viewports; retain
  // the full route title as its native accessible tooltip.
  (() => {
    const syncTitle = () => document.querySelectorAll('.topbar a.brand').forEach((brand) => {
      const label = Array.from(brand.children, el => el.textContent.trim()).join(' — ');
      if (label) brand.title = label;
    });
    new MutationObserver(syncTitle).observe(document.documentElement, { childList: true, characterData: true, subtree: true });
    document.addEventListener('DOMContentLoaded', syncTitle);
    syncTitle();
  })();
