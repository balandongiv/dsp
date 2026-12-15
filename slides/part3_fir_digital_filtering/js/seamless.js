(()=>{'use strict';
const app=window.SeamlessApp;
if(!app||!app.total)throw new Error('Seamless deck renderer is incomplete');
const families=[{"from": 1, "to": 1, "label": "Overview", "bg": ["#F2F6FB", "#E8F0F9"], "accent": "#1E5FA8"}, {"from": 2, "to": 10, "label": "1. Build the Machine", "bg": ["#EAF2FC", "#E2EDFA"], "accent": "#1A64B2"}, {"from": 11, "to": 16, "label": "2. Stability & H(z)", "bg": ["#EAF5F8", "#E2EFF6"], "accent": "#08717D"}, {"from": 17, "to": 22, "label": "3. Linear Phase & Symmetry", "bg": ["#EFF3FA", "#E5EEF8"], "accent": "#245D96"}, {"from": 23, "to": 30, "label": "4. Magnitude Constraints & 4 Types", "bg": ["#E8F1FA", "#E0ECF8"], "accent": "#1769A6"}, {"from": 31, "to": 36, "label": "5. Lowpass Design (Windowing)", "bg": ["#EAF5F2", "#E2EFF2"], "accent": "#0B7377"}, {"from": 37, "to": 40, "label": "6. FIR vs. IIR & Mastery", "bg": ["#EDF2F9", "#E4EDF7"], "accent": "#A94A0D"}];
const familyOf=n=>families.find(f=>n>=f.from&&n<=f.to);
const route=()=>{const m=location.hash.match(/slide\/(\d+)/);return Math.max(1,Math.min(app.total,m?+m[1]:1))};
const stage=document.getElementById('stage'),frame=document.querySelector('.slide-frame');
const posters=app.captureInitialPreviews();
stage.classList.add('lecture__content');
const track=document.createElement('div');track.id='seam-track';track.setAttribute('aria-label','fir digital filtering');
const sections=[];
for(let n=1;n<=app.total;n++){
 const family=familyOf(n),section=document.createElement('section');section.className='lecture__slide';section.dataset.pos=String(n);section.dataset.family=String(families.indexOf(family)+1);
 section.dataset.variant=(n-family.from)%2?'B':'A';section.style.setProperty('--seam-slide-bg',family.bg[(n-family.from)%2]);section.style.setProperty('--section-accent',family.accent);
 section.setAttribute('aria-label',`Slide ${n} of ${app.total}: ${app.titles[n-1]}`);
 if(n===family.from&&n!==1)section.classList.add('lecture__slide--opener');
 const surface=document.createElement('div');surface.className='lecture__material';
 const viewport=document.createElement('div');viewport.className='lecture__viewport';
 const previewCanvas=document.createElement('div');previewCanvas.className='lecture__canvas lecture__canvas--preview';previewCanvas.inert=true;previewCanvas.setAttribute('aria-hidden','true');
 if(posters[n-1]){const poster=posters[n-1];poster.classList.add('lecture__preview');previewCanvas.append(poster)}
 else{const poster=document.createElement('div');poster.className='lecture__embed_notice';poster.textContent=`${n} / ${app.total} · Embedded interactive content`;previewCanvas.append(poster)}
 const liveCanvas=document.createElement('div');liveCanvas.className='lecture__canvas lecture__canvas--interactive';
 viewport.append(previewCanvas,liveCanvas);surface.append(viewport);section.append(surface);track.append(section);sections.push(section);
}
document.body.append(track);
const artNav=frame.querySelector('.art-nav');
const home=frame.querySelector('#home');artNav.prepend(home);
const counter=artNav.querySelector('#slide-number');
const headerPrev=artNav.querySelector('#prev'),headerNext=artNav.querySelector('#next');
counter.removeAttribute('aria-hidden');
headerPrev.setAttribute('aria-label','Previous slide');headerNext.setAttribute('aria-label','Next slide');
const progress=document.createElement('div');progress.id='seam-progress';progress.setAttribute('role','progressbar');progress.setAttribute('aria-valuemin','0');progress.setAttribute('aria-valuemax','100');progress.setAttribute('aria-label','Slide progress');
const fill=document.createElement('div');fill.id='seam-progress-fill';progress.append(fill);
document.body.append(progress);
const toc=frame.querySelector('#toc');
const familyNav=document.createElement('nav');familyNav.className='lecture__topics';familyNav.setAttribute('aria-label','Topics');
families.forEach(f=>{const link=document.createElement('a');link.href=`#/slide/${f.from}`;link.textContent=`${f.label} · ${f.from}–${f.to}`;link.addEventListener('click',()=>{toc.hidden=true;frame.querySelector('#home').setAttribute('aria-expanded','false')});familyNav.append(link)});
toc.querySelector('ol').before(familyNav);
// Task 15: opening the TOC focuses the current entry, and that focus scroll
// can leave the top row of the panel cut at its top edge.  After
// the open handler has run, align the first visible row to the panel's top
// edge (scrolled rows show through the padding, so that edge is the clip) so
// it starts fully visible; the focused entry stays in view.
home.addEventListener('click',()=>requestAnimationFrame(()=>{
 if(toc.hidden||!toc.scrollTop)return;
 const box=toc.getBoundingClientRect(),top=box.top+toc.clientTop;
 const rows=[...toc.querySelectorAll('button,h2,a,li:not(:has(a))')].filter(r=>r.getClientRects().length);
 const cut=rows.find(r=>{const b=r.getBoundingClientRect();return b.bottom>top+.5&&b.top<top-.5});
 if(!cut)return;
 const current=toc.querySelector('[aria-current]'),align=row=>toc.scrollTo({top:Math.max(0,toc.scrollTop-(top-row.getBoundingClientRect().top)),behavior:'instant'});
 align(cut);
 // If revealing the cut row would push the focused entry off the bottom,
 // align the next row instead (still a whole row at the top).
 const next=rows[rows.indexOf(cut)+1];
 if(next&&current&&current.getBoundingClientRect().bottom>box.bottom-toc.clientTop)align(next);
}));
let active=0,scheduled=false,navigationPending=false,navigationTarget=0;
const reduced=matchMedia('(prefers-reduced-motion: reduce)');
const setHash=(n,push=false)=>{
 const hash=window.SLIDE_DATA&&SLIDE_DATA[n-1]?'#/s/'+encodeURIComponent(SLIDE_DATA[n-1].slide_fp):`#/slide/${n}`;
 if(location.hash!==hash)history[push?'pushState':'replaceState'](null,'',hash);
};
const updateProgress=()=>{
 const max=track.scrollHeight-track.clientHeight;
 const percent=max>0?100*track.scrollTop/max:100;
 fill.style.width=`${percent}%`;
 progress.setAttribute('aria-valuenow',String(Math.round(percent)));
};
const activate=(n,hashMode='replace')=>{
 n=Math.max(1,Math.min(app.total,n));
 if(n===active)return;
 const previous=active,section=sections[n-1];
 section.querySelector('.lecture__canvas--interactive').append(stage);
 if(previous){sections[previous-1].classList.remove('lecture__slide--active');sections[previous-1].removeAttribute('aria-current')}
 section.classList.add('lecture__slide--active');section.setAttribute('aria-current','page');
 active=n;
 if(hashMode!=='none')setHash(n,hashMode==='push');
 app.syncRoute();
 counter.setAttribute('aria-label',`Slide ${n} of ${app.total}`);
 headerPrev.disabled=n===1;headerNext.disabled=n===app.total;
 const family=familyOf(n);
 document.documentElement.style.setProperty('--current-bg',family.bg[(n-family.from)%2]);
 document.documentElement.style.setProperty('--current-accent',family.accent);
};
const updateFromScroll=()=>{
 scheduled=false;
 const center=track.scrollTop+track.clientHeight/2;
 let n=sections.findIndex(s=>s.offsetTop+s.offsetHeight>center)+1;
 if(n<1)n=app.total;
 if(n!==active){activate(n,navigationPending?'push':'replace');navigationPending=false}
 updateProgress();
};
track.addEventListener('scroll',()=>{if(!scheduled){scheduled=true;requestAnimationFrame(updateFromScroll)}});
// Recheck the target after smooth navigation without snapping manual scrolls.
const settleNavigation=(smooth=true)=>{
 if(!navigationTarget)return;
 updateFromScroll();
 const top=sections[navigationTarget-1].offsetTop;
 if(Math.abs(track.scrollTop-top)>1){
  track.scrollTo({top,behavior:smooth&&!reduced.matches?'smooth':'instant'});
  if(!smooth||reduced.matches)requestAnimationFrame(()=>settleNavigation(false));
 }else navigationTarget=0;
};
track.addEventListener('scrollend',()=>settleNavigation());
for(const event of ['wheel','touchstart','pointerdown'])track.addEventListener(event,()=>{
 navigationTarget=0;navigationPending=false;
},{passive:true});
const scrollToSlide=(n,smooth=true)=>{
 n=Math.max(1,Math.min(app.total,n));
 navigationTarget=n;navigationPending=n!==active;
 track.scrollTo({top:sections[n-1].offsetTop,behavior:smooth&&!reduced.matches?'smooth':'instant'});
 if(!smooth||reduced.matches)requestAnimationFrame(()=>settleNavigation(false));
};
const fit=()=>{
 sections.forEach(section=>{
  const box=section.querySelector('.lecture__viewport');
  const scale=Math.min(box.clientWidth/innerWidth,box.clientHeight/innerHeight);
  section.style.setProperty('--seam-scale',String(Math.max(.1,scale)));
  section.style.setProperty('--seam-content-left',`${(box.clientWidth-innerWidth*scale)/2}px`);
 });
 track.scrollTo({top:sections[active-1].offsetTop,behavior:'instant'});
 updateProgress();
};
const go=(n,smooth=false)=>scrollToSlide(n,smooth);
artNav.addEventListener('click',e=>{
 const button=e.target.closest('#prev,#next');if(!button)return;
 e.preventDefault();e.stopImmediatePropagation();scrollToSlide(active+(button===headerNext?1:-1));
},true);
toc.addEventListener('click',e=>{
 const link=e.target.closest('a[href^="#/slide/"], a[href^="#/s/"]');if(!link)return;
 e.preventDefault();e.stopImmediatePropagation();
 toc.hidden=true;home.setAttribute('aria-expanded','false');
 scrollToSlide(link.hash.startsWith('#/s/')?SLIDE_DATA.findIndex(s=>s.slide_fp===decodeURIComponent(link.hash.slice(4)))+1:Number(link.hash.match(/\d+$/)?.[0]));
},true);
document.addEventListener('keydown',e=>{
 const t=e.target instanceof Element?e.target:null;
 if(!['ArrowRight','ArrowLeft','PageDown','PageUp','Home','End'].includes(e.key))return;
 if(document.querySelector('dialog[open]')||(t&&t.closest('input,textarea,select,[contenteditable],#toc')))return;
 e.preventDefault();e.stopImmediatePropagation();
 if(e.key==='ArrowRight'||e.key==='PageDown')scrollToSlide(active+1);
 if(e.key==='ArrowLeft'||e.key==='PageUp')scrollToSlide(active-1);
 if(e.key==='Home')scrollToSlide(1);
 if(e.key==='End')scrollToSlide(app.total);
},true);
const externalRoute=()=>{navigationTarget=0;navigationPending=false;const n=route();activate(n,'none');scrollToSlide(n,false)};
window.addEventListener('hashchange',()=>queueMicrotask(externalRoute));
window.addEventListener('popstate',()=>queueMicrotask(externalRoute));
window.addEventListener('resize',fit);
document.body.classList.add('lecture__presentation');
activate(route());fit();scrollToSlide(route(),false);
window.SeamlessDeck={sections,track,go,fit,updateProgress};
})();
