/* Lecture frame master v1.1.0 */
(()=>{'use strict';
const FRAME_HTML = `<svg class="mobile-top" viewBox="0 0 1002 40" preserveAspectRatio="none" aria-hidden="true"><defs>
<!-- Original is a left-to-right transition, not a single flat blue. -->
<linearGradient id="top-topBlue" x1="0" y1="0" x2="1" y2="0" gradientUnits="objectBoundingBox">
<stop offset="0%" stop-color="#26367d"/><stop offset="24%" stop-color="#2c4b9d"/><stop offset="70%" stop-color="#3571d5"/><stop offset="100%" stop-color="#3571d5"/>
</linearGradient>
<linearGradient id="top-bottomBlue" x1="0" y1="0" x2="1" y2="0">
<stop offset="0%" stop-color="#26367d"/><stop offset="52%" stop-color="#3264c1"/><stop offset="100%" stop-color="#3571d5"/>
</linearGradient>
<linearGradient id="top-leftTab" x1="0" y1="0" x2="1" y2="0">
<stop offset="0%" stop-color="#26367d"/><stop offset="100%" stop-color="#304a9c"/>
</linearGradient>
<linearGradient id="top-lowerHighlight" x1="0" y1="0" x2="0" y2="1">
<stop offset="0%" stop-color="#3571d5"/><stop offset="100%" stop-color="#a1b8e2"/>
</linearGradient>
</defs>
<path d="M0 0 H600 L608 10 H0 Z" fill="url(#top-topBlue)"/>
<path d="M0 0 H600 L608 10" fill="none" stroke="#16374a" stroke-width=".8"/>
<path d="M612 0 H1002 V39 H878 C868 39 860 35 852 28 L840 15 C836 10 833 9 827 9 H622 Z" fill="#838786"/>
<path d="M976 9 H1002 V24 H976 L969 17 Z" fill="#bfc0c0"/></svg>
<svg class="mobile-bottom" viewBox="0 510 1002 42" preserveAspectRatio="none" aria-hidden="true"><defs>
<!-- Original is a left-to-right transition, not a single flat blue. -->
<linearGradient id="bottom-topBlue" x1="0" y1="0" x2="1" y2="0" gradientUnits="objectBoundingBox">
<stop offset="0%" stop-color="#26367d"/><stop offset="24%" stop-color="#2c4b9d"/><stop offset="70%" stop-color="#3571d5"/><stop offset="100%" stop-color="#3571d5"/>
</linearGradient>
<linearGradient id="bottom-bottomBlue" x1="0" y1="0" x2="1" y2="0">
<stop offset="0%" stop-color="#26367d"/><stop offset="52%" stop-color="#3264c1"/><stop offset="100%" stop-color="#3571d5"/>
</linearGradient>
<linearGradient id="bottom-leftTab" x1="0" y1="0" x2="1" y2="0">
<stop offset="0%" stop-color="#26367d"/><stop offset="100%" stop-color="#304a9c"/>
</linearGradient>
<linearGradient id="bottom-lowerHighlight" x1="0" y1="0" x2="0" y2="1">
<stop offset="0%" stop-color="#3571d5"/><stop offset="100%" stop-color="#a1b8e2"/>
</linearGradient>
</defs>
<path d="M0 513 H145 Q158 513 166 524 L193 543 H835 L848 552 H0 Z" fill="url(#bottom-bottomBlue)"/>
<path d="M0 513 H145 Q156 513 164 522 V552 H0 Z" fill="url(#bottom-leftTab)"/>
<path d="M193 543 H835 L848 552 H193 Z" fill="url(#bottom-lowerHighlight)" opacity=".2"/>
<path d="M965 543 H1002 V552 H975 Z" fill="#3571d5"/></svg>
<div class="art-nav" aria-label="Slide navigation" role="group">
<button id="prev" class="nav-arrow" aria-label="Previous slide" title="Previous slide">←</button><button id="next" class="nav-arrow" aria-label="Next slide" title="Next slide">→</button><span id="slide-number" class="art-number" aria-hidden="true"></span>
</div>
<header class="topbar">
<span id="slide-title" class="brand" hidden></span>
<a class="brand" href="#/slide/1"></a>

</header>
<aside id="toc" class="toc" hidden aria-label="Lecture outline"><button id="close-toc">Close outline</button><h2>Lecture outline</h2><ol id="toc-list"></ol></aside>
<main id="stage" class="lecture-content" aria-label="Lecture slide"></main>
<footer class="bottombar">
</footer>
<nav class="mobile-pager" aria-label="Slide pager"><button type="button" id="m-prev" class="mobile-pager-btn" aria-label="Previous slide">← Previous</button><button type="button" id="m-next" class="mobile-pager-btn" aria-label="Next slide">Next →</button></nav>
<div id="anim-controls" class="anim-controls" hidden><button id="play">Pause</button><button id="reset">Replay</button></div>
<div id="slide-subtitle" class="frame-label" hidden></div>
<button id="home" class="toc-btn" aria-controls="toc" aria-expanded="false">TOC</button>`;
let mountedApi=null;
function mount(opts={}){
  if(mountedApi)return mountedApi;
  const labels=Array.isArray(opts.labels)?opts.labels:[];
  let frame=document.querySelector('.slide-frame');
  if(!frame){
    frame=document.createElement('div');frame.className='slide-frame';frame.innerHTML=FRAME_HTML;
    const stage=opts.stage||document.getElementById('stage');
    if(stage&&frame.querySelector('#stage'))frame.querySelector('#stage').replaceWith(stage);
    document.body.prepend(frame);
    const stamp=document.getElementById('last-updated');if(stamp)frame.querySelector('#anim-controls').after(stamp);
  }
  if(!frame.querySelector('.mobile-pager')){const pager=document.createElement('nav');pager.className='mobile-pager';pager.setAttribute('aria-label','Slide pager');pager.innerHTML='<button type="button" id="m-prev" class="mobile-pager-btn" aria-label="Previous slide">← Previous</button><button type="button" id="m-next" class="mobile-pager-btn" aria-label="Next slide">Next →</button>';const footer=frame.querySelector('.bottombar');if(footer)footer.after(pager);else frame.append(pager)}
  const $=id=>frame.querySelector(`#${id}`),toc=$('toc'),home=$('home'),tocList=$('toc-list'),controls=$('anim-controls');
  tocList.replaceChildren();
  // Optional stable routes: with opts.fingerprints (one unique id per slide) the hash is #/s/<fp>; legacy #/slide/<n> still resolves and is rewritten.
  const fps=Array.isArray(opts.fingerprints)&&opts.fingerprints.length===labels.length&&new Set(opts.fingerprints).size===labels.length&&opts.fingerprints.every(fp=>typeof fp==='string'&&fp)?opts.fingerprints:null;
  const fpIndex=fps?new Map(fps.map((fp,i)=>[fp,i])):null;
  const clampPos=n=>Math.max(1,Math.min(labels.length,n));
  const hashFor=n=>fps?'#/s/'+encodeURIComponent(fps[clampPos(n)-1]):`#/slide/${clampPos(n)}`;
  const resolveIndex=()=>{const total=labels.length;let i;const s=fps&&location.hash.match(/^#\/s\/([^/]*)$/);if(s){let fp;try{fp=decodeURIComponent(s[1])}catch{fp=null}i=fpIndex.get(fp);if(i===undefined){console.warn('Unknown slide fingerprint: '+s[1]);i=0}}else{const m=location.hash.match(/slide\/(\d+)/);i=m?Math.max(0,Math.min(total-1,+m[1]-1)):Math.max(0,Math.min(total-1,(opts.initial||1)-1))}if(fps&&total){const c=hashFor(i+1);if(location.hash!==c)history.replaceState(history.state,'',c)}return i};
  frame.querySelector('a.brand').setAttribute('href',hashFor(1));
  labels.forEach((label,k)=>{const li=document.createElement('li'),a=document.createElement('a');a.textContent=label;a.href=hashFor(k+1);a.addEventListener('click',()=>{toc.hidden=true;home.setAttribute('aria-expanded','false');window.scrollTo(0,0)});li.append(a);tocList.append(li)});
  const api={total:labels.length,stepper:null,setStepper(fn){api.stepper=typeof fn==='function'?fn:null},hashFor,index(){return resolveIndex()},move(d){location.hash=hashFor(api.index()+1+d);toc.hidden=true;home.setAttribute('aria-expanded','false');window.scrollTo(0,0)},go(n1){location.hash=hashFor(n1);toc.hidden=true;home.setAttribute('aria-expanded','false');window.scrollTo(0,0)},update(i,{heading,hideTitle,docTitle}={}){const pos=i+1,p=$('progress'),num=$('slide-number'),brand=frame.querySelector('a.brand');if(p)p.textContent=`${pos} / ${api.total}`;if(num)num.textContent=String(pos).padStart(2,'0');frame.setAttribute('aria-label',`Lecture slide ${pos} of ${api.total}`);document.documentElement.dataset.pos=String(pos);if(brand){const [title,subtitle]=heading;
    brand.innerHTML='<span class="lecture__headline">'+title+'</span>'+
      (subtitle?'<span class="lecture__subtitle">'+subtitle+'</span>':'');
    brand.hidden=!!hideTitle}if($('prev'))$('prev').disabled=i===0;if($('next'))$('next').disabled=i===api.total-1;if($('m-prev'))$('m-prev').disabled=i===0;if($('m-next'))$('m-next').disabled=i===api.total-1;if(docTitle)document.title=docTitle;tocList.querySelectorAll('a').forEach((a,k)=>{if(k===i)a.setAttribute('aria-current','page');else a.removeAttribute('aria-current')})},placeControls(visual){if(visual){const svg=visual.querySelector(':scope>svg');svg?svg.after(controls):visual.append(controls);controls.hidden=false}else controls.hidden=true},setPlaying(bool){const play=$('play');if(play)play.textContent=bool?'Pause':'Play'}};
  $('close-toc').addEventListener('click',()=>{toc.hidden=true;home.setAttribute('aria-expanded','false');home.focus()});
  home.addEventListener('click',()=>{toc.hidden=!toc.hidden;home.setAttribute('aria-expanded',String(!toc.hidden));if(!toc.hidden){const current=tocList.querySelector('[aria-current]');if(current)current.focus()}});
  $('prev').addEventListener('click',()=>api.move(-1));$('next').addEventListener('click',()=>api.move(1));$('play').addEventListener('click',()=>{if(opts.onPlay)opts.onPlay()});$('reset').addEventListener('click',()=>{if(opts.onReplay)opts.onReplay()});
  $('m-prev').addEventListener('click',()=>api.move(-1));$('m-next').addEventListener('click',()=>api.move(1));
  window.addEventListener('hashchange',()=>{api.stepper=null;if(opts.onChange)opts.onChange();window.scrollTo({top:0,left:0,behavior:'instant'});if(document.scrollingElement)document.scrollingElement.scrollTop=0});
  document.addEventListener('keydown',e=>{const target=e.target instanceof Element?e.target:null;if(e.key==='Escape'&&!toc.hidden){toc.hidden=true;home.setAttribute('aria-expanded','false');home.focus();return}if(document.querySelector('dialog[open]')||(target&&target.closest('input,textarea,select,[contenteditable]')))return;if(e.key==='ArrowRight'||e.key==='ArrowLeft'){const dir=e.key==='ArrowRight'?1:-1;if(!e.shiftKey&&api.stepper&&api.stepper(dir)){e.preventDefault();return}api.move(dir);return}if(target&&target.closest('button,a,summary'))return;if(e.key===' '){e.preventDefault();$('play').click()}if(e.key.toLowerCase()==='r')$('reset').click();if(e.key.toLowerCase()==='t')home.click()});
  const SWIPE_MIN=120;let swipeStart=null;const stage=document.getElementById('stage');
  const swipeBlocked=target=>{if(!(target instanceof Element)||document.querySelector('dialog[open]'))return true;if(target.closest('input,textarea,select,button,a,label,summary,[contenteditable],dialog,#toc,#anim-controls'))return true;for(let n=target;n&&n!==stage;n=n.parentElement)if(n.style&&n.style.touchAction==='none')return true;return false};
  frame.addEventListener('touchstart',e=>{const se=document.scrollingElement;swipeStart=e.touches.length===1&&!swipeBlocked(e.target)?{x:e.touches[0].clientX,y:e.touches[0].clientY,top:se.scrollTop<=2,bottom:se.scrollTop+innerHeight>=se.scrollHeight-2}:null},{passive:true});
  frame.addEventListener('touchcancel',()=>{swipeStart=null},{passive:true});
  frame.addEventListener('touchend',e=>{const s=swipeStart;swipeStart=null;if(!s||e.changedTouches.length!==1)return;const t=e.changedTouches[0],dx=t.clientX-s.x,dy=t.clientY-s.y;if(Math.abs(dy)<SWIPE_MIN||Math.abs(dy)<=Math.abs(dx))return;const d=dy<0?1:-1;if(api.index()+d<0||api.index()+d>api.total-1)return;if(d>0?!s.bottom:!s.top)return;api.move(d)},{passive:true});
  mountedApi=api;return api;
}
window.LectureFrame={mount};
})();
