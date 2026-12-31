/* House deck v1.1.0: runtime for a new deck on house frame v2, with the topic road map and the lecture outlines built from one topic list.
   HouseDeck.start({ topics: [{ name, icon, points: ['take-home message', ...] }], lead })
   Slides are <article class="child-slide" data-title="…"> in the .house-stage element. data-topic="2" puts a slide under topic 2.
   data-kind="roadmap" and data-kind="outline" stay empty: they are filled here. Parts of an animation carry class="anim-step" data-step="1…n".
   A deck with its own runtime calls HouseDeck.buildTopicSlides(slides, topics, lead) before HouseFrame.mount().
   data-slide-id and data-slide-fp give a slide its fixed address; scripts/house_deck.py fills them in.
   data-panel marks the animated panel that gets the Replay button. */
(() => {
  'use strict';
  const WORDS = ['', 'One', 'Two', 'Three', 'Four', 'Five', 'Six', 'Seven', 'Eight'];
  const make = (tag, className, ...kids) => { const n = document.createElement(tag); if (className) n.className = className; n.append(...kids); return n; };
  const drawing = (paths) => { const t = document.createElement('template'); t.innerHTML = `<svg class="special-icon" viewBox="0 0 120 120" aria-hidden="true">${paths || ''}</svg>`; return t.content.firstChild; };

  function topicCards(topics, current, starts) {
    const nav = make('nav', 'special-right');
    nav.setAttribute('aria-label', 'Lecture topics');
    nav.style.setProperty('--cols', topics.length <= 4 ? 1 : 2);
    topics.forEach((topic, i) => {
      const state = current === null ? '' : i < current ? 'is-covered' : i === current ? 'is-current' : 'is-future';
      const sign = state === 'is-current' ? make('span', 'special-state', 'Incoming topic') : drawing(topic.icon);
      const head = make('span', 'special-head', String(i + 1).padStart(2, '0') + (state === 'is-covered' ? ' ✓' : ''), sign);
      const card = make('a', `special-topic ${state}`, head, make('span', 'special-name', topic.name));
      if (starts[i]) card.href = starts[i];
      if (state === 'is-current') card.setAttribute('aria-current', 'step');
      if (state === 'is-covered') card.append(make('span', 'sr-only', 'Covered'));
      if (current === null) { card.classList.add('anim-step'); card.dataset.step = i + 1; }
      nav.append(card);
    });
    return nav;
  }

  function buildTopicSlides(slides, topics, lead) {
    if (topics.length < 3 || topics.length > 8) console.error(`HouseDeck: a road map holds 3 to 8 topics, not ${topics.length}. Group the topics.`);
    const starts = topics.map((_, i) => {
      const at = slides.findIndex((s) => s.dataset.kind === 'outline' && +s.dataset.topic === i + 1), fp = at < 0 ? '' : slides[at].dataset.slideFp;
      return at < 0 ? '' : fp ? `#/s/${fp}` : `#/slide/${at + 1}`;
    });
    slides.forEach((slide) => {
      const topic = topics[slide.dataset.topic - 1];
      if (topic) slide.dataset.section = `${slide.dataset.topic}. ${topic.name}`;
      if (slide.dataset.kind === 'roadmap') {
        const title = `${WORDS[topics.length] || topics.length}-topic road map`;
        slide.dataset.title = slide.dataset.title || title;
        const intro = make('section', 'special-intro', make('p', 'special-kicker', 'Lecture outline'), make('h2', '', title));
        if (lead) intro.append(make('p', 'special-lead', lead));
        intro.append(drawing(topics[0].icon));
        slide.append(intro, topicCards(topics, null, starts));
      } else if (slide.dataset.kind === 'outline') {
        slide.dataset.title = slide.dataset.title || `Lecture outline: ${topic.name}`;
        const points = make('ul', 'special-points', ...topic.points.map((p) => make('li', '', p)));
        slide.append(make('section', 'special-intro', make('p', 'special-kicker', 'Lecture outline'), make('h2', '', topic.name), points, drawing(topic.icon)),
          topicCards(topics, slide.dataset.topic - 1, starts));
      }
    });
  }

  function start({ topics = [], lead = '' } = {}) {
    const stage = document.querySelector('.house-stage'), slides = [...stage.querySelectorAll('.child-slide')];
    if (topics.length) buildTopicSlides(slides, topics, lead);
    const partsOf = (slide) => [...slide.querySelectorAll('.anim-step')];
    slides.forEach((s) => { s.dataset.steps = Math.max(0, ...partsOf(s).map((p) => +p.dataset.step || 1)); });
    let slide = slides[0], at = 0;
    const last = () => +slide.dataset.steps;
    function show(step) {
      at = step;
      partsOf(slide).forEach((p) => p.classList.toggle('revealed', (+p.dataset.step || 1) <= at));
    }
    const frame = HouseFrame.mount({
      stage,
      headerSvg: document.getElementById('house-header-svg').innerHTML,
      footerSvg: document.getElementById('house-footer-svg').innerHTML,
      slides: slides.map((s) => ({ label: s.dataset.title, section: s.dataset.section, owner: s.dataset.audience === 'owner', fp: s.dataset.slideFp })),
      onSlide(i, fromEnd) {
        slide = slides[i];
        slides.forEach((s) => s.classList.toggle('active', s === slide));
        show(fromEnd || frame.reading() ? last() : Math.min(1, last()));
        frame.setControls(slide.querySelector('[data-panel]'), { replay: last() > 1 });
      },
      onStep(dir) { const to = at + dir; if (to < 1 || to > last()) return false; show(to); return true; },
      onShowAll() { show(last()); },
      onReplay() { show(frame.reading() ? last() : Math.min(1, last())); },
    });
    return frame;
  }
  window.HouseDeck = { start, buildTopicSlides };
})();
