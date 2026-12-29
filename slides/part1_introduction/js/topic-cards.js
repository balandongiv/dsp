(() => {
  const sample = index => `<mi>x</mi><mo>[</mo>${index}<mo>]</mo>`;
  const n = '<mi>n</mi>';
  const step = index => `<mi>u</mi><mo>[</mo>${index}<mo>]</mo>`;
  const topics = [
    {
      tint: '#e5f4f2', accent: '#12696d', pill: '#d4ebe7', viewBox: '8 20 104 80',
      drawing: '<path d="M14 60 Q37 6 60 60 T106 60"/><path d="M37 60 V34 M83 60 V86"/>' +
        '<circle cx="37" cy="33" r="6"/><circle cx="83" cy="87" r="6"/>',
      formula: `${sample(n)}<mo>→</mo><mi>y</mi><mo>[</mo>${n}<mo>]</mo>`,
    },
    {
      tint: '#eee9f9', accent: '#5b4497', pill: '#e2d9f5', viewBox: '6 10 108 92',
      drawing: '<path d="M12 96 H108 M30 96 V46 M54 96 V26 M78 96 V60 M98 96 V74"/>' +
        '<circle cx="30" cy="42" r="6"/><circle cx="54" cy="22" r="6"/>' +
        '<circle cx="78" cy="56" r="6"/><circle cx="98" cy="70" r="6"/>',
      formula: `<mi>E</mi><mo>=</mo><mo largeop="false" movablelimits="false">∑</mo>` +
        `<msup><mrow><mo>|</mo>${sample(n)}<mo>|</mo></mrow><mn>2</mn></msup>`,
    },
    {
      tint: '#fff0df', accent: '#8a4d10', pill: '#f8e2c8', viewBox: '10 30 100 76',
      drawing: '<path d="M16 100 H104 M24 100 V68 H52 V100 M52 100 V68 H80 V100 M38 68 V36 H66 V68"/>',
      formula: `<mi>δ</mi><mo>[</mo>${n}<mo>]</mo><mo lspace=".15em" rspace=".15em">=</mo>` +
        `${step(n)}<mo lspace=".15em" rspace=".15em">−</mo>` +
        step(`${n}<mo lspace=".1em" rspace=".1em">−</mo><mn>1</mn>`),
    },
    {
      tint: '#e9f3e7', accent: '#326344', pill: '#dcebd9', viewBox: '12 18 96 86',
      drawing: '<path d="M18 40 H96 M82 24 L98 40 L82 56 M102 82 H24 M38 66 L22 82 L38 98"/>',
      formula: `${sample(`${n}<mo>−</mo><mi>k</mi>`)}<mo>,</mo><mspace width=".3em"/>` +
        sample(`<mo form="prefix" lspace="0" rspace="0">−</mo>${n}`),
    },
    {
      tint: '#fdeaee', accent: '#9b2242', pill: '#f8d5dc', viewBox: '12 12 96 96',
      drawing: '<circle cx="60" cy="60" r="44"/><path d="M39 62 L54 77 L83 45"/>',
    },
  ];

  const labels = {
    'is-covered': '✓ Covered',
    'is-current': 'Incoming topic',
    'is-future': 'Future topic',
  };

  window.dressTopicCards = stage => {
    stage.querySelectorAll(':scope > [data-kind="roadmap"], :scope > [data-kind="outline"]').forEach(slide => {
      const intro = slide.querySelector(':scope > .special-intro');
      intro.querySelector(':scope > svg')?.remove();
      if (slide.dataset.kind === 'roadmap') {
        intro.querySelector('h2').classList.add('sr-only');
      }

      slide.querySelectorAll('.special-right > .special-topic').forEach((card, index) => {
        const topic = topics[index];
        card.style.setProperty('--tint', topic.tint);
        card.style.setProperty('--topic-accent', topic.accent);
        card.style.setProperty('--topic-pill', topic.pill);
        card.querySelector('.sr-only')?.remove();

        const head = card.querySelector('.special-head');
        const state = Object.keys(labels).find(className => card.classList.contains(className));
        head.innerHTML = `<span class="topic-number">${index + 1}</span>`;
        if (state) {
          head.insertAdjacentHTML('beforeend', `<span class="special-state">${labels[state]}</span>`);
        }

        card.insertAdjacentHTML('beforeend',
          `<svg class="special-icon" aria-hidden="true" viewBox="${topic.viewBox}">${topic.drawing}</svg>`);
        if (topic.formula) {
          card.insertAdjacentHTML('beforeend', `<span class="topic-formula"><math>${topic.formula}</math></span>`);
        }
      });
    });
  };
})();
