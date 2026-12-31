(() => {
  'use strict';

  const scenes = new Map();
  let seekCurrent;
  window.Scene = {
    register(id, scene) {
      if (scenes.has(id)) throw new Error('Duplicate scene: ' + id);
      scenes.set(id, scene);
    },
  };

  window.DeckRuntime = {
    seek(step, seconds = 0) {
      seekCurrent?.(step, seconds);
    },
    start({topics, lead}) {
      const stage = document.querySelector('.house-stage');
      const slides = [...stage.querySelectorAll('.child-slide')];
      HouseDeck.buildTopicSlides(slides, topics, lead);
      const entries = slides.map(slide => {
        const parts = [...slide.querySelectorAll('.anim-step')];
        return {
          slide, parts, scene: scenes.get(slide.dataset.slideId),
          last: slide.hasAttribute('data-steps') ? Math.max(0, Math.trunc(Number(slide.dataset.steps)) || 0)
            : Math.max(0, ...parts.map(part => Number(part.dataset.step) || 1)),
        };
      });
      const reduced = matchMedia('(prefers-reduced-motion: reduce)');
      let current, api, observer, frameId, tick;
      let at = 0;
      let time = 0;
      let playing = false;
      let reading;
      let controlStrip;

      function paint(dt = 0) {
        if (!api) return;
        api.since = time - api.stepStarted;
        if (api.surface && !api.surface.measure()) return;
        current.scene.draw?.(api, time, dt);
      }

      function queue() {
        if (!frameId && playing && !document.hidden) frameId = requestAnimationFrame(advance);
      }

      function advance(now) {
        frameId = undefined;
        const dt = tick === undefined ? 0 : Math.min(0.1, (now - tick) / 1000);
        tick = now;
        time += dt;
        paint(dt);
        queue();
      }

      function stopClock() {
        cancelAnimationFrame(frameId);
        frameId = tick = undefined;
      }

      function setPlaying(on) {
        playing = on;
        frame.setPlaying(on);
        if (on) queue();
        else stopClock();
      }

      function show(step, age = 0) {
        at = step;
        for (const part of current.parts) part.classList.toggle('revealed', (Number(part.dataset.step) || 1) <= at);
        if (api) {
          api.stage = at;
          api.stepStarted = time - age;
          api.since = age;
          current.scene.step?.(at, api);
          paint();
        }
      }

      function first() {
        return frame.reading() ? current.last : Math.min(1, current.last);
      }

      seekCurrent = (step, seconds) => {
        if (!current) return;
        setPlaying(false);
        time = Number.isFinite(seconds) ? Math.max(0, seconds) : 0;
        const firstStep = Math.min(1, current.last);
        const target = Number.isFinite(step) ? Math.trunc(step) : firstStep;
        show(Math.max(firstStep, Math.min(current.last, target)), time);
      };

      function buildControls(panel, scene, entryApi) {
        if (!scene.controls?.length || !panel) return;
        const strip = document.createElement('div');
        strip.className = 'scene-controls';
        strip.setAttribute('role', 'group');
        strip.setAttribute('aria-label', 'Scene controls');
        strip.setAttribute('data-print-hide', '');
        (document.getElementById('anim-controls') || panel).append(strip);
        const setters = Object.create(null);
        entryApi.setValue = (label, value) => {
          if (entryApi.values[label] === value) return;
          entryApi.values[label] = value;
          setters[label]?.(value);
        };
        const apply = (label, value) => {
          if (api !== entryApi) return;
          api.setValue(label, value);
          scene.change?.(api);
          paint();
        };
        for (const control of scene.controls) {
          const {type, label, value, options, min, max, step, unit} = control;
          if (type === 'choice') {
            const group = document.createElement('span');
            group.setAttribute('role', 'group');
            group.setAttribute('aria-label', label);
            group.append(label + ' ');
            strip.append(group);
            const buttons = new Map();
            const select = choice => {
              for (const [option, button] of buttons) {
                const selected = option === choice;
                if (button.getAttribute('aria-pressed') === String(selected)) continue;
                button.setAttribute('aria-pressed', String(selected));
                button.style.fontWeight = selected ? '700' : '';
                button.style.textDecoration = selected ? 'underline' : '';
              }
            };
            for (const option of options) {
              const button = document.createElement('button');
              button.type = 'button';
              button.textContent = String(option);
              buttons.set(option, button);
              group.append(button);
              button.addEventListener('click', () => {
                if (entryApi.values[label] === option) return;
                apply(label, option);
              });
            }
            entryApi.values[label] = options.includes(value) ? value : options[0];
            select(entryApi.values[label]);
            setters[label] = select;
          } else if (type === 'range') {
            const caption = document.createElement('label');
            const input = document.createElement('input');
            const output = document.createElement('output');
            input.type = 'range';
            Object.assign(input, {min, max, step: step ?? 1, value});
            input.setAttribute('aria-label', label);
            caption.append(label + ' ', input, ' ', output);
            strip.append(caption);
            const display = () => {
              output.textContent = input.value + (unit ? ' ' + unit : '');
              input.setAttribute('aria-valuetext', output.textContent);
            };
            entryApi.values[label] = input.valueAsNumber;
            display();
            setters[label] = next => {
              input.value = next;
              display();
            };
            input.addEventListener('input', () => {
              apply(label, input.valueAsNumber);
            });
          }
        }
        return strip;
      }

      function enter(index, fromEnd) {
        const entry = entries[index];
        if (entry === current) {
          if (frame.reading() && !reading) {
            show(entry.last, 20);
            if (api && !reduced.matches) setPlaying(true);
          }
          reading = frame.reading();
          return;
        }
        stopClock();
        observer?.disconnect();
        controlStrip?.remove();
        controlStrip = undefined;
        reading = frame.reading();
        current?.scene?.dispose?.();
        current?.slide.classList.remove('active');
        current = entry;
        entry.slide.classList.add('active');
        time = 0;
        const panel = entry.slide.querySelector('[data-panel]');
        const canvas = entry.slide.querySelector('canvas[data-scene]');
        api = entry.scene ? {
          slide: entry.slide, panel, stage: 0, stepStarted: 0, since: 0, reading: frame.reading,
          surface: canvas ? MotionKit.surface(canvas) : undefined,
          values: Object.create(null),
        } : undefined;
        frame.setControls(panel, {pause: Boolean(api), replay: Boolean(api)});
        setPlaying(Boolean(api) && !reduced.matches);
        if (api) {
          controlStrip = buildControls(panel, entry.scene, api);
          entry.scene.setup?.(api);
          observer = new ResizeObserver(() => paint());
          observer.observe(canvas || panel || entry.slide);
        }
        show(fromEnd ? entry.last : first(), (fromEnd || reading) ? 20 : 0);
      }

      const art = name => document.getElementById('house-' + name + '-svg').innerHTML;
      const frame = HouseFrame.mount({
        stage, headerSvg: art('header'), footerSvg: art('footer'),
        slides: slides.map(({dataset}) => ({
          label: dataset.title || dataset.slideTitle, section: dataset.section,
          owner: dataset.audience === 'owner', fp: dataset.slideFp,
        })),
        onSlide: enter,
        onStep(dir) {
          const next = at + dir;
          if (next < 1 || next > current.last) return false;
          show(next);
          return true;
        },
        onShowAll() {
          show(current.last, 20);
          if (api && !reduced.matches) setPlaying(true);
        },
        onReplay() {
          time = 0;
          tick = undefined;
          show(first(), frame.reading() ? 20 : 0);
        },
        onPlay() {
          if (api) setPlaying(!playing);
        },
      });

      document.addEventListener('keydown', event => {
        if (event.key.toLowerCase() !== 'p' || event.altKey || event.ctrlKey || event.metaKey || event.repeat) return;
        if (event.target.closest?.('input,textarea,select,[contenteditable]')) return;
        if (api) setPlaying(!playing);
      });
      document.addEventListener('visibilitychange', () => {
        if (document.hidden) stopClock();
        else queue();
      });
      reduced.addEventListener('change', () => {
        if (api && reduced.matches) setPlaying(false);
      });
      // Print and PDF: one page per slide with every step shown and every scene drawn at its last step.
      let printed;
      function drawForPrint({slide, scene, last}) {
        const canvas = slide.querySelector('canvas[data-scene]');
        const values = Object.create(null);
        for (const c of scene.controls || []) values[c.label] = c.value ?? c.options?.[0] ?? c.min;
        const page = {
          slide, panel: slide.querySelector('[data-panel]'), stage: 0, stepStarted: 0, since: 0, reading: () => false,
          surface: canvas ? MotionKit.surface(canvas) : undefined, values,
          setValue(label, value) { values[label] = value; },
        };
        scene.setup?.(page);
        for (let step = 1; step <= last; step++) { page.stage = step; scene.step?.(step, page); }
        page.since = 20;
        if (!page.surface || page.surface.measure()) scene.draw?.(page, 20, 0);
      }
      addEventListener('beforeprint', () => {
        if (printed) return;
        printed = {playing, at, time};
        setPlaying(false);
        document.body.classList.add('print-stage');
        entries.forEach((entry, i) => {
          const page = document.createElement('div');
          page.className = 'print-art';
          page.setAttribute('aria-hidden', 'true');
          page.innerHTML = art('header') + art('footer') + '<span class="print-number">' + String(i + 1).padStart(2, '0') + '</span>';
          const [header, footer] = page.querySelectorAll(':scope > svg');
          header?.classList.add('print-header');
          footer?.classList.add('print-footer');
          for (const node of page.querySelectorAll('[id]')) { // own ids, so the hidden frame art is never referenced
            const id = node.id;
            const next = 'print-' + i + '-' + id;
            node.id = next;
            for (const e of page.querySelectorAll('*')) for (const {name, value} of [...e.attributes]) {
              if (value.includes('url(#' + id + ')')) e.setAttribute(name, value.replaceAll('url(#' + id + ')', 'url(#' + next + ')'));
              else if (/href$/.test(name) && value === '#' + id) e.setAttribute(name, '#' + next);
            }
          }
          entry.slide.append(page);
          if (entry.scene && entry !== current) drawForPrint(entry);
        });
        if (current) { time = 20; show(current.last, 20); }
      });
      addEventListener('afterprint', () => {
        if (!printed) return;
        const before = printed;
        printed = undefined;
        document.body.classList.remove('print-stage');
        for (const entry of entries) {
          entry.slide.querySelector('.print-art')?.remove();
          if (entry.scene && entry !== current) entry.scene.dispose?.();
        }
        time = before.time;
        show(before.at, 20);
        setPlaying(before.playing);
      });
      return frame;
    },
  };
})();
