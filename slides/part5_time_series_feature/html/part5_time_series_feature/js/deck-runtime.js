(() => {
  'use strict';

  const scenes = new Map();
  window.Scene = {
    register(id, scene) {
      if (scenes.has(id)) throw new Error('Duplicate scene: ' + id);
      scenes.set(id, scene);
    },
  };

  window.DeckRuntime = {
    start({topics, lead}) {
      const stage = document.querySelector('.house-stage');
      const slides = [...stage.querySelectorAll('.child-slide')];
      HouseDeck.buildTopicSlides(slides, topics, lead);
      const entries = slides.map(slide => {
        const parts = [...slide.querySelectorAll('.anim-step')];
        return {
          slide, parts, scene: scenes.get(slide.dataset.slideId),
          last: Math.max(Number(slide.dataset.steps) || 0, ...parts.map(part => Number(part.dataset.step) || 1)),
        };
      });
      const reduced = matchMedia('(prefers-reduced-motion: reduce)');
      let current, api, observer, frameId, tick;
      let at = 0;
      let time = 0;
      let playing = false;

      function paint(dt = 0) {
        if (!current?.scene) return;
        const audit = MotionKit.audit;
        const start = audit ? performance.now() : 0;
        current.scene.draw(api, time, dt);
        if (audit && dt > 0) audit.frames.push(performance.now() - start);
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

      function show(step) {
        at = step;
        for (const part of current.parts) part.classList.toggle('revealed', +part.dataset.step <= at);
        if (api) {
          api.previousStepStarted = api.stepStarted;
          api.stepStarted = time;
          api.instantStep = !playing;
          current.scene.step?.(at, api);
          paint();
        }
      }

      function first() {
        return frame.reading() ? current.last : Math.min(1, current.last);
      }

      function enter(index, fromEnd) {
        const entry = entries[index];
        if (entry === current) {
          if (frame.reading() && at !== entry.last) show(entry.last);
          else paint();
          return;
        }
        stopClock();
        observer?.disconnect();
        current?.scene?.dispose?.();
        api?.slide.querySelectorAll('canvas').forEach(canvas => {
          canvas.width = canvas.height = 0;
        });
        current?.slide.classList.remove('active');
        current = entry;
        entry.slide.classList.add('active');
        time = 0;
        const panel = entry.slide.querySelector('[data-panel]');
        api = entry.scene ? {
          slide: entry.slide, panel, stepStarted: 0, reading: frame.reading,
          reducedMotion: () => reduced.matches,
        } : undefined;
        frame.setControls(panel, {pause: Boolean(api), replay: Boolean(api)});
        setPlaying(Boolean(api) && !reduced.matches);
        if (api) {
          entry.scene.setup?.(api);
          observer = new ResizeObserver(() => paint());
          observer.observe(panel);
        }
        show(fromEnd ? entry.last : first());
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
          show(current.last);
        },
        onReplay() {
          time = 0;
          tick = undefined;
          show(first());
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
      // Captions are painted once, so a scene opened before the font arrived is set up again.
      document.fonts?.load('650 40px Inter').then(() => {
        if (!api) return;
        current.scene.dispose?.();
        current.scene.setup?.(api);
        show(at);
      });
      return frame;
    },
  };
})();
