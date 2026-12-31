
Scene.register('numbered-hooks', (() => {
  const railHeight = 420;
  const hangingY = 446;
  const waitingY = 564;
  const speed = railHeight / 2;
  const positions = [636, 1446];
  const numberOfHooks = 11;
  const clamp = value => Math.max(0, Math.min(1, value));
  const ease = value => value * value * (3 - 2 * value);
  let hooks, tags, child, step, started, prior, initial;
  
  function getParts(root) {
    const find = name => root.querySelector('#numbered-hooks-' + name);
    hooks = Array.from({length: numberOfHooks}, (_, index) => find('hook' + index));
    tags = positions.map((x, index) => ({
      x,
      cord: find('swing' + index).firstElementChild,
      body: find('tag' + index),
      string: find('swing' + index),
      target: index === 0 ? 3 : 8,
      phase: index === 0 ? 0 : Math.PI
    }));
    child = {
      arm: find('reach'),
      head: find('head'),
      coat: find('coat')
    };
  }

  function placeHooks(time) {
    // A hook seats against the same rail before the next one drops into place.
    const spacing = 162;
    const first = 150;
    const stagger = 0.095;
    const duration = 0.28;
    hooks.forEach((hook, index) => {
      const progress = clamp((time - stagger * index) / duration);
      const settling = 1 - ease(progress);
      const oscillation = Math.sin(progress * Math.PI * 2);
      const y = -22 * settling + 5 * oscillation * settling;
      const x = first + spacing * index;
      hook.setAttribute('transform', 'translate(' + x + ' ' + y + ')');
      hook.setAttribute('opacity', progress);
    });
  }

  function liftTime() {
    return (waitingY - hangingY) / speed;
  }

  function liftProgress(time) {
    if (step === 1) return 0;
    const elapsed = Math.max(0, time - started);
    return clamp(initial + elapsed / liftTime());
  }

  function tagAngle(tag, t, progress) {
    // An unattached string sways gently. After contact, the tag pivots around the hook.
    const idle = 1.8 * Math.sin(t * 2.2 + tag.phase);
    const ascent = idle * (1 - progress);
    const seconds = Math.max(0, t - started - liftTime() * (1 - initial));
    const swing = Math.sin(seconds * 5.5 + tag.phase);
    const decay = 1.8 + 4.2 * Math.exp(-seconds * 1.2);
    const release = clamp(seconds * 5);
    return ascent + release * swing * decay;
  }

  function hangTags(t, progress) {
    const position = waitingY - progress * (waitingY - hangingY);
    tags.forEach(tag => {
      const angle = tagAngle(tag, t, progress);
      const contact = ease(clamp((progress - 0.8) / 0.2));
      const x = tag.x + contact * 17;
      const transform = 'translate(' + x + ' ' + position + ')';
      tag.body.setAttribute('transform', transform);
      tag.string.setAttribute('transform', 'rotate(' + angle + ' 0 0)');
      // The slack loop tightens as its top catches on the hook.
      const slack = 24 - 13 * contact;
      const bow = 20 + 4 * Math.sin(t * 3 + tag.phase) * (1 - contact);
      const left = 'M0 0Q-' + bow + ' ' + slack + ' 0 48';
      const right = 'Q' + bow + ' ' + slack + ' 0 0Z';
      tag.cord.setAttribute('d', left + right);
      const hook = hooks[tag.target];
      const metal = hook.lastElementChild;
      metal.setAttribute('fill', contact > 0.9 ? 'var(--sk-card)' : 'var(--sk-pale-strong)');
    });
  }

  function reach(t, progress) {
    // The elbow follows the lifted tag while the child's gaze stays on the rail.
    const follow = ease(progress);
    const breath = Math.sin(t * 1.7);
    const movement = Math.sin(t * 2.6);
    const elbow = 11 - 11 * follow;
    const arm = elbow + 2 * movement;
    const head = 3 - 6 * follow + 1.1 * breath;
    const coat = 1.3 * breath;
    const shoulder = 343;
    const sleeve = 605;
    child.arm.setAttribute('transform', 'rotate(' + arm + ' ' + shoulder + ' ' + sleeve + ')');
    child.head.setAttribute('transform', 'rotate(' + head + ' 304 587)');
    child.coat.setAttribute('transform', 'translate(0 ' + coat + ')');
  }

  function drawWaiting(t) {
    // The hooks remain visible between the tags, including the two ends of the ruler.
    const placementEnd = 1.23;
    // When advancing early, finish the rail before the tags leave their waiting positions.
    const remaining = Math.max(0, placementEnd - started);
    const available = Math.max(0, t - remaining);
    const travel = step === 2 ? available : t;
    const clock = t;
    placeHooks(clock);
    const progress = liftProgress(travel);
    hangTags(travel, progress);
    reach(t, progress);
  }

  return {
    setup(api) {
      getParts(api.slide);
      step = 1;
      prior = 1;
      started = 0;
      initial = 0;
    },
    step(n, api) {
      const nextTime = api.stepStarted;
      prior = step;
      const previous = liftProgress(nextTime);
      initial = n === 2 && prior === 2 ? previous : 0;
      started = nextTime;
      step = n;
    },
    draw(api, t) {
      drawWaiting(t);
    },
    dispose() {
      hooks = null;
      tags = null;
      child = null;
    }
  };
})());
