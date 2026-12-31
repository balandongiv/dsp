# Animate lecture scenes for "Frequency-Domain Signal Analysis"

**Goal.** Physics undergraduates want to watch, and the motion itself explains the idea. They do not program; many read English as a second language. A lecturer steps through each slide with the arrow key on a large screen; later students open it on a phone.
**Your part.** One file per slide, `js/bodies/<slide-id>.js`, that draws the scene on the slide's canvas. Everything else exists already: page, headline, text, "Remember" line, keys, Play and Pause, house frame. Do not repeat the slide's text inside the picture.
**Success test.** Without any words, can a student say what changed and what caused it? The storyboard scene below is a suggestion with checked facts: improve it freely when another scene explains better.

## Fixed
- **No invention; the lecturer calls it a serious offence.** On a slide with a source the picture shows no value, event, order of events, alarm, rescue or detection beyond the source and its check note. Keep the label "Schematic" in the picture where it is listed.
- Numbers come from `DspKit.Records` or are calculated from what is shown, never typed as if measured.
- At most the listed labels plus axis numbers and units, written with the kit so that they stay readable. Colours only from the surface (`s.blue`, `s.orange`, ...); colour is never the only sign.
- The motion never stops by itself, also after the last step. A scene depends only on `t`, `api.stage` and `api.since`, so that any moment can be drawn again. Nothing moves faster than eyes can follow.
- Works on a wide panel (about 1000 x 540) and a phone (about 350 x 260): place things relative to `s.w`, `s.h` and `s.label`; stack them when the panel is narrow. Nothing overlaps, nothing is cut.

## How things move
- Real physics: a ball rolls without slipping, a foot stays planted, a struck thing rings down, a heavy thing starts and stops slowly. What does not move stays exactly in place.
- Cause first, then effect, close enough to be seen as one event. The object and its signal are one system: one turn of the shaft draws one cycle.
- One place to look; the rest continues quietly. In formulas the numbers leave the picture, take their places, and the result lands back on it.
- Real things look like themselves: a motor, a bat, a volcano, a head is a composed flat drawing with its telling details, not a box with a name.
- Neighbouring slides use different scenes; an object that returns keeps its look.

## Work
Everything you need is in this file; read nothing else unless something is broken. Work slide by slide and save each file before the next: you may be cut off, and only saved files count. Shared helpers for this batch may go into `js/bodies/_<batch>.js` only if two scenes need them.
Check with `node --check` and `node {tools}/try_scene.js <slide-id>`: it draws every step at many moments and phone size and reports errors, a still picture, text outside the canvas, text on text and slow frames. {browser}
Write only in `{deck}/js/bodies/`. Do not edit the kit, slides, CSS or `index.html`; do not commit. If a scene cannot work with the kit, build it with plain canvas. If you disagree with a row, build your better version and say why in one line at the end.
Finish with one line per slide: id, what moves, anything unsure.
