# Handoff for the migration agent (teaching-builder-ppt)

Made by Gemini with the house slide skill (house frame v2.7.0). Status: draft, not audited.

| Here | In the house deck |
|---|---|
| folder name, `deck` in `index.html` | same folder name; `slide-deck-id`. Do not change it: the slide addresses depend on it |
| `topics`, `lead` in `index.html` | `js/app.js` |
| road map and outlines, built by `shared/shell.js` | the empty `data-kind="roadmap"` and `data-kind="outline"` articles of `house_deck.py new` |
| the one `<article>` of `slides/<id>.html` | one fragment `slides/sld<number>_<title>.html`; `house_deck.py build` adds the hash and the final name |
| the one `<style>` of a slide | `css/theme.css` or `css/bodies/<id>.css`; every rule starts with the slide's own class |
| the one inline `<script>` of a slide | `js/bodies/<id>.js`; contract `Slide.start(id, { seconds, loop, still, setup, draw, dispose })` |
| `shared/house.css` after `HOUSE LESSON LAYOUTS` | `css/theme.css`; the part before it is the kit, take that from the kit |
| `shared/shell.js` | drop it, the kit replaces it |
| `shared/slide.js` | its clock, steps and control strip move into the deck runtime; keep the contract, so that `draw` needs no change |
| `shared/ink.js`, `art/<id>.js` | drawing engine and traced outlines of the picture slides; copy both and correct the paths in the fragment. There are no image files |
| `lecture.json` | source text, assumptions and flags of every slide: use it for the content check |
| `notes/<id>.md` | lecturer notes; keep the body unchanged |

Order: `house_deck.py new` with the same folder name and topics, copy the articles, `house_deck.py build`, move CSS and JS, then the audit.
Check that every address `#/s/<6 characters>` is the same as before. Not considered here: PDF print (use `still` or `seconds` as the printed state).
