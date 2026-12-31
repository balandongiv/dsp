Use the house-lecture-slides skill to build an HTML slide deck from `/storyboard.md`. Treat the storyboard as the source of truth for slide order, visible wording, and animation.

\- Create one slide per storyboard row, in the listed order. Follow any explicit inclusion or exclusion instructions in `Status` and `Your comment`. Preserve `Slide ID (keep)` as the HTML slide ID.

\- Use `Headline (on screen)` as the exact slide heading and `Text (on screen)` as the exact slide statement. Copy both verbatim, including spelling, capitalization, punctuation, and intentional line breaks. Apply the same rule to `Labels on the picture (on screen)` and `Remember (on screen, last step)`. Leave blank fields blank.

\- Build the visuals described in `What is on screen`. Implement `Animation, one line per → key` in the exact order listed. Each press of Right Arrow advances one storyboard animation step. Reveal the `Remember` text on the last step as specified. Implement any interactions listed in `Controls`.

\- Keep `Talking points` and `Why this slide` out of the visible slide content and put it under the speaker note. Apply the skill’s house style without changing storyboard wording or animation behavior.

\- Before delivery, compare the HTML deck against the storyboard. Verify the slide order, exact on-screen wording, and animation steps for every included slide. Report any ambiguous or unimplemented instruction with its slide ID.