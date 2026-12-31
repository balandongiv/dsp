# How to brief Astra for animation

Read on 2026-12-30. The first two groups are the reasons for `brief-animation.md`; look again when the model changes.

**From OpenAI** ([Using GPT-6.3](https://developers.openai.com/api/docs/guides/latest-model/gpt-6.3-astra.md), page read in full; written for the API and Codex)
| Advice | What we do |
|---|---|
| Remove broad instructions on format and design one at a time; keep the conventions and output formats you rely on | short brief: goal, audience, fixed fields, no style advice |
| For animation in code, describe **how it should move**; name technologies as examples; ask for realistic physics, right anatomy and composed scenes, no flat warping | section "How things move" |
| If the model can see the rendered sequence, let it check the motion between frames ("a foot stays planted until the next step") | at the storyboard only in the head; **when the HTML slide is built, always give it the rendered frames** |
| Unattended work: say how the result is verified, leave room for other approaches, let it finish the rest when one part is blocked | success test, check script, `notes.md` |
| Room to challenge assumptions | "If you disagree, say so" |

Reasoning effort: `low` is the default of this model in Codex. The guide advises comparing settings on the same task; do that on a pilot topic before paying for more.

**From research on learning**
- [Tversky, Morrison, Betrancourt 2002](https://hci.stanford.edu/courses/cs448b/papers/Tversky_AnimationFacilitate_IJHCS02.pdf) (known from the abstract): the picture must match the structure of the idea, and it must be easy to perceive. Many animations fail on the second: too fast, too much at once. Therefore one place to look, slowed motion, holds.
- [Review of five multimedia strategies](https://pmc.ncbi.nlm.nih.gov/articles/PMC7940870) (passages read): text beside the thing it explains, nothing superfluous, signal the essential part, cut dynamic pictures into segments. Therefore steps by key press and no decoration.

**From practitioners** (weaker: experience, not tests by us)
- [Kingy AI](https://kingy.ai/blog/astra-codex-motion-graphics-guide-prompts/): separate what is required from what the model may decide; choose between distinct directions before working one out; one element with a job over several beats; name the hold. Words like "premium" or "energetic" say nothing; name the visible movement.
- [Collected Astra video prompts](https://github.com/LuxRealGrowth/awesome-astra-video-prompts): the prompts that work give time ranges and check physical contact.

**Ours:** pilot one topic, read it, write `pilot_remarks.md`, then the rest. That is one staged run, not a repetition.
