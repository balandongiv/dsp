# Part 6 HTML: where the work stands
Written by `astra_queue.py` on 2026-12-31 09:32.

**93 of 138 scenes done.** Files on disk are the only memory; a stopped run loses at most the scene it was drawing.

## Go on
1. New ChatGPT login: add its folder to `tools/logins.json` (name, home; counts for this deck only), after `codex login` in that folder.
2. `C:/Users/balan/anaconda3/python.exe slides/part6_frequency_domain_analysis/html/tools/astra_queue.py run all`
   Picture slides (why, analogy): `tools/scene_queue.py status`, then `run all` (own brief and minimum level; compositions in `scenes/directions.txt`).
3. `tools/make_slides.py` (adds the new scenes to index.html), then `tools/frames.py <ids>` and look at the pictures.

| Batch | Done | Missing |
|---|---|---|
| pilot-1 | 3/3 | none |
| pilot-2 | 2/3 | push-in-step |
| t0-1 | 7/7 | none |
| g1-1 | 6/6 | none |
| g1-2 | 7/7 | none |
| g2-1 | 7/7 | none |
| g3-1 | 10/10 | none |
| g4-1 | 7/7 | none |
| g4-2 | 5/7 | separate-ten-eleven, padding-cannot-separate |
| g5-1 | 7/8 | hamming-weights |
| g6-1 | 9/9 | none |
| g7-1 | 4/4 | none |

## Runs
| Time | Batch | Model | Login | Slides | Tokens | Result |
|---|---|---|---|---|---|---|
| 2026-12-30T15:54:37 | pilot-1 | gpt-6.3-astra | moses | 3/3 | 32288 | rc=0 |
| 2026-12-30T15:55:11 | pilot-2 | gpt-6.3-astra | olivia | 3/3 | 32008 | rc=0 |
| 2026-12-30T15:57:04 | redo-1556-0 | gpt-6.3-astra | moses | 0/3 | ? | rc=1 |
| 2026-12-30T15:57:11 | redo-1556-3 | gpt-6.3-astra | olivia | 0/3 | ? | rc=1 |
| 2026-12-30T16:04:16 | redo-1559-3 | gpt-6.3-astra | olivia | 3/3 | 42541 | rc=0 |
| 2026-12-30T16:05:37 | redo-1559-0 | gpt-6.3-astra | moses | 3/3 | 46100 | rc=0 |
| 2026-12-30T17:15:53 | redo-1715-0 | gpt-6.3-astra | moses | 0/4 | ? | limit reached |
| 2026-12-30T17:19:35 | redo-1715-4 | gpt-6.3-astra | olivia | 3/3 | 41025 | rc=0 |
| 2026-12-30T17:22:00 | redo-1715-0 | gpt-6.3-astra | olivia | 4/4 | 52043 | rc=0 |
| 2026-12-30T17:31:21 | t0-1 | gpt-6.3-astra | moses | 0/7 | ? | limit reached |
| 2026-12-30T17:34:47 | t0-1 | gpt-6.3-astra | olivia | 0/7 | 25237 | limit reached |
| 2026-12-30T17:35:16 | redo-1734-0 | gpt-6.3-astra | moses | 0/2 | ? | limit reached |
| 2026-12-30T17:35:40 | redo-1734-0 | gpt-6.3-astra | olivia | 0/2 | ? | limit reached |
| 2026-12-30T17:43:06 | redo-1736-0 | gpt-6.2-sol | cisir4 | 2/2 | 41903 | rc=0 |
| 2026-12-30T17:48:32 | redo-1744-0 | gpt-6.2-sol | cisir4 | 2/2 | 40481 | rc=0 |
| 2026-12-30T18:05:12 | t0-1 | gpt-6.2-sol | cisir4 | 7/7 | 48165 | rc=0 |
| 2026-12-30T18:10:29 | redo-1805-4 | gpt-6.2-sol | cisir4 | 3/3 | 44589 | rc=0 |
| 2026-12-30T18:11:34 | redo-1805-0 | gpt-6.2-sol | cisir4 | 4/4 | 48144 | rc=0 |
| 2026-12-31T06:58:56 | g1-2 | gpt-6.2-sol | cisir4 | 5/5 | 36128 | rc=0 |
| 2026-12-31T07:06:46 | g1-1 | gpt-6.2-sol | cisir4 | 6/6 | 45744 | rc=0 |
| 2026-12-31T07:17:00 | scene-310652-3 | gpt-6.2-sol | cisir4 | 3/3 | 76762 | rc=0 |
| 2026-12-31T07:34:55 | scene-310652-6 | gpt-6.2-sol | cisir4 | 3/3 | 55645 | rc=0 |
| 2026-12-31T07:36:22 | g3-1 | gpt-6.2-sol | cisir4 | 10/10 | 52275 | rc=0 |
| 2026-12-31T07:37:06 | g2-1 | gpt-6.2-sol | cisir4 | 7/7 | 47578 | rc=0 |
| 2026-12-31T07:44:05 | scene-310652-0 | gpt-6.2-sol | cisir4 | 3/3 | 89946 | rc=0 |
| 2026-12-31T07:44:30 | scene-310652-9 | gpt-6.2-sol | cisir4 | 1/1 | 56355 | rc=0 |
| 2026-12-31T07:45:06 | g4-1 | gpt-6.2-sol | cisir4 | 7/7 | 49079 | rc=0 |
| 2026-12-31T07:46:15 | g4-2 | gpt-6.2-sol | cisir4 | 7/7 | 43938 | rc=0 |
| 2026-12-31T07:54:54 | g5-1 | gpt-6.2-sol | cisir4 | 8/8 | 50338 | rc=0 |
| 2026-12-31T07:56:58 | g6-1 | gpt-6.2-sol | cisir4 | 9/9 | 53586 | rc=0 |
| 2026-12-31T08:02:37 | g7-1 | gpt-6.2-sol | cisir4 | 4/4 | 37951 | rc=0 |
| 2026-12-31T09:32:19 | scene-310915-6 | gpt-6.2-sol | cisir4 | 3/3 | 75933 | rc=0 |
