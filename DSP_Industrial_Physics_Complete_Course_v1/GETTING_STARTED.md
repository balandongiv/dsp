# Start teaching or studying
1. Keep this folder tree intact. Prepared measured subsets and their attribution are under `01_Datasets/prepared`; the default notebooks require no internet access or large download.
2. Install Python 3.12 (the version tested here) and run `python -m pip install -r Code_Validation/requirements.txt` in a course environment. Other Python versions need local verification.
3. Start Jupyter with `python -m notebook` or your university's supported notebook environment and open a weekly `Student_Notebook.ipynb`. Restart the kernel and Run All. The notebook finds the course root from its folder or a parent folder; do not copy the notebook away from its package.
4. Lecturers use `Lesson_Plan.md`, `Lecturer_Notes.md` and `Lecturer_Notebook.ipynb`. Keep lecturer interpretations/assessment answers separate from the student distribution where appropriate. The class is 120 minutes including guided Python and interpretation, not an added laboratory.
5. Read `01_Datasets/Dataset_Licences.md` before sharing. Paderborn is noncommercial CC BY-NC 4.0; MIMII is CC BY-SA 4.0; UCI electricity is CC BY 4.0. Preserve source attribution, terms and modification history. The mixed-source package is not relicensed under a single blanket data licence.

## Validation boundary
Every final notebook's code sequence is independently tested in a fresh Python process with IPython cell semantics and saved figures. This execution environment blocks both TCP and IPC sockets, so interactive Jupyter kernel startup cannot be certified here. Use `python Code_Validation/execute_notebooks.py` on the classroom machine for the final kernel/transport check. Do not describe that check as already passed. A separate `execute_cells_fresh.py` runner reproduces the completed code-cell checks without sockets. Read final audit status before adopting the material.

## Before the first class
Check the student computer image, fonts/plot readability, notebook root path and installed versions. Use the short readiness diagnostic (arrays, indexing, labelled plots, Hz/seconds and basic logarithms); provide the supplied scaffolds rather than extending class time. Actual delivery timing and student comprehension need a teaching pilot. Elective relationships assume only course titles until programme outlines confirm coverage and teaching order.
