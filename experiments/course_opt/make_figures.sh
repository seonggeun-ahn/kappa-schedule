#!/bin/bash
# Rebuild every figure and table in experiments/course_opt/figs from results/course_opt.
set -eu
cd "$(dirname "$(readlink -f "$0")")/.."
PY=${PY:-python}
$PY course_opt/toy_bias.py            # fig0_toy_bias.png (no GPU, no results needed)
$PY course_opt/fig_loop.py            # fig_loop.png
$PY course_opt/analyze.py --task 25gmm   # fig1-fig4, fig5_tier2, table_25gmm.md
$PY course_opt/fig5_switch_time.py    # fig5_switch_time.png
$PY course_opt/paired.py 25gmm        # paired_25gmm.md
if [ -d results/course_opt/dw4 ]; then
  $PY course_opt/analyze.py --task dw4    # fig2/fig3 *_dw4.png, table_dw4.md
  $PY course_opt/paired.py dw4
fi
[ -f course_opt/limitations.py ] && $PY course_opt/limitations.py || true
echo "figures in experiments/course_opt/figs"
