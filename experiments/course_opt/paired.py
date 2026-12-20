"""Key paired comparisons (wins/ties/losses over shared seeds) -> course_opt/paired_<task>.md"""
import glob, json, os, sys
import numpy as np
task = sys.argv[1] if len(sys.argv) > 1 else "25gmm"
HERE = os.path.dirname(os.path.abspath(__file__))
root = os.path.join(os.path.dirname(HERE), "results", "course_opt", task)
F = {}
for f in glob.glob(f"{root}/*/seed*/final.json"):
    a, s = f.split("/")[-3], int(f.split("/")[-2][4:])
    F.setdefault(a, {})[s] = json.load(open(f))
keys = {"25gmm": [("tvd", 1), ("tvd_e", 1), ("w2", 1), ("mode_cover", 0), ("gp_rmse_grid", 1)],
        "dw4": [("tvd_d", 1), ("tvd_e", 1), ("w2", 1)]}[task]
pairs = [(a, b) for a in ["zero", "switch25", "switch", "switch75", "linear"] for b in ["const"] if a in F and b in F]
pairs += [(a, "zero") for a in ["switch25", "switch", "switch75", "linear"] if a in F and "zero" in F]
out = [f"# Paired comparisons, {task} (A vs B: A better / tie / A worse, over shared seeds)", "",
       "| A vs B | n | " + " | ".join(k for k, _ in keys) + " | mean diff (A−B) " + keys[0][0] + " |",
       "|---|---|" + "---|" * len(keys) + "---|"]
for a, b in pairs:
    S = sorted(set(F[a]) & set(F[b]))
    cells = []
    for k, lb in keys:
        x = np.array([F[a][s][k] for s in S], float); y = np.array([F[b][s][k] for s in S], float)
        better = ((x < y) if lb else (x > y)).sum(); tie = (x == y).sum()
        cells.append(f"{better}/{tie}/{len(S) - better - tie}")
    k0 = keys[0][0]
    d = np.array([F[a][s][k0] - F[b][s][k0] for s in S])
    out.append(f"| {a} vs {b} | {len(S)} | " + " | ".join(cells) + f" | {d.mean():+.4f} (seeds: {', '.join(f'{v:+.3f}' for v in d)}) |")
open(os.path.join(HERE, f"paired_{task}.md"), "w").write("\n".join(out) + "\n")
print("\n".join(out))
