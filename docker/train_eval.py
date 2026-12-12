#!/usr/bin/env python3
"""Training + evaluation run of FocasLab/ICRA-IL-2026 ("Beyond the Teacher", ICRA 2026).

For each task (picknplace, weaving, wiping) and each demo set (noisy, LSTM-cleaned) this script
runs the code cells of the upstream `allmodel{nosiy,cleaned}.ipynb` notebooks unchanged (train BC,
Traj-BC, BC-RNN, ILEED, BC-Gaussian, BC-GMM, BC-Transformer and Neural ODE, then save 50 policy
rollouts per model). The cells are written to a plain script and run with `python3` in a
subprocess; the six trainings run in parallel. Then it runs the task's scoring notebook (periodic
DMP on the reference noisy demo -> KDE value map -> reward = sum of densities along a rollout,
min-max normalised over all models) on those rollouts, and compares the normalised rewards with
the numbers hard-coded in the scoring notebooks' bar-plot cells (the paper's figure values).

Environment: OUT (output dir, default: a new temp dir), SEED (default 0: the notebooks' seed),
NODE_EPOCHS (override the Neural-ODE epochs; default: the notebook value), TASKS (comma list).
Ends with `[demo] RESULT: PASS|FAIL`.
"""
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time

REPO = os.environ.get("REPO", "/workspace/repo")
OUT = os.environ.get("OUT") or tempfile.mkdtemp(prefix="icrail_train_")
SEED = int(os.environ.get("SEED", "0"))
NODE_EPOCHS = os.environ.get("NODE_EPOCHS", "")
TASKS = {
    "picknplace": dict(noisy="pic_noisy.npy", cleaned="pic_cleaned.npy", scoring="scoring copy.ipynb"),
    "weaving": dict(noisy="weaving_noisy.npy", cleaned="cleaned_weaving.npy", scoring="scoring copy.ipynb"),
    "wiping": dict(noisy="noisy_dataset.npy", cleaned="cleaned_dataset.npy", scoring="scoring.ipynb"),
}
SELECTED = [t for t in os.environ.get("TASKS", ",".join(TASKS)).split(",") if t]
HEADER = "import matplotlib\nmatplotlib.use('Agg')\n"


def code_cells(path):
    with open(path, encoding="utf-8") as f:
        nb = json.load(f)
    out = []
    for c in nb["cells"]:
        if c["cell_type"] != "code":
            continue
        src = "".join(c["source"])
        src = "\n".join(l for l in src.splitlines() if not l.lstrip().startswith(("!", "%")))
        out.append(src)
    return out


def training_script(task, variant):
    nb = os.path.join(REPO, task, "allmodelnosiy.ipynb" if variant == "noisy" else "allmodelcleaned.ipynb")
    cells = [c for c in code_cells(nb) if "models_to_plot_names" not in c]  # drop final plot-only cell
    src = "\n\n".join(cells)
    src = src.replace("torch.manual_seed(0)", f"torch.manual_seed({SEED})")
    src = src.replace("np.random.seed(0)", f"np.random.seed({SEED})")
    if NODE_EPOCHS:
        src = re.sub(r"train_neural_ode\(Xn, Yn, epochs=\d+", f"train_neural_ode(Xn, Yn, epochs={NODE_EPOCHS}", src)
    src += ("\n\nimport pandas as _pd\nprint('[train] losses')\n"
            "if 'results' in globals():  # wiping/allmodelnosiy has no results cell\n"
            "    print(_pd.DataFrame(results)[['model','final_loss','time_s']].to_string(index=False))\n")
    return HEADER + src


def scoring_script(task, workdir):
    cells = code_cells(os.path.join(REPO, task, "scoring", TASKS[task]["scoring"]))
    first = next(i for i, c in enumerate(cells) if "rollout_files" in c)
    norm = next(i for i, c in enumerate(cells) if "rollout_files" in c and "mean_norm" in c)
    # paper values: the hard-coded results dict of the bar-plot cell, if any
    paper = {}
    for c in cells:
        for name, m, s in re.findall(r'"([^"]+)":\s*\{"mean":\s*([\d.]+)\s*,\s*"std":\s*([\d.]+)\}', c):
            paper[name] = (float(m), float(s))
    norm_src = re.sub(r'base_path\s*=\s*"[^"]*"', f"base_path = {workdir!r}", cells[norm])
    tail = f"""
import json as _json, glob as _glob
_json.dump({{k: dict(mean=float(v['mean']), std=float(v['std']), mean_norm=float(v['mean_norm']),
              std_norm=float(v['std_norm'])) for k, v in results.items()}},
           open({os.path.join(workdir, 'scores_notebook.json')!r}, 'w'), indent=1)
# extension: all eight models, same reward and min-max normalisation over all of them
_all = {{}}
for _f in sorted(_glob.glob(os.path.join(base_path, '*_rollouts_*.npy'))):
    _r = np.load(_f, allow_pickle=True)
    _all[os.path.basename(_f)[:-4]] = np.array([compute_reward(t['states'], kde) for t in _r])
_lo = min(v.min() for v in _all.values()); _hi = max(v.max() for v in _all.values())
_json.dump({{k: dict(mean=float(v.mean()), std=float(v.std()), mean_norm=float(((v-_lo)/(_hi-_lo)).mean()),
              std_norm=float(((v-_lo)/(_hi-_lo)).std())) for k, v in _all.items()}},
           open({os.path.join(workdir, 'scores_all.json')!r}, 'w'), indent=1)
"""
    return HEADER + "\n\n".join(cells[:first] + [norm_src, tail]), paper


def main():
    t_start = time.time()
    ok = True
    print(f"[demo] OUT={OUT} SEED={SEED} NODE_EPOCHS={NODE_EPOCHS or 'notebook'} tasks={SELECTED}", flush=True)
    procs = []
    for task in SELECTED:
        wd = os.path.join(OUT, task)
        os.makedirs(os.path.join(wd, "scoring"), exist_ok=True)
        for variant in ("noisy", "cleaned"):
            shutil.copy(os.path.join(REPO, task, TASKS[task][variant]), wd)
            script = os.path.join(wd, f"train_{variant}.py")
            with open(script, "w", encoding="utf-8") as f:
                f.write(training_script(task, variant))
            log = open(os.path.join(wd, f"train_{variant}.log"), "w", encoding="utf-8")
            env = dict(os.environ, OMP_NUM_THREADS="2", MKL_NUM_THREADS="2")
            p = subprocess.Popen([sys.executable, script], cwd=wd, stdout=log, stderr=subprocess.STDOUT, env=env)
            procs.append((task, variant, p, log, time.time()))
            print(f"[demo] started training {task}/{variant} (pid {p.pid})", flush=True)
    for task, variant, p, log, t0 in procs:
        rc = p.wait()
        log.close()
        print(f"[demo] training {task}/{variant}: exit {rc}, {(time.time()-t0)/60:.1f} min", flush=True)
        with open(log.name, encoding="utf-8") as f:
            txt = f.read()
        i = txt.find("[train] losses")
        print(txt[i:].strip() if i >= 0 else txt[-2000:], flush=True)
        ok &= rc == 0

    summary = {}
    for task in SELECTED:
        wd = os.path.join(OUT, task)
        shutil.copy(os.path.join(REPO, task, "scoring", TASKS[task]["noisy"]), os.path.join(wd, "scoring"))
        src, paper = scoring_script(task, wd)
        script = os.path.join(wd, "scoring", "score.py")
        with open(script, "w", encoding="utf-8") as f:
            f.write(src)
        r = subprocess.run([sys.executable, script], cwd=os.path.join(wd, "scoring"),
                           capture_output=True, text=True, check=False)
        if r.returncode != 0:
            print(r.stdout[-2000:], r.stderr[-3000:])
            ok = False
            continue
        with open(os.path.join(wd, "scores_notebook.json"), encoding="utf-8") as f:
            nbs = json.load(f)
        with open(os.path.join(wd, "scores_all.json"), encoding="utf-8") as f:
            alls = json.load(f)
        summary[task] = dict(notebook=nbs, all=alls, paper=paper)
        print(f"\n========== {task}: normalised KDE reward (scoring-notebook cell, 4 models x noisy/cleaned) ==========")
        print(f"{'model':22s} {'ours mean+-std':>16s} {'paper mean+-std':>16s}")
        for k, v in nbs.items():
            pk = k.replace("NeuralODE", "NODE")
            pv = paper.get(pk)
            ps = f"{pv[0]:.3f}+-{pv[1]:.3f}" if pv else "-"
            print(f"{k:22s} {v['mean_norm']:7.3f}+-{v['std_norm']:.3f} {ps:>16s}   (raw {v['mean']:.2f})")
        print(f"[demo] {task}: all 8 models (extension, normalised over all 16 rollout sets)")
        print(f"{'model':22s} {'cleaned':>14s} {'noisy':>14s}")
        for m in sorted({k.rsplit('_rollouts_', 1)[0] for k in alls}):
            c = alls.get(f"{m}_rollouts_cleaned"); n = alls.get(f"{m}_rollouts_noisy")
            fmt = lambda v: f"{v['mean_norm']:.3f}+-{v['std_norm']:.3f}" if v else "-"
            print(f"{m:22s} {fmt(c):>14s} {fmt(n):>14s}")
    with open(os.path.join(OUT, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=1)

    print("\n========== claim checks (paper: policies trained on cleaned demos score higher) ==========")
    for task, s in summary.items():
        nbs = s["notebook"]
        for k in nbs:
            if "(noisy)" in k:
                continue
            n = nbs.get(k + " (noisy)")
            if n:
                print(f"[demo] CHECK {'YES' if nbs[k]['mean_norm'] > n['mean_norm'] else 'NO ':3s} {task}: {k} cleaned "
                      f"{nbs[k]['mean_norm']:.3f} > noisy {n['mean_norm']:.3f}")
    ok &= len(summary) == len(SELECTED)
    print(f"[demo] total wall time {(time.time()-t_start)/60:.1f} min")
    print(f"[demo] RESULT: {'PASS' if ok else 'FAIL'}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
