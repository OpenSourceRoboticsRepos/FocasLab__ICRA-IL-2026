#!/usr/bin/env python3
"""Headless, CPU-only, training-free demo of FocasLab/ICRA-IL-2026 ("Beyond the Teacher", ICRA 2026).

Runs the upstream notebook cells that do NOT train a network, executed verbatim from the .ipynb
files (plt.show() is a no-op, figures are saved to $DEMO_OUT):

  [A] Demo_utility/Data_utility.ipynb cells 1-12: synthetic expert pick-and-place loop, four
      "child-like" (mixed-skill) versions, KSG mutual-information scores, demo-utility score
      U = (1-beta)*MI_norm - beta*(1.0*Sym + 0.5*Closed + 0.1*Smooth) (beta=0.5), and the
      periodic-DMP canonical shape fit (least squares). Cells 13-15 (LSTM cleaning) are
      training and are skipped.
  [B] The same utility score applied to the released noisy and LSTM-cleaned demonstration sets
      of the three tasks (picknplace, weaving, wiping; 4 demos each).
  [C] */scoring/*.ipynb code cells before the rollout-loading cell: periodic DMP on the reference noisy demo, KDE value map
      (state visitation), reward = sum of KDE densities along a trajectory. The IL-policy
      rollouts these notebooks score (bc_/traj-bc_/ileed_/neural-ode_rollouts_*.npy) are not
      released (they come from training), so the reward is computed on the released noisy and
      cleaned demonstrations instead.

Prints `[demo] RESULT: PASS` if every stage runs and produces finite numbers (utility scores,
DMP fit, value maps, rewards); the claim checks are printed separately and are informative only.
"""
import json, os, sys, shutil, tempfile, time
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPO = os.environ.get("REPO", "/workspace/repo")
OUT = os.environ.get("DEMO_OUT", "/tmp/demo_out")
SEED = int(os.environ.get("DEMO_SEED", "0"))
os.makedirs(OUT, exist_ok=True)

_fig = [0]
def _save_show(*a, **k):
    for n in plt.get_fignums():
        _fig[0] += 1
        plt.figure(n).savefig(os.path.join(OUT, f"{_CUR[0]}_fig{_fig[0]:02d}.png"), dpi=80)
    plt.close("all")
_CUR = ["x"]
plt.show = _save_show

def cells(nb_path):
    nb = json.load(open(nb_path))
    return ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]

def run_cells(src_list, idx, ns, tag):
    for i in idx:
        src = "\n".join(l for l in src_list[i].splitlines() if not l.lstrip().startswith(("!", "%")))
        t0 = time.time()
        exec(compile(src, f"<{tag} cell {i}>", "exec"), ns)
        print(f"[demo] {tag}: cell {i} ok ({time.time()-t0:.1f}s)", flush=True)

ok = True
checks = []

# ---------------------------------------------------------------- [A]
print("\n========== [A] Demo_utility/Data_utility.ipynb (scoring + DMP, no training) ==========", flush=True)
_CUR[0] = "A_data_utility"
np.random.seed(SEED)
nsA = {"__name__": "__nb__"}
du = cells(os.path.join(REPO, "Demo_utility", "Data_utility.ipynb"))
run_cells(du, range(1, 13), nsA, "Data_utility")  # cell 0 needs /content/trajs_loop_4.txt (not released); 13+ = LSTM training
fs = np.array(nsA["final_scores_norm"])
names = ["Expert", "Child1 Noisy", "Child2 Simplified", "Child3 Distorted", "Child4 Exaggerated"]
print("\n[demo] A: per-demo metrics (raw) and normalized utility score")
print(f"{'demo':20s} {'Smooth':>8s} {'Closed':>8s} {'Sym':>8s} {'MI':>8s} {'U':>6s}")
for n, sd, mi, u in zip(names, nsA["score_dicts"], nsA["mi_scores"], fs):
    print(f"{n:20s} {sd['Smoothness']:8.4f} {sd['Closed Shape']:8.4f} {sd['Symmetry']:8.4f} {mi:8.4f} {u:6.3f}")
ok &= bool(np.all(np.isfinite(fs)))
best = int(np.argmax(fs))
checks.append(("A: utility score ranks the expert demo first", best == 0))
best_child = 1 + int(np.argmax(fs[1:]))
print(f"[demo] A: highest-utility child demo = {names[best_child]} (U={fs[best_child]:.3f})")
dmp_err = float(np.sqrt(((nsA['target_trajectory'] - nsA['child1'])**2).sum(1)).mean())
print(f"[demo] A: periodic DMP (20 basis) fit to Child1, mean point error = {dmp_err:.4f}")
ok &= np.isfinite(dmp_err)

# ---------------------------------------------------------------- [B]
print("\n========== [B] utility score on released noisy vs cleaned demos ==========", flush=True)
import torch
TASKS = {
    "picknplace": ("picknplace/pic_noisy.npy", "picknplace/pic_cleaned.npy", "picknplace/scoring/scoring copy.ipynb", "pic_noisy.npy"),
    "weaving":    ("weaving/weaving_noisy.npy", "weaving/cleaned_weaving.npy", "weaving/scoring/scoring copy.ipynb", "weaving_noisy.npy"),
    "wiping":     ("wiping/noisy_dataset.npy", "wiping/cleaned_dataset.npy", "wiping/scoring/scoring.ipynb", "noisy_dataset.npy"),
}
W = nsA["weights"]; beta = 0.5
def utility(trajs):
    sds = [nsA["compute_scores"](torch.tensor(t, dtype=torch.float32)) for t in trajs]
    mis = [nsA["compute_mi_score_torch"](torch.tensor(t, dtype=torch.float32)) for t in trajs]
    allm = {k: [d[k] for d in sds] for k in W if k != "Mutual Information"}
    allm["Mutual Information"] = mis
    norm = {k: np.array(nsA["normalize_list"](v)) for k, v in allm.items()}
    comb = (1 - beta) * norm["Mutual Information"] - beta * sum(norm[k] * W[k] for k in W if k != "Mutual Information")
    u = (comb - comb.min()) / (comb.max() - comb.min() + 1e-12)
    return sds, mis, u
summary_B = {}
for task, (fn_noisy, fn_clean, _, _) in TASKS.items():
    noisy = np.load(os.path.join(REPO, fn_noisy))[..., :2]
    clean = np.load(os.path.join(REPO, fn_clean))[..., :2].astype(np.float64)
    sds, mis, u = utility(list(noisy) + list(clean))   # joint normalization over the 8 demos
    print(f"\n[demo] B: {task}")
    print(f"{'demo':10s} {'Smooth':>8s} {'Closed':>8s} {'Sym':>8s} {'MI':>8s} {'U':>6s}")
    for i, (sd, mi, uu) in enumerate(zip(sds, mis, u)):
        lab = f"noisy{i}" if i < 4 else f"clean{i-4}"
        print(f"{lab:10s} {sd['Smoothness']:8.4f} {sd['Closed Shape']:8.4f} {sd['Symmetry']:8.4f} {mi:8.4f} {uu:6.3f}")
    un, uc = u[:4].mean(), u[4:].mean()
    sm_n = np.mean([d['Smoothness'] for d in sds[:4]]); sm_c = np.mean([d['Smoothness'] for d in sds[4:]])
    cl_n = np.mean([d['Closed Shape'] for d in sds[:4]]); cl_c = np.mean([d['Closed Shape'] for d in sds[4:]])
    print(f"[demo] B: {task}: mean U noisy={un:.3f} cleaned={uc:.3f} | smoothness noisy={sm_n:.4f} cleaned={sm_c:.4f} | closure noisy={cl_n:.4f} cleaned={cl_c:.4f}")
    summary_B[task] = (un, uc)
    ok &= bool(np.all(np.isfinite(u)))
    checks.append((f"B: {task}: cleaned demos have higher mean utility than noisy", uc > un))

# ---------------------------------------------------------------- [C]
print("\n========== [C] scoring notebooks: DMP + KDE value map, reward on demos ==========", flush=True)
for task, (fn_noisy, fn_clean, nb, local_name) in TASKS.items():
    _CUR[0] = f"C_{task}"
    work = tempfile.mkdtemp(prefix=f"score_{task}_")
    shutil.copy(os.path.join(REPO, os.path.dirname(nb), local_name), work)
    cwd = os.getcwd(); os.chdir(work)
    np.random.seed(SEED)
    ns = {"__name__": "__nb__"}
    sc = cells(os.path.join(REPO, nb))
    try:
        upto = next(i for i, c in enumerate(sc) if "rollout_files" in c)  # stop before the (unreleased) rollout scoring
        run_cells(sc, range(0, upto), ns, f"{task}/scoring")  # load data, DMP fit, KDE, value-map figure
        if os.path.exists("dvalue_map.png"):
            shutil.copy("dvalue_map.png", os.path.join(OUT, f"C_{task}_dvalue_map.png"))
    finally:
        os.chdir(cwd)
    kde, rew = ns["kde"], ns["compute_reward"]
    noisy = np.load(os.path.join(REPO, fn_noisy))[..., :2]
    clean = np.load(os.path.join(REPO, fn_clean))[..., :2].astype(np.float64)
    rn = np.array([rew(t, kde) for t in noisy]); rc = np.array([rew(t, kde) for t in clean])
    allr = np.concatenate([rn, rc]); lo, hi = allr.min(), allr.max()
    nn_, nc_ = (rn - lo) / (hi - lo), (rc - lo) / (hi - lo)
    print(f"[demo] C: {task}: KDE-reward noisy  = {np.round(rn,2).tolist()}  mean {rn.mean():.2f}  (norm {nn_.mean():.3f}+-{nn_.std():.3f})")
    print(f"[demo] C: {task}: KDE-reward cleaned= {np.round(rc,2).tolist()}  mean {rc.mean():.2f}  (norm {nc_.mean():.3f}+-{nc_.std():.3f})")
    ok &= bool(np.all(np.isfinite(allr)))
    checks.append((f"C: {task}: cleaned demos have higher value-map reward than noisy", rc.mean() > rn.mean()))

print("\n========== claim checks (informative, not part of PASS) ==========")
for c, v in checks:
    print(f"[demo] CHECK {'YES' if v else 'NO '}  {c}")
print(f"[demo] figures written to {OUT}: {len(os.listdir(OUT))} files")
print(f"[demo] RESULT: {'PASS' if ok else 'FAIL'}")
sys.exit(0 if ok else 1)
