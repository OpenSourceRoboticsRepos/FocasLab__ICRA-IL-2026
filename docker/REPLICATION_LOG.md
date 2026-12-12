---
venue: ICRA
year: 2026
repo: FocasLab__ICRA-IL-2026
url: https://github.com/FocasLab/ICRA-IL-2026
commit: 48128bd
paper: "Beyond the Teacher: Leveraging Mixed-Skill Demonstrations for Robust Imitation Learning"
languages: Jupyter Notebook (Python)
ros: none
upstream_docker: none
replication_files: CLAUDE.md, Dockerfile, docker/run_demo.py, docker/train_eval.py
base_image: python:3.12-slim
gpu_required: "no"
data: bundled (noisy and LSTM-cleaned demos, 4x300 per task, in repo)
demo: Default CMD runs the non-training notebook cells (utility score, periodic DMP, KDE value map); docker/train_eval.py trains the 8 IL models of allmodel*.ipynb on noisy and LSTM-cleaned demos of 3 tasks and scores 50 rollouts each with the scoring notebooks
run_command: docker build --progress=plain -t osrr/focaslab__icra-il-2026:demo . && docker run --rm --cpus=3 --name osrr_icrail osrr/focaslab__icra-il-2026:demo
result: partial
result_detail: "Training rerun: IL policies trained on noisy vs cleaned demos and scored; cleaned beat noisy in only 4/8 (seed 0, paper schedule) and 6/12 (seed 1, NODE 200 epochs) model-task pairs vs 8/8 in the notebooks' hard-coded figure values (pnp+weaving); NODE on wiping-cleaned diverges at 2000 epochs (dopri5 dt underflow). Earlier: utility score ranks expert below noisy children"
fixes: added torchdiffeq 0.2.5 and non-root USER (training rerun); guarded the loss table (wiping noisy notebook has no results cell); skipped Data_utility cell 0 (needs unreleased /content/trajs_loop_4.txt) and all training cells; stopped scoring notebooks before rollout-loading cell (files not released); seeded np.random (upstream unseeded); headless matplotlib (plt.show saves PNGs)
image_size: 1.37 GB
build_minutes: 1
work_minutes: 110
date: "2026-12-12"
---

## Summary
The repository contains only Jupyter notebooks plus small `.npy` datasets for three periodic tasks
(pick-and-place, weaving, wiping). Most of the code trains networks (the LSTM "cleaner" and eight IL
baselines); per instructions those parts were not run. The runnable, training-free parts are the
demo-utility scoring (mutual information + symmetry/closure/smoothness), the periodic-DMP canonical
shape fit (least squares) and the KDE state-visitation value map used for evaluation. A CPU-only
Docker image executes those notebook cells verbatim and prints tables; it completes in ~10 s with
`[demo] RESULT: PASS`. The paper's quantitative evaluation (rewards of IL policies trained on noisy vs
cleaned demos) cannot be reproduced: the rollout files the scoring notebooks load are not released and
would require training, and the paper PDF/tables were not accessible (project page says "PDF coming
soon"; no arXiv version). As an extra check, applying the paper's own score to the released noisy and
cleaned demos does **not** show cleaned demos scoring higher, and the synthetic expert is not ranked
first by the utility score. Result: partial.

**Update 2026-12-12 (training rerun, see the last section):** the IL policies were trained on this
machine and their rollouts scored with the paper's value-map reward. The cleaned-vs-noisy advantage shown
by the values hard-coded in the scoring notebooks (paper figure) is reproduced in only about half of the
model-task pairs. Result stays partial.

## Repository
- `Demo_utility/Data_utility.ipynb` (23 cells): synthetic rotated pick-and-place loop, four "child-like"
  degradations (noise, simplify+cubic interp, distort, exaggerate), KSG MI, utility score, PeriodicDMP,
  LSTM cleaning (500 epochs, training), downsampling/saving. Also three Equinox weight files
  `*_NODE_model.eqx` (MLP 2-64-64-64-2) that no notebook references.
- `{picknplace,weaving,wiping}/`: `*noisy*.npy`, `*cleaned*.npy` (4, 300, 4), `allmodel{cleaned,nosiy}.ipynb`
  (train BC / Traj-BC / BC-RNN / ILEED / BC-Gaussian / BC-GMM / BC-Transformer / Neural ODE, then roll out),
  `scoring/*.ipynb` (DMP on a reference noisy demo -> 100 DMP rollouts -> gaussian_kde -> reward = sum of
  densities; then loads `*_rollouts_*.npy`, which are absent).
- No requirements file; notebook kernel metadata says Python 3.13.

## Steps
1. Read README and all notebooks (extracted cell sources). Classified cells: training (Data_utility 13-15,
   all `allmodel*` training cells) vs non-training (Data_utility 1-12, scoring cells before `rollout_files`).
2. Searched for the paper: project page has no numbers ("PDF coming soon"), no arXiv version; no local PDF
   in the OSRR pdf folder. So no paper table could be compared.
3. Inspected the released `.eqx` NODE weights (parsed the concatenated npy leaves with numpy: 4 Linear layers,
   2->64->64->64->2). They are not used by any notebook and the activation, time scale and normalisation
   are undocumented. A probe on the host (integrate dx/dt = MLP(x) from each demo start, softplus/tanh/relu,
   T in 0.5..30, raw/halved/min-max data) gave a best mean deviation of 19% (wiping, tanh, T=1) and 33-37%
   (weaving, pick-and-place) of the trajectory range, i.e. no configuration convincingly reproduces the
   demos. Not included in the demo.
4. Wrote `Dockerfile` (python:3.12-slim, numpy 2.1.3, scipy 1.14.1, scikit-learn 1.5.2, matplotlib 3.9.2,
   CPU torch 2.5.1) and `docker/run_demo.py`, which `exec`s the notebook cells from the `.ipynb` JSON
   (lines starting with `!`/`%` dropped; `plt.show` saves PNGs). Build: ~1 min (load average ~1.6 at start).
5. First run printed RESULT: FAIL because I had made "expert ranked first" a PASS criterion; it is not a
   paper claim (the paper works without an expert), so it was moved to the informative checks. Then the
   scoring notebooks differ in cell order (picknplace has the rollout loader at code cell 5, wiping has the
   value-map figure there): fixed by running each scoring notebook up to the first cell containing
   `rollout_files` (`ValueError: need at least one array to concatenate` otherwise).
6. Re-ran with DEMO_SEED 1..4 (the upstream child-generation cell is unseeded): conclusions identical
   (expert U 0.27-0.52, never first; Child1 Noisy always U=1.000; same B/C checks).
7. Final run: `docker run --rm --cpus=3`, ~10 s wall (load average 0.82 at 05:53).

## Result
Excerpt of the final run (`[demo] ... cell N ok` lines and numpy divide-by-zero warnings from
`np.gradient` inside the upstream `PeriodicDMP.generate` removed):

```
========== [A] Demo_utility/Data_utility.ipynb (scoring + DMP, no training) ==========
Trajectory 0 MI score: 39.1105
Trajectory 1 MI score: 120.7982
Trajectory 2 MI score: 9.5838
Trajectory 3 MI score: 2.0483
Original Expert | Final Score: 0.524
Child 1: Noisy | Final Score: 0.975
Child 2: Simplified | Final Score: 1.000
Child 3: Distorted | Final Score: 0.590
Child 4: Exaggerated | Final Score: 0.000

[demo] A: per-demo metrics (raw) and normalized utility score
demo                   Smooth   Closed      Sym       MI      U
Expert                 0.1419   0.0000   0.2621   0.0011  0.524
Child1 Noisy          19.7296   0.3582   0.1329   0.1308  0.975
Child2 Simplified      0.2859   0.6468   0.2736   0.4040  1.000
Child3 Distorted       0.9403   0.0639   0.2514   0.0321  0.590
Child4 Exaggerated     0.5211   0.0000   0.3982   0.0069  0.000
[demo] A: highest-utility child demo = Child2 Simplified (U=1.000)
[demo] A: periodic DMP (20 basis) fit to Child1, mean point error = 0.1566

========== [B] utility score on released noisy vs cleaned demos ==========

[demo] B: picknplace
demo         Smooth   Closed      Sym       MI      U
noisy0      19.9987   0.3299   0.1654   0.1103  1.000
noisy1       0.4428   1.4300   0.2755   0.2341  0.828
noisy2       0.8886   0.0399   0.2531   0.0503  0.643
noisy3       0.5211   0.0000   0.3982   0.0069  0.000
clean0       0.6570   0.3654   0.2810   0.1170  0.693
clean1       0.1956   0.2715   0.3347   0.0533  0.309
clean2       0.2561   0.4952   0.3317   0.0501  0.245
clean3       0.2625   0.0766   0.3902   0.0332  0.101
[demo] B: picknplace: mean U noisy=0.618 cleaned=0.337 | smoothness noisy=5.4628 cleaned=0.3428 | closure noisy=0.4500 cleaned=0.3022

[demo] B: weaving
demo         Smooth   Closed      Sym       MI      U
noisy0      20.4944   0.1287   0.0516   0.1339  1.000
noisy1       0.2740   0.0882   0.1931   0.1880  0.618
noisy2       0.5846   0.0000   0.1309   0.0917  0.644
noisy3       0.3094   0.0000   0.1406   0.0173  0.267
clean0       0.2714   0.2753   0.0628   0.1743  0.993
clean1       0.1969   0.2530   0.0807   0.0615  0.434
clean2       0.2209   0.2290   0.1388   0.0533  0.124
clean3       0.2616   0.2533   0.1592   0.0573  0.000
[demo] B: weaving: mean U noisy=0.632 cleaned=0.388 | smoothness noisy=5.4156 cleaned=0.2377 | closure noisy=0.0542 cleaned=0.2526

[demo] B: wiping
demo         Smooth   Closed      Sym       MI      U
noisy0      19.6845   0.4752   0.0612   0.1197  0.211
noisy1       0.2590   0.3186   0.1109   0.3444  0.595
noisy2       0.7134   0.0146   0.1203   0.2201  0.445
noisy3       0.2837   0.0242   0.0797   0.2284  0.670
clean0       0.8115   0.1099   0.1102   0.1248  0.230
clean1       0.2841   0.0164   0.0734   0.3602  1.000
clean2       0.3312   0.2860   0.1636   0.1919  0.000
clean3       0.3134   0.1842   0.0799   0.1854  0.481
[demo] B: wiping: mean U noisy=0.480 cleaned=0.428 | smoothness noisy=5.2352 cleaned=0.4351 | closure noisy=0.2081 cleaned=0.1491

========== [C] scoring notebooks: DMP + KDE value map, reward on demos ==========
Original data shape: (4, 300, 4)
Shape of the last trajectory: (300, 4)
[demo] C: picknplace: KDE-reward noisy  = [21.24, 28.42, 34.8, 76.79]  mean 40.31  (norm 0.343+-0.389)
[demo] C: picknplace: KDE-reward cleaned= [21.61, 27.06, 32.75, 48.38]  mean 32.45  (norm 0.202+-0.180)
Original data shape: (4, 300, 4)
Shape of the last trajectory: (300, 4)
[demo] C: weaving: KDE-reward noisy  = [149.01, 110.3, 144.64, 93.77]  mean 124.43  (norm 0.399+-0.165)
[demo] C: weaving: KDE-reward cleaned= [209.09, 122.58, 125.57, 68.33]  mean 131.39  (norm 0.448+-0.357)
Original data shape: (4, 300, 4)
Shape of the last trajectory: (300, 4)
[demo] C: wiping: KDE-reward noisy  = [75.52, 82.94, 86.7, 163.35]  mean 102.13  (norm 0.432+-0.330)
[demo] C: wiping: KDE-reward cleaned= [99.3, 100.63, 55.49, 87.22]  mean 85.66  (norm 0.280+-0.169)

========== claim checks (informative, not part of PASS) ==========
[demo] CHECK NO   A: utility score ranks the expert demo first
[demo] CHECK NO   B: picknplace: cleaned demos have higher mean utility than noisy
[demo] CHECK NO   B: weaving: cleaned demos have higher mean utility than noisy
[demo] CHECK NO   B: wiping: cleaned demos have higher mean utility than noisy
[demo] CHECK NO   C: picknplace: cleaned demos have higher value-map reward than noisy
[demo] CHECK YES  C: weaving: cleaned demos have higher value-map reward than noisy
[demo] CHECK NO   C: wiping: cleaned demos have higher value-map reward than noisy
[demo] figures written to /tmp/demo_out: 11 files
[demo] RESULT: PASS
```

Observations:
- The pipeline runs end to end without training; 11 figures (child drawings, utility-annotated drawings,
  DMP fit, wiping value map) are written to `/tmp/demo_out`.
- **Utility score.** On the notebook's own synthetic example the clean expert gets U=0.52 and the
  heavily noise-corrupted Child 1 gets 0.975 (seeds 1-4: Child 1 always 1.000, expert 0.27-0.52). The
  expert's KSG MI is ~0.001 (deterministic smooth curve) and MI enters with weight +0.5, so additive noise
  raises the score; the smoothness loss (19.7 vs 0.14) cannot compensate because all terms are min-max
  normalised over only 5 demos.
- The released `pic_noisy.npy` demo 3 has exactly the metrics of the synthetic "Child 4: Exaggerated"
  (Smooth 0.5211, Sym 0.3982, Closed 0), i.e. the pick-and-place noisy set was produced by this
  notebook's degradation functions.
- **Noisy vs cleaned (released data, extension).** Cleaned demos are much smoother (mean smoothness loss
  ~5.4 -> 0.24-0.44 in all tasks) but have lower mean utility than the noisy ones in all three tasks
  (0.62->0.34, 0.63->0.39, 0.48->0.43), and lower KDE value-map reward for pick-and-place (40.3->32.5) and
  wiping (102.1->85.7), higher only for weaving (124.4->131.4). These are scores of demonstrations, not of
  trained policies, so they are not the paper's evaluation; they do not support the claim that cleaning
  raises the task scores by the paper's own metrics either.
- Paper numbers: not available (no accessible PDF / tables), so no quantitative comparison was possible.

## How to reproduce
```bash
git clone -b osrr-replication https://github.com/OpenSourceRoboticsRepos/FocasLab__ICRA-IL-2026.git
cd FocasLab__ICRA-IL-2026
docker build --progress=plain -t osrr/focaslab__icra-il-2026:demo .
mkdir -p demo_out
docker run --rm --cpus=3 --name osrr_icrail -v $PWD/demo_out:/tmp/demo_out osrr/focaslab__icra-il-2026:demo
# optional: -e DEMO_SEED=<n> to change the seed of the synthetic child-demo generation
```
Expected: tables for stages A/B/C, informative `[demo] CHECK` lines and `[demo] RESULT: PASS`.

## Limitations / notes
- Not run (training, out of scope): LSTM demo cleaning (Data_utility cells 13-15) and all IL baselines in
  `allmodel*.ipynb`; therefore no policy rollouts and none of the paper's model-comparison results.
- The scoring notebooks' rollout files (`bc_/traj-bc_/ileed_/neural-ode_rollouts_{cleaned,noisy}.npy`)
  are not released; the KDE reward was computed on the released demonstrations instead.
- `Demo_utility/*_NODE_model.eqx` weights are released but undocumented/unused; I could not find an
  activation/time-scale/normalisation that makes them reproduce the demos (see Steps 3), so no NODE
  inference is reported.
- Data_utility cell 0 needs `/content/trajs_loop_4.txt` and `gmr` (Colab), not released; it is only the
  data loader of the NODE reference code and its outputs are overwritten by later cells.
- The child-demo generation in the notebook is unseeded upstream; the demo seeds it (`DEMO_SEED`, default 0).
- CPU only (3 cores); the GPU was not used. Image 1.37 GB (mostly CPU torch, which the notebooks use only
  for tensor wrappers).

## Rerun (2026-12-12): training
Run on the training machine (i7, 16 threads, RTX 3080 Laptop, unused: the notebooks hard-code `device = "cpu"`
and the models are tiny 2-D MLP/GRU/Transformer policies). The earlier run skipped this part because it
needs training. The Docker files were taken from the published fork branch `osrr-replication`.

**There is no simulator.** The "rollouts" are integrated with `s_{t+1} = s_t + a_t*dt` in the 2-D state
space (`rollout_policy`, notebook cell 20). The success metric is the KDE value-map reward of the scoring
notebooks, min-max normalised over all models. Policy evaluation can therefore run fully headless. The
caller asked about "utility-weighted" policies. The repo has no such variant: the notebooks compare only
noisy vs LSTM-cleaned demos (`allmodelnosiy` / `allmodelcleaned`). Traj-BC uses fixed heuristic weights, not the utility score.

**Paper numbers.** The paper PDF is still unavailable. The bar-plot cells of `picknplace/scoring/scoring copy.ipynb`
and `weaving/scoring/scoring copy.ipynb` hard-code the normalised rewards that the figure plots. These are
used as the reference ("paper"). Wiping has no hard-coded values.

### Steps
1. Fetched the fork branch and restored `Dockerfile`, `docker/run_demo.py` and `CLAUDE.md` as untracked files.
   Added `torchdiffeq==0.2.5` (`--no-deps`), which the NODE cells import, and a non-root `USER demo`. The default demo still
   prints `[demo] RESULT: PASS`.
2. Wrote `docker/train_eval.py`. For each task and demo set, it writes the code cells of
   `allmodel{nosiy,cleaned}.ipynb` unchanged to a script (only the last plot-only cell is dropped, with Agg
   backend) and runs it with `python3` in a subprocess, 6 in parallel. Each script trains BC, Traj-BC, BC-RNN, ILEED, BC-Gaussian,
   BC-GMM, BC-Transformer (120 epochs; ILEED 60+90) and a Neural ODE (2000 epochs; 20 in `wiping/allmodelnosiy`),
   then saves 50 rollouts per model (horizons 350 / 1000 / 900, as in each notebook). Next it runs the scoring
   notebook (DMP on the reference noisy demo, then a KDE value map) and its normalisation cell on those rollouts, with `base_path` pointed at
   the output dir. As an extension, it also scores all 8 models. Optional env vars: `SEED` (replaces the notebooks' `seed(0)`) and `NODE_EPOCHS`.
3. Smoke test (picknplace, NODE 5 epochs): 2.7 min, plumbing OK. The NODE cost was about 1.5 s/epoch at that point.
4. Full schedule, seeds 0 and 1 in parallel (8 CPUs each). The NODE trainings slowed down a lot as the learnt dynamics
   stiffened (adaptive dopri5). After 78 min no NODE had finished, so I stopped seed 1 and gave seed 0 13 CPUs.
   I then reran seed 1 with `NODE_EPOCHS=200` (the other models keep the paper schedule). That run took 80 min on 3 CPUs.
   Seed 0 (paper schedule) finished in 177 min. All runs were CPU-only. Total training wall time was ~4.3 h, more than the 2.5 h
   cap: the NODE cost was not predictable from the smoke test.
5. Problems:
   - `wiping/allmodelcleaned` NODE at 2000 epochs aborted in seed 0 with
     `AssertionError: underflow in dt 0.0` (torchdiffeq). This is an upstream training instability, so seed 0 has no
     wiping-cleaned rollouts.
   - `wiping/allmodelnosiy` has no `results` cell. My appended loss print raised `NameError` after the
     rollouts had been saved, so the rollouts are valid. The print is now guarded, and the image was rebuilt after these runs.
   - `NODE_EPOCHS=200` in seed 1 also overrode the 20 epochs of wiping-noisy.

### Result
Normalised value-map reward, mean (std over 50 rollouts). "Paper" values are the ones hard-coded in the scoring notebooks:

| task / model | paper cleaned | paper noisy | seed 0 cleaned | seed 0 noisy | seed 1* cleaned | seed 1* noisy |
|---|---|---|---|---|---|---|
| pnp BC | 0.450 | 0.369 | 0.389 | 0.410 | 0.423 | 0.621 |
| pnp Traj-BC | 0.463 | 0.289 | 0.405 | 0.545 | 0.393 | 0.585 |
| pnp ILEED | 0.508 | 0.090 | 0.378 | 0.021 | 0.245 | 0.297 |
| pnp NODE | 0.630 | 0.594 | 0.275 | 0.135 | 0.221 | 0.200 |
| weaving BC | 0.320 | 0.298 | 0.294 | 0.326 | 0.382 | 0.389 |
| weaving Traj-BC | 0.356 | 0.302 | 0.332 | 0.313 | 0.302 | 0.346 |
| weaving ILEED | 0.422 | 0.338 | 0.387 | 0.362 | 0.725 | 0.513 |
| weaving NODE | 0.695 | 0.518 | 0.725 | 0.995 | 0.538 | 0.514 |
| wiping BC | - | - | (NODE diverged) | 0.506 | 0.421 | 0.287 |
| wiping Traj-BC | - | - | - | 0.430 | 0.583 | 0.241 |
| wiping ILEED | - | - | - | 0.122 | 0.137 | 0.186 |
| wiping NODE | - | - | - | 0.495 | 0.901 | 0.308 |

\* seed 1: Neural ODE trained for 200 epochs instead of 2000. The other models use the paper schedule. In seed 0, the
wiping-cleaned NODE crash killed the whole wiping-cleaned script, so none of its models were scored. Normalisation is over the
models present in each run, so absolute values are only comparable within a column pair.

Seed-0 output excerpt:
```
[demo] training picknplace/noisy: exit 0, 155.3 min
[demo] training picknplace/cleaned: exit 0, 161.2 min
[demo] training weaving/noisy: exit 0, 161.2 min
[demo] training weaving/cleaned: exit 0, 171.3 min
[demo] training wiping/noisy: exit 1, 171.3 min      (NameError in my loss print, rollouts saved)
[demo] training wiping/cleaned: exit 1, 171.3 min    (NODE: AssertionError: underflow in dt 0.0)
[demo] CHECK NO  picknplace: BC cleaned 0.389 > noisy 0.410
[demo] CHECK NO  picknplace: Traj-BC cleaned 0.405 > noisy 0.545
[demo] CHECK YES picknplace: ILEED cleaned 0.378 > noisy 0.021
[demo] CHECK YES picknplace: NeuralODE cleaned 0.275 > noisy 0.135
[demo] CHECK NO  weaving: BC cleaned 0.294 > noisy 0.326
[demo] CHECK YES weaving: Traj-BC cleaned 0.332 > noisy 0.313
[demo] CHECK YES weaving: ILEED cleaned 0.387 > noisy 0.362
[demo] CHECK NO  weaving: NeuralODE cleaned 0.725 > noisy 0.995
[demo] total wall time 176.6 min
```
Extension (all 8 models, seed 0, picknplace, cleaned / noisy): BC-RNN 0.570/0.079, BC-GMM 0.416/0.209,
BC-Transformer 0.174/0.021, BC-Gaussian 0.426/0.650.

Observations:
- **Claim (cleaned demos give better policies).** The notebook values show cleaned > noisy for all 8 model-task pairs.
  Here, cleaned > noisy holds in 4/8 pairs for seed 0 and in 6/12 for seed 1 (3/4 in wiping). The ranking flips between seeds for the
  same model (e.g. pnp ILEED: 0.378 vs 0.021 in seed 0, 0.245 vs 0.297 in seed 1). The rollouts start from
  random perturbations of one initial state, and the reward is min-max normalised over a few models, so seed-to-seed variance is
  of the same size as the claimed effect.
- **Magnitudes.** The weaving BC/Traj-BC/ILEED values of seed 0 are close to the notebook values (within 0.04). The ILEED-noisy
  collapse on pick-and-place (0.021 vs paper 0.090) also appears in seed 0. The NODE values do not match
  (pnp 0.28/0.14 vs 0.63/0.59; weaving noisy 0.995 vs 0.518).
- Training at the paper schedule is dominated by the Neural ODE (2-2.9 h per run at 2000 epochs on CPU, about 13 s for the
  other seven models together) and is unstable on wiping-cleaned.

### How to reproduce (training)
```bash
git clone -b osrr-replication https://github.com/OpenSourceRoboticsRepos/FocasLab__ICRA-IL-2026.git
cd FocasLab__ICRA-IL-2026
docker build --progress=plain -t osrr/focaslab__icra-il-2026:demo .
mkdir -p train_out && chmod 777 train_out
docker run --rm --cpus=12 --name osrr_icrail_train -v $PWD/train_out:/out -e OUT=/out -e SEED=0 \
  osrr/focaslab__icra-il-2026:demo python3 docker/train_eval.py
# about 3 h on CPU; add -e NODE_EPOCHS=200 for the reduced Neural-ODE schedule (~1 h on 3 CPUs); -e TASKS=picknplace
```
Outputs: per-task train logs, rollouts (`*_rollouts_{noisy,cleaned}.npy`), `scores_*.json`, `summary.json`, then the
claim-check lines and `[demo] RESULT: PASS|FAIL`. PASS requires every training script to exit 0, so the seed-0 run above
printed FAIL because of the wiping-cleaned NODE divergence.

### Limitations (rerun)
- Two seeds only. Seed 1 used a reduced NODE schedule (200 epochs). The paper's seed count and NODE settings are not stated in the
  repo.
- The GPU was not used: the upstream code is CPU-only and the models are tiny.
- No wiping reference values exist in the repo. The pnp/weaving references are the values hard-coded in the notebooks, not
  values read from the paper PDF.
