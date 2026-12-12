# CLAUDE.md

## What this is
Code and data for "Beyond the Teacher: Leveraging Mixed-Skill Demonstrations for Robust Imitation Learning"
(Saharsh, Sonkar, Jagtap, Prakash; ICRA 2026; project page https://focaslab.github.io/beyondtheteacher/).
Pipeline for learning periodic tasks from naive (mixed-skill) 2D demonstrations:
1. score each demonstration with a *demo-utility score* (KSG mutual information between states and
   actions, minus weighted symmetry / closed-shape / smoothness losses, min-max normalised, beta=0.5),
2. fit a periodic DMP (20 Gaussian basis, least squares) to a chosen demo as the canonical shape,
3. train an LSTM that "cleans" all demos (MSE + smoothness + closure + symmetry + DMP shape loss),
4. train IL baselines (BC, Traj-BC, BC-RNN, ILEED, BC-Gaussian/GMM/Transformer, Neural ODE) on noisy
   vs cleaned demos and score their rollouts with a KDE state-visitation "value map" built from a DMP.

Everything is Jupyter notebooks (no package, no build system, no requirements file).

## Layout
- `Demo_utility/Data_utility.ipynb` - utility score + LSTM cleaning on a synthetic pick-and-place loop
  (cell 0 needs `/content/trajs_loop_4.txt`, not released). `*_NODE_model.eqx`: three Equinox MLPs
  (2-64-64-64-2) not referenced by any notebook.
- `picknplace/`, `weaving/`, `wiping/` - `*noisy*.npy` / `*cleaned*.npy` (4 demos x 300 steps x [x, y, vx, vy]),
  `allmodel{cleaned,nosiy}.ipynb` (training of all IL baselines + rollouts), `scoring/` (DMP + KDE value map,
  then loads `*_rollouts_{cleaned,noisy}.npy`, which are NOT in the repo).
- `PaperID_5057_ICRA2026_Supplementary_Video.mp4` - supplementary video.

## Run (no training)
Only the non-training cells are runnable without producing new models: Data_utility cells 1-12 and the
scoring notebooks up to the rollout-loading cell. Dependencies: numpy, scipy, scikit-learn, matplotlib, torch (CPU).

## Docker (replication)
- `Dockerfile` (python:3.12-slim, CPU torch 2.5.1) + `docker/run_demo.py`.
- `docker build --progress=plain -t osrr/focaslab__icra-il-2026:demo .`
- `docker run --rm --cpus=3 --name osrr_icrail [-v $PWD/demo_out:/tmp/demo_out] osrr/focaslab__icra-il-2026:demo`
- `run_demo.py` executes the upstream notebook cells verbatim (A: utility score + DMP on the synthetic
  demos; B: the same score on released noisy vs cleaned demos per task; C: scoring-notebook DMP + KDE value
  map, reward computed on the released demos since policy rollouts are not released), prints tables,
  informative claim checks, and `[demo] RESULT: PASS|FAIL` (PASS = all stages ran with finite outputs).
- ~10 s on 3 CPU cores; no GPU.

## Training run (added on the training machine)
`docker/train_eval.py` runs the `allmodel{nosiy,cleaned}.ipynb` code cells unchanged for the three tasks
(8 IL models each, 50 rollouts per model), six trainings in parallel on CPU (device is hard-coded to "cpu"
upstream), then the scoring notebook's value-map reward on those rollouts, and compares the normalised
rewards with the values hard-coded in the scoring notebooks' bar-plot cells:
`docker run --rm --cpus=12 -v $PWD/train_out:/out -e OUT=/out osrr/focaslab__icra-il-2026:demo python3 docker/train_eval.py`
(env SEED, NODE_EPOCHS, TASKS). The Neural ODE (2000 epochs, torchdiffeq dopri5) dominates the ~1 h wall time.
