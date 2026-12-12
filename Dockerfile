# OSRR replication image for FocasLab/ICRA-IL-2026
# ("Beyond the Teacher: Leveraging Mixed-Skill Demonstrations for Robust Imitation Learning", ICRA 2026).
#
# CPU-only, training-free demo: runs the non-training cells of the upstream notebooks verbatim
# (demo-utility scoring, periodic-DMP canonical shape, KDE value-map reward) on the synthetic
# example and on the released noisy / LSTM-cleaned demonstrations of the three tasks.
# The LSTM cleaning and the IL baselines (BC, Traj-BC, ILEED, NODE, ...) are training and are not run.
#
# Build:  docker build --progress=plain -t osrr/focaslab__icra-il-2026:demo .
# Run:    docker run --rm --cpus=3 --name osrr_icrail osrr/focaslab__icra-il-2026:demo
#         (figures: add  -v $PWD/demo_out:/tmp/demo_out ; env DEMO_SEED [0])
# Output ends with  [demo] RESULT: PASS|FAIL
#
# Training run (IL policies on noisy vs LSTM-cleaned demos, then the KDE value-map scoring):
#   docker run --rm --cpus=12 --name osrr_icrail_train -v $PWD/train_out:/out -e OUT=/out \
#     osrr/focaslab__icra-il-2026:demo python3 docker/train_eval.py
#   (env SEED [0], NODE_EPOCHS [notebook value], TASKS [picknplace,weaving,wiping]; CPU, as in the notebooks)
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 PIP_NO_CACHE_DIR=1 OMP_NUM_THREADS=3 MKL_NUM_THREADS=3
RUN pip install numpy==2.1.3 scipy==1.14.1 scikit-learn==1.5.2 matplotlib==3.9.2 pandas==2.2.3 \
 && pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cpu \
 && pip install --no-deps torchdiffeq==0.2.5

WORKDIR /workspace/repo
COPY Demo_utility ./Demo_utility
COPY picknplace ./picknplace
COPY weaving ./weaving
COPY wiping ./wiping
COPY docker ./docker
ENV REPO=/workspace/repo DEMO_OUT=/tmp/demo_out
RUN useradd -m -u 1000 demo
USER demo
CMD ["python3", "docker/run_demo.py"]
