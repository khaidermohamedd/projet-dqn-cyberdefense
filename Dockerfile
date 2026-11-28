# Environnement reproductible du projet (CPU uniquement).
#   docker build -t dqn-cyber .
#   docker run --rm -v "${PWD}:/work" dqn-cyber python -m pytest -q
# Le code est monté dans /work : l'image ne contient que les dépendances.
FROM python:3.11-slim

# Un seul thread BLAS/OpenMP par processus : l'évaluation exacte passe de ~7 s à ~0,1 s
# (pas de sur-souscription des cœurs) et les entraînements tournent en parallèle, un par cœur.
ENV OPENBLAS_NUM_THREADS=1 \
    OMP_NUM_THREADS=1 \
    MKL_NUM_THREADS=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

# PyTorch CPU (roue officielle, beaucoup plus légère que la version CUDA)
RUN pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu

COPY requirements.txt /tmp/requirements.txt
RUN pip install -r /tmp/requirements.txt

WORKDIR /work
CMD ["python", "-m", "pytest", "-q"]
