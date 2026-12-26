# The agent's sandbox image: SessionLens's training dependencies, nothing else.
# No torch / sentence-transformers: embeddings are precomputed outside and mounted as .npy files,
# which keeps the image small and every experiment fast on CPU.
FROM python:3.12-slim

RUN pip install --no-cache-dir \
        "numpy>=1.26" "pandas>=2.0" "scipy>=1.11" "scikit-learn==1.10.0" "joblib>=1.3" \
        "fastapi>=0.110" "pydantic>=2.0" "httpx>=0.27" "pytest>=8.0"

# Run as an unprivileged user; the harness also passes --user with your own uid so files the
# agent writes in /workspace are owned by you on the Mac.
RUN useradd --create-home --uid 1000 agent
ENV HOME=/tmp PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 MPLCONFIGDIR=/tmp
WORKDIR /workspace
USER agent
CMD ["sleep", "infinity"]
