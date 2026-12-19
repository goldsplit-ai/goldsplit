# Build from the repository root for linux/amd64. CUDA 13.0.2, Ubuntu 24.04, uv 0.13.4.
FROM ghcr.io/astral-sh/uv:0.13.4@sha256:f0a9c230906ab004ce4786b6e0c60995e30b2bdf585c51377026838573720993 AS uv
FROM docker.io/nvidia/cuda:13.0.2-devel-ubuntu24.04@sha256:0eee3094c71518ad31d011a594ae6ed6de72959ee07e318cb31cffe71690e90c
COPY --from=uv /uv /usr/local/bin/uv
ENV CUDA_HOME=/usr/local/cuda VLLM_NO_USAGE_STATS=1 GOLDSPLIT_ENGINE_BACKEND=vllm \
    GOLDSPLIT_CACHE_CONTENT_AUDIT_ONLY=1 VLLM_PLUGINS=goldsplit PATH="/opt/venv/bin:${PATH}"
RUN apt-get update && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
    python3.12-dev build-essential libnuma1 libgomp1 libibverbs1 libsndfile1 libgl1 libglib2.0-0 \
    ca-certificates ninja-build git && rm -rf /var/lib/apt/lists/* \
 && uv venv --python /usr/bin/python3.12 /opt/venv
COPY examples/arena_inputs/qwen435b/requirements.txt /opt/requirements.txt
RUN uv pip install --no-cache --python /opt/venv/bin/python --only-binary :all: \
    --exclude-newer 2026-12-19T00:00:00Z -r /opt/requirements.txt
WORKDIR /opt/source
COPY pyproject.toml LICENSE NOTICE ./
COPY goldsplit/ goldsplit/
RUN uv pip install --no-cache --python /opt/venv/bin/python --no-deps --no-build-isolation --no-index . \
 && printf 'import goldsplit.bootstrap\n' > "$(python -c 'import sysconfig; print(sysconfig.get_path("purelib"))')/goldsplit.pth"
COPY examples/arena_inputs/qwen435b/ examples/arena_inputs/qwen435b/
USER 65534:65534
ENV HOME=/tmp HF_HUB_OFFLINE=1
RUN python -I -c 'import sys, importlib.metadata as m, torch, vllm, cutlass, transformers; \
assert "goldsplit.bootstrap" in sys.modules; \
assert vllm.__version__ == "0.35.0rc1.dev267+g937ab3837" and transformers.__version__ == "5.25.1"; \
assert m.version("torch") == "2.14.0" and torch.version.cuda.startswith("13."); \
assert [e.value for e in m.entry_points(group="vllm.general_plugins") if e.name=="goldsplit"] == ["goldsplit.integrations.vllm_plugin:register"]' \
 && python -I -m goldsplit.cli verify examples/arena_inputs/qwen435b/controls/combined
CMD ["bash"]
