ARG VLLM_IMAGE=vllm/vllm-openai:kimi-k31-cbadf19@sha256:70c8dc0e1e5815e30c00044666cb6f16d9c2b73e556e99365bf16310888ccd17
FROM ${VLLM_IMAGE}
LABEL org.opencontainers.image.source="https://github.com/goldsplit-ai/goldsplit" org.opencontainers.image.title="Goldsplit Kimi K3.1 Pro B300 qualification worker"
# vLLM is installed into the image's system interpreter (uv pip install --system), so goldsplit goes beside it and the
# .pth seam lands in that interpreter's own site-packages; the vllm.general_plugins entry point comes from the
# installed distribution metadata.
COPY src /opt/goldsplit-source
RUN python3 -m pip install --no-deps --no-build-isolation --no-index /opt/goldsplit-source \
 && printf 'import goldsplit.bootstrap\n' > "$(python3 -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')/goldsplit.pth"
USER 65534:65534
RUN HOME=/tmp python3 -I -c 'import sys, importlib.metadata as m, goldsplit, goldsplit.bootstrap, torch, vllm; from vllm.models import kimi_k3; assert [e.value for e in m.entry_points(group="vllm.general_plugins") if e.name == "goldsplit"] == ["goldsplit.integrations.vllm_plugin:register"]; print(sys.executable, goldsplit.__file__, vllm.__version__, torch.__version__)'
USER 0:0
