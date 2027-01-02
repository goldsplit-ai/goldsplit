ARG SGLANG_IMAGE=lmsysorg/sglang-nightly:nightly-dev-20261229-7d214fd5@sha256:5deb3d613b7c92d8a6c499407d3f792b2b9d1cf6d0bd6d96a5b13a7c246c67f7
FROM ${SGLANG_IMAGE}
LABEL org.opencontainers.image.source="https://github.com/goldsplit-ai/goldsplit" org.opencontainers.image.title="Goldsplit DeepSeek-V4.1-Flash-1214 B300 qualification worker"
# The dependency relocation is a layer of about 20 GB that never changes between
# source revisions; it stays above COPY so a source-only rebuild reuses it.
RUN rmdir /usr/local/lib/python3.12/dist-packages \
 && mv /opt/sglang/lib/python3.12/site-packages /usr/local/lib/python3.12/dist-packages \
 && ln -s /usr/local/lib/python3.12/dist-packages /opt/sglang/lib/python3.12/site-packages
# The worker's request loop imports orjson, which SGLang does not ship; without it the
# first stock pair died before its first timed turn (1214 on B300, 2026-12-17).
RUN /opt/sglang/bin/python -m pip install --no-cache-dir --no-deps --only-binary :all: orjson==3.13.0
COPY src /opt/goldsplit-source
# SGLang's garbage collector hook lists every live object while other threads build tuples, which
# killed a stock boot while it loaded its kernels (B300, 2026-12-29). This is the loader part of
# sgl-project/sglang#62551, merged ten hours after this nightly was cut. The second patch puts the
# engine's ten busiest threads on the cores the validator timed as the machine's fastest. Left to the
# kernel, all eight schedulers ran on half-speed cores of a Xeon 6776P (B300, 2027-01-02).
RUN for name in sglang-62551 arena-cpus; do \
  patch -d /sgl-workspace/sglang -p1 --fuzz=0 < /opt/goldsplit-source/examples/arena_inputs/dsv41flash/$name.patch || exit 1; done
RUN /opt/sglang/bin/python -m pip install --no-deps --no-build-isolation --no-index /opt/goldsplit-source \
 && printf 'import goldsplit.bootstrap\n' > /usr/local/lib/python3.12/dist-packages/goldsplit.pth
USER 65534:65534
RUN HOME=/tmp /usr/bin/python3.12 -I -c 'import goldsplit, goldsplit.bootstrap, orjson, sglang, torch; from sglang.srt.models.deepseek_v4 import DeepseekV4ForCausalLM; print(goldsplit.__file__, sglang.__version__, torch.__version__)' \
 && sgl-router --version
USER 0:0
