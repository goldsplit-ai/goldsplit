ARG SGLANG_IMAGE=lmsysorg/sglang@sha256:efac853b46811ccb760545b7b29e7119bdf907537ccf6e863fac3011fe8b98de
FROM ${SGLANG_IMAGE}
LABEL org.opencontainers.image.source="https://github.com/goldsplit-ai/goldsplit" org.opencontainers.image.title="Goldsplit Inkling 2 Mini H200 qualification worker"
# The dependency relocation is a 22 GB layer that never changes between source
# revisions; it stays above COPY so a source-only rebuild reuses it.
RUN rmdir /usr/local/lib/python3.12/dist-packages \
 && mv /opt/sglang/lib/python3.12/site-packages /usr/local/lib/python3.12/dist-packages \
 && ln -s /usr/local/lib/python3.12/dist-packages /opt/sglang/lib/python3.12/site-packages
COPY src /opt/goldsplit-source
RUN /opt/sglang/bin/python -m pip install --no-deps --no-build-isolation --no-index /opt/goldsplit-source \
 && printf 'import goldsplit.bootstrap\n' > /usr/local/lib/python3.12/dist-packages/goldsplit.pth
USER 65534:65534
RUN HOME=/tmp /usr/bin/python3.12 -I -c 'import goldsplit, goldsplit.bootstrap, sglang, torch; from sglang.srt.models.inkling2 import Inkling2LoopForConditionalGeneration; print(goldsplit.__file__, sglang.__version__, torch.__version__)'
USER 0:0
