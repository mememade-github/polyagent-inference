# Build with the Basalt v0.7.3 Linux x64 release archive as described in REFERENCE.md.
FROM python:3.12-slim@sha256:4a68d3169325c47e1bafbb86425220f03fbdff6f079a419e8d39407183288217
WORKDIR /opt/basalt
COPY basalt-v0.7.3-linux-x64.tar.gz /tmp/basalt.tar.gz
RUN echo "800395a6520157e02096d9397548e8da0f492077e13b4c8fbc409659132852a3  /tmp/basalt.tar.gz" | sha256sum -c - \
    && tar -xzf /tmp/basalt.tar.gz --strip-components=1 \
    && python3 -m pip install --timeout 180 --no-cache-dir --only-binary=:all: -r requirements.txt \
       nvidia-cuda-runtime==13.0.96 nvidia-cublas==13.0.2.14
ENV LD_LIBRARY_PATH=/usr/local/lib/python3.12/site-packages/nvidia/cu13/lib \
    PYTHONUNBUFFERED=1
ENTRYPOINT ["/opt/basalt/bin/basalt", "serve"]
