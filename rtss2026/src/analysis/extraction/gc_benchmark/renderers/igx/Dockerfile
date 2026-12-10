FROM ubuntu:22.04@sha256:2edbbc5dc405e9612ba3584ce95480277e3eb374407b5505fe26f17df77c7dbc

ENV DEBIAN_FRONTEND=noninteractive
# Ubuntu security updates replace exact package revisions in the active archive.
# Keep the captured Ubuntu release and verify the rendered figures by SHA-256.
RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        python3 \
        python3-matplotlib \
        python3-numpy \
        python3-pil \
    && rm -rf /var/lib/apt/lists/*

ENTRYPOINT ["python3", "/package/scripts/reproduce.py"]
