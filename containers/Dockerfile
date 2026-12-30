# Container image of the STNK RapidOCR benchmark environment, built from pixi.lock.
#
# Build from the project root:
#   docker build --platform linux/amd64 -f containers/Dockerfile \
#     --build-arg ENV_NAME=default -t stnk-rapidocr-benchmark:0.1.0 .
#
# Run the full reproducible pipeline inside the container:
#   docker run --rm --platform linux/amd64 -v "$PWD":/work -w /work \
#     --user "$(id -u):$(id -g)" -e HOME=/tmp stnk-rapidocr-benchmark:0.1.0 \
#     bash -c "python -m scripts.generate_synthetic_stnk_corpus && python -m scripts.run_repro_benchmark && quarto render reports/report.qmd"

ARG PIXI_VERSION=0.83.0

FROM ghcr.io/prefix-dev/pixi:${PIXI_VERSION} AS build
ARG ENV_NAME=default
WORKDIR /opt/project
COPY pixi.toml pixi.lock ./
RUN pixi install --locked --environment ${ENV_NAME}
RUN pixi shell-hook --environment ${ENV_NAME} --shell bash > /shell-hook.sh \
 && printf '#!/bin/bash\n' > /entrypoint.sh \
 && cat /shell-hook.sh >> /entrypoint.sh \
 && printf 'exec "$@"\n' >> /entrypoint.sh

FROM ubuntu:24.04 AS production
ARG ENV_NAME=default
LABEL org.opencontainers.image.description="STNK RapidOCR reproducible environment (${ENV_NAME}), built from pixi.lock"
COPY --from=build /opt/project/.pixi/envs/${ENV_NAME} /opt/project/.pixi/envs/${ENV_NAME}
COPY --from=build --chmod=0755 /entrypoint.sh /entrypoint.sh
ENV PATH=/opt/project/.pixi/envs/${ENV_NAME}/bin:$PATH
WORKDIR /work
ENTRYPOINT ["/entrypoint.sh"]
CMD ["bash"]
