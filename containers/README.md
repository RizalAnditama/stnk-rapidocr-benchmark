# Containers

Recipes for containerizing the STNK RapidOCR benchmark environment:

- `Dockerfile`: multi-stage build (`ghcr.io/prefix-dev/pixi:0.83.0` -> `ubuntu:24.04`)
  installed strictly from `pixi.lock` (`pixi install --locked`).
- `apptainer.def`: Apptainer wrapper for Linux/HPC clusters.
