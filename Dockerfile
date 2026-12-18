# Build: CUDA toolkit for nvcc. The CUDA runtime is linked statically, so the
# final image only needs the driver libraries the NVIDIA container runtime mounts.
FROM nvidia/cuda:13.0.2-devel-ubuntu24.04 AS build
RUN apt-get update && apt-get install -y --no-install-recommends cmake ninja-build && rm -rf /var/lib/apt/lists/*
WORKDIR /src
COPY CMakeLists.txt ./
COPY src src
COPY tools tools
COPY third_party third_party
# znver4 is what GCC 13 picks with -march=native on the Zen 5 this engine is built for.
ARG NC_MARCH=znver4
ARG NC_CUDA_ARCH=89
RUN cmake -S . -B build -G Ninja -DNC_MARCH=${NC_MARCH} -DNC_CUDA_ARCH=${NC_CUDA_ARCH} \
    && cmake --build build --target nc-server nc-run nc-tokenize

FROM ubuntu:24.04
RUN apt-get update && apt-get install -y --no-install-recommends libstdc++6 curl && rm -rf /var/lib/apt/lists/*
COPY --from=build /src/build/nc-server /src/build/nc-run /src/build/nc-tokenize /usr/local/bin/
ENV NVIDIA_VISIBLE_DEVICES=all NVIDIA_DRIVER_CAPABILITIES=compute,utility
USER 1000:1000
EXPOSE 8080
ENTRYPOINT ["nc-server"]
CMD ["--host", "0.0.0.0", "--port", "8080"]
