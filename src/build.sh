#!/bin/bash
cd /content/megascale-world/src
I="-I/usr/local/cuda/include -I../third_party/optix-dev/include"
if [ rt.cpp -nt ../librt.so -o shared.h -nt ../librt.so ]; then g++ -O2 -fopenmp -shared -fPIC $I rt.cpp -o ../librt.so -L/usr/local/cuda/lib64 -lcudart -ldl -L/usr/lib64-nvidia -lcuda || exit 1; fi
nvcc -w --optix-ir -std=c++17 -O3 --use_fast_math $I dev.cu -o ../dev.optixir 2>&1 | grep -vE "warning|^$|declared but never|Remark|\^" ; ls -la ../dev.optixir | cut -c20-
