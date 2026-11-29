# Batched negacyclic multiplication with an RNS NTT

A CUDA implementation of FHERMA `polynomial-multiplication/negacyclic-batched@1.0.0`.
It derives from [odd-roots](https://github.com/abhijithneilabraham/fherma-polymul/tree/f2c5f26adff384f5c38fd4d47d2a9cea13a53ed0/odd-roots);
see [NOTICE](NOTICE) for attribution and licenses. At the ranked point it uses
114 small primes, warp NTTs, and byte-matrix tensor-core conversion and CRT.

The encoder reads both operands with one grid launch per product, without
repacking. Products overwrite their consumed first operand. A single 64 MiB
pinned host buffer serves both upload and download. The graph performs and
synchronizes all arithmetic inside `fherma_run`.

Build on an NVIDIA CUDA system (`-DFHERMA_CUDA_ARCH=sm_86` overrides the
default native architecture):

```sh
cmake -S . -B build && cmake --build build
./build/solution /path/to/fherma-point
```

Supported points: `N=65536,W=1747` and `N=32768,W=868`, with `1 ≤ B ≤ 128`.
The full ranked shape was tested locally on an RTX 3050 Laptop against an
independent GMP oracle, using 128 different dense polynomial pairs. All output
bytes matched, SHA-256 `e8a5b1071c248ce6d0701eeeeeb64d8f749a3630684cdfcd1ef290f4cebaa28a`.
Local measurements are not official FHERMA scores.
