# irfft1_d

## Overview

- **Contributor**: syopp
- **Operator directory**: `src/irfft1_d/`
- **API reference**: [FFT_1D (aclfftExecC2R, Chinese)](../../docs/zh/API_Reference/FFT_1D.md)
- **Supported chips**: Ascend 950 and Ascend 910B
- **Data type**: FP32

## Operation

Computes a one-dimensional complex-to-real (C2R) inverse discrete Fourier transform.

- Inverse transform: $y[n]=\sum_{k=0}^{N-1}X[k]\cdot e^{j2\pi kn/N}$. The transform is unscaled. It does not apply a factor of $1/N$.

Here $N$ is the length of the real output sequence and $X$ is the full spectrum. Supply only the first `floor(N/2)+1` complex values in the input array `x`. For $0\le k\le\lfloor N/2\rfloor$, $X[k]=x[k]$. Hermitian symmetry determines the remaining bins, so $X[k]=\overline{x[N-k]}$.

On the host, call `aclfftPlan1d` to create a plan and `aclfftExecC2R` to execute it.

## Parameters

**Input**

| Parameter | Description |
| --- | --- |
| x | `floor(N/2)+1` complex values per sequence, with interleaved FP32 real and imaginary components |

**Output**

| Parameter | Description |
| --- | --- |
| y | `N` real FP32 values per sequence |

## Directory structure

```
src/irfft1_d/
├── irfft1_d.h                # Public operator header
├── arch35/                   # Ascend 950 implementation
│   ├── irfft1_d_exec_api.cpp # Execution entry point
│   └── fft/                  # FFT implementation and tiling definitions
├── arch32/                   # Ascend 910B implementation
│   ├── irfft1_d_exec_api.cpp # Execution entry point
│   ├── c2r_fft/              # Complex-to-real FFT
│   └── dft/                  # Direct DFT
└── tests/                    # Operator tests
```
