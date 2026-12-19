# rfft1_d

## Overview

- **Contributor**: syopp
- **Operator directory**: `src/rfft1_d/`
- **API reference**: [FFT_1D (aclfftExecR2C, Chinese)](../../docs/zh/API_Reference/FFT_1D.md)
- **Supported chips**: Ascend 950 and Ascend 910B
- **Data type**: FP32

## Operation

Computes a one-dimensional real-to-complex (R2C) discrete Fourier transform. The spectrum of a real sequence has Hermitian symmetry, so the output stores only the nonredundant bins.

- Forward transform (`ACLFFT_FORWARD`): $y[k]=\sum_{n=0}^{N-1}x[n]\cdot e^{-j2\pi kn/N}$. The transform is unscaled.

On the host, call `aclfftPlan1d` to create a plan and `aclfftExecR2C` to execute it.

## Parameters

**Input**

| Parameter | Description |
| --- | --- |
| x | `N` real FP32 values per sequence |

**Output**

| Parameter | Description |
| --- | --- |
| y | `floor(N/2)+1` complex values per sequence, with interleaved FP32 real and imaginary components |

## Directory structure

```
src/rfft1_d/
├── rfft1_d.h                # Public operator header
├── rfft1_d_size_utils.h     # Output size calculations
├── arch35/                  # Ascend 950 implementation
│   ├── rfft1_d_exec_api.cpp # Execution entry point
│   ├── fast_dft/            # Fast direct DFT for small transforms
│   └── fft/                 # General FFT kernels and tiling
├── arch32/                  # Ascend 910B implementation
│   ├── rfft1_d_exec_api.cpp # Execution entry point
│   ├── dft/                 # Direct DFT
│   └── r2c_fft*/            # R2C FFT implementations for different transform lengths
└── tests/                   # Operator tests
```
