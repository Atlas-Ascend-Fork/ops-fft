# fft1_d

## 基本信息

- **算子提交人**：syopp
- **算子目录**：`src/fft1_d/`
- **接口文档**：[FFT_1D（aclfftExecC2C）](../../docs/zh/API_Reference/FFT_1D.md)
- **支持的芯片**：Ascend 950、Ascend 910B
- **支持的数据类型**：FP32

## 功能说明

对一维复数序列执行快速傅里叶变换（FFT），即复数到复数（C2C）的一维离散傅里叶变换。

- 正向变换（`ACLFFT_FORWARD`）：$y[k]=\sum_{n=0}^{N-1}x[n]\cdot e^{-j2\pi kn/N}$，无缩放。
- 逆向变换（`ACLFFT_BACKWARD`）：$x[n]=\sum_{k=0}^{N-1}y[k]\cdot e^{j2\pi kn/N}$，结果乘以 N（未归一化）。

对应的宿主侧接口为 `aclfftPlan1d`（Plan 创建）与 `aclfftExecC2C`（执行）。

## 参数说明

**输入**：

| 参数 | 说明 |
| --- | --- |
| x | 输入张量（一维复数序列，FP32） |

**输出**：

| 参数 | 说明 |
| --- | --- |
| y | 输出张量（FFT 结果，一维复数序列，FP32） |

## 目录结构

```
src/fft1_d/
├── fft1_d.h                # 算子对外头文件
├── arch35/                 # Ascend950 特有实现
│   ├── fft1_d_exec_api.cpp # 算子执行入口
│   ├── fft/                # 基础 FFT 实现
│   └── mix/                # 混合基 FFT 实现
├── arch32/                 # Ascend910B 实现
│   ├── fft1_d_exec_api.cpp # 算子执行入口
│   ├── fft_b/              # 基础 FFT 实现
│   ├── fft_n/              # 点数维 FFT 实现
│   ├── fft_stride/         # 步长维 FFT 实现
│   ├── fft_mix/            # 混合基 FFT 实现
│   └── dft/                # 直接 DFT 实现
└── tests/                  # 算子测试
```
