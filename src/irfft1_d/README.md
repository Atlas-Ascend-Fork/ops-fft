# irfft1_d

## 基本信息

- **算子提交人**：syopp
- **算子目录**：`src/irfft1_d/`
- **接口文档**：[FFT_1D（aclfftExecC2R）](../../docs/zh/API_Reference/FFT_1D.md)
- **支持的芯片**：Ascend 950、Ascend 910B
- **支持的数据类型**：FP32

## 功能说明

对一维复数序列执行逆快速傅里叶变换（IFFT），即复数到实数（C2R）的一维逆离散傅里叶变换，输出实数序列。

- 逆向变换（`ACLFFT_BACKWARD`）：$x[n]=\sum_{k=0}^{N-1}y[k]\cdot e^{j2\pi kn/N}$，结果乘以 N（未归一化）。

对应的宿主侧接口为 `aclfftPlan1d`（Plan 创建）与 `aclfftExecC2R`（执行）。

## 参数说明

**输入**：

| 参数 | 说明 |
| --- | --- |
| x | 输入张量（一维复数序列，FP32） |

**输出**：

| 参数 | 说明 |
| --- | --- |
| y | 输出张量（IFFT 结果，一维实数序列，FP32） |

## 目录结构

```
src/irfft1_d/
├── irfft1_d.h              # 算子对外头文件
├── arch35/                 # Ascend950 特有实现
│   ├── irfft1_d_exec_api.cpp # 算子执行入口
│   └── fft/                # FFT 实现与 Tiling 定义
├── arch32/                 # Ascend910B 实现
│   ├── irfft1_d_exec_api.cpp # 算子执行入口
│   ├── c2r_fft/            # 复数到实数 FFT 实现
│   └── dft/                # 直接 DFT 实现
└── tests/                  # 算子测试
```
