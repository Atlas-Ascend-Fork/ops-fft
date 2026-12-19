# rfft1_d

## 基本信息

- **算子提交人**：syopp
- **算子目录**：`src/rfft1_d/`
- **接口文档**：[FFT_1D（aclfftExecR2C）](../../docs/zh/API_Reference/FFT_1D.md)
- **支持的芯片**：Ascend 950、Ascend 910B
- **支持的数据类型**：FP32

## 功能说明

对一维实数序列执行快速傅里叶变换（FFT），即实数到复数（R2C）的一维离散傅里叶变换，输出复数序列（Hermitian 对称，仅保留非冗余频谱）。

- 正向变换（`ACLFFT_FORWARD`）：$y[k]=\sum_{n=0}^{N-1}x[n]\cdot e^{-j2\pi kn/N}$，无缩放。

对应的宿主侧接口为 `aclfftPlan1d`（Plan 创建）与 `aclfftExecR2C`（执行）。

## 参数说明

**输入**：

| 参数 | 说明 |
| --- | --- |
| x | 每个序列输入 `N` 个实数（FP32） |

**输出**：

| 参数 | 说明 |
| --- | --- |
| y | 每个序列输出 `floor(N/2)+1` 个复数（FP32 实虚交错） |

## 目录结构

```
src/rfft1_d/
├── rfft1_d.h               # 算子对外头文件
├── rfft1_d_size_utils.h    # 输出尺寸计算工具
├── arch35/                 # Ascend950 特有实现
│   ├── rfft1_d_exec_api.cpp # 算子执行入口
│   ├── fast_dft/           # 小点数直接 DFT 快速路径
│   └── fft/                # 通用 FFT 实现（kernel/tiling）
├── arch32/                 # Ascend910B 实现
│   ├── rfft1_d_exec_api.cpp # 算子执行入口
│   ├── dft/                # 直接 DFT 实现
│   └── r2c_fft*/           # 按点数分段的多套 R2C FFT 实现
└── tests/                  # 算子测试
```
