# fft2_d

## 基本信息

- **算子提交人**：syopp
- **算子目录**：`src/fft2_d/`
- **接口文档**：[FFT_2D（aclfftPlan2d/aclfftExecC2C）](../../docs/zh/API_Reference/FFT_2D.md)
- **支持的芯片**：Ascend 910B（Ascend 950 暂未支持，仅有 `arch32` 实现）
- **支持的数据类型**：FP32

## 功能说明

对二维复数序列执行快速傅里叶变换（FFT），即复数到复数（C2C）的二维离散傅里叶变换。

对应的宿主侧接口为 `aclfftPlan2d`（Plan 创建）与 `aclfftExecC2C`（执行）。

## 参数说明

**输入**：

| 参数 | 说明 |
| --- | --- |
| x | 输入张量（二维复数序列，FP32） |

**输出**：

| 参数 | 说明 |
| --- | --- |
| y | 输出张量（FFT 结果，二维复数序列，FP32） |

## 目录结构

```
src/fft2_d/
├── fft2_d.h                # 算子对外头文件
├── arch32/                 # Ascend910B 实现
│   ├── fft2_d_exec_api.cpp # 算子执行入口
│   └── dd/                 # 二维 FFT 核心实现（kernel/tiling）
└── tests/                  # 算子测试
```
