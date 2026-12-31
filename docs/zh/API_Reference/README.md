# API_Reference

ops-fft 提供基于 Plan 模型的 `aclfft` 系列 C 接口，用于在 Ascend NPU 上执行快速傅里叶变换。接口声明见 `include/cann_ops_fft.h`。

## 接口列表

| 文档 | 说明 |
| :--- | :--- |
| [FFT公共接口](./FFT_Common_Interface.md) | 公共接口（`aclfftCreate`/`aclfftMakePlan1d`/`aclfftMakePlan2d`/`aclfftSetStream`/`aclfftDestroy`/`aclfftGetErrorString`）、数据类型定义与错误码。 |
| [FFT_1D](./FFT_1D.md) | 一维 FFT 接口（`aclfftPlan1d`/`aclfftExecC2C`/`aclfftExecR2C`/`aclfftExecC2R`），对应算子 fft1_d、rfft1_d、irfft1_d。 |
| [FFT_2D](./FFT_2D.md) | 二维 FFT 接口（`aclfftPlan2d`/`aclfftExecC2C`），对应算子 fft2_d。 |

> 完整导出接口共 25 个。除上述页面已列出条目的接口外，当前为占位实现的 14 个接口（三维变换、双精度执行、Plan 配置与查询）见 [FFT公共接口：未提供独立条目的导出接口](./FFT_Common_Interface.md#未提供独立条目的导出接口)。

## 调用流程

ops-fft 采用 Plan 模型，典型调用流程如下：

1. AscendCL 初始化：`aclInit` → `aclrtSetDevice` → `aclrtCreateStream`。
2. 创建并初始化 Plan：`aclfftPlan1d`/`aclfftPlan2d`。
3. 绑定流：`aclfftSetStream(plan, stream)`，Plan 执行时所有核函数启动均关联到该流；含流管理的完整示例见 [FFT_1D](./FFT_1D.md)、[FFT_2D](./FFT_2D.md)。
4. 执行变换：`aclfftExecC2C`/`aclfftExecR2C`/`aclfftExecC2R`，输入输出为 Host 侧指针，接口内部完成数据搬运与同步，返回即完成。
5. 销毁 Plan：`aclfftDestroy`。
6. AscendCL 去初始化：`aclrtDestroyStream` → `aclrtResetDevice` → `aclFinalize`。

> **说明**：当前版本 Exec 接口的输入输出为 Host 侧指针，算子内部自行管理 Device 内存与 workspace，无需用户分配 workspace（`aclfftMakePlan1d`/`aclfftMakePlan2d` 成功时 `workSize` 恒返回 0）。`aclfftGetSize`/`aclfftGetSize1d`/`aclfftGetSize2d`/`aclfftGetSize3d` 当前为占位实现，恒返回 `ACLFFT_NOT_IMPLEMENTED`，不能用于查询 workspace。若仅使用默认流，可省略创建/销毁流与 `aclfftSetStream` 步骤：只创建流而不绑定，Plan 不会自动使用它，未绑定时 Plan 使用默认流（`nullptr`）。
