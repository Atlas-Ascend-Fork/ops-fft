# build.sh 参数说明

## 简介

build.sh 是 ops-fft 项目的构建脚本，位于项目根目录下。该脚本通过配置不同参数实现多种功能，包括编译算子、运行测试、生成安装包等。

## 使用方法

### 配置环境变量

在使用 build.sh 之前，需要先配置 CANN 环境变量：

```bash
# 默认路径安装
source /usr/local/Ascend/cann/set_env.sh

# 验证环境变量
echo $ASCEND_HOME_PATH
```

### 构建命令格式

```bash
./build.sh [OPTIONS]
```

## 参数说明

build.sh 支持多种功能，可通过 `--help` 参数查看所有选项：

```bash
./build.sh --help
```

| 参数 | 必选/可选 | 说明 |
|------|----------|------|
| `--ops=OP_LIST` | 可选 | 指定要编译的算子列表，多个算子用逗号分隔（如：`--ops=rfft1_d,irfft1_d`）。不指定时编译所有算子。 |
| `--run` | 可选 | 编译后执行测试（脚本内部自动启用 BUILD_TESTING，无需手动设置）。除 NPU 算子用例外，还会自动执行 pytest 回归目录 tests/host、tests/python（需 pytest，未安装时跳过并告警）；tests/scripts 为独立的 bash 回归套件（`test_*.sh`），不依赖 pytest，`--run` 时照常执行。 |
| `--pkg` | 可选 | 编译并打包成 .run 安装包。 |
| `--soc=SOC` | 可选 | 指定目标 SoC 型号，支持大小写不敏感输入（如：`--soc=ascend950` 或 `--soc=Ascend950`）。默认为 `Ascend950`。 |
| `--cann_3rd_lib_path=PATH` | 可选 | 指定 `--pkg` 打包使用的 CANN 三方依赖目录，默认是项目根目录下的 `third_party`。需要下载 makeself 时，构建会创建相应目录。 |
| `-j[N]` | 可选 | 指定编译线程数，默认为 8（如：`-j16`）。若线程数超过 CPU 核心数，会自动调整为 CPU 核心数。 |
| `--test-timeout=N` | 可选 | 限制 NPU 测试程序 `all_ops_test` 的总运行时间，单位为秒，默认为 300。 |
| `--test=TEST_FILTER` | 可选 | 按注册名或其前缀筛选 `all_ops_test` 的 NPU 用例（逗号分隔，如 `--test=fft1_d`）。设置后自动启用测试，pytest 和 Bash 回归仍按 `--run` 的规则执行。 |
| `-v, --verbose` | 可选 | 输出详细构建日志。 |
| `--make_clean` | 可选 | 清理构建产物。 |
| `-h, --help` | 可选 | 显示帮助信息。 |

## 支持的 SoC 型号

| SoC 型号 | SOC_VERSION（CANN 编译器） | NPU 架构 | 说明 |
|---------|---------------------------|-----------|------|
| Ascend950 | ascend950 | dav-3510（arch35） | 默认支持，对应 `src/<op>/arch35/` 实现（注：`fft2_d` 暂未提供 `arch35` 实现，构建时跳过） |
| Ascend910B | ascend910b | dav-2201（arch32） | 已支持，对应 `src/<op>/arch32/` 实现 |

> **说明**：`build.sh` 的 `--soc` 还可识别 `ascend910_93`/`ascend910`/`ascend310p` 等名称，其中 `ascend910_93` 映射到 dav-2201（与 Ascend910B 同架构，arch32 实现目录齐备，已支持按 `--soc=Ascend910_93` 构建使用）；其他未提供对应实现目录的型号（如映射 dav-2101 的 `Ascend910`）不受支持，各算子注册时会被显式跳过（日志输出 `SKIPPED (unsupported ASCEND_NPU_ARCH ...)`）。


## 使用示例

### 基本编译

```bash
# 编译所有算子（默认 8 线程）
./build.sh

# 编译指定算子
./build.sh --ops=rfft1_d

# 编译多个算子
./build.sh --ops=rfft1_d,irfft1_d

# 使用 16 线程编译
./build.sh -j16
```

### 编译并测试

```bash
# 编译所有算子并运行测试
./build.sh --run

# 编译指定算子并运行测试
./build.sh --ops=rfft1_d --run

# 指定 NPU 测试程序的总运行时限（600 秒）
./build.sh --run --test-timeout=600
```

### 打包

```bash
# 编译所有算子并打包（默认 SoC: Ascend950）
./build.sh --pkg

# 打包时指定 CANN 三方依赖目录
./build.sh --pkg --cann_3rd_lib_path=/path/to/third_party

# 编译指定算子并打包
./build.sh --ops=rfft1_d --pkg

# 为指定 SoC 打包
./build.sh --soc=Ascend950 --pkg

# 大小写不敏感
./build.sh --soc=ascend950 --pkg
```

### 组合使用

```bash
# 编译 rfft1_d 算子、运行测试、使用 16 线程
./build.sh --ops=rfft1_d --run -j16

# 编译所有算子、打包、指定 SoC
./build.sh --pkg --soc=Ascend950 -j16
```

## 行为说明

| 命令 | 行为 |
|------|------|
| 无参数 | 编译所有算子，不执行测试 |
| `--ops=rfft1_d` | 只编译 rfft1_d 算子，不执行测试 |
| `--ops=rfft1_d,irfft1_d` | 编译 rfft1_d 和 irfft1_d 算子，不执行测试 |
| `--run` | 编译所有算子，并执行所有算子的测试 |
| `--ops=rfft1_d --run` | 编译 rfft1_d 算子，并执行 rfft1_d 算子的测试 |
| `--ops=rfft1_d,irfft1_d --run` | 编译 rfft1_d、irfft1_d 算子，并执行这些算子的测试 |
| `--pkg` | 编译所有算子并打包成 .run 文件（默认 SoC: Ascend950） |
| `--ops=rfft1_d --pkg` | 编译 rfft1_d 算子并打包成 .run 文件 |
| `--soc=ascend950 --pkg` | 为 Ascend950 芯片打包（支持小写） |

## 输出说明

### 编译输出

编译成功后，生成的文件位于 `build/` 目录：

```
build/
├── libcann_ops_fft.so    # 动态库（CMakeLists 中 OUTPUT_NAME=cann_ops_fft）
├── tests/
│   └── all_ops_test         # 测试可执行文件（仅启用 BUILD_TESTING 时生成）
└── ...
```

### 打包输出

新建构建目录时，默认在源码根目录的 `build_out/` 下生成 .run 文件；显式指定 `CMAKE_INSTALL_PREFIX` 时输出至指定目录，包括 `/usr/local`。

旧构建目录升级时，缓存中的 `/usr/local` 无法区分是旧版本的默认值还是用户显式设置的值。
若希望继续使用源码目录下的 `build_out`，请使用新的构建目录，或重新配置时显式传入
`-DCMAKE_INSTALL_PREFIX=/absolute/path/to/ops-fft/build_out`。打包前请确认配置输出中的 `Install Prefix`。

```
build_out/cann-{soc}-ops-fft_{version}_linux-{arch}.run
```

例如：
- `cann-950-ops-fft_9.0.0_linux-x86_64.run`
- `cann-950-ops-fft_9.0.0_linux-aarch64.run`

> **说明**：`{soc}` 段按 SoC 名称去除 `ascend` 前缀（转小写）生成，如 `Ascend950` → `950`；特例为 `Ascend910_93` → `A3`（产品代号，映射逻辑见 `scripts/package/common/py/packer.py` 的 `remove_ascend`），即对应包名为 `cann-A3-ops-fft_{version}_linux-{arch}.run`，不适用"删除 ascend 前缀"的通用规则。

## 注意事项

1. **环境变量要求**：`build.sh` 按 `ASCEND_INSTALL_PATH` > `ASCEND_HOME_PATH` > 默认路径 `/usr/local/Ascend/cann` 确定并导出 `ASCEND_HOME_PATH`；若解析出的目录不存在，脚本会报错退出。建议执行 `source <CANN安装目录>/set_env.sh` 或显式设置上述环境变量。

2. **线程数限制**：如果指定的线程数超过 CPU 核心数，脚本会自动调整为 CPU 核心数。

3. **测试超时**：默认测试超时时间为 300 秒，可根据实际情况调整。

4. **SoC 大小写**：`--soc` 参数支持大小写不敏感输入，脚本会自动标准化为首字母大写、其余小写的格式。

5. **算子验证**：如果使用 `--ops` 指定了不存在的算子，脚本会列出所有可用的算子并报错退出。

## 相关文档

- [环境部署](quick_install.md)
- [算子调用](../invocation/quick_op_invocation.md)
- [算子开发](../develop/operator_development_guide.md)
