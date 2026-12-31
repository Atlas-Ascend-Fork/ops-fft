# ops-fft

English | [简体中文](./README.md)

## 🔥 Latest News

- [2026/03] Implemented complete Plan lifecycle management covering Plan creation, execution, and destruction
- [2026/03] Added the `rfft1_d` operator supporting 1D real-to-complex FFT
- [2026/03] Built a complete test framework supporting unit tests and automated test statistics
- [2026/03] Implemented a standardized packaging workflow generating .run packages with full install/uninstall/upgrade lifecycle management

## 🚀 Overview

ops-fft is a foundational FFT computation operator library in [CANN](https://www.hiascend.com/software/cann) (Compute Architecture for Neural Networks). It uses a modular design for flexible operator development and management.

### Key Features

- ✅ **Two-layer architecture** - Easy-to-use APIs in the API layer and high-performance computation in the operator layer
- ✅ **Modular design** - Dynamically add operator modules, with independent development and testing for each operator
- ✅ **Standard CMake build** - Cross-platform compilation support with a unified build workflow
- ✅ **Comprehensive testing** - Automated testing built on a custom test framework
- ✅ **Convenient packaging** - One-command generation of .run installation packages with full lifecycle management

## 📝 Version Compatibility

The CANN Toolkit version verified against this repository is as follows:

| CANN Version | Release Date | Branch |
| --- | --- | --- |
| [CANN 9.0.0-beta.2](https://www.hiascend.com/developer/download/community/result?module=cann&cann=9.0.0-beta.2) | `2026/03/30` | master |

The table lists the verified compatible version; the minimum CANN build dependency is 8.5.0 (`>=8.5` in `version.cmake`; see the compatibility table in `CHANGELOG.md`). These two requirements serve different purposes and do not conflict.

> The `aclfftGetVersion` query API is currently a stub that always returns `ACLFFT_NOT_IMPLEMENTED`. For CANN compatibility, use the version table above and `CHANGELOG.md`; for repository/package version numbers, use `version.cmake` and `version.info` in the installation package.

Select the corresponding `.run` installation package from the download directory above based on your CPU architecture.

The toolkit installation package naming format is as follows:

- `Ascend-cann-toolkit_${cann_version}_linux-aarch64.run`
- `Ascend-cann-toolkit_${cann_version}_linux-x86_64.run`

1. **Install the Community CANN Toolkit**

    ```bash
    # Ensure that the installation package has execute permission.
    chmod +x Ascend-cann-toolkit_${cann_version}_linux-${arch}.run
    # Run the installation command.
    ./Ascend-cann-toolkit_${cann_version}_linux-${arch}.run --install --force --install-path=${install_path}
    ```

    - `${cann_version}`: Toolkit installation package version, which must meet the minimum version requirement above.
    - `${arch}`: CPU architecture, such as `aarch64` or `x86_64`.
    - `${install_path}`: Target installation path (`/usr/local/Ascend` by default).

2. **Configure Environment Variables**

   After installation completes, run:

    ```bash
    source ${install_path}/cann/set_env.sh
    ```

   Replace `${install_path}` with the actual toolkit installation directory, such as `/usr/local/Ascend` or `${HOME}/Ascend`.

## ⚡️ Quick Start

### Building and Testing

For detailed build.sh parameter descriptions, refer to [Build Parameters](docs/zh/context/build.md).

```bash
# Compile all operators (8 threads by default).
./build.sh

# Compile a specific operator.
./build.sh --ops=rfft1_d

# Compile and run tests.
./build.sh --run

# Compile and package into a .run file.
./build.sh --pkg

# View full help information.
./build.sh --help
```

### Installation

```bash
# Standard installation (requires root privileges).
sudo ./build_out/cann-950-ops-fft_9.0.0_linux-*.run --full

# View installation package information.
./build_out/cann-950-ops-fft_9.0.0_linux-*.run --help

# Install to a custom path.
sudo ./build_out/cann-950-ops-fft_9.0.0_linux-*.run --full --install-path=/opt/ascend

# Uninstall.
sudo ./build_out/cann-950-ops-fft_9.0.0_linux-*.run --uninstall

# Upgrade.
sudo ./build_out/cann-950-ops-fft_9.0.0_linux-*.run --upgrade
```

## 📖 Project Description

### API Implementation

For the full API implementation status, refer to the [API Implementation Document](docs/implementation.md). For detailed API specifications (parameters, constraints, and invocation samples), refer to the [API Reference](docs/zh/API_Reference/README.md).

**Implemented APIs (11):**

| Category | API | Description |
|------|------|------|
| Plan creation | `aclfftCreate` | Creates an empty FFT Plan handle. |
| Plan creation | `aclfftPlan1d` | Creates and initializes a 1D FFT Plan. |
| Plan creation | `aclfftPlan2d` | Creates and initializes a 2D FFT Plan. |
| Plan initialization | `aclfftMakePlan1d` | Initializes a 1D FFT Plan. |
| Plan initialization | `aclfftMakePlan2d` | Initializes a 2D FFT Plan. |
| Execution API | `aclfftExecC2C` | Executes complex-to-complex FFT. |
| Execution API | `aclfftExecR2C` | Executes 1D real-to-complex FFT. |
| Execution API | `aclfftExecC2R` | Executes complex-to-real IFFT. |
| Plan management | `aclfftDestroy` | Destroys an FFT Plan and releases resources. |
| Plan management | `aclfftSetStream` | Sets the execution stream for a Plan. |
| Utility API | `aclfftGetErrorString` | Obtains the descriptive string for an error code. |

### Supported Operators

Currently supported operators:

| Operator | Description | Status |
|---------|------|------|
| [fft1_d](src/fft1_d/) | 1D complex FFT computation. | ✅ Implemented |
| [fft2_d](src/fft2_d/) | 2D complex FFT computation. | ✅ Implemented (Ascend910B/910_93 only; Ascend950 not yet supported) |
| [irfft1_d](src/irfft1_d/) | 1D complex-to-real IFFT computation. | ✅ Implemented |
| [rfft1_d](src/rfft1_d/) | 1D real FFT computation. | ✅ Implemented |

More operators are under active development...

### SoC Support Matrix

| SoC Model | SOC_VERSION | Support Status |
|---------|-------------|---------|
| Ascend950 | ascend950 | ✅ Supported by default (note: `fft2_d` does not yet provide an `arch35` implementation and is skipped when building for this architecture) |
| Ascend910B | ascend910b | ✅ Supported |
| Ascend910_93 | ascend910_93 | Supported (reuses the dav-2201/arch32 path, sharing the Ascend910B implementation) |
| Ascend910 | ascend910 | ❌ Not yet supported |
| Ascend310P | ascend310p | ❌ Not yet supported |
| Ascend310B | ascend310b | ❌ Not yet supported |

## 🔍 Directory Structure

```text
ops-fft/
├── cmake/                      # CMake configuration files
│   ├── func.cmake             # Common functions (operator registration and more)
│   ├── init_env.cmake         # Environment initialization
│   ├── package.cmake          # Packaging configuration
│   ├── makeself_built_in.cmake # Packaging script
│   ├── variables.cmake        # Variable definitions
│   └── third_party/           # Third-party CMake modules
│       └── makeself-fetch.cmake
├── docs/                       # Documentation directory
│   ├── README.md              # Documentation navigation
│   ├── implementation.md      # API implementation status document
│   └── zh/                    # Chinese documentation
│       ├── op_list.md         # Operator list
│       ├── context/           # Background and environment
│       │   ├── build.md       # Build parameter guide
│       │   ├── dir_structure.md # Directory structure guide
│       │   └── quick_install.md # Quick installation guide
│       ├── debug/             # Debugging guides
│       │   └── op_debug_prof.md # Operator debugging and Profiling
│       ├── develop/             # Development guides
│       │   ├── operator_development_guide.md # Operator development guide
│       │   └── test_writing_guide.md         # Test writing guide
│       ├── API_Reference/      # API reference documentation
│       │   ├── README.md      # API documentation navigation
│       │   ├── FFT_Common_Interface.md  # Common data types and error codes
│       │   ├── FFT_1D.md      # 1D FFT API reference
│       │   ├── FFT_2D.md      # 2D FFT API reference
│       │   └── figures/       # Documentation images
│       └── invocation/        # Invocation samples
│           └── quick_op_invocation.md
├── include/                    # Public header files
│   └── cann_ops_fft.h         # API header file
├── lib/                        # API layer implementation
│   ├── fft_plan_api.cpp       # Plan creation APIs
│   ├── fft_plan_init_api.cpp  # Plan initialization APIs
│   ├── fft_exec_api.cpp       # FFT execution APIs
│   ├── fft_plan_destroy_api.cpp # Plan destruction APIs
│   ├── fft_stream_api.cpp     # Stream management APIs
│   ├── fft_utils_api.cpp      # Utility APIs
│   ├── fft_error.h            # Error handling
│   ├── fft_handle_impl.h      # Internal Plan implementation
│   ├── fft_plan_validate.h    # Plan-creation size validation (single source of truth)
│   └── CMakeLists.txt
├── scripts/                    # Script directory
│   ├── check_build_dependencies.py # Build dependency check
│   ├── generate_version_info.py    # Version info generator
│   └── package/               # Packaging scripts
│       ├── common/            # Common packaging utilities
│       ├── latest_manager/    # Version management scripts
│       ├── module/            # Module configuration (XML)
│       ├── ops_fft/           # ops-fft installation scripts
│       └── package.py         # Packaging entry point
├── src/                        # Operator layer implementation
│   ├── common/                 # Shared code
│   │   ├── host/               # Shared host-side code
│   │   ├── kernel/             # Shared kernel-side implementation
│   │   └── tiling/             # Shared tiling data definitions
│   ├── fft1_d/                 # 1D complex FFT operator
│   │   ├── fft1_d.h            # Operator API
│   │   ├── arch32/             # Ascend910B architecture implementation
│   │   │   ├── dft/            # DFT implementation
│   │   │   ├── fft_b/          # FFT-B implementation
│   │   │   ├── fft_mix/        # Mix FFT implementation
│   │   │   ├── fft_n/          # FFT-N implementation
│   │   │   └── fft_stride/     # Stride FFT implementation
│   │   ├── arch35/             # Ascend950 architecture implementation
│   │   │   ├── fft/            # C2C implementation
│   │   │   └── mix/            # C2C Mix implementation
│   │   └── tests/              # Operator tests
│   ├── fft2_d/                 # 2D complex FFT operator
│   │   ├── fft2_d.h            # Operator API
│   │   ├── arch32/             # Ascend910B architecture implementation
│   │   │   └── dd/             # DD implementation
│   │   └── tests/              # Operator tests
│   ├── irfft1_d/               # 1D complex-to-real IFFT operator
│   │   ├── irfft1_d.h          # Operator API
│   │   ├── arch32/             # Ascend910B architecture implementation
│   │   │   ├── c2r_fft/        # C2R FFT implementation
│   │   │   └── dft/            # DFT implementation
│   │   ├── arch35/             # Ascend950 architecture implementation
│   │   │   └── fft/            # FFT implementation
│   │   └── tests/              # Operator tests
│   ├── rfft1_d/                # 1D real FFT operator
│   │   ├── rfft1_d.h           # Operator API
│   │   ├── arch32/             # Ascend910B architecture implementation
│   │   │   ├── dft/            # DFT implementation
│   │   │   ├── r2c_fft/        # R2C FFT implementation
│   │   │   ├── r2c_fft1/       # PACO R2C FFT implementation
│   │   │   ├── r2c_fft2/       # PACO R2C FFT implementation
│   │   │   ├── r2c_fft3_1/     # PACO R2C FFT implementation
│   │   │   ├── r2c_fft3_2/     # PACO R2C FFT implementation
│   │   │   ├── r2c_fft4/       # PACO R2C FFT implementation
│   │   │   └── r2c_fft5/       # PACO R2C FFT implementation
│   │   ├── arch35/             # Ascend950 architecture implementation
│   │   │   ├── fast_dft/       # Fast DFT implementation
│   │   │   └── fft/            # FFT implementation
│   │   └── tests/              # Operator tests
│   └── CMakeLists.txt
├── tests/                      # Test framework
│   ├── test_common.h          # Test framework header
│   ├── test_common.cpp        # Test framework implementation
│   ├── all_tests.cpp.in       # Test entry template
│   └── CMakeLists.txt
├── build.sh                    # Build script
├── CHANGELOG.md                # Version changelog
├── classify_rule.yaml          # File classification rules
├── CMakeLists.txt              # Main CMake configuration
├── CONTRIBUTING.md             # Contribution guide
├── COPYING-PACO                # PACO FFT third-party license text
├── LICENSE-PACO                # PACO FFT third-party dual-license notice
├── install_deps.sh             # Dependency installation script
├── LICENSE                     # License
├── OAT.xml                     # License scan configuration
├── QUICKSTART.md               # Quick start guide
├── requirements.txt            # Python dependency list
├── SECURITY.md                 # Security statement
├── Third_Party_Open_Source_Software_List.yaml  # Third-party software list
├── Third_Party_Open_Source_Software_Notice     # Third-party software notice
├── version.cmake               # Version information (CMake)
├── README.md                   # Project documentation (Chinese)
└── README_en.md                # Project documentation (English)
```

## 🛠️ Development Guide

### Adding a New Operator

For detailed operator development instructions, refer to the [Operator Development Guide](docs/zh/develop/operator_development_guide.md), which covers:

- Complete directory structure description
- Host + Kernel implementation templates
- Tiling data structure definitions
- End-to-end development workflow

**Quick Start**:

1. **Create directories**

   ```bash
   mkdir -p src/my_op/arch35 # Implementation directory for Huawei Ascend 950 architecture.
   mkdir -p src/my_op/tests
   ```

2. **Implement the operator**

   Create `src/my_op/my_op.cpp` containing:

   - Host part: external API, tiling computation, and memory management
   - Kernel part: kernel function implementation

3. **Create CMakeLists.txt**

   ```cmake
   register_operator(NAME my_op ARCH_DIR arch35)
   ```

4. **Write tests** (recommended)

   Refer to the [Test Writing Guide](docs/zh/develop/test_writing_guide.md)

5. **Compile and verify**

   ```bash
   ./build.sh --ops=my_op --run
   ```

For a complete sample, refer to the `src/rfft1_d/` directory.

### Adding a New API

To add a new public API:

1. **Declare the API in `include/cann_ops_fft.h`**
2. **Create the implementation file in `lib/`** (such as `fft_my_api.cpp`)
3. **Add the source file to `lib/CMakeLists.txt`**
4. **Write tests to verify functionality**

### Writing Tests

ops-fft provides a lightweight, automated test framework. For detailed instructions, refer to the [Test Writing Guide](docs/zh/develop/test_writing_guide.md), which covers:

- Test framework features
- Test file structure
- Core macros and helper functions
- Step-by-step writing guide and samples
- Best practices and FAQs

## 💬 Related Information

- **License**: [CANN Open Software License Agreement Version 2.0](LICENSE)
- **Security statement**: [SECURITY.md](SECURITY.md)
- **Contribution guide**: [CONTRIBUTING.md](CONTRIBUTING.md)
- **Affiliated SIG**: [CANN Community](https://atomgit.com/cann/community)

## 🤝 Contact Us

The features and documentation of this project are continuously updated and improved. Follow the latest version for updates.

- **Issue feedback**: Submit issues through [Issues](https://atomgit.com/cann/ops-fft/issues)
- **Community interaction**: Join discussions through [Discussions](https://atomgit.com/cann/ops-fft/discussions)
- **Technical column**: Access technical articles through [Wiki](https://atomgit.com/cann/ops-fft/wiki)
