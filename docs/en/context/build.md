# Build and Package

For the full build options, see the [Chinese build guide](../../zh/context/build.md).

## Package Output

A fresh build writes `.run` packages to `build_out/` under the source root by default. An explicit `CMAKE_INSTALL_PREFIX` is preserved, including `/usr/local`.

When reusing an older build directory, CMake cannot tell whether a cached `/usr/local` was the old default or an explicit choice. To keep using `build_out/`, configure in a fresh build directory or pass the intended prefix explicitly:

```bash
cmake -S . -B build -DCMAKE_INSTALL_PREFIX="$PWD/build_out"
```

Check `Install Prefix` in the configuration output before packaging or installing.
