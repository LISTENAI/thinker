# Thinker 仿真与芯片平台编译指南

本文档介绍 `scripts/x86_linux.sh` 与 `scripts/x86_win.bat` 主机仿真编译脚本。

> 说明
>
> - x86 仿真版本用于验证资源打包结果、推理流程和结果一致性，不直接生成芯片固件镜像。
> - Thinker 上层执行代码在仿真平台与真实目标平台之间保持通用。迁移到芯片工程时，通常只需替换目标平台对应的底层 `luna` 库和固件/BSP 库。

## 1. 编译前准备

- Linux：x86_64 Linux、CMake 3.20.1 及以上版本。
- 环境搭建：参考 [thinker_environment.md](./thinker_environment.md)。
- 执行目录：除非特别说明，命令均在 Thinker 仓库根目录执行。

## 2. Linux 快速编译

执行默认脚本：

```bash
sh scripts/x86_linux.sh
```

脚本默认执行以下操作：

- 删除并重新创建根目录下的 `build` 构建目录。
- 使用 `Release` 构建类型和 16 个并行任务。
- 构建 `VENUSA` 平台的 x86 仿真版本。
- 生成动态库，并开启中间结果 dump。
- 开启目标平台资源匹配检查，关闭资源 CRC、参数和运行时检查。
- 使用 `cmake -S <仓库根目录> -B <构建目录>` 配置工程，再通过 `cmake --build` 编译。

仿真产物输出到 `bin` 和 `executor/libs/<平台>/linux64`。

## 3. 脚本配置

Linux 脚本通过环境变量调整配置，无需直接修改脚本。

| 环境变量 | 默认值 | 说明 |
| --- | --- | --- |
| `BUILD_DIR` | `<仓库根目录>/build` | CMake 构建目录；脚本执行时会先删除该目录 |
| `BUILD_TYPE` | `Release` | 构建类型，常用值为 `Debug` 或 `Release` |
| `BUILD_JOBS` | `16` | 并行编译任务数 |
| `THINKER_TARGET_PLATFORM` | `VENUSA` | 仿真目标平台，可选 `VENUS`、`ARCS`、`VENUSA`，大小写不敏感 |
| `THINKER_PARAM_CHECK` | `OFF` | 是否启用算子输入、属性、数据类型等参数检查 |
| `THINKER_RUNTIME_CHECK` | `OFF` | 是否启用地址、空间大小和运行状态等运行时检查 |

常用示例：

```bash
# 编译 ARCS Release 仿真版本，并按本机 CPU 数设置并行任务数
BUILD_TYPE=Release \
BUILD_JOBS="$(nproc)" \
THINKER_TARGET_PLATFORM=ARCS \
sh scripts/x86_linux.sh
```

```bash
# 启用参数检查和运行时检查
THINKER_PARAM_CHECK=ON \
THINKER_RUNTIME_CHECK=ON \
sh scripts/x86_linux.sh
```

```bash
# 使用独立构建目录，避免覆盖默认 build 目录
BUILD_DIR="$PWD/build-venus" \
THINKER_TARGET_PLATFORM=VENUS \
sh scripts/x86_linux.sh
```


对应目录的 `libnnblaslinux.a`。脚本会同时设置 `THINKER_USE_NNBLAS=OFF`，避免普通

### 4.1 默认目录约定

假设配置如下：

```bash
```

脚本会生成以下 CMake 参数：

```text
```

因此，每个模型默认需要满足以下约定：

- 生成代码导出的 getter 符号为 `mGetModel_<模型名>`。
- `host.c`、getter 和模型名三个列表的元素数量及顺序必须一致。

### 4.2 按模型名编译

```bash
sh scripts/x86_linux.sh
```

### 4.3 显式指定生成资源

如果文件名或 getter 符号不符合默认约定，可直接覆盖三个列表：

```bash
sh scripts/x86_linux.sh
```

> Shell 中的分号必须放在引号内，否则会被解释为命令分隔符。

## 5. 等价的手动编译


```bash
rm -rf build
cmake -S . -B build \
  -DCMAKE_BUILD_TYPE=Release \
  -DTHINKER_SHARED_LIB=ON \
  -DTHINKER_PROFILE=OFF \
  -DTHINKER_RESULT_DUMP=ON \
  -DTHINKER_RESULT_CRC_PRINT=OFF \
  -DTHINKER_RESOUCR_CRC_CHECK=OFF \
  -DTHINKER_TARGET_PLATFORM=VENUSA \
  -DTHINKER_TARGET_CHECK=ON \
  -DTHINKER_PARAM_CHECK=OFF \
  -DTHINKER_RUNTIME_CHECK=OFF \
cmake --build build -j 16
```

推荐优先使用脚本及环境变量，以便后续脚本参数变更时保持一致。



```bash
THINKER_TARGET_PLATFORM=VENUSA \
sh scripts/x86_linux.sh
```

编译完成后使用已有的 `demo/test_thinker` 用例验证资源：

```bash
LD_LIBRARY_PATH="$PWD/bin:$PWD/executor/libs/venusa/linux64" \
    "$PWD/bin/test_thinker" \
```

`test_thinker` 需要传入模型和输入文件，输入数量与资源中的模型输入一致，
可继续传入输出文件路径保存结果：

```bash
LD_LIBRARY_PATH="$PWD/bin:$PWD/executor/libs/venusa/linux64" \
    "$PWD/bin/test_thinker" resource.bin input0.bin input1.bin
```


## 7. CMake 编译参数

| 参数 | 脚本设置值 | 说明 |
| --- | --- | --- |
| `CMAKE_BUILD_TYPE` | `Release` | 构建类型；可通过 `BUILD_TYPE` 覆盖 |
| `THINKER_SHARED_LIB` | `ON` | `ON` 生成动态库，`OFF` 生成静态库 |
| `THINKER_PROFILE` | `OFF` | 是否开启逐层性能统计 |
| `THINKER_RESULT_DUMP` | `ON` | 是否输出中间层结果；适合 x86 仿真调试 |
| `THINKER_RESULT_CRC_PRINT` | `OFF` | 是否打印中间层结果 CRC |
| `THINKER_RESOUCR_CRC_CHECK` | `OFF` | 是否校验模型资源 CRC；参数名沿用工程现有拼写 |
| `THINKER_TARGET_PLATFORM` | `VENUSA` | 目标平台，可选 `VENUS`、`ARCS`、`VENUSA` |
| `THINKER_TARGET_CHECK` | `ON` | 是否检查模型资源与目标平台是否匹配 |
| `THINKER_PARAM_CHECK` | `OFF` | 是否启用参数检查；由同名环境变量控制 |
| `THINKER_RUNTIME_CHECK` | `OFF` | 是否启用运行时检查；由同名环境变量控制 |

`THINKER_TARGET_PLATFORM` 一次只能选择一个平台。建议保持 `THINKER_TARGET_CHECK=ON`，以便尽早发现模型资源与仿真平台不匹配的问题。

## 8. Windows 工程生成

Windows 下可在仓库根目录运行：

```bat
set THINKER_TARGET_PLATFORM=VENUSA
scripts\x86_win.bat
```

该脚本默认删除并重建 `build-win64`，使用 `Visual Studio 17 2022` 生成器和 `-A x64`，随后执行 `cmake --build`。默认 `Release`、`VENUSA`；可通过 `BUILD_DIR`、`BUILD_TYPE`、`BUILD_JOBS` 和 `THINKER_TARGET_PLATFORM` 调整。


## 9. 编译输出

Linux 仿真产物主要包括：

- `executor/libs/<平台>/linux64/libthinker.so`：Linux Thinker 动态库，其中平台为 `venus`、`arcs` 或 `venusa`。
- `bin/test_thinker`：基础推理示例。
- `bin/test_dynamic`：动态 shape 示例。

若将 `THINKER_SHARED_LIB` 改为 `OFF`，库产物为静态库。Windows 下的文件名和配置子目录由 Visual Studio 生成器决定。

## 10. 注意事项

- Linux 脚本每次都会递归删除 `BUILD_DIR`，请勿将其设置为需要保留的目录。
- 切换平台时，必须确保 `executor/libs/<平台>/linux64` 下存在对应的仿真依赖库。
- `THINKER_RESULT_DUMP` 依赖文件系统输出，主要用于 x86 仿真环境；芯片侧结果对比通常使用 `THINKER_RESULT_CRC_PRINT`。
- 参数检查和运行时检查有助于定位资源或算子调用问题，但可能增加运行开销，性能测试时可保持关闭。

详细参数见 [仿真说明](../scripts/README.md)。
