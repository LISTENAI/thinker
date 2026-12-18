# Linux64/Windows64 仿真构建脚本

本目录用于主机仿真工程编译，支持：

```text
VENUS
ARCS
VENUSA
```

## Linux64

```bash
THINKER_TARGET_PLATFORM=VENUSA \
  ./scripts/x86_linux.sh
```

Shell 脚本通过 CMake 配置并构建整个 Thinker 仿真工程。

可配置参数：

```text
BUILD_DIR
BUILD_TYPE
BUILD_JOBS
THINKER_TARGET_PLATFORM
THINKER_PARAM_CHECK
THINKER_RUNTIME_CHECK
```

也可以将参数作为脚本参数传入：

```bash
./scripts/x86_linux.sh \
  THINKER_TARGET_PLATFORM=ARCS \
  BUILD_TYPE=Release \
  BUILD_JOBS=16
```

## Windows64

```bat
set THINKER_TARGET_PLATFORM=VENUSA
scripts\x86_win.bat
```

Windows BAT 使用 Visual Studio 2022 x64 生成器；Shell 和 BAT 均使用 CMake 构建，不使用芯片交叉编译器。

## 输出

```text
bin/
executor/libs/venus/linux64/
executor/libs/arcs/linux64/
executor/libs/venusa/linux64/
```

其中 `bin/` 存放仿真测试可执行文件，各芯片目录存放对应的主机仿真库。
