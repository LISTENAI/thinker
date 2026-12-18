聆思构建系统基础设施
==========

该仓库是一些工具链配置及通用脚本，可作为 git submodule 引入到 SDK 中。

## 环境需求

1. Python 3
2. [CMake](https://cmake.org/)
3. [Ninja](https://ninja-build.org/)

## 使用

假设环境变量 `SDK_PATH` 为 SDK 所在目录。

```sh
python $SDK_PATH/cmake/sdk.py build -t [toolchain] -p [project_dir]
```

`sdk.py` 可在任意目录下执行。它会自动使用 `cmake` 目录的上级作为 SDK。因此，最佳实践是将业务工程与 SDK 分开管理。

```sh
export SDK_PATH=/path/to/your/sdk

cd /path/to/your/project
python $SDK_PATH/cmake/sdk.py build -t [toolchain]
```

其中 `-t` 参数为工具链类型，也可使用 `TOOLCHAIN_VARIANT` 环境变量指定。目前所支持的工具链见 [`toolchain/`](toolchain)。

## 集成

本仓库应当作为 git submodule 引入到 SDK 中。

```sh
git submodule add https://cloud.listenai.com/listenai/cmake.git cmake
```

建议的 SDK 目录结构如下：

```
apps/               -- SDK 示例工程目录
  hello_world/
    CMakeList.txt   -- 工程的 CMake 入口，用于工程的构建
cmake/              -- 本仓库
CMakeLists.txt      -- SDK 的 CMake 入口，用于引入 SDK 内置模块
sdk_vars.cmake      -- SDK 全局配置，如 link options 等
```

工程 `CMakeLists.txt` 示例如下：

```cmake
cmake_minimum_required(VERSION 3.10)
include(${SDK_PATH}/cmake/sdk.cmake)

project(app)
add_binary_target(${PROJECT_NAME})

# 根据需要而定
target_sources(${PROJECT_NAME} PRIVATE
    main.c
)

# 根据需要而定
set_link_script(${PROJECT_NAME} ${PROJECT_SOURCE_DIR}/ld/gcc_arm.ld)
```
