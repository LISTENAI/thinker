# Thinker 自动化测试指南

本文档从「它是怎么跑的、怎么加一个用例、每个参数怎么用」三个角度，系统说明 Thinker 的自动化测试体系。

> 说明
>
> - 自动化测试入口是 `auto_test/auto_test.sh`，按平台分发到 `arcs_test.sh`、`venus_test.sh`、`venusa_test.sh`。
> - 测试模型通过 Nextcloud WebDAV 下载/上传，与旧版 Artifactory 无关。
> - 芯片端 CRC 校验复用 `tchipchecker`，其内部流程见 [`./thinker_chipcheck.md`](./thinker_chipcheck.md)。

## 1. 总体架构

### 1.1 测试分几层

每个平台（`arcs` / `venus` / `venusa`）的测试脚本结构完全一致，分四个阶段（Stage 1/4 ~ 4/4）：

1. **下载模型**（`run_download_stage`）：从 Nextcloud 拉取 `models/<目录>` 到本地 `model.test/`。
2. **打包与一致性校验**（`run_pack_validate_stage`）：先编译带 dump 的 `libthinker.so`，再对每个 case 依次执行 `tpacker`（打包 ONNX → `.bin`）和 `tvalidator`（训练端 vs 仿真端一致性比对）。
3. **编译并运行仿真测试**（`run_test_stage`）：编译 `test_<platform>`（Catch2 单测），加载 `model.test/` 下的 `.bin` + 输入，逐位比对输出。
4. **汇总**（`print_result_summary`）：打印每个 case 的 PASS/FAIL/SKIP，最终输出 `<PLATFORM>_PLATFORM_TEST=PASS|FAIL`。

顶层 `auto_test.sh` 负责解析 `-p` / `--case` / `--chip` 等参数，设置环境变量后调用各平台脚本，再 grep 各平台的 `[RESULT] ..._PLATFORM_TEST=PASS` 判断整体成败。

### 1.2 目录与文件

```text
auto_test/
├── auto_test.sh           # 顶层入口：参数解析 + 平台分发 + 结果汇总
├── arcs_test.sh           # ARCS 平台：case 表 + 四阶段流程
├── venus_test.sh          # VENUS 平台（无芯片 CRC，SKIP）
├── venusa_test.sh         # VENUSA 平台
├── chipcheck_common.sh    # chipcheck 公共函数（chipcheck_run_case 等），被平台脚本 source
├── config/
│   └── packer_tmp.sh      # 所有 tpacker 打包命令的 case 表（arcs + venusa）
├── nextcloud_download.py  # WebDAV 下载一个模型目录
├── nextcloud_upload.py    # WebDAV 上传文件/目录
├── nextcloud_config.py    # 读取 NEXTCLOUD_ENV_FILE 环境文件
├── upload.sh              # upload.py 的 shell 包装
├── {arcs,venus,venusa}_linux_x86/
│   ├── CMakeLists.txt
│   └── test_{arcs,venus,venusa}.cpp   # Catch2 单测（加载 model.test 下的资源）
└── include/               # catch.hpp、common.h（run_model_bin_test 等公共函数）
```

## 2. 入口参数（auto_test.sh）

顶层脚本使用 `getopts`，支持短参 `-p` 和长参 `--xxx`：

| 参数 | 说明 |
| --- | --- |
| `-p arcs\|venus\|venusa\|all` | 目标平台；缺省等价于 `all`（三个平台都跑） |
| `--skip-install` | 跳过 `tools/install.sh` 的 pythinker 安装（本地已装好时用） |
| `--clean-build` | 退出时清理 `build` / `bin` 目录 |
| `--fail-fast` | 单个 case 失败即中止（通过 `AUTO_TEST_FAIL_FAST` 传递） |
| `--chip` | 在 tpacker/tvalidator 成功后追加芯片 CRC 校验（`AUTO_TEST_CHIP`） |
| `--chip-only` | 只做打包 + 芯片 CRC，跳过 tvalidator；最终 PASS 判定也不再要求 tvalidator（`AUTO_TEST_CHIP_ONLY`） |
| `--case <name>` | 只运行名为 `<name>` 的单个 case（`AUTO_TEST_CASE`） |

这些参数会被导出为环境变量（`AUTO_TEST_CASE`、`AUTO_TEST_CHIP`、`AUTO_TEST_CHIP_ONLY`、`AUTO_TEST_FAIL_FAST`），供平台脚本读取。因此**也可以直接调用平台脚本并手动导出这些环境变量**，效果等同。

### 2.1 快速示例

```bash
# 只跑 ARCS 平台，跳过安装
bash auto_test/auto_test.sh -p arcs --skip-install

# 只验证某个 ARCS case，并做芯片 CRC
bash auto_test/auto_test.sh -p arcs --case cutline_part2 --chip --skip-install

# 只打包 + 芯片校验（跳过 tvalidator，仿真单测照常运行）
bash auto_test/auto_test.sh -p venusa --chip-only --skip-install
```

## 3. 模型下载（Nextcloud WebDAV）

模型统一存放在 Nextcloud 用户文件区的 `models/` 目录，WebDAV 路径为：

```text
http://172.29.236.139:8080/remote.php/dav/files/<用户>/models/<模型目录>/<文件>
```

注意：网页链接里的 `?dir=/models/xxx` 对应 `models/xxx`；`/apps/files/files/420` 是网页地址，不能直接用于 WebDAV 下载。

下载逻辑在 `nextcloud_download.py`：对目标目录做 `PROPFIND`（`Depth: 1`）递归列出子目录，逐个 `GET` 下载；已存在的本地文件默认跳过，`FORCE_DOWNLOAD=true` 可强制重下。下载结果写到 `model.test/<模型目录>/`。

### 3.1 认证配置

需要三个环境变量（缺一会报错）：

```bash
export NEXTCLOUD_BASE=http://172.29.236.139:8080   # 服务地址（默认值，可省略）
export NEXTCLOUD_USER=<Nextcloud 用户名>          # 必填
export NEXTCLOUD_PASSWORD=<Nextcloud 应用密码>    # 必填
```

应用密码在 Nextcloud「个人设置 → 安全」中创建，不要用登录密码。也可以用 `read -rsp` 交互式输入避免密码进历史记录：

```bash
read -rsp 'Nextcloud 应用密码: ' NEXTCLOUD_PASSWORD; echo
export NEXTCLOUD_PASSWORD
```

### 3.2 用环境文件（避免改源码）

`nextcloud_config.py` 支持从文件加载配置，路径由 `NEXTCLOUD_ENV_FILE` 指定。文件格式为一行一个 `NEXTCLOUD_*` 变量（可带 `export` 前缀），只接受 `NEXTCLOUD_USER` / `NEXTCLOUD_PASSWORD` / `NEXTCLOUD_BASE` 三个键：

```bash
export NEXTCLOUD_ENV_FILE=/path/to/.nextcloud_env
bash auto_test/auto_test.sh -p arcs --skip-install
```

`.nextcloud_env` 内容示例：

```text
NEXTCLOUD_USER=leifang
NEXTCLOUD_PASSWORD=xxxxxxxx
NEXTCLOUD_BASE=http://172.29.236.139:8080
```

## 4. 添加一个新用例

一个用例贯穿三个阶段，需要在三个地方登记（以 ARCS 为例，其它平台同理）：

### 4.1 上传模型资源

把用例的 ONNX（量化训练导出）和参考输入/输出二进制上传到 Nextcloud `models/` 下：

```bash
export NEXTCLOUD_USER=<用户>
export NEXTCLOUD_BASE=http://172.29.236.139:8080
sh auto_test/upload.sh /path/to/你的模型目录
```

`upload.sh` 是 `nextcloud_upload.py` 的包装。上传目录时，目录内容会放到 `/models/<目录名>/`；上传单个文件默认放到 `/models/`，用 `--remote-dir` 指定子目录：

```bash
sh auto_test/upload.sh /path/to/model.onnx --remote-dir models/你的模型目录
```

已有同名文件会被覆盖（`overwrite=True` 默认开启）；账户需有对应目录的写权限。也可直接跑 `python3 auto_test/nextcloud_upload.py ...`（`.py` 不能 `sh` 执行）。

### 4.2 登记模型目录名

在平台脚本顶部的 `<platform>_models` 数组里加一行目录名。例如 `arcs_test.sh`：

```bash
declare -a arcs_models=(
    ...
    "你的模型目录"   # 新增
)
```

这个数组决定下载阶段拉取哪些目录到 `model.test/`。

### 4.3 登记打包 + 校验命令

在 `run_pack_validate_stage` 里用 `run_pack_validate_case "<case名>" <tpacker 命令> [--validator <tvalidator 命令>]` 增加一条：

```bash
run_pack_validate_case "你的case名" \
    tpacker -g "$test_dir/你的模型目录/xx.onnx" -o "$test_dir/你的模型目录/xx.bin" \
    --validator \
    tvalidator -l "$ROOT_DIR/executor/libs/arcs/linux64/libthinker.so" \
        -g "$test_dir/你的模型目录/xx.onnx" -r "$test_dir/你的模型目录/xx.bin"
```

要点：

- `<case名>` 用于日志与 `--case` 过滤，须唯一。
- `tpacker` 命令负责把 ONNX 打包成 `.bin`（详见 `./thinker_packer.md`，动态 shape 用 `-c`，切分子图用 `--inputs`/`--outputs`，内存布局用 `-m` 等）。
- `--validator` 之后的命令是 `tvalidator` 一致性校验；若该 case 的 `tvalidator` 依赖打包产出的**中间 ONNX**（`workspace/<模型>/model.ignore/*.onnx`），脚本会自动给 `tpacker` 追加 `-d true` 以导出中间图。
- 不需要校验时（例如 `venus_test.sh` 里 LogSoftmaxInt 不被 Linger 支持）用 `--skip-validator` 显式跳过。
- 若校验与参考值有已知差异但暂不阻塞，可用 `--validator-todo` 记为「Linger/reference 错误」而非 FAIL（见 `arcs_test.sh` 的 `run_tvalidator_todo_case`）。

### 4.4 增加仿真单测段

在平台测试源文件（`arcs_linux_x86/test_arcs.cpp` 等）里加一个 `TEST_CASE` / `SECTION`。这些文件是 Catch2 单测，用 `run_model_bin_test`（或 `run_model_init_test`）加载 `model.test/` 下的资源并逐位比对输出：

```cpp
TEST_CASE("你的case名", "[interface]") {
    const std::string root = "你的模型目录";
    const std::string resource = file(root, "xx.bin");   // file() 拼成 ./model.test/<root>/<name>
    SECTION("model init") { run_model_init_test(resource); }
    SECTION("你的case名") {
        run_model_bin_test(resource,
                           {file(root, "input.bin")},     // 输入
                           {file(root, "output.bin")});   // 参考输出
    }
}
```

> 这与旧文档「复制 SECTION 段新建一段」是同一套做法，只是文件从单一的 `linux_x86/test_x86.cpp` 拆成了按平台划分的三个文件。

### 4.5 打包 case 表

`config/packer_tmp.sh` 维护了 arcs/venusa 全部 tpacker 命令的 `case_add` 表。**新增用例后，也要在这里同步一条**：

```bash
case_add arcs 你的case名 \
    'tpacker -g "$TEST_DIR/你的模型目录/xx.onnx" -o "$TEST_DIR/你的模型目录/xx.bin"'
```

（命令字符串是字面量，`$TEST_DIR` 会在执行时 `eval` 展开；`--config_file` 用例的输出路径从 json 的 `output_path` 解析。）

## 5. 芯片 CRC 校验（--chip）

`arcs_test.sh` 与 `venusa_test.sh` 在每个 case 的 tpacker、tvalidator 成功后，会用刚打包的 `.bin` 跑 `tchipchecker` 做芯片端 vs 仿真端 CRC 比对；`venus_test.sh` 因缺少固件/烧录适配，恒为 SKIP。

相关配置：

| 项 | 说明 |
| --- | --- |
| `deps/arcs/chipcheck.env`、`deps/venusa/chipcheck.env` | 烧录器路径、默认串口（arcs=`/dev/ttyACM1`、venusa=`/dev/ttyACM0`） |
| `ARCS_PORT` / `VENUSA_PORT` | 覆盖默认串口 |
| `CHIPCHECK_SEED` | 随机输入种子（默认 1234） |
| `CHIPCHECK_TIMEOUT` | 串口日志采集秒数（默认 15） |

行为判定：未探测到板卡记为 SKIP（不影响主机测试）；探测到板卡后，烧录/仿真/CRC 任一失败记为 FAIL 并计入平台最终结果。

```bash
ARCS_PORT=/dev/ttyACM1 CHIPCHECK_SEED=1234 CHIPCHECK_TIMEOUT=15 \
  bash auto_test/auto_test.sh -p arcs --case cutline_part2 --chip --skip-install
```

单 case 日志在 `output_chipcheck/logs/<platform>_<case>.log`；板卡探测（`chipcheck_probe`）不单独写文件，结果随平台日志输出到 `<platform>_output.log`。也可脱离自动测试直接用 `tchipchecker --model xx.bin -b /dev/ttyACM1` 校验已打包资源（见 [`./thinker_chipcheck.md`](./thinker_chipcheck.md)）。

## 6. 结果判定与日志

各平台脚本按 `[MODULE]` / `[SUMMARY]` / `[RESULT]` 标记输出，最终一行是 `<PLATFORM>_PLATFORM_TEST=PASS` 或 `=FAIL`。顶层 `auto_test.sh` 据此 grep 判断：

- 全部通过：清理临时 `build`/`bin` 与 `*.log`；
- 任一平台失败：保留 `model.test/` 与 `<platform>_output.log` 便于排查，并以非零码退出。

常见排查入口：`<platform>_output.log`（该平台完整输出）、`output_chipcheck/logs/`（芯片 CRC 日志）、`workspace/<模型>/model.ignore/`（打包中间图，用于 tvalidator 定位）。