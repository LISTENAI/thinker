# Linux Thinker 仿真示例

`test_thinker` 使用普通 Thinker 资源和紧凑二进制输入执行模型，可将每个输出写入文件。
输入、输出文件的顺序必须与资源的公共 I/O 顺序一致，文件字节数必须匹配运行时 dtype/shape。

```bash
cmake -S . -B out/demo_linux \
  -DTHINKER_TARGET_PLATFORM=VENUSA \
  -DTHINKER_LIBRARY_OUTPUT_DIR="$PWD/out/demo_linux/lib"
cmake --build out/demo_linux --target test_thinker -j4

bin/test_thinker model.bin input0.bin input1.bin output0.bin output1.bin
```

根据模型实际 I/O 数量调整文件参数。输出使用覆盖写入，避免重复运行时向旧文件追加数据。
加载、读取或执行失败返回非零退出码。

需要固定参考输入输出、图版本和元数据校验时，使用
`auto_test/bin_io/model_runtime.py` 的 JSON/bin 校验入口；芯片与主机 CRC 校验使用
`tchipchecker`，说明见 `tools/tchipcheck/README.md`。
