# src_venus —— VENUS 平台 thinker_infer 应用源码

`tchipchecker` 在 VENUS (CSK6) 平台上维护的 AP 侧业务源码，仅包含
`thinker_infer` 的推理逻辑实现：

```
src_venus/
├── main.c             # AP 入口：boot_cp、资源加载、拷贝输入、触发推理
├── thinker_infer.c    # 推理服务封装（GCS thinker service 调用）
└── thinker_infer.h
```

## 其它文件的归属

- AP 工程模板（CMakeLists/Kconfig/prj.conf/board overlay/资源打包）：
  `deps/venus/ap_app/thinker_infer/`
- 构建编排：`tools/tchipcheck/scripts/venus/build_ap.sh`
- 构建产物与当前模型的 staging：`output_chipcheck/build/venus/ap_workspace/`

`build_ap.sh` 会把上面的模板复制为 AP 工作区，再把本目录的 3 个源文件
复制进 `<workspace>/src/`，最后注入 model.bin 与 venus_cp.bin 后编译。
