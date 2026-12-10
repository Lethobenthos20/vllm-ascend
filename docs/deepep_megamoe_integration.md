# DeepEP MegaMoE 接入代码说明

本分支是历史 r223 + PR24381 C8/Conv/GMM 集成代码上的实验交付，尚未迁移到 main。
基线：`3c39df507689d227e016e1d3965ad53c99560cfa`；算子接入代码提交截止：`db4831c03b27ebf53dcb83fb372fe614cf50a0fa`。
配套 vLLM 提交：`62d4bc3c7e33b1b6c906e233e6af2d3506c482ca`。

## 新算子接入代码在哪里

下列链接固定到接入代码提交，便于逐行检查。

|位置|函数/关键代码|作用|
|---|---|---|
|[ascend_config.py](https://github.com/Lethobenthos20/vllm-ascend/blob/db4831c03b27ebf53dcb83fb372fe614cf50a0fa/vllm_ascend/ascend_config.py#L53)|get_mega_moe_backend|解析 VLLM_ASCEND_MEGAMOE_BACKEND=cann/deepep/auto，默认 cann|
|[moe_utils.py](https://github.com/Lethobenthos20/vllm-ascend/blob/db4831c03b27ebf53dcb83fb372fe614cf50a0fa/vllm_ascend/ops/fused_moe/moe_utils.py#L192)|load_deepep_mega_moe_ops|导入 deep_ep_experimental.megamoe，返回 SymmBuffer、mega_moe、transform_weights_for_mega_moe|
|[w4a8_mxfp4.py](https://github.com/Lethobenthos20/vllm-ascend/blob/db4831c03b27ebf53dcb83fb372fe614cf50a0fa/vllm_ascend/quantization/methods/w4a8/w4a8_mxfp4.py)|process_weights_after_loading / get_fused_mc2_weights|预转换并选取新版权重与 scale 布局|
|[moe_comm_method.py 初始化](https://github.com/Lethobenthos20/vllm-ascend/blob/db4831c03b27ebf53dcb83fb372fe614cf50a0fa/vllm_ascend/ops/fused_moe/moe_comm_method.py#L311)|FusedMC2CommImpl.__init__|选择新版 API，提前构造通信 buffer|
|[SymmBuffer 初始化](https://github.com/Lethobenthos20/vllm-ascend/blob/db4831c03b27ebf53dcb83fb372fe614cf50a0fa/vllm_ascend/ops/fused_moe/moe_comm_method.py#L443)|_init_mega_moe_symm_buffer|激活 ACL 设备，以匹配的 CPU 控制组握手，设置 fp8xfp4/SwiGLU 与形状参数|
|[真实算子调用](https://github.com/Lethobenthos20/vllm-ascend/blob/db4831c03b27ebf53dcb83fb372fe614cf50a0fa/vllm_ascend/ops/fused_moe/moe_comm_method.py#L766)|_apply_deepep_mega_moe / fused_experts|把 hidden_states、int32 topk_ids、float32 topk_weights、w1/w2 和 buffer 传给新版 mega_moe|
|[mega_moe_context.py](../vllm_ascend/ops/fused_moe/mega_moe_context.py)|try_share_mega_moe_buffer|跳过旧 CANN 的 buffer view-sharing ABI|
|[shared_experts.py](../vllm_ascend/ops/fused_moe/shared_experts.py)|共享专家路径选择|缺少融合 MXFP SwiGLU 时使用兼容路径|

核心执行链：

```text
VLLM_ASCEND_MEGAMOE_BACKEND=deepep
  -> get_mega_moe_backend()
  -> transform_weights_for_mega_moe(...)
  -> SymmBuffer(...)
  -> _apply_deepep_mega_moe(...)
  -> deep_ep_experimental.megamoe.mega_moe(...)
```

外部 additional-config 使用 enable_fused_mc2=2，保留独立 shared expert。
本次只覆盖 W4A8 MXFP 路径；新版 shared-expert 融合 mode 3 显式拒绝。

## 仓库外的必需修复

本分支本身不包含 DeepEP wheel 源码。实验使用 ascend_deepep 0.1.0.dev5、
torch 2.10.0+cpu、torch_npu 2.10.0.post7，并配套两项包内修复：

- deep_ep/_native.py：bundled SHMEM 使用 RTLD_DEEPBIND 隔离 HYBM 同名符号，
  避免 memfabric_hybrid 抢占符号后初始化返回 -4。
- deep_ep_experimental/megamoe/api.py：保留 graph capture 对应的 native Plan，
  避免已捕获图引用释放后的 workspace。普通 eager BS 不无限缓存。

这两项修复在单独的运行时交付 payload 中；仅 checkout 本分支不等于获得修复后的 wheel。
最终实验 api.py SHA256 为
`d619bdc71f99a2c67007268d883b09af6eeec9f2f5b410f7d28c71a5acd2ad63`。
caller-stream 候选失败，未作为最终修复。

## 验证状态

此前相关单测 43 通过；新版真实 curl 与同步 eager 的 128K P/D 请求均完成。
FULL_DECODE_ONLY 重复压力仍有 hang，尚未完成稳定 A/B 验证。

单轮 1K 输入/256 输出、192 请求、并发 48、prefix 命中 0%：
新版 1541.37 output tok/s，旧版 1179.80 output tok/s，约 +30.65%。
该值是 pilot，不能作为稳定收益结论。

128K profiling 使用 enforce-eager、launch blocking、关闭 async scheduling、MTP3。
P 正常解析四 rank；D 请求 256/256 完成，但 stop 中断、原生 TEXT 导出失败或停滞，
最终从真实 CANN DB 恢复 compute-only kernel CSV/trace，未重建 CPU 关联或 PMU。

## 查看完整接入差异

```bash
git diff 3c39df507689d227e016e1d3965ad53c99560cfa db4831c03b27ebf53dcb83fb372fe614cf50a0fa
git log --oneline 3c39df5..db4831c
```

