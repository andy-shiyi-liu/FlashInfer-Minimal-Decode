# FlashInfer Decode 实现梳理

本文总结 FlashInfer 中与 decode 相关的主调用链，重点覆盖默认 `batch decode + paged KV cache` 路径，并补充单条 decode、XQA、TRT-LLM Gen、cuDNN 等分支。

## 1. 仓库定位

FlashInfer 不是一个完整的 LLM serving 框架，而是一个面向推理的高性能 GPU 算子库和内核生成器。  
对于 decode，它提供的核心能力是：

- decode attention
- paged KV cache 管理
- 多后端分发
- JIT 生成特化 CUDA 模块

公开 API 的导出入口主要在 `flashinfer/__init__.py`，其中 decode 相关接口包括：

- `single_decode_with_kv_cache`
- `BatchDecodeWithPagedKVCacheWrapper`
- `CUDAGraphBatchDecodeWithPagedKVCacheWrapper`
- `BatchDecodeMlaWithPagedKVCacheWrapper`
- `cudnn_batch_decode_with_kv_cache`

核心 Python 逻辑在 `flashinfer/decode.py`。

## 2. 最常用主路径

最典型的 decode 路径是 `BatchDecodeWithPagedKVCacheWrapper`：

```text
用户代码
  -> flashinfer.BatchDecodeWithPagedKVCacheWrapper(...)
  -> wrapper.plan(...)
  -> wrapper.run(q, paged_kv_cache)
  -> 选择后端 / 选择模块
  -> JIT 生成或加载 decode 模块
  -> Python custom op
  -> csrc/*.cu + binding
  -> include/flashinfer/attention/decode.cuh
  -> CUDA kernel
```

其中：

- Python wrapper 负责参数管理、workspace 管理、后端选择
- JIT 层负责生成特化的 C++/CUDA 源码
- `csrc` 层负责 plan/run 的导出和参数拼装
- `include/flashinfer/attention/decode.cuh` 里是真正的 decode kernel 实现

## 3. Python 层调用链

### 3.1 wrapper 构造

入口类是 `flashinfer/decode.py` 中的 `BatchDecodeWithPagedKVCacheWrapper`。

构造阶段主要做：

- 保存 `kv_layout`
- 记录 `use_tensor_cores`
- 记录 `use_cuda_graph`
- 分配 float/int workspace
- 如有 `jit_args`，则构造自定义 JIT 模块

### 3.2 `plan()`

`plan()` 的职责不是做真正 attention，而是准备后续 decode 运行所需的辅助数据结构。

它主要做三件事：

1. 处理 paged KV 元数据
- `indptr`
- `indices`
- `last_page_len`

2. 决定走哪条后端路径
- `trtllm-gen`
- `use_tensor_cores=True` 时走 paged prefill/tensor-core 路径
- 默认走普通 batch decode kernel 路径

3. 调底层模块的 `plan()`
- 得到 `plan_info`
- 后续 `run()` 会复用它

### 3.3 `run()`

`run()` 的职责是：

1. 解包 paged KV cache  
支持：
- `(k_cache, v_cache)` tuple
- 单个 5D tensor

2. 检查 dtype / layout / output shape

3. 调底层模块执行
- tensor-core 路径：调用 `paged_run`
- 普通 decode 路径：调用 `run`

## 4. 默认 batch decode 的 JIT 调用链

普通 batch decode 路径会调用：

```text
get_batch_decode_module(...)
  -> gen_batch_decode_module(...)
  -> gen_customize_batch_decode_module(...)
  -> 生成 batch_decode_kernel.cu
  -> 拷贝 batch_decode.cu / batch_decode_jit_binding.cu
  -> build_and_load()
```

生成出来的源码主要有：

- `batch_decode_kernel.cu`
- `batch_decode.cu`
- `batch_decode_jit_binding.cu`

这些文件的模板/源文件位于 `csrc/`：

- `csrc/batch_decode.cu`
- `csrc/batch_decode_jit_binding.cu`
- `csrc/batch_decode_kernel_inst.jinja`
- `csrc/batch_decode_customize_config.jinja`

JIT 的关键作用是把这些信息固化成模板参数：

- `dtype_q`
- `dtype_kv`
- `dtype_o`
- `idtype`
- `head_dim_qk`
- `head_dim_vo`
- `pos_encoding_mode`
- 是否使用 sliding window
- 是否使用 logits soft cap
- 使用的 `AttentionVariant`

也就是说，FlashInfer 的 decode kernel 不是一个“统一大 kernel 在运行时判断所有分支”，而是按具体配置生成特化代码。

## 5. csrc 层职责

### 5.1 binding

`csrc/batch_decode_jit_binding.cu` 非常薄，只导出两个符号：

- `plan`
- `run`

因此 Python 里拿到的 `_cached_module.plan` / `_cached_module.run`，本质上就是这里导出的函数。

### 5.2 `BatchDecodeWithPagedKVCachePlan`

定义在 `csrc/batch_decode.cu`。

它会：

- 校验输入类型
- 调 `DecodePlan(...)`
- 返回 `DecodePlanInfo` 的序列化向量

真正的计划逻辑不在 `csrc`，而在：

- `include/flashinfer/attention/scheduler.cuh`

### 5.3 `BatchDecodeWithPagedKVCacheRun`

它负责：

1. 把 `plan_info_vec` 反序列化成 `DecodePlanInfo`
2. 构造 `paged_kv_t`
3. 从 workspace offset 还原各种 device 指针
4. 组装 `Params`
5. 调 `BatchDecodeWithPagedKVCacheDispatched(...)`

所以 `csrc` 层的本质是：

- 作为 Python 和 CUDA 模板实现之间的桥
- 不做复杂算法本身
- 负责参数解释和对象拼装

## 6. `DecodePlanInfo` 是什么

`DecodePlanInfo` 定义在 `include/flashinfer/attention/scheduler.cuh`。

它包含：

- `padded_batch_size`
- `v_offset`
- `s_offset`
- `request_indices_offset`
- `kv_tile_indices_offset`
- `o_indptr_offset`
- `block_valid_mask_offset`
- `kv_chunk_size_ptr_offset`
- `enable_cuda_graph`
- `split_kv`

这些字段表示的是：

### `padded_batch_size`

实际 launch 的 block-x 数量。  
在 CUDA Graph 模式下，为了固定 launch 形状，可能会大于真实 batch size。

### `v_offset` / `s_offset`

仅在 `split_kv=true` 时使用。  
对应中间临时输出：

- `tmp_v`
- `tmp_s` 或临时 lse

### `request_indices_offset`

指向一个映射数组，表示：

```text
当前 block-x 对应原始哪个 request
```

### `kv_tile_indices_offset`

指向另一个映射数组，表示：

```text
当前 block-x 对应这个 request 的第几个 KV chunk
```

### `o_indptr_offset`

供 merge 阶段使用。  
表示每个原始 request 在中间输出里占用多少 chunk 结果。

### `block_valid_mask_offset`

供 CUDA Graph 使用。  
多 launch 出来的 padding block 会通过这个 mask 被直接跳过。

### `kv_chunk_size_ptr_offset`

指向一个整数，表示当前 decode 里使用的 KV chunk 大小。

### `split_kv`

表示是否开启“把长 KV 序列切成多个 chunk 并行算，再 merge”的路径。

## 7. `plan()` 阶段真正做了什么

真正的 decode 规划逻辑在 `scheduler.cuh` 的 `DecodePlan(...)`。

它的核心流程是：

```text
DecodePlan
  -> work_estimation
  -> 判断是否 split_kv
  -> 计算 padded_batch_size
  -> 生成 request_indices / kv_tile_indices / o_indptr
  -> 分配 workspace offset
  -> 拷贝这些元数据到 GPU int workspace
```

### 7.1 是否 split-kv

`BatchDecodeWithPagedKVCacheWorkEstimationDispatched(...)` 会根据：

- batch size
- head/group size
- page size
- 每个 request 的页数
- kernel occupancy

判断：

1. 不 split
2. split-kv

直观理解：

- 如果 batch 已经足够大，GPU 很容易被填满，就没必要再切 KV
- 如果 batch 不大但单条序列很长，把每条 request 切成多个 KV chunk 更有利于并行

### 7.2 `DecodeSplitKVIndptr`

这个函数会生成：

- `request_indices`
- `kv_tile_indices`
- `o_indptr`

例如原始 batch：

- req0: 1 个 chunk
- req1: 3 个 chunk
- req2: 2 个 chunk

则：

```text
request_indices = [0, 1, 1, 1, 2, 2]
kv_tile_indices = [0, 0, 1, 2, 0, 1]
o_indptr        = [0, 1, 4, 6]
```

含义：

- `request_indices[i]` 说明第 `i` 个 block-x 属于哪个原始 request
- `kv_tile_indices[i]` 说明第 `i` 个 block-x 是该 request 的第几个 KV chunk
- `o_indptr` 说明每个 request 在中间输出里占多少段，merge 时要用

## 8. paged KV cache 三个核心元数据的职责

FlashInfer 的 paged KV cache 统一抽象为 `paged_kv_t`，定义在：

- `include/flashinfer/page.cuh`

它的核心字段包括：

- `indices`
- `indptr`
- `last_page_len`

这三个字段是 decode 能从 paged cache 恢复逻辑序列的关键。

### `indptr`

表示每个 request 用了多少页。

对第 `i` 个 request：

```text
页范围 = [indptr[i], indptr[i+1])
```

### `indices`

表示逻辑页到物理页的映射。

也就是：

```text
第 j 个逻辑 page 实际落在哪个物理 page 上
```

这是 paged KV cache 最核心的 page table。

### `last_page_len`

表示每个 request 最后一页只使用了多少 token。

真实 KV 长度通过 `get_length(batch_idx)` 计算：

```text
(页数 - 1) * page_size + last_page_len
```

如果没有 `last_page_len`，最后一页未填满的部分会被误当成有效 token。

## 9. `run()` 阶段如何把这些元数据接到 kernel

`csrc/batch_decode.cu` 的 `BatchDecodeWithPagedKVCacheRun(...)` 中，会构造：

```cpp
paged_kv_t<DTypeKV, IdType> paged_kv(...)
```

它把：

- `k_data`
- `v_data`
- `indices`
- `indptr`
- `last_page_len`
- strides
- head_dim
- page_size
- layout

统一打包进一个对象。

这样 kernel 只需要面向 `paged_kv_t` 取数据，不需要知道 Python 侧输入是：

- tuple `(k_cache, v_cache)`
- 还是 5D fused tensor

同时，`run()` 还会从 `DecodePlanInfo` 中恢复出：

- `request_indices`
- `kv_tile_indices`
- `o_indptr`
- `kv_chunk_size_ptr`
- `block_valid_mask`

如果 `split_kv=true`，还会恢复：

- `tmp_v`
- `tmp_s`

然后全部塞进 `Params`，最终调：

```text
BatchDecodeWithPagedKVCacheDispatched(...)
```

## 10. kernel 本体如何理解

默认 batch decode 的 kernel 主逻辑在：

- `include/flashinfer/attention/decode.cuh`

其中最关键的 device 函数是：

- `BatchDecodeWithPagedKVCacheDevice(...)`

### 10.1 block-x 不是原始 batch idx

kernel 开头会先取：

- `batch_idx = params.request_indices[bx]`
- `kv_tile_idx = params.kv_tile_indices[bx]`

这说明 block-x 在 split-kv 情况下对应的是“调度后的 chunk 条目”，不是原始 batch 下标。

### 10.2 计算当前 chunk 的范围

kernel 里会先取：

- `kv_len = paged_kv.get_length(batch_idx)`
- `kv_chunk_size = *params.kv_chunk_size_ptr`

然后根据 `partition_kv` 决定：

- `chunk_start`
- `chunk_end`
- `chunk_size`

如果不 split：

```text
chunk_start = 0
chunk_end   = kv_len
```

如果 split：

```text
chunk_start = kv_tile_idx * kv_chunk_size
chunk_end   = min((kv_tile_idx + 1) * kv_chunk_size, kv_len)
```

### 10.3 如何从 paged cache 取 K/V

核心思路是：

1. 先把逻辑 token 位置映射成“第几个 page + 页内第几个 entry”
2. 再通过 `indices` 找到真实物理 page
3. 最后得到真实内存地址

具体做法是：

- `packed_page_iter_base = paged_kv.indptr[batch_idx] * page_size + chunk_start`
- 用 `page_size.divmod(...)` 拆出 `(page_iter, entry_idx)`
- 调 `protective_get_kv_offset(...)` 拿到真实 offset

这一步本质上就是 paged attention 的地址翻译层。

### 10.4 attention 计算主体

decode kernel 的主体仍然是 FlashAttention 风格的流式累计：

- 预取 K/V tile 到 shared memory
- 计算 `qk`
- 做 mask / positional encoding / logits transform
- 增量更新 `m / d / o` 状态
- 最后写回输出和 lse

其中：

- `compute_qk(...)` 负责 qk 计算与 softmax 状态更新
- `update_local_state(...)` 负责用 V 更新输出状态
- `sync_state(...)` 负责线程块内部归并状态

## 11. split-kv 与非 split-kv 的区别

在 `BatchDecodeWithPagedKVCacheDispatched(...)` 中分成两条路径：

### 非 split-kv

如果 `tmp_v == nullptr`：

- `params.partition_kv = false`
- kernel 直接写最终输出 `o/lse`

### split-kv

如果 `tmp_v != nullptr`：

- `params.partition_kv = true`
- 每个 chunk 先写到 `tmp_v/tmp_s`
- 然后再调用 merge：
  - `VariableLengthMergeStates(...)`
  - 或 `VariableLengthAttentionSum(...)`

因此 split-kv 的完整路径是：

```text
长序列 request
  -> 切成多个 KV chunk
  -> 每个 chunk 独立算 attention 局部状态
  -> 根据 o_indptr 把同一 request 的多个 chunk merge
  -> 得到最终输出
```

## 12. `block_valid_mask` 的作用

这是为 CUDA Graph 准备的。

因为 CUDA Graph 要求 launch 形状固定，所以某些时候会：

- `padded_batch_size` 大于真实 batch size

这时多出来的 block 会在 kernel 开头通过：

```cpp
if (block_valid_mask && !block_valid_mask[bx]) return;
```

被直接跳过。

所以 `block_valid_mask` 本质上只是“无效 block 的屏蔽位图”。

## 13. 单条 decode 路径

单请求入口是：

- `single_decode_with_kv_cache`

有两条实现路线：

### 普通单条 decode

```text
single_decode_with_kv_cache
  -> get_single_decode_module(...)
  -> gen_single_decode_module(...)
  -> gen_customize_single_decode_module(...)
  -> single_decode*.cu
  -> decode.cuh
```

### tensor-core 单条 decode

如果 `use_tensor_cores=True`：

```text
single_decode_with_kv_cache
  -> get_single_prefill_module("fa2", ...)
  -> 复用 single prefill kernel
```

也就是说，tensor-core decode 会复用 prefill FMHA 路径，而不是走默认 decode CUDA-core 模板。

## 14. 为什么 tensor-core batch decode 走 prefill 路径

`BatchDecodeWithPagedKVCacheWrapper` 在 `use_tensor_cores=True` 时，`plan()` 不会取默认 decode 模块，而会取：

- `get_batch_prefill_module(...)`

随后 `run()` 走的是：

- `paged_run(...)`

原因是这里把“decode with paged KV cache”映射到了更通用的 paged prefill FMHA 框架，尤其是 FA2/FA3/tensor-core 后端下，这样更利于性能实现和后端复用。

所以：

- 语义上它是 decode
- 实现上它复用了 prefill/paged attention kernel 框架

## 15. XQA 分支

XQA 是 FlashInfer 里的专门化 decode 路线，偏向特定 GPU 架构的高性能 paged decode。

调用链：

```text
trtllm_batch_decode_with_kv_cache(..., backend="xqa")
  or xqa_batch_decode_with_kv_cache(...)
  -> flashinfer.xqa.xqa(...)
  -> get_xqa_module(...)
  -> gen_xqa_module(...).build_and_load()
  -> xqa_wrapper(...)
  -> flashinfer_xqa_binding.cu
  -> XQA kernel
```

特征：

- 支持特定架构
- 支持 speculative decoding
- 支持 FP8
- 支持 NVFP4 KV cache

它不是默认 `decode.cuh` 那套实现，而是一条专门化后端。

## 16. TRT-LLM Gen 分支

统一入口是：

- `trtllm_batch_decode_with_kv_cache`

当 `backend="trtllm-gen"` 或自动选择到它时，路径是：

```text
trtllm_batch_decode_with_kv_cache
  -> trtllm_paged_attention_decode(...)
  -> TRT-LLM 风格 decoder backend
```

它本质上是：

- FlashInfer 的统一 API
- 接到 TRT-LLM 的 decode backend

因此和默认 decode kernel 是另一条实现路径。

## 17. cuDNN 分支

入口是：

- `cudnn_batch_decode_with_kv_cache`

路径是：

```text
cudnn_batch_decode_with_kv_cache
  -> cuDNN graph / generated op
  -> cuDNN SDPA decode
```

这也是一条替代后端，不走默认 `decode.cuh` 模板实现。

## 18. 总结

如果只抓住 FlashInfer 默认 batch decode 主干，可以用下面这条路径理解：

```text
Python API
  -> BatchDecodeWithPagedKVCacheWrapper.plan()
  -> csrc/batch_decode.cu::BatchDecodeWithPagedKVCachePlan
  -> scheduler.cuh::DecodePlan
  -> 生成 DecodePlanInfo
  -> 生成 request_indices / kv_tile_indices / o_indptr / kv_chunk_size

Python API
  -> BatchDecodeWithPagedKVCacheWrapper.run()
  -> csrc/batch_decode.cu::BatchDecodeWithPagedKVCacheRun
  -> 构造 paged_kv_t
  -> 从 DecodePlanInfo 恢复 GPU 指针
  -> decode.cuh::BatchDecodeWithPagedKVCacheDispatched
  -> decode.cuh::BatchDecodeWithPagedKVCacheKernel
  -> decode.cuh::BatchDecodeWithPagedKVCacheDevice
  -> 通过 indptr / indices / last_page_len 访问真实 K/V
  -> 如果 split-kv:
       先写 tmp_v/tmp_s，再 merge
     否则:
       直接写最终 o/lse
```

其中最关键的理解点有三个：

1. `paged_kv_indptr + paged_kv_indices + paged_kv_last_page_len` 一起定义了逻辑序列如何映射到 paged KV cache。
2. `plan()` 不是可有可无的准备步骤，它负责生成 split-kv 调度所需的全部元数据。
3. decode 的“并行化关键”不只是 kernel 本身，还包括 `request_indices / kv_tile_indices / o_indptr` 这套调度结构。
