# minimal-decode

最小化的 FlashInfer decode 示例代码，由[FlashInfer代码仓库](https://github.com/flashinfer-ai/flashinfer)提取而来，目标是提供一个独立可编译的 C/C++/CUDA demo：

- 批量 paged KV cache decode
- 运行时切换 `tensor core` / `non-tensor-core`
- 无 Python / TVM / cuDNN 依赖
- 将所需 `flashinfer` 头子集内聚到 `minimal-decode/internal/flashinfer_subset/`

当前边界：

- `fp16`
- `NHD` paged KV layout
- `head_dim=128`
- `pos_encoding=NONE | ROPE_LLAMA`
- `q_len_per_req=1`
- 不支持 sliding window / logits soft cap / CUDA Graph / FP8 / split-kv

构建：

```bash
cd minimal-decode
make
```

默认 `make` 会配置并构建到 `minimal-decode/build/`，并显式使用 `sm_80`。
这是因为当前最小实现依赖 CUDA `barrier/pipeline` 同步原语，要求目标架构至少是 `sm_70`，而 tensor-core 主路径也以 `sm_80` 作为默认验证目标。

如果你要改成别的 GPU 架构，可以覆盖：

```bash
cd minimal-decode
make CUDA_ARCH=90
```

等价的原始 CMake 命令：

```bash
cmake -S minimal-decode -B minimal-decode/build -DCMAKE_CUDA_ARCHITECTURES=80
cmake --build minimal-decode/build -j
```

测试：

```bash
cd minimal-decode
make test
```

自定义单次测试负载：

```bash
./build/minimal_decode_test \
  --mode=single \
  --backend=both \
  --batch-size=2 \
  --num-qo-heads=16 \
  --num-kv-heads=4 \
  --kv-len=193 \
  --page-size=16 \
  --rope=1 \
  --repeat=2 \
  --seed=123
```

列出内置测试用例：

```bash
./build/minimal_decode_test --list-cases=1
```

测试模式分层：

- `--mode=suite`
  - 运行全部内置测试用例
  - 不接受 `--case`
  - 不接受 workload 形状覆盖参数，如 `--batch-size`、`--kv-len`
- `--mode=case --case=<name>`
  - 运行单个内置测试用例
  - 保持该内置用例的固定 workload 形状
  - 允许调整 backend、repeat、seed、阈值等执行参数
- `--mode=single`
  - 运行一条完全自定义的 workload
  - 不接受 `--case`

示例：

```bash
./build/minimal_decode_test --mode=suite
./build/minimal_decode_test --mode=case --case=basic_page16 --backend=both
./build/minimal_decode_test --mode=single --backend=both --batch-size=2 --kv-len=193 --page-size=16
```

运行：

```bash
./build/minimal_decode_demo --backend=cuda --rope=0
./build/minimal_decode_demo --backend=tensor --rope=1
./build/minimal_decode_demo --backend=both --batch-size=3 --kv-len=257 --page-size=8
```

`minimal_decode_demo --help` 和 `minimal_decode_test --help` 会打印完整 CLI。当前支持的主要参数包括：

- `--batch-size`
- `--num-qo-heads`
- `--num-kv-heads`
- `--kv-len`
- `--page-size`
- `--head-dim`
- `--backend=cuda|tensor|both`
- `--rope`
- `--sm-scale`
- `--rope-scale`
- `--rope-theta`
- `--seed`
- `--repeat`
- `--validate-reference`
- `--validate-backends`
- `--reference-max-abs-threshold`
- `--reference-mean-abs-threshold`
- `--backend-max-abs-threshold`

## 参数说明

下面的参数在 `minimal_decode_demo` 和 `minimal_decode_test --mode=single` 中都可以使用。  
其中 `minimal_decode_test --mode=case` / `--mode=suite` 只允许其中一部分“执行控制参数”，不允许改写内置 case 的 workload 形状。

### 负载形状参数

- `--batch-size`
  - 一个 batch 中的请求数。
  - 每个请求都有自己的一段 paged KV cache。
  - 输出张量形状中的第一维就是这个值。

- `--num-qo-heads`
  - query/output 的 attention head 数。
  - 输出张量形状是 `[batch_size, num_qo_heads, head_dim]`。

- `--num-kv-heads`
  - KV cache 的 head 数。
  - 必须整除 `num_qo_heads`。
  - `num_qo_heads / num_kv_heads` 就是 GQA 的 `group_size`。

- `--kv-len`
  - 每个请求的历史 KV 长度。
  - 当前实现里所有请求使用相同的 `kv_len`，只是最后一页可能是不满页。

- `--page-size`
  - paged KV cache 每页容纳的 token 数。
  - `num_pages_per_seq = ceil(kv_len / page_size)`。
  - `page_size=1` 时是最细粒度分页，`page_size=8/16` 更接近常见 serving 场景。

- `--head-dim`
  - 每个 head 的维度。
  - 当前最小实现只支持 `128`，传其他值会直接报错。

### 后端与位置编码参数

- `--backend=cuda|tensor|both`
  - `cuda`：只跑 non-tensor-core 路径。
  - `tensor`：只跑 tensor-core 路径。
  - `both`：两条路径都跑；如果开启 backend 校验，会比较两条路径的输出差异。

- `--rope=0|1`
  - `0`：不使用 RoPE，等价于 `pos_encoding=NONE`。
  - `1`：使用 Llama 风格 RoPE，等价于 `pos_encoding=ROPE_LLAMA`。

- `--sm-scale=<float>`
  - softmax 前对 `qk` logits 使用的缩放。
  - 默认值是 `1 / sqrt(head_dim)`。
  - 只有在你想显式测试不同缩放时才需要传。

- `--rope-scale=<float>`
  - RoPE 的缩放因子。
  - 默认是 `1.0`。

- `--rope-theta=<float>`
  - RoPE 使用的 `theta`。
  - 默认是 `1e4`。

### 运行控制参数

- `--seed=<int>`
  - 随机数种子。
  - 控制生成的 `q/k/v` 随机输入，便于复现实验。

- `--repeat=<int>`
  - 同一 workload 连续运行多少次。
  - 最终只校验最后一次输出。
  - 主要用于简单的稳定性/热身测试，不是严格 benchmark。

- `--verbose=0|1`
  - 当前主要控制程序是否打印 workload summary。
  - `1` 更适合手动运行查看结果。

### 校验参数

- `--validate-reference=0|1`
  - 是否和 CPU reference 做数值比较。
  - `1` 时会计算 GPU 输出与 reference 的 `max_abs_err` 和 `mean_abs_err`。

- `--validate-backends=0|1`
  - 是否比较 `cuda` 和 `tensor` 两条后端输出。
  - 只有 `--backend=both` 时这个参数才有意义。

- `--reference-max-abs-threshold=<float>`
  - GPU 输出相对 CPU reference 的最大绝对误差阈值。

- `--reference-mean-abs-threshold=<float>`
  - GPU 输出相对 CPU reference 的平均绝对误差阈值。

- `--backend-max-abs-threshold=<float>`
  - 两个 GPU 后端之间的最大绝对误差阈值。

## 负载行为说明

这个最小实现跑的不是完整 Transformer block，而是“单 token decode attention”的最小闭环。

### 输入和输出是什么

每次 workload 会构造：

- `q`
  - 形状：`[batch_size, num_qo_heads, head_dim]`
  - 表示每个请求当前 decode token 的 query

- `paged k cache`
  - 逻辑上等价于 `[batch_size, kv_len, num_kv_heads, head_dim]`
  - 实际按页存成 `NHD` paged layout

- `paged v cache`
  - 布局与 `k cache` 对应

- `o`
  - 形状：`[batch_size, num_qo_heads, head_dim]`
  - 表示 decode attention 的输出

### paged KV 是怎样组织的

实现里当前假设：

- 所有请求拥有相同的 `kv_len`
- 所有请求使用相同的 `page_size`
- 每个请求的页数：
  - `num_pages_per_seq = ceil(kv_len / page_size)`
- 整个 batch 的总页数：
  - `total_pages = batch_size * num_pages_per_seq`

KV cache 在物理上被组织成：

- `k_data`: `[total_pages, page_size, num_kv_heads, head_dim]`
- `v_data`: `[total_pages, page_size, num_kv_heads, head_dim]`
- `indptr`: 每个请求对应哪些页
- `indices`: 页号表
- `last_page_len`: 每个请求最后一页的有效 token 数

也就是说，测试负载不是 ragged 张量直接传进去，而是先被打包成 paged KV cache，再走 decode kernel。

### 一次 workload 具体做了什么

对于一次运行：

1. 根据 CLI 参数生成随机 `fp16` 的 `q/k/v`。
2. 按 `page_size` 将 `k/v` 组织成 paged KV cache。
3. 根据 `--backend` 选择：
   - `cuda`
   - `tensor`
   - 或两者都跑
4. 如果 `--rope=1`，则 query 和 key 在 attention 中按 Llama RoPE 处理。
5. 如果启用 reference 校验：
   - 在 CPU 上跑一个朴素 attention reference
   - 对比 GPU 输出与 reference 的误差
6. 如果启用 backend 校验且 `--backend=both`：
   - 比较 `cuda` 和 `tensor` 两条路径输出的最大绝对误差

### CPU reference 的行为

CPU reference 做的是最直接的 attention 计算：

- 对每个 request / query head 取出对应的 KV head
- 计算整段历史上的 `q · k`
- 乘以 `sm_scale`
- 做 softmax
- 对 `v` 加权求和

如果开启 `rope`：

- query 的位置使用当前 decode 位置 `seq_len - 1`
- key 的位置使用各自历史 token 位置 `0..kv_len-1`

它的目标是提供“数值正确性基线”，不是性能基线。

## demo 和 test 的行为区别

- `minimal_decode_demo`
  - 面向手动实验
  - 一次只跑一条 workload
  - 更适合你扫参数、看误差、看某个具体配置

- `minimal_decode_test`
  - 面向回归验证
  - 支持三种模式：
    - `suite`：跑整套内置 case
    - `case`：跑一个固定内置 case
    - `single`：跑一条自定义 workload
  - 更适合测试和 CI

## 内置测试负载

当前内置 case 有四个：

- `basic_page1`
  - `batch_size=1`
  - `num_qo_heads=4`
  - `num_kv_heads=4`
  - `kv_len=64`
  - `page_size=1`
  - `rope=false`

- `basic_page16`
  - `batch_size=4`
  - `num_qo_heads=16`
  - `num_kv_heads=4`
  - `kv_len=128`
  - `page_size=16`
  - `rope=false`

- `gqa8_longer`
  - `batch_size=4`
  - `num_qo_heads=32`
  - `num_kv_heads=4`
  - `kv_len=511`
  - `page_size=16`
  - `rope=false`

- `rope_page16`
  - `batch_size=4`
  - `num_qo_heads=16`
  - `num_kv_heads=4`
  - `kv_len=128`
  - `page_size=16`
  - `rope=true`

这些 case 分别覆盖：

- 最小分页 `page_size=1`
- 更常见分页 `page_size=16`
- `group_size=8` 的 GQA
- 最后一页非满页的长序列
- `ROPE_LLAMA` 路径

## SRAM / Shared Memory 对测试负载的影响

这里的 “SRAM” 主要指 GPU SM 上的片上存储，尤其是 kernel 使用的 shared memory 和寄存器资源。

### 当前最小实现会不会根据 SRAM 做 host 侧分片

不会。

当前 `minimal-decode` 明确关闭了原始 FlashInfer 里更复杂的 `split-kv` 路径，因此：

- 不会在 host/planner 层把一条长序列拆成多个 KV chunk
- 不会因为 `kv_len` 太长，就自动拆成多个独立子任务再 merge
- 不会根据 workspace 或片上容量动态决定 chunk 大小

也就是说，当前测试用例没有“根据 SRAM 容量触发额外 host 侧分片”的行为。

### 当前实现仍然会受 SRAM 影响的地方

虽然没有 host 侧 `split-kv`，但 kernel 内部仍然是 tile 化执行的，所以片上 SRAM 仍然影响实际计算方式：

- K/V 不会整段一次性放进 shared memory
- kernel 会把当前要处理的一小块 K/V tile 搬到 shared memory
- 算完这一块，再继续处理下一块
- 这个 tile 的形状和 pipeline stage 数，会影响 shared memory 占用和吞吐

所以当前行为更准确地说是：

- 没有“序列级分片”
- 但有“kernel 内 tile 级分块”

### `kv_len` 很长时会发生什么

如果 `kv_len` 很长：

- 不会因为 shared memory 放不下整段 KV 而直接失败
- 因为实现本来就不是把整段 KV 放到 SRAM 中
- kernel 只是会循环更多次，逐 tile 扫完整个 KV 序列

因此长 `kv_len` 的主要影响是：

- 运行时间通常近似线性增长
- HBM 读取的 K/V 数据量增加
- shared memory tile 的重复装载次数增加
- 在小 batch 下更容易表现为单请求 latency 增大

### 哪些参数会间接影响片上资源压力

- `head_dim`
  - 当前固定为 `128`
  - 它直接影响每个 tile 在 shared memory / registers 中占用的数据量

- `num_qo_heads` / `num_kv_heads`
  - 会影响每个 CTA 处理的 head 组织方式，以及 GQA group size

- `page_size`
  - 不直接等于 shared memory tile 大小
  - 但会影响 paged KV 的地址访问模式和 page 数量

- `backend`
  - `cuda` 和 `tensor` 两条路径内部 tile 组织不同
  - 因此对 shared memory 和寄存器的使用方式也不同

### 为什么原始 FlashInfer 里会有 split-kv，而这里没有

原始 FlashInfer 在长上下文场景里可以使用更复杂的 planner / split-kv：

- 把一条请求的 KV 历史拆成多个 chunk
- 分多次或多工作单元计算
- 最后 merge 中间结果

这样做的目的之一，就是在长 `kv_len` 场景下改善调度和吞吐。

而当前 `minimal-decode` 的目标是：

- 保留最小可读的 decode 内核调用链
- 保持 tensor-core / non-tensor-core 两条路径可切换
- 不引入完整 planner、workspace offset 和 split-kv merge 逻辑

所以这个最小测试负载更适合：

- 看清 decode kernel 的最小工作方式
- 观察不同 `kv_len`、`page_size`、`backend` 下的数值和运行行为

但它不适合：

- 代表原始 FlashInfer 在超长上下文下的完整调度策略
- 评估 split-kv 优化带来的收益
