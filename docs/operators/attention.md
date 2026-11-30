# Attention 接口与实现范围

本页介绍 single/batch CANN、独立 CATLASS FA、arch22 SFA 和 Index Region Score 的调用方式及支持范围。

## 公共接口

| 路线 | 入口 | 实现与边界 |
| --- | --- | --- |
| single prefill/decode | `single_prefill_with_kv_cache`、`single_decode_with_kv_cache` | CANN FIA；FP16/BF16，NHD/HND、GQA 等以公共校验和 runner 为准 |
| batch paged/ragged prefill | 对应 BatchPrefill wrapper 的 plan/run | 真实 Tensor 路径为 CANN；组合逐请求 gather/FIA/拼接，不等于完整 fused scheduler |
| batch paged decode | BatchDecode wrapper 的 plan/run | CANN 路径，计划与 workspace 由 wrapper 持有；名字带 CUDAGraph 不扩大图能力 |
| 独立 dense CATLASS | `single_prefill_with_kv_cache_catlass` | Ascend910B/Ascend910C/Ascend950、本仓 AOT，允许声明范围内的缺包 JIT |
| MLA sparse | `sparse_flash_attention` | Ascend910B/Ascend910C 共用 arch22、本仓 AOT-only；没有同 op 的 CANN/Triton 生产实现 |
| 分组 QKV 重排 | `permute_qkv(q, k, v, split_size)` | Ascend910B/Ascend910C，arch22 向量核 AOT |
| Region 打分与选择 | `index_region_score` | Ascend950，Ascend C/CATLASS，支持连续或分页 Key |

普通 single 的 auto 会读取全局默认，普通 batch Tensor 的非 reference plan 分支固定请求 cann；它们不是任意后端的统一占位接口。完整规则见 [后端路由](../concepts/backend-routing.md)。

## CATLASS dense prefill

Q 为 `[S,H,128]`，K/V 为 `[T,H,128]`，隐含 batch=1；S/T 是 128..512 的 128 倍数，H 为 1..8。Q/K/V/out 为相同 FP16 或相同 BF16，连续物理 ND、逻辑 NHD。只支持非 causal、无 mask，不接收运行期长度 Tensor。

```python
output = flashinfer.single_prefill_with_kv_cache_catlass(q, k, v, backend="ascendc")
```

该入口与普通 `attention.single_prefill` 是不同逻辑 op，不会仅因数学相似就自动混选 CANN。实验 Triton FA 需要独立 registry 作用域；默认生产集合不因此变化。

## arch22 PermuteQkv

`flashinfer.permute_qkv(q, k, v, split_size)` 接收 `q[S,B,Nq,D]` 和 `k/v[S,B,Nkv,D]`。`split_size` 表示组数。每组顺序存放该组的 Q、K、V 头，返回一个连续的 `[Nq+2*Nkv,S,B,D]` 张量。例如 `Nq=4, Nkv=2, split_size=2` 时，输出头顺序为 `Q0,Q1,K0,V0,Q2,Q3,K1,V1`。

三个输入取相同的 FP16 或 BF16 类型，维度均为正数，存储为连续 ND。四维 NPU 张量可用 `torch_npu.npu_format_cast(t, 2)` 准备。`Nq` 须能被 `Nkv` 整除，`Nkv` 须能被 `split_size` 整除。arch22 还要求 `D` 为 16 的倍数，`Nq <= 4095`，输出最多 `2**31-1` 个元素。`S*B` 为偶数时至少两行 Q 需要放入 180 KiB 的 UB，为奇数时至少一行，每行占 `2*Nq*D` 字节。

`flashinfer.unpermute_qkv(x, n_k)` 接收连续的 `[split,S,B,heads_per_split,D]`。每个分组内依次存放 Q、K、V。`n_k` 是所有分组合计的 KV 头数，须能被 `split` 整除。返回的 Q、K、V 形状依次为 `[S,B,Nq,D]`、`[S,B,n_k,D]`、`[S,B,n_k,D]`，其中 `Nq = split * heads_per_split - 2*n_k`。FP16 和 BF16 均要求 D 按 16 对齐，一行完整的 Q/K/V 应能放入 180 KiB UB。

## arch22 SparseFlashAttention

公共入口为 `flashinfer.sparse_flash_attention` 和 `flashinfer.attention.sparse_flash_attention`。它返回 `(attention_out, softmax_max, softmax_sum)`，不是单个 Tensor。

- 计算为 MLA absorb：D=512、KV head=1，Q head 为 1..64 或 128；FP16/BF16。
- query 支持 BSND/TND，KV 支持 BSND/TND/PA_BSND；TND 需要对应前缀长度，分页 KV 需要页表和有效长度。
- 可选 query/key RoPE 成对提供，Dr=64；稀疏块大小为 1..128 的二次幂。
- sparse_mode 仅 0 或 3，分别为 full 与 bottom-right causal；attention_mode 固定 2，pre_tokens/next_tokens 均要求 INT64_MAX，当前不提供额外窗口裁剪。
- 输入与用户 out 必须连续、物理 ND；四维 TorchNPU 默认分配可能带 NCHW 标签，调用方显式准备格式，框架不改写输入或替换用户 out。
- 默认后两个 FP32 输出形状为 `(0,)`；启用 return_softmax_lse 后，BSND 辅助形状为 `[B,1,Sq,H]`，TND 为 `[1,Tq,H]`。

布局只接受 BSND/BSND、TND/TND、BSND/PA_BSND、TND/PA_BSND 四种 query/KV 配对。主要输入如下：

| 输入 | BSND | TND 或分页约定 |
| --- | --- | --- |
| query | `[B,Sq,H,512]` | TND 为 `[Tq,H,512]` |
| key/value | `[B,Sk,1,512]` | TND 为 `[Tkv,1,512]`；PA_BSND 为 `[blocks,block_size,1,512]` |
| sparse_indices | INT32 `[B,Sq,1,Ns]` | TND 为 `[Tq,1,Ns]`；索引是序列内 KV 稀疏块编号，尾部用 -1 填充 |
| actual_seq_lengths_query / kv | 可选 INT32 `[B]` 有效长度 | TND 为非递减前缀和，末项等于总 token；分页 KV 必须提供有效长度 |
| block_table | 不提供 | 分页使用 INT32 `[B,max_blocks]` 物理块号；block_size 为 16..1024 的 16 倍数，且能被 sparse_block_size 整除 |

`scale_value` 要求正有限数。调用前可用 `torch_npu.npu_format_cast(tensor, 2)` 显式准备 ND 存储，特别是四维输入、索引、RoPE 和用户 out；shape 连续本身不保证物理格式标签满足约定。

```python
attention_out, softmax_max, softmax_sum = flashinfer.sparse_flash_attention(
    query, key, value, sparse_indices, scale_value,
    query_rope=query_rope, key_rope=key_rope,
    sparse_mode=3, return_softmax_lse=True, backend="ascendc",
)
```

索引、长度与页表的值约束由公共 validate_values 校验；native ABI 的正尺寸约束保持不变，关闭辅助输出时由 runner 提供内部占位缓冲。当前图声明为 NOT_CAPTURABLE，不从 eager 或编译成功推导图支持。

A2/A3 使用相同公共接口与 runner，910B 包含各自的冻结原生产物；A3 真机数值未验证。

## Index Region Score

Ascend950 上通过 `flashinfer.index_region_score` 或 `flashinfer.attention.index_region_score` 调用。算子对每个 Query head 与 Key summary 做点积，对结果应用 ReLU，再用 `weights * head_scale` 加权并沿 head 维求和。每个 Query token 和 group 独立从可见 region 中选择 TopK。

| 输入 | 形状与类型 |
| --- | --- |
| `query` | `[T,G,H,D]`。`T` 为合并后的 Query token 数，`G` 为 1 或 4 的倍数，`H` 为 4～128 内的 4 的倍数，`D` 为 128 或 256 |
| `weights` | `[T,G,H]`，FP32、FP16 或 BF16 |
| `key_summary` | 连续 Key 为 `[R,1,D]`，分页 Key 为 `[P,S,1,D]`，其中 `P` 为物理页数，`S` 为每页 region 数（1～1024）。Key 与 Query 同为 FP16、BF16 或 FP8 E4M3FN，FP8 要求 `D=256` |
| `actual_kv_lengths` | 因果模式必传，INT32 `[N]`，每个请求的实际 KV **token** 数。全量模式省略 |
| `block_table` | 分页模式必传，INT32 `[N,C]`，每个请求的逻辑页到物理页映射，`C` 为每个请求的页表容量。连续模式省略 |
| `cu_seq_lens` | 分页模式必传，INT32 `[N+1]`。按请求排列的 Query token 数前缀和，首项为 0，末项为 `T`。连续因果模式可省略，此时按单请求处理 |

`cache_mode=0`（默认）使用连续 Key，`cache_mode=1` 使用分页 Key。连续模式的 `max_region_len=-1`（默认）取 Key 的 region 数 `R`，显式传值时范围为 `[0,R]`。分页模式需显式传入 `max_region_len`，范围为 `[0,C*S]`。两种模式的逻辑 region 上限均不得超过 16,777,216。

`mask_mode=0`（默认）计算全部逻辑 region。`mask_mode=3` 按因果位置计算完整可见的 region。`region_size` 是每个 region 的 token 数，默认为 8。对请求内从 0 开始编号的 Query，先用实际 KV 长度减去该请求的 Query 长度，再加上 Query 编号。该位置整除 `region_size`，并截断到 `[0,R_eff]`，得到可见 region 数。`head_scale` 默认为 1.0。

返回 `(score, selected_region_ids)`。`return_score=True`（默认）时，`score` 为 FP32 `[G,T,R_eff]`，其中 `R_eff` 为逻辑 region 上限，只有可见范围内的值有定义。`return_score=False` 时，`score` 是形状为 `(0,)` 的 FP32 张量。`selected_region_ids` 始终为 INT32 `[G,T,top_k]`。`top_k` 默认为 512，支持 1～4096。`sort_mode` 固定为 0，选出分数最高的 region 后，按请求内的逻辑 region ID 升序返回，不足 `top_k` 的尾部用 `-1` 填充。

下面的示例先对连续 Key 打分并选择 8 个 region，再用相同 Query 和分页 Key 执行因果选择，Score 输出为空张量。

```python
import torch
import torch_npu
import flashinfer

device = torch.device("npu:0")
query = torch_npu.npu_format_cast(
    torch.randn((4, 1, 4, 256), dtype=torch.bfloat16, device=device), 2
)
weights = torch.ones((4, 1, 4), dtype=torch.float32, device=device)
key_summary = torch.randn((32, 1, 256), dtype=torch.bfloat16, device=device)
score, region_ids = flashinfer.index_region_score(
    query, weights, key_summary, top_k=8, backend="ascendc"
)

paged_key = key_summary.reshape(2, 16, 1, 256)
block_table = torch.tensor([[0, 1]], dtype=torch.int32, device=device)
cu_seq_lens = torch.tensor([0, 4], dtype=torch.int32, device=device)
actual_kv_lengths = torch.tensor([256], dtype=torch.int32, device=device)
empty_score, paged_region_ids = flashinfer.index_region_score(
    query, weights, paged_key,
    actual_kv_lengths=actual_kv_lengths,
    block_table=block_table,
    cu_seq_lens=cu_seq_lens,
    mask_mode=3, cache_mode=1, max_region_len=32,
    top_k=8, return_score=False, backend="ascendc",
)
```

接口约束见 [IRS 公共定义](../../flashinfer/operators/attention/index_region_score/operator.py) 和 [Ascend950 后端声明](../../flashinfer/ascendc/attention/index_region_score/implementation.py)。

## 支持与缺口

普通 CANN Attention 的登记范围主要是 Ascend950，个别兼容入口另有 Ascend910B/Ascend910C 声明；按 [逐项矩阵](../backends/overview.md) 核对，不按设备目录名外推。

混合 BatchAttention、量化 KV provider 和完整上游 MLA/sparse/POD wrapper 尚未形成默认 NPU 产品面。保留的 Host 合同不是可运行后端说明；接口与图扩展目标集中在 [规划](../roadmap.md)。

源码：[single 前端](../../flashinfer/_single_attention.py)、[batch 前端](../../flashinfer/attention/public_batch.py)、[CATLASS 声明](../../flashinfer/ascendc/attention/single_prefill_catlass/implementation.py)、[SFA 公共定义](../../flashinfer/operators/attention/sparse_flash_attention/operator.py)、[SFA 声明/runner](../../flashinfer/ascendc/attention/sparse_flash_attention/)。
