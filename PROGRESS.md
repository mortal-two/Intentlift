# 项目进度

最近更新于 2026-12-25。本文件汇总 Intentlift、lift-bench 和 CompilerInfra-lift 各领域的最新状态。每次在对应章节更新范围、最新验证结果和待解决事项，保留其他领域仍有效的结论。

## 项目结构

- Intentlift 以 CUDA 为唯一前端，输出 IntentDSL 源码。输入合同、运行时执行与数值判定均内置，普通编译和 Agent 候选验收可以在未安装或检出 lift-bench 的环境完成。项目边界和运行规则见 [AGENTS.md](AGENTS.md)。
- lift-bench 从外部调用 Intentlift 公开命令，提供用例目录、批量回归和独立复验。CompilerInfra-lift 独立维护固定机制与结构参考。
- 固定 CUDA 前端在独立 worker 解析原始输入，校验源码归属并在同一解析中按声明 ID 绑定定义。Agent 可通过 `frontend_ast.json` 扩充声明类别、成员引用收集、原文保留和 Clang 警告重试规则。用 8 个 NVIDIA 归约原始合同核对，隔离候选只更新这份规则后，转换 worker 均能取得对应的 `CXXConversionDecl` 函数体。生成循环和区间选择表达式的实现已移入可修改的编译扩展，视图维度语法仍由编译和独立验证共用。
- 完整运行自动清理编译、验证和候选产物。经过验证的 DSL 返回调用者，显式指定输出路径时可保留。
- 已新增可安装的 `intentlift-nvcc` 兼容入口。它默认把未登记的 CUDA 命令转发给真实 nvcc，检测到 `--intentlift-contract` 或源文件旁的 `.intent.json` sidecar 后进入 Intentlift。当前后端只能返回 IntentDSL 时，调用方要求 `.o`、`.so` 或其他二进制产物会得到 `backend_artifact_unavailable`，不会伪造产物或静默回退。真实后端产物适配仍待完成。
- 已新增 `intentlift.artifacts` 和 `intentlift.runtime`。wrapper 可以生成 `intentlift-artifact-1` 运行时清单，Python host 可通过 `CudaCompatibilityRuntime` 加载 IntentDSL 并交给已安装的 Intent runtime 执行。当前没有安装目标后端时返回 `runtime_backend_unavailable`，不会用 Python 模拟设备执行。C++/Python Extension 的二进制加载桥接和目标硬件驱动仍待接入。

## CUDA 输入库

### 通用输入摄取

合同与摄取入口同时传递 C++ 标准和宏定义给 Clang、nvcc 与 Bench。正式编译前端对 Clang 单独失败的源码会先用 nvcc 验证，只有 nvcc 成功时才转成 `capability_missing` 交给 Agent，工具链故障和双端失败继续停止。

新增 `intentlift ingest` 和 `intentlift batch-ingest`。输入登记不再要求预先提供固定 ABI、数据类型、秩、静态形状或算子名称。单文件摄取保留原始源码 SHA-256、Clang 发现的全部 CUDA 入口、模板实例参数和参数类型。Clang 因缺失头文件或暂不支持的 CUDA 语法无法完成 AST 时，摄取仍保留源码指纹、保守词法入口和原始诊断，并明确标记 `analysis_complete=false`。批量摄取递归索引 `.cu`、`.cuh`、`.cpp`、`.cc`、`.cxx`、`.h`、`.hpp`、`.inc` 和 `.inl`，可输出单一 JSON 清单。该入口扩大可登记范围，不把缺少独立验证条件的源码伪造成 DSL 通过。已用真实 Bench 目录 208 个 CUDA 文件验证，208/208 成功登记，其中 146 个完成 Clang 分析，62 个保留词法入口和源码诊断等待完整分析。

| 数据集 | 当前规模与最新验证结果 |
| --- | --- |
| 原始数据集及启动变体 | Bench 绑定 51 个 CUDA 快照，51 个通过、0 个未通过。3 个 FP16 Softmax 启动变体均有两套验证各 40/40 的通过记录。 |
| 公开 CUDA 源码 | 固定收录 NVIDIA CUDA Samples、HeCBench、GPUPrefixSums、TileLang 和 FasterTransformer。索引识别 8,012 个定义位置、7,913 段不同定义文本，包含模板、库内部入口、生成源码和测试。 |
| 公开 CUDA 可运行输入 | 160 份纳入判定的固定 ABI 输入。线程迁移、CUB 块级扫描、Marching MinMax 分别完成双验 4/4、5/5、1/1。另有 1 份输入源码因 `__ballot_sync` 掩码违反 CUDA 执行约束，单独归入输入源码错误区，不计入通过或未通过。Marching MinMax 首次内置通过由 Agent 扩充编译能力，Bench 同步有序标量转换后完成双验。 |

lift-bench 随包提供 `core` 37 个、`types` 14 个、`public` 101 个、`atomics` 2 个和 `darknet` 45 个输入，共 199 份 CUDA 合同，使用同一公开入口。此前登记的 60 份 BabelStream、RAJAPerf Stream、FP64 BabelStream、物理函数、科学计算、设备通信、工具链演示和通用模板用例已从 Bench 清理。公开输入的上游版本和许可证随 Bench 发布。覆盖度按原始 CUDA 写法验证。转译按可观察行为与数值合同验收，编译器可将 CUDA 专有实现改写成等价的既有 IntentDSL 操作组合。

## 编译器能力

| 领域 | 已验证范围与最新代表结果 |
| --- | --- |
| 原子效果 | 按三层写冲突契约处理。无冲突写使用普通写回或 `scatter_unique`，不要求逐次旧值的多对一合并使用 `reduce_by_key` 或正式 `scatter_reduce`，需要旧值、CAS 状态、抢票、claim 或内存序时才使用 `I.atomic.*` RMW/CAS。Lift 只生成逻辑索引形式，`*_at`、`tile_atomic_*` 和物理 atomic scope 仍是后端 lowering。`atomic_add`、`atomic_rmw` 和 `atomic_update` 兼容写法不再作为普通归约的默认表达，只有显式并发协调语义可观察时才允许生成。当前 Intent 的通用 `scatter_reduce` Python surface 仍需单独完成前后端接入，不能把现有硬件原子路径冒充为它。 |
| 逐元素计算与访存 | FP32 静态一维和二维视图覆盖四则运算、常量、条件选择、min/max、exp、exp2、log、rsqrt 及常见组合。Agent 新增 `sinf → I.sin`、`cosf → I.cos`、`log2f → I.log2` 通用映射。正弦、余弦在 CUDA 和原生 CPU 两种 DSL 路径上各通过 6/6，复跑均未触发 Agent。带边界保护的单块和多块加法已通过。NVIDIA 向量加法代表样例通过 5/5。 |
| 类型与混合精度 | FP16、BF16 同类型加法和乘法各通过 6/6。i32、i64 加法各通过 5/5，FP32 向零截断到 i32 通过 6/6，i8、u8 转置各通过 4/4，i8、u8 扩位至 i32 的乘法各通过 5/5。FP16 矩阵乘法和 GEMV 保留 FP32 累加与输出，各通过 6/6。 |
| 访存与归约 | NVIDIA 二维全局拷贝的 32×48 用例触发 Agent 扩充并通过 5/5，64×64 用例直接复用同一版编译器通过 5/5。规则核对读写索引一致性和完整写入覆盖。FP32 共享内存转置覆盖 32×48 和 64×64，各通过 5/5，64×64 共享内存拷贝通过 5/5。另已验证 GEMV、有序点积、行求和和行最大值。Top-K 的整段模板已撤除。当前通过带类型的向量拆分、归约和分支依赖生成配对写回，正式版本内置及外部各通过 6/6。 |
| 归一化与卷积 | FP32 RMSNorm 撤除整段模板后，由通用转换按每条 CUDA 语句保留有序私有累加与 256 位打包读写，正式版本内置及外部各通过 5/5。FP16 卷积撤除整段模板后，按异步组、条件填零和块同步证明共享读取来源，再逐语句转换 FP32 累加。Agent 候选和合入版复验均各通过 6/6。 |
| FlashAttention | 撤除整算子模板后，通用转换按字节追踪暂存与向量转换，从 CUDA 语句导出点积和归约，并核对完整启动域的写回。Agent 候选和合入版的内置检验及 Bench 复验均各通过 6/6。 |

带因果遮罩的两 tile 注意力和两段 K tile 的 BF16 混合精度 GEMM 已在正式版本双验通过。带尾部的三分区跨块原地排他扫描通过对逻辑分区、不同状态发布顺序及实际成员地址的验证，生成保留三个 InOut 的有序 DSL。其他缺口包括更多卷积调度、大范围动态维度、更一般的访存和更多低精度运算。FP64 目标视图与 I16 目标视图已从当前机器学习输入合同移除。FP16 `core/softmax` 的扩展按完整启动域逐块核对全局读写地址和活动写入线程，经内置检验 40/40、Bench 独立复验 40/40 后由正式编译器接纳。同一扩展复跑时，两套检验均再次通过 40/40，未调用 Agent。

## 内置检验与 Bench 回归

- Bench 当前登记 199 个 CUDA 合同，使用 `--case`、`--suite`、`--all` 或 `--contract` 通过 Intentlift 公开入口运行。此次清理只调整目录范围和资源索引，没有把旧的 259 例历史统计改写成新的全量通过结论。后续回归应以当前 199 个合同为准，Intentlift 独立负责原始 CUDA、生成 DSL、参考和数值判定。
- 累计 257 例通过、1 例未通过、0 例待测、1 例输入源码错误。第三批 15 例中 14 例通过。七例待测重跑中六例各通过 4/4，backward_scale 由 Agent 扩充后通过。2026-12-24 重测 `darknet/upsample` 时，执行器已允许带标量 ABI 的原子 DSL。Agent 调用 1 个会话、18 次工具/API 调用，未生成候选语法错误。最终诊断为正式 IntentDSL 缺少经过验证的 FP32 原子 RMW 或 CAS 组合，以及多 InOut 写回表示，候选未发布，DSL 数值验证未执行。
- 显式 NPZ 合同支持按值输入、符号形状、正元素步长、非负偏移及 InOut 保护掩码。每组条件绑定实参，检查同名维度、可用的 CUDA 参数槽宽和视图间隙。负步长、共享底层存储和可能重叠的布局尚未支持。已验证过无 Bench 安装的独立 wheel 和公开 `validate` 入口。
- 有序执行器接入整数整除与余数、显式 index 转换、受保护 gather 和 InOut 单条条件写入、整轴切片、行初始化与归约、fold、符号多维视图、浮点近似及 FTZ 参数、CPU BF16。用现有 CUDA 合同分别验证行求和和 fold 各 5/5、动态三维行写回 4/4、掩码读写 4/4、fdiv 5/5、FP16 行转换与归约 6/6、BF16 加法 6/6。CUDA 与 CPU 各通过 35/35 组。补充检查 gather 无效分支、条件写入未命中和 FTZ 正负零。近似请求走高精度参考实现。
- 执行器和正式 IntentDSL 的有序公开语义逐项对齐。数学调用、条件、切片、gather、归约和整数表达式均已覆盖。扩展层统一接纳 CUDA 对 `size_t`、`unsigned long`、`unsigned long long`、`uint64_t` 的等价 64 位无符号索引拼写，避免同一类索引在声明、算术、转换和循环更新中被不同组件分别拒绝。该改动是通用类型归一化，不包含 Kernel 专用路径。
- 类型端到端连接补齐。Intentlift 验证链新增正式 DSL `f8e4m3fn` 字节存储视图，使用精确的 uint8 编码传输和比较，有序执行器可生成对应的 `uint8_t` 视图代码。FP8 保留为神经网络低精度存储视图，算术转换需要 DSL 另行定义后才会启用。布尔 Mask、动态形状和运行时步长继续保留。
- 索引原子执行器允许带值标量 ABI 的合法 DSL。标量参数按其 ABI 类型生成，原子目标指针继续要求密集、零偏移布局，避免把标量参数误报为稀疏原子视图。该调整覆盖现有 i32 原子语义，不增加 FP32 原子语义。
- 目录外 ABI 专项不计入 Bench。动态逐元素地址优先按符号多项式与整数区间分析，检查线程映射、守卫覆盖、整数溢出和实际步长。当前支持固定启动、有界非负 i32、正步长一维 FP32 视图。超出该范围仍可尝试预算内的完整枚举。Darknet `scal_kernel` 的大范围合同首次通过调用 Agent。正式扩展复跑该例和 NVIDIA `vectorAdd`，长度 1、37、259、512、1,000,000，前者步长范围 1–2048。两例 DSL 的 CUDA 和 CPU 路径各 5/5，均未调用 Agent。二维视图 `vectorAdd` 回退复核 CUDA 4/4，未调用 Agent。编译层拒绝可能溢出、启动覆盖不足、步长不符的合同，但最终错误摘要仍可能显示后续组件的类型诊断。
- 当前使用 dtype 默认容差、参考 RMS 缩放和可选双参考误差判定。整数、布尔、明确的精确合同和内存边界做硬检查。移除旧的算子舍入预算。FlashAttention 单 tile 在本轮通过 6/6，因果两 tile 通过 5/5。
- 保留神经网络需要的布尔 Mask、FP8 存储、`I.pow`、`I.isnan`、`I.isfinite` 和原子更新语义。FP64 与 I16 通用视图属于范围外输入，不再纳入 Intentlift 的目标能力或回归结论。两份已有 CUDA 原子合同已登记为 `atomics/update_counts` 和 `atomics/update_counts_and_read`，分别检查同址竞争的最终状态与不同地址的旧值写回。首次通过各调用 Agent 一次。经 Bench 公开入口复跑，Lift 的 DSL CUDA 和原生 CPU 路径对两份合同各通过 4/4，未调用 Agent。原有 IntentDSL Triton 和 cuTile 复验也各通过 4/4。同址竞争下的旧值另在专项复验中按地址比较多重集合，4/4 通过。原 NVIDIA 单参与者综合样例经 Bench 复跑 5/5，未调用 Agent。Binary Scan 按已确认的 CUDA 同步掩码错误单独记录。
- 固定 Registry 已加入可选组件分派。前置同类型转换遇到自身不支持的调用或算式时记录 `not_applicable`，继续尝试已有数学和逐元素组件，不再提前终止。`core/vector_sin`、`core/vector_exp`、`core/vector_clamp`、`core/vector_relu`、`core/vector_neg`、`core/vector_axpy`、块扫描和转置代表用例按新路线通过，均未调用 Agent。范围外的非机器学习 Bench 用例已从当前目录移除。

## Agent 接入与自动扩充

- 2026-12-25 DSL/Lift 边界收敛：公开 IntentDSL 只保留逻辑语义原语，`*_at` 仅作为后端 lowering 的内部形式。正式 DSL 的 Python 前端在普通、有序和效果语句三个入口拒绝作者源码中的后端地址调用。公开 `I.atomic_add` 现在包含 i32 与 f32 合同，f32 目标必须是 `InOut[f32]`，键仍为 i32 行，返回更新前的 f32 值。`atomic_exchange`、`atomic_cas`、`atomic_rmw` 和 `atomic_update` 仍为 i32。Intentlift 独立执行器已按同一合同加入 CUDA `atomicAdd(float*, float)` 与 CPU CAS fallback。CUDA 线性地址仍可在扩展内部用于边界和别名证明，不能生成公开 `*_at` 调用。Python 静态检查完成，真实后端 GPU 验收仍待环境可用后进行，未将静态检查记为 Kernel 通过。
- 2026-12-25 原子语义与 Agent 清理边界复核：正式 DSL 文档和当前前端按三层写冲突契约处理。当前 Python 作者入口实际使用 `scatter_unique`、`reduce_by_key` 和原子便利形式。无旧值用途的多对一贡献不得继续默认走原子更新，正式 `scatter_reduce` 的完整 Python、KIR、后端和运行时接入仍是独立缺口。需要旧值、ticket、claim、CAS 状态或内存序的场景才保留 `I.atomic.*` 语义。新增规则要求 Agent 只能在核对注册、导入、阶段、表示、输出合同和目标范围作用后清理未引用组件或合并重复组件。宿主在删除前执行候选树引用检查，仍被其他扩展或声明引用的文件会被拒绝，随后仍必须经过正常编译与验证。硬件原子、`*_at` 和物理 scope 不进入公开 DSL 或 Lift 输出。

- 2026-12-25 目标重测连续独立 Agent 会话均能进入混合效果组件，但反复生成 `IndentationError: expected an indented block after for`，候选未发布，0/0 条件进入数值验证。相同错误无新的下一步证据，按无进展条件停止当前轮。

- 2026-12-25 `darknet/upsample` 重测在 Agent 已完成 13 次工具调用后遇到 Responses API HTTP 429，14 次 API 请求，按规则停止。多效果 DSL 方向硬门槛已保留，候选未发布，未进入数值验证。

- 2026-12-24 使用默认 `gpt-6.1-sol` 重测 `darknet/upsample`，API 正常，Agent 1 个会话、27 次工具调用。标量 ABI 硬门槛已生效并越过 `I.index` 问题，候选仍在通用效果发射阶段产生 DSL direction mismatch，未发布，0/0 条件进入数值验证。

- 2026-12-24 修复 Responses strict schema 后，批量入口使用 `--model gpt-6.2-sol` 已成功进入 Agent，工具调用 20 次。当前候选错误是使用不存在的 `I.index` 标量注解，正式 DSL 的 size_t ABI 必须使用 `I.u64`，已将该规则提升到 Agent 最高优先级。

- 2026-12-24 使用显式 `--model gpt-6.2-sol` 通过 Intentlift 正常入口重试 `darknet/upsample`，Responses API 仍在首次请求返回 HTTP 400 `BadRequestError`，0 次工具调用，未进入编译扩展修改或 DSL 验证。该结果说明问题不由 6.1-sol 单独造成，仍需核对当前 Responses 网关的模型名或请求 schema。

- 2026-12-24 `darknet/upsample` 重测首次 Agent API 请求返回 HTTP 400 `BadRequestError`，0 次工具调用，按规则停止。输入诊断已确认 `size_t` 的 canonical type 为 `unsigned long`，`atomicAdd` 签名为 `float (float*, float)`。本轮未生成候选，未进入 DSL 验证。

- 2026-12-24 `darknet/upsample` 重测 API 正常，执行器已接入条件分支、InOut 复合写回和多维 `atomic_rmw_at` 混合语句。Agent 1 个会话、24 次工具调用，在修改通用扩展时因 `edit text must identify one occurrence` 失败，候选未发布，0/0 条条件进入数值验证。

- 2026-12-24 `darknet/upsample` 再测 API 正常，自动流程运行 2 个独立 Agent 会话。第 1 个无进展停止，第 2 个候选进入混合 FP32 效果组件后在内置执行器停于 `unsupported indexed atomic statement`，候选未发布，0/0 条件进入数值验证。正式多维 `atomic_rmw_at` 已接入 KIR 与后端入口，仍需统一候选效果语句和执行器结构。

- 2026-12-24 `darknet/upsample` 重测 API 正常，Agent 1 个会话、23 次工具调用。候选已进入 `atomic_rmw_at` 路径，但 DSL 发射器把可写 CUDA 视图生成了错误的 effect direction，内置验证在准备阶段拒绝。已补充多效果方向保持规则，候选未发布，0/0 条件进入数值验证。

- 2026-12-24 `darknet/upsample` 再测 API 正常，Agent 1 个会话、25 次 API/工具调用。Agent 已完成通用前端路由、任意静态 owner 秩、并列行域和 `size_t → I.u64` 诊断修正，最终停止于正式 DSL 仍无法组合多维 InOut 视图上的 FP32 原子 RMW 与普通写回。候选未发布，0/0 条条件进入数值验证。

- 2026-12-24 `darknet/upsample` 再次重测 API 正常，Agent 1 个会话、25 次工具调用。通用条件原子扩展已越过 owner 秩和多行域限制，随后在 `intentdsl.prepare` 停于候选使用非正式标量注解（合同 `size_t` 应发射为正式 `I.u64`）。验证器保持拒绝，不放行不存在的 DSL 类型，已将 ABI 映射规则补入知识库。

- 2026-12-24 `darknet/upsample` 重测 API 正常，Agent 1 个会话、23 次工具调用。候选通用融合扩展越过多并列行域限制后，内置执行器暴露二维 owner 限制。已把连续静态 owner 从 rank-2 扩展到任意 rank，按完整线性元素数执行，等待下一次真实重测。

- 2026-12-24 扩展内置原子执行器的通用行域组合能力。多个共享 rank-two owner 的并列 `I.parallel` 行域现在按 DSL 语句顺序合并到同一成员执行循环，避免双效果扩展因拆分写回循环直接停在单行域限制。重复原子覆盖、目标范围和未证明地址仍保持拒绝。

- 2026-12-24 `darknet/upsample` 重测 API 正常，Agent 1 个会话、26 次工具调用。候选尝试接入通用双效果扩展，但在内置执行器准备阶段返回 `atomics require one parallel row domain`，候选已清理未发布，0 条条件进入数值验证。当前缺口从 CUDA 前端捕获推进到多效果 DSL 执行域表示，仍未通过。

- 2026-12-24 前端扩展规则和诊断已通用化。新增 `knowledge/effects.md`，要求先从 CUDA AST 提取普通写回、InOut 更新、原子 RMW、条件写回和同步效果，再交给可组合组件处理。`cuda.py` 在多可观察视图触发单输出 pointwise 失败时附带效果集合、目标视图和下一步路由诊断，帮助 Agent 修改通用效果扩展。该改动没有加入 Kernel 名称、固定形状或专用 DSL 模板，尚未把 `darknet/upsample` 记为通过。


- 2026-12-24 候选尝试过将 FP32 原子 RMW 和 CAS 接入 DSL 与独立执行器。经边界复核，正式公开合同只纳入通用的 f32 `I.atomic_add`，没有把后端 `*_at` 或未完成语义证明的 FP32 CAS/RMW 形式公开。`darknet/upsample` 的相关 Agent 会话未形成可发布的通用扩展，候选未发布，当前仍未通过数值验证。后续验收必须使用正式 f32 `I.atomic_add` 合同。


- Agent 的验证反馈读取判定摘要与首批失败输出，按条件、类型、ABI 槽位、对应阈值及两侧误差定位修复。独立运行的临时 API 故障由 Intentlift 负责重试，Bench 批次请求首次 API 故障即返回，并将随后未运行的任务记录为未通过。

- 大文件的 Agent 源码上下文支持按位置分页。编译路径诊断保留首尾组件。启动 Agent 前，若尚未验证原 CUDA，则按原合同执行检查。Match1 通过该检查并正常触发 Agent。Binary Scan 的原始执行故障保留在 `cuda.execute`，不进入修复会话。

- Intentlift 运行入口处理自动重测。候选基线变化、临时 API 故障或会话结束后仍有可修复诊断时，清理失败会话，立即在 `stderr` 输出失败原因和等待时间，30 秒后以当时的正式扩展重新编译和内置检验。直接通过即交付，仍有可修复失败时才启动独立 Agent 会话，最多三次。真实 ReLU 梯度并发复测中，正式扩展由一份候选更新，其余两次运行在基线冲突后直接复用已发布扩展，三个运行各通过内置与 Bench 6/6。在隔离副本中用同一真实合同验证 API 不可达时立即输出两次重试通知，两次均等待至少 30 秒，第三次失败后返回最终 JSON，临时候选全部清理。缺少凭据时直接返回配置诊断。真实 NVIDIA 向量加法经原有 Bench 入口双验各 5/5，未调用 Agent。
- 2026-12-15 最新专项中，32×48 对角转置的 Agent 扩充允许先声明局部索引，再执行有证据的分支赋值，读取时检查是否已初始化。64×64 对角转置复用该扩充直接通过。FasterTransformer 原地 Sigmoid 的扩充按逐项地址、写入归属及成对通道依赖建模，Bias–Tanh 复用这条路径后补充只读缓存加载和半精度成员运算。半精度路径提前接管时暴露了 ReLU 梯度常量声明中的属性节点问题，Agent 核对 AST 后将属性和实际初始化表达式分开，复测通过。正式编译扩展的改动由项目 Agent 完成。
- Agent 可以按当前能力缺口增减编译扩展。`propose_changes` 支持在同组删除文件、替换实现并同步更新引用，经正常重新编译和内置检验后发布候选。用真实三层 Haar 合同在隔离编译器上验证了删除旧模块、提交等价实现和更新引用的共同变更，内置检验通过 5/5。
- 2026-12-15 复核实际能力扩充。`simpleTemplates` 的诊断给出不受支持的 `SharedMemory<float>` 局部类型，`cuda_ast` 提供已绑定的 `getPointer()` 函数体及共享内存声明，Agent 循该声明扩充转换。32×48 转置的 Agent 修改把已有静态共享内存分析接回正常管线，64×64 拷贝在修复前编译失败，随后使用同一扩充直接双验通过。
- Haar 最初生成两个并列的顶层并行循环，在有序执行域准备阶段停止。两套验证器现在返回 `ordered_parallel_owner`，提供循环行号及可用的大小为 1 的输出维度。Intentlift 将这一类生成结果交给 Agent 修复。真实复跑先获得该诊断，随后获得部分写回的语句诊断，最终通过单个外层执行域保留未写入的 InOut 成员并完成双验。
- 2026-12-11 整理 Agent 实际接收的主知识库、专项材料、工具说明和停止反馈。主知识库明确会话材料、读写权限、工具参数、诊断字段和按状态采取的动作，重复的访存证明与 FP16 转换要求归入对应专项文件。现有约束语义保留。已核对宿主与 MCP broker 的可执行结构，变更只涉及说明字符串。用真实 NVIDIA 归约合同检查知识读取、工具说明、前端规则查看和 AST 分页，`nvidia_reduce0_117` 从正常入口通过内置和 Bench 各 5/5，未调用 Agent。
- Responses API 是默认入口，默认模型为 `gpt-6.1-sol`，可用 `--model` 或 `OPENAI_MODEL` 覆盖。Responses API、Chat Completions、MiniSWE 和 Codex CLI 均曾完成真实能力扩充及 5/5 组验证。外部 MCP 已通过实际客户端工具调用、真实编译和验证。Claude Code 和 Gemini CLI 已验证官方客户端的参数与 MCP 连接，认证后的模型修复尚待实测。
- Agent 的 `cuda_ast` 工具对当前输入分页返回真实节点、直接实参与声明绑定，按候选的 CUDA 兼容声明重新解析。已用真实辅助函数调用检验入口和函数定义的索引一致性。Responses 调用网关失败时记录 HTTP 状态，Agent 会话重试由 Intentlift 的运行入口决定。
- Agent 可通过 Clang 的实际依赖清单分页核对当前 CUDA 头文件，并按匹配文本修改候选扩展。失败诊断保留注册组件和显式回退链。主动报告无进展时先复核同一会话内的可验证下一步。已用真实 FlashAttention、BF16 GEMM 以及跨块扫描分别核对依赖工具与停止诊断。同一次 Clang AST 还保留源文件内联 asm 的原文及原有操作数绑定，已用跨块扫描中的 warp lane 查询核对。
- `compile` 对大产物返回预览，`read_generated` 可按本会话的编译编号和诊断位置读取局部 DSL。已用真实 17×257 LayerNorm 的 3,094 行产物核对读取范围。无法证明的生成下标保留视图、表达式和位置，并进入 Agent 修复。Bench 摘要保留 Agent 的调用状态、后端及停止证据，测试记录逐例记录首次通过和合入后复跑的调用状态。
- 正常入口在报告能力缺失、生成错误或验证不通过等可修复问题时调用 Agent。候选只修改编译扩展，实际变更提交后由宿主自动重新编译并内置检验。无 Bench 环境实跑 `nvidia_copysharedmem_64x64`，默认 Responses Agent 通过 5/5 组后原子接受候选。已通过真实并发验证确认基线过期的候选会被拒绝。
- 扩展返回未知错误类别时，编译 worker 以 `extension_invalid` 交回 Agent，并保留原始类别与阶段诊断。固定前端的错误仍单独分类。已检查将 Clang `CXXConstructExpr` 误填为错误类别时的返回字段。
- 固定前端在原 CUDA 经 nvcc 编译成功后，将匹配 CUDA SDK 候选诊断的 Clang 内建重载缺口交给 Agent。已验收的 `__ldcs` 指针读取和 `__stcs` 写回兼容声明覆盖 6 个 LayerNorm。新转换从 CUDA AST 建立累加和归约的数据流，逐启动域校验三个输出的写回。宽度 257 的 LayerNorm 与在线 Softmax 通过共享的平衡区间选择降低 DSL 嵌套深度。
- 编译失败在 `details` 中附上扩展检查位置、实际组件调用和同次 CUDA 解析保留的声明证据。隔离复现真实 ReLU 梯度的历史失败，诊断定位到第 20 行的 `const int VectorSize`，列出 `IntegerLiteral(8)` 与 `CUDAConstantAttr`。两次解析的 Clang ID 不同，经声明证据归一化后得到相同的无进展比较结果。另用真实 Sigmoid 的局部 `index` 声明核对声明位置和多个引用位置。默认 API Agent 从正常流程接到 ReLU 失败后完成隔离修复，内置与 Bench 各通过 6/6。
- `compiler_route` 记录已接入的编译组件实际返回、因适用条件退让或失败的情况。Intentlift 与 Bench 摘要保留组件、原因和编译扩展摘要。API Agent 隔离修复后，用同一份候选复跑 ReLU 梯度 512、33 和 FP16 Sigmoid，均复用半精度成员转换。内置检验与 Bench 各通过 17/17，复跑均未调用 Agent。
- CUDA 调用读取已解析的声明和直接实参。所需的限定名或模板源码拼写缺失时，诊断保留调用引用类型、声明和宏展开状态。已用真实 Softmax AST 核对 `__int_as_float` 的整数位模式、重载取负和两个 `AllReduce` 模板实例。候选目录内的缺失文件通过文件未找到诊断返回，目录越界检查继续生效。
- 候选检查通过 AST 识别对入口名、路径或摘要的直接比较和分派，并在拒绝时返回候选文件及行号。两条同名为 `copy` 的 CUDA 用例均已在正常流程通过。整算子模板仍需审查捕获结果保留的源码语义和发射过程。数值达标的模板产物仍判为未通过。

## CompilerInfra-lift 独立参考

- 独立 CLI 的 `bench-list` 读取外部 Bench 目录，`bench-describe`、`run` 和 `validate` 统一传入 `--contract`。12 月 7 日通过此入口用真实 `vector_add` 编译验证通过 5/5。冻结构建恢复和临时虚拟环境安装仍有真实加法 CUDA 与乘法 CPU 的 5/5 验证记录。CompilerInfra-lift 与 lift-bench 的统一合同入口已各自推送到远端主分支。
- 阶段数值语义与工具来源进入签名记录。参考产品发布 FP32、源表达式树顺序和无显式 fast-math 请求。回执绑定源码、Clang、Bench 源码包、执行后端和所用工具。验证回执进一步绑定实际参与验证的候选，已实测拒绝篡改的构建记录、同内容的另一候选、不同 Clang 和错误 Bench 样例，原候选经真实加法验证后成功接受。签名密钥的并发首次初始化检查为 24/24。
