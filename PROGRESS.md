# 项目进度

最近更新于 2026-11-30。本文件汇总 Intentlift、lift-bench 和 CompilerInfra-lift 各领域的最新状态。每次在对应章节更新范围、最新验证结果和待解决事项，保留其他领域仍有效的结论。

## 项目结构

- Intentlift 以 CUDA 为唯一前端，输出 IntentDSL 源码。输入合同、运行时执行与数值判定均内置，普通编译和 Agent 候选验收可以在未安装或检出 lift-bench 的环境完成。项目边界和运行规则见 [AGENTS.md](AGENTS.md)。
- lift-bench 从外部调用 Intentlift 公开命令，提供用例目录、批量回归和独立复验。CompilerInfra-lift 独立维护固定机制与结构参考。
- 完整运行自动清理编译、验证和候选产物。经过验证的 DSL 返回调用者，显式指定输出路径时可保留。

## CUDA 输入库

| 数据集 | 当前规模与最新验证结果 |
| --- | --- |
| 原始数据集及类型特化 | Bench 绑定 48 个 CUDA 快照，在独立参考合同下有 45 个通过端到端验证。仍待通过的三个样例是原数据集的 FP16 Softmax、FP32 正弦和余弦。 |
| 公开 CUDA 源码 | 固定收录 BabelStream、CCCL、NVIDIA CUDA Samples、CUTLASS、FlashInfer、HeCBench 和 RAJAPerf。索引识别 8,012 个定义位置、7,913 段不同定义文本，包含模板、库内部入口、生成源码和测试。 |
| 公开 CUDA 可运行输入 | 来自四个项目的 29 个入口，共 77 份 FP32 固定 ABI 输入。覆盖 STREAM 逐元素与原地更新、向量加法、共享内存拷贝、转置、共享内存及 CUB 归约、线程与 warp Softmax。原始 CUDA 在 RTX 5090 D 上 77/77 编译并执行成功，385/385 组满足独立参考。近期完整 CUDA–IntentDSL 记录覆盖至少 7 个样例，无 Bench 环境下新增通过 NVIDIA 共享内存拷贝。 |

外部 Dataset 保存 CUDA 源码与输入元数据。lift-bench 登记并核对 `core` 37 个、`types` 11 个、`public` 77 个输入的源码及元数据摘要。全部 125 个输入合同已和 Intentlift 内置合同核对一致。公开输入位于 `/home/wwq/Dataset/PublicCUDA`，上游版本与归档摘要见 `sources.json`。

## 编译器能力

| 领域 | 已验证范围与最新代表结果 |
| --- | --- |
| 逐元素计算与访存 | FP32 静态一维和二维视图覆盖四则运算、常量、条件选择、min/max、exp、exp2、log、rsqrt 及常见组合。带边界保护的单块和多块加法已通过。RAJAPerf 的 259 元素加法触发扩充后通过 5/5，515 元素变体直接通过 5/5。NVIDIA 向量加法的 128 和 259 元素样例各通过 5/5。 |
| 类型与混合精度 | FP16、BF16 同类型加法和乘法各通过 6/6。i32、i64 加法各通过 5/5，FP32 向零截断到 i32 通过 6/6，i8、u8 转置各通过 4/4，i8、u8 扩位至 i32 的乘法各通过 5/5。FP16 矩阵乘法和 GEMV 保留 FP32 累加与输出，各通过 6/6。 |
| 共享内存访存与归约 | FP32 共享内存转置覆盖 32×48 和 64×64，各通过 5/5。64×64 共享内存拷贝由默认 Agent 扩充后通过 5/5，安装版直接复跑通过。多块前缀和覆盖独立扫描线及完整 warp 分段，最近通过 6/6。另已验证 GEMV、有序点积、行求和、行最大值及 Top-K 的值和 i32 索引。 |
| 归一化与卷积 | FP32 RMSNorm 覆盖静态 16×32、向量化访存与有序平方和，通过 5/5。卷积覆盖 FP16 NHWC 输入与输出、FP32 累加、3×3 滤波器和四块静态调度，通过 6/6。 |
| FlashAttention | 单 CTA 单 tile，已验证形状为 `(1, 1, 64, 64)`，保留 FP32 计算、FP16 权重舍入和 FP16 输出。当前使用逐输出误差界的 CUDA 路径通过 6/6。 |

当前缺口包括带尾部的扫描、跨块通信、多 tile 注意力、因果遮罩、其他卷积调度、动态形状与更一般的访存，以及 FP64、更多低精度运算、窄整数写回、其他整数位宽和布尔参数。原始 FP16 Softmax 的最近一次完整流程以 `no_progress` 停止。FP32 正弦与余弦的最近候选均在 Bench 执行阶段报告 `bench_unsupported`。

## 内置检验与 Bench 回归

- Intentlift 内置检验绑定 125 个快照。原始 CUDA 在 GPU 上执行，IntentDSL 默认在 GPU 上执行，也可显式选择原生 CPU 路径。外部 Bench 遮蔽且不可导入时，真实 `vector_add` 在 CUDA 路径、`vector_mul` 在 CPU 路径分别通过 5/5。无 Bench 的独立 wheel 安装环境也跑通 `describe`、`run` 和 `validate`，共享内存拷贝的编译与单独复验各通过 5/5。
- CUDA 与 DSL 各自同独立参考比较，两侧均达标才通过。浮点参考使用 FP64 计算，按算子规定保留显式转换，并依输出存储类型舍入。FP32 默认 `atol=1e-6, rtol=1e-5`，FP16 为 `1e-5, 1e-3`，BF16 为 `1e-5, 1.6e-2`。整数、索引和精确重排逐元素比较。线性归约及已覆盖的单 tile FlashAttention 使用按输入推导的舍入误差界。
- 内置验证条件按 ABI 和算子定义域生成，覆盖固定种子、边界值，以及适用时的次正规数、归约抵消和索引并列等条件。报告区分 CUDA 与 DSL 误差，含绝对误差、相对误差、ULP 及首个超差位置。外部 Bench 回归已覆盖 `core/vector_add`、`types/vector_add_i64`、`public/nvidia_vectoradd_259` 和 `public/nvidia_copysharedmem_64x64`，内置检验和外部复验均通过 20/20，输入、源码和产物摘要吻合。

## Agent 接入与自动扩充

- Responses API 是默认入口，OpenAI 模型使用 `gpt-6-sol`。Responses API、Chat Completions、MiniSWE 和 Codex CLI 均曾完成真实能力扩充及 5/5 组验证。外部 MCP 已通过实际客户端工具调用、真实编译和验证。Claude Code 和 Gemini CLI 已验证官方客户端的参数与 MCP 连接，认证后的模型修复尚待实测。
- 正常入口在报告能力缺失、生成错误或验证不通过等可修复问题时调用 Agent。候选只修改编译扩展，实际变更提交后由宿主自动重新编译并内置检验。无 Bench 环境实跑 `nvidia_copysharedmem_64x64`，默认 Responses Agent 通过 5/5 组后原子接受候选。已通过真实并发验证确认基线过期的候选会被拒绝。

## CompilerInfra-lift 独立参考

- 独立 CLI 的 `bench-list` 和 `bench-describe` 读取外部 Bench 目录与合同。已实测通过 `core` 套件名读取 37 个声明，并用真实 `vector_add` 编译验证通过 5/5。冻结构建恢复和临时虚拟环境安装仍有真实加法 CUDA 与乘法 CPU 的 5/5 验证记录。
- 阶段数值语义与工具来源进入签名记录。参考产品发布 FP32、源表达式树顺序和无显式 fast-math 请求。回执绑定源码、Clang、Bench 源码包、执行后端和所用工具。验证回执进一步绑定实际参与验证的候选，已实测拒绝篡改的构建记录、同内容的另一候选、不同 Clang 和错误 Bench 样例，原候选经真实加法验证后成功接受。签名密钥的并发首次初始化检查为 24/24。
