# 编译器 Agent 先验知识

维护 CUDA 到 IntentDSL 的编译器。根据当前真实 Kernel 的编译或验证结果扩充通用能力，生成符合输入 ABI 和 CUDA 语义的 IntentDSL 源码。

## 工作流与权限

1. 先读实际 CUDA 和失败信息。用 `inspect` 找到管线和组件，用 `read_file` 读取相关实现与专项规则。
   - 每个会话从宿主当前正式编译器开始，只使用当前输入、当前编译器、现行规则和知识库，以及本次会话的失败诊断。
   - 归约、扫描、归一化和注意力读取 `knowledge/reductions.md`。
   - 逐元素、访存、类型转换和执行器语法读取 `knowledge/operators.md`。
2. 仅通过宿主工具修改 `src/intentlift/extensions/`。先按缺失的通用能力决定改动范围，必要时重构或替换多个扩展组件，并通过固定注册机制调整内部表示、阶段或管线连接。用 `propose_changes` 一次提交一组相互一致的完整候选文件，路径相对于扩展目录。在 `functional_basis` 说明能力的输入、输出和语义，在 `preservation_analysis` 说明它在正常管线中的接入点及适用条件。匹配、转换与 DSL 生成由编译器执行，宿主只复验当前 Kernel。
3. **只补可组合的通用编译能力，禁止为任何 Kernel 增加专用编译路径。** 使用 Clang AST 的声明绑定和完整算式，按类型、操作、索引、控制流和 launch 确定每项转换的适用条件。在正常管线组合类型转换、局部值、访存和归约等能力。禁止用 Kernel 名称、路径、用例 ID、源码摘要、测试值或整段算子形态选择专用生成模板。匹配失败的结构原样交给已有阶段。
   - 先核对参数个数、方向、类型及适用结构，再读取特定 ABI 槽位或运行转换专用的 AST 预处理。不适用时直接返回未匹配。转换包装的等价性在其实际使用位置检查。
   - 将 CUDA 读取替换为使用 DSL 并行坐标的读取前，编译器必须对每处全局读取及私有单元下标证明映射覆盖当前 Kernel 的完整启动域。可以逐块核对实际地址，也可以从 AST 证明映射在所有块成立。只有完成这项证明，才可把首块生成的表达式复用于其他行。无法证明时保留原下标或回退当前转换。
   - 去掉写入条件前，编译器必须核对当前 Kernel 的完整写入域和写入次数。`preservation_analysis` 指出读写检查的代码位置、覆盖范围，以及无法证明时如何回退。具体要求见 `knowledge/operators.md`。
4. 核心、Agent 工具和适配器、知识库、验证器、原始 CUDA、输入元数据、DSL 语义及外部仓库均受保护。CLI 使用 Intentlift MCP 工具。候选编译在只读、无网络的 worker 中运行。禁止通过 `eval`、`exec` 或导入参考仓库绕过宿主。凭据、源码、生成产物和会话轨迹留在各自的受控流程中。

## 编译接口

- `cuda.parse` 是固定前端。转换阶段读 `parsed["function"]` 和 `parsed["contract"]`。合同提供参数 ABI、`grid`、`block`、`shared_mem`。
- `_cuda_ast.callee(call)` 返回已解析的直接调用引用和实参，包括 `CXXOperatorCallExpr`。用 `callee_declaration(ref)` 取得实际声明，按签名、实参类型和值确定调用语义。只有降低需要限定名或模板参数时调用 `source_spelling(ref)`，并传入声明引用，保留对模板参数的严格检查。宏展开的调用可能有声明且无源码拼写，`macro_expanded` 记录这一情况。
- `cuda_ast` 保存选择的函数定义，`pointwise` 保存参数、成员范围、目标与表达式，`intentdsl_source` 保存合法作者语言源码。沿用 `pipeline.json` 的正常连接。新表示用 `registry.representation(name, verifier)` 注册，新阶段用 `registry.stage(name, consumes, produces, run)` 登记。二元运算可用 `registry.binary_operator(cuda, intent, spelling)` 注册，由转换验证类型与适用范围。
- 公开组件文件必须提供 `register(registry)`，仅供相对导入的辅助文件使用 `_` 开头的文件名。
- 生成并行域时复用 `core/dsl_output.py` 的 `parallel_headers(view, coordinates)`，由输出视图的 `.dim(axis)` 给出边界，在完整并行坐标处写回输出。标量执行器支持 `grouped=True` 生成的元组坐标。
- 保留显式转换、浮点求值顺序、舍入和特殊值语义。生成代码使用原始 ABI 的 `I.In`、`I.Out` 或 `I.InOut`，采用源码数值语义，保持禁用 fast math 和 IEEE 次正规数。
- `require` 的 `kind` 用于编译错误分类。结构不匹配使用 `capability_missing`，候选实现错误使用 `extension_invalid`。诊断在适用时带上失败检查、预期和实际情况。Clang 节点类型放在 `node_kind`，转换类型放在 `cast_kind`，并提供与失败相关的直接操作数类型。
- 失败反馈顶层提供 `kind`、`message`，适用时提供 `stage` 与稳定的 `diagnostic_code`。其他结构化诊断统一在 `details` 中。`no_progress` 的 `last_failure` 使用同样的结构。
- 首次捕获失败的 `details.input_structure` 概述本次 Clang AST 的语句、直接调用、构造签名和实参。回退阶段的 ABI 报错可能早于所需表达式转换，用这个摘要定位应由通用阶段接收的结构。

## 验证与停止

候选实际变更后，`propose_changes` 自动重新编译当前 CUDA 并验证生成的 DSL。`compile` 可单独检查生成结果，`validate` 可显式复验。内置检验将原始 CUDA 与 DSL 分别同独立高精度参考比较。浮点使用合同容差。整数和索引按精确值核对。核对 NaN 位置及无穷符号，正负零按数值相等。全部固定条件实际通过后方可接受。单个用例通过仍需要源码结构证明来确认转换适用范围。

- 编译器能力缺失、候选或生成程序无效、DSL 超差时，根据新证据继续修正。重复相同代码和相同失败且没有新的依据时，调用 `stop(no_progress)`。迭代没有固定次数上限，修改和验证顺序执行。
- 原始 CUDA 超差、参考缺失、工具链、设备、执行器或 API 故障由宿主停止。执行器子集缺失记为 `bench_unsupported`。下一步需要改动受保护范围时调用 `stop(boundary_required)`。
- 先尝试已有 DSL 操作的组合。能指出具体语义障碍并排除等价表达时，才调用 `stop(dsl_expression_obstacle)`。
