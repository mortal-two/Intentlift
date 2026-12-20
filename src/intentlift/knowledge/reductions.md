# 归约与数值语义

## 捕获前的语义证明

选择归约转换前，沿当前 Clang AST 核对以下内容。

1. **初值。** 从私有累加器的写入反查完整右值。核对常量、符号和实际类型。负无穷应匹配合法的取负节点或已证实等价的带符号常量。若半精度取负表现为 `CXXOperatorCallExpr`，核对调用解析到的单目运算及其唯一操作数。确认无穷来源对应目标类型。仅看到 `infinity` 不能确认符号。任何用于匹配的转换包装都要保留其数值含义。
2. **更新。** 从归约的实参沿声明绑定回溯，核对前一累加值、本次贡献、运算符、操作数顺序、累加 dtype 和每次舍入。先从已解析声明和直接实参确定调用，涉及限定名或模板参数时检查前端保留的 `source_spelling`。
3. **范围和顺序。** 验证完整归约域、分组、参与成员、配对顺序和同步。共享内存暂存还要证明每次写入和读回的地址及来源。若同一成员域、组合运算、初值、累加类型及数值合同允许重结合，可用已有 DSL 归约替代物理配对树。顺序影响合同、后续状态或副作用时，用配对表达式或有序累加保留所需的依赖。
4. **写回。** 从全局 store 的右值沿局部赋值反查，确认实际写出的值、转换位置、转换类型和舍入。只剥离已确认无语义影响的 AST 包装。若要求最终 FP16 窄化，核对该转换直接消费预期算式，不能只确认后代存在某个数学调用。写入条件、覆盖与唯一性共用 `knowledge/operators.md` 的访存证明规则。
5. **组合与说明。** 只证明当前 Kernel 使用的能力及组合。归约、局部值、数学调用和类型转换分别建模，由编译器组合生成 DSL。按 `knowledge/compiler.md` 的提交说明填写 `functional_basis` 和 `preservation_analysis`。

## Warp 归约与半精度操作

- 精确拓宽 binary16 使用 `I.cast(x, I.f32)`。核对 `__hmax` 的直接操作数及其类型，确认 NaN 选择语义后可用 `I.maximum_num` 表达。FP16 负无穷与取负按 `knowledge/operators.md` 的类型转换规则执行。
- 浮点无穷可能来自宏展开后的 `__int_as_float`。用 `extensions/cuda.py` 的 `integral_literal(arg)` 核对唯一直接实参的位模式。FP32 正无穷位模式为 `0x7f800000`，负号由外层运算确定。half 的 `infinity` 调用要核对 `std::numeric_limits` 的完整限定名、目标 half 类型和零实参。
- 归约作为带操作、类型、范围和配对顺序的值参与后续计算。对 TileLang `AllReduce<Op, 32, 1, 0, NamedBarrier<N>>::run` 匹配完整限定名与模板参数，核对解析出的被调用声明和缓冲区实参。该实例按 XOR 偏移 16、8、4、2、1 配对，静态树可按原配对展开为局部赋值。FP32 `SumOp` 使用普通加法，FP16 `MaxOp` 使用 `__hmax`。逐个证明所有读取的地址，以及最终写回的覆盖和唯一性。
- 归约输入必须按直接实参转换；仅在已证明的拷贝包装之后才可绑定原局部值。
- CUDA 12.8 的 Cooperative Groups 对完整单 warp tile 的 FP32 `plus<float>` 走软件 shuffle，SDK 的 `coalesced_reduce` 逐级使用 `tile_size >> 1` 开始的 XOR 配对。核对 `tiled_partition` 的模板宽度、`reduce` 的实参类型和同一 tile 的声明绑定。Clang 可把 `thread_rank()`、`size()` 表示成 `CallExpr → ImplicitCastExpr(FunctionToPointerDecay) → MemberExpr`，接收对象在 `MemberExpr.inner`；也要接收有已知接收对象的 `CXXMemberCallExpr`。按工具链中已核对的签名和行为扩充，保留每个 lane 的初值和步长。
- 对归约后写入不同维数输出的程序，先确认每个 tile 的行映射、活动范围和写回所有者，再把逐行结果写在外层并行域，把逐元素写回放进内层并行域。输入合同分配的非空缓冲区可用于证明指针 guard，仍要核对其余 guard 条件。
- 从已绑定的局部声明、赋值、循环更新、归约和写回推导运算、依赖和输出槽。按实际使用位置解析局部值。单次归约记录实参、初值、各成员贡献和相关顺序要求，发射时依据这些证据选择有序表达或可重结合的 DSL 归约。按整段语句位置或预写的归一化公式套用转换，无法证明这些局部能力可以组合。
- 按源 AST 转换数学调用和算术。`exp2f`、`log2f` 沿直接实参引用局部值，缩放字面量从 AST 读取并生成 `I.f32`。由局部定义及其使用关系组合这些计算。
- FP16 写回可使用重载 `operator=`。沿右值定位目标为 CUTLASS `half_t` 的显式转换，核对 `CXXConstructExpr` 的目标类型、构造签名和直接 FP32 实参。只跳过已核对的括号、临时对象或不改值的隐式包装，按源码位置生成 `I.cast(value, I.f16)`。

以下 CUTLASS 节点形态来自实际输入。用于定位实参和转换时，同时核对节点类型、声明绑定和操作数。

- 未显式初始化的 `half_t[1]` 私有数组可能有一个零实参、`ctorType` 为 `void () noexcept` 的数组 `CXXConstructExpr`。确认成员在读取前都被赋值。捕获过程只读 AST，匹配失败时原样交还给已有分派。
- 负无穷的 `CXXOperatorCallExpr` 由一个指向单目 `operator-` 的 `ImplicitCastExpr(FunctionToPointerDecay)` 与一个实参组成。实参可经 `MaterializeTemporaryExpr` 和 `ImplicitCastExpr(NoOp)` 到达 `std::numeric_limits<half_t>::infinity` 的 `CallExpr`。
- 本地最大值计算的 `CXXFunctionalCastExpr(ConstructorConversion)` 与 `CXXConstructExpr` 将 `__hmax` 的 CUDA `half` 结果构造成 CUTLASS half。构造实参可经临时对象及 `ImplicitCastExpr(NoOp)` 包装。`to_half` 表现为 `CXXMemberCallExpr`，其 `MemberExpr` 的对象须绑定到相应 CUTLASS half 局部成员。
- FP16 `AllReduce` 的首个实参可经 `CXXConstructExpr` 拷贝局部 half，FP32 实参经 `ImplicitCastExpr(LValueToRValue)` 读取。确认拷贝构造消费原累加器。缺省缓冲区使用 `CXXDefaultArgExpr`，核对其缺省空指针。
- 对拷贝构造，在使用位置核对已知 half 类型、实际构造签名及唯一直接实参。源读取和输出地址用 `index_values` 处理受支持的整数转换。避免在选择转换前对整棵 AST 改写构造器或索引类型。
- FP32 数学调用经过显式半精度构造时，可呈现为 `MaterializeTemporaryExpr → ParenExpr → CStyleCastExpr(ConstructorConversion) → CXXConstructExpr(void (float)) → CallExpr`。半精度全局赋值的右侧可为 `ImplicitCastExpr(NoOp)` 包装的已窄化局部成员。

## 其他归约

- 混合精度矩阵乘法和 GEMV 使用 `I.cast(value, I.f32)` 拓宽 FP16，保留有序乘加和各自舍入。证明输出成员、归约位置、共享暂存来源及同步。
- 行内配对选择证明 shuffle 分组、索引并列和候选屏蔽语义，核对 FP32 值与 i32 索引两个写回。
- 并行前缀和证明 block 间的数据域无交叠，核对共享内存读写坐标。保留每个输出对应的前缀范围、跨分段进位方向及溢出或舍入行为。满足合同的 DSL 扫描可以替代 CUDA 的 32 lane 调度。
- 单 tile 注意力核对三段向量化暂存、异步组等待、FP32 分数与有序累加、FP16 权重舍入及输出。保留影响非有限值的除法和 rescale。
- RMSNorm 核对同一行的平方和次序、每组 256 位读写的八个 FP32 分量、按行宽除法、源 epsilon 和 `I.rsqrt`。
