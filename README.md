# Intentlift

成长性的 CUDA → IntentDSL 源码编译器。编译完成后由 Intentlift 内置检验器执行原始 CUDA 和生成的 IntentDSL。缺少能力或生成结果不一致时，Agent 修改编译扩展，宿主重新编译、检验并接受通过的通用修改。默认使用 API，也可显式选择 CLI、MiniSWE 或 MCP。

## 项目关系

- Intentlift 独立实现并运行编译器。`src/intentlift/core/` 是固定编译机制，`extensions/` 是 Agent 可修改的组件，`agents/` 集中全部 Agent 调用与权限宿主。`validation/` 和 `knowledge/` 随包安装并受宿主保护。
- CompilerInfra-lift 是独立的规则和结构参考项目，无代码依赖或运行调用。
- lift-bench 从外部调用 `intentlift run`，负责登记工作负载、批量回归和独立复验。Intentlift 可以在未安装或检出 lift-bench 的环境中运行。
- ~/compilerinfra、~/Intent 只读，不参与新系统的构建或运行。

## 环境与运行

Intentlift 使用 cuTile 1.6、PyTorch CUDA、CUDA Driver bindings、OpenAI SDK 和 Clang，原始 CUDA 源码使用系统 nvcc 编译。内置检验器独立解析 IntentDSL，支持 cuTile 和有序标量 CUDA 两种 GPU 执行路径。

在自己的环境安装 `python -m pip install .` 后可直接调用 `intentlift`。从本仓库根目录运行的示例如下。

```bash
export PYTHONPATH="$PWD/src"
export LIFT_PYTHON=/path/to/intentlift-env/bin/python

"$LIFT_PYTHON" -m intentlift.cli inspect

"$LIFT_PYTHON" -m intentlift.cli run \
  --dataset /path/to/bench-data/TianchenIR-MultiFrontend \
  --case vector_add \
  --tilelang-root /path/to/site-packages/tilelang
```

默认 API Agent 从 OPENAI_API_KEY、OPENAI_BASE_URL 读取连接配置；用 --model 或 OPENAI_MODEL 选择模型。通过 --agent-backend 显式选择其他入口，不因失败自动切换接口、模型或调用方式。凭据不进入编译或检验 worker。

```bash
"$LIFT_PYTHON" -m intentlift.cli run \
  --dataset /path/to/bench-data/TianchenIR-MultiFrontend \
  --case vector_mul \
  --tilelang-root /path/to/site-packages/tilelang \
  --model "$OPENAI_MODEL"
```

真实 Kernel 测试使用 `intentlift run`。`intentlift describe` 读取输入合同。`intentlift validate --dsl /path/to/output.intent.py` 独立复验已有产物。三个命令使用同一组 `--dataset`、`--case` 与 `--tilelang-root` 参数。`--clang`、`--cuda-path`、`--nvcc` 可显式指定。`--run-root` 选择临时工作目录的父目录，运行结束自动清理。

默认在 CUDA 上执行生成的 DSL。使用 `--dsl-backend cpu` 可选择内置检验器的原生 CPU 执行路径。原始 CUDA 仍在 GPU 执行，两侧使用同一份独立高精度参考。

内置检验支持 `I.sin(x)`、`I.cos(x)` 和 `I.log2(x)` 的 FP32 成员计算。正弦和余弦的固定验证条件包含象限边界和大幅值角度。

编译、候选和检验在系统临时目录完成，会话结束后清理。验证通过的 DSL 在返回 JSON 的 `dsl` 字段中。`--output` 可将成品存到指定的仓库外路径。

## Agent 调用入口

全部实现集中在 src/intentlift/agents/，host.py 是唯一修改和验证宿主，protocol.py 管理统一模型轮次，broker.py 和 mcp_bridge.py 提供受控工具连接。core 中不保留重复 Agent 实现。

| --agent-backend | 实现文件 | 模型与认证 |
| --- | --- | --- |
| api / responses（默认） | responses.py | OPENAI_MODEL、OPENAI_API_KEY、可选 OPENAI_BASE_URL |
| chat-completions | chat_completions.py | 同上，显式使用 Chat Completions 接口 |
| codex | codex.py | --model 或 OPENAI_MODEL；OpenAI API 配置或已有 Codex 认证 |
| miniswe | miniswe.py | 同 OpenAI 配置；使用实际 MiniSWE 控制器和受限工具环境 |
| mcp | mcp.py、mcp_bridge.py | 模型由外部 Agent 管理，服务自身不需要模型密钥 |
| claude | claude.py | --model / ANTHROPIC_MODEL；ANTHROPIC_API_KEY、ANTHROPIC_AUTH_TOKEN、CLAUDE_CODE_OAUTH_TOKEN 或已有 OAuth 认证 |
| gemini | gemini.py | --model / GEMINI_MODEL；GEMINI_API_KEY、Google/Vertex 配置或已有 Gemini OAuth 认证 |

Claude Code 可使用 ANTHROPIC_BASE_URL 配置其兼容网关；Gemini 支持 GEMINI_API_KEY（也接受 GOOGLE_API_KEY），或 GOOGLE_GENAI_USE_VERTEXAI=true 配合 Google Cloud 项目、区域和 ADC 配置。已有 Gemini OAuth 认证也可复用。ADC 与 OAuth 的必要认证文件只复制到私人临时 HOME，结束后清理。两者不会继承 OpenAI 的模型名和密钥；未显式指定模型时使用各自 CLI 的默认设置。接入不绑定开发者个人账号。

```bash
python -m pip install -e '.[all-agents]'
intentlift agents
intentlift run --dataset /path/to/bench-data/TianchenIR-MultiFrontend \
  --case vector_sub --tilelang-root /path/to/site-packages/tilelang \
  --agent-backend codex
```

api、chat-completions、miniswe、claude、gemini 均可替换上例的后端名。选择后端不意味着强制调用；只有编译失败或结果不一致才介入。

Codex CLI 通过其官方发行方式安装。Claude Code 和 Gemini CLI 可独立安装，也可使用以下可发现目录：

```bash
npm install --prefix "$HOME/.local/share/intentlift/agent-clis" \
  @anthropic-ai/claude-code @google/gemini-cli
```

LIFT_CODEX_BIN、LIFT_CLAUDE_BIN、LIFT_GEMINI_BIN 可以覆盖对应可执行文件位置。intentlift agents 报告依赖和认证是否配置，不显示密钥，也不将配置存在视为真实模型验证通过。

CLI 使用独立临时 HOME 和只读文件系统，原项目、Bench 和参考项目不可写。只允许通过 intentlift MCP 工具提交修改；Claude 关闭内置工具，Gemini 使用只允许本 MCP 的策略，Codex 关闭 shell 和多 Agent 工具。所有调用使用同一份知识、权限、无进展判断及真实验证。验证终态后宿主结束 CLI，不需要额外模型请求来确认通过；CLI 的底层 API 次数不作推测。

## 外部 Agent 的 MCP 接口

独立入口 intentlift-agent-mcp 使用标准 MCP stdio，可以由支持 MCP 的客户端启动：

```json
{
  "mcpServers": {
    "intentlift": {
      "command": "/path/to/venv/bin/intentlift-agent-mcp",
      "args": ["--dataset", "/path/to/bench-data/TianchenIR-MultiFrontend",
               "--case", "vector_sub", "--tilelang-root", "/path/to/site-packages/tilelang"]
    }
  }
}
```

提供 `task_context`、`inspect`、`read_file`、`propose_changes`、`compile`、`validate` 和 `stop` 七个工具。MCP 初始化提供核心规则。`task_context` 提供实际 CUDA、失败信息和 `rules_path`，客户端可用 `read_file` 按路径读取规则和专项知识。`propose_changes` 提交实际变更后，由宿主自动重新编译并检验。正常编译和检验通过时直接返回结果。

失败结果的 `kind`、`message` 以及适用时的 `stage`、`diagnostic_code` 位于顶层，操作数、行号和其他具体诊断位于 `details`。`no_progress` 的 `last_failure` 使用相同结构。

同一 CLI 也支持 run --agent-backend mcp：需要修复时切换为 stdio 工具服务，最终摘要写 stderr，stdout 只传 MCP 消息。独立 MCP 入口更适合客户端的固定配置。连接结束后临时会话清理，不留下认证副本、轨迹或运行目录。

## 扩充与边界

Registry 提供具名表示及 verifier、具有输入/输出表示的阶段、功能规则和可检查的 pipeline。阶段连接必须吻合，最终输出必须是 IntentDSL 源码。组件注册位置由 inspect 查询。扩展可以相对导入同一候选目录下的辅助模块。Agent 可增加表示、阶段和连接。

API 工具没有任意 shell。候选修改只能写扩展文件。编译 worker 由 bubblewrap 使用只读根文件系统、独立 PID/网络命名空间和临时目录执行。候选通过内置检验并完成通用性及保留已有功能的分析后，宿主锁定正式扩展、核对基线和实测候选摘要，再原子交换完整扩展目录。旧基线上的候选需要重新开始修复。

每次编译完成必须验证当前真实 Kernel。默认只验证当前 Kernel，Agent 必须先做源码影响分析。无固定修复次数限制。工具链、设备、内置检验器或 API 故障、越界、明确 DSL 表达障碍或已确认无进展时停止。

## 当前能力边界

当前编译器支持静态一维向量和二维矩阵的 float32 逐元素计算。单个 CUDA block 完整覆盖一个输出视图。编译时根据 Clang AST 检查每个线程的存取索引，支持同坐标读写和二维只读转置。表达式支持 f32 常量、加减乘除和基于 f32 比较的逐元素选择。

混合精度路径覆盖 f16 矩阵乘法和带共享内存暂存的 GEMV。编译器检查访存和循环范围，生成显式转为 f32 的乘法、有序 f32 累加和 f32 输出。支持行内有序求和及 maximum-number 归约。

当前支持逐元素 f32 最大值、最小值、exp、exp2、log 和 rsqrt，也可组合这些运算形成截断、ReLU 和 Sigmoid。点积采用原 CUDA 的有序乘法及累加。

FP32 RMSNorm 支持已检查的行内平方和及 256 位向量读写。编译器证明每个输出行由一个线程完整写入，逐分量检查输入、缩放和写回映射，并在 IntentDSL 中保留加法顺序、行宽除法和原始 epsilon。

静态 NHWC 卷积支持已证明等价的共享内存暂存与同尺寸奇数滤波器调度。编译器逐块检查条件加载、边缘 padding、归约尾部和输出坐标。DSL 保留 FP16 输入、原序 FP32 累加和 FP16 输出。

分段前缀和支持多块静态调度。每个 CUDA 块负责逻辑轴上的一条完整数据线，编译器检查所有块的访问坐标、共享内存范围和输出覆盖。生成的 DSL 保留源端 32 lane 扫描各阶段的加法括号及相邻分段的进位顺序。

整数路径支持 f32 向零截断到 i32，以及把行内多轮最大值选择转成 f32 值和 i32 索引的配对输出。配对输出保留源码的并列取索引及候选屏蔽规则。

同类型逐元素加法已实测 f32、f16、bf16、i32 和 i64，样例均为单块、长度 128 的向量。f16 路径显式以 f32 相加后窄化，其余路径保留各自的加法类型。i8 和 u8 已实测静态 16×16 转置，保持原有字节存储与符号类型。

同类型 f16、bf16 逐元素乘法，以及 i8、u8 显式扩位后执行 i32 乘法均已实测。多块 FP32 逐元素路径检查 guard 限定的活动线程和访存，已经用长度 130、第二块仅两个有效成员的加法验证。

单块单 tile 的 FlashAttention 路径检查共享暂存、异步拷贝及同步顺序，恢复四维 Q/K/V 和输出视图。计算保留 f32 点积与归一化、权重先转为 f16 的舍入点及 f16 输出。已实测的形状为 `(1, 1, 64, 64)`。多块或多 tile 注意力、因果遮罩、动态形状、其他低精度运算及 FP64 仍待扩充。

内置检验器按 Bench 随包提供的固定形状和类型独立分配两侧缓冲区。原始 CUDA 与输出 DSL 分别与同一份独立高精度参考比较，全部达标才通过。浮点按合同使用容差，整数、索引及要求精确的值采用精确比较。浮点的 NaN 位置与无穷符号必须符合参考，正负零按数值相等。含 f16 输入时追加有限次正规数条件，配对选择追加并列值条件。

当前状态、必要修改结论和实际测试结果统一维护在 [进度记录](PROGRESS.md)。中间文件使用后清理，记录不依赖历史运行文件。
