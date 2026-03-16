# 附录 C：名词解释

> 本附录收录 Instructor 源码分析中涉及的核心术语，按字母顺序排列，每个术语附简明中文解释。

### Base64

一种二进制数据的文本编码方式。在多模态场景中，图像和音频的原始字节数据通过 Base64 编码为纯文本字符串，嵌入到 JSON 消息中传递给 LLM API。

### BaseModel

Pydantic 的基础模型类，所有 Instructor 响应模型都继承自它。BaseModel 提供字段声明、类型验证、JSON Schema 生成等能力，是 Instructor 实现结构化输出的基石。

### Batch（批处理）

一种异步批量请求模式。将多条 LLM 请求打包为 JSONL 文件提交，由提供商在后台处理，通常可获得更低的 API 定价。Instructor 通过 `BatchProcessor[T]` 类提供统一的批处理接口。

### Citation（引用）

从 LLM 响应中提取并验证原文引用的技术。通过 Pydantic 的 `field_validator` 确保模型输出的引文确实存在于输入上下文中。

### Function Calling

OpenAI 最早引入的结构化输出机制。通过在 API 请求中定义函数签名（JSON Schema），让 LLM 输出符合该签名的参数。在 Instructor 中对应 `Mode.FUNCTIONS`（已弃用）和 `Mode.TOOLS`。

### Hook

Instructor 的事件回调机制。在调用链的关键节点（请求前、解析后、错误时、响应后）触发注册的回调函数，用于日志记录、监控、调试等场景。

### Iterable（可迭代提取）

Instructor 的一种响应模式，允许 LLM 在流式传输中逐个生成列表元素。每个元素完成验证后立即 yield 给调用者，实现"边生成边消费"的效果。

### Jinja2

Python 生态中最流行的模板引擎。Instructor 使用其 `SandboxedEnvironment` 实现安全的 prompt 模板渲染，防止模板注入攻击。

### JSON Schema

一种描述 JSON 数据结构的标准规范。Instructor 利用 Pydantic 的 `model_json_schema()` 方法自动将 Python 类定义转换为 JSON Schema，再传递给 LLM API 约束输出格式。

### Maybe（容错模式）

Instructor 提供的一种包装类型，允许 LLM 在无法提取有效数据时返回错误信息而非抛出异常。`Maybe[T]` 包含 `result: T | None`、`error: bool` 和 `message: str` 三个字段。

### MIME Type

多用途互联网邮件扩展类型，用于标识数据格式。在多模态处理中，Instructor 通过 MIME 类型白名单（如 `image/jpeg`、`audio/wav`）验证媒体内容的合法性。

### Mode（模式）

Instructor 的核心枚举类型，定义了与 LLM API 交互时使用的结构化输出方式。不同 Mode 对应不同的请求格式和响应解析逻辑，如 `TOOLS`、`JSON`、`ANTHROPIC_TOOLS`、`GEMINI_TOOLS` 等。

### Multimodal（多模态）

LLM 同时处理多种输入类型（文本、图像、音频、文档）的能力。Instructor 通过 `Image`、`Audio`、`PDF` 类抽象多模态输入，自动转换为各提供商要求的格式。

### Parallel（并行调用）

LLM 在单次请求中同时调用多个工具的能力。Instructor 通过 `ParallelBase` 类和 `from_response()` 方法解析并行工具调用的结果，返回多个类型化的响应对象。

### Partial（部分响应）

Instructor 的流式结构化输出模式。在 LLM 流式返回 token 的过程中，`Partial[T]` 持续尝试解析已接收的 JSON 片段，让调用者能看到逐步完善的结构化数据。

### Patch

Instructor 增强原始 LLM 客户端的机制。通过猴子补丁（monkey patching）或装饰器模式，将验证、重试、Schema 注入等能力透明地添加到现有客户端上。

### Provider（提供商）

LLM API 服务提供者，如 OpenAI、Anthropic、Google（Gemini）、Mistral、Cohere 等。Instructor 通过 `Provider` 枚举标识提供商类型，并根据类型选择对应的请求/响应处理逻辑。

### Pydantic

Python 的数据验证库，Instructor 的核心依赖。它提供声明式的类型定义、运行时验证、JSON Schema 生成等能力。Instructor 的几乎所有类型抽象都建立在 Pydantic 的 `BaseModel` 之上。

### Reask（重新询问）

当 LLM 的输出未通过 Pydantic 验证时，Instructor 将验证错误信息附加到消息中，重新请求 LLM 生成符合要求的输出。这是 Instructor 自动修正机制的核心概念。

### Schema（模式/架构）

在本书语境中通常指 JSON Schema——描述期望输出格式的结构化定义。Instructor 将用户定义的 Pydantic 模型自动转换为 JSON Schema，传递给 LLM API。

### Streaming（流式传输）

LLM API 逐 token 返回响应的模式，而非等待完整响应后一次性返回。Instructor 在流式传输的基础上实现了 `Partial`（渐进解析）和 `Iterable`（逐元素生成）两种结构化流式模式。

### Structured Output（结构化输出）

OpenAI 推出的原生结构化输出功能，通过 `response_format` 参数直接约束模型输出的 JSON 格式。在 Instructor 中对应 `Mode.JSON_O1` 等模式。

### Templating（模板渲染）

使用 Jinja2 模板引擎动态生成 prompt 的技术。Instructor 的 `handle_templating()` 函数在 API 调用前将模板变量注入到消息内容中。

### Tenacity

Python 的重试库。Instructor 使用 Tenacity 提供的 `retry` 装饰器和 `Retrying` 对象实现可配置的重试策略，包括最大次数、等待间隔、重试条件等。

### Tool Use（工具使用）

LLM 通过输出结构化的工具调用请求来使用外部工具的能力。这是当前最主流的结构化输出实现方式，在 Instructor 中对应 `Mode.TOOLS`、`Mode.ANTHROPIC_TOOLS` 等模式。

### Validation（验证）

使用 Pydantic 的类型系统和自定义验证器检查 LLM 输出是否符合预期格式和业务规则的过程。验证失败会触发 Reask 机制进行自动修正。
