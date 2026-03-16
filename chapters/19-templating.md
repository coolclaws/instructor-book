# 第 19 章：Templating 模板引擎

> 硬编码的 prompt 难以维护，动态拼接字符串又容易出错。Instructor 引入了基于 Jinja2 沙箱的模板引擎，仅用 140 行代码就实现了对 OpenAI、Anthropic、Gemini、Cohere、VertexAI 等多种消息格式的模板渲染支持。

## 为什么需要模板引擎

在实际的 LLM 应用中，prompt 通常不是静态文本。用户名、查询内容、上下文信息都需要动态注入。最简单的做法是 Python f-string，但这带来两个问题：

1. **安全风险**：如果模板内容来自用户输入，f-string 和 `str.format()` 都可能被注入恶意代码
2. **格式兼容**：不同提供商的消息格式差异巨大，模板需要知道在哪个字段上渲染

Instructor 的模板引擎（`instructor/templating.py`，共 141 行）通过 Jinja2 沙箱环境和多格式适配解决了这两个问题。

## apply_template()：沙箱渲染

模板引擎的基础是 `apply_template()` 函数（第 9-11 行）：

```python
def apply_template(text: str, context: dict[str, Any]) -> str:
    return dedent(SandboxedEnvironment().from_string(text).render(**context))
```

这短短一行代码包含了三个关键决策：

**Jinja2 SandboxedEnvironment**：Instructor 选择 `SandboxedEnvironment` 而非普通的 `Environment`，这是整个模块最重要的安全决策。沙箱环境禁止模板访问 Python 的危险属性和方法（如 `__class__`、`__subclasses__` 等），防止模板注入攻击。如果用户的 prompt 模板来自不可信来源（比如数据库或用户输入），沙箱确保恶意模板无法执行任意代码。

**`from_string()` 而非 `from_file()`**：模板直接从字符串创建，而非从文件系统加载。这与 Instructor 的使用场景一致——模板嵌入在消息字典中，而非独立的模板文件。

**`textwrap.dedent()`**：渲染结果经过 `dedent()` 处理，去除多行模板中可能引入的缩进。这让开发者可以在代码中用缩进书写模板，而不会将多余空格传递给 LLM。

## process_message()：多格式适配

`process_message()` 函数（第 14-82 行）是模板引擎的核心复杂度所在。它需要处理五种完全不同的消息格式，通过类型检查逐一分派：

### Google GenAI 格式

第 18-31 行首先检查 GenAI 模式。GenAI 使用 `types.Content` 对象，包含 `role` 和 `parts` 列表，每个 `Part` 可能有 `text` 属性：

```python
if mode in {Mode.GENAI_TOOLS, Mode.GENAI_STRUCTURED_OUTPUTS}:
    return types.Content(
        role=message.role,
        parts=[
            types.Part.from_text(text=apply_template(part.text, context))
            if hasattr(part, "text") else part
            for part in message.parts
        ],
    )
```

注意 `hasattr(part, "text")` 的检查——不是所有 Part 都包含文本（可能是图像或其他媒体），非文本 Part 原样保留。

### VertexAI 格式

第 34-52 行处理 VertexAI 格式。它与 GenAI 结构类似但使用不同的类库（`vertexai.generative_models`）。检测条件比较复杂：消息需要有 `parts` 属性，且 `parts` 是非空列表，且第一个元素不是字符串。这种启发式检查是因为 VertexAI 的消息对象没有统一的类型标识。

### OpenAI 格式

第 55-57 行处理最简单的情况——`content` 字段是纯字符串：

```python
if isinstance(message.get("content"), str):
    message["content"] = apply_template(message["content"], context)
    return message
```

### Anthropic 格式

第 60-68 行处理 Anthropic 的内容块列表格式。Anthropic 的 `content` 是一个字典列表，每个字典有 `type` 字段。只有 `type == "text"` 的块需要渲染模板：

```python
if isinstance(message.get("content"), list):
    for part in message["content"]:
        if isinstance(part, dict) and part.get("type") == "text"
           and isinstance(part.get("text"), str):
            part["text"] = apply_template(part["text"], context)
```

### Gemini 和 Cohere 格式

第 71-81 行分别处理 Gemini（`parts` 列表中的字符串元素）和 Cohere（`message` 字段）格式。

这种"依次检查、逐一分派"的设计看起来不够优雅，但实际上是最务实的方案。各提供商的消息格式差异太大，无法用统一的接口抽象。显式的条件分支让每种格式的处理逻辑清晰可见，易于调试和维护。

## handle_templating()：主入口

`handle_templating()` 函数（第 84-140 行）是模板引擎暴露给 Instructor 核心调用链的主入口：

```python
def handle_templating(
    kwargs: dict[str, Any], mode: Mode, context: dict[str, Any] | None = None
) -> dict[str, Any]:
```

### 优雅的 Fallthrough 设计

函数的第一行就是关键的短路逻辑（第 104-105 行）：

```python
if not context:
    return kwargs
```

当用户没有提供 `context` 参数时，模板引擎完全不介入，直接返回原始 kwargs。这意味着模板引擎是**零成本可选的**——不使用模板时没有任何开销。

### 消息定位策略

函数需要从 `kwargs` 中找到消息列表，但不同提供商使用不同的键名（第 124-127 行）：

```python
messages = new_kwargs.get("messages") or new_kwargs.get("contents")
```

OpenAI 和 Anthropic 使用 `messages` 键，Gemini 使用 `contents` 键。代码使用 `or` 操作符简洁地处理了两种情况。

### Cohere 的特殊路径

Cohere 的 API 结构与其他提供商有本质不同——它使用顶层的 `message` 字段（当前消息）和 `chat_history` 列表（历史消息），而非统一的 `messages` 列表。因此 `handle_templating()` 在第 110-117 行专门为 Cohere 设置了独立的处理路径：

```python
if "message" in new_kwargs:
    new_kwargs["message"] = apply_template(new_kwargs["message"], context)
    new_kwargs["chat_history"] = [
        process_message(message, context, mode)
        for message in new_kwargs["chat_history"]
    ]
    return new_kwargs
```

### kwargs 的不可变性

注意第 107 行的 `new_kwargs = kwargs.copy()`。函数始终在 kwargs 的副本上操作，不修改原始字典。这是一个重要的设计约束——调用者传入的参数不会被模板引擎的副作用污染。

## 在调用链中的位置

模板引擎在 Instructor 的调用链中位于**重试循环之前**。这意味着模板只渲染一次，不会因为重试而重复渲染。这是合理的——模板变量通常不会在重试之间发生变化。

调用顺序大致为：

1. 用户调用 `client.chat.completions.create(..., context={...})`
2. `handle_templating()` 渲染模板
3. 多模态预处理（`convert_messages()`）
4. Hook 系统触发
5. 实际 API 调用
6. 响应验证与可能的重试

## 本章小结

Instructor 的模板引擎是一个"小而美"的设计范例：

1. **安全优先**：选择 Jinja2 `SandboxedEnvironment` 而非 f-string，防止模板注入攻击
2. **零成本可选**：没有 `context` 参数时直接返回，不引入任何开销
3. **多格式适配**：通过显式的条件分支处理五种消息格式，务实而清晰
4. **不可变语义**：始终操作 kwargs 的副本，避免副作用
5. **140 行完成**：整个模块极其精炼，没有过度抽象，是"够用就好"工程哲学的体现
