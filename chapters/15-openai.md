# 第 15 章：OpenAI 适配器

> OpenAI 是 Instructor 最早支持、也是功能最完整的供应商。它不仅仅是"一个适配器"，更是所有其他供应商适配器的参考实现——从 function calling 到 JSON 模式，从单工具调用到并行工具调用，OpenAI 适配器定义了 Instructor 与 LLM 交互的标准范式。理解这个适配器，就等于掌握了整个供应商抽象层的设计哲学。

## from_openai() 工厂函数

### 供应商检测与模式验证

`from_openai()` 是用户进入 Instructor 世界的主要入口。这个工厂函数不仅创建客户端实例，还承担着供应商检测和模式验证的双重职责。

在 `instructor/core/client.py` 第 789-873 行，函数首先通过 `base_url` 检测实际供应商：

```python
def from_openai(
    client: openai.OpenAI | openai.AsyncOpenAI,
    mode: instructor.Mode = instructor.Mode.TOOLS,
    **kwargs: Any,
) -> Instructor | AsyncInstructor:
    if hasattr(client, "base_url"):
        provider = get_provider(str(client.base_url))
    else:
        provider = Provider.OPENAI
```

这段代码揭示了一个重要的设计意图：许多第三方服务（如 Databricks，OpenRouter，Anyscale，Together）提供了 OpenAI 兼容的 API，因此它们也通过 `from_openai()` 接入。框架通过检查 `base_url` 中的关键字来自动识别实际供应商。

### 按供应商限制可用模式

不同供应商对 OpenAI API 的兼容程度不同，因此 `from_openai()` 会根据供应商限制可用的 Mode。在 `instructor/core/client.py` 第 807-833 行可以看到三组验证规则：

| 供应商 | 允许的模式 |
|--------|-----------|
| OpenRouter | TOOLS，OPENROUTER_STRUCTURED_OUTPUTS，JSON |
| Anyscale / Together | TOOLS，JSON，JSON_SCHEMA，MD_JSON |
| OpenAI / Databricks | TOOLS，JSON，FUNCTIONS，PARALLEL_TOOLS，MD_JSON，TOOLS_STRICT，JSON_O1，RESPONSES_TOOLS 等 |

这种分层验证的设计是"防御式编程"的典范。与其让用户在运行时遇到难以理解的 API 错误，不如在创建客户端时就明确告知哪些模式不被支持。

### Responses API 的适配

当用户选择 `RESPONSES_TOOLS` 或 `RESPONSES_TOOLS_WITH_INBUILT_TOOLS` 模式时，`from_openai()` 不再使用 `client.chat.completions.create`，而是通过 `partial` 将调用映射到 `client.responses.create`（第 839-846 行）。这是因为 OpenAI 的 Responses API 使用了不同的入口和参数格式，需要进行适配转换。

## 处理器注册表架构

### OPENAI_HANDLERS 字典

OpenAI 适配器的核心是一个处理器注册表，定义在 `instructor/providers/openai/utils.py` 第 582-627 行。每种模式对应两个处理器：`response` 负责将 Pydantic 模型转换为 API 参数，`reask` 负责在验证失败时构造重试消息。

```python
OPENAI_HANDLERS = {
    Mode.TOOLS: {
        "reask": reask_tools,
        "response": handle_tools,
    },
    Mode.TOOLS_STRICT: {
        "reask": reask_tools,
        "response": handle_tools_strict,
    },
    # ... 更多模式
}
```

为什么使用字典而不是 if-else 链？因为字典查找是 O(1) 的，而且这种数据驱动的方式使得新增模式只需添加一个条目，不需要修改任何分支逻辑。这是策略模式（Strategy Pattern）的经典应用。

## handle_tools()——函数调用响应解析

### 标准工具模式

`handle_tools()` 函数（第 320-345 行）是最基础的工具处理器。它接收 `response_model`（一个 Pydantic 模型类）和 `new_kwargs`（待发送给 API 的参数字典），将模型转换为 OpenAI 的 function schema 并注入到参数中：

```python
def handle_tools(
    response_model: type[Any] | None, new_kwargs: dict[str, Any]
) -> tuple[type[Any] | None, dict[str, Any]]:
    if response_model is None:
        return None, new_kwargs
    new_kwargs["tools"] = [
        {"type": "function", "function": generate_openai_schema(response_model)}
    ]
    new_kwargs["tool_choice"] = {
        "type": "function",
        "function": {"name": generate_openai_schema(response_model)["name"]},
    }
    return response_model, new_kwargs
```

注意 `tool_choice` 被设置为强制调用指定函数。这确保模型不会"自由发挥"——它必须以结构化的方式返回数据。当 `response_model` 为 `None` 时，函数直接返回，不做任何修改，允许用户进行无结构的普通对话。

## handle_tools_strict()——严格模式

`handle_tools_strict()` 函数（第 295-317 行）与 `handle_tools()` 类似，但有一个关键区别：它使用 OpenAI 官方的 `pydantic_function_tool()` 生成 schema，并显式设置 `strict = True`：

```python
response_model_schema = pydantic_function_tool(response_model)
response_model_schema["function"]["strict"] = True
```

严格模式要求 OpenAI API 返回的 JSON 必须严格符合 schema，不允许出现额外字段。这在生产环境中非常有用，因为它将验证逻辑从客户端转移到了服务端，减少了往返次数。

## handle_parallel_tools()——并行工具调用

`handle_parallel_tools()` 函数（第 228-268 行）支持在单次请求中同时提取多个结构化输出。它通过 `ParallelModel` 包装器将多个模型类转换为工具列表：

```python
def handle_parallel_tools(
    response_model: type[Any], new_kwargs: dict[str, Any]
) -> tuple[type[Any], dict[str, Any]]:
    if new_kwargs.get("stream", False):
        raise ConfigurationError(
            "stream=True is not supported when using PARALLEL_TOOLS mode"
        )
    new_kwargs["tools"] = handle_parallel_model(response_model)
    new_kwargs["tool_choice"] = "auto"
    return cast(type[Any], ParallelModel(typehint=response_model)), new_kwargs
```

这里有两个设计决策值得关注。第一，并行模式不支持流式传输，因为需要等所有工具调用都完成才能进行聚合验证。第二，`tool_choice` 设置为 `"auto"` 而非强制调用，因为模型需要自主决定调用哪些工具。

## handle_json_modes()——JSON 响应模式

### 三种 JSON 变体

`handle_json_modes()` 函数（第 491-556 行）统一处理三种 JSON 模式的参数构造，通过 `mode` 参数区分行为：

| 模式 | 处理方式 | 适用场景 |
|------|---------|---------|
| JSON | 设置 `response_format = {"type": "json_object"}`，注入 schema 到 system 消息 | 标准 JSON 模式 |
| JSON_SCHEMA | 设置 `response_format` 为 `json_schema` 类型，直接传递 schema | 原生 schema 验证 |
| MD_JSON | 在用户消息中要求返回 markdown 代码块包裹的 JSON | 不支持原生 JSON 模式的供应商 |

`JSON_SCHEMA` 模式最为特殊——它不需要将 schema 注入到 system 消息中，因为 OpenAI API 原生支持 JSON Schema 验证。而 `MD_JSON` 是一种"降级"策略，通过提示工程让模型在 markdown 代码块中返回 JSON，适用于兼容性较差的场景。

## handle_responses_tools()——Responses API

`handle_responses_tools()` 函数（第 348-399 行）为 OpenAI 较新的 Responses API 准备参数。与 Chat Completions API 不同，Responses API 的工具定义格式略有差异——它不使用嵌套的 `function` 结构：

```python
new_kwargs["tools"] = [
    {
        "type": "function",
        "name": schema["function"]["name"],
        "parameters": schema["function"]["parameters"],
    }
]
```

此外，这个处理器还负责参数名称转换：将 `max_tokens` 转换为 Responses API 要求的 `max_output_tokens`（第 362-363 行）。这种适配细节隐藏了 API 差异，让用户无需关心底层接口的变化。

## reask_tools()——重试格式化

### 验证失败后的消息构造

当 Pydantic 验证失败时，`reask_tools()` 函数（第 62-103 行）负责将错误信息格式化为 OpenAI 能理解的消息格式。它的处理分为两种情况：

对于流式响应（没有 `choices` 属性），函数退化为简单的用户消息重试：

```python
if _is_stream_response(response):
    kwargs["messages"].append({
        "role": "user",
        "content": f"Validation Error found:\n{exception}\n"
                   "Recall the function correctly, fix the errors",
    })
```

对于标准响应，函数构造更精确的重试消息——先将原始 assistant 消息保留，再为每个 `tool_call` 添加一个 `tool` 角色的错误反馈：

```python
reask_msgs = [dump_message(response.choices[0].message)]
for tool_call in response.choices[0].message.tool_calls:
    reask_msgs.append({
        "role": "tool",
        "tool_call_id": tool_call.id,
        "name": tool_call.function.name,
        "content": f"Validation Error found:\n{exception}\n..."
    })
```

这种精确的错误反馈格式符合 OpenAI 的对话协议——模型能看到自己之前的回复和对应的错误提示，从而更好地理解需要修正什么。

## 为什么 OpenAI 是"参考"供应商

OpenAI 适配器之所以是参考实现，有三个原因。

第一，**模式覆盖最全**。OpenAI 支持 11 种模式（TOOLS，TOOLS_STRICT，FUNCTIONS，JSON，MD_JSON，JSON_SCHEMA，JSON_O1，PARALLEL_TOOLS，RESPONSES_TOOLS，RESPONSES_TOOLS_WITH_INBUILT_TOOLS，OPENROUTER_STRUCTURED_OUTPUTS），远超其他供应商。其他供应商的适配器通常只需实现其中的子集。

第二，**API 兼容性生态**。许多供应商（Groq，Together，DeepSeek，OpenRouter，Ollama 等）选择兼容 OpenAI 的 API 格式，这意味着它们可以直接复用 OpenAI 的处理器逻辑，只需在 `from_openai()` 中通过 `base_url` 检测进行区分。

第三，**处理器注册表模式的发源地**。`OPENAI_HANDLERS` 字典定义了 `response` + `reask` 的双处理器架构，这一模式被 Anthropic（`ANTHROPIC_HANDLERS`）等其他供应商完全复制。

## 本章小结

本章深入分析了 OpenAI 适配器的实现。`from_openai()` 工厂函数通过 URL 检测自动识别兼容供应商，并根据供应商能力限制可用模式。`OPENAI_HANDLERS` 注册表以数据驱动的方式将每种模式映射到对应的处理器对（response + reask）。`handle_tools()` 系列函数负责将 Pydantic 模型转换为 API 参数，而 `reask_tools()` 系列函数则在验证失败时构造符合对话协议的重试消息。理解 OpenAI 适配器是理解所有其他供应商适配器的基础——它定义了"从模型到参数"和"从错误到重试"的标准流程。
