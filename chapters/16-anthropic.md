# 第 16 章：Anthropic 适配器

> Anthropic 的 Claude 系列模型是 Instructor 支持的第二大供应商，也是第一个真正考验供应商抽象层设计的"异类"。OpenAI 使用字符串格式的消息内容，Anthropic 使用内容块数组；OpenAI 的工具调用通过 `tool_calls` 数组返回，Anthropic 通过 `tool_use` 类型的内容块返回。这些根本性的差异迫使 Instructor 发展出一套独立但结构对称的处理器体系。

## from_anthropic() 工厂函数

### 多变体客户端支持

`from_anthropic()` 函数定义在 `instructor/providers/anthropic/client.py` 第 33-118 行。与 OpenAI 适配器不同，Anthropic 适配器从类型签名就展现出更大的客户端多样性——它支持六种客户端类型：

```python
def from_anthropic(
    client: (
        anthropic.Anthropic
        | anthropic.AsyncAnthropic
        | anthropic.AnthropicBedrock
        | anthropic.AsyncAnthropicBedrock
        | anthropic.AsyncAnthropicVertex
        | anthropic.AnthropicVertex
    ),
    mode: instructor.Mode = instructor.Mode.ANTHROPIC_TOOLS,
    beta: bool = False,
    **kwargs: Any,
) -> instructor.Instructor | instructor.AsyncInstructor:
```

Anthropic，AnthropicBedrock，AnthropicVertex 三种客户端分别对应 Anthropic 直连 API，AWS Bedrock 托管服务和 Google Vertex AI 托管服务。每种都有同步和异步两个变体，总共六种组合。这种设计使得用户可以在不同的云平台上使用 Claude，而 Instructor 的上层代码完全不需要修改。

### 模式验证与 Beta API

函数首先验证传入的 `mode` 是否属于 Anthropic 支持的模式集合（第 61-75 行）：

```python
valid_modes = {
    instructor.Mode.ANTHROPIC_JSON,
    instructor.Mode.ANTHROPIC_TOOLS,
    instructor.Mode.ANTHROPIC_REASONING_TOOLS,
    instructor.Mode.ANTHROPIC_PARALLEL_TOOLS,
}
if mode not in valid_modes:
    from ...core.exceptions import ModeError
    raise ModeError(mode=str(mode), provider="Anthropic", valid_modes=[...])
```

与 OpenAI 适配器使用 `assert` 不同，Anthropic 适配器抛出具体的 `ModeError` 异常，提供了更友好的错误信息。这是后来开发的适配器在错误处理上的改进。

`beta` 参数（第 94-97 行）控制是否使用 Anthropic 的 Beta API。当 `beta=True` 时，工厂函数使用 `client.beta.messages.create` 而非 `client.messages.create`。Beta API 通常用于访问尚未正式发布的功能，例如扩展的思维链（extended thinking）或新的工具使用方式。

## 四种 Anthropic 模式

### 模式对比

Anthropic 适配器定义了四种专用模式，注册在 `instructor/providers/anthropic/utils.py` 第 467-484 行的 `ANTHROPIC_HANDLERS` 字典中：

| 模式 | response 处理器 | reask 处理器 | 核心特征 |
|------|---------------|-------------|---------|
| ANTHROPIC_TOOLS | handle_anthropic_tools | reask_anthropic_tools | 强制工具调用 |
| ANTHROPIC_JSON | handle_anthropic_json | reask_anthropic_json | JSON 文本提取 |
| ANTHROPIC_REASONING_TOOLS | handle_anthropic_reasoning_tools | reask_anthropic_tools | 推理 + 自动工具选择 |
| ANTHROPIC_PARALLEL_TOOLS | handle_anthropic_parallel_tools | reask_anthropic_tools | 多工具并行调用 |

这四种模式为什么使用独立的命名空间（`ANTHROPIC_` 前缀）而不复用 OpenAI 的模式名？因为 Anthropic API 的消息格式和工具调用协议与 OpenAI 存在根本差异，强行复用会导致处理器内部充斥着条件分支，降低代码的可维护性。

## handle_anthropic_tools()——工具使用内容块解析

### 系统消息的特殊处理

Anthropic API 不允许在 `messages` 数组中包含 `system` 角色的消息——系统消息必须通过独立的 `system` 参数传递。`handle_anthropic_tools()` 函数（第 264-311 行）的一个核心职责就是完成这种格式转换。

函数首先调用 `extract_system_messages()` 从消息列表中提取所有系统消息，然后通过 `combine_system_messages()` 将它们合并到 `system` 参数中：

```python
system_messages = extract_system_messages(new_kwargs.get("messages", []))
if system_messages:
    new_kwargs["system"] = combine_system_messages(
        new_kwargs.get("system"), system_messages
    )
new_kwargs["messages"] = [
    m for m in new_kwargs.get("messages", []) if m["role"] != "system"
]
```

`extract_system_messages()` 函数（第 80-134 行）不仅处理简单的字符串格式系统消息，还支持 Anthropic 特有的内容块数组格式，并将所有内容统一转换为 `SystemMessage` 类型字典（包含 `type`，`text`，可选的 `cache_control` 字段）。

### 工具 Schema 生成与强制调用

当 `response_model` 不为 `None` 时，函数使用 `generate_anthropic_schema()` 生成 Anthropic 格式的工具描述，并设置 `tool_choice` 为强制调用：

```python
tool_descriptions = generate_anthropic_schema(response_model)
new_kwargs["tools"] = [tool_descriptions]
new_kwargs["tool_choice"] = {
    "type": "tool",
    "name": response_model.__name__,
}
```

注意 OpenAI 的 `tool_choice` 使用 `{"type": "function", "function": {"name": ...}}` 格式，而 Anthropic 使用更扁平的 `{"type": "tool", "name": ...}` 格式。这种差异被封装在各自的处理器中，上层代码无需感知。

## handle_anthropic_json()——JSON 文本提取

### 纯文本 JSON 模式

`handle_anthropic_json()` 函数（第 364-422 行）实现了一种不依赖工具调用的结构化输出方式。它不设置 `tools` 参数，而是通过系统消息注入 JSON Schema，引导 Claude 直接在文本回复中返回 JSON：

```python
json_schema_message = dedent(f"""
    As a genius expert, your task is to understand the content and provide
    the parsed objects in json that match the following json_schema:

    {json.dumps(response_model.model_json_schema(), indent=2, ensure_ascii=False)}

    Make sure to return an instance of the JSON, not the schema itself
""")
new_kwargs["system"] = combine_system_messages(
    new_kwargs.get("system"),
    [{"type": "text", "text": json_schema_message}],
)
```

为什么需要这种模式？在 Claude 早期版本中，工具调用功能尚不成熟，JSON 模式是唯一可靠的结构化输出方式。即使在今天，JSON 模式仍然有其价值——它避免了工具调用的额外开销，对于简单的数据提取任务可能更加高效。

## handle_anthropic_reasoning_tools()——推理工具模式

`handle_anthropic_reasoning_tools()` 函数（第 314-361 行）是对标准工具模式的增强，专为支持 Claude 的扩展推理（extended thinking）功能而设计。

它首先复用 `handle_anthropic_tools()` 的全部逻辑，然后进行两项关键修改：

```python
response_model, new_kwargs = handle_anthropic_tools(response_model, new_kwargs)
# 推理模式不允许强制工具调用
new_kwargs["tool_choice"] = {"type": "auto"}
# 但通过系统消息引导模型使用工具
new_kwargs["system"] = combine_system_messages(
    new_kwargs.get("system"),
    [{"type": "text", "text": "Return only the tool call and no additional text."}],
)
```

为什么推理模式必须使用 `"auto"` 而非强制调用？这是 Anthropic API 的限制——当启用扩展推理时，API 不支持 `tool_choice` 的 `"tool"` 类型。因此，适配器通过系统消息提示来"软性"引导模型始终调用工具，而非"硬性"强制。这是一种优雅的降级策略。

## reask_anthropic_tools()——错误反馈格式化

### 工具结果的错误标记

`reask_anthropic_tools()` 函数（第 137-195 行）是 Anthropic 适配器与 OpenAI 适配器差异最大的部分之一。OpenAI 使用 `role: "tool"` 消息反馈错误，而 Anthropic 使用 `tool_result` 类型的内容块，并通过 `is_error: true` 标记这是一个错误结果：

```python
reask_msgs.append({
    "role": "user",
    "content": [{
        "type": "tool_result",
        "tool_use_id": tool_use_id,
        "content": f"Validation Error found:\n{exception}\n...",
        "is_error": True,
    }],
})
```

注意消息角色是 `"user"` 而非 `"tool"`——这是 Anthropic API 的要求。工具调用结果必须作为 `user` 消息的一个内容块返回，而不是作为独立角色。这种差异体现了两家公司在对话模型设计上的不同哲学：OpenAI 将工具视为独立角色，Anthropic 将工具结果视为用户输入的一部分。

### 流式响应的降级处理

与 OpenAI 适配器类似，当检测到响应不是 `anthropic.types.Message` 实例时（通常是流式响应），函数退化为简单的用户消息格式：

```python
from anthropic.types import Message
if not isinstance(response, Message):
    kwargs["messages"].append({
        "role": "user",
        "content": "Validation Error found:\n..."
    })
    return kwargs
```

## 消息格式差异：内容块 vs 字符串

OpenAI 和 Anthropic 之间最根本的差异在于消息内容的表示方式。OpenAI 的 assistant 消息内容通常是一个字符串，而 Anthropic 的消息内容是一个内容块数组，其中每个块有自己的类型：

| 特征 | OpenAI | Anthropic |
|------|--------|-----------|
| 消息内容格式 | 字符串或内容数组 | 内容块数组 |
| 工具调用位置 | `message.tool_calls` 数组 | `content` 中的 `tool_use` 块 |
| 系统消息 | `messages` 数组中的 `system` 角色 | 独立的 `system` 参数 |
| 工具结果角色 | `role: "tool"` | `role: "user"` + `tool_result` 块 |
| 错误标记 | 无专用标记 | `is_error: true` |

`combine_system_messages()` 函数（第 23-77 行）处理了系统消息合并时的四种类型组合（字符串+字符串，列表+列表，字符串+列表，列表+字符串），确保无论输入格式如何，都能正确合并。这种细致的类型处理反映了 Anthropic API 的复杂性——同一个参数可能接受多种格式。

## handle_anthropic_parallel_tools()——并行工具调用

`handle_anthropic_parallel_tools()` 函数（第 425-463 行）使用 `AnthropicParallelModel`（区别于 OpenAI 的 `ParallelModel`）来处理并行工具调用。与 OpenAI 版本类似，它也不支持流式传输，并将 `tool_choice` 设置为 `"auto"`：

```python
new_kwargs["tools"] = handle_anthropic_parallel_model(response_model)
new_kwargs["tool_choice"] = {"type": "auto"}
```

使用独立的 `AnthropicParallelModel` 而非复用 `ParallelModel` 是因为两家 API 在工具 schema 格式和响应解析逻辑上都有差异，共享模型会引入不必要的耦合。

## 本章小结

本章详细分析了 Anthropic 适配器的实现。`from_anthropic()` 工厂函数支持六种客户端变体（直连，Bedrock，Vertex 各有同步和异步版本），并通过 `beta` 参数控制 Beta API 的访问。四种 Anthropic 模式（ANTHROPIC_TOOLS，ANTHROPIC_JSON，ANTHROPIC_REASONING_TOOLS，ANTHROPIC_PARALLEL_TOOLS）各自有独立的处理器，封装了 Anthropic API 与 OpenAI API 之间的根本性差异。系统消息的独立参数化，`tool_result` 内容块格式，以及 `is_error` 错误标记——这些细节都被适配器层完全屏蔽，使上层的重试循环和验证逻辑能够统一运作。Anthropic 适配器的存在证明了 Instructor 的供应商抽象层并非简单的接口包装，而是对不同 API 哲学的深度适配。
