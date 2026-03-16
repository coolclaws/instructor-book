# 第 9 章：Reask 重问与纠错

> 当 LLM 返回了格式不合规的 JSON 或字段校验失败的数据，最直觉的做法是重新调用一次。但 Instructor 做得更聪明——它把验证错误的详细信息"喂"回给 LLM，让模型知道哪里出了错、应该如何修正。这种"重问"（Reask）策略是 Instructor 实现自动纠错的关键环节。本章将深入分析 OpenAI 和 Anthropic 两个典型 Provider 的 reask 实现，理解为什么 reask 必须是 Mode 特定的。

## Reask 的核心理念

### 从"盲目重试"到"带反馈重试"

传统的重试机制只是简单地重复执行相同的请求，寄希望于 LLM 的随机性能产生不同的结果。Reask 的核心创新在于**将验证错误作为上下文反馈**——把上一次失败的原因告诉 LLM，让它"看到"自己的错误并有针对性地修正。

这个反馈闭环的流程是：LLM 生成响应 -> Pydantic 验证失败 -> 错误信息格式化为消息 -> 追加到对话历史 -> 重新调用 LLM。每次重试都携带了前次失败的完整上下文，使得 LLM 能够逐步收敛到正确的输出。

### 为什么 reask 必须是 Mode 特定的

不同的 Provider 有完全不同的消息格式要求。OpenAI 的 Tools 模式需要 `role: "tool"` 的消息来回复工具调用，Anthropic 需要 `tool_result` 类型的内容块，而 JSON 模式则只需要一个普通的 `user` 消息。如果用错了格式，API 会直接报错。

因此，每种 Mode 都有自己专属的 reask 函数。`handle_reask_kwargs()` 作为分发器（详见第 8 章），根据当前 Mode 选择正确的 reask 实现。

## handle_reask_kwargs 分发器

### 分发与异常丰富化

`handle_reask_kwargs()` 定义在 `instructor/processing/response.py` 第 528-697 行。在分发之前，它首先对异常进行丰富化处理：

```python
# instructor/processing/response.py 第 636-638 行
exception = InstructorError.from_exception(
    exception, failed_attempts=failed_attempts
)
```

`InstructorError.from_exception()` 将原始的 `ValidationError` 或 `JSONDecodeError` 包装为 `InstructorError` 实例，并附加 `failed_attempts` 列表。当这个丰富化后的异常被传递给 reask 函数时，其 `__str__()` 方法会输出包含所有历史失败尝试的结构化信息（使用 Jinja2 模板渲染，定义在 `instructor/core/exceptions.py` 第 76-100 行）。

这意味着 LLM 在重试时不仅能看到最新的错误，还能看到之前每次尝试的错误和响应——这为模型提供了更丰富的纠错线索。

### REASK_HANDLERS 映射表

分发通过一张字典完成（第 641-692 行），覆盖了所有支持的 Mode：

```python
# instructor/processing/response.py 第 641-697 行
REASK_HANDLERS = {
    Mode.TOOLS_STRICT: reask_tools,
    Mode.TOOLS: reask_tools,
    Mode.ANTHROPIC_TOOLS: reask_anthropic_tools,
    Mode.ANTHROPIC_REASONING_TOOLS: reask_anthropic_tools,
    Mode.ANTHROPIC_JSON: reask_anthropic_json,
    Mode.GEMINI_TOOLS: reask_gemini_tools,
    # ... 其余模式
}

if mode in REASK_HANDLERS:
    return REASK_HANDLERS[mode](kwargs_copy, response, exception)
else:
    return reask_default(kwargs_copy, response, exception)
```

未知 Mode 回退到 `reask_default`，这是一个安全的降级策略。

## OpenAI Tools 模式的 Reask

### reask_tools 的实现

`reask_tools()` 定义在 `instructor/providers/openai/utils.py` 第 62-103 行，处理 OpenAI Tools 模式下的验证失败重试。

```python
# instructor/providers/openai/utils.py 第 62-103 行
def reask_tools(kwargs, response, exception, failed_attempts=None):
    kwargs = kwargs.copy()

    if _is_stream_response(response):
        kwargs["messages"].append({
            "role": "user",
            "content": f"Validation Error found:\n{exception}\n"
                       "Recall the function correctly, fix the errors",
        })
        return kwargs

    reask_msgs = [dump_message(response.choices[0].message)]
    for tool_call in response.choices[0].message.tool_calls:
        reask_msgs.append({
            "role": "tool",
            "tool_call_id": tool_call.id,
            "name": tool_call.function.name,
            "content": f"Validation Error found:\n{exception}\n"
                       "Recall the function correctly, fix the errors",
        })
    kwargs["messages"].extend(reask_msgs)
    return kwargs
```

这段代码的精妙之处在于**模拟了一次完整的工具调用对话**。首先，将 LLM 的原始 assistant 消息（包含 `tool_calls`）追加到对话历史中（通过 `dump_message` 序列化）。然后，为每个 tool_call 生成一条 `role: "tool"` 的响应消息，内容是验证错误详情。

这样做的效果是：从 LLM 的视角看，它之前发起了一次工具调用，但工具返回了错误信息。这完全符合 OpenAI 对话 API 的消息协议，LLM 会自然地理解"上次调用出错了，需要修正参数后重试"。

### 流式响应的降级处理

第 78-88 行处理流式响应（`Stream` 对象没有 `choices` 属性）的情况。此时无法提取具体的 `tool_call_id`，只能退化为一条普通的 `user` 消息。虽然纠错效果不如完整的工具响应格式，但至少不会因为访问不存在的属性而崩溃。

## OpenAI JSON 模式的 Reask

### reask_md_json 的简洁实现

`reask_md_json()` 定义在 `instructor/providers/openai/utils.py` 第 151-184 行，处理 JSON、MD_JSON 和 JSON_SCHEMA 三种模式：

```python
# instructor/providers/openai/utils.py 第 175-183 行
reask_msgs = [dump_message(response.choices[0].message)]
reask_msgs.append({
    "role": "user",
    "content": f"Correct your JSON ONLY RESPONSE, based on the following errors:\n{exception}",
})
kwargs["messages"].extend(reask_msgs)
```

与 Tools 模式不同，JSON 模式不涉及工具调用协议，因此只需追加一条 `user` 消息请求 LLM 修正 JSON 输出即可。提示语 "Correct your JSON ONLY RESPONSE" 明确告诉 LLM 只需修正 JSON 格式，不要改变输出方式。

## Anthropic Tools 模式的 Reask

### reask_anthropic_tools 的特殊格式

`reask_anthropic_tools()` 定义在 `instructor/providers/anthropic/utils.py` 第 137-195 行。Anthropic 的消息格式与 OpenAI 有显著差异：

```python
# instructor/providers/anthropic/utils.py 第 165-194 行
assistant_content = []
tool_use_id = None
for content in response.content:
    assistant_content.append(content.model_dump())
    if content.type == "tool_use":
        tool_use_id = content.id

reask_msgs = [{"role": "assistant", "content": assistant_content}]
if tool_use_id is not None:
    reask_msgs.append({
        "role": "user",
        "content": [{
            "type": "tool_result",
            "tool_use_id": tool_use_id,
            "content": f"Validation Error found:\n{exception}\n"
                       "Recall the function correctly, fix the errors",
            "is_error": True,
        }],
    })
```

三个关键差异：

| 维度 | OpenAI | Anthropic |
|------|--------|-----------|
| 错误消息角色 | `role: "tool"` | `role: "user"` + `type: "tool_result"` |
| 错误标记 | 无 | `"is_error": True` |
| 内容结构 | 纯字符串 | 内容块列表 |

Anthropic 要求工具结果以 `tool_result` 内容块的形式出现在 `user` 消息中，而非使用独立的 `tool` 角色。`is_error: True` 标记明确告诉 Claude 这是一个错误结果，帮助模型区分正常的工具返回和错误反馈。

### 无工具调用的降级

第 187-193 行处理了 LLM 没有发起工具调用的异常情况。此时 `tool_use_id` 为 `None`，reask 消息退化为普通文本，提示 "Validation Error due to no tool invocation"。这种情况通常发生在 LLM "忘记"调用工具、只返回了文本响应时。

## Anthropic JSON 模式的 Reask

### reask_anthropic_json 的文本提取

`reask_anthropic_json()` 定义在 `instructor/providers/anthropic/utils.py` 第 198-240 行。它需要从 Anthropic 的响应中提取文本内容，处理 `ThinkingBlock` 等非文本内容块的干扰：

```python
# instructor/providers/anthropic/utils.py 第 227-233 行
text_blocks = [c for c in response.content if c.type == "text"]
if not text_blocks:
    text_content = "No text content found in response"
else:
    text_content = text_blocks[-1].text
```

使用最后一个文本块（`text_blocks[-1]`）是因为在有 thinking 功能的模型中，推理内容在前、最终输出在后。提取到的文本被包含在 reask 消息中，让 LLM 看到自己上次的 JSON 输出以及对应的错误。

## reask_default：通用降级方案

### 最简单的错误反馈

`reask_default()` 定义在 `instructor/providers/openai/utils.py` 第 187-224 行，是所有未被显式映射的 Mode 的兜底方案：

```python
# instructor/providers/openai/utils.py 第 213-223 行
reask_msgs = [dump_message(response.choices[0].message)]
reask_msgs.append({
    "role": "user",
    "content": f"Recall the function correctly, fix the errors, "
               f"exceptions found\n{exception}",
})
kwargs["messages"].extend(reask_msgs)
```

它不假设任何特定的工具调用协议，只是简单地追加一条用户消息要求 LLM 修正错误。虽然不如 Mode 特定的 reask 函数高效，但作为降级方案足够安全。

## 反馈闭环的完整链路

### 从 retry.py 到 reask 再回到 LLM

让我们追踪一次完整的纠错流程。在 `retry_sync()`（`instructor/core/retry.py` 第 207-250 行）中，当 `process_response()` 抛出 `ValidationError` 时：

1. 第 213 行发射 `parse:error` 事件通知 Hooks 监听者
2. 第 216-222 行创建 `FailedAttempt` 记录本次失败
3. 第 243-249 行调用 `handle_reask_kwargs()` 修改 kwargs
4. 第 250 行 `raise e` 触发 Tenacity 的下一次重试
5. 下一次迭代使用修改后的 kwargs 重新调用 LLM

关键点在于第 3 步：`handle_reask_kwargs()` 返回的修改后 kwargs 会**替换**原始的 kwargs 变量（第 243 行的赋值），因此下一次 LLM 调用会携带完整的错误反馈历史。随着重试次数增加，`messages` 列表不断增长，LLM 能看到越来越多的纠错上下文。

### 错误信息的结构化呈现

由于异常在 `handle_reask_kwargs()` 中被 `InstructorError.from_exception()` 丰富化，传递给 LLM 的错误信息不仅包含当前错误，还包含以 XML 标签组织的历史失败记录（`<failed_attempts>` 标签包裹），包括每次尝试的异常信息和 LLM 响应。这种结构化的错误呈现帮助 LLM 识别重复模式并避免犯同样的错误。

## 本章小结

Reask 是 Instructor 实现"智能重试"的核心机制，它将验证错误转化为 LLM 可理解的对话上下文。`handle_reask_kwargs()` 作为分发器，根据 Mode 选择对应的 reask 实现：OpenAI Tools 模式模拟完整的工具调用-响应协议，Anthropic Tools 模式使用 `tool_result` 内容块加 `is_error` 标记，JSON 模式则简单追加用户消息。reask 必须是 Mode 特定的，因为不同 Provider 的消息格式协议各不相同。异常丰富化机制通过 `InstructorError.from_exception()` 为每次重试注入完整的失败历史，使 LLM 能够从之前的错误中学习。这种"带反馈的重试"策略，是 Instructor 区别于简单重试框架的关键创新。
