# 第 7 章：Retry 重试机制

> 在 LLM 应用中，模型输出并非总是完美的——JSON 格式可能残缺，字段校验可能失败，甚至 API 本身可能超时。Instructor 没有自己造轮子，而是选择了 Python 生态中久经考验的 Tenacity 库来构建重试机制。本章将深入分析 `retry.py` 的设计，理解重试流程如何与 Hooks 事件、响应处理、Reask 纠错三大子系统协同工作，形成一个完整的"自动修复"闭环。

## 为什么选择 Tenacity

### 重试不是简单的 for 循环

初看 retry 逻辑，你可能会想：捕获异常、重新调用、计数器加一——用一个 `for` 循环就能搞定。但实际生产环境的需求远比这复杂：需要支持次数限制与时间限制的组合、指数退避策略、自定义停止条件、异步协程重试等。Tenacity 恰好覆盖了所有这些场景，并且 API 设计优雅，支持通过 `|` 运算符组合停止条件。

与其自己维护一套重试框架，不如站在巨人的肩膀上。这正是 Instructor 的设计哲学——专注于结构化输出的核心价值，将通用基础设施委托给成熟的第三方库。

## 核心函数：retry_sync 与 retry_async

### 同步重试入口

`retry_sync()` 是同步调用的重试入口，定义在 `instructor/core/retry.py` 第 143-296 行。它的函数签名揭示了重试所需的全部上下文：

```python
# instructor/core/retry.py 第 143-153 行
def retry_sync(
    func: Callable[T_ParamSpec, T_Retval],
    response_model: type[T_Model] | None,
    args: Any,
    kwargs: Any,
    context: dict[str, Any] | None = None,
    max_retries: int | Retrying = 1,
    strict: bool | None = None,
    mode: Mode = Mode.TOOLS,
    hooks: Hooks | None = None,
) -> T_Model | None:
```

参数 `func` 是底层的 LLM 调用函数（如 `openai.chat.completions.create`），`response_model` 是目标 Pydantic 模型，`max_retries` 控制最大重试次数，`hooks` 用于事件通知。默认 `max_retries=1` 意味着只执行一次、不重试——这是一个安全的默认值。

### 异步重试入口

`retry_async()` 定义在第 299-453 行，与同步版本结构几乎完全对称。关键区别在于：使用 `async for attempt in max_retries` 迭代（第 344 行），调用 `await func()` 和 `await process_response_async()`。这种对称设计使得两个函数共享同一套重试逻辑，降低了维护成本。

## 重试配置：initialize_retrying

### 停止条件的组合

`initialize_retrying()` 函数（第 48-88 行）负责将用户传入的 `max_retries` 参数转化为 Tenacity 的 `Retrying` 或 `AsyncRetrying` 对象：

```python
# instructor/core/retry.py 第 64-81 行
if isinstance(max_retries, int):
    stop_conditions = [stop_after_attempt(max_retries)]
    if timeout is not None:
        stop_conditions.append(stop_after_delay(timeout))

    # 使用 | 运算符组合停止条件（OR 逻辑）
    stop_condition = stop_conditions[0]
    for condition in stop_conditions[1:]:
        stop_condition = stop_condition | condition

    if is_async:
        max_retries = AsyncRetrying(stop=stop_condition)
    else:
        max_retries = Retrying(stop=stop_condition)
```

这里有一个精妙的设计：`stop_after_attempt` 和 `stop_after_delay` 通过 `|` 运算符组合，表示"任意一个条件满足就停止"。例如设置 `max_retries=5` 且 `timeout=30`，则最多重试 5 次或总耗时超过 30 秒时停止，取先到者。

### 灵活的参数类型

`max_retries` 参数支持两种类型：

| 参数类型 | 行为 | 适用场景 |
|---------|------|---------|
| `int` | 自动创建 Retrying 对象 | 简单场景，只需控制次数 |
| `Retrying` / `AsyncRetrying` | 直接使用用户自定义对象 | 需要指数退避等高级策略 |

当用户传入自定义的 Tenacity 对象时，可以完全控制重试的 wait、stop、retry 等策略，这为高级用户提供了极大的灵活性。

## 重试流程详解

### 核心循环的五个阶段

以 `retry_sync()` 为例，每次重试迭代经历以下阶段：

**第一阶段：发射请求事件。** 在第 192 行，调用 `hooks.emit_completion_arguments()` 通知所有监听者即将发起 LLM 请求。这为日志记录和请求变换提供了切入点。

**第二阶段：调用 LLM。** 第 193 行执行 `response = func(*args, **kwargs)`，这是实际的 API 调用。

**第三阶段：处理响应。** 第 194 行发射 `completion:response` 事件，然后第 195-196 行累加 token 用量，最后第 199-206 行调用 `process_response()` 将原始响应解析为 Pydantic 模型。

**第四阶段：验证失败处理。** 如果 `process_response()` 抛出 `ValidationError` 或 `JSONDecodeError`（第 207-211 行），流程进入错误处理分支——发射 `parse:error` 事件、记录失败尝试、调用 `handle_reask_kwargs()` 修改请求参数以包含错误反馈，然后重新抛出异常触发 Tenacity 的下一次重试。

**第五阶段：非验证错误处理。** 第 251-282 行处理 API 错误、网络超时等非验证类异常，发射 `completion:error` 事件后同样触发重试。

### 验证错误与非验证错误的区别

代码中有两个独立的 `except` 分支，这种区分不是偶然的：

```python
# instructor/core/retry.py 第 207-211 行（验证错误）
except (ValidationError, JSONDecodeError, InstructorValidationError) as e:
    hooks.emit_parse_error(e)      # 发射 parse:error
    # ... 调用 handle_reask_kwargs 修改请求
```

```python
# instructor/core/retry.py 第 251-254 行（非验证错误）
except Exception as e:
    hooks.emit_completion_error(e)  # 发射 completion:error
    # ... 不调用 handle_reask_kwargs
```

验证错误会触发 Reask 流程——将错误信息格式化后追加到对话历史中，让 LLM "看到"自己的错误并纠正。而非验证错误（如网络超时）不会修改请求参数，因为错误不在 LLM 的输出上。

## 状态追踪

### Token 用量累加

`initialize_usage()` 函数（第 91-119 行）根据 Mode 创建不同的用量对象。OpenAI 模式使用 `CompletionUsage`，Anthropic 模式使用 `AnthropicUsage`。每次重试后，`update_total_usage()` 将本次调用的 token 消耗累加到 `total_usage` 中，确保即使经历多次重试，最终的用量统计也是完整准确的。

### FailedAttempt 记录

每次失败都会创建一个 `FailedAttempt` 命名元组（定义在 `instructor/core/exceptions.py` 第 103-133 行）：

```python
# instructor/core/exceptions.py 第 103-133 行
class FailedAttempt(NamedTuple):
    attempt_number: int
    exception: Exception
    completion: Any | None = None
```

三个字段分别记录：尝试序号、导致失败的异常、以及 LLM 返回的原始响应。`NamedTuple` 的选择让每条记录不可变且内存高效。这些记录不仅用于最终的错误报告，还会传递给 `handle_reask_kwargs()`，使得 Reask 纠错可以参考完整的失败历史。

## InstructorRetryException：重试耗尽的终点

### 异常包装的设计

当 Tenacity 的重试耗尽时，会抛出 `RetryError`。`retry_sync()` 在第 283-296 行捕获它，然后包装为 `InstructorRetryException`：

```python
# instructor/core/retry.py 第 283-296 行
except RetryError as e:
    raise InstructorRetryException(
        e.last_attempt._exception,
        last_completion=response,
        n_attempts=attempt.retry_state.attempt_number,
        messages=extract_messages(kwargs),
        create_kwargs=kwargs,
        total_usage=total_usage,
        failed_attempts=failed_attempts,
    ) from e
```

`InstructorRetryException`（定义在 `instructor/core/exceptions.py` 第 188-255 行）包含了调试所需的全部信息：最后一次 LLM 响应、总尝试次数、完整的请求参数、累计 token 用量、以及所有失败记录。`from e` 保留了完整的异常链，便于追溯问题根源。

### 最后一次尝试的特殊处理

在每次错误处理中，代码都会检测当前是否为最后一次尝试（第 225-241 行）。如果是，会额外发射 `completion:last_attempt` 事件。这为用户提供了一个"最后的机会"——可以在所有重试耗尽前执行降级逻辑或告警通知。

## 辅助函数

### extract_messages 的兼容性

`extract_messages()` 函数（第 122-140 行）处理不同 Provider 的消息格式差异。OpenAI 使用 `messages` 键，Gemini 使用 `contents`，Cohere 使用 `chat_history`。这个小函数体现了 Instructor 在多 Provider 支持上的细致考量。

## 本章小结

Instructor 的重试机制建立在 Tenacity 之上，通过 `retry_sync()` 和 `retry_async()` 两个核心函数实现同步和异步重试。`initialize_retrying()` 将简单的整数参数转化为功能丰富的 Tenacity 配置，支持次数限制与时间限制的 OR 组合。重试循环中，验证错误会触发 Reask 纠错流程（修改请求参数让 LLM 自我纠正），非验证错误则直接重试。`FailedAttempt` 命名元组记录每次失败的完整上下文，最终在 `InstructorRetryException` 中汇总呈现。选择 Tenacity 而非自建重试逻辑，既减少了代码维护负担，又为高级用户保留了完全自定义重试策略的能力。
