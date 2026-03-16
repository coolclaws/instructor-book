# 第 5 章：Patch 猴子补丁机制

> 猴子补丁（Monkey Patching）在软件工程中常被视为"不得已的手段"，但 Instructor 将其提升为一种优雅的核心架构模式。`patch()` 函数是整个库的心脏——它将任意 LLM 客户端的 `create` 函数包装成一条完整的处理管线，注入结构化输出解析、重试、缓存和模板处理能力，而用户几乎感受不到包装的存在。

## patch() 函数签名与重载

### 四种调用方式

`patch()` 函数定义在 `instructor/core/patch.py` 第 117-121 行，通过四个 `@overload` 声明（第 89-114 行）支持四种不同的调用方式：

| 重载 | 参数 | 返回类型 | 场景 |
|------|------|----------|------|
| 第 1 个（第 89 行） | `client: OpenAI` | `OpenAI` | 直接补丁同步客户端 |
| 第 2 个（第 96 行） | `client: AsyncOpenAI` | `AsyncOpenAI` | 直接补丁异步客户端 |
| 第 3 个（第 103 行） | `create: Callable` | `InstructorChatCompletionCreate` | 包装同步函数 |
| 第 4 个（第 110 行） | `create: Awaitable` | `InstructorChatCompletionCreate` | 包装异步函数 |

前两种重载直接修改客户端对象的 `chat.completions.create` 方法，后两种返回一个新的包装函数。在 `from_openai()` 工厂函数中，实际使用的是后两种方式——传入 `create` 函数，获得包装后的函数再传给 Instructor 构造函数。

### 同步/异步自动检测

`patch()` 的实际实现（第 117-290 行）首先确定要包装的原始函数，然后通过 `is_async()` 工具函数自动检测它是同步还是异步的：

```python
def patch(client=None, create=None, mode=Mode.TOOLS):
    if create is not None:
        func = create
    elif client is not None:
        func = client.chat.completions.create
    else:
        raise ValueError("Either client or create must be provided")

    func_is_async = is_async(func)
```

第 136-143 行的这段逻辑体现了 `patch()` 的双重性：既可以接受客户端对象（自动提取 create 函数），也可以直接接受 create 函数。这种灵活性是支持 LiteLLM 等非标准客户端的基础。

## 处理管线详解

### 管线全貌

`new_create_sync`（第 215-282 行）和 `new_create_async`（第 146-212 行）是 patch 生成的两个包装函数，它们实现了完全相同的处理管线，唯一区别是同步与异步。管线的六个阶段如下：

```
用户调用 create()
  → 缓存查找
    → handle_response_model()（schema 生成）
      → handle_templating()（模板渲染）
        → retry_sync/retry_async()（重试 + API 调用 + 响应解析）
          → 缓存存储
            → 返回结果
```

### 第一阶段：缓存查找

在 `new_create_sync` 第 228-256 行，管线首先处理缓存逻辑：

```python
from ..cache import BaseCache, make_cache_key, load_cached_response

cache: BaseCache | None = kwargs.pop("cache", None)
cache_ttl_raw = kwargs.pop("cache_ttl", None)
cache_ttl: int | None = cache_ttl_raw if isinstance(cache_ttl_raw, int) else None
```

缓存对象和 TTL 从 `kwargs` 中弹出（而非保留），因为它们不应该被传递给底层 API。缓存查找发生在 `handle_response_model()` 之后（第 244-256 行），因为缓存键需要包含处理后的消息和模式信息：

```python
if cache is not None and response_model is not None:
    key = make_cache_key(
        messages=new_kwargs.get("messages") or new_kwargs.get("contents"),
        model=new_kwargs.get("model"),
        response_model=response_model,
        mode=mode.value if hasattr(mode, "value") else str(mode),
    )
    obj = load_cached_response(cache, key, response_model)
    if obj is not None:
        return obj
```

缓存键的组成包含消息内容、模型名称、响应模型类型和模式值，确保了缓存的精确匹配。

### 第二阶段：Schema 生成与模板处理

第 238-242 行执行了两个关键的预处理步骤：

```python
context = handle_context(context, validation_context)

response_model, new_kwargs = handle_response_model(
    response_model=response_model, mode=mode, **kwargs
)
new_kwargs = handle_templating(new_kwargs, mode=mode, context=context)
```

`handle_context()`（第 61-86 行）处理 `context` 和 `validation_context` 的合并。`validation_context` 是旧版 API，现已废弃，如果用户同时提供两者会抛出错误。`handle_response_model()` 根据当前 mode 将 Pydantic 模型转换为对应的 API schema 格式（详见第 6 章）。`handle_templating()` 处理消息模板中的变量替换。

### 第三阶段：重试与 API 调用

第 258-268 行将实际的 API 调用委托给重试层：

```python
response = retry_sync(
    func=func,
    response_model=response_model,
    context=context,
    max_retries=max_retries,
    args=args,
    kwargs=new_kwargs,
    strict=strict,
    mode=mode,
    hooks=hooks,
)
```

`retry_sync` 内部使用 `tenacity` 库实现重试逻辑，包含 API 调用、响应解析和验证错误时的 reask 处理。Hooks 也在这一层被触发——`completion:kwargs`、`completion:response`、`completion:error` 和 `completion:last_attempt` 事件分别在调用前、成功后、错误时和最后一次重试时触发。

### 第四阶段：缓存存储

第 271-282 行在成功获取响应后存储缓存：

```python
if cache is not None and response_model is not None:
    try:
        from pydantic import BaseModel as _BM
        if isinstance(response, _BM):
            from ..cache import store_cached_response
            store_cached_response(cache, key, response, ttl=cache_ttl)
    except ModuleNotFoundError:
        pass
```

只有 Pydantic BaseModel 实例才会被缓存——流式响应、原始响应等不可序列化的结果会被跳过。`try/except ModuleNotFoundError` 是一种防御性编程，确保在缓存依赖不可用时不会中断主流程。

## 同步与异步包装函数

### 对称的设计

`new_create_async`（第 146-212 行）和 `new_create_sync`（第 215-282 行）几乎是逐行对称的。两者的核心差异只有两处：

```python
# 异步版本（第 188 行）
response = await retry_async(func=func, ...)

# 同步版本（第 258 行）
response = retry_sync(func=func, ...)
```

以及方法签名中的 `max_retries` 类型——异步版本接受 `AsyncRetrying`，同步版本接受 `Retrying`。

第 284 行根据检测结果选择对应的包装函数：

```python
new_create = new_create_async if func_is_async else new_create_sync
```

### 闭包捕获 mode

一个容易忽略但至关重要的细节是：`mode` 参数通过闭包被捕获到 `new_create_sync` 和 `new_create_async` 中。这意味着一旦 `patch()` 被调用，mode 就被固定在包装函数内部。用户后续调用 `create()` 时不需要再传入 mode——它已经是包装函数"记住"的上下文了。

## 客户端补丁 vs 函数返回

### 两种返回路径

`patch()` 的最后几行（第 286-290 行）决定了返回方式：

```python
if client is not None:
    client.chat.completions.create = new_create
    return client
else:
    return new_create
```

当传入 `client` 时，直接修改客户端对象的 `create` 方法并返回同一个客户端——这是经典的猴子补丁。当传入 `create` 函数时，返回包装后的新函数——这更接近装饰器模式。

在实际使用中，`from_openai()` 总是走"函数返回"路径（传入 `create` 参数），然后将返回的函数传给 Instructor 构造函数。直接传入 `client` 的方式是为了兼容早期 API 而保留的。

## context 与 validation_context 的合并

### 渐进式废弃

`handle_context()`（第 61-86 行）展示了 Instructor 如何管理 API 演进：

```python
def handle_context(context=None, validation_context=None):
    if context is not None and validation_context is not None:
        raise ConfigurationError(
            "Cannot provide both 'context' and 'validation_context'."
        )
    if validation_context is not None and context is None:
        warnings.warn(
            "'validation_context' is deprecated. Use 'context' instead.",
            DeprecationWarning, stacklevel=2,
        )
        context = validation_context
    return context
```

同时提供两者会直接报错（而非静默选择一个），这是一个明确的设计决策——宁可让用户立即看到错误，也不要产生难以调试的隐式行为。

## 为什么选择猴子补丁而非继承

### 组合优于继承的实践

一个合理的替代方案是创建 `InstructorOpenAI(openai.OpenAI)` 这样的子类。但 Instructor 选择猴子补丁有三个原因：

第一是**提供商无关性**。Instructor 需要支持 OpenAI、Anthropic、Cohere、Mistral 等十多个提供商的客户端，它们没有共同的基类。如果用继承，需要为每个提供商写一个子类，工作量巨大且难以维护。

第二是**函数级别的灵活性**。`patch()` 可以包装任意函数，不仅限于客户端方法。LiteLLM 的 `completion()` 函数、自定义的 API 封装函数都可以被 patch。这种灵活性是继承模式无法提供的。

第三是**用户代码的最小侵入**。猴子补丁让用户的现有代码几乎不需要修改——只需在客户端创建后加一行 `patch()` 调用或使用 `from_openai()` 工厂函数。用户已有的类型标注、IDE 补全和其他工具链都能继续工作。

### apatch() 的废弃

`instructor/core/patch.py` 第 293-313 行定义了 `apatch()` 函数，它现在只是 `patch()` 的一个带废弃警告的别名。早期版本中需要分别使用 `patch()` 和 `apatch()` 处理同步和异步客户端，但 `is_async()` 自动检测机制的引入消除了这个需求。

## 本章小结

`patch()` 函数是 Instructor 的核心引擎，它通过猴子补丁机制将任意 LLM 创建函数包装为一条完整的处理管线。管线依次经过缓存查找、Schema 生成、模板处理、重试调用和缓存存储五个阶段。同步与异步包装函数通过对称设计和自动检测实现了统一的接口。`mode` 通过闭包捕获被固定在包装函数中，贯穿整个调用生命周期。选择猴子补丁而非继承，是为了实现提供商无关性、函数级灵活性和对用户代码的最小侵入。
