# 第 4 章：Instructor 客户端

> Instructor 客户端是用户与整个库交互的门面。它不直接调用 LLM API，而是将用户的结构化输出请求转化为底层 patch 管线能理解的调用。理解 `Instructor` 和 `AsyncInstructor` 两个类的设计，就是理解这个库如何在类型安全、异步支持和可扩展性之间取得平衡。

## Instructor 类的核心属性

### 六个关键属性

在 `instructor/core/client.py` 第 212-218 行，Instructor 类声明了六个核心属性：

```python
class Instructor:
    client: Any | None
    create_fn: Callable[..., Any]
    mode: instructor.Mode
    default_model: str | None = None
    provider: Provider
    hooks: Hooks
```

`client` 保存原始的 LLM 客户端对象（如 `openai.OpenAI` 实例），允许为 `None` 是因为像 LiteLLM 这样的库使用函数而非客户端对象。`create_fn` 是经过 `patch()` 包装后的创建函数，它才是真正执行 API 调用的核心。`mode` 决定了请求格式和响应解析策略（详见第 3 章）。`provider` 标识提供商类型，用于 `from_openai()` 中的模式验证。`hooks` 是事件钩子容器，支持在调用生命周期的各个节点注入自定义逻辑。

### 构造函数与模式验证

`__init__` 方法（第 220-244 行）不仅初始化属性，还执行了两项重要的验证逻辑：

```python
def __init__(self, client, create, mode=instructor.Mode.TOOLS,
             provider=Provider.OPENAI, hooks=None, **kwargs):
    self.client = client
    self.create_fn = create
    self.mode = mode
    if mode == instructor.Mode.FUNCTIONS:
        instructor.Mode.warn_mode_functions_deprecation()
    self.kwargs = kwargs
    self.provider = provider
    self.hooks = hooks or Hooks()
```

首先是 FUNCTIONS 模式的废弃警告触发（第 232-233 行）。其次是对 Responses API 模式的特殊处理（第 239-244 行）——当 mode 为 `RESPONSES_TOOLS` 或 `RESPONSES_TOOLS_WITH_INBUILT_TOOLS` 时，要求 client 必须是 OpenAI 客户端实例，并创建 `Response` 辅助对象。`**kwargs` 被存储为实例属性，用于后续的默认参数合并。

## create() 方法与类型安全

### 四重 @overload 声明

`create()` 方法是 Instructor 最核心的公开接口。在 `instructor/core/client.py` 第 306-385 行，它使用了四个 `@overload` 声明来提供精确的类型推断：

| 重载 | self 类型 | response_model | 返回类型 |
|------|-----------|----------------|----------|
| 第 1 个（第 307 行） | `AsyncInstructor` | `type[T]` | `Awaitable[T]` |
| 第 2 个（第 320 行） | `Self` | `type[T]` | `T` |
| 第 3 个（第 333 行） | `AsyncInstructor` | `None` | `Awaitable[Any]` |
| 第 4 个（第 346 行） | `Self` | `None` | `Any` |

这种设计的精妙之处在于：类型检查器可以根据调用者的类型（同步 vs 异步）和 `response_model` 是否为 `None`，自动推断出正确的返回类型。用户无需手动标注类型，IDE 就能提供准确的补全和类型检查。

### 实际实现

第 358-385 行是 `create()` 的真正实现。它做了三件事：

```python
def create(self, response_model, messages, max_retries=3,
           validation_context=None, context=None, strict=True,
           hooks=None, **kwargs):
    kwargs = self.handle_kwargs(kwargs)
    combined_hooks = self.hooks
    if hooks is not None:
        combined_hooks = self.hooks + hooks
    return self.create_fn(
        response_model=response_model, messages=messages,
        max_retries=max_retries, validation_context=validation_context,
        context=context, strict=strict, hooks=combined_hooks, **kwargs,
    )
```

第一步是合并默认参数（`handle_kwargs`），第二步是合并钩子（`self.hooks + hooks`），第三步是委托给 `create_fn`。整个方法本身不包含任何业务逻辑——它是一个纯粹的编排层。

## 三个便捷创建方法

### create_partial()——流式部分对象

`create_partial()`（第 413-443 行）用于获取流式返回的部分填充对象。它在调用 `create_fn` 之前做了两件关键的事：

```python
kwargs["stream"] = True
response_model = instructor.Partial[response_model]
```

强制设置 `stream=True`，并将用户提供的 `response_model` 包裹在 `Partial[T]` 中。Partial 类型会将模型的所有字段变为可选，使得 LLM 流式输出的中间状态也能通过验证。用户通过迭代返回值，可以实时获得逐步完善的对象。

### create_iterable()——流式多对象

`create_iterable()`（第 471-500 行）的设计思路类似，但目标不同——它用于从单次 API 调用中流式提取多个独立的对象实例：

```python
kwargs["stream"] = True
response_model = Iterable[response_model]
```

将 `response_model` 包裹在 `Iterable[T]` 中，告诉处理管线需要从流中逐个解析出完整的对象实例。典型应用场景是从一段文本中提取多个实体。

### create_with_completion()——保留原始响应

`create_with_completion()`（第 528-556 行）在标准 `create()` 的基础上，额外返回原始的 API 响应对象：

```python
model = self.create_fn(...)
return model, model._raw_response
```

返回值是 `(model, raw_response)` 元组。`_raw_response` 是 Instructor 在响应处理阶段附加到模型实例上的属性，包含了 token 用量、模型信息等元数据。这个方法特别适合需要访问原始响应元数据的场景。

## handle_kwargs() 与 __getattr__ 委托

### 默认参数合并

`handle_kwargs()`（第 558-568 行）实现了简洁的参数合并逻辑：

```python
def handle_kwargs(self, kwargs: dict[str, Any]) -> dict[str, Any]:
    for key, value in self.kwargs.items():
        if key not in kwargs:
            kwargs[key] = value
    return kwargs
```

`self.kwargs` 是构造函数中通过 `**kwargs` 捕获的默认参数。合并策略是"调用时参数优先"——如果用户在 `create()` 调用中显式提供了某个参数，它会覆盖默认值。这允许用户在创建客户端时设置全局默认值（如 `model="gpt-4"`），同时保留逐次调用覆盖的灵活性。

### 透明的属性委托

`__getattr__`（第 570-574 行）让 Instructor 实例表现得像一个增强版的原始客户端：

```python
def __getattr__(self, attr: str) -> Any:
    if attr not in {"create", "chat", "messages"}:
        return getattr(self.client, attr)
    return getattr(self, attr)
```

除了 `create`、`chat`、`messages` 这三个被 Instructor 接管的属性外，所有其他属性访问都直接转发给底层的 `client` 对象。这意味着用户可以通过 Instructor 实例访问原始客户端的任何功能，如 `instructor_client.models.list()`。

## AsyncInstructor 子类

### 异步化的关键差异

`AsyncInstructor`（第 577 行起）继承自 `Instructor`，但重写了所有创建方法为 `async` 版本。核心差异体现在 `create()` 方法（第 608 行）中的一个额外逻辑：

```python
async def create(self, response_model, messages, ...):
    if (get_origin(response_model) in {Iterable}
        and get_args(response_model)
        and self.mode not in {Mode.PARALLEL_TOOLS, ...}):
        return self.create_iterable(...)
    return await self.create_fn(...)
```

当检测到 `response_model` 是 `Iterable[T]` 类型（但不是并行工具模式）时，AsyncInstructor 会自动路由到 `create_iterable()`。这是一个便利性设计——用户可以直接传入 `Iterable[User]` 作为 `response_model`，而不必显式调用 `create_iterable()`。

`create_partial()` 和 `create_iterable()` 在异步版本中使用 `async for` 循环配合 `yield`，将异步生成器暴露给调用者：

```python
async def create_partial(self, ...):
    async for item in await self.create_fn(...):
        yield item
```

## Response 与 AsyncResponse 辅助类

### 简化的 Responses API 接口

`Response`（第 33 行）和 `AsyncResponse`（第 135 行）是为 OpenAI Responses API 设计的辅助类。它们包装了 Instructor 客户端，提供了接受 `input` 参数（字符串或消息列表）的简化接口：

```python
class Response:
    def create(self, input: str | list[ChatCompletionMessageParam], ...):
        if isinstance(input, str):
            input = [{"role": "user", "content": input}]
        return self.client.create(messages=input, ...)
```

当 `input` 是纯字符串时，自动包装为 `user` 角色的消息。这使得 Responses API 的使用体验更加直观——用户可以直接传入问题文本，而无需构造消息列表。

## 工厂函数

### from_openai()——最常用的入口

`from_openai()`（第 789-873 行）是大多数用户使用 Instructor 的入口。它接受一个 OpenAI 客户端实例，返回对应的 Instructor 或 AsyncInstructor 包装：

```python
def from_openai(client, mode=instructor.Mode.TOOLS, **kwargs):
    provider = get_provider(str(client.base_url))
    # 根据 provider 验证 mode 的合法性
    if isinstance(client, openai.OpenAI):
        return Instructor(
            client=client,
            create=instructor.patch(create=client.chat.completions.create, mode=mode),
            mode=mode, provider=provider, **kwargs,
        )
```

关键设计点有三个。第一，通过 `get_provider()` 从 `base_url` 自动推断提供商类型（OpenAI、Anyscale、Together 等）。第二，根据推断出的 provider 验证 mode 是否合法——比如 OpenRouter 只支持 `TOOLS`、`OPENROUTER_STRUCTURED_OUTPUTS` 和 `JSON` 三种模式。第三，对 Responses API 模式使用 `partial(map_chat_completion_to_response, client=client)` 来适配不同的 API 端点。

### from_litellm()——无客户端模式

`from_litellm()`（第 892-912 行）展示了 `client=None` 的使用场景。LiteLLM 提供的是一个 completion 函数而非客户端对象，因此 `client` 设为 `None`：

```python
def from_litellm(completion, mode=instructor.Mode.TOOLS, **kwargs):
    is_async = inspect.iscoroutinefunction(completion)
    if not is_async:
        return Instructor(client=None,
            create=instructor.patch(create=completion, mode=mode),
            mode=mode, **kwargs)
```

通过 `inspect.iscoroutinefunction()` 自动检测传入函数是同步还是异步，选择对应的 Instructor 类型。

## Hook 组合机制

### 客户端级 + 调用级钩子

Instructor 支持两个层级的钩子：客户端级别（`self.hooks`）和单次调用级别（`hooks` 参数）。在 `create()` 方法（第 371-374 行）中，两者通过 `+` 运算符组合：

```python
combined_hooks = self.hooks
if hooks is not None:
    combined_hooks = self.hooks + hooks
```

`Hooks.__add__()`（定义在 `instructor/core/hooks.py` 第 229 行）创建一个新的 Hooks 实例，包含两个来源的所有处理器。客户端级钩子先执行，调用级钩子后执行。这种设计让用户可以在全局设置日志记录等通用钩子，同时为特定调用添加专属的监控或修改逻辑。

## 本章小结

Instructor 客户端通过 `Instructor` 和 `AsyncInstructor` 两个类，为用户提供了类型安全、功能丰富的 LLM 结构化输出接口。四重 `@overload` 声明确保了精确的类型推断。`create_partial()`、`create_iterable()`、`create_with_completion()` 三个便捷方法覆盖了流式、多对象和元数据访问三大场景。`__getattr__` 委托让 Instructor 实例透明地代理原始客户端。`from_openai()` 和 `from_litellm()` 工厂函数封装了客户端创建的复杂性。Hook 组合机制通过 `+` 运算符实现了优雅的两级钩子合并。整个设计遵循"薄编排层"原则——客户端本身不包含业务逻辑，而是将所有复杂性委托给 patch 管线。
