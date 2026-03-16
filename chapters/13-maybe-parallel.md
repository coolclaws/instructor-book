# 第 13 章：Maybe 与 Parallel

> 并非所有的提取任务都能保证成功——有时上下文中根本不包含目标数据；有时我们需要一次调用就从不同维度提取多种结构化信息。Maybe 和 Parallel 这两个小巧的模块分别解决了这两个场景，它们的代码量虽少，但体现了 Instructor 对实际使用场景的深入理解。

## Maybe[T]：优雅地处理提取失败

### 问题场景

假设你要从一段文本中提取人物信息。当文本确实包含人物描述时，一切正常；但当文本是一段天气预报呢？LLM 可能会"幻觉"出一个人物，也可能返回不符合 schema 的数据导致验证失败。传统的做法是在外部包一层 try/except，但这丢失了 LLM 对"为什么没有结果"的判断信息。

Maybe 提供了一种结构化的方式来表达"可能没有结果"的语义。

### MaybeBase 基类

`MaybeBase` 定义在 `instructor/dsl/maybe.py` 第 7-17 行，它是一个包含三个字段的泛型基类：

```python
# instructor/dsl/maybe.py 第 7-17 行
class MaybeBase(BaseModel, Generic[T]):
    result: Optional[T]
    error: bool = Field(default=False)
    message: Optional[str]

    def __bool__(self) -> bool:
        return self.result is not None
```

三个字段各有明确的语义。`result` 存放成功提取的结果，类型为 `Optional[T]`，允许为 None。`error` 是布尔标记，指示提取是否失败。`message` 在失败时提供 LLM 给出的错误原因描述。

`__bool__` 方法（第 16-17 行）让 Maybe 对象可以直接用在 `if` 语句中：

```python
user = client.chat.completions.create(
    response_model=Maybe(User),
    messages=[{"role": "user", "content": "今天天气晴朗"}],
)
if user:
    print(user.result.name)
else:
    print(user.message)  # "文本中没有人物信息"
```

这个设计比返回 `None` 更好，因为 `message` 字段保留了 LLM 对失败原因的解释。

### Maybe 工厂函数

`Maybe` 函数（第 20-74 行）使用 `create_model` 动态创建一个继承自 `MaybeBase` 的新类：

```python
# instructor/dsl/maybe.py 第 56-74 行
return create_model(
    f"Maybe{model.__name__}",
    __base__=MaybeBase,
    result=(
        Optional[model],
        Field(
            default=None,
            description="Correctly extracted result from the model, if any, otherwise None",
        ),
    ),
    error=(bool, Field(default=False)),
    message=(
        Optional[str],
        Field(
            default=None,
            description="Error message if no result was found, should be short and concise",
        ),
    ),
)
```

为什么不直接使用 `MaybeBase[User]`？因为 `create_model` 生成的类有一个重要优势：它的每个字段都带有精确的 `description`。这些描述会出现在发送给 LLM 的 JSON Schema 中，引导 LLM 正确理解每个字段的用途。特别是 `result` 字段的描述"Correctly extracted result from the model, if any, otherwise None"和 `message` 字段的"Error message if no result was found, should be short and concise"，它们明确告诉 LLM 在无法提取时应该怎么做——设置 `result` 为 None 并在 `message` 中说明原因。

### 设计权衡

Maybe 的设计选择了"让 LLM 来判断是否能提取"而不是"在代码层面捕获异常"。这有几个好处：

| 方式 | 失败原因 | LLM 判断力 | 代码复杂度 |
|------|---------|-----------|-----------|
| try/except | ValidationError 堆栈 | 完全丢失 | 简单 |
| Maybe[T] | LLM 自然语言解释 | 完整保留 | 简单 |

LLM 能提供比异常堆栈更有价值的失败原因——"文本中未提及任何人物"比"field required: name"对下游处理更有帮助。

## ParallelBase：并行工具调用

### 并行调用的需求

OpenAI 的 API 支持在单次请求中调用多个工具（parallel tool calls）。如果你想同时提取文本中的人物信息和地点信息，传统做法需要发起两次请求。并行工具调用让你用一次请求完成两个提取任务，减少延迟和成本。

### ParallelBase 的注册表设计

`ParallelBase` 定义在 `instructor/dsl/parallel.py` 第 27-52 行。与 Instructor 中其他基于类的抽象不同，`ParallelBase` 是基于实例的——这是一个刻意的设计选择：

```python
# instructor/dsl/parallel.py 第 27-35 行
class ParallelBase:
    def __init__(self, *models: type[BaseModel]):
        assert len(models) > 0, "At least one model is required"
        self.models = models
        self.registry = {
            model.__name__ if hasattr(model, "__name__") else str(model): model
            for model in models
        }
```

第 29 行的注释点明了这个设计："for everything else we've created a class, but for parallel base it is an instance"。原因在于并行调用本质上是一个"路由"问题——你需要一个注册表来映射函数名到模型类。这个注册表在每次使用时可能不同（不同的请求可能包含不同的模型组合），所以实例比类更合适。

`registry` 字典以模型类名为键、模型类本身为值。当 LLM 返回多个 tool_call 时，每个调用都带有函数名，通过这个注册表就能找到对应的模型类来解析参数。

### from_response 路由逻辑

`from_response` 方法（第 37-52 行）处理 OpenAI 格式的并行工具调用响应：

```python
# instructor/dsl/parallel.py 第 37-52 行
def from_response(self, response, mode, validation_context=None, strict=None):
    assert mode == Mode.PARALLEL_TOOLS, "Mode must be PARALLEL_TOOLS"
    for tool_call in response.choices[0].message.tool_calls:
        name = tool_call.function.name
        arguments = tool_call.function.arguments
        yield self.registry[name].model_validate_json(
            arguments, context=validation_context, strict=strict
        )
```

逻辑直观：遍历响应中的每个 tool_call，用函数名从注册表中查找对应的模型类，然后用该类的 `model_validate_json` 解析参数。方法返回一个生成器，yield 出每个验证后的模型实例。

### VertexAI 变体

`VertexAIParallelBase`（第 55-84 行）处理 Google Vertex AI 的并行工具调用。Vertex AI 的响应结构与 OpenAI 完全不同——工具调用信息嵌套在 `candidates[0].content.parts` 中，每个 part 可能包含一个 `function_call`：

```python
# instructor/dsl/parallel.py 第 70-84 行
for candidate in response.candidates:
    if not candidate.content or not candidate.content.parts:
        continue
    for part in candidate.content.parts:
        if hasattr(part, "function_call") and part.function_call is not None:
            name = part.function_call.name
            arguments = part.function_call.args
            if name in self.registry:
                json_str = json.dumps(arguments)
                yield self.registry[name].model_validate_json(
                    json_str, context=validation_context, strict=strict
                )
```

一个细节值得注意：Vertex AI 的 `arguments` 是一个 Python 字典而不是 JSON 字符串，所以需要先 `json.dumps` 再传给 `model_validate_json`。另外，`if name in self.registry` 检查确保只处理已注册的模型，忽略未知的工具调用。

### Anthropic 变体

`AnthropicParallelBase`（第 145-168 行）处理 Anthropic Claude 的并行工具调用。Anthropic 的响应结构又不一样——工具调用信息在 `response.content` 列表中，每个元素的 `type` 属性为 `"tool_use"` 时表示一个工具调用：

```python
# instructor/dsl/parallel.py 第 160-168 行
for content in response.content:
    if getattr(content, "type", None) == "tool_use":
        name = content.name
        arguments = content.input
        if name in self.registry:
            json_str = json.dumps(arguments)
            yield self.registry[name].model_validate_json(
                json_str, context=validation_context, strict=strict
            )
```

三种变体的 `from_response` 方法结构完全一致——遍历调用列表、查注册表、验证参数——只是数据提取路径不同。这是适配器模式的典型应用。

### 工厂函数与类型解析

`ParallelModel`、`VertexAIParallelModel` 和 `AnthropicParallelModel` 三个工厂函数（第 135-173 行）从类型标注中提取模型列表并创建相应的 ParallelBase 实例。它们依赖 `get_types_array`（第 99-111 行）来解析 `Iterable[Union[User, Product]]` 这样的类型标注：

```python
# instructor/dsl/parallel.py 第 99-111 行
def get_types_array(typehint):
    should_be_iterable = get_origin(typehint)
    if should_be_iterable is not Iterable:
        raise TypeError(f"Model should be with Iterable instead of {typehint}")
    if is_union_type(typehint):
        the_types = get_args(get_args(typehint)[0])
        return the_types
    return get_args(typehint)
```

`handle_parallel_model`（第 114-122 行）将解析出的类型列表转换为 OpenAI 工具定义格式，每个模型生成一个 `{"type": "function", "function": ...}` 字典。`handle_anthropic_parallel_model`（第 125-132 行）则使用 `anthropic_schema` 属性生成 Anthropic 格式的工具定义。

### Python 版本兼容

`is_union_type`（第 87-96 行）需要处理 Python 3.10 引入的 `types.UnionType`（即 `A | B` 语法）。代码通过版本检查提供两个实现：

```python
# instructor/dsl/parallel.py 第 87-96 行
if sys.version_info >= (3, 10):
    from types import UnionType
    def is_union_type(typehint):
        return get_origin(get_args(typehint)[0]) in (Union, UnionType)
else:
    def is_union_type(typehint):
        return get_origin(get_args(typehint)[0]) is Union
```

## Maybe 与 Parallel 的互补

Maybe 和 Parallel 看似无关，实际上可以组合使用。例如，你可以用并行调用同时提取人物和地点信息，同时用 Maybe 包装以处理某种信息不存在的情况：

```python
from typing import Iterable, Union
response_model = Iterable[Union[Maybe(User), Maybe(Location)]]
```

这种组合让一次 LLM 调用同时处理多种提取任务，且每种任务都能优雅地报告"无法提取"。

## 本章小结

Maybe 和 Parallel 是 Instructor DSL 层中两个精巧的工具。Maybe 通过 `MaybeBase` 的 `result/error/message` 三字段结构和 `__bool__` 方法，将"提取可能失败"的语义编码为类型系统的一部分，让 LLM 在无法提取时提供结构化的错误信息而非抛出异常。Parallel 通过基于实例的注册表设计和提供商特定的适配器（`ParallelBase`、`VertexAIParallelBase`、`AnthropicParallelBase`），将多个 tool_call 路由到正确的模型类进行验证。两者都体现了 Instructor 的设计哲学——把常见的使用模式封装为简洁的抽象，而不是让用户自己拼凑。
