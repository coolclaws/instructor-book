# 第 12 章：IterableModel 迭代模型

> 如果说 Partial 解决的是"一个对象逐步生长"的问题，那 IterableModel 解决的是"一个列表逐项涌现"的问题。当 LLM 需要返回多个结构化对象时——比如从一篇文章中提取所有人物、从日志中识别所有异常事件——IterableModel 让每个完整的对象一出现就立即交付给调用方，而无需等待整个列表写完。

## IterableModel 与 Partial 的本质区别

在深入代码之前，有必要先理清 IterableModel 和 Partial 的区别，因为它们都处理流式数据，但解决的问题完全不同：

| 维度 | Partial | IterableModel |
|------|---------|---------------|
| 输出结构 | 单个对象 | 对象列表 |
| yield 时机 | 每收到 chunk 都 yield（对象逐步完善） | 每解析出一个完整对象才 yield |
| 验证策略 | 不完整时跳过验证，完整时严格验证 | 每个 item 都做完整验证 |
| 适用场景 | 长文本摘要、复杂报告 | 多实体提取、批量分类 |

Partial 关注的是"一个对象从无到有"的过程，而 IterableModel 关注的是"列表中的项从少到多"的过程。每个 yield 出的 item 都是一个经过完整验证的 BaseModel 实例。

## IterableModel 工厂函数

`IterableModel` 的入口是一个工厂函数，定义在 `instructor/dsl/iterable.py` 第 581-681 行。它接受一个 BaseModel 子类作为参数，动态创建一个新的模型类：

```python
# instructor/dsl/iterable.py 第 581-585 行
def IterableModel(
    subtask_class: type[BaseModel],
    name: Optional[str] = None,
    description: Optional[str] = None,
) -> type[BaseModel]:
```

这个函数的核心工作是创建一个同时继承 `OpenAISchema` 和 `IterableBase` 的新类，并为其添加一个 `tasks` 字段。以 `IterableModel(User)` 为例，生成的类等效于：

```python
class IterableUser(OpenAISchema, IterableBase):
    tasks: list[User] = Field(
        default_factory=list,
        description="Correctly segmented list of `User` tasks",
    )
```

关键的细节在第 662-671 行：

```python
# instructor/dsl/iterable.py 第 662-671 行
base_models = cast(tuple[type[BaseModel], ...], (OpenAISchema, IterableBase))
new_cls = create_model(
    name,
    tasks=list_tasks,
    __base__=base_models,
)
new_cls = cast(type[IterableBase], new_cls)
new_cls.task_type = subtask_class
```

`task_type` 类变量记录了列表中每个 item 的原始类型，后续解析时用它来做 `model_validate_json`。为什么用类变量而不是泛型参数？因为 `create_model` 是运行时动态创建的，泛型参数在运行时不可用，类变量是最直接的方式。

### Union 类型的名称处理

对于 Union 类型（如 `User | Admin`），Python 的 `types.UnionType` 没有 `__name__` 属性。第 642-649 行做了特殊处理，将各成员的名称用 "Or" 连接：

```python
# instructor/dsl/iterable.py 第 644-649 行
task_name = getattr(subtask_class, "__name__", None)
if task_name is None and get_origin(subtask_class) is Union:
    members = get_args(subtask_class)
    task_name = "Or".join(getattr(m, "__name__", str(m)) for m in members)
```

这样 `IterableModel(User | Admin)` 会生成名为 `IterableUserOrAdmin` 的类。

## from_streaming_response 方法

`IterableBase.from_streaming_response`（第 25-45 行）是同步流式解析的入口。它的处理流程分三步：

```python
# instructor/dsl/iterable.py 第 25-45 行
def from_streaming_response(cls, completion, mode, **kwargs):
    json_chunks = cls.extract_json(completion, mode)

    if mode in {Mode.MD_JSON, Mode.GEMINI_TOOLS}:
        json_chunks = extract_json_from_stream(json_chunks)

    if mode in {Mode.VERTEXAI_TOOLS, Mode.MISTRAL_TOOLS}:
        response = next(json_chunks)
        # ... 特殊处理
        for item in json_response["tasks"]:
            yield cls.extract_cls_task_type(json.dumps(item), **kwargs)

    yield from cls.tasks_from_chunks(json_chunks, **kwargs)
```

第一步，通过 `extract_json` 从各种 LLM 提供商的流式响应中提取纯 JSON 文本片段。第二步，根据 Mode 做格式适配。第三步，将 JSON 片段送入 `tasks_from_chunks` 进行逐对象解析。

异步版本 `from_streaming_response_async`（第 48-61 行）的结构完全对称，使用 `async for` 和 `AsyncGenerator`。

## tasks_from_chunks：核心解析逻辑

`tasks_from_chunks`（第 83-102 行）是 IterableModel 最核心的算法。它需要从一个持续增长的 JSON 数组中逐个提取完整的对象：

```python
# instructor/dsl/iterable.py 第 83-102 行
def tasks_from_chunks(cls, json_chunks, **kwargs):
    started = False
    potential_object = ""
    for chunk in json_chunks:
        potential_object += chunk
        if not started:
            if "[" in chunk:
                started = True
                potential_object = chunk[chunk.find("[") + 1 :]

        while True:
            task_json, potential_object = cls.get_object(potential_object, 0)
            if task_json:
                obj = cls.extract_cls_task_type(task_json, **kwargs)
                yield obj
            else:
                break
```

算法的核心思路如下。首先，等待 JSON 数组的开始标记 `[`。在数组开始之前的所有内容都被忽略。一旦发现 `[`，将其之后的内容作为待解析缓冲区。

然后，在每次收到新 chunk 后，反复调用 `get_object` 尝试从缓冲区中提取完整的 JSON 对象。`get_object`（第 568-578 行）通过花括号计数来定位完整对象的边界：

```python
# instructor/dsl/iterable.py 第 568-578 行
def get_object(s, stack):
    start_index = s.find("{")
    for i, c in enumerate(s):
        if c == "{":
            stack += 1
        if c == "}":
            stack -= 1
            if stack == 0:
                return s[start_index : i + 1], s[i + 2 :]
    return None, s
```

当花括号计数归零时，一个完整的 JSON 对象被找到，从缓冲区中切出并返回。剩余的字符串继续留在缓冲区等待更多数据。`while True` 循环确保单个 chunk 中包含多个完整对象时都能被提取出来。

这个方法简单但高效。它不需要理解 JSON 语法的全部细节，只需要追踪花括号的匹配深度。当然，这意味着它假设对象中的字符串值不包含未转义的花括号——在 LLM 的结构化输出场景中，这个假设基本成立。

## 提供商特定格式处理

不同 LLM 提供商的流式响应格式差异巨大。`extract_json`（第 148-361 行）是一个庞大的方法，针对每种 Mode 做特定的 chunk 解析。

### Mistral 和 VertexAI 的 JSON 数组格式

Mistral 和 VertexAI 有一个特殊之处：它们的工具调用响应直接返回完整的 JSON 对象，而不是逐 token 的流。`tasks_from_mistral_chunks`（第 64-80 行）处理这种情况：

```python
# instructor/dsl/iterable.py 第 64-80 行
async def tasks_from_mistral_chunks(cls, json_chunks, **kwargs):
    async for chunk in json_chunks:
        if not chunk:
            continue
        json_response = json.loads(chunk)
        if not json_response["tasks"]:
            continue
        for item in json_response["tasks"]:
            obj = cls.extract_cls_task_type(json.dumps(item), **kwargs)
            yield obj
```

这些提供商返回的每个 chunk 已经是完整的 JSON（包含 `tasks` 数组），所以直接用 `json.loads` 解析，然后遍历 `tasks` 数组中的每个 item。

### Cohere 的事件类型分发

Cohere 的流式响应基于事件类型（`event_type`），包括 `text-generation`、`tool-calls-chunk` 和 `tool-calls-generation` 三种（第 154-263 行）。每种事件类型的数据位置不同，需要分别提取。代码还处理了 JSON 起始位置的检测——在文本开始处寻找 `{` 或 `[`，忽略 JSON 之前的非结构化文本。

### OpenAI 兼容格式

对于 OpenAI 及其兼容提供商（Cerebras、Fireworks、Perplexity 等），JSON 数据位于 `chunk.choices[0].delta` 的不同属性中，取决于是工具调用模式还是 JSON 模式（第 331-359 行）。

## Union 类型支持

`extract_cls_task_type`（第 127-145 行）支持异构流——列表中的 item 可以是不同类型的：

```python
# instructor/dsl/iterable.py 第 127-145 行
def extract_cls_task_type(cls, task_json, **kwargs):
    assert cls.task_type is not None
    if get_origin(cls.task_type) is Union:
        union_members = get_args(cls.task_type)
        for member in union_members:
            try:
                obj = member.model_validate_json(task_json, **kwargs)
                return obj
            except Exception:
                pass
    else:
        return cls.task_type.model_validate_json(task_json, **kwargs)
    raise ValueError(...)
```

当 `task_type` 是 Union 类型时，方法会依次尝试用每个成员类型解析 JSON。第一个成功的就是结果。这种"尝试-捕获"的策略虽然不够优雅，但在没有显式类型标记的 JSON 中，这是最可靠的做法。Pydantic 本身对 Union 类型的验证也采用类似的策略。

这让你可以这样使用：

```python
from typing import Union
IterableModel(Union[User, Product])
```

流中可能出现 User 对象和 Product 对象的混合序列，每个 item 会被自动匹配到正确的类型。

## 异步流处理

`tasks_from_chunks_async`（第 105-124 行）是 `tasks_from_chunks` 的异步版本，逻辑完全一致，只是将 `for` 替换为 `async for`，将 `Generator` 替换为 `AsyncGenerator`。这种同步/异步的对称设计贯穿整个 Instructor 代码库。

```python
# instructor/dsl/iterable.py 第 105-124 行
async def tasks_from_chunks_async(cls, json_chunks, **kwargs):
    started = False
    potential_object = ""
    async for chunk in json_chunks:
        potential_object += chunk
        if not started:
            if "[" in chunk:
                started = True
                potential_object = chunk[chunk.find("[") + 1 :]
        while True:
            task_json, potential_object = cls.get_object(potential_object, 0)
            if task_json:
                obj = cls.extract_cls_task_type(task_json, **kwargs)
                yield obj
            else:
                break
```

值得注意的是，`get_object` 本身是纯同步的（不涉及 I/O），所以在异步方法中可以直接调用，无需额外包装。

## 本章小结

IterableModel 通过工厂函数动态创建同时继承 `OpenAISchema` 和 `IterableBase` 的模型类，将 LLM 返回的 JSON 数组流实时解析为一系列独立的、经过完整验证的 Pydantic 对象。其核心算法 `tasks_from_chunks` 使用花括号计数法从持续增长的缓冲区中逐个切出完整的 JSON 对象，简单而高效。通过 `extract_cls_task_type` 方法对 Union 类型的支持，IterableModel 能处理异构列表中不同类型的 item。与 Partial 的"逐步完善单个对象"不同，IterableModel 的设计哲学是"逐个交付完整对象"，两者共同构成了 Instructor 流式输出的完整图景。
