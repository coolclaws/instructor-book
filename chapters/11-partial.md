# 第 11 章：Partial 流式解析

> 当 LLM 以流式方式逐 token 输出 JSON 时，用户面前的屏幕是一片空白，还是能看到数据逐步填充？Partial 模块让 Instructor 在 JSON 尚未写完时就能构造出可用的 Python 对象，把"等待结果"变成"观看结果生长"。这不仅是技术实现，更是用户体验的根本性提升。

## 为什么需要 Partial 解析

传统的结构化输出模式要求 LLM 完整输出一段 JSON 后再进行解析和验证。对于简单的短回复，这种方式体验尚可；但当模型需要返回一篇长文章的摘要、一份包含多个嵌套字段的报告时，用户可能需要等待数秒甚至十几秒才能看到任何内容。

流式输出（streaming）解决了延迟感知问题——LLM 每生成一个 token 就立刻发送给客户端。但问题随之而来：半写的 JSON 是无效的。`{"name": "Ali` 既不能被 `json.loads()` 解析，也不能通过 Pydantic 验证。Partial 模块的核心使命就是在不完整 JSON 上构建出尽可能多的结构化数据，并在 JSON 写完后自动切换到完整验证。

## Partial[T] 泛型类型

`Partial` 的入口定义在 `instructor/dsl/partial.py` 第 963-1071 行。它是一个泛型类，但不允许实例化或被继承——它的唯一用途是通过下标操作符 `Partial[SomeModel]` 生成一个新类：

```python
# instructor/dsl/partial.py 第 963-983 行
class Partial(Generic[T_Model]):
    def __new__(cls, *args, **kwargs):
        raise TypeError("Cannot instantiate abstract Partial class.")

    def __init_subclass__(cls, *args, **kwargs):
        raise TypeError(f"Cannot subclass {cls.__module__}.Partial")
```

真正的魔法发生在 `__class_getitem__` 方法（第 997-1071 行）。当你写 `Partial[User]` 时，这个方法会：

1. 创建一个名为 `PartialUser` 的新模型，继承自 `User` 和 `PartialBase`
2. 遍历原始模型的每个字段，将嵌套的 BaseModel 类型递归地包装为 `Partial` 版本
3. 在新模型上保存对原始模型的引用 `_original_model`，用于最终的完整验证

```python
# instructor/dsl/partial.py 第 1054-1071 行
partial_model = create_model(
    model_name,
    __base__=(wrapped_class, PartialBase),
    __module__=wrapped_class.__module__,
    **{
        field_name: (
            _make_field_optional(field_info)
            if make_fields_optional is not None
            else _wrap_models(field_info)
        )
        for field_name, field_info in wrapped_class.model_fields.items()
    },
)
partial_model._original_model = wrapped_class
```

这里有一个精妙的设计：`Partial[T]` 生成的类同时继承了原始模型 `T` 和 `PartialBase`。这意味着它既拥有原始模型的 schema 定义（用于告诉 LLM 需要什么结构），又拥有流式解析的所有方法。

### 自引用模型的递归保护

对于自引用模型（如树形结构 `TreeNode` 的 `children: List["TreeNode"]`），递归包装会导致无限循环。代码通过一个模块级集合 `_processing_models`（第 49 行）来追踪当前正在处理的模型类型，遇到已在处理中的类型时直接返回原始类型，避免无限递归。

## jiter 的快速不完整 JSON 解析

Partial 模块的底层解析能力来自 `jiter` 库。`jiter` 是一个用 Rust 编写的高性能 JSON 解析器，其关键特性是支持 `partial_mode` 参数。在 `process_potential_object` 函数（第 82-114 行）中可以看到它的使用：

```python
# instructor/dsl/partial.py 第 93-94 行
json_str = potential_object.strip() or "{}"
parsed = from_json(json_str.encode(), partial_mode=partial_mode)
```

`partial_mode="trailing-strings"` 告诉 jiter：即使 JSON 不完整，也尽力解析出已有的数据，并将截断的字符串值保留。例如，`{"name": "Ali` 会被解析为 `{"name": "Ali"}`，截断处的字符串被自动闭合。

为什么选择 jiter 而不是 Python 标准库？原因有三：

| 特性 | json.loads | jiter.from_json |
|------|-----------|-----------------|
| 不完整 JSON | 抛出异常 | 部分解析 |
| 解析速度 | Python 实现 | Rust 原生实现 |
| 截断字符串 | 不支持 | trailing-strings 模式 |

## JsonCompleteness 追踪器

仅仅能解析不完整的 JSON 还不够——我们需要知道哪些字段是完整的、哪些还在等待更多数据。这就是 `JsonCompleteness` 的职责，定义在 `instructor/dsl/json_tracker.py` 第 31-138 行。

### 兄弟节点启发式算法

`JsonCompleteness` 使用了一个优雅的启发式方法（第 91-117 行）：如果一个值后面还有兄弟节点，那么这个值一定是完整的。为什么？因为 jiter 必须完整解析一个值才能发现它后面的逗号和下一个键。

```python
# instructor/dsl/json_tracker.py 第 91-107 行
def _check_siblings(self, data, path):
    if isinstance(data, dict):
        keys = list(data.keys())
        for i, key in enumerate(keys):
            child_path = f"{path}.{key}" if path else key
            if i < len(keys) - 1:
                # 有下一个兄弟 -> 完整
                self._mark_all(data[key], child_path)
            else:
                # 最后一个兄弟 -> 递归检查子节点
                self._check_siblings(data[key], child_path)
```

以一个具体例子来说明。假设当前累积的 JSON 是 `{"name": "Alice", "address": {"city": "NY`：

- `name` 字段后面有 `address` 作为兄弟节点，所以 `name` 一定完整
- `address` 是最后一个键，状态未知，需要递归检查
- `address.city` 也是最后一个键，状态未知

这个算法的根节点完整性检查也很简洁（第 136-138 行）：只需检查空字符串路径 `""` 是否在完整路径集合中。如果严格模式的 `from_json` 能成功解析整个字符串，则所有路径都标记为完整。

## 渐进式验证策略

有了完整性信息，`process_potential_object` 函数（第 82-114 行）实现了一套精心设计的双轨验证策略：

```python
# instructor/dsl/partial.py 第 103-114 行
root_complete = tracker.is_root_complete()
has_data = bool(parsed) if isinstance(parsed, dict) else True

if root_complete and has_data and original_model is not None:
    return original_model.model_validate(parsed, **kwargs)
else:
    model_for_construct = (
        original_model if original_model is not None else partial_model
    )
    return _build_partial_object(parsed, model_for_construct, tracker, "", **kwargs)
```

当 JSON 不完整时，使用 `model_construct()` 构建对象（第 185 行），完全跳过 Pydantic 验证。这是因为不完整的数据必然无法通过约束检查（必填字段缺失、枚举值被截断等），强行验证只会产生无意义的错误。

当 JSON 完整时，切换到 `model_validate()`，对原始模型执行完整验证。这确保最终返回的对象满足所有业务约束。

### 字段级别的精细控制

`_build_partial_object` 函数（第 117-185 行）不是简单地对整个对象做"全有或全无"的判断。它逐字段检查完整性：如果某个嵌套的 BaseModel 字段已经完整（通过 `tracker.is_path_complete` 判断），即使根对象尚未完整，该字段也会被单独验证。这种精细的字段级控制在第 150-153 行清晰可见：

```python
if field_complete and field_type is not None:
    if isinstance(field_type, type) and issubclass(field_type, BaseModel):
        result[field_name] = field_type.model_validate(field_value, **kwargs)
        continue
```

## 流式响应处理方法

`PartialBase` 类提供了四个核心方法来处理流式响应。同步版本 `from_streaming_response`（第 338-349 行）和异步版本 `from_streaming_response_async`（第 352-365 行）是外部入口，它们根据 Mode 选择合适的 JSON 提取方式，然后委托给 `model_from_chunks` 或 `model_from_chunks_async`。

`model_from_chunks`（第 440-472 行）的核心循环逻辑清晰明了：

```python
# instructor/dsl/partial.py 第 440-472 行
def model_from_chunks(cls, json_chunks, **kwargs):
    potential_object = ""
    partial_model = cls.get_partial_model()
    partial_mode = "trailing-strings"
    final_obj = None
    for chunk in json_chunks:
        potential_object += remove_control_chars(chunk)
        obj = process_potential_object(
            potential_object, partial_mode, partial_model, **kwargs
        )
        final_obj = obj
        yield obj
```

每收到一个新的 chunk，就将其追加到累积字符串中，然后重新解析整个字符串并 yield 一个新的对象。这意味着调用方每次迭代都能拿到当前最完整的数据。

### 最终验证保障

流结束后，方法会执行一次最终验证（第 464-472 行）。但这里有一个重要的防御性判断：只在 JSON 结构完整时才验证。如果流在中途被截断（网络错误、token 超限），强行验证不完整的数据没有意义，`is_json_complete` 函数（json_tracker.py 第 16-28 行）通过尝试严格模式的 jiter 解析来做这个判断。

## `get_partial_model` 缓存机制

`PartialBase.get_partial_model`（第 300-335 行）使用了 `@cache` 装饰器，确保对同一个模型只生成一次 partial 版本。这个方法创建一个所有字段都变为 Optional 的新模型，并通过 `_original_model` 属性保留对原始模型的引用：

```python
# instructor/dsl/partial.py 第 331-333 行
original = getattr(cls, "_original_model", cls)
partial_model._original_model = original
```

这个两层模型的设计（`Partial[T]` 用于 schema 名称，`get_partial_model()` 用于实际的 partial 构建）是为了在不同阶段使用不同的类型信息：发送给 LLM 的 schema 需要反映字段的原始类型约束，而流式构建过程需要一个宽松的、所有字段可选的模型。

## 本章小结

Partial 模块是 Instructor 中技术密度最高的组件之一。它通过 `Partial[T]` 泛型将任意 Pydantic 模型包装为支持流式解析的版本，利用 jiter 的 `partial_mode` 解析不完整 JSON，通过 `JsonCompleteness` 追踪器的兄弟节点启发式算法判断字段完整性，最终实现了"不完整时用 `model_construct()` 跳过验证、完整时用 `model_validate()` 严格验证"的双轨策略。这套机制让用户在等待 LLM 响应时能实时看到数据填充，将冷冰冰的等待转化为流畅的交互体验。理解 Partial 的设计，也就理解了"结构化输出"与"流式输出"这两个看似矛盾的需求是如何被优雅地统一的。
