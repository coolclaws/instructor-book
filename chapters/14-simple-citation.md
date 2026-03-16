# 第 14 章：Simple Types 与 Citation

> 并非所有的结构化输出都需要 BaseModel——有时你只想让 LLM 返回一个整数、一个字符串列表，或者一个布尔值。而当 LLM 引用了源文本来支撑其回答时，你需要一种方式来验证这些引用是否真实存在。Simple Types 和 Citation 这两个模块看似不相关，实则共同展示了 Instructor 如何在 Pydantic BaseModel 的边界之外扩展结构化输出的能力。

## Simple Types：非 BaseModel 类型的支持

### 问题的根源

Instructor 的核心管线是为 Pydantic BaseModel 设计的——`openai_schema` 生成 JSON Schema，`model_validate` 验证响应。但用户经常需要的可能只是 `list[int]`、`str` 或 `bool` 这样的简单类型。如果强迫用户为这些场景定义一个 BaseModel 子类，API 会显得笨重。

### is_simple_type 判断函数

`is_simple_type` 函数定义在 `instructor/dsl/simple_type.py` 第 61-176 行，它负责判断一个类型是否属于"简单类型"，从而决定是否需要用 `ModelAdapter` 包装：

```python
# instructor/dsl/simple_type.py 第 156-161 行
if response_model in {
    str,
    int,
    float,
    bool,
}:
    return True
```

最基本的情况很直观：Python 原始类型就是简单类型。但复杂情况远不止于此。

### 列表类型的层次判断

`list[int]`、`list[str]` 等简单元素类型的列表也是简单类型，但 `list[User]`（User 是 BaseModel 子类）就不是。第 92-127 行处理了这个层次：

```python
# instructor/dsl/simple_type.py 第 92-127 行
if origin in {typing.Iterable, Partial, list}:
    if origin is list:
        args = typing.get_args(response_model)
        if args and len(args) == 1:
            inner_arg = args[0]
            # ...
            if inner_arg in {str, int, float, bool}:
                return True
            try:
                if isclass(inner_arg) and issubclass(inner_arg, BaseModel):
                    return False
            except TypeError:
                pass
```

当内部类型是 Union 类型时（如 `list[int | str]`），也被视为简单类型。代码通过多种方式检测 Union 类型（第 103-108 行），因为 Python 不同版本中 Union 的内部表示不同：

```python
# instructor/dsl/simple_type.py 第 103-108 行
if (
    inner_origin is typing.Union
    or inner_origin == typing.Union
    or str(inner_origin) == "typing.Union"
    or str(type(inner_arg)) == "<class 'typing._UnionGenericAlias'>"
):
    return True
```

这段看起来有些"暴力"的代码实际上是跨 Python 版本兼容性的务实解决方案。`typing.Union` 在不同版本中的比较行为不一致，字符串比较是最可靠的后备方案。

### 其他简单类型

函数还处理了几种额外的情况（第 164-176 行）：

| 类型 | 示例 | 原因 |
|------|------|------|
| Annotated | `Annotated[int, Gt(0)]` | 带约束的原始类型 |
| Literal | `Literal["a", "b"]` | 枚举值选择 |
| Union | `int \| str` | 多原始类型联合 |
| Enum | `class Color(Enum)` | 枚举类 |

```python
# instructor/dsl/simple_type.py 第 165-176 行
if origin in {
    typing.Annotated,
    typing.Literal,
    typing.Union,
    list,
}:
    return True

if isclass(response_model) and issubclass(response_model, Enum):
    return True
```

### ModelAdapter[T] 包装器

当 `is_simple_type` 返回 True 时，`ModelAdapter` 将简单类型包装为一个 BaseModel。定义在第 21-36 行：

```python
# instructor/dsl/simple_type.py 第 21-36 行
class ModelAdapter(typing.Generic[T]):
    def __class_getitem__(cls, response_model):
        from ..processing.function_calls import OpenAISchema
        assert is_simple_type(response_model), "Only simple types are supported"
        return create_model(
            "Response",
            content=(response_model, ...),
            __doc__="Correctly Formatted and Extracted Response.",
            __base__=(AdapterBase, OpenAISchema),
        )
```

`ModelAdapter[list[int]]` 会生成一个等效于以下类的模型：

```python
class Response(AdapterBase, OpenAISchema):
    """Correctly Formatted and Extracted Response."""
    content: list[int]
```

这样，简单类型就被统一纳入了 BaseModel 的处理管线。LLM 收到的 schema 要求返回一个带 `content` 字段的对象，Instructor 解析后提取 `content` 的值返回给用户。用户感知到的是"直接返回了 `list[int]`"，但底层仍然走的是完整的 BaseModel 管线。

### AdapterBase 标记类

`AdapterBase`（第 17-18 行）是一个空的 BaseModel 子类，唯一的用途是作为类型标记。Instructor 的主管线可以通过 `isinstance(result, AdapterBase)` 判断结果是否来自 ModelAdapter 包装，从而决定是返回完整对象还是只返回 `content` 字段的值。

### Python 3.9 兼容处理

`validateIsSubClass`（第 39-58 行）处理了 Python 3.9 中泛型类的 `issubclass` 兼容性问题。在 3.9 中，`typing.List[int]` 等泛型别名传入 `issubclass` 会报错，需要先提取类型参数再判断：

```python
# instructor/dsl/simple_type.py 第 39-58 行
def validateIsSubClass(response_model):
    import sys
    if sys.version_info < (3, 10):
        if len(typing.get_args(response_model)) == 0:
            return False
        return issubclass(typing.get_args(response_model)[0], BaseModel)
    try:
        import types
        if isinstance(response_model, types.GenericAlias):
            return False
    except Exception:
        pass
    return issubclass(response_model, BaseModel)
```

## CitationMixin：引用验证

### 为什么需要引用验证

当 LLM 声称"根据原文，用户年龄为 25 岁"时，我们怎么确认原文中确实有这样的表述？LLM 的幻觉问题在引用场景中尤为严重——它可能编造一段看似合理但并不存在于源文本中的引用。CitationMixin 通过模糊匹配在源文本中定位引用片段，自动修正或移除不存在的引用。

### Mixin 设计的选择

CitationMixin 定义在 `instructor/dsl/citation.py` 第 5-97 行。它被设计为 Mixin 而非独立的包装器（如 Maybe 那样），这个选择有明确的原因：引用验证需要与业务模型的字段共存。一个用户可能同时需要 `name`、`age` 和 `substring_quotes` 字段：

```python
class UserWithCitation(CitationMixin, BaseModel):
    name: str
    age: int
```

Mixin 模式让 `substring_quotes` 字段和 `validate_sources` 验证器通过继承自然地注入到任何模型中，不需要额外的包装层。

### substring_quotes 字段

```python
# instructor/dsl/citation.py 第 56-58 行
substring_quotes: list[str] = Field(
    description="List of unique and specific substrings of the quote that was used to answer the question.",
)
```

这个字段的 `description` 指导 LLM 提供"唯一且具体的子字符串"，而不是模糊的段落级引用。子字符串引用比全文引用更精确，也更容易在源文本中定位。

### model_validator 验证逻辑

`validate_sources` 是一个 `mode="after"` 的模型验证器（第 60-76 行），它在 Pydantic 完成所有字段验证之后运行：

```python
# instructor/dsl/citation.py 第 60-76 行
@model_validator(mode="after")
def validate_sources(self, info: ValidationInfo) -> "CitationMixin":
    if info.context is None:
        return self

    text_chunks = info.context.get("context", None)
    spans = list(self.get_spans(text_chunks))
    self.substring_quotes = [text_chunks[span[0] : span[1]] for span in spans]
    return self
```

验证器从 `validation_context` 中获取源文本（通过 `info.context.get("context")`），然后对每个引用调用 `get_spans` 定位其在源文本中的位置。最后用源文本中的实际子字符串替换 LLM 给出的引用——这是一个自动修正的过程。

如果 LLM 给出了一个近似但不完全匹配的引用（比如少了一个字或多了一个标点），模糊匹配会找到最接近的位置，然后用源文本中的原始文本替换 LLM 的引用。

### 模糊正则匹配

模糊匹配的实现在 `_get_span` 方法（第 78-93 行），它使用了 `regex` 库（注意不是标准库的 `re`，而是支持模糊匹配的增强版）：

```python
# instructor/dsl/citation.py 第 78-93 行
def _get_span(self, quote, context, errs=5):
    import regex
    minor = quote
    major = context
    errs_ = 0
    s = regex.search(f"({minor}){{e<={errs_}}}", major)
    while s is None and errs_ <= errs:
        errs_ += 1
        s = regex.search(f"({minor}){{e<={errs_}}}", major)

    if s is not None:
        yield from s.spans()
```

算法的策略是渐进式容错：先尝试精确匹配（`errs_=0`），如果找不到就逐步增加允许的编辑距离（最多到 `errs=5`）。`{e<=N}` 是 `regex` 库的模糊匹配语法，表示允许最多 N 次编辑操作（插入、删除、替换）。

为什么不直接用最大容错度搜索？因为精确匹配的结果比模糊匹配更可靠。如果 LLM 给出的引用在源文本中精确存在，就不需要模糊匹配带来的不确定性。渐进式策略确保了"尽可能精确，必要时模糊"的行为。

### get_spans 方法

`get_spans`（第 95-97 行）简单地遍历所有引用并收集它们的 span：

```python
# instructor/dsl/citation.py 第 95-97 行
def get_spans(self, context):
    for quote in self.substring_quotes:
        yield from self._get_span(quote, context)
```

如果某个引用在源文本中完全找不到（即使在 5 次编辑距离内），`_get_span` 不会 yield 任何结果，这意味着该引用会从最终的 `substring_quotes` 列表中被静默移除。这是一个合理的行为——与其保留一个无法验证的引用，不如将其删除。

### 使用 validation_context 传递源文本

CitationMixin 的使用方式要求通过 `validation_context` 参数传递源文本：

```python
context = "Betty was a student. Jason is 20 years old."
user = client.chat.completions.create(
    response_model=UserWithCitation,
    messages=[...],
    validation_context={"context": context},
)
```

这个设计利用了 Pydantic 的 `validation_context` 机制——验证器可以访问外部上下文信息。源文本不是模型字段的一部分（它不需要被 LLM 返回），而是验证过程中的参考数据。

## Simple Types 与 Citation 的共同主题

这两个模块看似无关，但都在解决同一类问题：如何在 Pydantic BaseModel 的框架之外处理特殊需求。Simple Types 用 `ModelAdapter` 将原始类型包装为 BaseModel；Citation 用 Mixin 模式将引用验证注入到任意 BaseModel 中。两者都不破坏 Instructor 的核心管线，而是在其边缘提供扩展点。

| 模块 | 扩展方向 | 机制 | 对核心管线的影响 |
|------|---------|------|----------------|
| Simple Types | 向下（更简单的类型） | 包装为 BaseModel | 无侵入 |
| Citation | 向外（附加验证能力） | Mixin 继承 | 无侵入 |

## 本章小结

Simple Types 模块通过 `is_simple_type` 函数识别非 BaseModel 类型（原始类型、列表、Union、Enum 等），然后用 `ModelAdapter` 将其包装为带有 `content` 字段的 BaseModel，使之能无缝融入 Instructor 的结构化输出管线。CitationMixin 通过 `@model_validator(mode="after")` 和 `regex` 库的模糊匹配，在验证阶段自动定位和修正 LLM 返回的引用片段，用渐进式容错策略（从精确匹配到最多 5 次编辑距离）在源文本中寻找最佳匹配。这两个模块都体现了 Instructor 的设计原则：核心管线只处理 BaseModel，特殊需求通过组合模式（包装或 Mixin）在边缘解决，保持整体架构的简洁。
