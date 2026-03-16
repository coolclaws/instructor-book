# 第 6 章：Schema 生成与转换

> Pydantic 模型是 Python 开发者定义数据结构的自然方式，但 LLM API 期望的是 JSON Schema、Anthropic 的 input_schema 或 Gemini 的 FunctionDeclaration。Schema 生成模块承担了这个翻译工作——将一个 Pydantic 类转换为不同提供商能理解的格式，并通过缓存和 docstring 解析等技巧确保这个转换既高效又信息丰富。

## 三个独立的 Schema 生成函数

### 架构概览

`instructor/processing/schema.py` 定义了三个核心函数，分别为三大类提供商生成 schema：

```python
__all__ = [
    "generate_openai_schema",
    "generate_anthropic_schema",
    "generate_gemini_schema",
]
```

这个模块在第 1-6 行的文档字符串中明确了自己的定位："Standalone schema generation utilities for different LLM providers"——独立的、不依赖继承体系的 schema 生成工具。

### 为什么是三个函数而非一个

一个自然的问题是：为什么不用一个 `generate_schema(model, provider)` 函数加上 `if/elif` 分支？这里有三个设计考量。

第一是**缓存粒度**。三个函数各自使用 `@lru_cache`，缓存键只包含 `model` 参数。如果合并为一个函数，缓存键需要包含 `(model, provider)` 组合，同一个模型会被缓存三次而非按需缓存。

第二是**返回类型差异**。OpenAI schema 返回的是 `dict`，Anthropic schema 也是 `dict` 但结构不同，Gemini schema 返回的是 `FunctionDeclaration` 对象。类型系统无法用一个函数签名表达这三种不同的返回类型。

第三是**依赖隔离**。`generate_gemini_schema()` 需要导入 `google.generativeai`，而大多数用户不会安装这个包。独立的函数允许在调用时才触发导入，避免在模块加载阶段就引入不必要的依赖。

## generate_openai_schema()——基础生成器

### 完整实现解析

`generate_openai_schema()`（第 26-70 行）是最核心的 schema 生成函数，其他两个函数都基于它的输出。

```python
@functools.lru_cache(maxsize=256)
def generate_openai_schema(model: type[BaseModel]) -> dict[str, Any]:
    schema = model.model_json_schema()
    docstring = parse(model.__doc__ or "")
    parameters = {k: v for k, v in schema.items()
                  if k not in ("title", "description")}
```

第一步调用 Pydantic 的 `model_json_schema()` 获取标准 JSON Schema。第二步使用 `docstring_parser` 库解析模型类的 docstring。第三步过滤掉 `title` 和 `description` 字段——它们会被单独处理为顶层的 schema 属性。

### Docstring 到 Description 的转换

第 46-64 行实现了 docstring 信息到 schema description 的富化：

```python
# 从 docstring 参数描述填充字段描述
for param in docstring.params:
    if (name := param.arg_name) in parameters["properties"] and (
        description := param.description
    ):
        if "description" not in parameters["properties"][name]:
            parameters["properties"][name]["description"] = description

# 必填字段排序
parameters["required"] = sorted(
    k for k, v in parameters["properties"].items() if "default" not in v
)
```

这段逻辑遍历 docstring 中的参数描述，将它们注入到对应字段的 JSON Schema 中。关键细节：只有在字段还没有 description 时才注入（第 50 行的条件检查），避免覆盖 Pydantic `Field(description=...)` 中显式设置的描述。

顶层 description 的处理（第 57-64 行）优先使用 docstring 的短描述，如果没有则生成一个默认描述：

```python
if "description" not in schema:
    if docstring.short_description:
        schema["description"] = docstring.short_description
    else:
        schema["description"] = (
            f"Correctly extracted `{model.__name__}` with all "
            f"the required parameters with correct types"
        )
```

这个默认描述模板包含模型名称，实际上是一个轻量级的 prompt engineering——它暗示 LLM 需要"正确提取"并使用"正确的类型"，从而提高结构化输出的准确性。

### 最终输出格式

第 66-70 行返回标准的 OpenAI function schema 结构：

```python
return {
    "name": schema["title"],
    "description": schema["description"],
    "parameters": parameters,
}
```

`name` 来自 JSON Schema 的 `title`（即 Pydantic 模型的类名），`description` 来自上述的 docstring 处理，`parameters` 包含字段定义和必填列表。

## generate_anthropic_schema()——格式适配

### 基于 OpenAI Schema 的复用

`generate_anthropic_schema()`（第 73-90 行）展示了优雅的 schema 复用策略：

```python
@functools.lru_cache(maxsize=256)
def generate_anthropic_schema(model: type[BaseModel]) -> dict[str, Any]:
    openai_schema = generate_openai_schema(model)
    return {
        "name": openai_schema["name"],
        "description": openai_schema["description"],
        "input_schema": model.model_json_schema(),
    }
```

它复用了 `generate_openai_schema()` 的 `name` 和 `description`（包含 docstring 解析的结果），但 `input_schema` 使用原始的 Pydantic JSON Schema 而非 OpenAI 格式的 parameters。这是因为 Anthropic API 期望的 `input_schema` 是完整的 JSON Schema，包含 `title`、`description` 等 OpenAI 格式会过滤掉的字段。

注意这里存在一个双重缓存效应：`generate_anthropic_schema` 自身有 `@lru_cache`，它调用的 `generate_openai_schema` 也有 `@lru_cache`。第二次对同一个模型调用 `generate_anthropic_schema` 时，两层缓存都会命中，开销接近零。

## generate_gemini_schema()——废弃兼容

### 旧版 SDK 的桥接

`generate_gemini_schema()`（第 93-133 行）是一个被标记为废弃的函数，专门为旧版 `google-generativeai` SDK 提供支持：

```python
@functools.lru_cache(maxsize=256)
def generate_gemini_schema(model: type[BaseModel]) -> Any:
    warnings.warn(
        "generate_gemini_schema is deprecated. The google-generativeai "
        "library is being replaced by google-genai.",
        DeprecationWarning, stacklevel=2,
    )
    try:
        import importlib
        genai_types = cast(Any, importlib.import_module("google.generativeai.types"))
        openai_schema = generate_openai_schema(model)
        function = genai_types.FunctionDeclaration(
            name=openai_schema["name"],
            description=openai_schema["description"],
            parameters=map_to_gemini_function_schema(openai_schema["parameters"]),
        )
        return function
    except ImportError as e:
        raise ImportError(
            "google-generativeai is deprecated. Please install google-genai instead"
        ) from e
```

这个函数使用 `importlib.import_module()` 而非直接 `import`，是因为 `google.generativeai` 是可选依赖。如果未安装，在函数调用时才会抛出明确的错误信息，而不是在模块导入时就失败。

`map_to_gemini_function_schema()` 是一个来自 `instructor/providers/gemini/utils.py` 的辅助函数，负责将标准 JSON Schema 转换为 Gemini 特有的参数格式——比如处理类型映射、移除不支持的 schema 关键字等。

## @lru_cache 缓存策略

### 为什么缓存 Schema 生成

三个生成函数都使用了 `@functools.lru_cache(maxsize=256)` 装饰器。Schema 生成涉及 JSON Schema 提取、docstring 解析、字段遍历等多步操作，虽然单次开销不大，但在重试场景下同一个模型可能触发数十次生成。缓存确保了每个模型类的 schema 只生成一次。

`maxsize=256` 的选择意味着最多缓存 256 个不同模型的 schema。对于绝大多数应用来说，这个数字远超实际使用的模型数量。由于 LRU 缓存使用模型类（`type[BaseModel]`）作为键，相同的类对象在多次调用中会精确命中缓存。

### 缓存与继承的交互

一个微妙的点是：当 `openai_schema()` 装饰器（在 `instructor/processing/function_calls.py` 第 793-810 行）使用 `create_model()` 创建继承自原始模型和 `OpenAISchema` 的新模型时，这个新模型和原始模型是不同的类对象，因此会产生独立的缓存条目。这是符合预期的行为——新模型可能有不同的 MRO（方法解析顺序）和属性。

## OpenAISchema 基类

### 统一的 Schema 访问接口

`OpenAISchema`（`instructor/processing/function_calls.py` 第 113 行起）是一个 Pydantic BaseModel 子类，通过 `@classproperty` 提供了统一的 schema 访问接口：

```python
class OpenAISchema(BaseModel):
    model_config = ConfigDict(ignored_types=(classproperty,))

    @classproperty
    def openai_schema(cls) -> dict[str, Any]:
        return generate_openai_schema(cls)

    @classproperty
    def anthropic_schema(cls) -> dict[str, Any]:
        return generate_anthropic_schema(cls)

    @classproperty
    def gemini_schema(cls) -> Any:
        return generate_gemini_schema(cls)
```

`@classproperty` 是 Instructor 自定义的描述符（定义在 `instructor/utils/core.py`），允许像访问属性一样调用类方法：`MyModel.openai_schema` 而非 `MyModel.openai_schema()`。`ConfigDict(ignored_types=(classproperty,))` 告诉 Pydantic 忽略 `classproperty` 类型的属性，避免它们被误认为模型字段。

### from_response() 分发器

`from_response()`（第 141-263 行）是 OpenAISchema 最核心的方法，它根据 mode 将响应分发到对应的解析方法：

```python
@classmethod
def from_response(cls, completion, validation_context=None,
                  strict=None, mode=Mode.TOOLS):
    if mode == Mode.ANTHROPIC_TOOLS:
        return cls.parse_anthropic_tools(completion, validation_context, strict)
    if mode == Mode.ANTHROPIC_JSON:
        return cls.parse_anthropic_json(completion, validation_context, strict)
    # ... 针对每种 mode 的分发
    if mode in {Mode.TOOLS, Mode.MISTRAL_TOOLS, Mode.TOOLS_STRICT, ...}:
        return cls.parse_tools(completion, validation_context, strict)
    if mode in {Mode.JSON, Mode.JSON_SCHEMA, Mode.MD_JSON, ...}:
        return cls.parse_json(completion, validation_context, strict)
```

这个方法体现了 Mode 系统的实际作用——它是 schema 生成（请求端）和响应解析（响应端）之间的桥梁。每个 `parse_*` 方法知道如何从对应提供商的响应格式中提取结构化数据，并使用 `cls.model_validate_json()` 或 `cls.model_validate()` 进行 Pydantic 验证。

### openai_schema() 装饰器函数

`instructor/processing/function_calls.py` 第 793-810 行的 `openai_schema()` 函数将任意 Pydantic 模型包装为 OpenAISchema 子类：

```python
def openai_schema(cls: type[BaseModel]) -> OpenAISchema:
    schema = wraps(cls, updated=())(
        create_model(
            cls.__name__,
            __base__=(cls, OpenAISchema),
        )
    )
    return cast(OpenAISchema, schema)
```

`create_model()` 动态创建一个同时继承原始模型和 OpenAISchema 的新模型类。`wraps(cls, updated=())` 确保新类保留原始类的 `__name__`、`__doc__` 等元数据——这些元数据对 docstring 解析至关重要。`updated=()` 参数阻止 `wraps` 更新 `__dict__`，避免覆盖 Pydantic 生成的字段描述符。

## Schema 在处理管线中的位置

### 从模型到 API 参数

Schema 生成发生在 `handle_response_model()`（`instructor/processing/response.py` 第 405 行起）中。这个函数首先调用 `prepare_response_model()` 将用户的 Pydantic 模型包装为 OpenAISchema 子类，然后根据 mode 调用对应的 handler 函数。

每个 handler 函数内部会访问模型的 `openai_schema`、`anthropic_schema` 等属性，触发 schema 生成（或缓存命中），并将生成的 schema 注入到 API 请求参数中。例如，对于 `Mode.TOOLS`，schema 会被放入 `kwargs["tools"]` 列表中；对于 `Mode.ANTHROPIC_JSON`，schema 会被转换为系统提示词的一部分。

这种"延迟生成 + 缓存"的模式确保了 schema 只在真正需要时才被计算，而且每个模型类只计算一次。

## 本章小结

Schema 生成模块通过三个独立的函数——`generate_openai_schema()`、`generate_anthropic_schema()`、`generate_gemini_schema()`——将 Pydantic 模型转换为不同提供商能理解的格式。`generate_openai_schema()` 是基础生成器，其他函数复用其输出并进行格式适配。Docstring 解析将类文档自动转换为字段和模型的 description，默认描述模板中嵌入了轻量级的 prompt engineering。`@lru_cache(maxsize=256)` 确保了重复调用的零开销。`OpenAISchema` 基类通过 `@classproperty` 提供了统一的 schema 访问接口，`from_response()` 方法根据 Mode 分发到不同的解析逻辑。三个独立函数而非一个统一函数的设计选择，体现了对缓存粒度、类型安全和依赖隔离的综合考量。
