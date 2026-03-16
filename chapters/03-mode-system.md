# 第 3 章：Mode 模式系统

> 在 LLM 生态系统中，每个提供商都有自己独特的 API 格式——OpenAI 使用 function calling，Anthropic 使用 tool use，Gemini 有自己的 FunctionDeclaration。Instructor 通过一个精巧的枚举类 `Mode`，将这些差异统一收敛到一个声明式的选择点。理解 Mode 系统，就是理解 Instructor 如何在多提供商世界中保持统一接口的关键。

## 为什么需要模式系统

### 多提供商的现实困境

当你调用不同的 LLM API 时，获取结构化输出的方式截然不同。OpenAI 提供了 function calling 和 tool use 两种机制；Anthropic 将结构化输出放在 `tool_use` content block 中；Google Gemini 则使用自己的 `FunctionDeclaration` 格式。即使同一个提供商，也可能提供多种获取结构化数据的方式——比如 OpenAI 同时支持 tool calling、JSON mode 和 JSON Schema mode。

如果没有 Mode 系统，Instructor 的每一层代码都需要通过复杂的条件分支来判断当前使用的提供商和格式。Mode 枚举将"使用哪种 API 协议"这个决策封装成一个单一的值，让它在整个处理管线中流转，每一层只需要检查 `mode` 的值就能决定自己的行为。

### 设计核心思想

查看 `instructor/mode.py`（第 9-15 行），Mode 被定义为一个标准的 Python 枚举：

```python
class Mode(enum.Enum):
    """
    Mode enumeration for patching LLM API clients.

    Each mode determines how the library formats and structures requests
    to different provider APIs and how it processes their responses.
    """
```

每个 Mode 值决定了两件事情：第一，如何将 Pydantic 模型转换为 API 请求中的 schema 格式；第二，如何从 API 响应中解析出结构化数据。这种"一个枚举值驱动整条管线"的设计，是 Instructor 保持简洁 API 的基础。

## 模式全景：所有 Mode 分类

### OpenAI 模式族

OpenAI 作为 Instructor 最早支持的提供商，拥有最多的模式变体。在 `instructor/mode.py` 第 17-29 行定义了核心的 OpenAI 模式：

| 模式 | 枚举值 | 适用场景 |
|------|--------|----------|
| `FUNCTIONS` | `"function_call"` | 已废弃的 function calling |
| `TOOLS` | `"tool_call"` | 标准 tool calling，最常用 |
| `PARALLEL_TOOLS` | `"parallel_tool_call"` | 并行工具调用 |
| `TOOLS_STRICT` | `"tools_strict"` | 严格模式 tool calling |
| `JSON` | `"json_mode"` | JSON mode 输出 |
| `JSON_O1` | `"json_o1"` | 针对 o1 模型的 JSON 模式 |
| `MD_JSON` | `"markdown_json_mode"` | Markdown 包裹的 JSON |
| `JSON_SCHEMA` | `"json_schema_mode"` | JSON Schema 模式 |
| `RESPONSES_TOOLS` | `"responses_tools"` | Responses API 工具调用 |

其中 `TOOLS` 是默认模式，也是绝大多数场景下的推荐选择。`RESPONSES_TOOLS` 和 `RESPONSES_TOOLS_WITH_INBUILT_TOOLS`（第 28-29 行）是为 OpenAI 新的 Responses API 设计的模式。

### 第三方提供商模式族

从第 35 行开始，Mode 枚举定义了丰富的第三方提供商支持：

| 提供商 | 工具模式 | JSON 模式 |
|--------|----------|-----------|
| Anthropic | `ANTHROPIC_TOOLS`，`ANTHROPIC_PARALLEL_TOOLS`，`ANTHROPIC_REASONING_TOOLS` | `ANTHROPIC_JSON` |
| Mistral | `MISTRAL_TOOLS`，`MISTRAL_STRUCTURED_OUTPUTS` | — |
| Vertex AI | `VERTEXAI_TOOLS`，`VERTEXAI_PARALLEL_TOOLS` | `VERTEXAI_JSON` |
| Gemini | `GEMINI_TOOLS`，`GENAI_TOOLS`，`GENAI_STRUCTURED_OUTPUTS` | `GEMINI_JSON` |
| Cohere | `COHERE_TOOLS` | `COHERE_JSON_SCHEMA` |
| Cerebras | `CEREBRAS_TOOLS` | `CEREBRAS_JSON` |
| Fireworks | `FIREWORKS_TOOLS` | `FIREWORKS_JSON` |
| Writer | `WRITER_TOOLS` | `WRITER_JSON` |
| Bedrock | `BEDROCK_TOOLS` | `BEDROCK_JSON` |
| XAI | `XAI_TOOLS` | `XAI_JSON` |
| Perplexity | — | `PERPLEXITY_JSON` |

注意 Gemini 生态的复杂性：`GEMINI_TOOLS` 和 `GEMINI_JSON` 是旧版 `google-generativeai` 库的模式，而 `GENAI_TOOLS` 和 `GENAI_STRUCTURED_OUTPUTS` 是新版 `google-genai` 库的模式。这反映了 Google SDK 的迭代历史。

## 分类方法：tool_modes() 与 json_modes()

### 二元分类的意义

Mode 系统提供了两个分类方法，将所有模式划分为"工具模式"和"JSON 模式"两大类。这个分类在 `instructor/mode.py` 第 75-123 行定义。为什么需要这种分类？因为工具模式和 JSON 模式在请求构造和响应解析上有根本性的差异。

工具模式通过 API 的原生工具/函数调用机制传递 schema，LLM 返回结构化的工具调用结果。JSON 模式则通过系统提示词或 API 参数指示 LLM 直接输出 JSON 文本，然后从文本中解析结构化数据。

```python
@classmethod
def tool_modes(cls) -> set["Mode"]:
    """Returns a set of all tool-based modes."""
    return {
        cls.FUNCTIONS, cls.PARALLEL_TOOLS, cls.TOOLS,
        cls.TOOLS_STRICT, cls.ANTHROPIC_TOOLS,
        # ... 共 20 个工具模式
    }
```

`tool_modes()`（第 76-101 行）返回包含 20 个模式的集合，`json_modes()`（第 104-123 行）返回包含 14 个模式的集合。值得注意的是，`OPENROUTER_STRUCTURED_OUTPUTS` 和 `MISTRAL_STRUCTURED_OUTPUTS` 同时出现在两个集合中，因为它们的处理逻辑兼具两者的特征。

### 下游如何使用分类

这两个分类方法在 `instructor/processing/response.py` 的 `handle_response_model()` 函数中被广泛使用。当处理管线需要决定"是将 schema 放入 `tools` 参数还是放入系统提示词"时，只需检查 `mode in Mode.tool_modes()` 即可，无需逐一枚举所有模式。

## FUNCTIONS 废弃机制

### 渐进式废弃策略

OpenAI 的 function calling API 已被 tool calling 取代，但 Instructor 并没有直接删除 `FUNCTIONS` 模式，而是实现了一个优雅的渐进式废弃机制。在 `instructor/mode.py` 第 5-6 行定义了模块级的标志位：

```python
# Track if deprecation warning has been shown
_functions_deprecation_shown = False
```

第 126-140 行的 `warn_mode_functions_deprecation()` 类方法实现了"单次警告"的逻辑：

```python
@classmethod
def warn_mode_functions_deprecation(cls):
    global _functions_deprecation_shown
    if not _functions_deprecation_shown:
        warnings.warn(
            "The FUNCTIONS mode is deprecated and will be removed in future versions",
            DeprecationWarning,
            stacklevel=2,
        )
        _functions_deprecation_shown = True
```

使用模块级全局变量 `_functions_deprecation_shown` 而非类变量，是因为 Python 枚举类的特殊性——枚举成员会覆盖同名的类属性。`stacklevel=2` 确保警告信息指向调用者的代码行而非库内部，帮助用户快速定位需要修改的位置。

### 多点触发

这个废弃警告在两个地方被触发。第一处是 `instructor/core/client.py` 第 232-233 行，当用户创建 Instructor 客户端时指定了 `mode=Mode.FUNCTIONS`：

```python
if mode == instructor.Mode.FUNCTIONS:
    instructor.Mode.warn_mode_functions_deprecation()
```

第二处是 `instructor/processing/function_calls.py` 第 231-232 行，当实际解析响应时遇到 FUNCTIONS 模式。这种"创建时警告 + 使用时警告"的双重触发确保用户一定能看到废弃提示。

## 设计权衡：扁平枚举 vs 层级结构

### 为什么选择扁平枚举

一个自然的疑问是：为什么不将 Mode 设计成层级结构？比如 `Mode.OpenAI.TOOLS` 或 `Mode.Anthropic.JSON` 这样的嵌套形式，从代码组织角度看似乎更清晰。但 Instructor 选择了扁平的单层枚举，这是经过深思熟虑的权衡。

第一个原因是**模式匹配的简洁性**。Python 的枚举在 `if` 语句和 `dict` 查找中表现优异。在 `instructor/processing/response.py` 第 457-494 行的 `handle_response_model()` 函数中，所有模式被组织为一个字典映射：

```python
mode_handlers = {
    Mode.FUNCTIONS: handle_functions,
    Mode.TOOLS_STRICT: handle_tools_strict,
    Mode.TOOLS: handle_tools,
    # ... 30+ 个模式映射
}
```

如果使用层级结构，这种简洁的 O(1) 字典查找就需要额外的展平或双重查找逻辑。

第二个原因是**集合操作的便利性**。`tool_modes()` 和 `json_modes()` 返回的是普通的 `set`，可以直接用 `in` 操作符检查。跨提供商的分类（如同时归属 tool 和 JSON 分类的 `OPENROUTER_STRUCTURED_OUTPUTS`）在扁平结构中毫无障碍，但在层级结构中会导致归属歧义。

第三个原因是**向后兼容性**。用户代码中 `mode=Mode.TOOLS` 这样的写法已经成为 Instructor 的标准用法。扁平枚举确保新增提供商时不会破坏任何现有的 API 签名或用户代码。

### 命名约定作为隐式层级

虽然枚举本身是扁平的，但通过命名前缀实现了逻辑上的层级组织：`ANTHROPIC_TOOLS`、`ANTHROPIC_JSON`、`VERTEXAI_TOOLS`、`VERTEXAI_JSON`。这种"命名约定即结构"的方式在保持技术简洁性的同时，给开发者提供了清晰的心理模型——前缀标识提供商，后缀标识交互方式。

## Mode 在处理管线中的角色

Mode 值从创建 Instructor 客户端的那一刻起，就贯穿整条处理管线。在 `instructor/core/client.py` 第 224 行，Mode 被存储为 Instructor 实例的属性。在 `instructor/core/patch.py` 第 120 行，Mode 通过闭包被捕获到 `new_create_sync` 和 `new_create_async` 包装函数中。

随后，Mode 在管线的每个关键节点都发挥作用：`handle_response_model()` 根据 Mode 选择 schema 格式，`process_response()` 根据 Mode 选择解析策略，`handle_reask_kwargs()` 根据 Mode 选择重试时的消息格式。一个枚举值串联起了请求构造、响应解析和错误恢复三大环节。

## 本章小结

Mode 模式系统是 Instructor 多提供商架构的基石。它通过一个包含 30 多个成员的扁平枚举，将"使用哪种 API 协议"的决策封装为一个单一的声明式选择。`tool_modes()` 和 `json_modes()` 分类方法提供了高效的模式类型判断。FUNCTIONS 模式的废弃机制展示了如何在保持向后兼容的同时引导用户迁移。扁平枚举而非层级结构的选择，体现了在工程实践中优先考虑模式匹配效率、集合操作便利性和 API 稳定性的设计哲学。
