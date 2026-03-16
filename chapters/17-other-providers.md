# 第 17 章：其他供应商与 Auto Client

> 当一个库需要支持超过 20 个 LLM 供应商时，代码组织就成了一个严肃的工程问题。是为每个供应商写一个独立模块，还是用一个巨大的分发函数统一管理？Instructor 选择了后者——`auto_client.py` 是整个项目中最大的单文件（1236 行），它用一个 `from_provider()` 函数封装了所有供应商的客户端创建逻辑。这个看似"违反单一职责"的设计，实际上是多供应商集成场景下的务实选择。

## from_provider() 自动供应商检测

### 统一入口的设计

`from_provider()` 函数定义在 `instructor/auto_client.py` 第 77-1236 行。它接受一个 `"provider/model-name"` 格式的字符串，自动识别供应商并创建对应的 Instructor 客户端：

```python
def from_provider(
    model: Union[str, KnownModelName],
    async_client: bool = False,
    cache: BaseCache | None = None,
    mode: Union[instructor.Mode, None] = None,
    **kwargs: Any,
) -> Union[Instructor, AsyncInstructor]:
```

函数首先通过字符串分割提取供应商名称和模型名称（第 124-132 行）：

```python
try:
    provider, model_name = model.split("/", 1)
except ValueError:
    raise ConfigurationError(
        'Model string must be in format "provider/model-name" ...'
    ) from None
```

这个看似简单的 `split("/", 1)` 蕴含着一个精妙的设计——使用 `maxsplit=1` 意味着模型名称本身可以包含斜杠。例如 `"bedrock/anthropic.claude-3-sonnet-20240229-v1:0"` 会被正确解析为供应商 `"bedrock"` 和模型名 `"anthropic.claude-3-sonnet-20240229-v1:0"`。

### 参数透传与缓存支持

`from_provider()` 通过 `**kwargs` 将额外参数透传给底层的供应商工厂函数。如果提供了 `cache` 参数，它会被注入到 `kwargs` 中一并传递（第 121-122 行）。`api_key` 参数则被特殊处理——从 `kwargs` 中提取后单独传递给各供应商，避免与供应商特定的参数冲突。

## 支持的供应商全景

### 供应商列表

`instructor/auto_client.py` 第 17-38 行定义了完整的供应商列表：

```python
supported_providers = [
    "openai", "azure_openai", "databricks", "anthropic",
    "google", "generative-ai", "vertexai", "mistral",
    "cohere", "perplexity", "groq", "writer",
    "bedrock", "cerebras", "deepseek", "fireworks",
    "ollama", "openrouter", "xai", "litellm",
]
```

这些供应商可以按照集成方式分为三类：

| 集成方式 | 供应商 | 说明 |
|---------|--------|------|
| OpenAI 兼容 | OpenAI，Azure OpenAI，Databricks，DeepSeek，Ollama，OpenRouter | 使用 `from_openai()` 适配 |
| 原生 SDK | Anthropic，Google，Mistral，Cohere，Groq，Writer，Cerebras，Fireworks，xAI | 使用专用 `from_xxx()` 适配 |
| 统一代理 | LiteLLM | 使用 `from_litellm()` 适配 |

### OpenAI 兼容供应商的处理

大量供应商选择兼容 OpenAI 的 API 格式，Instructor 利用这一点来减少代码重复。以 DeepSeek 为例（第 1044-1096 行）：

```python
elif provider == "deepseek":
    import openai
    from instructor import from_openai
    api_key = api_key or os.environ.get("DEEPSEEK_API_KEY")
    base_url = kwargs.pop("base_url", "https://api.deepseek.com")
    client = openai.OpenAI(api_key=api_key, base_url=base_url)
    result = from_openai(
        client, model=model_name,
        mode=mode if mode else instructor.Mode.TOOLS, **kwargs,
    )
```

模式是相同的：创建一个 `openai.OpenAI` 客户端但指向不同的 `base_url`，然后通过 `from_openai()` 创建 Instructor 实例。这种方式下，DeepSeek，OpenRouter，Ollama 等供应商共享了 OpenAI 适配器的全部处理逻辑。

### 原生 SDK 供应商的处理

不兼容 OpenAI API 的供应商需要各自的 SDK 和专用适配器。以 Groq 为例（第 642-673 行）：

```python
elif provider == "groq":
    import groq
    from instructor import from_groq
    client = (
        groq.AsyncGroq(api_key=api_key)
        if async_client
        else groq.Groq(api_key=api_key)
    )
    result = from_groq(client, model=model_name, **kwargs)
```

每个原生 SDK 供应商都有对应的 `from_xxx()` 工厂函数，封装了该供应商特有的模式映射和消息格式转换逻辑。

## Provider 枚举与 URL 模式匹配

### Provider 枚举

`instructor/utils/providers.py` 第 9-29 行定义了 `Provider` 枚举，列举了所有已知的供应商标识：

```python
class Provider(Enum):
    OPENAI = "openai"
    ANTHROPIC = "anthropic"
    GROQ = "groq"
    DATABRICKS = "databricks"
    DEEPSEEK = "deepseek"
    OPENROUTER = "openrouter"
    # ... 共 19 个值
    UNKNOWN = "unknown"
```

### get_provider() URL 检测

`get_provider()` 函数（第 32-76 行）通过检查 `base_url` 中的关键字来识别供应商：

```python
def get_provider(base_url: str) -> Provider:
    if "anyscale" in str(base_url):
        return Provider.ANYSCALE
    elif "together" in str(base_url):
        return Provider.TOGETHER
    elif "openai" in str(base_url):
        return Provider.OPENAI
    # ... 更多模式匹配
    return Provider.UNKNOWN
```

这个函数主要服务于 `from_openai()` 工厂函数——当用户传入一个自定义 `base_url` 的 OpenAI 客户端时，Instructor 通过 URL 识别实际供应商，从而应用正确的模式限制。注意检查顺序很重要：`"openai"` 的检查放在 `"openrouter"` 之前不会造成问题，因为 OpenRouter 的 URL 中不包含 "openai" 子串。

## 每个供应商如何映射到模式

不同供应商支持不同的模式，`from_provider()` 为每个供应商设置了合理的默认模式：

| 供应商 | 默认模式 | 可选模式 |
|--------|---------|---------|
| OpenAI | TOOLS | TOOLS_STRICT，JSON，PARALLEL_TOOLS，RESPONSES_TOOLS 等 |
| Anthropic | ANTHROPIC_TOOLS | ANTHROPIC_JSON，ANTHROPIC_REASONING_TOOLS |
| Google | GENAI_TOOLS | GENAI_JSON |
| Mistral | 由 from_mistral 决定 | MISTRAL_TOOLS 等 |
| Bedrock | BEDROCK_TOOLS（Claude）/ BEDROCK_JSON（其他） | 按模型类型自动选择 |

Bedrock 供应商的处理最为有趣（第 708-782 行）——它通过检查模型名称是否包含 `"anthropic"` 或 `"claude"` 来决定使用 `BEDROCK_TOOLS` 还是 `BEDROCK_JSON` 模式。这是因为 Bedrock 托管了多家供应商的模型，不同模型的能力不同。

## 懒导入模式

### importlib 延迟加载

`from_provider()` 中所有供应商的 SDK 导入都发生在对应的 `elif` 分支内部，而非文件顶部。例如：

```python
elif provider == "cohere":
    try:
        import cohere
        from instructor import from_cohere
        # 使用 cohere SDK ...
    except ImportError:
        raise ConfigurationError(
            "The cohere package is required to use the Cohere provider. "
            "Install it with `pip install cohere`."
        ) from None
```

这种懒导入模式有两个重要优势。第一，**降低安装门槛**。用户只需安装自己使用的供应商的 SDK，而不需要安装所有 20 个供应商的依赖包。如果所有导入都放在文件顶部，任何一个缺失的包都会导致整个模块无法加载。

第二，**加速启动时间**。Python 的 `import` 语句不仅加载模块代码，还会执行模块级别的初始化逻辑。延迟导入意味着只有在真正需要时才承担初始化成本。

### 错误消息的指导性

每个 `ImportError` 的处理都包含了具体的安装指令（如 `pip install cohere`），而不是简单地重新抛出异常。这种"可执行的错误消息"极大地降低了用户的排错成本。

## 为什么 auto_client.py 是最大的文件

`auto_client.py` 有 1236 行代码，是整个项目中最大的单文件。这看起来违反了"小文件，单一职责"的原则，但有合理的理由。

第一，**每个供应商的集成逻辑高度独立**。OpenAI 需要处理 `base_url`，`organization`，`timeout` 等十余个参数；Bedrock 需要处理 AWS 认证和区域配置；Google 需要处理 Vertex AI 标志和项目设置。这些逻辑之间没有共享代码，拆分到独立文件只会增加文件数量而不减少复杂度。

第二，**用户只需要了解一个入口**。`from_provider("openai/gpt-4")` 是最简洁的客户端创建方式。将所有供应商的逻辑集中在一个函数中，使得代码搜索和调试变得简单——用户只需在这个文件中搜索自己的供应商名称。

第三，**供应商列表是一个枚举性质的集合**。每新增一个供应商，就在 `if-elif` 链中增加一个分支，在 `supported_providers` 列表中增加一个条目。这种修改模式是可预测的，不会意外影响其他供应商的逻辑。

### 已弃用供应商的处理

文件中还包含对已弃用供应商的兼容处理。`"vertexai"` 和 `"generative-ai"` 两个供应商名称已被标记为弃用（第 850-856 行和第 918-924 行），它们会发出 `DeprecationWarning` 并重定向到 `"google"` 供应商：

```python
elif provider == "vertexai":
    warnings.warn(
        "The 'vertexai' provider is deprecated. Use 'google' provider with "
        "vertexai=True instead.",
        DeprecationWarning, stacklevel=2,
    )
```

这种渐进式弃用策略确保了向后兼容性——旧代码不会立刻崩溃，但用户会收到升级提示。

## Ollama 的智能模式选择

Ollama 的处理（第 974-1042 行）展示了一个有趣的自适应逻辑。不是所有本地模型都支持函数调用，因此 `from_provider()` 维护了一个支持工具调用的模型列表：

```python
tool_capable_models = {
    "llama3.1", "llama3.2", "llama4", "mistral-nemo",
    "firefunction-v2", "command-a", "command-r", "qwen2.5", "qwen3", ...
}
supports_tools = any(
    capable_model in model_name.lower()
    for capable_model in tool_capable_models
)
default_mode = instructor.Mode.TOOLS if supports_tools else instructor.Mode.JSON
```

如果模型名称匹配已知的工具支持列表，就使用 `TOOLS` 模式；否则退化到 `JSON` 模式。这种启发式方法避免了用户手动查阅每个模型的能力文档。

## 本章小结

本章分析了 Instructor 的多供应商支持架构。`from_provider()` 函数通过 `"provider/model-name"` 格式的字符串实现了自动供应商检测和客户端创建，支持超过 20 个供应商。供应商按集成方式分为三类：OpenAI 兼容（复用 `from_openai()`），原生 SDK（各自的 `from_xxx()`），以及统一代理（LiteLLM）。`Provider` 枚举和 `get_provider()` URL 检测函数为 `from_openai()` 提供供应商识别能力。懒导入模式确保用户只需安装自己使用的 SDK，不必承担全部依赖。`auto_client.py` 虽然是最大的单文件，但其线性的 if-elif 结构使得每个供应商的集成逻辑高度独立、易于维护和扩展。
