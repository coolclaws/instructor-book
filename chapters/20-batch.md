# 第 20 章：Batch 批处理

> 当你需要处理成千上万条请求时，逐条调用 API 既慢又贵。Instructor 的批处理系统通过 `BatchProcessor[T]` 泛型类，将 JSONL 文件生成、批次提交、状态查询、结果解析统一为类型安全的工作流，并通过 Provider 后端模式屏蔽了 OpenAI 和 Anthropic 批处理 API 的巨大差异。

## 批处理系统的整体架构

Instructor 的批处理系统分布在 `instructor/batch/` 目录下，包含以下模块：

| 模块 | 文件 | 职责 |
|------|------|------|
| 处理器 | `processor.py`（293 行） | 核心编排逻辑 |
| 数据模型 | `models.py`（293 行） | 类型定义与状态规范化 |
| 请求构建 | `request.py`（176 行） | JSONL 行格式生成 |
| Provider 基类 | `providers/base.py`（57 行） | 抽象接口 |
| OpenAI 后端 | `providers/openai.py`（243 行） | OpenAI Batch API 适配 |
| Anthropic 后端 | `providers/anthropic.py`（244 行） | Anthropic Batch API 适配 |
| CLI 集成 | `cli/batch.py`（559 行） | 命令行工具 |

这个分层结构的设计意图是清晰的：`BatchProcessor` 负责编排，`BatchRequest` 负责格式化，`BatchProvider` 负责通信。

## BatchProcessor[T]：泛型编排器

`BatchProcessor` 类（`instructor/batch/processor.py` 第 18-292 行）是整个系统的入口。它是一个泛型类，类型参数 `T` 绑定到用户定义的 Pydantic 响应模型：

```python
class BatchProcessor(Generic[T]):
    def __init__(self, model: str, response_model: type[T]):
        self.model = model
        self.response_model = response_model
        self.provider_name, self.model_name = model.split("/", 1)
        self.provider = get_provider(self.provider_name)
```

构造函数要求 `model` 参数采用 `"provider/model-name"` 格式（如 `"openai/gpt-4o-mini"`），在第 27 行通过 `split("/", 1)` 解析出提供商名称和模型名。`get_provider()` 工厂函数根据提供商名称返回对应的 `BatchProvider` 实例。

### create_batch_from_messages()：JSONL 生成

这个方法（第 37-92 行）将消息列表转换为提供商格式的 JSONL 文件。它支持两种输出模式：

**文件模式**（`file_path` 不为 None）：逐行将 `BatchRequest` 序列化后追加到文件。如果文件已存在，先删除再创建（第 56-57 行），避免残留数据。

**内存模式**（`file_path` 为 None）：写入 `io.BytesIO` 缓冲区并返回。调用方负责缓冲区的生命周期管理。

每条消息被包装为 `BatchRequest` 对象，`custom_id` 自动生成为 `request-{i}` 格式（第 61 行）。这个 ID 是批处理结果关联的关键——稍后解析结果时，通过 `custom_id` 将响应映射回原始请求。

### submit_batch()：批次提交

第 94-112 行的 `submit_batch()` 方法将生成的文件提交给提供商 API：

```python
def submit_batch(self, file_path_or_buffer, metadata=None, **kwargs) -> str:
    if metadata is None:
        metadata = {"description": "Instructor batch job"}
    return self.provider.submit_batch(file_path_or_buffer, metadata=metadata, **kwargs)
```

默认 metadata 包含 `"description": "Instructor batch job"` 标识。`**kwargs` 透传给 Provider，允许传递特定于提供商的参数（如 OpenAI 的 `completion_window`）。

### parse_results()：结果解析与错误处理

`parse_results()` 方法（第 179-247 行）是批处理系统中最复杂的逻辑。它将提供商返回的 JSONL 字符串解析为类型安全的 `BatchResult` 列表。

解析流程分为三层错误处理：

1. **JSON 解析失败**（第 238-245 行）：行本身不是合法 JSON，生成 `json_parse_error` 类型的 `BatchError`
2. **数据提取失败**（第 209-236 行）：JSON 合法但无法从提供商格式中提取结构化数据，生成 `extraction_error`
3. **模型验证失败**（第 201-208 行）：数据提取成功但无法通过 `response_model` 验证，生成 `parsing_error`

`_extract_from_response()` 方法（第 249-292 行）封装了提供商特定的数据提取逻辑。OpenAI 的响应嵌套在 `response.body.choices[0].message.content` 中（第 254 行），而 Anthropic 则需要先检查 `result.type` 是否为 `"succeeded"`，再从 `tool_use` 或 `text` 类型的 content 中提取数据（第 270-285 行）。

## BatchResult 联合类型

`instructor/batch/models.py` 定义了批处理的结果类型系统。核心是一个联合类型（第 292-293 行）：

```python
BatchResult: TypeAlias = Union[BatchSuccess[T], BatchError]
```

**`BatchSuccess[T]`**（第 18-25 行）包含 `custom_id`、类型为 `T` 的 `result` 和固定为 `True` 的 `success` 标志：

```python
class BatchSuccess(BaseModel, Generic[T]):
    custom_id: str
    result: T
    success: bool = True
```

**`BatchError`**（第 28-35 行）包含 `error_type`、`error_message` 和可选的 `raw_data`，`success` 固定为 `False`。

这种设计类似于 Rust 的 `Result<T, E>` 或 Instructor 自身的 `Maybe[T]` 模式——调用者通过检查 `success` 字段（或 `isinstance` 检查）决定如何处理每条结果。

## BatchJobInfo：状态规范化

不同提供商对批处理状态的表达方式完全不同。`BatchJobInfo` 类（第 95-289 行）通过 `from_openai()` 和 `from_anthropic()` 两个类方法将原始响应规范化为统一结构。

状态映射是最典型的差异点：

| 统一状态 | OpenAI 原始状态 | Anthropic 原始状态 |
|----------|-----------------|-------------------|
| `PENDING` | `validating` | — |
| `PROCESSING` | `in_progress`, `finalizing` | `in_progress` |
| `COMPLETED` | `completed` | `ended` |
| `FAILED` | `failed` | `failed` |
| `CANCELLED` | `cancelled`, `cancelling` | `cancelled` |

时间戳的处理同样有差异：OpenAI 使用 Unix 时间戳（第 144-145 行的 `datetime.fromtimestamp()`），Anthropic 使用 ISO 8601 字符串（第 234-248 行的 `datetime.fromisoformat()`）。请求计数字段的命名也不同——OpenAI 用 `completed/failed`，Anthropic 用 `succeeded/errored`（第 261-273 行）。

## Provider 后端模式

`instructor/batch/providers/base.py` 定义了 `BatchProvider` 抽象基类（第 16-57 行），包含七个抽象方法：

```python
class BatchProvider(ABC):
    def submit_batch(self, file_path_or_buffer, metadata=None, **kwargs) -> str: ...
    def get_status(self, batch_id: str) -> dict[str, Any]: ...
    def retrieve_results(self, batch_id: str) -> str: ...
    def download_results(self, batch_id: str, file_path: str) -> None: ...
    def cancel_batch(self, batch_id: str) -> dict[str, Any]: ...
    def delete_batch(self, batch_id: str) -> dict[str, Any]: ...
    def list_batches(self, limit: int = 10) -> list[BatchJobInfo]: ...
```

`get_provider()` 工厂函数（`providers/__init__.py` 第 17-28 行）使用 `importlib.util.find_spec()` 检测已安装的 SDK，按需导入 Provider 类：

```python
if importlib.util.find_spec("openai") is not None:
    from .openai import OpenAIProvider
```

这避免了在只安装了 Anthropic SDK 的环境中强制引入 OpenAI 依赖。

### OpenAI Provider 的重试逻辑

`OpenAIProvider.retrieve_results()` 方法（`providers/openai.py` 第 87-143 行）包含一个精心设计的重试机制。批处理完成后，输出文件可能不会立即可用。代码使用渐进式退避策略（progressive backoff），从 5 秒开始，每次增加 1 秒，最大 15 秒，最多重试 10 次（第 113-136 行）。

### Anthropic Provider 的 API 兼容

Anthropic 的批处理 API 在撰写时仍处于 beta 阶段。代码中随处可见 `TODO(#batch-api-stable)` 注释和 `try/except AttributeError` 的回退逻辑（如 `providers/anthropic.py` 第 41-44 行），在 `client.messages.batches` 和 `client.beta.messages.batches` 之间自动切换。

## BatchRequest：请求格式化

`instructor/batch/request.py` 的 `BatchRequest` 类（第 43-175 行）负责将消息和响应模型转换为提供商特定的 JSONL 行格式。

**OpenAI 格式**（`to_openai_format()`，第 59-108 行）使用 `response_format.json_schema` 方式，并通过递归函数 `make_strict_schema()` 为所有 `object` 类型添加 `additionalProperties: false`，满足 OpenAI 的严格模式要求。

**Anthropic 格式**（`to_anthropic_format()`，第 110-152 行）使用 `tools` + `tool_choice` 方式，将响应模型转换为名为 `extract_data` 的工具定义。注意它还需要将 `system` 角色的消息从 `messages` 列表中提取出来，放到顶层的 `system` 参数中（第 121-128 行），因为 Anthropic 不允许 system 消息出现在 messages 数组中。

## CLI 集成

`instructor/cli/batch.py` 提供了基于 Typer 的命令行工具，包含以下子命令：

| 命令 | 功能 |
|------|------|
| `instructor batch list` | 查看批处理任务列表 |
| `instructor batch create` | 从 JSONL 消息文件创建批处理 |
| `instructor batch create-from-file` | 从预格式化文件提交批处理 |
| `instructor batch cancel` | 取消批处理任务 |
| `instructor batch results` | 获取批处理结果 |
| `instructor batch download-file` | 下载原始结果文件 |

`list` 命令支持 `--live` 模式（第 161-163 行），使用 Rich 的 `Live` 组件实现实时刷新的状态表格。`generate_table()` 函数（第 18-122 行）根据提供商类型显示不同的列——OpenAI 显示 Completed/Failed/Total，Anthropic 显示 Succeeded/Errored/Processing。

## 本章小结

Instructor 的批处理系统是一个典型的"Provider Pattern + 泛型"架构：

1. **类型安全的结果**：`BatchResult = BatchSuccess[T] | BatchError` 联合类型确保调用者必须处理成功和失败两种情况
2. **Provider 抽象**：通过 `BatchProvider` 基类和工厂函数，屏蔽了 OpenAI 和 Anthropic 批处理 API 的巨大差异
3. **状态规范化**：`BatchJobInfo` 将不同提供商的状态、时间戳、计数字段统一到一套标准模型中
4. **custom_id 关联**：自动生成的请求 ID 贯穿整个流程，从生成到结果解析保持一致
5. **渐进式兼容**：通过 `try/except` 和 `importlib` 检测，优雅地处理 API 版本变化和可选依赖
