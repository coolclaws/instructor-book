# 附录 B：核心类型速查

> 本附录汇总 Instructor 中最常用的类型，包括其所在文件、简要说明和关键方法，方便读者在阅读源码时快速查阅。

## 客户端与配置类型

| 类型 | 文件路径 | 说明 | 关键方法/属性 |
|------|---------|------|-------------|
| `Instructor` | `instructor/core/client.py` | 同步客户端包装器，持有原始 client 和 Mode | `create()`, `create_partial()`, `create_iterable()`, `create_with_completion()` |
| `AsyncInstructor` | `instructor/core/client.py` | 异步客户端包装器，API 与 `Instructor` 镜像 | 同上（异步版本） |
| `Mode` | `instructor/mode.py` | 枚举，定义结构化输出的传输模式 | `TOOLS`, `JSON`, `FUNCTIONS`, `ANTHROPIC_TOOLS`, `GEMINI_TOOLS` 等 |
| `Provider` | `instructor/utils/providers.py` | 枚举，标识 LLM 提供商类型 | `OPENAI`, `ANTHROPIC`, `GEMINI`, `MISTRAL`, `COHERE` 等 |

## Hook 系统类型

| 类型 | 文件路径 | 说明 | 关键方法/属性 |
|------|---------|------|-------------|
| `Hooks` | `instructor/core/hooks.py` | Hook 管理器，注册和触发回调 | `on()`, `off()`, `emit()`, `clear()` |
| `HookName` | `instructor/core/hooks.py` | 枚举，定义 Hook 事件名称 | `COMPLETION_KWARGS`, `PARSE_COMPLETION`, `COMPLETION_ERROR`, `COMPLETION_RESPONSE` |

## 响应模型类型

| 类型 | 文件路径 | 说明 | 关键方法/属性 |
|------|---------|------|-------------|
| `Partial[T]` | `instructor/dsl/partial.py` | 泛型包装器，支持流式渐进解析 | `model_from_chunks()`, `get_partial_model()` |
| `IterableModel` | `instructor/dsl/iterable.py` | 流式列表生成包装器 | `tasks_from_chunks()`, `IterableBase` |
| `Maybe[T]` | `instructor/dsl/maybe.py` | 容错包装器，允许 LLM 报告无法提取的情况 | `result: T | None`, `error: bool`, `message: str` |
| `ParallelBase` | `instructor/dsl/parallel.py` | 并行工具调用的基类 | `from_response()` |

## Schema 与验证类型

| 类型 | 文件路径 | 说明 | 关键方法/属性 |
|------|---------|------|-------------|
| `OpenAISchema` | `instructor/function_calls.py` | 基础 Schema 类，将 Pydantic 模型转为 OpenAI function schema | `openai_schema`, `from_response()`, `model_json_schema()` |

## 多模态类型

| 类型 | 文件路径 | 说明 | 关键方法/属性 |
|------|---------|------|-------------|
| `Image` | `instructor/processing/multimodal.py` | 图像抽象，支持 URL、路径、base64 | `autodetect()`, `from_url()`, `from_path()`, `to_openai()`, `to_anthropic()` |
| `Audio` | `instructor/processing/multimodal.py` | 音频抽象，支持 11 种格式 | `autodetect()`, `from_url()`, `from_path()`, `to_openai()`, `to_genai()` |
| `PDF` | `instructor/processing/multimodal.py` | PDF 文档抽象 | `autodetect()`, `from_url()`, `from_path()`, `to_openai()`, `to_anthropic()`, `to_bedrock()` |
| `ImageWithCacheControl` | `instructor/processing/multimodal.py` | 带 Anthropic 缓存控制的 Image 子类 | `from_image_params()`, `cache_control` |

## 批处理类型

| 类型 | 文件路径 | 说明 | 关键方法/属性 |
|------|---------|------|-------------|
| `BatchProcessor[T]` | `instructor/batch/processor.py` | 泛型批处理编排器 | `create_batch_from_messages()`, `submit_batch()`, `retrieve_results()`, `parse_results()` |
| `BatchSuccess[T]` | `instructor/batch/models.py` | 成功的批处理结果 | `custom_id`, `result: T`, `success: True` |
| `BatchError` | `instructor/batch/models.py` | 失败的批处理结果 | `custom_id`, `error_type`, `error_message`, `success: False` |
| `BatchResult` | `instructor/batch/models.py` | 联合类型别名 `BatchSuccess[T] | BatchError` | — |
| `BatchJobInfo` | `instructor/batch/models.py` | 规范化的批处理任务信息 | `from_openai()`, `from_anthropic()`, `status`, `timestamps` |
| `BatchProvider` | `instructor/batch/providers/base.py` | 批处理 Provider 抽象基类 | `submit_batch()`, `retrieve_results()`, `cancel_batch()` |

## 异常类型

| 类型 | 文件路径 | 说明 | 关键方法/属性 |
|------|---------|------|-------------|
| `InstructorRetryException` | `instructor/core/exceptions.py` | 重试耗尽后抛出的异常 | `messages`, `last_completion`, `n_attempts` |
| `FailedAttempt` | `instructor/core/exceptions.py` | 单次失败尝试的记录 | `response`, `error`, `args`, `kwargs` |
| `MultimodalError` | `instructor/core/exceptions.py` | 多模态内容处理错误 | `content_type`, `file_path` |
