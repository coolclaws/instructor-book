# 第 18 章：Multimodal 多模态支持

> 现代 LLM 不再局限于文本——图像、音频、PDF 文档都可以作为输入。Instructor 通过 `Image`、`Audio`、`PDF` 三个核心类，将多模态内容的加载、验证、格式转换统一抽象为消息预处理流程，让开发者无需关心各提供商的格式差异。

## 架构定位：为什么放在 processing/ 目录

多模态支持的核心代码位于 `instructor/processing/multimodal.py`（约 1137 行），而非独立模块。这一设计决策反映了 Instructor 对多模态内容的定位：**它是消息预处理的一部分，不是独立的功能层**。

在 Instructor 的调用链中，用户构造的 `messages` 列表可能包含 `Image`、`Audio`、`PDF` 对象。在发送给 LLM API 之前，`convert_messages()` 函数会根据当前的 `Mode` 将这些对象转换为提供商要求的字典格式。这与模板引擎（templating）的角色类似——都是在"最终调用 API"之前对消息进行变换。

旧的导入路径 `instructor.multimodal` 仍然可用，但会触发 `DeprecationWarning`，提示用户迁移到 `instructor.processing.multimodal`（见 `instructor/multimodal.py` 第 12-16 行）。这种渐进式迁移策略在大型库中非常常见。

## Image 类：图像的统一抽象

`Image` 类（`instructor/processing/multimodal.py` 第 59-314 行）继承自 Pydantic `BaseModel`，包含三个核心字段：

```python
class Image(BaseModel):
    source: Union[str, Path]  # URL、文件路径或 base64 数据
    media_type: str           # MIME 类型
    data: Union[str, None]    # Base64 编码后的图像数据
```

### autodetect() 智能识别

`autodetect()` 是 `Image` 最重要的类方法（第 68-87 行），它通过一系列启发式规则自动判断图像来源：

1. 检查是否为 `data:image/...;base64,` 格式的 Data URI
2. 检查是否以 `http://` 或 `https://` 开头（URL）
3. 检查是否以 `gs://` 开头（Google Cloud Storage）
4. 尝试将字符串转为 `Path` 并检查文件是否存在
5. 最后回退到原始 base64 数据解析

这个"瀑布式"检测策略的设计意图是：**让用户传入任意格式的图像引用，由库自动处理**。`autodetect_safely()` 变体（第 93-105 行）在检测失败时返回原始字符串而非抛出异常，适用于批量处理场景。

### 工厂方法矩阵

| 方法 | 来源 | 缓存 | 验证 MIME |
|------|------|------|-----------|
| `from_url()` | HTTP/HTTPS URL | `@lru_cache` | 是 |
| `from_path()` | 本地文件路径 | `@lru_cache` | 是 |
| `from_base64()` | Data URI | 否 | 是 |
| `from_raw_base64()` | 纯 base64 字符串 | 否 | 魔数检测 |
| `from_gs_url()` | GCS gs:// URL | 否 | 是 |

`from_url()` 和 `from_path()` 使用 `@lru_cache` 装饰器缓存结果（第 185-186 行、第 206-207 行），避免重复下载或读取同一资源。`from_raw_base64()` 则通过文件魔数（magic bytes）检测图像类型——例如 JPEG 以 `\xff\xd8\xff` 开头，PNG 以 `\x89PNG\r\n\x1a\n` 开头（第 163-170 行）。这替代了 Python 3.13 中被移除的 `imghdr` 模块。

### MIME 类型白名单

所有图像格式验证都基于全局常量 `VALID_MIME_TYPES`（第 31 行）：

```python
VALID_MIME_TYPES = ["image/jpeg", "image/png", "image/gif", "image/webp"]
```

这四种格式是 OpenAI 和 Anthropic 共同支持的交集。代码注释中引用了两家的官方文档链接（第 29-30 行），说明这个列表是经过仔细核对的。

### 提供商格式转换

`Image` 提供三个 `to_*` 方法，将自身转换为不同提供商的 API 格式：

**`to_openai()`**（第 249-277 行）需要区分 Responses API 和 Chat Completions API。前者使用 `input_image` 类型，后者使用 `image_url` 类型。URL 图像可以直接传递引用，而 base64 数据则需要包装为 Data URI。

**`to_anthropic()`**（第 232-247 行）始终要求 base64 数据——即使原始来源是 URL，也需要先下载再编码。这是因为 Anthropic API 不接受图像 URL 引用。

**`to_genai()`**（第 279-313 行）使用 Google GenAI 的 `types.Part.from_bytes()` 构造内容块，需要传入原始字节数据和 MIME 类型。

## Audio 类：音频支持

`Audio` 类（第 316-473 行）的结构与 `Image` 高度对称，支持更丰富的音频格式：

```python
VALID_AUDIO_MIME_TYPES = [
    "audio/aac", "audio/flac", "audio/mp3", "audio/m4a",
    "audio/mpeg", "audio/mpga", "audio/mp4", "audio/opus",
    "audio/pcm", "audio/wav", "audio/webm",
]
```

`Audio` 的一个有趣细节在 `from_path()` 方法（第 394-415 行）中：它需要处理操作系统级别的 MIME 类型差异。在 Windows 上，AAC 文件被识别为 `audio/vnd.dlna.adts` 而非标准的 `audio/aac`，WAV 文件则可能被识别为 `audio/x-wav`（第 402-409 行）。这种平台兼容性处理体现了库的工程成熟度。

`Audio` 的 `to_anthropic()` 方法（第 456-457 行）直接抛出 `NotImplementedError`，因为 Anthropic 尚未支持音频输入。`to_openai()` 在 Responses API 模式下同样会抛出异常（第 448-449 行）。

## PDF 类：文档处理

`PDF` 类（第 503-861 行）是三个多模态类中最复杂的，因为它需要适配最多的提供商格式：

| 提供商 | 格式 | 方法 |
|--------|------|------|
| OpenAI | `file` / `input_file` + base64 | `to_openai()` |
| Anthropic | `document` + base64 或 URL | `to_anthropic()` |
| Google GenAI | `Part.from_bytes()` | `to_genai()` |
| Mistral | `document_url`（仅 URL） | `to_mistral()` |
| Bedrock | `document` + bytes 或 S3 URI | `to_bedrock()` |

`to_bedrock()` 方法（第 791-861 行）是最复杂的转换逻辑，它需要处理 S3 URI 解析、文件名清理（只允许字母数字和特定符号），以及 bytes 和 S3 两种数据来源。

### 缓存控制与变体类

`ImageWithCacheControl`（第 476-500 行）和 `PDFWithCacheControl`（第 864-871 行）是专门为 Anthropic 的 prompt caching 功能设计的子类。Anthropic 允许通过 `cache_control: {"type": "ephemeral"}` 标记内容块为可缓存，以减少重复请求的 token 消耗。

`PDFWithGenaiFile`（第 874-934 行）则支持 Google GenAI 的 File API，允许先上传 PDF 到 Google 服务器，再通过文件 URI 引用。`from_new_genai_file()` 包含重试逻辑（第 876-896 行），等待文件处理完成。

## 消息转换管线

整个多模态模块的最终出口是两个转换函数：

**`convert_contents()`**（第 937-982 行）将单条消息的 `content` 字段（可能包含字符串、字典、`Image`、`Audio`、`PDF`）统一转换为目标格式的字典列表。它根据 `Mode` 选择调用对应的 `to_*` 方法。

**`convert_messages()`**（第 1025-1090 行）是更高层的入口，遍历整个消息列表并调用 `convert_contents()`。当 `autodetect_images=True` 时，它还会调用 `autodetect_media()`（第 985-1022 行）尝试将字符串自动识别为多模态内容。

`autodetect_media()` 的检测策略是：先通过 Data URI 前缀快速判断，再通过 `mimetypes.guess_type()` 推断，最后逐一尝试 `Image`、`Audio`、`PDF` 的 `autodetect_safely()`。这种"先快后慢"的策略在保证正确性的同时优化了常见路径的性能。

## 本章小结

Instructor 的多模态支持体现了几个关键设计原则：

1. **统一抽象**：`Image`、`Audio`、`PDF` 共享相同的 `autodetect()` → 工厂方法 → `to_*()` 转换模式，学会一个就能理解其余两个
2. **预处理定位**：多模态内容被视为消息预处理步骤，而非独立功能层，与 Instructor 的整体架构一致
3. **白名单验证**：通过全局 MIME 类型常量严格限制支持的格式，避免运行时错误
4. **缓存优化**：`@lru_cache` 用于避免重复下载和文件读取
5. **平台兼容**：处理了 Windows 等平台的 MIME 类型差异，体现了工程成熟度
