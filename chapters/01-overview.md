# 第 1 章：项目概览

> 大语言模型（LLM）天生输出自由文本，而工程实践需要类型安全的结构化数据。Instructor 正是连接这两个世界的桥梁——它让你用 Pydantic BaseModel 描述期望的输出格式，由库自动完成 JSON Schema 生成、提示注入、响应解析、校验与重试，把"希望 LLM 返回正确 JSON"变成"保证拿到合法的 Python 对象"。

## 1.1 Instructor 解决什么问题

### 非结构化输出的困境

当我们调用 OpenAI、Anthropic 或 Google 的聊天 API 时，返回值是一段自然语言文本。要从中提取姓名、年龄、地址等字段，传统做法是写正则表达式或手动解析 JSON 字符串。这种方式存在三个核心问题：

1. **不可靠**——LLM 可能返回格式不一致的 JSON，甚至夹杂额外解释文字。
2. **不安全**——缺少类型校验，字段缺失或类型错误只能在运行时暴露。
3. **不可复用**——每换一个 provider 就要重写解析逻辑。

### Instructor 的答案

Instructor 的核心思路可以用一句话概括：**用 Pydantic BaseModel 定义输出 schema，自动生成 JSON Schema 注入到 LLM 请求中，再用 Pydantic 校验 LLM 的返回，校验失败则自动重试。** 这一设计把"非结构化文本"转换为"经过类型验证的 Python 对象"，整个过程对开发者近乎透明。

## 1.2 版本与项目定位

Instructor 当前版本为 **1.14.4**（见 `instructor/__init__.py` 第 3 行的 `__version__ = "1.14.4"`），而 `pyproject.toml` 第 27 行记录的发布版本为 `1.14.5`。项目由 Jason Liu 与 Ivan Leo 维护，采用 MIT 许可证，仓库地址为 `https://github.com/instructor-ai/instructor`。

```python
# instructor/__init__.py 第 3 行
__version__ = "1.14.4"
```

项目自身的定位非常明确——`pyproject.toml` 第 28 行的描述只有五个词：

```
description = "structured outputs for llm"
```

简洁却精准：为 LLM 提供结构化输出。

## 1.3 设计哲学

### Pydantic 驱动

Instructor 的一切围绕 Pydantic 展开。开发者定义一个继承自 `BaseModel` 的类，Instructor 负责：

- 将其转换为 JSON Schema（供 LLM 理解期望格式）
- 将 LLM 返回的 JSON 字符串反序列化为该模型实例
- 利用 Pydantic 的 validator 机制做业务级校验

这意味着你已经熟悉的 Pydantic 技巧——`Field(description=...)`、自定义 validator、嵌套模型——全部可以直接复用。

### 类型安全

从 `core/client.py` 第 30 行可以看到泛型约束：

```python
T = TypeVar("T", bound=Union[BaseModel, "Iterable[Any]", "Partial[Any]"])
```

`create` 方法返回的类型与传入的 `response_model` 严格对应，IDE 的自动补全和类型检查在编译期就能发现错误。

### 自动重试

当 Pydantic 校验失败时，Instructor 不会直接抛异常，而是进入重试循环。重试由 `tenacity` 库驱动（见 `core/retry.py`），默认尝试 3 次。每次重试会将校验错误信息回传给 LLM，让它"知道哪里错了"并修正输出。这一机制在源码中称为 **reask**。

## 1.4 核心使用模式

Instructor 的典型用法只需三步：**patch → create → 拿到验证后的模型**。

```python
import instructor
import openai
from pydantic import BaseModel

# 第 1 步：patch——用 from_openai 包装原生客户端
client = instructor.from_openai(openai.OpenAI())

# 第 2 步：定义期望的输出结构
class User(BaseModel):
    name: str
    age: int

# 第 3 步：create——像调用普通 OpenAI API 一样，多传一个 response_model
user = client.chat.completions.create(
    model="gpt-4o-mini",
    messages=[{"role": "user", "content": "提取：张三，28 岁"}],
    response_model=User,
)

print(user)  # User(name='张三', age=28)
```

这段代码背后发生了什么？让我们跟踪一次完整调用。

## 1.5 架构全景：一次调用的旅程

### 步骤一：from_openai 创建 Instructor 实例

`from_openai`（`core/client.py` 第 789-873 行）接收原生 `openai.OpenAI` 客户端，调用 `instructor.patch` 将 `client.chat.completions.create` 方法包装成一个增强版函数，然后用它构造 `Instructor` 实例。

```python
# core/client.py 第 836-853 行
return Instructor(
    client=client,
    create=instructor.patch(
        create=client.chat.completions.create,
        mode=mode,
    ),
    mode=mode,
    provider=provider,
    **kwargs,
)
```

### 步骤二：patch 注入拦截逻辑

`patch` 函数（`core/patch.py` 第 117-290 行）用 `@wraps` 装饰原始 `create` 函数，在调用前后分别执行两件事：

1. **调用前**——`handle_response_model` 将 Pydantic 模型转换为 JSON Schema 并注入到请求参数中（如 `tools`、`response_format` 等字段）。
2. **调用后**——进入 `retry_sync` 或 `retry_async` 重试循环。

```python
# core/patch.py 第 238-268 行（同步路径简化）
response_model, new_kwargs = handle_response_model(
    response_model=response_model, mode=mode, **kwargs
)
response = retry_sync(
    func=func,
    response_model=response_model,
    context=context,
    max_retries=max_retries,
    kwargs=new_kwargs,
    mode=mode,
)
```

### 步骤三：retry 循环与 process_response

`retry_sync`（`core/retry.py` 第 143-296 行）使用 `tenacity.Retrying` 驱动重试。每次尝试的流程为：

1. 通过 Hooks 发出 `completion:kwargs` 事件
2. 调用原始 `func`（即 OpenAI API）获得响应
3. 调用 `process_response` 将响应解析为 Pydantic 模型
4. 若 `ValidationError` 或 `JSONDecodeError`，调用 `handle_reask_kwargs` 将错误信息追加到 messages 中，再抛出异常触发下一次重试

```python
# core/retry.py 第 199-206 行
return process_response(
    response=response,
    response_model=response_model,
    validation_context=context,
    strict=strict,
    mode=mode,
    stream=stream,
)
```

### 步骤四：返回验证后的模型

`process_response`（`processing/response.py` 第 279-394 行）根据 `response_model` 的类型分发处理：普通 BaseModel 调用 `from_response`，流式 Partial 模型走流式路径，并行工具调用走 ParallelBase 路径。最终返回一个附带 `_raw_response` 属性的 Pydantic 实例。

整条链路可以用下图概括：

```
from_openai(client)
  └─ patch(create) → 增强版 create 函数
       └─ handle_response_model → 注入 JSON Schema
       └─ retry_sync / retry_async
            ├─ func() → LLM API 调用
            ├─ process_response → Pydantic 校验
            ├─ 成功 → 返回模型实例
            └─ 失败 → handle_reask_kwargs → 重试
```

## 1.6 关键特性一览

| 特性 | 说明 | 对应模块 |
|------|------|----------|
| 多 Provider 支持 | 15+ 个 provider 的 `from_xxx` 工厂函数 | `providers/` |
| 40+ 种模式 | Tool Call、JSON Mode、Structured Output 等 | `mode.py` |
| 流式输出 | `Partial` 渐进返回、`IterableModel` 逐条返回 | `dsl/partial.py`、`dsl/iterable.py` |
| 批处理 | 大规模离线请求的 `BatchProcessor` | `batch/` |
| Hooks 系统 | 请求/响应/错误各阶段可插拔钩子 | `core/hooks.py` |
| 多模态 | 图片、音频等非文本输入支持 | `processing/multimodal.py` |
| 缓存 | 基于 diskcache 的响应缓存 | `cache/` |
| 模板 | Jinja2 模板化消息构建 | `templating.py` |

Provider 的懒加载方式值得一提。在 `__init__.py` 第 79-154 行，每个 provider 都通过 `importlib.util.find_spec` 检测对应 SDK 是否已安装，只有安装了才导入对应的 `from_xxx` 函数。这避免了强制安装所有 SDK 的依赖膨胀问题。

```python
# instructor/__init__.py 第 79-82 行
if importlib.util.find_spec("anthropic") is not None:
    from .providers.anthropic.client import from_anthropic
    __all__ += ["from_anthropic"]
```

## 本章小结

Instructor 是一个以 Pydantic 为核心的 LLM 结构化输出库。它解决了从非结构化文本中可靠提取类型安全数据的问题，设计哲学围绕三个支柱：Pydantic 驱动的 schema 定义、泛型保证的类型安全、tenacity 驱动的自动重试。一次典型调用经历 `from_openai` → `patch` → `handle_response_model` → `retry` → `process_response` 五个阶段，最终将 LLM 的自由文本转化为经过验证的 Python 对象。在后续章节中，我们将逐层深入这些模块的实现细节。
