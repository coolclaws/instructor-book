# 第 2 章：仓库结构

> 理解一个开源项目，最好从它的目录布局开始。目录结构是架构意图的外在表达——哪些模块被放在一起，哪些被刻意分开，往往比文档更真实地反映设计者的思考。本章将逐层拆解 Instructor 的仓库结构，帮助读者建立一张完整的"代码地图"。

## 2.1 顶层文件概览

Instructor 仓库的顶层包含以下关键文件和目录：

```
instructor-src/
├── pyproject.toml          # 项目元数据、依赖、构建配置
├── README.md               # 项目介绍与使用指南
├── LICENSE                 # MIT 许可证
├── CHANGELOG.md            # 版本变更记录
├── CONTRIBUTING.md         # 贡献指南
├── requirements.txt        # 核心依赖锁定
├── mkdocs.yml              # 文档站点配置
├── uv.lock                 # uv 包管理器锁文件
├── instructor/             # 主包源码
├── tests/                  # 测试套件
├── docs/                   # 文档源文件
├── examples/               # 示例代码
└── scripts/                # 构建与维护脚本
```

项目使用 `hatchling` 作为构建后端（`pyproject.toml` 第 32-33 行），并提供了一个 CLI 入口点（第 106 行）：

```toml
[project.scripts]
instructor = "instructor.cli.cli:app"
```

这意味着安装后可以直接在命令行执行 `instructor` 命令，入口是 `cli/cli.py` 中的 `app` 对象（基于 Typer 框架）。

## 2.2 instructor/ 包结构

主包共包含约 **100 个 Python 文件**，总代码量约 **19,875 行**。按功能可划分为以下子模块：

```
instructor/
├── __init__.py             # 包入口，版本号，公开 API 导出
├── mode.py                 # Mode 枚举，定义 40+ 种模式
├── core/                   # 核心引擎
│   ├── client.py           # Instructor / AsyncInstructor 类
│   ├── patch.py            # patch 函数，拦截 create 调用
│   ├── retry.py            # 重试逻辑（tenacity 集成）
│   ├── hooks.py            # 事件钩子系统
│   └── exceptions.py       # 自定义异常层次
├── processing/             # 请求/响应处理
│   ├── response.py         # handle_response_model / process_response
│   ├── function_calls.py   # OpenAISchema 基类
│   ├── multimodal.py       # 图片/音频等多模态消息转换
│   ├── schema.py           # JSON Schema 生成
│   └── validators.py       # 处理层校验器
├── providers/              # Provider 适配层
│   ├── openai/             # OpenAI（含 OpenRouter 等兼容服务）
│   ├── anthropic/          # Anthropic Claude
│   ├── gemini/             # Google Gemini（旧版）
│   ├── genai/              # Google GenAI（新版）
│   ├── vertexai/           # Google Vertex AI
│   ├── mistral/            # Mistral AI
│   ├── cohere/             # Cohere
│   ├── groq/               # Groq
│   ├── bedrock/            # AWS Bedrock
│   ├── fireworks/          # Fireworks AI
│   ├── cerebras/           # Cerebras
│   ├── writer/             # Writer
│   ├── perplexity/         # Perplexity
│   └── xai/                # xAI
├── dsl/                    # 领域特定语言扩展
│   ├── partial.py          # Partial 流式渐进输出
│   ├── iterable.py         # IterableModel 逐条流式
│   ├── maybe.py            # Maybe 容错包装
│   ├── parallel.py         # 并行工具调用
│   ├── citation.py         # 引用混入
│   ├── simple_type.py      # 简单类型适配器
│   └── validators.py       # DSL 层校验器
├── batch/                  # 批处理系统
│   ├── processor.py        # BatchProcessor 核心逻辑
│   ├── models.py           # 批处理数据模型
│   ├── request.py          # BatchRequest 定义
│   └── providers/          # 各 provider 的批处理适配
├── validation/             # 校验工具
│   ├── llm_validators.py   # 基于 LLM 的校验器
│   └── async_validators.py # 异步校验器
├── utils/                  # 通用工具
│   ├── core.py             # 核心工具函数
│   └── providers.py        # Provider 枚举与检测
├── cache/                  # 响应缓存
│   └── __init__.py         # 基于 diskcache 的缓存实现
├── cli/                    # 命令行工具
│   ├── cli.py              # Typer CLI 入口
│   ├── batch.py            # 批处理 CLI 命令
│   ├── jobs.py             # 作业管理
│   └── usage.py            # 用量查询
├── templating.py           # Jinja2 模板支持
├── distil.py               # 微调数据蒸馏
├── multimodal.py           # 多模态兼容层（已迁移）
├── auto_client.py          # from_provider 自动客户端
└── _types/                 # 内部类型别名
```

## 2.3 关键文件角色表

下表列出了最重要的源文件及其职责和代码规模：

| 文件路径 | 行数 | 职责 |
|----------|------|------|
| `processing/response.py` | 697 | 请求参数准备与响应解析的中央调度器 |
| `core/client.py` | 912 | `Instructor` 和 `AsyncInstructor` 类定义 |
| `core/retry.py` | 453 | `retry_sync` / `retry_async` 重试引擎 |
| `core/patch.py` | 313 | `patch` 函数，拦截并增强 `create` 调用 |
| `core/hooks.py` | 347 | Hooks 事件系统，5 种钩子类型 |
| `core/exceptions.py` | 601 | 异常体系，含 `InstructorRetryException` |
| `mode.py` | 140 | `Mode` 枚举，40+ 种提供者/格式模式 |
| `dsl/partial.py` | 1,071 | `Partial` 流式渐进输出实现 |
| `dsl/iterable.py` | 681 | `IterableModel` 流式逐条输出 |
| `processing/multimodal.py` | 1,136 | 图片/音频多模态消息处理 |
| `auto_client.py` | 1,236 | `from_provider` 自动检测并创建客户端 |
| `providers/gemini/utils.py` | 1,309 | Gemini/VertexAI/GenAI 工具函数（最大单文件） |

## 2.4 依赖分析

### 核心依赖

`pyproject.toml` 第 12-25 行声明了 12 个核心依赖：

| 依赖 | 版本范围 | 用途 |
|------|----------|------|
| `pydantic` | >=2.8.0, <3.0.0 | 数据模型定义与校验 |
| `pydantic-core` | >=2.18.0, <3.0.0 | Pydantic 底层 Rust 引擎 |
| `openai` | >=2.0.0, <3.0.0 | OpenAI SDK（也是默认通信层） |
| `tenacity` | >=8.2.3, <10.0.0 | 重试机制 |
| `jiter` | >=0.6.1, <0.13 | 高性能 JSON 解析（Rust 实现） |
| `jinja2` | >=3.1.4, <4.0.0 | 消息模板引擎 |
| `typer` | >=0.9.0, <1.0.0 | CLI 框架 |
| `rich` | >=13.7.0, <15.0.0 | 终端美化输出 |
| `aiohttp` | >=3.9.1, <4.0.0 | 异步 HTTP 客户端 |
| `docstring-parser` | >=0.16, <1.0 | 从 docstring 提取参数描述 |
| `requests` | >=2.32.3, <3.0.0 | 同步 HTTP 客户端 |
| `diskcache` | >=5.6.3 | 磁盘缓存 |

这里的设计选择值得关注。`openai` 被列为核心依赖而非可选依赖，是因为 Instructor 的整个类型系统建立在 OpenAI SDK 的类型定义之上——即使你使用 Anthropic 或 Gemini，底层的 `ChatCompletionMessageParam` 等类型仍然来自 openai 包。

### 可选 Provider 依赖

每个非 OpenAI 的 provider 都作为可选依赖组提供。例如 `pyproject.toml` 第 85-97 行：

```toml
anthropic = ["anthropic==0.76.0", "xmltodict>=0.13,<1.1"]
groq = ["groq>=0.4.2,<1.1.0"]
bedrock = ["boto3<2.0.0,>=1.34.0"]
```

安装方式为 `pip install instructor[anthropic]`，只拉取需要的 SDK。

## 2.5 Provider 适配层设计

`providers/` 目录包含 14 个子目录，每个子目录通常包含两到三个文件：

- `client.py`——`from_xxx` 工厂函数，构造 `Instructor` 或 `AsyncInstructor`
- `utils.py`——`handle_xxx_tools` / `handle_xxx_json` / `reask_xxx_tools` 等函数
- `__init__.py`——包初始化

这种"client + utils"的分离是有意为之的。`client.py` 负责构建客户端实例，只在对应 SDK 安装时才被导入（通过 `__init__.py` 的 `importlib.util.find_spec` 守卫）。而 `utils.py` 中的 handler 函数会被 `processing/response.py` 静态导入，因为它们的签名统一，不依赖第三方 SDK 的类型。

`processing/response.py` 的 `handle_response_model` 函数（第 405-525 行）维护了一张 Mode → handler 的映射表，覆盖所有 34 种模式。这是整个多 provider 架构的枢纽。

## 2.6 入口点与懒加载模式

`__init__.py`（154 行）承担了两个职责：

**职责一：直接导出核心 API。** 第 5-33 行无条件导入 `Mode`、`Instructor`、`from_openai`、`patch` 等核心符号，无论安装了哪些 provider 都可用。

**职责二：条件导出 Provider 工厂。** 第 79-154 行通过 `importlib.util.find_spec` 检测 SDK 可用性，仅在 SDK 存在时才导入对应的 `from_xxx` 函数。这种模式的好处是：

1. `import instructor` 永远不会因为缺少可选 SDK 而失败
2. 只有真正使用某个 provider 时才需要安装对应的 SDK
3. `__all__` 列表动态扩展，`dir(instructor)` 只显示当前可用的 API

此外，为了保持向后兼容，`client.py`、`patch.py`、`process_response.py`、`hooks.py` 四个顶层文件都被保留为"兼容垫片"（shim），通过 `__getattr__` 懒加载实际模块并发出 `DeprecationWarning`。以 `client.py` 为例（第 9-25 行）：

```python
def __getattr__(name: str):
    warnings.warn(
        f"Importing from 'instructor.client' is deprecated ...",
        DeprecationWarning,
        stacklevel=2,
    )
    from .core import client as core_client
    if hasattr(core_client, name):
        return getattr(core_client, name)
    raise AttributeError(...)
```

这种设计让已有代码中的 `from instructor.client import Instructor` 仍然可以工作，同时引导用户迁移到 `from instructor.core.client import Instructor`。

## 2.7 测试组织

`tests/` 目录包含约 **126 个 Python 文件**，组织为：

```
tests/
├── conftest.py             # 公共 fixture
├── test_*.py               # 顶层单元测试（约 30 个文件）
├── dsl/                    # DSL 模块测试
├── processing/             # 处理层测试
├── llm/                    # 需要 API Key 的集成测试
├── genai/                  # Google GenAI 专项测试
└── docs/                   # 文档中代码示例的测试
```

`pyproject.toml` 第 42-46 行定义了三个 pytest marker：

```toml
markers = [
    "unit: marks tests as unit tests (fast, no external dependencies)",
    "integration: marks tests as integration tests (may require API keys)",
    "llm: marks tests that make LLM API calls",
]
```

这种分层标记让 CI 可以快速运行 `unit` 测试，仅在需要时触发昂贵的 `llm` 测试。

## 2.8 模块间依赖关系

理解了目录结构后，让我们看看模块间的调用关系。核心数据流是单向的：

```
__init__.py (入口)
  ↓
core/client.py (Instructor 类)
  ↓
core/patch.py (拦截 create)
  ↓
processing/response.py (handle_response_model + process_response)
  ↓                         ↓
core/retry.py           providers/*/utils.py
(重试循环)              (各 provider 的 handler)
  ↓
dsl/* (Partial, Iterable, Maybe 等响应模型)
```

`core/` 依赖 `processing/` 和 `dsl/`，但反过来不成立。`providers/` 被 `processing/response.py` 导入，但 provider 本身不依赖 `core/`——它们只提供纯函数。这种单向依赖保证了模块可以独立测试和替换。

## 本章小结

Instructor 的仓库结构清晰地反映了其架构分层：`core/` 是引擎层，负责客户端包装、重试和钩子；`processing/` 是调度层，将请求和响应映射到正确的处理逻辑；`providers/` 是适配层，每个 provider 通过统一的 `client.py + utils.py` 结构接入；`dsl/` 提供了 Partial、Iterable、Maybe 等高级响应模型。100 个 Python 文件、近 2 万行代码、12 个核心依赖、14 个 provider 适配器——这些数字勾勒出一个精心组织的中型开源项目。顶层 `__init__.py` 的条件导入和向后兼容垫片则体现了对用户体验的重视。在接下来的章节中，我们将深入每个层次的实现细节。
