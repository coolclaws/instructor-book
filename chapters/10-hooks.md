# 第 10 章：Hooks 事件系统

> 在一个成熟的框架中，核心逻辑应该是可观测的——外部代码能够在不修改源码的情况下监听关键事件、记录指标、变换请求。Instructor 的 Hooks 系统正是为此而生。它基于经典的观察者模式，在 LLM 调用的关键节点发射事件，让日志、监控、调试等横切关注点以非侵入的方式接入。本章将深入分析 Hooks 的设计与实现。

## 事件模型：HookName 枚举

### 五个关键时刻

`HookName` 枚举定义在 `instructor/core/hooks.py` 第 12-17 行，标识了 LLM 调用生命周期中的五个关键事件：

```python
# instructor/core/hooks.py 第 12-17 行
class HookName(Enum):
    COMPLETION_KWARGS = "completion:kwargs"
    COMPLETION_RESPONSE = "completion:response"
    COMPLETION_ERROR = "completion:error"
    COMPLETION_LAST_ATTEMPT = "completion:last_attempt"
    PARSE_ERROR = "parse:error"
```

这五个事件可以分为两组：

| 事件组 | 事件名 | 触发时机 | 触发位置 |
|--------|--------|---------|---------|
| 请求-响应 | `completion:kwargs` | LLM 调用前 | `retry.py` 第 192 行 |
| 请求-响应 | `completion:response` | LLM 调用后 | `retry.py` 第 194 行 |
| 错误处理 | `completion:error` | 非验证错误 | `retry.py` 第 254 行 |
| 错误处理 | `completion:last_attempt` | 最后一次重试失败 | `retry.py` 第 241 行 |
| 错误处理 | `parse:error` | 验证/解析错误 | `retry.py` 第 213 行 |

命名采用 `类别:动作` 的冒号分隔约定（如 `completion:kwargs`），既清晰又避免了与 Python 标识符冲突。`completion` 前缀表示这是完整请求级别的事件，`parse` 前缀表示解析阶段的事件。

### completion:error 与 parse:error 的区分

这两个错误事件的分离不是偶然的。`parse:error` 在 Pydantic 验证失败或 JSON 解析错误时触发——这类错误表示 LLM 的输出不符合预期格式，可以通过 Reask 机制自动修复。`completion:error` 在 API 错误、网络超时等非验证性异常时触发——这类错误不在 LLM 的控制范围内，通常需要人工干预或系统级重试。

区分这两类错误让监控系统能够分别追踪"模型质量问题"和"基础设施问题"，为排错提供精确的信号。

## Hooks 类的核心实现

### 处理器存储

`Hooks` 类定义在 `instructor/core/hooks.py` 第 66 行，其核心数据结构极其简洁：

```python
# instructor/core/hooks.py 第 74-76 行
def __init__(self) -> None:
    self._handlers: defaultdict[HookName, list[HandlerType]] = defaultdict(list)
```

一个 `defaultdict(list)` 就承载了整个事件系统。键是 `HookName` 枚举值，值是处理函数列表。`defaultdict` 的选择省去了"键不存在时初始化空列表"的样板代码——首次为某个事件注册处理器时自动创建列表。

### 类型安全的处理器协议

文件的第 21-63 行定义了四种处理器协议（`Protocol`），为不同事件的处理器提供类型约束：

```python
# instructor/core/hooks.py 第 21-24 行
class CompletionKwargsHandler(Protocol):
    def __call__(self, *args: Any, **kwargs: Any) -> None: ...

# 第 27-29 行
class CompletionResponseHandler(Protocol):
    def __call__(self, response: Any) -> None: ...

# 第 32-35 行
class CompletionErrorHandler(Protocol):
    def __call__(self, error: Exception) -> None: ...
```

这些 Protocol 定义是结构化类型（鸭子类型的类型注解版本），不要求处理器显式继承，只要签名匹配即可。配合 `HookNameType` 联合类型（第 46-55 行），用户既可以传入 `HookName` 枚举值也可以传入字符串，增强了 API 的易用性。

### 注册与注销

`on()` 方法（第 78-106 行）注册处理器：

```python
# instructor/core/hooks.py 第 78-106 行
def on(self, hook_name: HookNameType, handler: HandlerType) -> None:
    hook_name = self.get_hook_name(hook_name)
    self._handlers[hook_name].append(handler)
```

`get_hook_name()` 方法（第 108-126 行）负责将字符串形式的事件名转换为枚举值，如果字符串不匹配任何枚举值则抛出 `ValueError`。这种设计允许用户写 `hooks.on("completion:kwargs", handler)` 这样直观的代码。

`off()` 方法（第 193-210 行）注销特定处理器，并在列表清空后删除键以节省内存。`clear()` 方法（第 212-227 行）支持清除单个事件或全部事件的处理器。

## 事件发射机制

### 通用 emit 与专用 emit

`emit()` 是通用的事件发射方法（第 128-145 行），遍历指定事件的所有处理器并依次调用：

```python
# instructor/core/hooks.py 第 128-145 行
def emit(self, hook_name: HookName, *args: Any, **kwargs: Any) -> None:
    for handler in self._handlers[hook_name]:
        try:
            handler(*args, **kwargs)
        except Exception:
            error_traceback = traceback.format_exc()
            warnings.warn(
                f"Error in {hook_name.value} handler:\n{error_traceback}",
                stacklevel=2,
            )
```

在此基础上，五个 `emit_*()` 方法（第 147-191 行）为每种事件提供类型安全的发射接口：

```python
# instructor/core/hooks.py 第 147-155 行
def emit_completion_arguments(self, *args: Any, **kwargs: Any) -> None:
    self.emit(HookName.COMPLETION_KWARGS, *args, **kwargs)

# 第 157-164 行
def emit_completion_response(self, response: Any) -> None:
    self.emit(HookName.COMPLETION_RESPONSE, response)
```

为什么不直接让 `retry.py` 调用通用的 `emit()` 方法？因为专用方法提供了更明确的语义和更好的 IDE 支持。`emit_completion_arguments()` 这个方法名本身就是文档——读代码时立刻就能理解这里在做什么。

### 错误安全：handler 的 try-except 包裹

`emit()` 中的 `try-except` 是一个至关重要的设计决策。事件处理器是由用户编写的外部代码，如果某个 handler 抛出异常而未被捕获，它会中断整个 LLM 调用流程——这显然不可接受。

代码选择了 `warnings.warn()` 而非 `logger.error()` 或静默忽略。`warnings.warn()` 在开发阶段会显示在终端，在生产环境中可以通过 `warnings.filterwarnings()` 控制，是一个恰当的平衡点。`stacklevel=2` 确保警告信息指向调用 `emit()` 的位置而非 `emit()` 内部，方便定位问题。

## 组合操作符

### __add__ 创建新实例

`__add__` 方法（第 229-264 行）实现了 `+` 运算符，将两个 `Hooks` 实例合并为一个新实例：

```python
# instructor/core/hooks.py 第 229-264 行
def __add__(self, other: Hooks) -> Hooks:
    if not isinstance(other, Hooks):
        return NotImplemented

    combined = Hooks()
    for hook_name, handlers in self._handlers.items():
        combined._handlers[hook_name].extend(handlers.copy())
    for hook_name, handlers in other._handlers.items():
        combined._handlers[hook_name].extend(handlers.copy())
    return combined
```

注意 `handlers.copy()` 的使用——这创建了处理器列表的浅拷贝，确保合并后修改一方的处理器不会影响另一方。`return NotImplemented` 是 Python 运算符重载的标准做法，允许 Python 尝试对方的 `__radd__` 方法。

### __iadd__ 原地合并

`__iadd__` 方法（第 266-295 行）实现 `+=` 运算符，直接修改当前实例。它比 `__add__` 更高效，因为不需要创建新的 `Hooks` 对象和复制自身的处理器。

### combine 类方法

`combine()` 类方法（第 297-329 行）支持一次合并多个实例：

```python
# instructor/core/hooks.py 第 297-329 行
@classmethod
def combine(cls, *hooks_instances: Hooks) -> Hooks:
    combined = cls()
    for hooks_instance in hooks_instances:
        if not isinstance(hooks_instance, cls):
            raise TypeError(f"Expected Hooks instance, got {type(hooks_instance)}")
        combined += hooks_instance
    return combined
```

它内部复用了 `__iadd__`，实现简洁。`TypeError` 校验确保传入的都是 `Hooks` 实例，在合并多个来源（如全局 hooks + 请求级 hooks + 插件 hooks）时提供清晰的错误信息。

## 实际使用场景

### 日志记录

最直接的用途是记录每次 LLM 调用的参数和响应：

```python
hooks = Hooks()
hooks.on("completion:kwargs", lambda **kwargs: print(f"Request: {kwargs}"))
hooks.on("completion:response", lambda response: print(f"Response: {response}"))
```

### 指标收集

通过 `parse:error` 事件统计验证失败率，通过 `completion:error` 统计 API 错误率：

```python
error_count = {"parse": 0, "api": 0}
hooks.on("parse:error", lambda e: error_count.__setitem__("parse", error_count["parse"] + 1))
hooks.on("completion:error", lambda e: error_count.__setitem__("api", error_count["api"] + 1))
```

### 请求变换

`completion:kwargs` 事件的处理器接收的是可变的 kwargs 引用，因此可以在 LLM 调用前修改请求参数（如动态调整 temperature）。但需要注意，这种修改能力也意味着 handler 可以破坏请求——这是有意为之的灵活性，也是需要谨慎使用的能力。

### 最后一次尝试的告警

`completion:last_attempt` 事件在所有重试耗尽前的最后一次尝试失败时触发。这是发送告警或执行降级逻辑的理想时机：

```python
def on_last_attempt(error):
    alert_system.notify(f"All retries exhausted: {error}")

hooks.on("completion:last_attempt", on_last_attempt)
```

## 与 retry.py 的集成

### 事件在重试循环中的位置

回顾 `retry_sync()` 中的事件发射点（`instructor/core/retry.py`）：

```python
# 简化的重试循环
for attempt in max_retries:
    with attempt:
        hooks.emit_completion_arguments(**kwargs)      # 第 192 行
        response = func(*args, **kwargs)               # 第 193 行
        hooks.emit_completion_response(response)       # 第 194 行
        return process_response(response, ...)         # 第 199 行
    except (ValidationError, JSONDecodeError) as e:
        hooks.emit_parse_error(e)                      # 第 213 行
        if is_last_attempt:
            hooks.emit_completion_last_attempt(e)      # 第 241 行
    except Exception as e:
        hooks.emit_completion_error(e)                 # 第 254 行
        if is_last_attempt:
            hooks.emit_completion_last_attempt(e)      # 第 281 行
```

每次重试迭代都会发射 `completion:kwargs` 和 `completion:response`（如果调用成功），这意味着对于一个 3 次重试的调用，日志 handler 会收到 3 次请求事件和最多 3 次响应事件。`completion:last_attempt` 最多触发一次。

### 默认空 Hooks

`retry_sync()` 的第 174 行 `hooks = hooks or Hooks()` 确保了即使调用者没有传入 hooks，也不需要在每个 emit 点进行 None 检查。空的 `Hooks` 实例的 `_handlers` 是空的 `defaultdict`，所有 emit 调用都会快速返回（遍历空列表），几乎零开销。

## 本章小结

Instructor 的 Hooks 事件系统基于观察者模式，通过 `HookName` 枚举定义了五个覆盖 LLM 调用全生命周期的事件。`Hooks` 类以 `defaultdict[HookName, list[Callable]]` 为核心存储，提供 `on()` / `off()` / `clear()` 三个管理方法和五个类型安全的 `emit_*()` 发射方法。处理器在 `emit()` 中被 `try-except` 包裹，确保外部代码的异常不会中断主流程。`__add__`、`__iadd__` 和 `combine()` 三个组合操作支持灵活地合并多个 Hooks 实例。整个系统设计遵循"零依赖、零开销、零侵入"的原则：不依赖第三方事件库、空 Hooks 实例不产生性能损耗、事件监听不需要修改核心代码。这种轻量级的事件机制为日志、监控、调试等横切关注点提供了优雅的接入方式。
