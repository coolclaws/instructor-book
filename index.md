---
layout: home

hero:
  name: Instructor 源码解析
  text: Pydantic 驱动的结构化 LLM 输出框架
  tagline: 类型安全 + 自动重试，深入理解 LLM 结构化输出的工程实现
  actions:
    - theme: brand
      text: 开始阅读
      link: /chapters/01-overview
    - theme: alt
      text: 完整目录
      link: /contents
    - theme: alt
      text: GitHub
      link: https://github.com/coolclaws/instructor-book

features:
  - icon:
      src: /icons/structured.svg
    title: Pydantic 结构化输出
    details: 用 Pydantic BaseModel 定义期望输出结构，Instructor 自动生成 JSON Schema 并驱动 LLM 返回类型安全的数据。
  - icon:
      src: /icons/retry.svg
    title: 智能重试与验证
    details: 基于 Tenacity 的重试机制，当 LLM 输出不符合 Pydantic 校验时自动重问，将验证错误反馈给模型进行纠错。
  - icon:
      src: /icons/providers.svg
    title: 20+ 供应商适配
    details: 统一的 Patch 抽象层支持 OpenAI、Anthropic、Gemini、Mistral 等 20+ LLM 供应商，一套代码多处运行。
  - icon:
      src: /icons/streaming.svg
    title: 流式与高级 DSL
    details: Partial 流式解析、IterableModel 迭代输出、Maybe 可选类型、Parallel 并行调用，覆盖各类结构化输出场景。
---
