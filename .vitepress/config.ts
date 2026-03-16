import { defineConfig } from 'vitepress'

export default defineConfig({
  title: 'Instructor 源码解析',
  description: 'Pydantic 驱动的结构化 LLM 输出框架，类型安全 + 自动重试',
  lang: 'zh-CN',
  base: '/',

  themeConfig: {
    logo: { src: '/logo.png', alt: 'Instructor' },
    nav: [
      { text: '开始阅读', link: '/chapters/01-overview' },
      { text: '目录', link: '/contents' },
      { text: 'GitHub', link: 'https://github.com/coolclaws/instructor-book' },
    ],
    sidebar: [
      {
        text: '第一部分：宏观认知',
        items: [
          { text: '01 - 项目概览', link: '/chapters/01-overview' },
          { text: '02 - 仓库结构', link: '/chapters/02-repo-structure' },
        ],
      },
      {
        text: '第二部分：核心抽象',
        items: [
          { text: '03 - Mode 模式系统', link: '/chapters/03-mode-system' },
          { text: '04 - Instructor 客户端', link: '/chapters/04-client' },
          { text: '05 - Patch 猴子补丁机制', link: '/chapters/05-patch' },
          { text: '06 - Schema 生成与转换', link: '/chapters/06-schema' },
        ],
      },
      {
        text: '第三部分：执行引擎',
        items: [
          { text: '07 - Retry 重试机制', link: '/chapters/07-retry' },
          { text: '08 - Response 响应处理', link: '/chapters/08-response' },
          { text: '09 - Reask 重问与纠错', link: '/chapters/09-reask' },
          { text: '10 - Hooks 事件系统', link: '/chapters/10-hooks' },
        ],
      },
      {
        text: '第四部分：DSL 类型系统',
        items: [
          { text: '11 - Partial 流式解析', link: '/chapters/11-partial' },
          { text: '12 - IterableModel 迭代模型', link: '/chapters/12-iterable' },
          { text: '13 - Maybe 与 Parallel', link: '/chapters/13-maybe-parallel' },
          { text: '14 - Simple Types 与 Citation', link: '/chapters/14-simple-citation' },
        ],
      },
      {
        text: '第五部分：多供应商适配',
        items: [
          { text: '15 - OpenAI 适配器', link: '/chapters/15-openai' },
          { text: '16 - Anthropic 适配器', link: '/chapters/16-anthropic' },
          { text: '17 - 其他供应商与 Auto Client', link: '/chapters/17-other-providers' },
        ],
      },
      {
        text: '第六部分：高级特性',
        items: [
          { text: '18 - Multimodal 多模态支持', link: '/chapters/18-multimodal' },
          { text: '19 - Templating 模板引擎', link: '/chapters/19-templating' },
          { text: '20 - Batch 批处理', link: '/chapters/20-batch' },
        ],
      },
      {
        text: '附录',
        items: [
          { text: '附录 A - 推荐阅读路径', link: '/chapters/appendix-a-reading-path' },
          { text: '附录 B - 核心类型速查', link: '/chapters/appendix-b-type-reference' },
          { text: '附录 C - 名词解释', link: '/chapters/appendix-c-glossary' },
        ],
      },
    ],
    outline: { level: [2, 3], label: '本页目录' },
    search: { provider: 'local' },
    footer: {
      message: '基于 MIT 协议发布',
      copyright: 'Copyright © 2025-present',
    },
  },
  markdown: { lineNumbers: true },

  head: [
    ['style', {}, `
      :root {
        --vp-c-brand-1: #0891b2;
        --vp-c-brand-2: #06b6d4;
        --vp-c-brand-3: #22d3ee;
        --vp-c-brand-soft: rgba(8, 145, 178, 0.14);
        --vp-button-brand-bg: #0891b2;
        --vp-button-brand-hover-bg: #0e7490;
        --vp-home-hero-name-color: transparent;
        --vp-home-hero-name-background: linear-gradient(135deg, #0891b2, #22d3ee);
      }
      .dark {
        --vp-c-brand-1: #22d3ee;
        --vp-c-brand-2: #06b6d4;
        --vp-c-brand-3: #0891b2;
        --vp-button-brand-bg: #0891b2;
        --vp-button-brand-hover-bg: #0e7490;
      }
    `],
  ],
})
