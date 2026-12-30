---
name: create-skill
description: 当用户想创建或更新 Agent skill 时使用：用于沉淀可复用工作流、领域指南、项目约定、工具使用指导、模板或引用资料，让 Agent 更稳定地处理一类任务。
keywords: skill, skills, create skill, update skill, agent skill, 技能, 创建技能, 更新技能, 制作技能
---

# 创建 Skill

当需要为本 Agent 创建或更新 skill 时使用本技能。

## Skill 是什么

Skill 不是可调用工具。工具通过参数 schema 执行一个动作；skill 用来教 Agent 如何处理一类工作：遵循什么流程、读取哪些引用、优先使用哪些工具、输出成什么形状。

适合写成 skill 的内容包括：可复用流程、领域约定、项目工作流、工具使用指导、模板、检查清单或打包引用资料。

## 必需结构

每个 skill 必须放在独立目录中：

```text
skills/
  skill-name/
    SKILL.md
```

`SKILL.md` 必须包含 YAML frontmatter：

```yaml
---
name: skill-name
description: 说明何时使用这个技能
---
```

正文使用简洁 Markdown，写给未来执行任务的 Agent 阅读。

## 命名规则

- 使用小写字母、数字和连字符。
- 名称应短、清晰、偏动作化。
- 目录名必须与 `name` 完全一致。
- 优先使用类似 `create-skill`、`review-code`、`debug-python`、`write-release-notes` 的名称。

## Description 规则

`description` 是 skill 选择的主要依据，必须具体。

好的 description 应说明：

- 何时使用该 skill；
- 覆盖哪类任务；
- 关键触发词、领域或边界。

避免模糊描述，例如“有助于开发”或“有用的技能”。

## 正文规则

正文保持短小。默认 Agent 已具备通用能力，只写它无法稳定推断的流程和约束。

正文应包含：

- 推荐工作流；
- 关键约束；
- 优先工具或文件；
- 验证步骤；
- 期望输出格式。

正文应避免：

- 长篇教程；
- 重复已有文档；
- 无关安装说明；
- changelog 或面向用户的 README 内容。

## 渐进披露

如果 skill 需要详细资料，应让 `SKILL.md` 作为路由，把长内容放到直接链接的文件中：

```text
skills/
  skill-name/
    SKILL.md
    references/
      api.md
      examples.md
    scripts/
      helper.py
    assets/
      template.txt
```

只有在确实支持该 skill 时才添加 references、scripts 或 assets。

- references：供 Agent 按需读取的信息。
- scripts：确定性或重复性操作。
- assets：输出时可能复用的模板或文件。

## 创建流程

1. 明确 skill 覆盖的任务类型。
2. 收集两三个应触发该 skill 的真实请求示例。
3. 选择短的 hyphen-case 名称。
4. 写精确的 `description`。
5. 在 `SKILL.md` 中写简洁工作流。
6. 只有当正文会过长或过脆弱时，才添加 references 或 scripts。
7. 检查 metadata 是否能命中示例请求，并避开无关任务。

## 质量清单

- [ ] 有 `name` 和 `description` frontmatter。
- [ ] 目录名与 `name` 一致。
- [ ] `description` 清楚说明何时使用。
- [ ] 正文是工作流指导，而不是泛泛建议。
- [ ] skill 不定义 `run()`，也不表现得像工具。
- [ ] 长细节移入直接链接的 references。
- [ ] 不读取无关文件也能理解该 skill。
