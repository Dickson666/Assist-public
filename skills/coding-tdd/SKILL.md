---
name: coding-tdd
description: 当任务需要写实现、写测试、运行测试，并在测试未通过时修复后重跑、最后总结时使用。提供“写实现 → 写测试 → 运行测试 → 修复循环 → 总结”的开发闭环主干、每阶段建议/可选工具和例外路由，允许任务规划器根据语言、任务类型和已有产物裁剪步骤；不适用于纯阅读审查、纯文档更新或仅修复已有失败测试。
keywords: coding-tdd, tdd, 写实现, 写测试, 运行测试, 修复, 重跑, unittest, pytest, 开发闭环, 测试失败, 实现代码, 修改代码, 验证, 调试
---

# 编码开发闭环

本技能是任务规划器使用的主文件。执行步骤按 `skill_phase` 读取对应阶段子文件，不要把整份主文件塞进单个执行步骤。

## 先判断任务形态

- 完整开发闭环：写实现、写测试、运行测试、必要时修复、最后总结。按本技能主干执行。
- 已有明确失败测试、trace 或 AssertionError：优先使用 `debug-failing-test`，不要重新展开完整 TDD 流程。
- 只阅读、梳理、审查代码库：使用 `inspect-codebase`，不要写文件。
- 只同步文档或报告：使用 `update-docs`，不要创建测试。

## 阶段与工具建议

| 阶段 | 建议工具 | 可选工具 | 调整说明 |
| --- | --- | --- | --- |
| 建立上下文 | 无 | `file_read`、`file_search`、`file_list` | 只在信息缺失时使用 |
| 写或改实现 | `file_write` | `file_read` | 已有代码且需要定位时可用 |
| 写测试 | `file_write` | `python_run` | 需要程序计算期望值时用 |
| 运行测试或验证 | `python_run` | `command` | Python 优先 `python_run`；shell 命令用 `command`（按内容自动分级） |
| 修复循环 | `file_write`、`python_run` | `file_read`、`command` | 只读工具仅用于额外配套文件，不重读实现/测试代码 |
| 总结 | 无 | 无 | 直接 `final_response` |

## 阶段间传递契约

任务规划器已经产出 `spec` 作为唯一行为事实来源。每个阶段只取自己需要的部分，并把唯一的关键产物完整传给下一阶段。

| 阶段 | 输入 | 输出 | 保留产物 |
| --- | --- | --- | --- |
| 建立上下文 | 任务目标、spec 摘要、文件路径 | 必要读取信息 | 读取内容 |
| 写或改实现 | spec、目标路径与接口 | 完整实现源码 | `file_write` 的完整 `content` |
| 写测试 | 原始程序内容（来自前置 `file_write` 的完整 content，或 `file_read` 读取内容）、spec | 测试源码 | `file_write` 的完整 `content` |
| 运行验证 | 测试文件地址、测试结果预期、验证命令 | 完整 stdout、stderr、exit_code | 命令 observation |
| 修复循环 | 原始程序内容、测试程序内容、测试结果、修复方向 | 修改后的完整源码、复测输出 | `file_write` + 命令 observation |
| 总结 | 前序产物摘要 | 最终回复 | `final_response` |

依赖关系要求：

- 写测试步骤必须依赖提供原始程序内容的前序步骤；该内容可能来自前序 `file_write` 的完整写入，也可能来自前序 `file_read`。
- 运行验证步骤只需要测试文件地址、测试结果预期和验证命令，不要求重新读取完整源码。
- 修复步骤必须同时依赖“提供原始程序/测试程序内容的前序步骤”和“提供测试结果与修复方向的前序步骤”；不能只依赖测试运行步骤。

## next_step 编写规范

- 写测试和运行验证步骤先声明 `verification_expectation`：期望测试通过写 `success`，期望先复现失败写 `failure_reproduction`。
- 每个工具调用的 `next_step` 必须写清成功和失败分支，不能只写“记录输出”或“继续执行”。
- 运行验证步骤期望通过但失败时，应进入修复循环，不要在运行验证步骤内部修复。

## 阶段文件路由

- `context`：`references/context.md`
- `write_impl`：`references/write-impl.md`
- `write_tests`：`references/write-tests.md`
- `run_verification`：`references/run-verification.md`
- `fix_loop`：`references/fix-loop.md`
- `summarize`：`references/summarize.md`

## TaskPlanner fallback

如果任务规划器 LLM 失败，使用 `references/fallback-plan.json` 中的固定流程，不要退化为通用规则规划。
