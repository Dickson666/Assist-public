---
name: frontend-design
description: 前端视觉与交互规约：先出设计 token 计划并过反默认审查，再写代码；单点 bold、其余克制；滚动契约、信息密度与可访问性底线。适用于本仓库 webapp/web 前端的任何 UI 改动。
keywords: frontend, design, ui, 前端, 视觉, 布局, token, 主题
---

# frontend-design（本仓库前端设计规约）

改编自 [anthropics/skills → skills/frontend-design](https://github.com/anthropics/skills/tree/main/skills/frontend-design)
（Apache-2.0）。**本文件是修改版**：按本仓库约定本地化为深色 zinc 基调、信息密集取向，
Tailwind v4 `@theme` 令牌集中在 `webapp/frontend/src/index.css`。
许可文本见本目录 `LICENSE.txt`，来源与修改声明见 `NOTICE.txt`。

## 一、Grounding：先定 brief 再动手

任何 UI 改动开始前，先明确三件事；缺任何一件先提案给用户确认，不要凭默认开工。

- **产品**：本地 Agent 控制台（监控工具执行 + 对话），不是营销页。
- **受众**：仓库维护者本人（开发者），信息密度 > 装饰。
- **页面主任务**：让用户一眼看到"Agent 正在干什么、卡在哪、花多少钱"，
  其次才是美观。

## 二、设计 token：单一真源

- 全部颜色/字体/圆角在 `webapp/frontend/src/index.css` 的 `@theme` 块定义，
  语义化命名（`canvas` / `panel` / `panel-2` / `border-subtle` / `text-primary` /
  `text-muted` / `accent` / `success` / `warn` / `danger`）。
- 组件**只允许用语义类**（`bg-panel`、`text-muted`），禁止直接写
  `bg-zinc-900`、`text-zinc-500` 这类原始色——换主题时只改 `@theme` 一个块。
- 字体角色：界面用 sans；工具输入/输出、退出码、URL 一律 mono。
- 圆角两档：容器 `rounded-xl`、内部元素 `rounded-lg`，不引入第三档。

## 三、布局契约（滚动不出错的关键）

- 三栏结构：会话列表（`w-72`）｜中央消息流（`flex-1`）｜右栏（`w-96`，可折叠）。
- flex 链上每个纵向容器必须带 `min-h-0`，滚动区自己带 `overflow-y-auto`；
  根容器 `h-screen overflow-hidden`。
- 消息流自动滚底：`ref + scrollIntoView`，用户上滚即暂停自动滚（恢复条件：
  滚回底部附近）。
- 浮层（管理后台等）整页接管可以有，悬浮部件不得遮挡滚动区点击。

## 四、反默认审查（每次 UI 提交前自查）

对照 AI 生成页的常见指纹，命中任何一条先修订再提交：

1. 所有卡片同尺寸同圆角同边框，页面像"卡片堆"。
2. 状态色只有红绿两极，缺警示（amber）与中性（zinc）层次。
3. 调试元数据直接可见（`stop=…`、`calls=2`、内部编号、英文 stage 名）。
4. 按钮/控件尺寸混用（`p-3` 与 `px-2 py-1` 同排）；状态文本混进控件簇。
5. 占位按钮（点击只 alert）；死文本（如版本号标签）。
6. 无 hover/focus/disabled 三态；焦点不可见（键盘 tab 走一圈看不到焦点环）。
7. 列表/面板内容不可滚动，或滚动后没有"还有更多"的暗示。

## 五、信息密度与文案

- 信息密集路线：右栏保留全部分区，用分区标题 + 计数 + 折叠组组织，不删信息。
- 文案用户视角：按钮写动词与结果（"停止生成"，不是"取消"）；空态告诉用户
  "现在能做什么"（"暂无工具调用——发送消息后这里会显示执行过程"）。
- 错误可行动：报错必须带下一步（改哪个参数、去哪里配置）。

## 六、自 critique（提交前）

- 三档字号检查：标题/正文/辅助文字是否层级分明。
- 减法检查：有没有可以整段删掉而不损失信息的元素。
- 一致性检查：同类元素（卡片头、徽标、按钮）在所有面板里是否同款。
