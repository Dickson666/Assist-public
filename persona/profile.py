"""人格：基础人格 + 硬性安全边界 + 会话内演化出的补充人格。

职责：`PersonaProfile` 持有这三段文本，并负责"把人格渲染成 system 消息"与"用最近对话更新
补充人格"。

关键设计不变量：

1. **基础人格不可被覆盖**：更新只替换 `evolving_persona`，`full_persona` 永远是"基础人格 +
   补充人格"的拼接。于是模型即便在更新时输出空串或垃圾文本，也只会退回基础人格，不会把人格
   整体弄丢。
2. **安全边界独立存放**：它不从基础人格里解析，也不参与更新，只在渲染时作为单独一段注入
   （带 `硬性安全边界：` 前缀）。
3. **更新失败即保持原状**：`update()` 只在 LLM 调用成功后才赋值，失败返回 False 并保留旧的
   补充人格文本——与记忆压缩的降级风格一致（失败不抛、下轮自然重试）。
4. **更新是"整篇重写"而非"追加"**：更新 prompt 会把当前补充人格一并发给模型，要求它给出新的
   完整补充文本。

触发点：【2026-09 起】整个会话结束时执行一次——由入口的会话退出路径调用
`post_turn.update_persona_at_session_end()`（CLI 在 REPL 退出后、内置 Web 在
服务停止时；webapp 与 voice 模式的会话结束判定属后续工作）。此前为每轮收尾
触发。失败会写一条 persona_update 的降级 trace。

相关文档：README.md（人格一节）、docs/development-progress.md。
"""

from cost import llm_call_scope
from llm import BaseLLM, LLMError, Message


class PersonaProfile:
    """当前会话的人格：基础人格 + 安全边界 + 会话内演化出的补充人格。

    构造时只有基础人格与安全边界（来自 prompt/base_persona.prompt 与
    prompt/safety_boundary.prompt）；`evolving_persona` 从空串开始，由每轮收尾的 `update()`
    逐步沉淀。
    """

    def __init__(self, base_persona: str, safety_boundary: str) -> None:
        self.base_persona = base_persona
        self.safety_boundary = safety_boundary
        # 初值是空串而不是 None：full_persona 与 update() 的 prompt 都直接拿它做字符串拼接，
        # 空串能少一处分支。
        self.evolving_persona = ""

    def build_system_messages(self, system_prompt: str) -> list[Message]:
        """把 prompt + 硬性安全边界 + 完整人格渲染成三条 system 消息。

        **当前仓库内没有调用方**：这是 full 模式"三段式 system 头"的旧实现，已被
        `prompt/builder.py::PromptContextBuilder` 的分段装配取代（后者还带段名、来源与预算
        裁剪）。保留是因为它是公开方法，新代码请走 builder。

        顺序有语义：先是任务指令（system_prompt），再是硬性边界，最后才是人格——边界必须排在
        人格之前，避免"人格描述"把安全约束挤到注意力的边缘。
        """
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "system", "content": f"硬性安全边界：\n{self.safety_boundary}"},
            {"role": "system", "content": self.full_persona},
        ]

        return messages

    @property
    def full_persona(self) -> str:
        """完整人格 = 基础人格（+ 换行 + 补充人格）。

        补充人格为空时**直接返回基础人格、不补换行**：否则"还没有过人格更新"的会话会比"有过
        更新"的会话多出一个尾换行，凭空改变 prompt 字节（前缀缓存会因此失配）。

        追加而非替换是一项安全属性：任何一次失败的更新最多让补充部分消失，基础人格永远在。
        """
        if not self.evolving_persona:
            return self.base_persona

        return f"{self.base_persona}\n{self.evolving_persona}"

    def update(
        self,
        llm_client: BaseLLM,
        update_prompt: str,
        messages: list[Message],
    ) -> bool:
        """用最近交流更新补充人格；成功返回 True，失败保持原状并返回 False。

        为什么把"当前基础人格 + 当前补充人格"都塞进 prompt：更新是**整篇重写**而非追加，模型
        必须看到现有文本才可能"改写而不丢失"。

        `llm_call_scope(..., "persona_update", user_visible=False)` 把成本单独归因到人格更新，
        且不在用户界面显示成一步（客户端未包装 tracker 时该 scope 是空操作，见 cost/tracker.py）。

        失败语义：只捕获 `LLMError`——网络 / 服务端错误属于"可重试的降级"，保留旧文本、下一轮
        自然重试；其他异常（例如测试替身抛出的类型错误）照常抛出，暴露编程问题。

        边界：对返回文本**不设长度上限**，因此长会话下 `evolving_persona` 会持续增长。
        【2026-09 更新】人格段已进 tool_call 段序静态头（工具 schema 之前），且更新
        触发已从"每轮收尾"移到"整个会话结束"（post_turn.update_persona_at_session_end）
        ——会话内人格字节严格稳定，前缀缓存不再受人格更新影响；演化增长只在会话
        结束时落一次，长度上限若成为问题再议。
        """
        prompt_parts = [
            update_prompt,
            "",
            "当前基础人格文本：",
            self.base_persona,
            "",
            "当前已经接在基础人格后的补充人格文本：",
            self.evolving_persona or "无",
            "",
            "最近交流经历：",
            self._format_messages(messages),
        ]

        try:
            with llm_call_scope(llm_client, "persona_update", user_visible=False):
                # 赋值只发生在 chat 成功返回之后：抛异常时 evolving_persona 保持上一轮的文本，
                # 不会出现"更新到一半"的状态。
                self.evolving_persona = llm_client.chat(
                    [{"role": "user", "content": "\n".join(prompt_parts)}]
                )
            return True
        except LLMError:
            return False

    def _format_messages(self, messages: list[Message]) -> str:
        """把消息拍平成 `role: content` 行文本，供更新 prompt 使用。

        这里用直接下标而不是 `.get`：输入是内部构造的标准消息，缺字段属于编程错误，应当立刻
        暴露。注意仓库里有三处同名同形的助手（本处、memory/conversation.py、
        mediator/bridge.py），各有细微口径差异（只有 bridge 用 `.get` 容忍外部消息），
        未做收敛，改动时请分别确认。
        """
        lines = []
        for message in messages:
            lines.append(f"{message['role']}: {message['content']}")
        return "\n".join(lines)
