"""按角色加载 `prompt/*.prompt` 模板文件。

职责：把"prompt 文件路径"与"读取契约"收敛到一处。每个加载器只做一件事——
`Path.read_text(encoding="utf-8").strip()`。

关键设计不变量：

1. **统一 `strip()`**：模板末尾的换行不该进 prompt。否则同一段内容会因为"编辑器是否补尾
   行"而产生不同字节，前缀缓存会被白白击穿。
2. **路径常量在 import 时按模块位置解析**：`PROMPT_DIR` 锚定本文件所在目录，因此从任何
   工作目录启动都能读到模板（CLI / Web / GUI / 测试都依赖这一点）。
3. **默认参数既表示"读哪个文件"，也是测试与预览工具的注入点**：所有加载器都接受 `path`，
   测试可以用临时文件替换，不必 monkeypatch 模块常量。
4. **不做缓存**：每次调用都重新读盘。会话内的前缀稳定性由 `prompt/profile.py` 的
   `PrefixProfile` 快照负责，加载器保持"无状态、不做假设"是最省心的选择。
5. **缺文件不兜底**：`read_text` 直接抛 `FileNotFoundError`。prompt 缺失属于部署错误，
   启动期大声失败远好过运行期拿空 prompt 去问模型。

本模块**只登记有运行时消费者的模板**：system / memory_consolidation / base_persona /
persona_update / safety_boundary / tool_use，以及模式级模板的通用入口
`load_prompt_template`。原先并列的 6 个零调用加载器（memory_summary / tool_plan /
task_plan / next_step_director / mediator_input / mediator_output）与它们读的模板文件
已在 2026-11 一并搬到 `旧版实现` 与 `旧版实现`、
`旧版实现`。

相关文档：README.md（Prompt 一节）、README.md。
"""

from pathlib import Path


# 模板路径常量：`PROMPT_DIR` 锚定到本模块所在目录（而不是进程 cwd），因此从任意工作目录
# 启动（CLI / GUI / webapp / 测试）都能读到模板。其余常量与 prompt/ 下的模板文件一一对应，
# 需要新增模板时先在这里登记，再写一个只做 read_text 的加载器。
PROMPT_DIR = Path(__file__).resolve().parent
SYSTEM_PROMPT_PATH = PROMPT_DIR / "system.prompt"
MEMORY_CONSOLIDATION_PROMPT_PATH = PROMPT_DIR / "memory_consolidation.prompt"
BASE_PERSONA_PROMPT_PATH = PROMPT_DIR / "base_persona.prompt"
PERSONA_UPDATE_PROMPT_PATH = PROMPT_DIR / "persona_update.prompt"
SAFETY_BOUNDARY_PROMPT_PATH = PROMPT_DIR / "safety_boundary.prompt"
TOOL_USE_PROMPT_PATH = PROMPT_DIR / "tool_use.prompt"


def load_system_prompt(path: Path = SYSTEM_PROMPT_PATH) -> str:
    """基础 system prompt（prompt/system.prompt）；三个入口在启动时各读一次。"""
    return path.read_text(encoding="utf-8").strip()


def load_prompt_template(path: Path) -> str:
    """按显式路径读取一份 prompt 模板（模式级模板的通用入口）。

    与上面各 `load_*_prompt` 是同一套契约：`read_text(utf-8)` + `strip()`、不做
    缓存、缺文件直接抛 `FileNotFoundError`。区别只在路径来源：这里的路径由调用方
    给出（agent 模式的模板路径来自 `config.json` 的 `agent_modes` 段，相对路径
    按**仓库根**解析，见 `agent_modes._resolve_template_path`），而不是模块内
    登记的常量。
    """
    return Path(path).read_text(encoding="utf-8").strip()


def load_memory_consolidation_prompt(
    path: Path = MEMORY_CONSOLIDATION_PROMPT_PATH,
) -> str:
    """记忆整理 prompt（prompt/memory_consolidation.prompt）；由 post_turn 的记忆压缩调用。"""
    return path.read_text(encoding="utf-8").strip()


def load_base_persona_prompt(path: Path = BASE_PERSONA_PROMPT_PATH) -> str:
    """基础人格 prompt（prompt/base_persona.prompt）；构造 `PersonaProfile` 时读入。"""
    return path.read_text(encoding="utf-8").strip()


def load_persona_update_prompt(path: Path = PERSONA_UPDATE_PROMPT_PATH) -> str:
    """人格更新 prompt（prompt/persona_update.prompt）；每轮收尾的补充人格更新调用它。"""
    return path.read_text(encoding="utf-8").strip()


def load_safety_boundary_prompt(path: Path = SAFETY_BOUNDARY_PROMPT_PATH) -> str:
    """硬性安全边界 prompt（prompt/safety_boundary.prompt）。

    它进 prompt 的 safety 段（紧随 system prompt），是 tool_call 模式下**唯一**保证每轮都
    注入的约束类内容——人格与摘要在该模式下都不注入，安全边界仍然注入。
    """
    return path.read_text(encoding="utf-8").strip()


def load_tool_use_prompt(path: Path = TOOL_USE_PROMPT_PATH) -> str:
    """工具调用协议 prompt（prompt/tool_use.prompt）；进"全量工具 schema"段的开头。"""
    return path.read_text(encoding="utf-8").strip()
