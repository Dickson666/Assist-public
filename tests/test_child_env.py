"""子进程凭证清洗（`agent/child_env.py`）的回归：宿主机 key 不外泄给模型驱动的子进程。

对应用户可见的验收：
注入 `FOO_API_KEY` 后跑 `python -c "import os;print('FOO_API_KEY' in os.environ)"`
→ 断言 `False`。管道两端都要覆盖：`python_run`（argv 直投）与 `command`（shell），
二者分别走 `_run_command` / `_run_shell_command`，各自拼过一次 `env=`。
"""

import os
import unittest
from unittest.mock import patch

from agent.child_env import ALLOW_EXACT, SECRET_NAME_HINTS, child_env
from agent_tools.command_tools import CommandTool, PythonRunTool

# 注入用的假凭证：值本身要有可辨识的形态，才能在 shell 输出里"没出现"就断言没泄漏。
FAKE_SECRET_VALUE = "TOP-SECRET-VALUE-9f3a"

IS_WINDOWS = os.name == "nt"


class ChildEnvUnitTest(unittest.TestCase):
    """`child_env()` 本身的口径：按变量名剔除凭证，其余原样保留。"""

    def test_secret_named_vars_are_dropped(self):
        injected = {
            "FOO_API_KEY": FAKE_SECRET_VALUE,
            "GITHUB_TOKEN": FAKE_SECRET_VALUE,
            "MY_SECRET": FAKE_SECRET_VALUE,
            "DB_PASSWORD": FAKE_SECRET_VALUE,
            "AWS_CREDENTIAL": FAKE_SECRET_VALUE,
        }
        with patch.dict(os.environ, injected):
            env = child_env()

        for name in injected:
            self.assertNotIn(name, env, f"凭证类变量不应传给子进程：{name}")

    def test_ordinary_vars_are_kept(self):
        with patch.dict(os.environ, {"PATH": os.environ.get("PATH", "")}):
            env = child_env()

        # PATH 必须在：少了它，任何正常命令都会"找不到命令"。
        self.assertIn("PATH", env)

    def test_forces_utf8_stdio(self):
        with patch.dict(os.environ, {"PYTHONIOENCODING": "gbk"}):
            env = child_env()

        # 即使宿主设了别的编码，也必须钉成 utf-8（读取端按 utf-8 解码）。
        self.assertEqual(env["PYTHONIOENCODING"], "utf-8")

    def test_reads_current_environ_every_call(self):
        # 不缓存：中途改环境变量必须立刻生效，否则"注入再断言"的验证会失真。
        with patch.dict(os.environ, {}, clear=True):
            os.environ["LATE_API_KEY"] = FAKE_SECRET_VALUE
            os.environ["LATE_PLAIN"] = "1"
            env = child_env()

        self.assertNotIn("LATE_API_KEY", env)
        self.assertEqual(env["LATE_PLAIN"], "1")

    def test_allow_exact_overrides_secret_hints(self):
        # 放行名单是"名字带敏感词但不敏感"的唯一出口；这里用一个自造的放行项
        # 验证机制本身是通的（真实名单目前为空，见 agent/child_env.py）。
        with patch.dict(os.environ, {"FAKE_KEY_HINT": "keep-me"}):
            env = child_env()
            self.assertNotIn("FAKE_KEY_HINT", env)
            with patch(
                "agent.child_env.ALLOW_EXACT",
                frozenset({*ALLOW_EXACT, "FAKE_KEY_HINT"}),
            ):
                env = child_env()
        self.assertEqual(env.get("FAKE_KEY_HINT"), "keep-me")

    def test_hints_are_the_documented_five(self):
        # 黑名单词表是安全口径的一部分：变动必须是有意的（改这里就说明要重新
        # 评估"会不会误杀正常命令"），不能因为重构悄悄改掉。
        self.assertEqual(
            tuple(SECRET_NAME_HINTS),
            ("KEY", "TOKEN", "SECRET", "PASSWORD", "CREDENTIAL"),
        )


class ChildEnvLeakThroughToolsTest(unittest.TestCase):
    """端到端：通过真实的两个执行工具起子进程，注入的 key 必须读不到。"""

    def test_python_run_child_cannot_see_api_key(self):
        with patch.dict(os.environ, {"FOO_API_KEY": FAKE_SECRET_VALUE}):
            result = PythonRunTool().invoke(
                {"command": "python3 -c \"import os;print('FOO_API_KEY' in os.environ)\""}
            )

        self.assertTrue(result.success, result.error)
        self.assertIn("False", result.content)

    def test_shell_child_cannot_expand_api_key(self):
        # shell 路径顺手验证 PATH 之类的正常变量仍然可用（命令本身能跑起来）。
        reference = "%FOO_API_KEY%" if IS_WINDOWS else "$FOO_API_KEY"
        with patch.dict(os.environ, {"FOO_API_KEY": FAKE_SECRET_VALUE}):
            result = CommandTool().invoke({"command": f"echo {reference}"})

        self.assertTrue(result.success, result.error)
        self.assertNotIn(FAKE_SECRET_VALUE, result.data["stdout"])

    def test_python_run_child_can_still_see_plain_vars(self):
        with patch.dict(os.environ, {"PLAIN_MARKER_VAR": FAKE_SECRET_VALUE}):
            result = PythonRunTool().invoke(
                {
                    "command": (
                        "python3 -c \"import os;print(os.environ.get('PLAIN_MARKER_VAR'))\""
                    )
                }
            )

        self.assertTrue(result.success, result.error)
        # 非凭证变量照旧透传：清洗不是"清空环境"，正常工作不受影响。
        self.assertIn(FAKE_SECRET_VALUE, result.content)


if __name__ == "__main__":
    unittest.main()
