"""单入口 `github` 工具（action 分发）的离线单元测试（不发真实网络请求）。

覆盖：注册面（单工具就位、领域子工具与 HTTP 直通版均不注册）、action→风险档
（读自动放行/写需确认）、repo 形态校验、缺 token 快速失败、各 action 的
分发行为（mock urlopen：请求方法/路径/请求体与回执）、缺必填参数的报错。
"""

import json
import os
import unittest
from unittest.mock import patch

from agent import ToolPermissionPolicy
from agent.tool_call import ToolCall
from agent_tools import build_default_registry
from agent_tools.base import ToolError, ToolPermission
from agent_tools.github_tools import GitHubTool
from config import ToolPolicyConfig


class _FakeResponse:
    """urlopen 的最小替身：支持 with 语法，返回固定 JSON。"""

    def __init__(self, payload, status=200):
        self._raw = json.dumps(payload).encode("utf-8")
        self.status = status

    def read(self, amount=-1):
        return self._raw

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False


class GithubToolSurfaceTest(unittest.TestCase):
    """注册面与权限档：单入口 `github`；读自动放行、写需确认。"""

    def test_single_tool_registered(self):
        names = {tool.name for tool in build_default_registry().list()}
        self.assertIn("github", names)
        # 领域子工具与 HTTP 直通版都不应再注册。
        for legacy in (
            "github_api",
            "github_list_issues",
            "github_get_issue",
            "github_list_pulls",
            "github_get_pull",
            "github_create_issue",
            "github_update_issue",
            "github_add_issue_comment",
            "github_create_pull",
            "github_merge_pull",
        ):
            self.assertNotIn(legacy, names)

    def test_policy_read_allowed_write_requires_confirmation(self):
        registry = build_default_registry()
        policy = ToolPermissionPolicy(
            ToolPolicyConfig(
                auto_allow_permissions=["read_only", "local_write", "external_call"],
                auto_allow_tools=[],
                auto_deny_tools=[],
                require_confirmation_tools=[],
            )
        )
        read_decision = policy.allow(
            ToolCall(
                tool_name="github", arguments={"action": "list_issues", "repo": "a/b"}
            ),
            registry=registry,
            user_message="",
        )
        self.assertTrue(read_decision.allowed)

        write_decision = policy.allow(
            ToolCall(
                tool_name="github",
                arguments={"action": "create_issue", "repo": "a/b", "title": "t"},
            ),
            registry=registry,
            user_message="",
        )
        self.assertFalse(write_decision.allowed)
        self.assertTrue(write_decision.requires_confirmation)

    def test_unknown_action_is_conservatively_destructive(self):
        # 未知 action 不放行：分级器的遗漏必须是"多问一次"。
        tool = GitHubTool()
        self.assertIs(
            tool.permission_for({"action": "not_a_real_action"}),
            ToolPermission.DESTRUCTIVE,
        )

    def test_unknown_action_rejected_by_schema_enum(self):
        # schema 层的 enum 校验先于 run()：未知 action 在参数校验即被拦下。
        tool = GitHubTool(config_token="t")
        with self.assertRaisesRegex(ToolError, "不在允许范围内"):
            tool.invoke({"action": "not_a_real_action", "repo": "a/b"})


class GithubDispatchTest(unittest.TestCase):
    """各 action 的分发行为：请求方法/路径/请求体与回执。"""

    def setUp(self):
        self.tool = GitHubTool(config_token="t")
        self.captured: dict = {}

    def _fake(self, payload, status=200):
        def fake_urlopen(request, timeout=None):
            self.captured["method"] = request.get_method()
            self.captured["url"] = request.full_url
            self.captured["auth"] = dict(request.header_items()).get("Authorization")
            raw = request.data
            self.captured["body"] = json.loads(raw.decode("utf-8")) if raw else None
            return _FakeResponse(payload, status)

        return fake_urlopen

    def test_list_issues_filters_prs(self):
        payload = [
            {
                "number": 1,
                "title": "真 issue",
                "state": "open",
                "user": {"login": "u"},
                "labels": [{"name": "bug"}],
                "html_url": "https://github.com/a/b/issues/1",
                "comments": 0,
            },
            {
                "number": 2,
                "title": "是 PR",
                "state": "open",
                "user": {"login": "u"},
                "labels": [],
                "html_url": "u2",
                "pull_request": {"url": "x"},
            },
        ]
        with patch(
            "agent_tools.github_tools.urllib.request.urlopen",
            side_effect=self._fake(payload),
        ):
            result = self.tool.invoke(
                {"action": "list_issues", "repo": "a/b", "state": "open"}
            )

        self.assertTrue(result.success)
        self.assertEqual(result.data["count"], 1)  # PR 被排除
        self.assertEqual(result.data["issues"][0]["number"], 1)
        self.assertIn("已排除 1 条 PR", result.content)
        self.assertIn("per_page=20", self.captured["url"])
        self.assertIn("Bearer t", self.captured["auth"])

    def test_get_issue_truncates_body(self):
        payload = {
            "number": 3,
            "title": "长正文 issue",
            "state": "open",
            "user": {"login": "u"},
            "labels": [],
            "html_url": "u3",
            "comments": 0,
            "body": "x" * 3000,
        }
        with patch(
            "agent_tools.github_tools.urllib.request.urlopen",
            side_effect=self._fake(payload),
        ):
            result = self.tool.invoke({"action": "get_issue", "repo": "a/b", "number": 3})

        self.assertTrue(result.success)
        self.assertIn("已截断", result.content)
        self.assertTrue(result.data["issue"]["body"].startswith("x" * 2000))

    def test_create_issue_sends_title_and_returns_receipt(self):
        with patch(
            "agent_tools.github_tools.urllib.request.urlopen",
            side_effect=self._fake(
                {
                    "number": 7,
                    "title": "新问题",
                    "state": "open",
                    "user": {"login": "u"},
                    "labels": [],
                    "html_url": "https://github.com/a/b/issues/7",
                    "comments": 0,
                }
            ),
        ):
            result = self.tool.invoke(
                {"action": "create_issue", "repo": "a/b", "title": "新问题", "body": "描述"}
            )

        self.assertTrue(result.success)
        self.assertEqual(self.captured["method"], "POST")
        self.assertEqual(self.captured["body"]["title"], "新问题")
        self.assertIn("#7", result.content)

    def test_update_issue_requires_at_least_one_field(self):
        with self.assertRaisesRegex(ToolError, "至少提供"):
            self.tool.invoke({"action": "update_issue", "repo": "a/b", "number": 1})

    def test_update_issue_sends_state(self):
        with patch(
            "agent_tools.github_tools.urllib.request.urlopen",
            side_effect=self._fake(
                {
                    "number": 1,
                    "title": "t",
                    "state": "closed",
                    "user": None,
                    "labels": [],
                    "html_url": "u",
                    "comments": 0,
                }
            ),
        ):
            result = self.tool.invoke(
                {"action": "update_issue", "repo": "a/b", "number": 1, "state": "closed"}
            )

        self.assertTrue(result.success)
        self.assertEqual(self.captured["method"], "PATCH")
        self.assertEqual(self.captured["body"], {"state": "closed"})
        self.assertIn("closed", result.content)

    def test_add_comment_requires_body(self):
        with self.assertRaisesRegex(ToolError, "body"):
            self.tool.invoke({"action": "add_comment", "repo": "a/b", "number": 1})

    def test_create_pull_requires_head_and_base(self):
        with self.assertRaisesRegex(ToolError, "head"):
            self.tool.invoke(
                {"action": "create_pull", "repo": "a/b", "title": "t"}
            )

    def test_merge_pull_sends_merge_method(self):
        with patch(
            "agent_tools.github_tools.urllib.request.urlopen",
            side_effect=self._fake({"merged": True, "sha": "abc123"}),
        ):
            result = self.tool.invoke(
                {
                    "action": "merge_pull",
                    "repo": "a/b",
                    "number": 5,
                    "merge_method": "squash",
                }
            )

        self.assertTrue(result.success)
        self.assertEqual(self.captured["method"], "PUT")
        self.assertIn("pulls/5/merge", self.captured["url"])
        self.assertEqual(self.captured["body"]["merge_method"], "squash")
        self.assertIn("abc123", result.content)

    def test_number_missing_fails_fast(self):
        with self.assertRaisesRegex(ToolError, "number"):
            self.tool.invoke({"action": "get_issue", "repo": "a/b"})

    def test_repo_format_rejected(self):
        with self.assertRaisesRegex(ToolError, "owner/name"):
            self.tool.invoke({"action": "list_issues", "repo": "not a repo"})

    def test_missing_token_fails_before_network(self):
        env = {k: v for k, v in os.environ.items() if k != "GITHUB_TOKEN"}
        with patch.dict(os.environ, env, clear=True):
            with patch(
                "agent_tools.github_tools.urllib.request.urlopen"
            ) as fake_urlopen:
                with self.assertRaisesRegex(ToolError, "未配置 GitHub token"):
                    GitHubTool().invoke(
                        {"action": "list_issues", "repo": "a/b"}
                    )
        fake_urlopen.assert_not_called()


if __name__ == "__main__":
    unittest.main()
