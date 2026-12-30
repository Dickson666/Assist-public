"""GitHub 平台面工具：单入口 `github` + action 分发（issues / pull request）。

设计（2026-11，按用户要求把 9 个领域工具收敛为一个工具入口）：
- **单工具 + action 分发**：与本仓库 `task` 工具同一先例——`action` 参数选能力，
  其余参数按 action 取用。模型只记一个入口，不用在多个工具里挑。
- action 与能力：
    读（EXTERNAL_CALL，默认自动放行）：list_issues / get_issue / list_pulls / get_pull
    写（DESTRUCTIVE，走用户确认）：create_issue / update_issue（关单、重开、
    改标题正文标签）/ add_comment / create_pull / merge_pull（merge/squash/rebase）
- **风险分级走 permission_for**：读 action = EXTERNAL_CALL（与 web_fetch 同档）；
  写 action = DESTRUCTIVE——对共享平台的写操作不可逆且影响他人，必须经确认。
- **token 双源**：`.env` 的 `GITHUB_TOKEN` 优先，其次 `config.json` 的
  `github.token`（入口经 build_default_registry 注入）。两者都空 → 发请求
  之前明确报错。config.json 受 git 跟踪，token 建议放 .env。
- **host 白名单**：只允许 `api.github.com`；repo 参数校验 `owner/name` 形态
  并逐段 URL 编码，杜绝拼接注入。

失败语义：`_github_request` 非 2xx 统一抛带结构化 `data` 的 ToolError
（error_code / status_code / path），403/429 额外提示限流；registry 把 data
并进失败观测（与全工具失败结构契约一致）。
"""

from __future__ import annotations

import json
import os
import re
import urllib.error
import urllib.parse
import urllib.request
from typing import Any, Callable

from agent_tools.base import (
    BaseTool,
    ToolArguments,
    ToolError,
    ToolPermission,
    ToolResult,
    require_int_range,
    truncate_for_output,
)
from agent_tools.registry import ToolRegistry

_API_HOST = "api.github.com"
_API_BASE = f"https://{_API_HOST}"
_DEFAULT_ACCEPT = "application/vnd.github+json"
_API_VERSION = "2022-11-28"
_MAX_BODY_CHARS = 2000

# repo 参数的合法形态：owner/name（逐段 URL 编码兜底注入）。
_REPO_RE = re.compile(r"^[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+$")

# action → 读/写：读 = 查询（EXTERNAL_CALL），写 = 对共享平台的不可逆变更
# （DESTRUCTIVE，走用户确认）。
_READ_ACTIONS = {"list_issues", "get_issue", "list_pulls", "get_pull"}
_WRITE_ACTIONS = {
    "create_issue",
    "update_issue",
    "add_comment",
    "create_pull",
    "merge_pull",
}
_KNOWN_ACTIONS = _READ_ACTIONS | _WRITE_ACTIONS


def _resolve_token(config_token: str) -> str:
    """token 双源：.env 优先（secrets 不该进 git 跟踪的 config.json），config 兜底。"""
    token = os.environ.get("GITHUB_TOKEN", "").strip()
    if token:
        return token
    if config_token:
        return config_token
    raise ToolError(
        "未配置 GitHub token：请在 .env 增加 GITHUB_TOKEN=<token>，"
        "或在 config.json 的 github.token 段配置"
        "（注意 config.json 受 git 跟踪，token 建议放 .env）。"
    )


def _github_request(
    method: str,
    path: str,
    *,
    config_token: str,
    query: dict[str, Any] | None = None,
    body: dict[str, Any] | None = None,
) -> Any:
    """调用 GitHub REST API 并返回解析后的 JSON payload；非 2xx 抛带 data 的 ToolError。

    `path` 已是拼接好的 API 路径（工具侧负责 repo 校验与编码）。
    """
    token = _resolve_token(config_token)
    url = _API_BASE + path
    if query:
        url = url + "?" + urllib.parse.urlencode(query)

    request = urllib.request.Request(
        url,
        method=method,
        headers={
            "Authorization": f"Bearer {token}",
            "Accept": _DEFAULT_ACCEPT,
            "X-GitHub-Api-Version": _API_VERSION,
            "User-Agent": "agent-assist-github-tools",
        },
        data=json.dumps(body).encode("utf-8") if body is not None else None,
    )

    try:
        with urllib.request.urlopen(request, timeout=15) as response:
            status = response.status
            raw = response.read().decode("utf-8", errors="replace")
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")[:500]
        github_message = ""
        try:
            github_message = str(json.loads(detail).get("message") or "")
        except ValueError:
            github_message = detail
        # 403/429 大概率是限流（未认证 60 次/小时、认证 5000 次/小时）：
        # 不提示的话模型会把 "rate limited" 当成"资源不存在"反复重试。
        hint = "（可能是限流，请稍后重试）" if exc.code in (403, 429) else ""
        raise ToolError(
            f"GitHub API 失败：HTTP {exc.code}{hint} {github_message or detail}".strip(),
            data={
                "error_code": "github_api_error",
                "status_code": exc.code,
                "path": path,
            },
        ) from exc
    except urllib.error.URLError as exc:
        raise ToolError(
            f"GitHub API 请求失败：{exc.reason}",
            data={"error_code": "url_error", "path": path},
        ) from exc

    try:
        return json.loads(raw) if raw.strip() else None
    except ValueError:
        return raw


def _validate_repo(repo: Any) -> str:
    """校验 `owner/name` 形态并逐段 URL 编码（防拼接注入）。"""
    repo = str(repo or "").strip()
    if not _REPO_RE.match(repo):
        raise ToolError(
            f"repo 参数应为 owner/name 形态（如 octocat/Hello-World），收到：{repo!r}。"
        )
    owner, name = repo.split("/", 1)
    return f"{urllib.parse.quote(owner, safe='')}/{urllib.parse.quote(name, safe='')}"


def _require_number(arguments: ToolArguments, action: str) -> int:
    value = arguments.get("number")
    if value is None:
        raise ToolError(f"action={action} 缺少必填参数：number（issue/PR 编号）。")
    return require_int_range("number", int(value), minimum=1)


def _require_field(arguments: ToolArguments, name: str, action: str) -> str:
    value = str(arguments.get(name) or "").strip()
    if not value:
        raise ToolError(f"action={action} 缺少必填参数：{name}。")
    return value


def _issue_brief(issue: dict[str, Any]) -> dict[str, Any]:
    """从 issue payload 抽结构化摘要（data 用，保持精简）。"""
    return {
        "number": issue.get("number"),
        "title": issue.get("title"),
        "state": issue.get("state"),
        "user": (issue.get("user") or {}).get("login"),
        "labels": [label.get("name") for label in issue.get("labels", [])],
        "url": issue.get("html_url"),
        "comments": issue.get("comments"),
    }


def _pr_brief(pull: dict[str, Any]) -> dict[str, Any]:
    return {
        "number": pull.get("number"),
        "title": pull.get("title"),
        "state": pull.get("state"),
        "draft": pull.get("draft"),
        "user": (pull.get("user") or {}).get("login"),
        "head": (pull.get("head") or {}).get("ref"),
        "base": (pull.get("base") or {}).get("ref"),
        "url": pull.get("html_url"),
    }


class GitHubTool(BaseTool):
    """GitHub 平台面单入口：action 分发，读自动执行、写经用户确认。"""

    name = "github"
    description = (
        "GitHub 平台面操作（单入口，按 action 分发）。"
        "读操作自动执行：list_issues（列 issue，自动排除 PR）/ "
        "get_issue（issue 详情）/ list_pulls（列 PR）/ get_pull（PR 详情）；"
        "写操作需用户确认：create_issue / update_issue（关单、重开、改标题正文标签）/ "
        "add_comment / create_pull / merge_pull（merge/squash/rebase）。"
        "repo 传 owner/name；需要 GitHub token（环境变量 GITHUB_TOKEN，"
        "配置方式见 README），未配置会明确报错。"
    )
    category = "web"
    keywords = ("github", "issue", "issues", "pull request", "pr", "仓库", "api")
    parameters_schema = {
        "type": "object",
        "properties": {
            "action": {
                "type": "string",
                "enum": [
                    "list_issues",
                    "get_issue",
                    "create_issue",
                    "update_issue",
                    "add_comment",
                    "list_pulls",
                    "get_pull",
                    "create_pull",
                    "merge_pull",
                ],
                "description": (
                    "要执行的 GitHub 操作：读=list_issues/get_issue/list_pulls/get_pull"
                    "（自动执行）；写=create_issue/update_issue/add_comment/"
                    "create_pull/merge_pull（需用户确认）。"
                ),
            },
            "repo": {
                "type": "string",
                "description": "仓库，owner/name 形态（如 octocat/Hello-World）。",
            },
            "number": {
                "type": "integer",
                "description": (
                    "issue/PR 编号（get_issue / update_issue / add_comment / "
                    "merge_pull 必填）。"
                ),
            },
            "state": {
                "type": "string",
                "enum": ["open", "closed", "all"],
                "description": (
                    "list_issues / list_pulls 的状态过滤（默认 open）；"
                    "update_issue 里表示目标状态（closed 关闭 / open 重开）。"
                ),
            },
            "labels": {
                "type": "array",
                "items": {"type": "string"},
                "description": (
                    "create_issue / update_issue 的标签列表"
                    "（update 时整体替换现有标签）。"
                ),
            },
            "label_filter": {
                "type": "string",
                "description": "list_issues 可选：逗号分隔的标签名过滤。",
            },
            "assignee": {
                "type": "string",
                "description": "list_issues 可选：按负责人登录名过滤。",
            },
            "title": {
                "type": "string",
                "description": "create_issue / create_pull / update_issue 的标题。",
            },
            "body": {
                "type": "string",
                "description": "正文 / 描述 / 评论内容（按 action 取用）。",
            },
            "head": {
                "type": "string",
                "description": "create_pull：源分支（要合并进来的分支）。",
            },
            "base": {
                "type": "string",
                "description": "create_pull：目标分支（合并进去的分支）。",
            },
            "draft": {
                "type": "boolean",
                "description": "create_pull：是否创建为 draft PR，默认 false。",
            },
            "merge_method": {
                "type": "string",
                "enum": ["merge", "squash", "rebase"],
                "description": "merge_pull 的合并方式，默认 merge。",
            },
            "commit_title": {
                "type": "string",
                "description": "merge_pull 可选：合并提交的自定义标题。",
            },
            "commit_message": {
                "type": "string",
                "description": "merge_pull 可选：合并提交的自定义说明。",
            },
            "limit": {
                "type": "integer",
                "description": "list_issues / list_pulls 的最多返回条数，默认 20，上限 100。",
            },
        },
        "required": ["action", "repo"],
        "additionalProperties": False,
    }
    # 静态档用于展示与兜底；真正的执行档经 permission_for 按 action 计算。
    permission = ToolPermission.EXTERNAL_CALL

    def __init__(self, config_token: str = "") -> None:
        self.config_token = str(config_token or "").strip()
        super().__init__()

    def permission_for(self, arguments: ToolArguments) -> ToolPermission:
        """按 action 分级：读 = EXTERNAL_CALL（自动放行），写 = DESTRUCTIVE（确认）。"""
        action = str((arguments or {}).get("action") or "")
        if action in _READ_ACTIONS:
            return ToolPermission.EXTERNAL_CALL
        # 未知 action 与写 action 一律按破坏性处理（后者本就如此，前者宁多问）。
        return ToolPermission.DESTRUCTIVE

    def run(self, arguments: ToolArguments) -> ToolResult:
        action = str(arguments.get("action") or "").strip()
        handler = _ACTION_HANDLERS.get(action)
        if handler is None:
            raise ToolError(
                f"未知 action：{action!r}。合法取值：{', '.join(sorted(_KNOWN_ACTIONS))}。"
            )
        return handler(self, arguments)

    # ---------- 读：issues ----------

    def _action_list_issues(self, arguments: ToolArguments) -> ToolResult:
        repo = _validate_repo(arguments.get("repo"))
        limit = require_int_range(
            "limit", int(arguments.get("limit", 20)), minimum=1, maximum=100
        )
        state = str(arguments.get("state") or "open")
        query: dict[str, Any] = {"state": state, "per_page": limit}
        if arguments.get("label_filter"):
            query["labels"] = str(arguments["label_filter"])
        if arguments.get("assignee"):
            query["assignee"] = str(arguments["assignee"])

        payload = self._request("GET", f"/repos/{repo}/issues", query=query)
        # GitHub 的 issues 端点会混入 PR（带 pull_request 键）：issue 视图排除之。
        issues = [item for item in payload or [] if "pull_request" not in item]
        pr_count = len(payload or []) - len(issues)
        # 每条 issue 的 brief 只物化一次：渲染文本行与 data 用的是同一批（此前
        # 两处各调一次 `_issue_brief`，等于同一份解析做两遍）。
        briefs = [_issue_brief(item) for item in issues]
        lines = [
            f"repo {repo}：{len(issues)} 条 issue（state={state}）"
            + (f"；已排除 {pr_count} 条 PR" if pr_count else "")
        ]
        for brief in briefs:
            labels = ",".join(brief["labels"])
            suffix = f" [{labels}]" if labels else ""
            lines.append(
                f"[#{brief['number']}] {brief['title']} ({brief['state']}){suffix}"
            )
        return ToolResult.ok(
            "\n".join(lines),
            data={
                "repo": repo,
                "action": "list_issues",
                "count": len(issues),
                "issues": briefs,
            },
        )

    def _action_get_issue(self, arguments: ToolArguments) -> ToolResult:
        repo = _validate_repo(arguments.get("repo"))
        number = _require_number(arguments, "get_issue")
        issue = self._request("GET", f"/repos/{repo}/issues/{number}")
        brief = _issue_brief(issue)
        body, _ = truncate_for_output(
            str(issue.get("body") or ""), _MAX_BODY_CHARS
        )
        lines = [
            f"[#{brief['number']}] {brief['title']}（{brief['state']}）",
            f"作者：{brief['user']}｜标签：{', '.join(brief['labels']) or '无'}"
            f"｜评论：{brief['comments']}",
            f"链接：{brief['url']}",
            "正文：",
            body or "（无正文）",
        ]
        return ToolResult.ok(
            "\n".join(lines),
            data={"repo": repo, "action": "get_issue", "issue": {**brief, "body": body}},
        )

    def _action_create_issue(self, arguments: ToolArguments) -> ToolResult:
        repo = _validate_repo(arguments.get("repo"))
        title = _require_field(arguments, "title", "create_issue")
        body: dict[str, Any] = {"title": title}
        if arguments.get("body"):
            body["body"] = str(arguments["body"])
        if arguments.get("labels"):
            body["labels"] = [str(label) for label in arguments["labels"]]

        issue = self._request("POST", f"/repos/{repo}/issues", body=body)
        return ToolResult.ok(
            f"已创建 issue #{issue.get('number')}：{issue.get('title')}\n"
            f"{issue.get('html_url')}",
            data={"repo": repo, "action": "create_issue", "issue": _issue_brief(issue)},
        )

    def _action_update_issue(self, arguments: ToolArguments) -> ToolResult:
        repo = _validate_repo(arguments.get("repo"))
        number = _require_number(arguments, "update_issue")
        updates: dict[str, Any] = {}
        if arguments.get("state"):
            updates["state"] = str(arguments["state"])
        if arguments.get("title"):
            updates["title"] = str(arguments["title"])
        if arguments.get("body"):
            updates["body"] = str(arguments["body"])
        if arguments.get("labels") is not None:
            updates["labels"] = [str(label) for label in arguments["labels"]]
        if not updates:
            raise ToolError(
                "action=update_issue 没有要更新的字段："
                "请至少提供 state / title / body / labels 之一。"
            )

        issue = self._request(
            "PATCH", f"/repos/{repo}/issues/{number}", body=updates
        )
        return ToolResult.ok(
            f"已更新 issue #{issue.get('number')}（state={issue.get('state')}）："
            f"{issue.get('title')}",
            data={
                "repo": repo,
                "action": "update_issue",
                "issue": _issue_brief(issue),
                "updated": list(updates),
            },
        )

    def _action_add_comment(self, arguments: ToolArguments) -> ToolResult:
        repo = _validate_repo(arguments.get("repo"))
        number = _require_number(arguments, "add_comment")
        body = _require_field(arguments, "body", "add_comment")
        comment = self._request(
            "POST", f"/repos/{repo}/issues/{number}/comments", body={"body": body}
        )
        return ToolResult.ok(
            f"已在 #{number} 添加评论：{comment.get('html_url')}",
            data={
                "repo": repo,
                "action": "add_comment",
                "number": number,
                "comment_url": comment.get("html_url"),
            },
        )

    # ---------- 读：pulls ----------

    def _action_list_pulls(self, arguments: ToolArguments) -> ToolResult:
        repo = _validate_repo(arguments.get("repo"))
        limit = require_int_range(
            "limit", int(arguments.get("limit", 20)), minimum=1, maximum=100
        )
        state = str(arguments.get("state") or "open")
        pulls = self._request(
            "GET", f"/repos/{repo}/pulls", query={"state": state, "per_page": limit}
        )
        lines = [f"repo {repo}：{len(pulls or [])} 条 PR（state={state}）"]
        # 与 `_action_list_issues` 同型：brief 只物化一次，文本行与 data 复用。
        briefs = [_pr_brief(item) for item in pulls or []]
        for brief in briefs:
            draft = "（draft）" if brief["draft"] else ""
            lines.append(
                f"[#{brief['number']}] {brief['title']} ({brief['state']}){draft} "
                f"{brief['head']}→{brief['base']}"
            )
        return ToolResult.ok(
            "\n".join(lines),
            data={
                "repo": repo,
                "action": "list_pulls",
                "count": len(pulls or []),
                "pulls": briefs,
            },
        )

    def _action_get_pull(self, arguments: ToolArguments) -> ToolResult:
        repo = _validate_repo(arguments.get("repo"))
        number = _require_number(arguments, "get_pull")
        pull = self._request("GET", f"/repos/{repo}/pulls/{number}")
        brief = _pr_brief(pull)
        body, _ = truncate_for_output(
            str(pull.get("body") or ""), _MAX_BODY_CHARS
        )
        lines = [
            f"[#{brief['number']}] {brief['title']}（{brief['state']}）"
            + ("（draft）" if brief["draft"] else ""),
            f"分支：{brief['head']} → {brief['base']}｜作者：{brief['user']}",
            f"链接：{brief['url']}",
            "描述：",
            body or "（无描述）",
        ]
        return ToolResult.ok(
            "\n".join(lines),
            data={"repo": repo, "action": "get_pull", "pull": {**brief, "body": body}},
        )

    def _action_create_pull(self, arguments: ToolArguments) -> ToolResult:
        repo = _validate_repo(arguments.get("repo"))
        title = _require_field(arguments, "title", "create_pull")
        head = _require_field(arguments, "head", "create_pull")
        base = _require_field(arguments, "base", "create_pull")
        pull = self._request(
            "POST",
            f"/repos/{repo}/pulls",
            body={
                "title": title,
                "head": head,
                "base": base,
                **({"body": str(arguments["body"])} if arguments.get("body") else {}),
                **({"draft": bool(arguments["draft"])} if "draft" in arguments else {}),
            },
        )
        brief = _pr_brief(pull)
        return ToolResult.ok(
            f"已创建 PR #{brief['number']}：{brief['title']} "
            f"（{brief['head']} → {brief['base']}）\n{brief['url']}",
            data={"repo": repo, "action": "create_pull", "pull": brief},
        )

    def _action_merge_pull(self, arguments: ToolArguments) -> ToolResult:
        repo = _validate_repo(arguments.get("repo"))
        number = _require_number(arguments, "merge_pull")
        merge_method = str(arguments.get("merge_method") or "merge")
        body: dict[str, Any] = {"merge_method": merge_method}
        if arguments.get("commit_title"):
            body["commit_title"] = str(arguments["commit_title"])
        if arguments.get("commit_message"):
            body["commit_message"] = str(arguments["commit_message"])

        result = self._request(
            "PUT", f"/repos/{repo}/pulls/{number}/merge", body=body
        )
        return ToolResult.ok(
            f"已合并 PR #{number}（{merge_method}）：sha={result.get('sha')}",
            data={
                "repo": repo,
                "action": "merge_pull",
                "number": number,
                "merged": result.get("merged"),
                "sha": result.get("sha"),
                "merge_method": merge_method,
            },
        )

    # ---------- token / 请求 ----------

    def _request(
        self,
        method: str,
        path: str,
        *,
        query: dict[str, Any] | None = None,
        body: dict[str, Any] | None = None,
    ) -> Any:
        return _github_request(
            method, path, config_token=self.config_token, query=query, body=body
        )


_ACTION_HANDLERS: dict[str, Callable[[GitHubTool, ToolArguments], ToolResult]] = {
    "list_issues": GitHubTool._action_list_issues,
    "get_issue": GitHubTool._action_get_issue,
    "create_issue": GitHubTool._action_create_issue,
    "update_issue": GitHubTool._action_update_issue,
    "add_comment": GitHubTool._action_add_comment,
    "list_pulls": GitHubTool._action_list_pulls,
    "get_pull": GitHubTool._action_get_pull,
    "create_pull": GitHubTool._action_create_pull,
    "merge_pull": GitHubTool._action_merge_pull,
}


def register_github_tools(registry: ToolRegistry, *, config_token: str = "") -> None:
    """注册单入口 `github` 工具；token 的 config 源由入口装配注入，env 源在调用时读取。"""
    registry.register(GitHubTool(config_token=config_token))
