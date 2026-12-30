import { useCallback, useEffect, useState } from "react";
import { API_BASE } from "../api";

type Tool = {
  name: string;
  description: string;
  category: string;
  keywords: string[];
  permission: string;
  parameters: Record<string, unknown>;
  enabled: boolean;
  auto_allow: boolean;
  timeout: number | null;
  output_truncation: number | null;
};

type Skill = {
  name: string;
  description: string;
  path: string;
  category: string;
  keywords: string;
  version: string | null;
  enabled: boolean;
  priority: number;
};

type User = {
  id: string;
  name: string;
  role: string;
  token_quota: number | null;
  enabled: boolean;
};

type UsageBucket = {
  requests: number;
  input_tokens: number;
  output_tokens: number;
  total_tokens: number;
  cache_hit_tokens: number;
  cache_miss_tokens: number;
  total_cost: string;
};

type Usage = {
  summary: UsageBucket;
  by_model: Record<string, UsageBucket>;
  by_kind: Record<string, UsageBucket>;
  trend: Array<{ date: string } & UsageBucket>;
};

type Tab = "tools" | "skills" | "users" | "usage" | "export";

const TABS: Array<{ id: Tab; label: string }> = [
  { id: "tools", label: "工具" },
  { id: "skills", label: "Skill" },
  { id: "users", label: "用户" },
  { id: "usage", label: "用量" },
  { id: "export", label: "导出" },
];

function formatNumber(value: number | null | undefined) {
  if (value == null) return "—";
  return new Intl.NumberFormat().format(value);
}

export function AdminPanel({ onClose }: { onClose: () => void }) {
  const [tab, setTab] = useState<Tab>("tools");
  const [tools, setTools] = useState<Tool[]>([]);
  const [skills, setSkills] = useState<Skill[]>([]);
  const [users, setUsers] = useState<User[]>([]);
  const [usage, setUsage] = useState<Usage | null>(null);
  const [loading, setLoading] = useState(false);
  const [message, setMessage] = useState("");

  const loadTools = useCallback(async () => {
    const response = await fetch(`${API_BASE}/api/admin/tools`);
    const data = (await response.json()) as { tools: Tool[] };
    setTools(data.tools ?? []);
  }, []);

  const loadSkills = useCallback(async () => {
    const response = await fetch(`${API_BASE}/api/admin/skills`);
    const data = (await response.json()) as { skills: Skill[] };
    setSkills(data.skills ?? []);
  }, []);

  const loadUsers = useCallback(async () => {
    const response = await fetch(`${API_BASE}/api/admin/users`);
    const data = (await response.json()) as { users: User[] };
    setUsers(data.users ?? []);
  }, []);

  const loadUsage = useCallback(async () => {
    const response = await fetch(`${API_BASE}/api/admin/usage`);
    setUsage((await response.json()) as Usage);
  }, []);

  useEffect(() => {
    setLoading(true);
    setMessage("");
    const loaders: Record<Tab, () => Promise<void>> = {
      tools: loadTools,
      skills: loadSkills,
      users: loadUsers,
      usage: loadUsage,
      export: async () => undefined,
    };
    loaders[tab]()
      .catch(() => setMessage("加载失败，请确认后端已启动。"))
      .finally(() => setLoading(false));
  }, [tab, loadTools, loadSkills, loadUsers, loadUsage]);

  const patch = async (url: string, body: Record<string, unknown>) => {
    const response = await fetch(url, {
      method: "PATCH",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    });
    if (!response.ok) {
      throw new Error("更新失败");
    }
    return response.json();
  };

  const updateTool = async (name: string, body: Record<string, unknown>) => {
    await patch(`${API_BASE}/api/admin/tools/${encodeURIComponent(name)}`, body);
    await loadTools();
  };

  const updateSkill = async (name: string, body: Record<string, unknown>) => {
    await patch(`${API_BASE}/api/admin/skills/${encodeURIComponent(name)}`, body);
    await loadSkills();
  };

  const updateUser = async (id: string, body: Record<string, unknown>) => {
    await patch(`${API_BASE}/api/admin/users/${encodeURIComponent(id)}`, body);
    await loadUsers();
  };

  const createUser = async (name: string, role: string) => {
    const response = await fetch(`${API_BASE}/api/admin/users`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ name, role }),
    });
    if (!response.ok) {
      throw new Error("创建失败");
    }
    await loadUsers();
  };

  const download = (filename: string, data: unknown) => {
    const blob = new Blob([JSON.stringify(data, null, 2)], {
      type: "application/json",
    });
    const url = URL.createObjectURL(blob);
    const anchor = document.createElement("a");
    anchor.href = url;
    anchor.download = filename;
    anchor.click();
    URL.revokeObjectURL(url);
  };

  return (
    <div className="flex h-screen flex-col bg-zinc-950 text-white">
      <header className="flex items-center justify-between border-b border-white/10 px-6 py-3">
        <div className="flex items-center gap-4">
          <h1 className="text-base font-semibold">管理后台</h1>
          <nav className="flex gap-1">
            {TABS.map((item) => (
              <button
                key={item.id}
                onClick={() => setTab(item.id)}
                className={`rounded-lg px-3 py-1.5 text-sm transition ${
                  tab === item.id
                    ? "bg-blue-600 text-white"
                    : "text-zinc-400 hover:bg-white/5 hover:text-white"
                }`}
              >
                {item.label}
              </button>
            ))}
          </nav>
        </div>
        <button
          onClick={onClose}
          className="rounded-lg border border-white/10 px-3 py-1.5 text-sm text-zinc-300 hover:bg-white/5"
        >
          返回聊天
        </button>
      </header>

      <div className="flex-1 overflow-y-auto px-6 py-5">
        {message ? <p className="mb-4 text-sm text-red-400">{message}</p> : null}
        {loading ? <p className="text-sm text-zinc-500">加载中…</p> : null}

        {!loading && tab === "tools" ? <ToolsTab tools={tools} onUpdate={updateTool} /> : null}
        {!loading && tab === "skills" ? <SkillsTab skills={skills} onUpdate={updateSkill} /> : null}
        {!loading && tab === "users" ? (
          <UsersTab users={users} onUpdate={updateUser} onCreate={createUser} />
        ) : null}
        {!loading && tab === "usage" ? <UsageTab usage={usage} /> : null}
        {!loading && tab === "export" ? <ExportTab onDownload={download} /> : null}
      </div>
    </div>
  );
}

function ToolsTab({
  tools,
  onUpdate,
}: {
  tools: Tool[];
  onUpdate: (name: string, body: Record<string, unknown>) => Promise<void>;
}) {
  return (
    <div className="space-y-3">
      <p className="text-sm text-zinc-500">
        共 {tools.length} 个工具。启用/禁用会实时影响 Agent 可用工具集，auto_allow 会跳过确认。
      </p>
      {tools.map((tool) => (
        <div
          key={tool.name}
          className="rounded-xl border border-white/10 bg-zinc-900 p-4"
        >
          <div className="flex items-start justify-between gap-4">
            <div className="min-w-0">
              <div className="flex flex-wrap items-center gap-2">
                <span className="font-mono text-sm text-white">{tool.name}</span>
                <span className="rounded bg-white/10 px-1.5 py-0.5 text-xs text-zinc-400">
                  {tool.category}
                </span>
                <span className="rounded bg-white/10 px-1.5 py-0.5 text-xs text-zinc-400">
                  {tool.permission}
                </span>
              </div>
              <p className="mt-1 text-xs leading-5 text-zinc-400">
                {tool.description}
              </p>
              {tool.keywords.length > 0 ? (
                <p className="mt-1 text-xs text-zinc-600">
                  关键词：{tool.keywords.join("、")}
                </p>
              ) : null}
              <details className="mt-2 text-xs text-zinc-500">
                <summary className="cursor-pointer hover:text-zinc-300">
                  查看参数 schema
                </summary>
                <pre className="mt-2 max-h-48 overflow-auto rounded-lg bg-black/40 p-3 font-mono text-[11px] text-zinc-400">
                  {JSON.stringify(tool.parameters, null, 2)}
                </pre>
              </details>
            </div>

            <div className="flex shrink-0 flex-col items-end gap-2">
              <Toggle
                label="启用"
                value={tool.enabled}
                onChange={(value) => onUpdate(tool.name, { enabled: value })}
              />
              <Toggle
                label="自动允许"
                value={tool.auto_allow}
                onChange={(value) => onUpdate(tool.name, { auto_allow: value })}
              />
              <NumberField
                label="超时(秒)"
                value={tool.timeout}
                onCommit={(value) => onUpdate(tool.name, { timeout: value })}
              />
              <NumberField
                label="输出截断"
                value={tool.output_truncation}
                onCommit={(value) =>
                  onUpdate(tool.name, { output_truncation: value })
                }
              />
            </div>
          </div>
        </div>
      ))}
    </div>
  );
}

function SkillsTab({
  skills,
  onUpdate,
}: {
  skills: Skill[];
  onUpdate: (name: string, body: Record<string, unknown>) => Promise<void>;
}) {
  return (
    <div className="space-y-3">
      <p className="text-sm text-zinc-500">共 {skills.length} 个 Skill。</p>
      {/* 技能选择已下线（2026-09）：技能文本仍在仓库里，但不再参与 prompt 装配，
          因此下面的启用/优先级开关不影响运行时行为。 */}
      <p className="text-xs text-amber-400/80">
        技能不再参与自动选择：仅保留 skills/&lt;名称&gt;/SKILL.md 文本，prompt 不注入技能段；
        启用与优先级开关已无运行时效果。
      </p>
      {skills.map((skill) => (
        <div
          key={skill.name}
          className="rounded-xl border border-white/10 bg-zinc-900 p-4"
        >
          <div className="flex items-start justify-between gap-4">
            <div className="min-w-0">
              <div className="flex flex-wrap items-center gap-2">
                <span className="font-mono text-sm text-white">{skill.name}</span>
                {skill.version ? (
                  <span className="rounded bg-white/10 px-1.5 py-0.5 text-xs text-zinc-400">
                    v{skill.version}
                  </span>
                ) : null}
                {skill.category ? (
                  <span className="rounded bg-white/10 px-1.5 py-0.5 text-xs text-zinc-400">
                    {skill.category}
                  </span>
                ) : null}
              </div>
              <p className="mt-1 text-xs leading-5 text-zinc-400">
                {skill.description}
              </p>
              <p className="mt-1 font-mono text-xs text-zinc-600">{skill.path}</p>
              {skill.keywords ? (
                <p className="mt-1 text-xs text-zinc-600">
                  关键词：{skill.keywords}
                </p>
              ) : null}
            </div>
            <div className="flex shrink-0 flex-col items-end gap-2">
              <Toggle
                label="启用"
                value={skill.enabled}
                onChange={(value) => onUpdate(skill.name, { enabled: value })}
              />
              <NumberField
                label="优先级"
                value={skill.priority}
                onCommit={(value) => onUpdate(skill.name, { priority: value })}
              />
            </div>
          </div>
        </div>
      ))}
    </div>
  );
}

function UsersTab({
  users,
  onUpdate,
  onCreate,
}: {
  users: User[];
  onUpdate: (id: string, body: Record<string, unknown>) => Promise<void>;
  onCreate: (name: string, role: string) => Promise<void>;
}) {
  const [name, setName] = useState("");
  const [role, setRole] = useState("viewer");

  const createUser = async () => {
    if (!name.trim()) return;
    await onCreate(name.trim(), role);
    setName("");
    setRole("viewer");
  };

  return (
    <div className="space-y-4">
      <div className="flex items-end gap-3 rounded-xl border border-white/10 bg-zinc-900 p-4">
        <label className="flex flex-col gap-1 text-xs text-zinc-500">
          用户名
          <input
            value={name}
            onChange={(event) => setName(event.target.value)}
            className="rounded-lg bg-zinc-800 px-3 py-2 text-sm text-white outline-none"
            placeholder="新用户名"
          />
        </label>
        <label className="flex flex-col gap-1 text-xs text-zinc-500">
          角色
          <select
            value={role}
            onChange={(event) => setRole(event.target.value)}
            className="rounded-lg bg-zinc-800 px-3 py-2 text-sm text-white outline-none"
          >
            <option value="admin">admin</option>
            <option value="editor">editor</option>
            <option value="viewer">viewer</option>
          </select>
        </label>
        <button
          onClick={createUser}
          className="rounded-lg bg-blue-600 px-4 py-2 text-sm text-white hover:bg-blue-500"
        >
          添加用户
        </button>
      </div>

      {users.map((user) => (
        <div
          key={user.id}
          className="flex items-center justify-between rounded-xl border border-white/10 bg-zinc-900 p-4"
        >
          <div>
            <div className="text-sm text-white">{user.name}</div>
            <div className="font-mono text-xs text-zinc-500">{user.id}</div>
          </div>
          <div className="flex items-center gap-3">
            <select
              value={user.role}
              onChange={(event) => onUpdate(user.id, { role: event.target.value })}
              className="rounded-lg bg-zinc-800 px-3 py-2 text-sm text-white outline-none"
            >
              <option value="admin">admin</option>
              <option value="editor">editor</option>
              <option value="viewer">viewer</option>
            </select>
            <NumberField
              label="token 配额"
              value={user.token_quota}
              onCommit={(value) => onUpdate(user.id, { token_quota: value })}
            />
            <Toggle
              label="启用"
              value={user.enabled}
              onChange={(value) => onUpdate(user.id, { enabled: value })}
            />
          </div>
        </div>
      ))}
    </div>
  );
}

function UsageTab({ usage }: { usage: Usage | null }) {
  if (!usage) return <p className="text-sm text-zinc-500">暂无用量数据。</p>;

  const summary = usage.summary;
  const cards = [
    ["请求数", formatNumber(summary.requests)],
    ["输入 token", formatNumber(summary.input_tokens)],
    ["输出 token", formatNumber(summary.output_tokens)],
    ["总 token", formatNumber(summary.total_tokens)],
    ["缓存命中", formatNumber(summary.cache_hit_tokens)],
    ["总成本", summary.total_cost],
  ];

  return (
    <div className="space-y-6">
      <div className="grid grid-cols-2 gap-3 md:grid-cols-3 lg:grid-cols-6">
        {cards.map(([label, value]) => (
          <div
            key={label}
            className="rounded-xl border border-white/10 bg-zinc-900 p-4"
          >
            <div className="text-xs text-zinc-500">{label}</div>
            <div className="mt-1 text-lg font-semibold text-white">{value}</div>
          </div>
        ))}
      </div>

      <BucketTable title="按模型" buckets={usage.by_model} />
      <BucketTable title="按调用类型" buckets={usage.by_kind} />

      <div className="rounded-xl border border-white/10 bg-zinc-900 p-4">
        <h2 className="mb-3 text-sm font-semibold text-white">趋势</h2>
        <table className="w-full text-left text-sm">
          <thead>
            <tr className="text-xs text-zinc-500">
              <th className="py-2">日期</th>
              <th className="py-2">请求</th>
              <th className="py-2">输入</th>
              <th className="py-2">输出</th>
              <th className="py-2">成本</th>
            </tr>
          </thead>
          <tbody>
            {usage.trend.map((item) => (
              <tr key={item.date} className="border-t border-white/5 text-zinc-300">
                <td className="py-2">{item.date}</td>
                <td className="py-2">{formatNumber(item.requests)}</td>
                <td className="py-2">{formatNumber(item.input_tokens)}</td>
                <td className="py-2">{formatNumber(item.output_tokens)}</td>
                <td className="py-2">{item.total_cost}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </div>
  );
}

function BucketTable({
  title,
  buckets,
}: {
  title: string;
  buckets: Record<string, UsageBucket>;
}) {
  const entries = Object.entries(buckets);
  if (entries.length === 0) return null;
  return (
    <div className="rounded-xl border border-white/10 bg-zinc-900 p-4">
      <h2 className="mb-3 text-sm font-semibold text-white">{title}</h2>
      <table className="w-full text-left text-sm">
        <thead>
          <tr className="text-xs text-zinc-500">
            <th className="py-2">名称</th>
            <th className="py-2">请求</th>
            <th className="py-2">输入</th>
            <th className="py-2">输出</th>
            <th className="py-2">缓存命中</th>
            <th className="py-2">成本</th>
          </tr>
        </thead>
        <tbody>
          {entries.map(([key, bucket]) => (
            <tr key={key} className="border-t border-white/5 text-zinc-300">
              <td className="py-2 font-mono">{key}</td>
              <td className="py-2">{formatNumber(bucket.requests)}</td>
              <td className="py-2">{formatNumber(bucket.input_tokens)}</td>
              <td className="py-2">{formatNumber(bucket.output_tokens)}</td>
              <td className="py-2">{formatNumber(bucket.cache_hit_tokens)}</td>
              <td className="py-2">{bucket.total_cost}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

function ExportTab({
  onDownload,
}: {
  onDownload: (filename: string, data: unknown) => void;
}) {
  const [conversations, setConversations] = useState<
    Array<{ id: string; title: string }>
  >([]);

  useEffect(() => {
    fetch(`${API_BASE}/api/conversations`)
      .then((response) => response.json())
      .then((data: { conversations: Array<{ id: string; title: string }> }) =>
        setConversations(data.conversations ?? [])
      )
      .catch(() => setConversations([]));
  }, []);

  const exportJson = async (url: string, filename: string) => {
    const response = await fetch(url);
    onDownload(filename, await response.json());
  };

  return (
    <div className="space-y-6">
      <div className="rounded-xl border border-white/10 bg-zinc-900 p-4">
        <h2 className="mb-3 text-sm font-semibold text-white">会话导出</h2>
        {conversations.length === 0 ? (
          <p className="text-sm text-zinc-500">暂无会话。</p>
        ) : (
          <div className="space-y-2">
            {conversations.map((conversation) => (
              <div
                key={conversation.id}
                className="flex items-center justify-between rounded-lg bg-zinc-800/60 px-3 py-2"
              >
                <span className="truncate text-sm text-zinc-300">
                  {conversation.title || conversation.id}
                </span>
                <button
                  onClick={() =>
                    exportJson(
                      `${API_BASE}/api/admin/export/conversations/${conversation.id}`,
                      `conversation-${conversation.id}.json`,
                    )
                  }
                  className="rounded-lg bg-blue-600 px-3 py-1.5 text-xs text-white hover:bg-blue-500"
                >
                  下载
                </button>
              </div>
            ))}
          </div>
        )}
      </div>

      <div className="flex gap-3">
        <button
          onClick={() =>
            exportJson(
              `${API_BASE}/api/admin/export/traces?limit=1000`,
              "traces.json",
            )
          }
          className="rounded-lg bg-zinc-800 px-4 py-2 text-sm text-white hover:bg-zinc-700"
        >
          导出 Trace
        </button>
        <button
          onClick={() =>
            exportJson(
              `${API_BASE}/api/admin/export/costs?limit=1000`,
              "costs.json",
            )
          }
          className="rounded-lg bg-zinc-800 px-4 py-2 text-sm text-white hover:bg-zinc-700"
        >
          导出成本记录
        </button>
      </div>
    </div>
  );
}

function Toggle({
  label,
  value,
  onChange,
}: {
  label: string;
  value: boolean;
  onChange: (value: boolean) => void;
}) {
  return (
    <label className="flex items-center gap-2 text-xs text-zinc-400">
      <span>{label}</span>
      <button
        onClick={() => onChange(!value)}
        className={`relative h-5 w-9 rounded-full transition ${
          value ? "bg-blue-600" : "bg-zinc-700"
        }`}
      >
        <span
          className={`absolute top-0.5 h-4 w-4 rounded-full bg-white transition ${
            value ? "left-4" : "left-0.5"
          }`}
        />
      </button>
    </label>
  );
}

function NumberField({
  label,
  value,
  onCommit,
}: {
  label: string;
  value: number | null;
  onCommit: (value: number | null) => void;
}) {
  const [draft, setDraft] = useState(value == null ? "" : String(value));

  useEffect(() => {
    setDraft(value == null ? "" : String(value));
  }, [value]);

  const commit = () => {
    if (draft.trim() === "") {
      onCommit(null);
      return;
    }
    const parsed = Number(draft);
    if (!Number.isNaN(parsed)) {
      onCommit(parsed);
    } else {
      setDraft(value == null ? "" : String(value));
    }
  };

  return (
    <label className="flex items-center gap-2 text-xs text-zinc-400">
      <span>{label}</span>
      <input
        value={draft}
        onChange={(event) => setDraft(event.target.value)}
        onBlur={commit}
        onKeyDown={(event) => {
          if (event.key === "Enter") event.currentTarget.blur();
        }}
        className="w-20 rounded-lg bg-zinc-800 px-2 py-1 text-sm text-white outline-none"
        type="number"
      />
    </label>
  );
}
