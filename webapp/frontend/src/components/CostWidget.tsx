import { useCallback, useEffect, useState } from "react";
import { ChevronDown, ChevronUp, RefreshCw, X } from "lucide-react";
import { API_BASE } from "../api";

type UsageBucket = {
  requests: number;
  input_tokens: number;
  output_tokens: number;
  total_tokens: number;
  cache_hit_tokens: number;
  cache_miss_tokens: number;
  total_cost: string;
};

type CostBalance = {
  currency: string;
  budget: string | null;
  spent: string;
  remaining: string | null;
  budget_set: boolean;
  summary: UsageBucket;
  by_model: Record<string, UsageBucket>;
  by_kind: Record<string, UsageBucket>;
  trend: Array<{ date: string } & UsageBucket>;
};

type BalanceInfo = {
  currency: string | null;
  total_balance: string | null;
  granted_balance: string | null;
  topped_up_balance: string | null;
};

type DeepSeekBalance = {
  available: boolean;
  is_available?: boolean | null;
  balance_infos?: BalanceInfo[];
  error?: string;
};

function money(value: string | null | undefined, currency: string) {
  if (value == null) return "—";
  return `${value} ${currency}`;
}

function count(value: number | null | undefined) {
  if (value == null) return "—";
  return new Intl.NumberFormat().format(value);
}

export function CostWidget({
  variant = "floating",
}: {
  /** floating = 视口右下悬浮（旧形态）；docked = 嵌入检查器底部（2026-11 UI 重构，
   *  消除悬浮件对右栏滚动区点击的遮挡）。 */
  variant?: "floating" | "docked";
} = {}) {
  const [balance, setBalance] = useState<CostBalance | null>(null);
  const [open, setOpen] = useState(false);
  const [showDetails, setShowDetails] = useState(false);
  const [budgetDraft, setBudgetDraft] = useState("");
  const [saving, setSaving] = useState(false);
  const [live, setLive] = useState<DeepSeekBalance | null>(null);
  const [liveLoading, setLiveLoading] = useState(false);

  const load = useCallback(async () => {
    try {
      const response = await fetch(`${API_BASE}/api/cost/balance`);
      const data = (await response.json()) as CostBalance;
      setBalance(data);
      setBudgetDraft((current) =>
        current === "" && data.budget != null ? String(data.budget) : current
      );
    } catch {
      // 后端不可用时静默保持现状。
    }
  }, []);

  const loadLive = useCallback(async () => {
    setLiveLoading(true);
    try {
      const response = await fetch(`${API_BASE}/api/cost/deepseek_balance`);
      setLive((await response.json()) as DeepSeekBalance);
    } catch {
      setLive({ available: false, error: "无法连接到后端。" });
    } finally {
      setLiveLoading(false);
    }
  }, []);

  useEffect(() => {
    load();
    loadLive();
    if (!open) return;
    const timer = window.setInterval(load, 10000);
    return () => window.clearInterval(timer);
  }, [open, load, loadLive]);

  const saveBudget = async () => {
    setSaving(true);
    try {
      const value =
        budgetDraft.trim() === "" ? null : Number(budgetDraft.trim());
      const response = await fetch(`${API_BASE}/api/cost/balance`, {
        method: "PATCH",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ budget: value }),
      });
      if (response.ok) {
        setBalance((await response.json()) as CostBalance);
        setBudgetDraft((current) =>
          current === "" && value != null ? String(value) : current
        );
      }
    } finally {
      setSaving(false);
    }
  };

  const spent = balance ? Number(balance.spent) : 0;
  const budget = balance?.budget != null ? Number(balance.budget) : null;
  const percent =
    budget != null && budget > 0 ? Math.min(100, (spent / budget) * 100) : 0;

  if (!balance) {
    return null;
  }

  return (
    <div
      className={
        variant === "docked"
          ? "shrink-0 border-t border-white/10 px-4 py-3"
          : "fixed bottom-4 right-4 z-50"
      }
    >
      {!open ? (
        <button
          onClick={() => setOpen(true)}
          className="flex items-center gap-2 rounded-full border border-white/10 bg-zinc-900/90 px-4 py-2 text-sm text-zinc-200 shadow-lg backdrop-blur transition hover:bg-zinc-800"
          title="查看成本与余额"
        >
          <span className="text-xs text-zinc-500">成本</span>
          <span className="font-mono">
            {money(balance.spent, balance.currency)}
          </span>
          {balance.budget_set ? (
            <span className="font-mono text-zinc-400">
              余额 {money(balance.remaining, balance.currency)}
            </span>
          ) : null}
        </button>
      ) : (
        <div className="w-80 rounded-2xl border border-white/10 bg-zinc-900/95 p-4 text-sm text-white shadow-2xl backdrop-blur">
          <div className="flex items-center justify-between">
            <h2 className="font-semibold">成本与余额</h2>
            <button
              onClick={() => setOpen(false)}
              className="rounded p-1 text-zinc-400 hover:bg-white/5 hover:text-white"
            >
              <X size={16} />
            </button>
          </div>

          <div className="mt-4 space-y-2">
            <Row label="已消耗" value={money(balance.spent, balance.currency)} />
            <Row
              label="预算"
              value={money(balance.budget, balance.currency)}
            />
            <Row
              label="余额"
              value={money(balance.remaining, balance.currency)}
              accent
            />
            <Row label="请求数" value={count(balance.summary.requests)} />
            <Row
              label="输入 / 输出 token"
              value={`${count(balance.summary.input_tokens)} / ${count(
                balance.summary.output_tokens
              )}`}
            />
          </div>

          {budget != null ? (
            <div className="mt-3">
              <div className="h-1.5 overflow-hidden rounded-full bg-zinc-800">
                <div
                  className="h-full rounded-full bg-blue-500 transition-all"
                  style={{ width: `${percent}%` }}
                />
              </div>
              <div className="mt-1 text-right text-xs text-zinc-500">
                {percent.toFixed(1)}%
              </div>
            </div>
          ) : null}

          <div className="mt-3 flex items-center gap-2">
            <input
              value={budgetDraft}
              onChange={(event) => setBudgetDraft(event.target.value)}
              onKeyDown={(event) => {
                if (event.key === "Enter") saveBudget();
              }}
              type="number"
              step="any"
              placeholder="设置预算"
              className="min-w-0 flex-1 rounded-lg bg-zinc-800 px-3 py-2 text-sm text-white outline-none placeholder:text-zinc-600"
            />
            <button
              onClick={saveBudget}
              disabled={saving}
              className="rounded-lg bg-blue-600 px-3 py-2 text-sm text-white hover:bg-blue-500 disabled:opacity-50"
            >
              {saving ? "保存中" : "保存"}
            </button>
          </div>

          <div className="mt-4 border-t border-white/10 pt-3">
            <div className="flex items-center justify-between">
              <span className="text-xs font-semibold text-zinc-400">
                DeepSeek 账户余额
              </span>
              <button
                onClick={loadLive}
                disabled={liveLoading}
                className="flex items-center gap-1 rounded px-1.5 py-1 text-xs text-zinc-400 hover:bg-white/5 hover:text-white disabled:opacity-50"
              >
                <RefreshCw size={13} className={liveLoading ? "animate-spin" : ""} />
                刷新
              </button>
            </div>

            {!live ? (
              <p className="mt-2 text-xs text-zinc-600">加载中…</p>
            ) : !live.available ? (
              <p className="mt-2 text-xs text-amber-400">
                {live.error || "暂不可用"}
              </p>
            ) : (
              <div className="mt-2 space-y-2">
                <div className="flex items-center justify-between text-xs">
                  <span className="text-zinc-500">可用状态</span>
                  <span
                    className={
                      live.is_available ? "text-emerald-400" : "text-red-400"
                    }
                  >
                    {live.is_available ? "可用" : "不可用"}
                  </span>
                </div>
                {(live.balance_infos ?? []).map((info, index) => (
                  <div
                    key={`${info.currency}-${index}`}
                    className="rounded-lg bg-zinc-800/60 p-2"
                  >
                    <div className="mb-1 text-xs font-semibold text-zinc-300">
                      {info.currency}
                    </div>
                    <div className="space-y-1 text-xs text-zinc-400">
                      <div className="flex justify-between">
                        <span>总额</span>
                        <span className="font-mono">{info.total_balance ?? "—"}</span>
                      </div>
                      <div className="flex justify-between">
                        <span>赠金</span>
                        <span className="font-mono">{info.granted_balance ?? "—"}</span>
                      </div>
                      <div className="flex justify-between">
                        <span>充值</span>
                        <span className="font-mono">{info.topped_up_balance ?? "—"}</span>
                      </div>
                    </div>
                  </div>
                ))}
              </div>
            )}
          </div>

          <button
            onClick={() => setShowDetails((value) => !value)}
            className="mt-3 flex w-full items-center justify-between rounded-lg px-2 py-1.5 text-xs text-zinc-400 hover:bg-white/5 hover:text-zinc-200"
          >
            <span>更多明细</span>
            {showDetails ? <ChevronUp size={14} /> : <ChevronDown size={14} />}
          </button>

          {showDetails ? (
            <div className="mt-2 space-y-3">
              <Breakdown title="按模型" buckets={balance.by_model} />
              <Breakdown title="按类型" buckets={balance.by_kind} />
            </div>
          ) : null}
        </div>
      )}
    </div>
  );
}

function Row({
  label,
  value,
  accent = false,
}: {
  label: string;
  value: string;
  accent?: boolean;
}) {
  return (
    <div className="flex items-center justify-between">
      <span className="text-zinc-500">{label}</span>
      <span
        className={`font-mono ${accent ? "font-semibold text-emerald-400" : ""}`}
      >
        {value}
      </span>
    </div>
  );
}

function Breakdown({
  title,
  buckets,
}: {
  title: string;
  buckets: Record<string, UsageBucket>;
}) {
  const entries = Object.entries(buckets);
  if (entries.length === 0) return null;
  return (
    <div>
      <div className="mb-1 text-xs text-zinc-500">{title}</div>
      <div className="space-y-1">
        {entries.slice(0, 6).map(([name, bucket]) => (
          <div
            key={name}
            className="flex items-center justify-between text-xs text-zinc-400"
          >
            <span className="truncate">{name}</span>
            <span className="font-mono">{bucket.total_cost}</span>
          </div>
        ))}
      </div>
    </div>
  );
}
