import { Activity, ShieldAlert } from "lucide-react";
import type { Citation, CostSummary, PendingAction, ProgressItem, ToolCallState, TraceItem } from "../types";
import { ToolCallCard } from "./ToolCallCard";
import { CostWidget } from "./CostWidget";

type Props = {
  toolCalls: ToolCallState[];
  progress: ProgressItem[];
  pending: PendingAction[];
  cost: CostSummary | null;
  traces: TraceItem[];
  citations: Citation[];
  runState: "idle" | "running" | "done" | "error";
  onConfirm: (id: string) => void;
  onReject: (id: string) => void;
};

export function InspectorPanel({
  toolCalls,
  progress,
  pending,
  cost,
  traces,
  citations,
  runState,
  onConfirm,
  onReject,
}: Props) {
  return (
    <aside className="hidden w-96 flex-col border-l border-white/10 bg-zinc-950 xl:flex">
      <div className="border-b border-white/10 px-4 py-4">
        <div className="flex items-center gap-2 text-sm font-medium text-white">
          <Activity size={16} className="text-blue-400" />
          Inspector
        </div>
      </div>

      <div className="flex-1 space-y-5 overflow-y-auto p-4">
        {progress.length > 0 ? (
          <section>
            <div className="mb-2 text-xs font-medium uppercase text-blue-300">
              运行进度
            </div>
            <div className="mb-2 h-1.5 overflow-hidden rounded-full bg-white/10">
              <div
                className={`h-full rounded-full transition-all ${
                  runState === "done"
                    ? "bg-emerald-500"
                    : runState === "error"
                      ? "bg-red-500"
                      : "bg-blue-500"
                }`}
                style={{
                  width:
                    runState === "done" || runState === "error"
                      ? "100%"
                      : `${Math.min(progress.length * 12, 90)}%`,
                }}
              />
            </div>
            <p className="mb-2 text-xs text-zinc-500">
              {runState === "running"
                ? "运行中"
                : runState === "done"
                  ? "已完成"
                  : runState === "error"
                    ? "执行失败"
                    : "空闲"}
            </p>
            <div className="space-y-2">
              {progress.slice(-8).map((item) => (
                <div
                  key={item.id}
                  className="rounded-lg border border-white/5 bg-zinc-900/70 px-3 py-2"
                >
                  <span className="block text-xs text-zinc-500">{item.stage}</span>
                  <span className="mt-1 block text-sm text-zinc-200">
                    {item.message}
                  </span>
                </div>
              ))}
            </div>
          </section>
        ) : null}

        {pending.length > 0 ? (
          <section>
            <div className="mb-2 flex items-center gap-2 text-xs font-medium uppercase text-amber-300">
              <ShieldAlert size={14} />
              待确认操作
            </div>
            <div className="space-y-2">
              {pending.map((action) => (
                <div
                  key={action.id}
                  className="rounded-xl border border-amber-500/20 bg-amber-500/5 p-3"
                >
                  <p className="text-sm font-medium text-white">
                    {action.tool_name}
                  </p>
                  <p className="mt-1 text-xs text-zinc-400">
                    {action.intent || action.reason}
                  </p>
                  <div className="mt-3 flex gap-2">
                    <button
                      onClick={() => onConfirm(action.id)}
                      className="flex-1 rounded-lg bg-emerald-500/20 px-3 py-2 text-xs font-medium text-emerald-300 hover:bg-emerald-500/30"
                    >
                      确认
                    </button>
                    <button
                      onClick={() => onReject(action.id)}
                      className="flex-1 rounded-lg bg-red-500/20 px-3 py-2 text-xs font-medium text-red-300 hover:bg-red-500/30"
                    >
                      拒绝
                    </button>
                  </div>
                </div>
              ))}
            </div>
          </section>
        ) : null}

        {cost ? (
          <section>
            <div className="mb-2 text-xs font-medium uppercase text-emerald-300">
              Cost / Token
            </div>
            <div className="rounded-xl border border-white/10 bg-zinc-900 p-3 text-sm text-zinc-300">
              <p>请求数：{cost.requests}</p>
              <p>输入 token：{cost.input_tokens}</p>
              <p>输出 token：{cost.output_tokens}</p>
              <p>总 token：{cost.total_tokens}</p>
              <p>费用：{cost.total_cost}</p>
            </div>
          </section>
        ) : null}

        {citations.length > 0 ? (
          <section>
            <div className="mb-2 text-xs font-medium uppercase text-sky-300">
              引用
            </div>
            <div className="space-y-2">
              {citations.map((citation) => (
                <a
                  key={`${citation.number}-${citation.url}`}
                  href={citation.url}
                  target="_blank"
                  rel="noreferrer"
                  className="block rounded-lg border border-white/5 bg-zinc-900/70 px-3 py-2 hover:bg-zinc-800"
                >
                  <span className="block text-sm text-sky-300">
                    {citation.id} {citation.title}
                  </span>
                  <span className="mt-1 block truncate text-xs text-zinc-500">
                    {citation.url}
                  </span>
                </a>
              ))}
            </div>
          </section>
        ) : null}

        {traces.length > 0 ? (
          <section>
            <div className="mb-2 text-xs font-medium uppercase text-zinc-500">
              最近 Trace
            </div>
            <div className="space-y-2">
              {traces.slice(-6).map((trace) => (
                <div
                  key={trace.trace_id || trace.timestamp}
                  className="rounded-lg border border-white/5 bg-zinc-900/70 px-3 py-2"
                >
                  <p className="text-xs text-zinc-500">
                    {trace.timestamp || "无时间"}
                  </p>
                  <p className="mt-1 text-sm text-zinc-200">
                    {trace.user_message || "无消息"}
                  </p>
                  <p className="mt-1 text-xs text-zinc-500">
                    stop={trace.stop_reason || "-"} · tools=
                    {trace.selected_tools?.join(", ") || "-"}
                  </p>
                </div>
              ))}
            </div>
          </section>
        ) : null}

        <section>
          <div className="mb-2 text-xs font-medium uppercase text-zinc-500">
            工具调用
          </div>
          {toolCalls.length === 0 ? (
            <p className="rounded-xl border border-dashed border-white/10 p-4 text-center text-xs text-zinc-600">
              暂无工具调用
            </p>
          ) : (
            <div className="space-y-2">
              {toolCalls.map((tool) => (
                <ToolCallCard key={tool.id} tool={tool} />
              ))}
            </div>
          )}
        </section>
      </div>
      <CostWidget variant="docked" />
    </aside>
  );
}
