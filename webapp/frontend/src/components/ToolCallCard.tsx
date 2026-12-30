import { AlertTriangle, CheckCircle2, ChevronDown, CircleX, Loader2 } from "lucide-react";
import { useState } from "react";
import type { ToolCallState } from "../types";
import { API_BASE } from "../api";

type Props = {
  tool: ToolCallState;
};

/** 展示口径的成败（与协议字段 success 不是一回事）。
 *
 *  - `error`：工具自身抛异常（success=false，exit_code 通常没有）；
 *  - `failed`：工具跑完了但退出码非 0（命令类工具约定 success 仍为 true，
 *    失败信息在 exit_code 与 stderr 里——`agent_tools/command_tools.py`）；
 *  - `success`：退出码 0 或不适用退出码的成功工具。
 *
 * UI 的“成功/失败不同效果”一律按这个推导值渲染，**不看 success**。
 */
type Outcome = "running" | "success" | "error" | "failed";

function outcomeOf(tool: ToolCallState): Outcome {
  if (tool.status === "running") return "running";
  if (tool.status === "error") return "error";
  if (tool.exit_code != null && tool.exit_code !== 0) return "failed";
  return "success";
}

const OUTCOME_META: Record<
  Outcome,
  { label: string; icon: typeof CheckCircle2; tone: string; pill: string }
> = {
  running: {
    label: "运行中",
    icon: Loader2,
    tone: "border-white/10",
    pill: "bg-white/5 text-zinc-400",
  },
  success: {
    label: "成功",
    icon: CheckCircle2,
    tone: "border-emerald-500/30",
    pill: "bg-emerald-500/15 text-emerald-300",
  },
  // 异常：边框与徽标都用红，和 failed（退出码非 0）同色不同标。
  error: {
    label: "错误",
    icon: CircleX,
    tone: "border-red-500/40",
    pill: "bg-red-500/15 text-red-300",
  },
  failed: {
    label: "exit 非 0",
    icon: AlertTriangle,
    tone: "border-red-500/40",
    pill: "bg-red-500/15 text-red-300",
  },
};

export function ToolCallCard({ tool }: Props) {
  // 默认折叠成一行（图标 + 工具名 + 成败徽标）：完整输出点开才看——
  // 否则多步工具调用会把面板刷成输出墙。
  const [open, setOpen] = useState(false);
  const outcome = outcomeOf(tool);
  const meta = OUTCOME_META[outcome];
  const StatusIcon = meta.icon;
  const exitCodeLabel =
    tool.exit_code == null
      ? null
      : tool.exit_code === 0
        ? "exit 0"
        : `exit ${tool.exit_code}`;
  const hasInput = Object.keys(tool.arguments ?? {}).length > 0;
  const imagePath =
    tool.tool_name === "image_view" &&
    typeof tool.arguments.path === "string" &&
    tool.arguments.path.startsWith("data/uploads/")
      ? tool.arguments.path
      : null;

  return (
    <div
      className={`rounded-xl border bg-zinc-900/80 transition-colors ${meta.tone}`}
    >
      {/* 默认折叠（见 useState 注释）：只剩工具名 + 状态。想看参数/输出再点开。 */}
      <button
        className="flex w-full items-center gap-3 px-3 py-3 text-left"
        onClick={() => setOpen((value) => !value)}
      >
        {outcome === "running" ? (
          <Loader2 size={16} className="animate-spin text-blue-400" />
        ) : (
          <StatusIcon
            size={16}
            className={outcome === "success" ? "text-emerald-400" : "text-red-400"}
          />
        )}
        <span className="min-w-0 flex-1 truncate text-sm text-zinc-100">
          {tool.tool_name}
        </span>
        {exitCodeLabel ? (
          <span
            className={`rounded px-1.5 py-0.5 font-mono text-[11px] ${meta.pill}`}
            title={
              tool.exit_code === 0
                ? "进程退出码 0：命令成功"
                : "进程退出码非 0：命令跑挂（失败信息见输出/错误）"
            }
          >
            {exitCodeLabel}
          </span>
        ) : null}
        <span className={`rounded px-1.5 py-0.5 text-xs ${meta.pill}`}>
          {meta.label}
        </span>
        <ChevronDown
          size={15}
          className={`text-zinc-500 transition ${open ? "rotate-180" : ""}`}
        />
      </button>

      {open ? (
        <div className="space-y-3 border-t border-white/10 px-3 py-3">
          {/* 输入：模型实际下发的参数原文 */}
          <div>
            <p className="mb-1 text-xs text-zinc-500">输入</p>
            {hasInput ? (
              <pre className="max-h-56 overflow-auto rounded-lg bg-black/30 p-2 font-mono text-xs text-zinc-300">
                {JSON.stringify(tool.arguments, null, 2)}
              </pre>
            ) : (
              <p className="rounded-lg bg-black/20 p-2 text-xs text-zinc-600">
                （无参数）
              </p>
            )}
          </div>

          {/* 图片：image_view 的输入图直接渲染，比看 path 直观 */}
          {imagePath ? (
            <div>
              <p className="mb-1 text-xs text-zinc-500">图片</p>
              <img
                src={`${API_BASE}/api/uploads/${encodeURIComponent(
                  imagePath.split("/").pop() ?? "",
                )}`}
                alt="image_view 输入图片"
                className="max-h-56 rounded-lg object-contain"
              />
            </div>
          ) : null}

          {/* 输出：工具返回的完整原文（未经上下文预算截断） */}
          <div>
            <p className="mb-1 text-xs text-zinc-500">输出</p>
            {tool.content ? (
              <pre className="max-h-72 overflow-auto whitespace-pre-wrap break-words rounded-lg bg-black/30 p-2 text-xs text-zinc-300">
                {tool.content}
              </pre>
            ) : (
              <p className="rounded-lg bg-black/20 p-2 text-xs text-zinc-600">
                （无输出）
              </p>
            )}
          </div>

          {/* 错误：工具自身抛的异常（与“命令跑挂”分开呈现） */}
          {tool.error ? (
            <div>
              <p className="mb-1 text-xs text-red-400">错误</p>
              <pre className="max-h-56 overflow-auto whitespace-pre-wrap break-words rounded-lg bg-red-950/40 p-2 text-xs text-red-200">
                {tool.error}
              </pre>
            </div>
          ) : null}

          {/* 元信息：退出码 / 字符数 / 截断说明 */}
          <div className="flex flex-wrap items-center gap-x-3 gap-y-1 text-[11px] text-zinc-600">
            {tool.exit_code != null ? (
              <span
                className={
                  tool.exit_code === 0 ? "text-emerald-500/80" : "text-red-400/80"
                }
              >
                退出码 {tool.exit_code}
              </span>
            ) : null}
            {tool.content_chars != null ? (
              <span>{tool.content_chars} 字符</span>
            ) : null}
            {tool.truncated ? (
              <span title="喂给模型的那份被 max_tool_result_chars 截断；此处为完整原文">
                模型侧已截断
              </span>
            ) : null}
          </div>
        </div>
      ) : null}
    </div>
  );
}
