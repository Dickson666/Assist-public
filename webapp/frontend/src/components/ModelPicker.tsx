import { useEffect, useState } from "react";
import { Cpu, RefreshCw } from "lucide-react";
import {
  fetchModels,
  refreshModels,
  selectModel,
  type ModelOption,
  type ModelRefreshReport,
  type ModelsRefreshResult,
  type ModelsSnapshot,
} from "../api";

/**
 * 顶栏的模型 / 供应商切换器 + 「刷新模型列表」。
 *
 * 语义（与模式下拉的区别，写在这里避免误用）：
 * - **模型是全局设置**：切换 POST 到后端并持久化（重启仍记得），对后续所有
 *   轮次生效；不像模式那样随每条消息发送；
 * - 进行中的轮次不受影响（后端只替换下一次 turn 才读的客户端）；
 * - 只有一条候选项时（没配 models 目录的隐式条目）退化成纯文本展示——
 *   不给"只有一个选项"的下拉框；
 * - 目录为空（后端不可达 / 没返回）时整个组件不渲染，聊天照常可用；
 * - **刷新**：供应商的模型集会变（新上架 / 下架），config 里的手写目录会过期，
 *   因此提供查询通道——查到的模型合并进下拉（按 provider 去重），某个供应商
 *   失败只让那一路失败、不擦掉上次查到的列表。
 */
export function ModelPicker() {
  const [models, setModels] = useState<ModelOption[]>([]);
  const [current, setCurrent] = useState("");
  const [discoveredCount, setDiscoveredCount] = useState(0);
  const [saving, setSaving] = useState(false);
  const [refreshing, setRefreshing] = useState(false);
  const [error, setError] = useState("");
  const [refreshNote, setRefreshNote] = useState("");

  useEffect(() => {
    fetchModels()
      .then((data: ModelsSnapshot) => {
        setModels(data.options ?? []);
        setCurrent(data.current);
        setDiscoveredCount(data.discovered_count ?? 0);
      })
      .catch(() => setModels([]));
  }, []);

  if (models.length === 0) return null;

  const applySnapshot = (snapshot: ModelsSnapshot) => {
    setModels(snapshot.options ?? []);
    setCurrent(snapshot.current);
    setDiscoveredCount(snapshot.discovered_count ?? 0);
  };

  const change = async (modelId: string) => {
    setSaving(true);
    setError("");
    try {
      applySnapshot(await selectModel(modelId));
    } catch (selectError) {
      setError(
        selectError instanceof Error ? selectError.message : "切换失败。"
      );
    } finally {
      setSaving(false);
    }
  };

  const refresh = async () => {
    setRefreshing(true);
    setError("");
    try {
      const result: ModelsRefreshResult = await refreshModels();
      applySnapshot(result.snapshot);
      setRefreshNote(formatReport(result.refresh));
    } catch (refreshError) {
      setError(
        refreshError instanceof Error ? refreshError.message : "刷新失败。"
      );
    } finally {
      setRefreshing(false);
    }
  };

  const refreshButton = (
    <button
      onClick={refresh}
      disabled={refreshing || saving}
      title="刷新模型列表：查询供应商 API（DeepSeek / NVIDIA 等）并合并进下拉"
      className="rounded-lg p-1 text-zinc-500 transition hover:bg-white/5 hover:text-zinc-300 disabled:opacity-50"
    >
      <RefreshCw size={13} className={refreshing ? "animate-spin" : ""} />
    </button>
  );

  if (models.length === 1) {
    return (
      <span className="flex items-center gap-1.5 text-xs text-zinc-500">
        <Cpu size={13} />
        <span title={singleOptionTitle(models[0])}>{models[0].label}</span>
        {refreshButton}
        {error ? <span className="text-red-400">{error}</span> : null}
        {refreshNote ? <span>{refreshNote}</span> : null}
      </span>
    );
  }

  return (
    <label
      className="flex items-center gap-1.5 text-xs text-zinc-500"
      title={`主模型（对话与工具决策）：切换对后续轮次生效，utility / vision 不随切换${
        discoveredCount > 0 ? `；含 ${discoveredCount} 个查询发现的模型` : ""
      }`}
    >
      <Cpu size={13} />
      模型
      <select
        value={current}
        disabled={saving || refreshing}
        onChange={(event) => change(event.target.value)}
        className="rounded-lg border border-white/10 bg-zinc-900 px-2 py-1 text-xs text-zinc-200 outline-none focus:border-blue-500/60 disabled:opacity-50"
      >
        {models.map((item) => (
          <option key={item.id} value={item.id}>
            {item.label}
          </option>
        ))}
      </select>
      {refreshButton}
      {error ? <span className="text-red-400">{error}</span> : null}
      {refreshNote ? <span>{refreshNote}</span> : null}
    </label>
  );
}

function singleOptionTitle(option: ModelOption): string {
  return option.description || "未配置 models 目录（config.json），当前使用配置默认模型";
}

/** 逐供应商刷新报告 → 一行紧凑文案（成功给数量与增减，失败给原因）。 */
function formatReport(refresh: Record<string, ModelRefreshReport>): string {
  const parts: string[] = [];
  for (const [provider, report] of Object.entries(refresh)) {
    if (report.ok) {
      const added = report.added ? ` (+${report.added})` : "";
      const removed = report.removed ? ` (−${report.removed})` : "";
      parts.push(`${provider} ${report.count ?? 0}${added}${removed}`);
    } else {
      parts.push(`${provider} 失败：${report.error ?? "未知原因"}`);
    }
  }
  return parts.join(" · ");
}
