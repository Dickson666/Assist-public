export const API_BASE =
  (import.meta.env.VITE_API_URL as string | undefined) ??
  "http://127.0.0.1:8877";

/** agent 模式条目（GET /api/modes，见后端 `docs/config-reference.md` 的 agent_modes 段）。 */
export type ModeInfo = {
  name: string;
  tool_count: number;
};

export type ModeList = {
  default?: string;
  modes: ModeInfo[];
};

/**
 * 拉取 agent 模式清单（名称 + 可见工具数）。
 *
 * 模式是**每会话**设置项：选择结果随每条 user_message 控制帧一起发给后端，
 * 因此前端始终显式指定，不依赖后端的会话记忆。
 */
export async function fetchModes(): Promise<ModeList> {
  const response = await fetch(`${API_BASE}/api/modes`);
  if (!response.ok) {
    throw new Error("模式列表获取失败。");
  }
  return (await response.json()) as ModeList;
}

/** 一个可切换的主模型条目（config.json 的 `models.catalog`）。 */
export type ModelOption = {
  id: string;
  label: string;
  provider: string;
  model: string;
  description: string;
};

/** GET /api/models 的快照：当前选择 + 目录默认项 + 全部候选项。 */
export type ModelsSnapshot = {
  current: string;
  default: string;
  options: ModelOption[];
  /** 当前合并进来的「查询发现」条目数（config 手写条目之外的那些）。 */
  discovered_count?: number;
  /** 默认刷新目标（目录里出现过的供应商）。 */
  refresh_providers?: string[];
};

/**
 * 拉取模型目录与当前选择（顶栏选择器用）。
 *
 * 与模式不同，模型是**全局**设置：切换经 POST /api/models/select 落服务端
 * （下次重启仍记得），不随消息发送。utility / vision 等后台模型不随切换。
 */
export async function fetchModels(): Promise<ModelsSnapshot> {
  const response = await fetch(`${API_BASE}/api/models`);
  if (!response.ok) {
    throw new Error("模型列表获取失败。");
  }
  return (await response.json()) as ModelsSnapshot;
}

/** 切换主模型；失败时把后端的可行动消息（含可选 id）抛出给调用方展示。 */
export async function selectModel(modelId: string): Promise<ModelsSnapshot> {
  const response = await fetch(`${API_BASE}/api/models/select`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ model_id: modelId }),
  });
  if (!response.ok) {
    let detail = `切换失败（HTTP ${response.status}）。`;
    try {
      const data = (await response.json()) as { detail?: string };
      if (data.detail) detail = data.detail;
    } catch {
      // 保留兜底文案：后端没给 detail 时不覆盖默认消息。
    }
    throw new Error(detail);
  }
  return (await response.json()) as ModelsSnapshot;
}

/** 一个供应商的刷新报告：成功给数量与增减，失败给原因与保留数。 */
export type ModelRefreshReport = {
  ok: boolean;
  count?: number;
  added?: number;
  removed?: number;
  error?: string;
  kept?: number;
};

/** POST /api/models/refresh 的返回：新快照 + 逐供应商报告。 */
export type ModelsRefreshResult = {
  snapshot: ModelsSnapshot;
  refresh: Record<string, ModelRefreshReport>;
};

/**
 * 刷新模型目录：查询供应商 API（OpenAI 兼容 /models）并合并进下拉列表。
 *
 * `providers` 不传 = 查询目录里出现过的供应商。供应商的模型集会变，
 * config 里的手写目录会过期，这个调用就是更新通道。
 */
export async function refreshModels(
  providers?: string[]
): Promise<ModelsRefreshResult> {
  const response = await fetch(`${API_BASE}/api/models/refresh`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ providers: providers ?? null }),
  });
  if (!response.ok) {
    let detail = `刷新失败（HTTP ${response.status}）。`;
    try {
      const data = (await response.json()) as { detail?: string };
      if (data.detail) detail = data.detail;
    } catch {
      // 保留兜底文案。
    }
    throw new Error(detail);
  }
  return (await response.json()) as ModelsRefreshResult;
}
