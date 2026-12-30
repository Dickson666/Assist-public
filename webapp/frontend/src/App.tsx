import { useEffect, useRef, useState } from "react";
import { PanelRightClose, PanelRightOpen } from "lucide-react";
import { Composer } from "./components/Composer";
import { ConversationList } from "./components/ConversationList";
import { InspectorPanel } from "./components/InspectorPanel";
import { MessageList } from "./components/MessageList";
import { ModelPicker } from "./components/ModelPicker";
import { AdminPanel } from "./components/AdminPanel";
import { CostWidget } from "./components/CostWidget";
import { useChat } from "./hooks/useChat";
import type { Conversation, CostSummary, PendingAction, TraceItem } from "./types";
import { API_BASE, fetchModes, type ModeInfo } from "./api";

function newId() {
  return crypto.randomUUID();
}

export default function App() {
  const [activeId, setActiveId] = useState<string>("");
  const [conversations, setConversations] = useState<Conversation[]>([]);
  const [pending, setPending] = useState<PendingAction[]>([]);
  const [cost, setCost] = useState<CostSummary | null>(null);
  const [traces, setTraces] = useState<TraceItem[]>([]);
  const [showAdmin, setShowAdmin] = useState(false);
  // 右侧检查器可折叠（2026-11 UI 重构）：信息密集但用户应当能收起看全宽对话。
  const [showInspector, setShowInspector] = useState(true);
  // agent 模式（M3）：清单来自 /api/modes，选择随每条消息发给后端。
  const [modes, setModes] = useState<ModeInfo[]>([]);
  const [mode, setMode] = useState("");
  const lastPlayedRef = useRef<string | null>(null);
  const { messages, status, connected, toolCalls, progress, citations, runState, send, stop, regenerate, appendAssistant, replaceMessages } =
    useChat(activeId);

  const loadConversations = async (selectFirst = false) => {
    try {
      const response = await fetch(`${API_BASE}/api/conversations`);
      const data = (await response.json()) as { conversations: Conversation[] };
      setConversations(data.conversations ?? []);
      if (selectFirst && data.conversations.length > 0) {
        setActiveId(data.conversations[0].id);
      }
    } catch {
      setConversations([]);
    }
  };

  useEffect(() => {
    loadConversations(true);
  }, []);

  // 模式清单只在挂载时拉一次：模式集合是启动期固定的（改配置要重启后端）。
  // 拉取失败时保持空清单——Composer 不渲染选择器，聊天照常可用。
  useEffect(() => {
    fetchModes()
      .then((data) => {
        const items = data.modes ?? [];
        setModes(items);
        setMode((current) => current || data.default || items[0]?.name || "");
      })
      .catch(() => setModes([]));
  }, []);

  useEffect(() => {
    if (!activeId) {
      replaceMessages([]);
      return;
    }
    fetch(`${API_BASE}/api/conversations/${activeId}`)
      .then((response) => response.json())
      .then((data: { messages: Array<{ role: string; content: string }> }) => {
        replaceMessages(
          (data.messages ?? []).map((message) => ({
            id: crypto.randomUUID(),
            role: message.role === "assistant" ? "assistant" : "user",
            content: message.content,
          }))
        );
      })
      .catch(() => replaceMessages([]));
  }, [activeId, replaceMessages]);

  const refreshPending = async () => {
    try {
      const response = await fetch(`${API_BASE}/api/pending`);
      const data = (await response.json()) as { pending: PendingAction[] };
      setPending(data.pending ?? []);
    } catch {
      setPending([]);
    }
  };

  const refreshMetrics = async () => {
    try {
      const [costResponse, traceResponse] = await Promise.all([
        fetch(`${API_BASE}/api/cost/summary`),
        fetch(`${API_BASE}/api/traces`),
      ]);
      const costData = (await costResponse.json()) as CostSummary;
      const traceData = (await traceResponse.json()) as { traces: TraceItem[] };
      setCost(costData);
      setTraces(traceData.traces ?? []);
    } catch {
      setCost(null);
      setTraces([]);
    }
  };

  // 事件驱动刷新（2026-11 UI 重构）：旧实现依赖 [messages]——流式期间每条
  // delta 都触发三组 REST 请求（API 轰炸）。改为只在运行状态跃迁时刷新一次。
  useEffect(() => {
    refreshPending();
    refreshMetrics();
    loadConversations(false);
  }, [runState]);

  // voice 模式 TTS 预热与播报
  useEffect(() => {
    if (mode === "voice") {
      fetch(`${API_BASE}/api/tts/start`, { method: "POST" }).catch(() => {});
    }
    return () => {
      if (mode === "voice") {
        // 模式切换离开时不强制停止，保持常驻；如需停止可调用 /api/tts/stop
      }
    };
  }, [mode]);

  useEffect(() => {
    if (mode === "voice" && runState === "done") {
      const lastAssistant = [...messages].reverse().find(m => m.role === "assistant");
      if (lastAssistant && lastAssistant.content.trim()) {
        const key = `${lastAssistant.id}-${lastAssistant.content.length}`;
        if (lastPlayedRef.current === key) return;
        lastPlayedRef.current = key;
        fetch(`${API_BASE}/api/tts/speak`, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ text: lastAssistant.content }),
        })
          .then(r => r.ok ? r.json() : null)
          .then(data => {
            if (data?.audio_url) {
              const audio = new Audio(`${API_BASE}${data.audio_url}`);
              audio.play().catch(() => {});
            }
          })
          .catch(() => {});
      }
    }
  }, [runState, mode, messages]);

  const handleNew = async () => {
    try {
      const response = await fetch(`${API_BASE}/api/conversations`, {
        method: "POST",
      });
      const conversation = (await response.json()) as Conversation;
      setActiveId(conversation.id);
      setConversations((current) => [conversation, ...current]);
    } catch {
      const id = newId();
      setActiveId(id);
      setConversations((current) => [
        {
          id,
          title: "新会话",
          created_at: new Date().toISOString(),
          updated_at: new Date().toISOString(),
          message_count: 0,
        },
        ...current,
      ]);
    }
  };

  const handleConfirm = async (actionId: string) => {
    try {
      const response = await fetch(
        `${API_BASE}/api/pending/${actionId}/confirm`,
        { method: "POST" }
      );
      const data = (await response.json()) as {
        final_response?: string;
        stop_reason?: string;
        selected_tools?: string[];
        tool_calls?: unknown[];
      };
      if (data.final_response) {
        const metaParts = [
          data.stop_reason ? `stop=${data.stop_reason}` : "",
          data.selected_tools?.length
            ? `tools=${data.selected_tools.join(", ")}`
            : "",
          data.tool_calls?.length ? `calls=${data.tool_calls.length}` : "",
        ].filter(Boolean);
        appendAssistant(data.final_response, metaParts.join(" · "));
      }
    } finally {
      refreshPending();
    }
  };

  const handleReject = async (actionId: string) => {
    try {
      await fetch(`${API_BASE}/api/pending/${actionId}/reject`, {
        method: "POST",
      });
      appendAssistant("已拒绝该操作。");
    } finally {
      refreshPending();
    }
  };

  const handleRename = async (conversationId: string, title: string) => {
    try {
      const response = await fetch(
        `${API_BASE}/api/conversations/${conversationId}`,
        {
          method: "PATCH",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ title }),
        }
      );
      const updated = (await response.json()) as Conversation;
      setConversations((current) =>
        current.map((conversation) =>
          conversation.id === conversationId ? updated : conversation
        )
      );
    } catch {
      // 保留本地状态，等待下一次刷新。
    }
  };

  const handleDelete = async (conversationId: string) => {
    try {
      await fetch(`${API_BASE}/api/conversations/${conversationId}`, {
        method: "DELETE",
      });
    } finally {
      setConversations((current) => {
        const remaining = current.filter(
          (conversation) => conversation.id !== conversationId
        );
        if (conversationId === activeId) {
          const next = remaining[0];
          if (next) setActiveId(next.id);
          else setActiveId("");
        }
        return remaining;
      });
    }
  };

  const canRegenerate = messages.some((message) => message.role === "user");

  if (showAdmin) {
    return <AdminPanel onClose={() => setShowAdmin(false)} />;
  }

  return (
    <div className="flex h-screen bg-zinc-950 text-white">
      <ConversationList
        conversations={conversations}
        activeId={activeId}
        onSelect={setActiveId}
        onNew={handleNew}
        onRename={handleRename}
        onDelete={handleDelete}
      />
      <main className="flex min-w-0 flex-1 flex-col">
        <div className="flex items-center justify-between border-b border-white/10 px-6 py-3">
          <span className="text-sm text-zinc-300">
            {connected ? "已连接 Agent 服务" : "未连接"}
          </span>
          <div className="flex items-center gap-3">
            <ModelPicker />
            <button
              onClick={() => setShowAdmin(true)}
              className="rounded-lg border border-white/10 px-3 py-1.5 text-xs text-zinc-300 transition hover:bg-white/5 hover:text-white"
            >
              管理后台
            </button>
            <button
              onClick={() => setShowInspector((value) => !value)}
              className="rounded-lg p-1.5 text-zinc-400 transition hover:bg-white/5 hover:text-white"
              title={showInspector ? "收起检查器" : "展开检查器"}
            >
              {showInspector ? (
                <PanelRightClose size={16} />
              ) : (
                <PanelRightOpen size={16} />
              )}
            </button>
          </div>
        </div>
        <MessageList messages={messages} />
        <Composer
          status={status}
          disabled={!connected}
          runState={runState}
          canRegenerate={canRegenerate}
          modes={modes}
          mode={mode}
          onModeChange={setMode}
          onSend={send}
          onStop={stop}
          onRegenerate={regenerate}
        />
      </main>
      {showInspector ? (
        <InspectorPanel
          toolCalls={toolCalls}
          progress={progress}
          pending={pending}
          cost={cost}
          traces={traces}
          citations={citations}
          runState={runState}
          onConfirm={handleConfirm}
          onReject={handleReject}
        />
      ) : null}
    </div>
  );
}
