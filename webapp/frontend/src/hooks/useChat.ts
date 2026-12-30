import { useCallback, useEffect, useRef, useState } from "react";
import type {
  ChatAttachment,
  ChatMessage,
  Citation,
  ProgressItem,
  ServerEvent,
  ToolCallState,
} from "../types";

const WS_BASE =
  (import.meta.env.VITE_WS_URL as string | undefined) ??
  "ws://127.0.0.1:8877/ws/chat";

function makeId() {
  return crypto.randomUUID();
}

export function useChat(conversationId: string) {
  const [messages, setMessages] = useState<ChatMessage[]>([]);
  const [status, setStatus] = useState("就绪");
  const [connected, setConnected] = useState(false);
  const [toolCalls, setToolCalls] = useState<ToolCallState[]>([]);
  const [progress, setProgress] = useState<ProgressItem[]>([]);
  const [citations, setCitations] = useState<Citation[]>([]);
  const [runState, setRunState] = useState<"idle" | "running" | "done" | "error">("idle");
  const socketRef = useRef<WebSocket | null>(null);
  const lastUserMessageRef = useRef("");
  // ---- 流式气泡状态（P2）----
  // streamingId：当前流式气泡的消息 id（null = 无进行中的流式回复）。
  // pendingText：尚未刷入 React state 的增量缓冲——每条 WS 消息是独立宏任务，
  // 逐 token setState 会让 react-markdown 每秒重解析整条消息几十次；先攒在
  // ref 里、按 80ms 合并刷一次，渲染次数降两个数量级且肉眼无感知差异。
  // pendingReasoning（P3）：思考流走同一份定时器，不另开节流线（两条线会互相抖动）。
  const streamingIdRef = useRef<string | null>(null);
  const pendingTextRef = useRef("");
  const pendingReasoningRef = useRef("");
  const flushTimerRef = useRef<ReturnType<typeof setTimeout> | null>(null);
  const toolMessageMapRef = useRef<Map<string, string>>(new Map());

  const clearFlushTimer = () => {
    if (flushTimerRef.current != null) {
      clearTimeout(flushTimerRef.current);
      flushTimerRef.current = null;
    }
  };

  const discardStreamingBubble = () => {
    // 保留已流出的思考/内容作为本步记录，不再与正文一起丢弃。
    // reset / stopped / error / 新一轮发送时调用：先把待刷增量刷出，
    // 再把当前气泡标记为非流式，清空缓冲准备下一段增量。
    clearFlushTimer();
    // 把未刷出的增量先刷一次，确保思考/内容落到消息里
    const text = pendingTextRef.current;
    const reasoning = pendingReasoningRef.current;
    pendingTextRef.current = "";
    pendingReasoningRef.current = "";
    const id = streamingIdRef.current;
    streamingIdRef.current = null;
    if (id != null) {
      setMessages((current) => current.map((m) =>
        m.id === id
          ? {
              ...m,
              content: m.content + (text || ""),
              reasoning: reasoning ? (m.reasoning ?? "") + reasoning : m.reasoning,
              streaming: false,
            }
          : m
      ));
    }
  };

  const flushPendingDeltas = () => {
    flushTimerRef.current = null;
    const text = pendingTextRef.current;
    const reasoning = pendingReasoningRef.current;
    if (!text && !reasoning) return;
    pendingTextRef.current = "";
    pendingReasoningRef.current = "";
    if (streamingIdRef.current == null) {
      // 首条增量：新建流式气泡（id 在 updater 外生成，避免 StrictMode 下
      // updater 双调用产生两个 id）。推理模式下思考先到、正文为空，因此
      // 建泡条件放宽为"任一份有内容"。
      const id = makeId();
      streamingIdRef.current = id;
      setMessages((current) => [
        ...current,
        {
          id,
          role: "assistant",
          content: text,
          reasoning: reasoning || undefined,
          streaming: true,
        },
      ]);
      return;
    }
    const id = streamingIdRef.current;
    setMessages((current) =>
      current.map((m) =>
        m.id === id
          ? {
              ...m,
              content: m.content + text,
              reasoning: reasoning ? (m.reasoning ?? "") + reasoning : m.reasoning,
            }
          : m
      )
    );
  };

  const scheduleFlush = () => {
    if (flushTimerRef.current == null) {
      flushTimerRef.current = setTimeout(flushPendingDeltas, 80);
    }
  };

  useEffect(() => {
    socketRef.current?.close();
    socketRef.current = null;
    setMessages([]);
    setToolCalls([]);
    setProgress([]);
    setCitations([]);
    setConnected(false);
    setStatus("就绪");
    setRunState("idle");
    lastUserMessageRef.current = "";
    // 会话切换：丢弃流式现场（半截气泡随 setMessages([]) 一并清空）。
    clearFlushTimer();
    pendingTextRef.current = "";
    pendingReasoningRef.current = "";
    streamingIdRef.current = null;
    return () => {
      // 卸载时清定时器，避免对已卸载组件 setState。
      clearFlushTimer();
    };
  }, [conversationId]);

  const connect = useCallback(() => {
    if (!conversationId) {
      return null as unknown as WebSocket;
    }
    if (socketRef.current?.readyState === WebSocket.OPEN) {
      return socketRef.current;
    }

    const socket = new WebSocket(`${WS_BASE}/${conversationId}`);
    socketRef.current = socket;
    setConnected(false);

    socket.onopen = () => {
      setConnected(true);
      setStatus("已连接");
    };

    socket.onmessage = (event) => {
      const data = JSON.parse(event.data) as ServerEvent;
      handleEvent(data);
    };

    socket.onclose = () => {
      setConnected(false);
      setStatus("连接已关闭");
      // 已被新连接取代的旧 socket 关闭时不要动现场（否则会误清新一轮的气泡状态）。
      if (socketRef.current !== socket) return;
      // 连接断了就不会再来 done / error：把流式气泡标记为非进行中，免得思考块
      // 永远停在"思考中…"。半截文本保留，用户能看见收到哪儿了。
      clearFlushTimer();
      pendingTextRef.current = "";
      pendingReasoningRef.current = "";
      const id = streamingIdRef.current;
      streamingIdRef.current = null;
      if (id != null) {
        setMessages((current) =>
          current.map((m) => (m.id === id ? { ...m, streaming: false } : m))
        );
      }
    };

    socket.onerror = () => {
      setStatus("连接失败");
    };

    return socket;
  }, [conversationId]);

  useEffect(() => {
    const socket = connect();
    return () => {
      socket?.close();
    };
  }, [connect]);

  const handleEvent = (event: ServerEvent) => {
    if (event.type === "session_ready") {
      setStatus("会话已就绪");
      return;
    }

    if (event.type === "progress") {
      setProgress((current) => [
        ...current,
        {
          id: makeId(),
          stage: event.payload.stage,
          message: event.payload.message,
        },
      ]);
      setStatus(event.payload.message);
      return;
    }

    if (event.type === "tool_call_start") {
      const id = makeId();
      setToolCalls((current) => [
        ...current,
        {
          id,
          tool_name: event.payload.tool_name,
          arguments: event.payload.arguments ?? {},
          intent: event.payload.intent,
          status: "running",
        },
      ]);
      setStatus(`正在执行工具：${event.payload.tool_name}`);
      // 消息流内联完整轨迹（用户要求）：工具调用不再是 🛠️ 文本转储，
      // 而是结构化的 kind="tool" 步骤消息——渲染为内联工具卡（默认折叠一行）。
      const toolMsgId = makeId();
      const toolCallId = event.payload.tool_call_id || event.payload.tool_name;
      toolMessageMapRef.current.set(toolCallId, toolMsgId);
      setMessages((current) => [
        ...current,
        {
          id: toolMsgId,
          role: "assistant",
          kind: "tool",
          content: "",
          tool: {
            id: toolMsgId,
            tool_name: event.payload.tool_name,
            arguments: event.payload.arguments ?? {},
            intent: event.payload.intent,
            status: "running",
          },
        },
      ]);
      return;
    }

    if (event.type === "tool_call_end") {
      const exitCode =
        typeof event.payload.exit_code === "number"
          ? event.payload.exit_code
          : null;
      setToolCalls((current) =>
        current.map((tool) =>
          tool.tool_name === event.payload.tool_name &&
          tool.status === "running"
            ? {
                ...tool,
                status: event.payload.success ? "success" : "error",
                content: event.payload.content,
                error: event.payload.error,
                exit_code: exitCode,
                content_chars: event.payload.content_chars,
                truncated: event.payload.truncated,
              }
            : tool
        )
      );
      // 状态行也反映真实成败：有退出码时以它为准（命令跑挂但工具没抛异常
      // 的情况 success 仍为 true，不能显示成"完成"）。
      const failed = exitCode != null && exitCode !== 0;
      setStatus(
        `工具执行${event.payload.success && !failed ? "完成" : "失败"}：${event.payload.tool_name}`
      );
      // 把结构化结果并回消息流里的那条工具步骤消息（不再拼原始文本转储）。
      const toolCallId = event.payload.tool_call_id || event.payload.tool_name;
      const msgId = toolMessageMapRef.current.get(toolCallId);
      const toolUpdate = {
        status: (event.payload.success ? "success" : "error") as
          | "success"
          | "error",
        content: event.payload.content,
        error: event.payload.error,
        exit_code: exitCode,
        content_chars: event.payload.content_chars,
        truncated: event.payload.truncated,
      };
      if (msgId) {
        setMessages((current) =>
          current.map((m) =>
            m.id === msgId && m.tool
              ? { ...m, tool: { ...m.tool, ...toolUpdate } }
              : m
          )
        );
        toolMessageMapRef.current.delete(toolCallId);
      } else {
        // 兜底：未找到对应步骤条目时仍补一条（例如前端中途接入）。
        setMessages((current) => [
          ...current,
          {
            id: makeId(),
            role: "assistant",
            kind: "tool",
            content: "",
            tool: {
              id: makeId(),
              tool_name: event.payload.tool_name,
              arguments: {},
              ...toolUpdate,
            },
          },
        ]);
      }
      return;
    }

    if (event.type === "assistant_delta") {
      const { text, kind, reset } = event.payload;
      if (reset) {
        // 决策回撤（P2 契约）：本轮已流出的文本不是终答（工具轮 / mixed /
        // invalid），撤掉半截气泡并清缓冲（含思考流），后续增量重新起泡。
        discardStreamingBubble();
        return;
      }
      if (!text) return;
      if (kind === "content") {
        pendingTextRef.current += text;
        scheduleFlush();
        return;
      }
      if (kind === "reasoning") {
        // 思考流（P3）：单独累积、单独成块，绝不混进 content——P2 的不变量
        // "气泡里的增量文本只可能是终答"因此仍然成立。
        pendingReasoningRef.current += text;
        scheduleFlush();
        return;
      }
      // finished / tool_call 等：协议前向兼容，前端忽略。
      return;
    }

    if (event.type === "error") {
      discardStreamingBubble();
      setStatus(event.payload.message);
      setRunState("error");
      setMessages((current) => [
        ...current,
        {
          id: makeId(),
          role: "assistant",
          content: event.payload.message,
        },
      ]);
      return;
    }

    if (event.type === "stopped") {
      // 取消轮不留痕：撤掉半截气泡，只留"（已停止生成）"一条。
      discardStreamingBubble();
      setStatus(event.payload.message);
      setRunState("idle");
      setMessages((current) => [
        ...current,
        {
          id: makeId(),
          role: "assistant",
          content: "（已停止生成）",
        },
      ]);
      return;
    }

    if (event.type === "done") {
      const payload = event.payload;
      // 流式收尾：done 的 final_response 是后置处理后的**权威值**，未刷出的
      // 缓冲与定时器先清掉（否则它们会在 done 之后又追加一截到气泡里）。
      clearFlushTimer();
      pendingTextRef.current = "";
      const streamingId = streamingIdRef.current;
      streamingIdRef.current = null;

      const content = payload.final_response ?? "(空回复)";

      setMessages((current) => {
        // 有流式气泡 → 原地替换（id 与位置不变，避免删除+新增的闪烁，也顺带
        // 让思考块的展开/折叠状态被 React 复用实例而保留）；无气泡（开关关闭
        // 的轮次 / 未收到任何增量）→ 保持原有追加行为。reasoning 刻意不在
        // 替换范围内：思考流保留下来供回看，只把 streaming 标记置否。
        // meta 调试串（stop=/tools=/calls=）不再渲染进消息流（2026-11 探针
        // 发现的噪音），这些信息在右栏 trace 与工具卡片里都有。
        if (
          streamingId != null &&
          current.some((m) => m.id === streamingId)
        ) {
          return current.map((m) =>
            m.id === streamingId
              ? { ...m, content, streaming: false }
              : m
          );
        }
        return [
          ...current,
          { id: makeId(), role: "assistant", content },
        ];
      });
      const toolCallRecords = (payload.tool_calls ?? []) as Array<{
        data?: { citations?: Citation[] };
      }>;
      const foundCitations =
        toolCallRecords.flatMap((record) => record.data?.citations ?? []) ?? [];
      if (foundCitations.length > 0) {
        setCitations(foundCitations);
      }
      setRunState("done");
      setStatus("就绪");
    }
  };

  // 当前选中的 agent 模式：随每条消息显式发给后端；重新生成沿用同一模式。
  const modeRef = useRef("");

  const send = useCallback(
    (
      content: string,
      attachment?: { name: string; previewUrl: string; path: string },
      mode?: string,
    ) => {
      modeRef.current = mode ?? modeRef.current;
      const trimmed = content.trim();
      let finalContent = trimmed;
      let messageAttachments: ChatAttachment[] | undefined;
      if (attachment) {
        const question = trimmed || "请描述这张图片。";
        finalContent = `我上传了一张图片（路径：\`${attachment.path}\`）。请使用 image_view 查看图片并回答：${question}`;
        messageAttachments = [
          {
            id: makeId(),
            name: attachment.name,
            previewUrl: attachment.previewUrl,
          },
        ];
      }
      if (!finalContent) return;

      // 新一轮开始：丢弃上一轮残留的流式现场（半截气泡 / 缓冲 / 定时器）。
      discardStreamingBubble();
      setMessages((current) => [
        ...current,
        {
          id: makeId(),
          role: "user",
          content: finalContent,
          attachments: messageAttachments,
        },
      ]);
      setProgress([]);
      setToolCalls([]);
      setCitations([]);
      setRunState("running");
      setStatus("发送中...");
      lastUserMessageRef.current = finalContent;

      const socket = connect();
      const payload = JSON.stringify({
        type: "user_message",
        content: finalContent,
        mode: modeRef.current || undefined,
      });

      if (socket.readyState === WebSocket.OPEN) {
        socket.send(payload);
      } else {
        socket.addEventListener(
          "open",
          () => socket.send(payload),
          { once: true }
        );
      }
    },
    [connect]
  );

  const stop = useCallback(() => {
    const socket = socketRef.current;
    if (socket && socket.readyState === WebSocket.OPEN) {
      socket.send(JSON.stringify({ type: "stop" }));
    }
  }, []);

  const regenerate = useCallback(() => {
    const content = lastUserMessageRef.current;
    if (!content) return;

    discardStreamingBubble();
    setMessages((current) => {
      const next = [...current];
      if (next.length > 0 && next[next.length - 1].role === "assistant") {
        next.pop();
      }
      return next;
    });
    setProgress([]);
    setToolCalls([]);
    setCitations([]);
    setRunState("running");
    setStatus("重新生成中...");

    const socket = connect();
    const payload = JSON.stringify({
      type: "user_message",
      content,
      regenerate: true,
      mode: modeRef.current || undefined,
    });
    if (socket.readyState === WebSocket.OPEN) {
      socket.send(payload);
    } else {
      socket.addEventListener(
        "open",
        () => socket.send(payload),
        { once: true }
      );
    }
  }, [connect]);

  const appendAssistant = useCallback(
    (content: string, meta?: string) => {
      setMessages((current) => [
        ...current,
        { id: makeId(), role: "assistant", content, meta },
      ]);
    },
    []
  );

  const replaceMessages = useCallback((nextMessages: ChatMessage[]) => {
    setMessages(nextMessages);
  }, []);

  return {
    messages,
    status,
    connected,
    toolCalls,
    progress,
    citations,
    runState,
    send,
    stop,
    regenerate,
    appendAssistant,
    replaceMessages,
  };
}
