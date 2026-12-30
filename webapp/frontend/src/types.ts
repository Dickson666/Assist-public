export type ChatAttachment = {
  id: string;
  name: string;
  previewUrl?: string;
};

export type ChatMessage = {
  id: string;
  role: "user" | "assistant";
  content: string;
  meta?: string;
  attachments?: ChatAttachment[];
  /** 消息形态：text = 对话文本；tool = 单轮内的一次工具调用步骤
   *  （消息流内联完整 agent 轨迹：思考 → 工具步骤 → 终答）。 */
  kind?: "text" | "tool";
  /** kind="tool" 时的结构化步骤数据（渲染为内联工具卡）。 */
  tool?: ToolCallState;
  /** 思考流（P3）：`kind="reasoning"` 的增量单独成块展示，绝不混进 content。
   *  仅本会话内存可见，不随会话历史持久化（刷新/切换会话后消失）。 */
  reasoning?: string;
  /** 该气泡是否仍在流式生成中（`done` 时置否）。用于思考块"生成中/已折叠"的默认态。 */
  streaming?: boolean;
};

export type ServerEvent =
  | { type: "session_ready"; payload: { conversation_id: string } }
  | {
      type: "tool_call_start";
      payload: {
        tool_name: string;
        /** 同轮内唯一标识（tool_call_end 靠它配对 start）；后端按调用序提供。 */
        tool_call_id?: string;
        arguments?: Record<string, unknown>;
        intent?: string;
      };
    }
  | {
      type: "tool_call_end";
      payload: {
        tool_name: string;
        /** 与 tool_call_start 配对用（见上）。 */
        tool_call_id?: string;
        /** 工具自身是否抛异常（注意：命令类工具 exit_code≠0 时这里仍是 true，
         *  成败展示以 exit_code 为准）。 */
        success: boolean;
        /** 工具返回的完整原文（未经上下文预算截断的那份）。 */
        content?: string;
        /** 失败原因（success=false 时有值）。 */
        error?: string;
        /** 进程退出码（仅命令类工具）：0 = 成功，非 0 = 命令跑挂。 */
        exit_code?: number | null;
        content_chars?: number;
        /** 喂给模型的那份被上下文预算截断过（本事件的 content 不受影响）。 */
        truncated?: boolean;
      };
    }
  | {
      type: "progress";
      payload: { stage: string; message: string; detail: Record<string, unknown> };
    }
  | {
      // 流式增量（P2）：agent.streaming_enabled 开启时后端才发送。
      // kind: content / reasoning / tool_call / finished；前端只消费 content
      // 与 reset，其余忽略（协议前向兼容）。reset=true 表示此前累积的
      // 流式文本作废（决策回撤 / 修复重试），应清空半截气泡。
      type: "assistant_delta";
      payload: {
        text: string;
        kind: string;
        reset: boolean;
        repair_attempt: number;
      };
    }
  | {
      type: "done";
      payload: {
        ok: boolean;
        final_response?: string;
        selected_tools?: string[];
        tool_calls?: unknown[];
        stop_reason?: string;
        trace_id?: string;
        pending_action_id?: string | null;
      };
    }
  | { type: "stopped"; payload: { message: string } }
  | { type: "error"; payload: { message: string } };

export type Conversation = {
  id: string;
  title: string;
  created_at: string;
  updated_at: string;
  message_count: number;
};

export type PendingAction = {
  id: string;
  action_type: string;
  tool_name: string;
  arguments: Record<string, unknown>;
  intent: string;
  reason: string;
  status: string;
  created_at: string;
};

export type ToolCallState = {
  id: string;
  tool_name: string;
  arguments: Record<string, unknown>;
  intent?: string;
  status: "running" | "success" | "error";
  content?: string;
  error?: string;
  /** 进程退出码（仅命令类工具有）：成败的最终判据——非 0 即失败，
   *  即便 status 是 success（那只说明工具自身没抛异常）。 */
  exit_code?: number | null;
  content_chars?: number;
  /** 进入上下文的文本被 max_tool_result_chars 截断过；content 仍是完整原文。 */
  truncated?: boolean;
};

export type ProgressItem = {
  id: string;
  stage: string;
  message: string;
};

export type CostSummary = {
  requests: number;
  input_tokens: number;
  output_tokens: number;
  total_tokens: number;
  total_cost: string;
};

export type TraceItem = {
  trace_id?: string;
  timestamp?: string;
  user_message?: string;
  stop_reason?: string;
  selected_tools?: string[];
};

export type Citation = {
  number: number;
  id: string;
  title: string;
  url: string;
  snippet: string;
};
