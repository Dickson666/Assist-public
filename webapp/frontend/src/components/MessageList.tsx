import type { ChatMessage } from "../types";
import ReactMarkdown from "react-markdown";
import rehypeHighlight from "rehype-highlight";
import remarkGfm from "remark-gfm";
import { ChevronDown } from "lucide-react";
import { useEffect, useRef, useState } from "react";
import { ToolCallCard } from "./ToolCallCard";

/** 思考流展示块（P3）：默认"生成中展开、完成后折叠"，用户点过就以用户为准。
 *
 * 刻意用纯文本 + `whitespace-pre-wrap` 而不是 Markdown：思考 token 比正文更密，
 * 走 react-markdown + rehype-highlight 会把 P2 在正文上躲开的卡顿从这里带回来。
 * 视觉上明显弱于终答，确保它不被误读成回复正文。
 */
function ReasoningBlock({ text, streaming }: { text: string; streaming: boolean }) {
  const [toggled, setToggled] = useState<boolean | null>(null);
  const expanded = toggled ?? streaming;

  return (
    <div className="mb-2 rounded-lg border border-white/5 bg-black/20">
      <button
        type="button"
        className="flex w-full items-center gap-2 px-2 py-1.5 text-left"
        onClick={() => setToggled(!expanded)}
      >
        <span className="text-xs text-zinc-500">
          {streaming ? "思考中…" : `思考过程（${text.length} 字）`}
        </span>
        <ChevronDown
          size={13}
          className={`ml-auto text-zinc-600 transition ${expanded ? "rotate-180" : ""}`}
        />
      </button>
      {expanded ? (
        <p className="max-h-64 overflow-y-auto whitespace-pre-wrap break-words border-l border-white/10 py-1 pl-3 pr-2 text-xs leading-5 text-zinc-400">
          {text}
        </p>
      ) : null}
    </div>
  );
}

/** 自动滚动：新内容到达时贴底；用户上滚即暂停，滚回底部附近自动恢复。 */
function useAutoScroll(dependency: unknown) {
  const scrollRef = useRef<HTMLDivElement>(null);
  const stickToBottomRef = useRef(true);

  const onScroll = () => {
    const el = scrollRef.current;
    if (!el) return;
    stickToBottomRef.current =
      el.scrollHeight - el.scrollTop - el.clientHeight < 80;
  };

  useEffect(() => {
    const el = scrollRef.current;
    if (el && stickToBottomRef.current) {
      el.scrollTop = el.scrollHeight;
    }
  }, [dependency]);

  return { scrollRef, onScroll };
}

export function MessageList({ messages }: Props) {
  const { scrollRef, onScroll } = useAutoScroll(messages);

  return (
    <div
      ref={scrollRef}
      onScroll={onScroll}
      className="flex min-h-0 flex-1 flex-col gap-4 overflow-y-auto px-6 py-6"
    >
      {messages.length === 0 ? (
        <div className="flex flex-1 items-center justify-center">
          <div className="max-w-md text-center">
            <h2 className="text-2xl font-semibold text-white">开始新的对话</h2>
            <p className="mt-2 text-sm text-zinc-500">
              输入消息，Agent 会自动规划工具并返回结果。执行过程中的每次工具调用
              都会完整显示在这里。
            </p>
          </div>
        </div>
      ) : (
        messages.map((message) => {
          // 工具步骤：单轮轨迹里的每一次工具调用，内联渲染为工具卡
          // （默认折叠成一行：图标 + 工具名 + 成败；点开看参数与完整输出）。
          if (message.kind === "tool" && message.tool) {
            return (
              <div key={message.id} className="flex justify-start">
                <div className="w-full max-w-[85%]">
                  <ToolCallCard tool={message.tool} />
                </div>
              </div>
            );
          }

          return (
            <div
              key={message.id}
              className={`flex ${
                message.role === "user" ? "justify-end" : "justify-start"
              }`}
            >
              <div
                className={`max-w-[80%] rounded-2xl px-4 py-3 text-sm leading-6 ${
                  message.role === "user"
                    ? "bg-blue-600 text-white"
                    : "bg-zinc-900 text-zinc-100"
                }`}
              >
                {message.role === "assistant" ? (
                  <div className="max-w-none [&_pre]:overflow-x-auto [&_pre]:rounded-lg [&_pre]:bg-black/40 [&_pre]:p-3 [&_code]:text-sm">
                    {message.reasoning ? (
                      <ReasoningBlock
                        text={message.reasoning}
                        streaming={Boolean(message.streaming)}
                      />
                    ) : null}
                    {message.content ? (
                      <ReactMarkdown
                        remarkPlugins={[remarkGfm]}
                        rehypePlugins={[rehypeHighlight]}
                      >
                        {message.content}
                      </ReactMarkdown>
                    ) : null}
                  </div>
                ) : (
                  <div>
                    {message.attachments?.length ? (
                      <div className="mb-2 flex flex-wrap gap-2">
                        {message.attachments.map((attachment) => (
                          <img
                            key={attachment.id}
                            src={attachment.previewUrl}
                            alt={attachment.name}
                            className="max-h-40 rounded-lg object-cover"
                          />
                        ))}
                      </div>
                    ) : null}
                    <p className="whitespace-pre-wrap break-words">
                      {message.content}
                    </p>
                  </div>
                )}
              </div>
            </div>
          );
        })
      )}
    </div>
  );
}

type Props = {
  messages: ChatMessage[];
};
