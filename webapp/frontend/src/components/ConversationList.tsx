import { MessageSquarePlus, Pencil, Search, Trash2 } from "lucide-react";
import type { Conversation } from "../types";

type Props = {
  conversations: Conversation[];
  activeId: string;
  onSelect: (id: string) => void;
  onNew: () => void;
  onRename: (id: string, title: string) => void;
  onDelete: (id: string) => void;
};

export function ConversationList({
  conversations,
  activeId,
  onSelect,
  onNew,
  onRename,
  onDelete,
}: Props) {
  return (
    <aside className="flex h-full w-72 flex-col border-r border-white/10 bg-zinc-950">
      <div className="flex items-center justify-between px-4 py-4">
        <div>
          <h1 className="text-lg font-semibold text-white">My Assist</h1>
          <p className="text-xs text-zinc-500">Agent GUI</p>
        </div>
        <button
          className="rounded-lg p-2 text-zinc-300 transition hover:bg-white/10"
          onClick={onNew}
          title="新建会话"
        >
          <MessageSquarePlus size={18} />
        </button>
      </div>

      <div className="px-4 pb-3">
        <div className="flex items-center gap-2 rounded-lg border border-white/10 bg-zinc-900 px-3 py-2">
          <Search size={14} className="text-zinc-500" />
          <input
            className="w-full bg-transparent text-sm text-white outline-none placeholder:text-zinc-600"
            placeholder="搜索会话"
          />
        </div>
      </div>

      <div className="flex-1 overflow-y-auto px-2">
        {conversations.length === 0 ? (
          <p className="px-2 py-6 text-center text-sm text-zinc-600">
            暂无会话
          </p>
        ) : (
          conversations.map((conversation) => (
            <div
              key={conversation.id}
              className={`group mb-1 flex items-center rounded-xl transition ${
                conversation.id === activeId
                  ? "bg-blue-600/20 text-white"
                  : "text-zinc-300 hover:bg-white/5"
              }`}
            >
              <button
                onClick={() => onSelect(conversation.id)}
                className="min-w-0 flex-1 px-3 py-3 text-left"
              >
                <span className="block truncate text-sm font-medium">
                  {conversation.title}
                </span>
                <span className="mt-1 block text-xs text-zinc-500">
                  {conversation.message_count} 条消息
                </span>
              </button>
              <div className="mr-2 flex gap-1 opacity-0 transition group-hover:opacity-100">
                <button
                  className="rounded-md p-1 text-zinc-400 hover:bg-white/10 hover:text-white"
                  title="重命名"
                  onClick={() => {
                    const title = window.prompt("新会话名称", conversation.title);
                    if (title?.trim()) {
                      onRename(conversation.id, title.trim());
                    }
                  }}
                >
                  <Pencil size={14} />
                </button>
                <button
                  className="rounded-md p-1 text-zinc-400 hover:bg-red-500/20 hover:text-red-300"
                  title="删除"
                  onClick={() => {
                    if (window.confirm(`删除会话「${conversation.title}」？`)) {
                      onDelete(conversation.id);
                    }
                  }}
                >
                  <Trash2 size={14} />
                </button>
              </div>
            </div>
          ))
        )}
      </div>
    </aside>
  );
}
