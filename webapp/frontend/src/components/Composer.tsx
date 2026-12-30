import { ImagePlus, Mic, RotateCcw, Send, Settings2, Square, X } from "lucide-react";
import { useRef, useState } from "react";
import { API_BASE, type ModeInfo } from "../api";

type Props = {
  status: string;
  disabled: boolean;
  runState: "idle" | "running" | "done" | "error";
  canRegenerate: boolean;
  /** agent 模式清单（空数组 = 后端未启用多模式，不渲染选择器）。 */
  modes: ModeInfo[];
  mode: string;
  onModeChange: (name: string) => void;
  onSend: (
    content: string,
    attachment?: { name: string; previewUrl: string; path: string },
    mode?: string,
  ) => void;
  onStop: () => void;
  onRegenerate: () => void;
};

export function Composer({
  status,
  disabled,
  runState,
  canRegenerate,
  modes,
  mode,
  onModeChange,
  onSend,
  onStop,
  onRegenerate,
}: Props) {
  const [content, setContent] = useState("");
  const [image, setImage] = useState<{
    name: string;
    dataUrl: string;
    base64: string;
  } | null>(null);
  const [uploading, setUploading] = useState(false);
  const [error, setError] = useState("");
  const fileRef = useRef<HTMLInputElement>(null);
  const textareaRef = useRef<HTMLTextAreaElement>(null);

  const handleFile = (file: File | undefined) => {
    if (!file) return;
    const reader = new FileReader();
    reader.onload = () => {
      const dataUrl = String(reader.result ?? "");
      const base64 = dataUrl.includes(",") ? dataUrl.split(",")[1] : "";
      setImage({ name: file.name, dataUrl, base64 });
      setError("");
    };
    reader.readAsDataURL(file);
  };

  const submit = async () => {
    if (disabled || runState === "running") return;
    if (!content.trim() && !image) return;
    setError("");

    if (image) {
      setUploading(true);
      try {
        const response = await fetch(`${API_BASE}/api/uploads`, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            filename: image.name,
            data_base64: image.base64,
          }),
        });
        const data = (await response.json()) as { path?: string; detail?: string };
        if (!response.ok || !data.path) {
          throw new Error(data.detail || "图片上传失败。");
        }
        onSend(
          content,
          {
            name: image.name,
            previewUrl: image.dataUrl,
            path: data.path,
          },
          mode,
        );
        setContent("");
        setImage(null);
      } catch (uploadError) {
        setError(
          uploadError instanceof Error ? uploadError.message : "图片上传失败。",
        );
      } finally {
        setUploading(false);
      }
      return;
    }

    onSend(content, undefined, mode);
    setContent("");
  };

  return (
    <div className="border-t border-white/10 bg-zinc-950 px-6 py-4">
      <div className="mx-auto max-w-4xl">
        {image ? (
          <div className="mb-2 flex items-start gap-3 rounded-xl border border-white/10 bg-zinc-900 p-2">
            <img
              src={image.dataUrl}
              alt={image.name}
              className="h-20 w-20 rounded-lg object-cover"
            />
            <div className="min-w-0 flex-1">
              <p className="truncate text-sm text-zinc-200">{image.name}</p>
              <button
                onClick={() => setImage(null)}
                className="mt-1 flex items-center gap-1 text-xs text-zinc-500 hover:text-zinc-300"
              >
                <X size={13} />
                移除
              </button>
            </div>
          </div>
        ) : null}

        <div className="flex items-end gap-3 rounded-2xl border border-white/10 bg-zinc-900 p-2">
          <button
            onClick={() => fileRef.current?.click()}
            className="rounded-xl p-3 text-zinc-400 transition hover:bg-white/5 hover:text-white"
            title="添加图片"
          >
            <ImagePlus size={16} />
          </button>
          {mode === "voice" && (
            <button
              onClick={() => alert("PTT 语音输入：当前 Web GUI 仅展示入口，后端音频流未接入。若需完整 Push-To-Talk，需在后端提供 /api/voice/stream 或接入浏览器 MediaRecorder + ASR。")}
              className="rounded-xl p-3 text-zinc-400 transition hover:bg-white/5 hover:text-white"
              title="PTT 按键说话（语音模式专属）"
            >
              <Mic size={16} />
            </button>
          )}
          <textarea
            ref={textareaRef}
            value={content}
            onChange={(event) => {
              setContent(event.target.value);
              // 自动增高（2026-11 UI 整形）：随内容生长，封顶 max-h-48。
              const el = event.target;
              el.style.height = "auto";
              el.style.height = `${Math.min(el.scrollHeight, 192)}px`;
            }}
            onKeyDown={(event) => {
              if (event.key === "Enter" && !event.shiftKey) {
                event.preventDefault();
                submit();
              }
            }}
            rows={2}
            placeholder="输入消息，Enter 发送，Shift+Enter 换行"
            className="max-h-48 flex-1 resize-none bg-transparent px-3 py-2 text-sm text-white outline-none placeholder:text-zinc-600"
          />
          {runState === "running" ? (
            <button
              onClick={onStop}
              className="rounded-xl bg-red-600 p-3 text-white transition hover:bg-red-500"
              title="停止生成"
            >
              <Square size={16} />
            </button>
          ) : (
            <button
              onClick={submit}
              disabled={disabled || uploading || (!content.trim() && !image)}
              className="rounded-xl bg-blue-600 p-3 text-white transition hover:bg-blue-500 disabled:cursor-not-allowed disabled:opacity-40"
              title="发送"
            >
              <Send size={16} />
            </button>
          )}
        </div>
        <input
          ref={fileRef}
          type="file"
          accept="image/jpeg,image/png,image/gif,image/webp"
          className="hidden"
          onChange={(event) => {
            handleFile(event.target.files?.[0]);
            event.target.value = "";
          }}
        />
        <div className="mt-2 flex items-center justify-between">
          <div className="flex items-center gap-3">
            {modes.length > 0 ? (
              <label
                className="flex items-center gap-1.5 text-xs text-zinc-500"
                title="agent 模式：切换后下一条消息生效"
              >
                模式
                <select
                  value={mode}
                  onChange={(event) => onModeChange(event.target.value)}
                  disabled={runState === "running"}
                  className="rounded-lg border border-white/10 bg-zinc-900 px-2 py-1 text-xs text-zinc-200 outline-none focus:border-blue-500/60 disabled:opacity-50"
                >
                  {modes.map((item) => (
                    <option key={item.name} value={item.name}>
                      {item.name}（工具 {item.tool_count} 个）
                    </option>
                  ))}
                </select>
              </label>
            ) : null}
            {mode === "voice" && (
              <button
                onClick={() =>
                  alert(
                    "语音适配入口：\n• ASR 模式：ptt / kws（config.json voice.asr_mode）\n• PTT 键：config.json voice.asr_ptt_key\n• 唤醒词 / 阈值：voice/voice-input/config.toml [kws]\n• TTS 音色 / 语言：voice/voice-output/config/service-kokoro.json\n当前 Web GUI 仅展示配置入口，实时修改需重启服务。"
                  )
                }
                className="flex items-center gap-1 rounded-lg border border-white/10 px-2 py-1 text-xs text-zinc-400 transition hover:bg-white/5 hover:text-zinc-200"
                title="语音适配"
              >
                <Settings2 size={12} />
                语音适配
              </button>
            )}
            <div className="text-xs text-zinc-600">
              {error ? <span className="text-red-400">{error}</span> : status}
            </div>
          </div>
          {canRegenerate && runState !== "running" ? (
            <button
              onClick={onRegenerate}
              className="flex items-center gap-1 rounded-lg px-2 py-1 text-xs text-zinc-400 transition hover:bg-white/5 hover:text-zinc-200"
              title="重新生成"
            >
              <RotateCcw size={13} />
              重新生成
            </button>
          ) : null}
        </div>
      </div>
    </div>
  );
}
