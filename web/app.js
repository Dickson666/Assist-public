const chat = document.getElementById("chat");
const empty = document.getElementById("empty");
const form = document.getElementById("composer");
const messageInput = document.getElementById("message");
const sendButton = form.querySelector('button[type="submit"]');
const status = document.getElementById("status");
const modeSelect = document.getElementById("mode");
const micButton = document.getElementById("mic");
const voiceAdaptButton = document.getElementById("voice-adapt");

// 模式列表（M3）：加载 /api/modes 填充下拉框；加载失败不阻塞聊天（无选项时
// 请求体不带 mode，后端用当前模式）。
async function loadModes() {
  if (!modeSelect) return;
  try {
    const response = await fetch("/api/modes");
    const data = await response.json();
    if (!data.modes || !data.modes.length) return;
    modeSelect.innerHTML = "";
    for (const item of data.modes) {
      const option = document.createElement("option");
      option.value = item.name;
      option.textContent = `${item.name}（工具 ${item.tool_count} 个）`;
      if (item.current) option.selected = true;
      modeSelect.appendChild(option);
    }
  } catch (_) {
    /* 静默：模式下拉只是增强，不是聊天的前置条件 */
  }
  updateVoiceControls();
}
loadModes();

function updateVoiceControls() {
  const isVoice = modeSelect && modeSelect.value === "voice";
  if (micButton) micButton.style.display = isVoice ? "inline-block" : "none";
  if (voiceAdaptButton) voiceAdaptButton.style.display = isVoice ? "inline-block" : "none";
}

function setStatus(text, isError = false) {
  status.textContent = text;
  status.classList.toggle("error", isError);
}

function appendMessage(role, text, meta) {
  if (empty) empty.remove();
  const wrapper = document.createElement("div");
  wrapper.className = `message ${role}`;
  const bubble = document.createElement("div");
  bubble.className = "bubble";
  bubble.textContent = text;
  wrapper.appendChild(bubble);
  if (meta) {
    const metaNode = document.createElement("span");
    metaNode.className = "meta";
    metaNode.textContent = meta;
    wrapper.appendChild(metaNode);
  }
  chat.appendChild(wrapper);
  chat.scrollTop = chat.scrollHeight;
}

form.addEventListener("submit", async (event) => {
  event.preventDefault();
  const message = messageInput.value.trim();
  if (!message) return;

  appendMessage("user", message);
  messageInput.value = "";
  sendButton.disabled = true;
  setStatus("思考中...");

  try {
    const response = await fetch("/api/chat", {
      method: "POST",
      headers: {"Content-Type": "application/json"},
      body: JSON.stringify({
        message,
        mode: modeSelect && modeSelect.value ? modeSelect.value : undefined,
      }),
    });
    const data = await response.json();
    if (!response.ok || !data.ok) {
      setStatus(data.error || "请求失败。", true);
      appendMessage("assistant", data.error || "请求失败。");
      return;
    }

    const toolDetails = [];
    if (data.tool_calls && data.tool_calls.length) {
      for (const call of data.tool_calls) {
        const name = call.tool_name || "";
        const args = call.arguments ? JSON.stringify(call.arguments) : "";
        toolDetails.push(`${name}${args ? `(${args})` : ""}`);
      }
    }
    const metaParts = [
      `stop=${data.stop_reason || ""}`,
      data.selected_tools && data.selected_tools.length
        ? `tools=${data.selected_tools.join(", ")}`
        : "",
      toolDetails.length ? `calls=[${toolDetails.join("; ")}]` : "",
    ].filter(Boolean);
    let content = data.final_response || "(空回复)";
    if (data.reasoning) {
      content = `思考:\n${data.reasoning}\n\n回复:\n${content}`;
    }
    appendMessage("assistant", content, metaParts.join(" · "));
    if (data.mode && modeSelect) modeSelect.value = data.mode;
    setStatus("就绪");
  } catch (error) {
    setStatus(String(error), true);
    appendMessage("assistant", String(error));
  } finally {
    sendButton.disabled = false;
    messageInput.focus();
  }
});

messageInput.addEventListener("keydown", (event) => {
  if (event.key === "Enter" && !event.shiftKey) {
    event.preventDefault();
    form.requestSubmit();
  }
});

if (modeSelect) {
  modeSelect.addEventListener("change", updateVoiceControls);
}
if (micButton) {
  micButton.addEventListener("click", () => {
    alert("PTT 语音输入：当前 Web GUI 仅展示入口，后端音频流未接入。若需完整 Push-To-Talk，需在后端提供 /api/voice/stream 或接入浏览器 MediaRecorder + ASR。");
  });
}
if (voiceAdaptButton) {
  voiceAdaptButton.addEventListener("click", () => {
    alert("语音适配入口：\n• ASR 模式：ptt / kws（config.json voice.asr_mode）\n• PTT 键：config.json voice.asr_ptt_key\n• 唤醒词 / 阈值：voice/voice-input/config.toml [kws]\n• TTS 音色 / 语言：voice/voice-output/config/service-kokoro.json\n当前 Web GUI 仅展示配置入口，实时修改需重启服务。");
  });
}

setStatus("就绪");
