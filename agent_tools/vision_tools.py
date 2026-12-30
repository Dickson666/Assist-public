"""视觉工具：`image_view` —— 让模型"看"本地图片或外部图片 URL。

职责：
- 把一张图片（工作区内文件路径 或 外部 http/https URL）+ 一个问题，打包成多模态
  消息交给视觉模型（`llm.BaseLLM.chat_with_vision`），返回模型对图片的回答；
- 负责本地图片的三项前置校验：**工作区路径守卫 → 扩展名白名单 → 字节数上限**。

关键设计不变量：
1. 本地图片走 `WorkspacePathGuard`（读权限）：因此受工作区边界与读保护路径约束，
   模型无法借看图去读工作区外的任意文件。外部 URL 则只做 scheme 校验
   （http/https），实际抓取发生在**模型服务端**而不是本进程 —— 这与
   `web_search/foundation.py::_validate_url` 的强度不同（后者还挡 localhost /
   私有地址，因为那是本进程直接访问）。
2. **格式与大小上限都由配置驱动**（`vision` 段：`allowed_formats` /
   `max_image_bytes`）而不是写死：不同模型服务端的图片支持面不同，
   拒绝时机应该与配置一致。
3. **两种投递方式**：
   - 默认把图片 base64 内联进 `image_url` 的 data URL（无状态、无需上传）；
   - `use_files_api=True` 时先上传拿 `file_id`，消息里只放引用（省流量，
     且同一图片可复用）。
   上传结果按**内容 sha256** 缓存（`_file_id_cache`），因此同一张图重复提问只上传
   一次；缓存是进程内、实例级的内存字典，不落盘。
4. **注册是可选的**：`register_vision_tools` 在 `vision_client is None`（未配置
   `vision` 段）时直接返回，`image_view` 不出现在注册表里 —— 不给模型一个必然
   失败的工具。
5. 失败语义：视觉模型调用失败或上传失败统一转成 `ToolError`（`LLMError` 不外泄），
   让上层得到一致的失败观测。

相关文档：docs/development-progress.md（视觉工具现状）、docs/config-reference.md
（`vision` 段）、docs/development-progress.md（演进路线）。
"""

from __future__ import annotations

import base64
import hashlib
from typing import Any

from agent_tools.base import (
    BaseTool,
    ToolArguments,
    ToolError,
    ToolPermission,
    ToolResult,
)
from agent_tools.file_tools import WorkspacePathGuard
from agent_tools.registry import ToolRegistry
from llm import BaseLLM, LLMError


# 扩展名 → MIME 类型。只作为 data URL 的标注用：模型服务端会据此解码，
# 因此宁可给正确值；未知扩展名回退 application/octet-stream（见 _resolve_image）。
_MIME_BY_EXT = {
    "jpg": "image/jpeg",
    "jpeg": "image/jpeg",
    "png": "image/png",
    "gif": "image/gif",
    "webp": "image/webp",
}


class ImageViewTool(BaseTool):
    """看图工具：本地图片 / 外部图片 URL + 问题 → 视觉模型的回答。"""

    name = "image_view"
    description = (
        "查看并理解一张图片（本地路径或外部 URL），回答关于图片内容、截图报错、"
        "图表趋势或扫描件文字的问题。本地 path 以工作区根为基准（相对/绝对均可，"
        "工作区外文件受路径守卫约束）。"
    )
    category = "vision"
    # keywords 里放了 OCR（虽然本工具不是专用 OCR）与"截图/图表/扫描件"：
    # 这些是用户描述图片任务时最常用的说法，决定 `ToolSelector` 能不能挑中它。
    keywords = (
        "看图",
        "图片",
        "截图",
        "OCR",
        "图表",
        "扫描件",
        "识别",
        "image",
        "vision",
    )
    parameters_schema = {
        "type": "object",
        "properties": {
            "path": {
                "type": "string",
                "description": "工作区内的本地图片路径。与 url 二选一。",
            },
            "url": {
                "type": "string",
                "description": "外部图片 http/https URL。与 path 二选一。",
            },
            "question": {
                "type": "string",
                "description": "关于图片内容的问题。",
            },
        },
        "required": ["question"],
        # path / url 的"二选一"无法用 JSON Schema 的 required 表达，
        # 因此在 run() 里显式校验（见下方的异或判断）。
        "additionalProperties": False,
    }
    # EXTERNAL_CALL（与 `web_fetch` / `web_search` 同档）：本工具会把**本地图片
    # 内容**发给外部视觉模型，也可能让模型服务端去抓取 url 参数给的任意地址。
    # 按 `ToolPermission` 的定义（分级看"副作用的作用域"），数据外发属于这一类，
    # 声明 READ_ONLY 会让它在默认策略下免确认就外发工作区文件（2026-11 修正）。
    permission = ToolPermission.EXTERNAL_CALL

    def __init__(
        self,
        vision_client: BaseLLM,
        path_guard: WorkspacePathGuard | None = None,
        *,
        max_image_bytes: int = 32 * 1024 * 1024,
        allowed_formats: tuple[str, ...] = ("jpg", "jpeg", "png", "gif", "webp"),
        use_files_api: bool = False,
    ) -> None:
        # vision_client 必填（无默认值）：本工具离开视觉模型毫无意义，
        # 注册侧已保证"没有客户端就不注册"。
        self.vision_client = vision_client
        self.path_guard = path_guard or WorkspacePathGuard()
        self.max_image_bytes = max_image_bytes
        # 统一小写比较：模型/用户写 ".PNG" 也该通过。
        self.allowed_formats = tuple(format_.lower() for format_ in allowed_formats)
        self.use_files_api = use_files_api
        # 内容哈希 → file_id：避免同一张图重复上传（见模块 docstring 的不变量 3）。
        self._file_id_cache: dict[str, str] = {}
        super().__init__()

    def run(self, arguments: ToolArguments) -> ToolResult:
        # 三个参数都做 str() + strip() 归一：模型常传空串而不是省略字段，
        # 空串与 None 在这里必须等价（否则"二选一"判断会误判）。
        path = str(arguments.get("path") or "").strip()
        url = str(arguments.get("url") or "").strip()
        question = str(arguments.get("question") or "").strip()

        # question 虽然 required，但仍判空：schema 只保证"存在且是字符串"，
        # 空问题会让视觉模型自由发挥，输出与用户意图无关。
        if not question:
            raise ToolError("必须提供 question。")
        # 异或校验：正好提供一个。两个都不给 → 没图可看；两个都给 → 无从判断
        # 以哪个为准（静默选一个会让模型学到错误的参数组合）。
        # 两种错误分开表述（2026-11 探针发现）：合并成一句会让"都缺"的调用方
        # 误以为自己已经提供了参数。
        if not path and not url:
            raise ToolError("必须提供 path 或 url 之一（工作区内相对路径或图片 URL）。")
        if path and url:
            raise ToolError("path 与 url 不能同时提供，请二选一。")

        content_part, source = self._resolve_image(path, url)
        # OpenAI 兼容的多模态消息：content 是"部件列表"，文本在前、图片在后。
        # 顺序是刻意的 —— 先给问题再给图，模型更容易把问题当成指令而不是描述。
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": question},
                    content_part,
                ],
            }
        ]

        try:
            response = self.vision_client.chat_with_vision(messages)
        except LLMError as exc:
            # LLM 层异常不外泄：统一成 ToolError，交给工具链转成失败观测
            # （带"视觉模型调用失败"前缀，便于区分是本工具还是模型侧的问题）。
            raise ToolError(f"视觉模型调用失败：{exc}") from exc

        return ToolResult.ok(
            response.content,
            data={
                "question": question,
                # source 展开后是 {"path": ..., "bytes": ...} 或
                # {"url": ...} 或含 file_id：让下游知道这次看的是哪张图、怎么投递的。
                **source,
                "model": response.model,
                "usage": response.usage,
            },
        )

    def _resolve_image(
        self,
        path: str,
        url: str,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        """把输入解析成 (消息部件, 来源信息)；两条分支的校验强度不同。

        本地分支的校验顺序（先便宜后昂贵，且**先边界后内容**）：
        1. `path_guard.resolve()`：越界 / 读保护路径直接拒绝；
        2. 存在且是普通文件；
        3. 扩展名在 `allowed_formats` 内（用扩展名而不是嗅探魔数：与配置项的
           语义"允许哪些格式"完全对应，行为可预期）；
        4. 读出字节后判 `max_image_bytes`。
        """
        if path:
            image_path = self.path_guard.resolve(path)
            if not image_path.is_file():
                raise ToolError(f"图片文件不存在：{path}")

            extension = image_path.suffix.lstrip(".").lower()
            if extension not in self.allowed_formats:
                allowed = ", ".join(sorted(self.allowed_formats))
                # `<无扩展名>` 是显式标记：否则错误文案会以"不支持的图片格式：，允许：..."
                # 这种断句出现，看不出到底哪里不对。
                raise ToolError(f"不支持的图片格式：{extension or '<无扩展名>'}，允许：{allowed}")

            data = image_path.read_bytes()
            size = len(data)
            if size > self.max_image_bytes:
                raise ToolError(
                    f"图片过大：{size} 字节，超过上限 {self.max_image_bytes} 字节。"
                )

            # 未知扩展名（理论上到不了这里，因为上面已用白名单拦过）留一个兜底值，
            # 保证 data URL 始终有合法 MIME。
            mime_type = _MIME_BY_EXT.get(extension, "application/octet-stream")
            display_path = self.path_guard.display(image_path)

            if self.use_files_api:
                return self._files_api_part(data, image_path.name, mime_type, display_path)

            # base64 内联：图片体积会放大约 4/3，因此体积上限校验必须在编码之前。
            encoded = base64.b64encode(data).decode("ascii")
            return (
                {
                    "type": "image_url",
                    "image_url": {"url": f"data:{mime_type};base64,{encoded}"},
                },
                {"path": display_path, "bytes": size},
            )

        # 外部 URL 分支：只校验 scheme（http/https）。抓取由模型服务端完成，
        # 本进程不发起请求，因此不做私有地址拦截 —— 与 web_fetch 的取舍不同。
        if not (url.startswith("http://") or url.startswith("https://")):
            raise ToolError("仅支持 http/https 图片 URL。")
        return (
            {"type": "image_url", "image_url": {"url": url}},
            {"url": url},
        )

    def _files_api_part(
        self,
        data: bytes,
        filename: str,
        mime_type: str,
        display_path: str,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        """Files API 投递：先上传拿 file_id，再用 `{"type": "file"}` 引用。

        缓存键是**图片内容的 sha256**（而不是路径或文件名）：
        同一张图片换个文件名、换个目录都命中同一条缓存；反过来，路径相同但内容
        变了会重新上传 —— 这正是我们要的语义。
        """
        digest = hashlib.sha256(data).hexdigest()
        file_id = self._file_id_cache.get(digest)
        if file_id is None:
            # 用 getattr 探测而不是要求客户端实现某个基类方法：不是所有 LLM
            # 客户端都支持上传（DeepSeekVisionLLM 才有），能力缺失时给明确报错。
            upload_method = getattr(self.vision_client, "upload_file", None)
            if upload_method is None:
                raise ToolError("当前视觉客户端不支持 Files API 上传。")
            try:
                payload = upload_method(data, filename, mime_type)
            except LLMError as exc:
                raise ToolError(f"图片上传失败：{exc}") from exc
            file_id = str(payload.get("id") or "").strip()
            # 上传成功但没给 id：必须报错，否则后面会带上一个空的 file_id 去请求，
            # 得到的是模型服务端一句难懂的参数错误。
            if not file_id:
                raise ToolError("图片上传响应缺少 file_id。")
            self._file_id_cache[digest] = file_id

        return (
            {"type": "file", "file": {"file_id": file_id}},
            {"path": display_path, "bytes": len(data), "file_id": file_id},
        )


def register_vision_tools(
    registry: ToolRegistry,
    *,
    vision_client: BaseLLM | None,
    path_guard: WorkspacePathGuard | None = None,
    max_image_bytes: int = 32 * 1024 * 1024,
    allowed_formats: tuple[str, ...] = ("jpg", "jpeg", "png", "gif", "webp"),
    use_files_api: bool = False,
) -> None:
    """注册 `image_view`；`vision_client` 为 None 时**不注册**（见不变量 4）。

    返回 None 而非报错：未配置视觉模型是合法配置（`vision` 段可缺省），
    此时工具集里没有 `image_view`，模型也就不会尝试调用它。
    """
    if vision_client is None:
        return
    registry.register(
        ImageViewTool(
            vision_client,
            path_guard,
            max_image_bytes=max_image_bytes,
            allowed_formats=allowed_formats,
            use_files_api=use_files_api,
        )
    )
