"""Agent GUI 后端包（FastAPI + WebSocket）。

边界：本包是仓库里**唯一**允许引入第三方依赖的子系统（见
`webapp/backend/requirements.txt`）。主 CLI（`chat.py`）、内置单页 GUI
（`web/server.py`）与 `harness/` 全部只用标准库，反向依赖会直接破坏这个
前提，因此本包的模块只允许 import 主路径，不允许被主路径 import。
"""
