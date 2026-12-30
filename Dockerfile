# Assit（Agent Assist）的容器化运行入口。
#
# 为什么要有它：本项目**不内置操作系统级沙箱**——文件路径守卫是词法校验、
# 命令风险分级是字符串解析，子进程内部能读写容器能读写的一切。容器提供的是这道
# 边界之外的「第二层」：把它跑在容器里，模型驱动的命令最多只能动挂进去的目录，
# 动不到宿主机的家目录、ssh key、其它项目。
#
# 但别高估它（README「安全边界与已知限制」）：容器**不隔离凭证**。经环境变量注入
# 的 API key 在容器里就是环境变量，模型驱动的子进程读不到（见 agent/child_env.py
# 的凭证清洗），但磁盘上的 `.env` 与它自己写下的文件仍在同一命名空间内。
#
# 用法见 README「容器内运行」；也可直接：
#   docker build -t agent-assist:local .
#   docker run --rm -it -v "$PWD:/app" --env-file .env agent-assist:local

FROM python:3.12-slim

# 主路径（CLI / harness）**只依赖标准库**（见 pyproject.toml 的 dependencies = []），
# 因此这里刻意没有 pip install 层：镜像更小、构建无需联网、也没有依赖供应链面。
# webapp（FastAPI + Vite）是唯一的例外，它不在本镜像的路径上。
WORKDIR /app
COPY . .

# 无缓冲输出：容器的 stdout 要能即时看到逐轮进度，否则日志看起来"卡住了"。
ENV PYTHONUNBUFFERED=1 \
    PYTHONIOENCODING=utf-8

# 凭证不进镜像：运行时用 `-e` 或 `--env-file .env` 注入（真实环境变量优先于 .env，
# 见 config.py::load_env，因此注入即可覆盖）。
CMD ["python", "chat.py"]
