#!/usr/bin/env bash
# HST Agent 启动脚本
# 对本地 Ollama (127.0.0.1) 绕过代理，避免 socks:// 方案报错
set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# 本地地址不走代理
export NO_PROXY="127.0.0.1,localhost,::1"
export no_proxy="127.0.0.1,localhost,::1"

# 如果代理用的是 socks:// 裸协议，自动修正为 socks5://
for VAR in ALL_PROXY all_proxy HTTPS_PROXY https_proxy HTTP_PROXY http_proxy; do
    VAL="${!VAR:-}"
    if [[ "$VAL" == socks://* ]]; then
        FIXED="${VAL/socks:\/\//socks5:\/\/}"
        export "$VAR"="$FIXED"
        echo "[run.sh] 已将 $VAR 从 socks:// 修正为 socks5://"
    fi
done

source "$SCRIPT_DIR/hst_pipe/bin/activate"
python "$SCRIPT_DIR/main_agent.py" "$@"
