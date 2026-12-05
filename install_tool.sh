#!/usr/bin/env bash
# ==============================================================================
# Waffle Audio — Tool & MCP Server Installer Launcher
# ==============================================================================
set -euo pipefail

# Ensure PATH includes standard local bin directories
export PATH="$HOME/.local/bin:$HOME/.cargo/bin:$PATH"

if ! command -v uv &> /dev/null; then
    echo "Error: 'uv' is not installed. See https://docs.astral.sh/uv/" >&2
    exit 1
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

exec uv run python install_tool.py "$@"
