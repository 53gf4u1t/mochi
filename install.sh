#!/usr/bin/env sh
set -eu

REPO_URL="${MOCHI_REPO_URL:-https://github.com/53gf4u1t/mochi}"

say() { printf '[mochi-install] %s\n' "$*"; }

# 1. Ensure Rust toolchain (1.99+ / edition 2024)
if ! command -v cargo >/dev/null 2>&1; then
    say "Installing Rust via rustup..."
    curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y --default-toolchain stable
    # shellcheck disable=SC1091
    [ -f "$HOME/.cargo/env" ] && . "$HOME/.cargo/env"
else
    say "Ensuring Rust stable toolchain is up to date..."
    if command -v rustup >/dev/null 2>&1; then
        rustup update stable >/dev/null 2>&1 || true
    fi
fi

# 2. Ensure uv for isolated local User Clone Python environment
if ! command -v uv >/dev/null 2>&1; then
    say "Installing uv..."
    curl -LsSf https://astral.sh/uv/install.sh | sh
    export PATH="$HOME/.local/bin:$HOME/.cargo/bin:$PATH"
fi

# 3. Check git (required for parallel worktree Executors)
if ! command -v git >/dev/null 2>&1; then
    say "WARNING: git not found on PATH; install git for parallel worktree Executors."
fi

# 4. Build & install self-contained mochi binary (Clone scripts are embedded)
say "Installing mochi from $REPO_URL..."
cargo install --git "$REPO_URL" --force

# 5. Expose `mochi` in XDG ~/.local/bin (no sudo required, matches uv/pipx/modern CLIs)
mkdir -p "$HOME/.local/bin"
if [ -x "$HOME/.cargo/bin/mochi" ]; then
    ln -sf "$HOME/.cargo/bin/mochi" "$HOME/.local/bin/mochi"
    say "Linked $HOME/.local/bin/mochi -> $HOME/.cargo/bin/mochi"
fi
export PATH="$HOME/.local/bin:$HOME/.cargo/bin:$PATH"

# 6. Launch unified setup wizard (API key, Clone venv, RAG embedding model -> app data resources/)
if [ -r /dev/tty ] && [ -w /dev/tty ]; then
    say "Starting unified Mochi setup wizard..."
    mochi setup </dev/tty
else
    say "Installed mochi. Run 'mochi setup' interactively to finish configuration."
fi
