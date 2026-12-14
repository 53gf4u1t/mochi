#!/usr/bin/env sh
set -eu

REPO_URL="${MOCHI_REPO_URL:-https://github.com/53gf4u1t/mochi}"

say() { printf '[mochi-install] %s\n' "$*"; }

# 1. Ensure Rust toolchain (1.85+ / edition 2024)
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

# 3. Ensure git (runtime requirement for project init, parallel worktree Executors, and fast-path branches)
if ! command -v git >/dev/null 2>&1; then
    say "Installing git..."
    if command -v apt-get >/dev/null 2>&1; then
        (sudo apt-get update -qq && sudo apt-get install -y -qq git) || (apt-get update -qq && apt-get install -y -qq git) || true
    elif command -v dnf >/dev/null 2>&1; then
        (sudo dnf install -y -q git) || (dnf install -y -q git) || true
    elif command -v pacman >/dev/null 2>&1; then
        (sudo pacman -S --noconfirm --needed git) || (pacman -S --noconfirm --needed git) || true
    elif command -v apk >/dev/null 2>&1; then
        (sudo apk add --no-cache git) || (apk add --no-cache git) || true
    elif command -v zypper >/dev/null 2>&1; then
        (sudo zypper --non-interactive install git) || (zypper --non-interactive install git) || true
    elif command -v brew >/dev/null 2>&1; then
        brew install git || true
    elif command -v xcode-select >/dev/null 2>&1; then
        xcode-select --install || true
    fi
fi
if ! command -v git >/dev/null 2>&1; then
    say "ERROR: git is required to install and run Mochi. Install git and re-run this script." >&2
    exit 1
fi

# 4. Clone repo, prepare OpenTUI native library, and build self-contained mochi binary
TMP_DIR="$(mktemp -d)"
trap 'rm -rf "$TMP_DIR"' EXIT
say "Cloning $REPO_URL..."
git clone --depth 1 "$REPO_URL" "$TMP_DIR/mochi"
say "Preparing OpenTUI native library..."
export OPENTUI_LIB_DIR="$TMP_DIR/mochi/.opentui-lib"
bash "$TMP_DIR/mochi/scripts/setup-opentui.sh"
say "Building & installing mochi..."
cargo install --path "$TMP_DIR/mochi" --locked --force

# 5. Expose `mochi` in XDG ~/.local/bin (no sudo required, matches uv/pipx/modern CLIs)
mkdir -p "$HOME/.local/bin"
if [ -x "$HOME/.cargo/bin/mochi" ]; then
    ln -sf "$HOME/.cargo/bin/mochi" "$HOME/.local/bin/mochi"
    say "Linked $HOME/.local/bin/mochi -> $HOME/.cargo/bin/mochi"
fi
export PATH="$HOME/.local/bin:$HOME/.cargo/bin:$PATH"

# 6. Launch unified setup wizard (providers, models, search, Clone venv, RAG embedding model)
if [ -r /dev/tty ] && [ -w /dev/tty ]; then
    say "Starting unified Mochi setup wizard..."
    mochi setup </dev/tty
else
    say "Installed mochi. Run 'mochi setup' interactively to finish configuration."
fi
