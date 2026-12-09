# Contributing to Mochi

Thank you for helping improve Mochi!

## Design Philosophy: Minimal & Engineered Depth

Mochi intentionally stays small, readable, and focused on its core innovations:

- **Keep files small and flat** (~100–250 lines per module in `src/`).
- **No DIY hacks where battle-tested crates belong** (e.g., `fastembed`, `sqlite-vec`, `blake3`, `ratatui`).
- **No feature bloat:** Every addition should strengthen Probe/Adapter verification, caching, RAG confidence gating, the 3-fail circuit breaker, Freehand execution, or MLX Clone integration.
- **Zero paid API calls in tests:** `cargo test` must run offline with zero live OpenRouter calls. All models configured in defaults and tests must preserve `:free` enforcement.
- **Isolated Python via `uv`:** Keep all Clone scripts inside `clone/` managed via `uv` (`clone/pyproject.toml`). Never require global `pip install`.

## Development Checks

Run both before opening a pull request:

```bash
cargo clippy --all-targets -- -D warnings
cargo test
```

For Python changes in `clone/`:

```bash
python3 -m py_compile clone/train_clone.py clone/serve_clone.py
```

## License

By contributing, you agree that your contributions will be licensed under the **GNU AGPL-3.0** license in [LICENSE](LICENSE).
