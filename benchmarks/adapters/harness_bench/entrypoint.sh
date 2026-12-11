#!/usr/bin/env bash
# Qihoo360/harness-bench OCI harness entrypoint contract for Mochi.
set -euo pipefail

: "${HARNESSBENCH_PROMPT:?}"
: "${HARNESSBENCH_CONFIG:?}"
: "${HARNESSBENCH_WORKSPACE:?}"
: "${HARNESSBENCH_STATE:?}"
: "${HARNESSBENCH_TRACE:?}"

export HOME="${HARNESSBENCH_STATE}/home"
export MOCHI_CONFIG_DIR="${HARNESSBENCH_STATE}/mochi-cfg"
export MOCHI_DATA_DIR="${HARNESSBENCH_STATE}/mochi-data"
mkdir -p "${HOME}" "${MOCHI_CONFIG_DIR}" "${MOCHI_DATA_DIR}" "${HARNESSBENCH_TRACE}"

if [[ -f "${HARNESSBENCH_CONFIG}" ]]; then
  cp "${HARNESSBENCH_CONFIG}" "${MOCHI_CONFIG_DIR}/config.json" || true
fi

prompt="$(<"${HARNESSBENCH_PROMPT}")"
model_flag=()
if [[ -n "${HARNESSBENCH_MODEL:-}" ]]; then
  model_flag=(--model "${HARNESSBENCH_MODEL}")
fi

set +e
mochi --workspace "${HARNESSBENCH_WORKSPACE}" --new run \
  --auto-spec \
  --no-sandbox \
  --max-turns "${MOCHI_BENCH_MAX_TURNS:-512}" \
  --metrics-out "${HARNESSBENCH_TRACE}/session-summary.json" \
  "${model_flag[@]}" \
  --task "${prompt}" \
  > >(tee "${HARNESSBENCH_TRACE}/stdout.log") \
  2> >(tee "${HARNESSBENCH_TRACE}/stderr.log" >&2)
status=$?
set -e

# Export native OpenAI Responses JSONL subconversation transcripts into Harness-Bench trajectory.jsonl
: > "${HARNESSBENCH_TRACE}/trajectory.jsonl"
find "${MOCHI_DATA_DIR}/projects" -type f -name '*.jsonl' 2>/dev/null | sort | while IFS= read -r f; do
  cat "${f}" >> "${HARNESSBENCH_TRACE}/trajectory.jsonl"
done

chmod -R a+rX "${HARNESSBENCH_WORKSPACE}" "${HARNESSBENCH_TRACE}" 2>/dev/null || true
exit "${status}"
