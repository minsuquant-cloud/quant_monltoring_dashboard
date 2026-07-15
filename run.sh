#!/usr/bin/env bash
# 퀀트 모니터링 대시보드 런처 (Unix-like: Linux/macOS)
#   ./run.sh                 기본 유니버스로 파이프라인 실행
#   ./run.sh <universe>      해당 유니버스로 실행 (예: ./run.sh kospi200)
#   ./run.sh dashboard       Streamlit 대시보드
#   ./run.sh test            테스트 (pytest)
# 추가 flag는 그대로 전달됩니다:  ./run.sh kospi200 --offline
set -euo pipefail
cd "$(dirname "$0")"

export PYTHONUTF8=1
export PYTHONIOENCODING=utf-8

cmd="${1:-}"
case "$cmd" in
  dashboard)
    exec uv run streamlit run src/quantdash/dashboard.py
    ;;
  test)
    exec uv run --extra dev pytest -q
    ;;
  "")
    exec uv run python scripts/run_pipeline.py
    ;;
  -*)
    # 첫 인자가 flag(-로 시작) → 유니버스 생략, 기본 유니버스로 전달
    exec uv run python scripts/run_pipeline.py "$@"
    ;;
  *)
    shift
    exec uv run python scripts/run_pipeline.py --universe "$cmd" "$@"
    ;;
esac
