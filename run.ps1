#!/usr/bin/env pwsh
# 퀀트 모니터링 대시보드 런처 (PowerShell)
#   ./run.ps1                 기본 유니버스로 파이프라인 실행
#   ./run.ps1 <universe>      해당 유니버스로 실행 (예: ./run.ps1 kospi200)
#   ./run.ps1 dashboard       Streamlit 대시보드
#   ./run.ps1 test            테스트 (pytest)
# 추가 flag는 그대로 전달됩니다:  ./run.ps1 kospi200 --offline

param(
    [string]$Command = "",
    [Parameter(ValueFromRemainingArguments = $true)]
    [string[]]$Rest
)

Set-Location -LiteralPath $PSScriptRoot

$env:PYTHONUTF8 = "1"
$env:PYTHONIOENCODING = "utf-8"

switch -Regex ($Command) {
    '^(?i:dashboard)$' {
        uv run streamlit run src/quantdash/dashboard.py
        break
    }
    '^(?i:test)$' {
        uv run --extra dev pytest -q
        break
    }
    '^$' {
        uv run python scripts/run_pipeline.py @Rest
        break
    }
    '^-' {
        # 첫 인자가 flag(-로 시작) → 유니버스 생략, 기본 유니버스로 전달
        uv run python scripts/run_pipeline.py $Command @Rest
        break
    }
    default {
        uv run python scripts/run_pipeline.py --universe $Command @Rest
    }
}

exit $LASTEXITCODE
