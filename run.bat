@echo off
REM 퀀트 모니터링 대시보드 런처 (Windows cmd)
REM   run.bat                 기본 유니버스로 파이프라인 실행
REM   run.bat ^<universe^>      해당 유니버스로 실행 (예: run.bat kospi200)
REM   run.bat dashboard       Streamlit 대시보드
REM   run.bat test            테스트 (pytest)
REM 추가 flag는 그대로 전달됩니다:  run.bat kospi200 --offline  /  run.bat --offline

cd /d "%~dp0"

set "PYTHONUTF8=1"
set "PYTHONIOENCODING=utf-8"

if /I "%~1"=="dashboard" goto :dashboard
if /I "%~1"=="test" goto :test
if "%~1"=="" goto :default
set "ARG1=%~1"
if "%ARG1:~0,1%"=="-" goto :passthrough
goto :universe

:dashboard
uv run streamlit run src/quantdash/dashboard.py
exit /b %errorlevel%

:test
uv run --extra dev pytest -q
exit /b %errorlevel%

:default
uv run python scripts/run_pipeline.py
exit /b %errorlevel%

:passthrough
REM 첫 인자가 flag(-로 시작) → 유니버스 생략, 기본 유니버스로 전달
uv run python scripts/run_pipeline.py %1 %2 %3 %4 %5 %6 %7 %8 %9
exit /b %errorlevel%

:universe
set "UNIV=%~1"
uv run python scripts/run_pipeline.py --universe %UNIV% %2 %3 %4 %5 %6 %7 %8 %9
exit /b %errorlevel%
