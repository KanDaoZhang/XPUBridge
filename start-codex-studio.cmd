@echo off
setlocal EnableExtensions DisableDelayedExpansion
pushd "%~dp0" || exit /b 1
set "studio_cli=%APPDATA%\npm\codex-studio.cmd"
if not exist "%studio_cli%" for %%I in (codex-studio.cmd) do set "studio_cli=%%~$PATH:I"
if not exist "%studio_cli%" goto :missing_cli
set "CODEX_HOME=%USERPROFILE%\.codex-studio"
if not exist "%CODEX_HOME%\config.toml" goto :missing_config
for %%F in (CODEX_STUDIO_HANDOFF.md pyproject.toml benchmarks\benchmark_report.json dist\milestone-2\pytest.txt) do (
    if not exist "%%F" (
        echo Missing handoff file: %%F
        goto :failed
    )
)
if /i "%~1"=="--check" goto :check
if not "%~1"=="" goto :usage
call "%studio_cli%" -C "%CD%" -c model_provider=studio "Read CODEX_STUDIO_HANDOFF.md in this workspace. Follow its first-turn checks, then reply in Chinese."
set "studio_status=%ERRORLEVEL%"
goto :done

:check
echo Workspace: %CD%
echo Studio launcher: %studio_cli%
echo Studio config: %CODEX_HOME%\config.toml
call "%studio_cli%" --version
set "studio_status=%ERRORLEVEL%"
goto :done

:usage
echo Usage: start-codex-studio.cmd [--check]
goto :failed
:missing_cli
echo Cannot find codex-studio.cmd in the npm directory or on PATH.
goto :failed
:missing_config
echo Cannot find the Studio config at "%CODEX_HOME%\config.toml".
:failed
set "studio_status=1"
:done
popd
exit /b %studio_status%
