@echo off
setlocal EnableDelayedExpansion

REM ============================================================================
REM XApply - Windows Batch Equivalent of Makefile
REM Usage: xapply.bat install && xapply.bat login && xapply.bat run
REM ============================================================================

if not defined PYTHON_VERSION set "PYTHON_VERSION=3.12"
if not defined VENV set "VENV=.venv"
if not defined PORT set "PORT=8000"

REM Parse optional KEY=VALUE arguments (e.g., PORT=8001 HOST=0.0.0.0 SITE=linkedin URL=...)
:parse_args
if "%~1"=="" goto after_args
echo %~1 | findstr /R "^[A-Za-z_][A-Za-z0-9_]*=" >nul
if not errorlevel 1 (
    for /f "tokens=1* delims==" %%A in ("%~1") do (
        set "%%A=%%B"
        if /i "%%A"=="TARGET" set "CMD=%%B"
    )
) else (
    if not defined CMD set "CMD=%~1"
)
shift
goto parse_args

:after_args
if not defined CMD set "CMD=help"

set "BIN=%VENV%\Scripts"
set "PY=%BIN%\python.exe"
set "PIP=%BIN%\pip.exe"

set "HAS_UV=0"
where uv >nul 2>&1
if not errorlevel 1 set "HAS_UV=1"

goto target_%CMD% 2>nul
if errorlevel 1 (
    echo Unknown target: %CMD%
    echo.
    goto target_help
)
exit /b 0

REM ----------------------------------------------------------------------------
:target_help
echo Available targets:
echo   help             Show available targets
echo   venv             Create the virtual environment (uv if available, else venv)
echo   deps             Install Python dependencies
echo   browsers         Download Playwright Chromium (PDF rendering + fallback browser)
echo   env              Create .env from .env.example if it does not exist
echo   dirs             Create output_resumes and logs directories
echo   install          Full setup: venv, deps, browsers, .env, smoke test
echo   login            Open the persistent browser so you can log in to LinkedIn once (LinkedIn only)
echo   scan             Preview what the configured sources would find (applies to nothing)
echo   scan-save        Scan and write the URLs to jobs.txt
echo   models           List the models the current provider offers
echo   settings         Show the settings in force and where each came from
echo   settings-reset   Forget the settings saved from the dashboard, back to .env
echo   companies        Show the company board tokens and count their open roles
echo   run              Run the pipeline in assisted mode (you click Submit)
echo   run-auto         Run the pipeline with AUTO_SUBMIT (bot clicks Submit)
echo   analyze          Dry-run one posting: xapply.bat analyze URL=https://www.linkedin.com/jobs/view/123/
echo   serve            Start the web dashboard. Override with: xapply.bat serve PORT=8001 HOST=0.0.0.0
echo   ui               Alias for serve
echo   dev              Dashboard with autoreload: restarts itself when you edit code or the UI
echo   gmail-login      Sign in to Gmail once, so applications can be sent from it
echo   import-portfolio Pull projects and skills from your portfolio into profile.json
echo   signin           Sign in to any site once: xapply.bat signin SITE=linkedin
echo   db-init          Create the SQLite schema
echo   check            Byte-compile and import-check every module
echo   test             Run the offline test-suite
echo   clean            Remove caches (keeps DB, resumes and browser session)
echo   reset            DANGER: remove venv, DB, generated resumes, logs and browser session
exit /b 0

REM ----------------------------------------------------------------------------
:target_venv
if exist "%VENV%\pyvenv.cfg" exit /b 0
if "%HAS_UV%"=="1" (
    uv venv --python %PYTHON_VERSION% %VENV%
) else (
    python -m venv %VENV%
)
exit /b %errorlevel%

REM ----------------------------------------------------------------------------
:target_deps
call :target_venv || exit /b 1
if "%HAS_UV%"=="1" (
    uv pip install --python "%PY%" -r requirements.txt
) else (
    "%PY%" -m pip install --upgrade pip && "%PY%" -m pip install -r requirements.txt
)
exit /b %errorlevel%

REM ----------------------------------------------------------------------------
:target_browsers
call :target_deps || exit /b 1
"%PY%" -m playwright install chromium
exit /b %errorlevel%

REM ----------------------------------------------------------------------------
:target_env
if not exist ".env" (
    if exist ".env.example" (
        copy /y ".env.example" ".env" >nul
    ) else (
        echo Warning: .env and .env.example not found.
    )
)
if exist ".env" (
    findstr /R /C:"^GEMINI_API_KEY=." ".env" >nul
    if errorlevel 1 echo ^>^> Add your GEMINI_API_KEY to .env before running
)
exit /b 0

REM ----------------------------------------------------------------------------
:target_dirs
if not exist "output_resumes" mkdir "output_resumes"
if not exist "logs" mkdir "logs"
exit /b 0

REM ----------------------------------------------------------------------------
:target_install
call :target_deps || exit /b 1
call :target_browsers || exit /b 1
call :target_env || exit /b 1
call :target_dirs || exit /b 1
call :target_check || exit /b 1
echo.
echo Setup complete. Next steps:
echo   1. Edit profile.json with your real profile
echo   2. xapply.bat serve      web dashboard: scan boards, apply, review (no login needed)
echo      or xapply.bat scan    preview postings in the terminal
echo      or xapply.bat run     assisted mode in the terminal
echo   3. xapply.bat login      only if you want the LinkedIn source
exit /b 0

REM ----------------------------------------------------------------------------
:target_login
call :target_dirs || exit /b 1
"%PY%" main.py login
exit /b %errorlevel%

REM ----------------------------------------------------------------------------
:target_scan
call :target_dirs || exit /b 1
"%PY%" main.py discover
exit /b %errorlevel%

REM ----------------------------------------------------------------------------
:target_scan-save
call :target_dirs || exit /b 1
"%PY%" main.py discover --save jobs.txt
exit /b %errorlevel%

REM ----------------------------------------------------------------------------
:target_models
"%PY%" main.py models
exit /b %errorlevel%

REM ----------------------------------------------------------------------------
:target_settings
"%PY%" main.py settings
exit /b %errorlevel%

REM ----------------------------------------------------------------------------
:target_settings-reset
"%PY%" main.py settings --reset
exit /b %errorlevel%

REM ----------------------------------------------------------------------------
:target_companies
"%PY%" main.py companies --probe
exit /b %errorlevel%

REM ----------------------------------------------------------------------------
:target_run
call :target_dirs || exit /b 1
"%PY%" main.py run
exit /b %errorlevel%

REM ----------------------------------------------------------------------------
:target_run-auto
call :target_dirs || exit /b 1
"%PY%" main.py run --auto-submit
exit /b %errorlevel%

REM ----------------------------------------------------------------------------
:target_analyze
call :target_dirs || exit /b 1
"%PY%" main.py analyze --url "%URL%"
exit /b %errorlevel%

REM ----------------------------------------------------------------------------
:target_serve
call :target_dirs || exit /b 1
set "_PORT=8000"
if defined PORT set "_PORT=%PORT%"
if defined HOST (
    "%PY%" main.py serve --host %HOST% --port %_PORT%
) else (
    "%PY%" main.py serve --port %_PORT%
)
exit /b %errorlevel%

REM ----------------------------------------------------------------------------
:target_ui
goto target_serve

REM ----------------------------------------------------------------------------
:target_gmail-login
call :target_dirs || exit /b 1
"%PY%" main.py login gmail
exit /b %errorlevel%

REM ----------------------------------------------------------------------------
:target_import-portfolio
call :target_dirs || exit /b 1
"%PY%" main.py import-portfolio
exit /b %errorlevel%

REM ----------------------------------------------------------------------------
:target_signin
call :target_dirs || exit /b 1
"%PY%" main.py login %SITE%
exit /b %errorlevel%

REM ----------------------------------------------------------------------------
:target_dev
call :target_dirs || exit /b 1
set "DEV_HOST=127.0.0.1"
if defined HOST set "DEV_HOST=%HOST%"
echo   XApply dev server on http://%DEV_HOST%:%PORT%
"%PY%" -m uvicorn asgi:app --host %DEV_HOST% --port %PORT% --reload ^
  --reload-include=*.py --reload-include=*.html --reload-include=*.css ^
  --reload-exclude=.browser_profile/* --reload-exclude=logs/* ^
  --reload-exclude=output_resumes/* --reload-exclude=%VENV%/* ^
  --reload-exclude=*.db --reload-exclude=*.pdf --reload-exclude=*.png ^
  --reload-exclude=settings.local.json --reload-exclude=__pycache__/*
exit /b %errorlevel%

REM ----------------------------------------------------------------------------
:target_db-init
"%PY%" main.py init-db
exit /b %errorlevel%

REM ----------------------------------------------------------------------------
:target_check
call :target_deps || exit /b 1
"%PY%" -m compileall -q . || exit /b 1
"%PY%" -c "import config, models, database, llm, ai_agent, resume_builder, browser_bot, appliers, job_search, discovery, pipeline, reports, api, main; print('imports OK')"
exit /b %errorlevel%

REM ----------------------------------------------------------------------------
:target_test
call :target_deps || exit /b 1
"%PY%" -m pytest -q tests
exit /b %errorlevel%

REM ----------------------------------------------------------------------------
:target_clean
for /d /r "." %%D in (__pycache__) do (
    if exist "%%D" rmdir /s /q "%%D"
)
if exist ".pytest_cache" rmdir /s /q ".pytest_cache"
exit /b 0

REM ----------------------------------------------------------------------------
:target_reset
call :target_clean
if exist "%VENV%" rmdir /s /q "%VENV%"
if exist "applications.db" del /f /q "applications.db"
if exist "output_resumes\*.pdf" del /f /q "output_resumes\*.pdf"
if exist "logs\*.log" del /f /q "logs\*.log"
if exist ".browser_profile" rmdir /s /q ".browser_profile"
if exist "settings.local.json" del /f /q "settings.local.json"
exit /b 0