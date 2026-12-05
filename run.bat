@echo off
REM ==============================================================================
REM Waffle Audio — One-Click Install & Run Script (Windows)
REM ==============================================================================
setlocal enabledelayedexpansion
cd /d "%~dp0"

echo.
echo ===================================================
echo   WAFFLE AUDIO — Voice-to-Voice AI Assistant (CLI)
echo ===================================================
echo.

where uv >nul 2>nul
if %ERRORLEVEL% neq 0 (
    echo [1/3] Error: 'uv' package manager not found.
    echo Please install uv via a verified package manager before continuing:
    echo   winget install --id=astral-sh.uv -e
    echo   or see https://docs.astral.sh/uv/getting-started/installation/
    exit /b 1
) else (
    echo [1/3] uv package manager found.
)

echo [2/3] Synchronizing Python environment...
uv sync
if %ERRORLEVEL% neq 0 (
    echo Error: uv sync failed.
    exit /b %ERRORLEVEL%
)

set "SETUP_REQUESTED=0"
set "HAS_VOICE_FLAG=0"
set "FORWARD_ARGS="

for %%A in (%*) do (
    if "%%~A"=="--setup" (
        set "SETUP_REQUESTED=1"
    ) else (
        if "%%~A"=="--trigger-mode" (
            echo [Trigger Mode] Active: Assistant will only respond when 'Hey ASSISTANT_NAME' is spoken.
        )
        if "%%~A"=="--voice" (
            set "HAS_VOICE_FLAG=1"
        )
        set "FORWARD_ARGS=!FORWARD_ARGS! %%A"
    )
)

if "!SETUP_REQUESTED!"=="1" (
    echo.
    echo [Setup] Launching interactive configuration setup...
    uv run python setup.py --force
) else if not exist ".env" (
    echo.
    echo [Setup] Launching interactive configuration setup...
    uv run python setup.py
)

set "SELECTED_VOICE="

REM Check if cloned voices exist when --voice was not already passed
if "!HAS_VOICE_FLAG!"=="0" if exist "cloned_voices\*.safetensors" (
    echo.
    echo Available Cloned Voices:
    echo   [0] Default voice
    set /a idx=0
    for %%F in ("cloned_voices\*.safetensors") do (
        set /a idx+=1
        set "fname=%%~nF"
        echo   [!idx!] !fname! ^(cloned^)
        set "voice_!idx!=!fname!"
    )
    set "choice="
    set /p "choice=Would you like to use a cloned voice for your assistant? [0-!idx!, default: 0]: "
    if defined choice (
        echo(!choice!| findstr /r "^[1-9][0-9]*$" >nul
        if !ERRORLEVEL! equ 0 (
            if defined voice_!choice! (
                call set "SELECTED_VOICE=%%voice_!choice!%%"
                echo Using cloned voice: !SELECTED_VOICE!
            )
        )
    )
)

echo.
echo [3/3] Launching Waffle Audio CLI...
if defined SELECTED_VOICE (
    uv run python -m services.conversation.cli !FORWARD_ARGS! --voice "!SELECTED_VOICE!"
) else (
    uv run python -m services.conversation.cli !FORWARD_ARGS!
)
