@echo off
setlocal enabledelayedexpansion

echo ============================================================
echo   Better UV Native Packer - Windows x64 Build Script
echo ============================================================
echo.

set "SCRIPT_DIR=%~dp0"
set "SRC=%SCRIPT_DIR%better_uv_pack_core.cpp"
set "BIN_DIR=%SCRIPT_DIR%..\better_uv\bin"
set "OUT_DLL=%BIN_DIR%\better_uv_pack_win_x64.dll"

if not exist "%BIN_DIR%" mkdir "%BIN_DIR%"

REM --- Option 1: Try MSVC cl.exe (auto-locate Visual Studio via vswhere) ---
where cl >nul 2>&1
if %ERRORLEVEL% NEQ 0 (
    set "VSWHERE=%ProgramFiles(x86)%\Microsoft Visual Studio\Installer\vswhere.exe"
    if exist "!VSWHERE!" (
        for /f "usebackq tokens=*" %%i in (`"!VSWHERE!" -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath`) do (
            set "VS_PATH=%%i"
        )
        if defined VS_PATH (
            if exist "!VS_PATH!\VC\Auxiliary\Build\vcvars64.bat" (
                echo [INFO] Found Visual Studio at "!VS_PATH!"
                call "!VS_PATH!\VC\Auxiliary\Build\vcvars64.bat" >nul
            )
        )
    )
)

where cl >nul 2>&1
if %ERRORLEVEL% EQU 0 (
    echo [BUILD] Compiling with MSVC cl.exe (O2 / C++17)...
    cl /nologo /O2 /Oi /Ot /GL /std:c++17 /EHsc /MD /DBUV_PACK_EXPORTS /LD "%SRC%" /Fe:"%OUT_DLL%" /link /LTCG
    if !ERRORLEVEL! EQU 0 (
        del /q "%SCRIPT_DIR%better_uv_pack_core.obj" >nul 2>&1
        del /q "%BIN_DIR%\better_uv_pack_win_x64.exp" >nul 2>&1
        del /q "%BIN_DIR%\better_uv_pack_win_x64.lib" >nul 2>&1
        goto :BUILD_OK
    )
)

REM --- Option 2: Try MinGW-w64 g++ ---
where g++ >nul 2>&1
if %ERRORLEVEL% EQU 0 (
    echo [BUILD] Compiling with MinGW g++ (O3 / C++17 / static runtime)...
    g++ -O3 -std=c++17 -shared -DBUV_PACK_EXPORTS -pthread "%SRC%" -o "%OUT_DLL%" -static-libgcc -static-libstdc++ -Wl,-Bstatic -lwinpthread -Wl,-Bdynamic
    if !ERRORLEVEL! EQU 0 goto :BUILD_OK
)

echo.
echo [ERROR] No C++ compiler found (MSVC or MinGW g++).
echo         Install "Visual Studio Build Tools" (Desktop development with C++)
echo         OR push this folder to GitHub to compile automatically via GitHub Actions!
pause
exit /b 1

:BUILD_OK
echo.
echo [SUCCESS] Built: %OUT_DLL%
echo.
REM Rebuild better_uv-v3.0.0.zip automatically using PowerShell if available
powershell -NoProfile -Command "Compress-Archive -Path '%SCRIPT_DIR%..\better_uv\*' -DestinationPath '%SCRIPT_DIR%..\better_uv-v3.0.0-windows.zip' -Force" >nul 2>&1
if %ERRORLEVEL% EQU 0 (
    echo [ZIP READY] Created: %SCRIPT_DIR%..\better_uv-v3.0.0-windows.zip
    echo             Install directly in Blender 5.0+: Edit - Preferences - Get Extensions - Install from Disk...
)
echo.
pause
