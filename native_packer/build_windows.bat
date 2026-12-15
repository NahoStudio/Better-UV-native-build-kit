@echo off
setlocal enabledelayedexpansion
set "SCRIPT_DIR=%~dp0"
set "SRC1=%SCRIPT_DIR%better_uv_pack_core.cpp"
set "SRC2=%SCRIPT_DIR%better_uv_pack_vulkan.cpp"
set "BIN_DIR=%SCRIPT_DIR%..\better_uv\bin"
set "OUT_DLL=%BIN_DIR%\better_uv_pack_win_x64.dll"
if not exist "%BIN_DIR%" mkdir "%BIN_DIR%"

where cl >nul 2>&1
if %ERRORLEVEL% NEQ 0 (
    set "VSWHERE=%ProgramFiles(x86)%\Microsoft Visual Studio\Installer\vswhere.exe"
    if exist "!VSWHERE!" (
        for /f "usebackq tokens=*" %%i in (`"!VSWHERE!" -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath`) do set "VS_PATH=%%i"
        if defined VS_PATH if exist "!VS_PATH!\VC\Auxiliary\Build\vcvars64.bat" call "!VS_PATH!\VC\Auxiliary\Build\vcvars64.bat" >nul
    )
)
where cl >nul 2>&1
if %ERRORLEVEL% EQU 0 (
    cl /nologo /O2 /Oi /Ot /GL /std:c++17 /EHsc /MD /DBUV_PACK_EXPORTS /LD "%SRC1%" "%SRC2%" /Fe:"%OUT_DLL%" /link /LTCG
    if !ERRORLEVEL! EQU 0 (
        del /q "%SCRIPT_DIR%better_uv_pack_core.obj" "%SCRIPT_DIR%better_uv_pack_vulkan.obj" >nul 2>&1
        del /q "%BIN_DIR%\better_uv_pack_win_x64.exp" "%BIN_DIR%\better_uv_pack_win_x64.lib" >nul 2>&1
        goto :OK
    )
)
where g++ >nul 2>&1
if %ERRORLEVEL% EQU 0 (
    g++ -O3 -std=c++17 -shared -DBUV_PACK_EXPORTS -pthread "%SRC1%" "%SRC2%" -o "%OUT_DLL%" -static-libgcc -static-libstdc++ -Wl,-Bstatic -lwinpthread -Wl,-Bdynamic
    if !ERRORLEVEL! EQU 0 goto :OK
)
echo [ERROR] No C++ compiler found. Push to GitHub to build via GitHub Actions!
pause
exit /b 1
:OK
echo [SUCCESS] Built %OUT_DLL% (C++17 CPU + Dynamic Vulkan GPU!)
pause
