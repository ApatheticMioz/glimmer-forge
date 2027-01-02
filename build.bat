@echo off
setlocal EnableExtensions
rem Usage: build.bat [dev-release] [extra cargo build args...]
rem Default: cargo build --release --locked
rem dev-release: cargo build --profile dev-release --locked
rem   (faster, no-LTO profile used by CI/release tests; still --locked)
rem Any remaining arguments are forwarded to cargo build verbatim,
rem except --locked: the invocations below already add it once, and
rem cargo rejects a repeated --locked ("the argument '--locked'
rem cannot be used multiple times"). Caller-supplied --locked tokens
rem are therefore dropped here instead of forwarded a second time.
if /i "%~1"=="dev-release" (
    set "DEV_RELEASE=1"
    shift
)
if exist "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat" (
    call "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat" >nul
)
if not defined CUDA_PATH set "CUDA_PATH=C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.1"
set "PATH=%CUDA_PATH%\bin;%USERPROFILE%\.cargo\bin;%PATH%"
cd /d "%~dp0"
set "FORWARDED="
:collect_args
if "%~1" equ "" goto :done_collect
if /i "%~1"=="--locked" goto :skip_arg
if defined FORWARDED (
    set "FORWARDED=%FORWARDED% %1"
) else (
    set "FORWARDED=%1"
)
:skip_arg
shift
goto :collect_args
:done_collect
if defined DEV_RELEASE (
    cargo build --profile dev-release --locked %FORWARDED%
) else (
    cargo build --release --locked %FORWARDED%
)
exit /b %ERRORLEVEL%
