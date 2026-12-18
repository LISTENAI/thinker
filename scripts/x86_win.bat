@echo off
setlocal
set "SCRIPT_DIR=%~dp0"
for %%I in ("%SCRIPT_DIR%..") do set "ROOT_DIR=%%~fI"
if "%BUILD_DIR%"=="" set "BUILD_DIR=%ROOT_DIR%\build-win64"
if "%BUILD_TYPE%"=="" set "BUILD_TYPE=Release"
if "%THINKER_TARGET_PLATFORM%"=="" set "THINKER_TARGET_PLATFORM=VENUSA"
if exist "%BUILD_DIR%" rmdir /s /q "%BUILD_DIR%"
cmake -S "%ROOT_DIR%" -B "%BUILD_DIR%" -G "Visual Studio 17 2022" -A x64 -DCMAKE_BUILD_TYPE=%BUILD_TYPE% -DTHINKER_SHARED_LIB=ON -DTHINKER_TARGET_PLATFORM=%THINKER_TARGET_PLATFORM% -DTHINKER_TARGET_CHECK=ON -DTHINKER_PARAM_CHECK=%THINKER_PARAM_CHECK% -DTHINKER_RUNTIME_CHECK=%THINKER_RUNTIME_CHECK%
if errorlevel 1 exit /b %errorlevel%
cmake --build "%BUILD_DIR%" --config %BUILD_TYPE% --parallel %BUILD_JOBS%
exit /b %errorlevel%
