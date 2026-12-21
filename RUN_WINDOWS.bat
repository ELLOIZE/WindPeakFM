@echo off
setlocal
pushd "%~dp0"
set "PYTHONUTF8=1"
set "PYTHONUNBUFFERED=1"
set "PY=.venv\Scripts\python.exe"
if exist "%PY%" goto install
py -3.11 -m venv .venv
if not errorlevel 1 goto install
py -3.12 -m venv .venv
if not errorlevel 1 goto install
python -c "import sys; assert (3,10) <= sys.version_info[:2] <= (3,12)"
if errorlevel 1 goto python_error
python -m venv .venv
if errorlevel 1 goto python_error
:install
if exist ".venv\windpeak_ready" goto gpu
"%PY%" -m pip install --upgrade pip
if errorlevel 1 goto fail
"%PY%" -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cu126
if errorlevel 1 goto fail
"%PY%" -m pip install -r requirements.txt
if errorlevel 1 goto fail
echo ready>".venv\windpeak_ready"
:gpu
"%PY%" -c "import torch; print('torch',torch.__version__,'CUDA',torch.version.cuda); assert torch.cuda.is_available(), 'No CUDA GPU. Check NVIDIA driver.'; print(torch.cuda.get_device_name(0))"
if errorlevel 1 goto fail
"%PY%" check.py cuda
if errorlevel 1 goto fail
if /I "%~1"=="check" goto done
if /I "%~1"=="smoke" goto smoke
if /I "%~1"=="benchmark" goto bench
if /I "%~1"=="validation" goto validation
if /I "%~1"=="full" goto full
if not "%~1"=="" goto fail
if exist "runs\benchmark.json" goto full
"%PY%" -u benchmark.py --device cuda
if errorlevel 1 goto fail
:full
"%PY%" -u run.py --device cuda
if errorlevel 1 goto fail
echo Full results: runs\full\RESULTS.md
goto done
:smoke
"%PY%" -u run.py --device cuda --smoke
if errorlevel 1 goto fail
goto done
:validation
"%PY%" -u run.py --device cuda --validate-only
if errorlevel 1 goto fail
goto done
:bench
"%PY%" -u benchmark.py --device cuda
if errorlevel 1 goto fail
:done
echo Completed successfully.
popd
if "%~1"=="" pause
exit /b 0
:python_error
echo Install 64-bit Python 3.11 with the Python launcher from python.org.
:fail
echo Execution stopped. See the error above and README.md.
popd
pause
exit /b 1
