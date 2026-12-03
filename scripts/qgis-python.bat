@echo off
rem Run a Python script (or -c one-liner) with PyQGIS from the conda-forge "qgis" env.
rem   scripts\qgis-python.bat myscript.py [args...]
rem   scripts\qgis-python.bat -c "from qgis.core import Qgis; print(Qgis.version())"
setlocal
set "CONDA_ROOT=C:\Users\hhuma\miniforge3"
if not exist "%CONDA_ROOT%\Scripts\activate.bat" (
  echo [qgis-python] Miniforge not found at "%CONDA_ROOT%".
  exit /b 1
)
call "%CONDA_ROOT%\Scripts\activate.bat" qgis
set "PYTHONIOENCODING=utf-8"
python %*
