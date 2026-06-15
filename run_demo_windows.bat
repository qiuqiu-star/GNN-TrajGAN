@echo off
setlocal
call .venv\Scripts\activate.bat
set GNN_TRAJGAN_NUM_THREADS=1
python scripts\train.py --config configs\demo.yaml --variant full
if errorlevel 1 exit /b 1
echo Check the printed checkpoint path, then run scripts\evaluate.py with that path.
endlocal
