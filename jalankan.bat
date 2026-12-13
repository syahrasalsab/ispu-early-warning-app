@echo off
cd /d "%~dp0"
set PY=
py -3.13 --version >nul 2>nul && set PY=py -3.13
if not defined PY (py -3.12 --version >nul 2>nul && set PY=py -3.12)
if not defined PY (
  echo Memasang Python 3.13, jawab y bila ditanya...
  py install 3.13
  py -3.13 --version >nul 2>nul && set PY=py -3.13
)
if not defined PY (
  echo Python 3.13 belum terpasang. Buka Command Prompt, ketik: py install 3.13
  echo Lalu jalankan file ini lagi.
  pause
  exit /b
)
echo Memakai: %PY%
if exist venv\Scripts\python.exe (
  venv\Scripts\python.exe -c "import sys; sys.exit(0 if sys.version_info[:2] <= (3,13) else 1)" || (
    echo Folder venv lama memakai Python yang tidak cocok, dibuat ulang...
    rmdir /s /q venv
  )
)
if not exist venv %PY% -m venv venv
call venv\Scripts\activate
echo Memasang library, tunggu beberapa menit pada penggunaan pertama...
pip install -r requirements.txt
start "" cmd /c "timeout /t 8 >nul & start http://127.0.0.1:8000"
echo Aplikasi berjalan. Tutup jendela ini untuk menghentikan.
uvicorn app.main:app
pause
