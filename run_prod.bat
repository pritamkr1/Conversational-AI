@echo off
REM ── Resonance production server on Windows (waitress, NOT gunicorn) ──
call venv\Scripts\activate.bat
waitress-serve --listen=0.0.0.0:5000 --threads=8 server:app
