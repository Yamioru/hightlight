@echo off
chcp 65001 >nul
cd /d "%~dp0"

set "PYTHONPATH=%CD%\src"
set "PYTHONIOENCODING=utf-8"

powershell -NoProfile -Command "try { $r=Invoke-WebRequest -UseBasicParsing -TimeoutSec 1 http://127.0.0.1:8765/api/health; if ($r.StatusCode -eq 200) { exit 0 } } catch {}; exit 1" >nul 2>&1
if not errorlevel 1 (
    start "" "http://127.0.0.1:8765"
    exit /b 0
)

start "" /min powershell -NoProfile -WindowStyle Hidden -Command "$deadline=(Get-Date).AddSeconds(60); while ((Get-Date) -lt $deadline) { try { $r=Invoke-WebRequest -UseBasicParsing -TimeoutSec 1 http://127.0.0.1:8765/api/health; if ($r.StatusCode -eq 200) { Start-Process 'http://127.0.0.1:8765'; exit } } catch {}; Start-Sleep -Milliseconds 500 }"

echo Запускаю Highlight...
echo Это окно можно свернуть, но не закрывайте во время работы.
echo.
py -3 -m highlight ui --no-browser --port 8765

echo.
echo Highlight завершился или не смог запуститься.
echo Проверьте сообщение об ошибке выше.
pause
