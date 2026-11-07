@echo off
chcp 65001 >nul
echo ========================================================
echo DANG CAI DAT POSTGRESQL 16 TU DONG (PORT 5432)
echo Mat khau mac dinh cho user postgres se la: 123456
echo ========================================================

set INSTALLER="%TEMP%\WinGet\PostgreSQL.PostgreSQL.16.16.15-5\postgresql-16.15-5-windows-x64.exe"

if exist %INSTALLER% (
    echo Tim thay bo cai dat da tai san! Dang tien hanh cai dat...
    %INSTALLER% --mode unattended --unattendedmodeui minimal --superpassword 123456 --servicepassword 123456 --serverport 5432
) else (
    echo Dang tai va cai dat qua winget...
    winget install --id PostgreSQL.PostgreSQL.16 --accept-package-agreements --accept-source-agreements
)

echo.
echo ========================================================
echo HOAN TAT CAI DAT POSTGRESQL!
echo ========================================================
pause

