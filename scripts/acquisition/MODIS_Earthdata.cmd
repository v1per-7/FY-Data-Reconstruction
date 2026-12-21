@echo off
setlocal
title FY-3C - Earthdata TOKEN - MODIS 061
pushd "%~dp0..\.."
"tmp\modis_env\Scripts\python.exe" -B -X utf8 -u "scripts\acquisition\fy3c_modis.py" download
popd
pause
