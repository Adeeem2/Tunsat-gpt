@echo off
rem Targeted crawl: only the forum ids listed in data\target_forums.txt.
rem This is the original 50-forum conversational crawl. For the whole site use
rem run_crawl.cmd instead.
setlocal
cd /d "%~dp0"
set PYTHONIOENCODING=utf-8
if not exist data mkdir data
set LOG=data\crawl.log

echo [%date% %time%] run_crawl_forums start>>"%LOG%"

echo [%date% %time%] discovery start>>"%LOG%"
python -m scraper discover forum --forums-file data\target_forums.txt --delay 0.15 --jitter 0.1 --concurrency 8 --retries 6 >>"%LOG%" 2>&1
if errorlevel 1 (
  echo [%date% %time%] discovery failed>>"%LOG%"
  exit /b 1
)
echo [%date% %time%] discovery finished>>"%LOG%"

echo [%date% %time%] scrape start>>"%LOG%"
python -m scraper scrape --delay 0.15 --jitter 0.1 --concurrency 10 --retries 6 --max-pages-per-thread 50 --progress-every 50 >>"%LOG%" 2>&1
set CODE=%errorlevel%
echo [%date% %time%] scrape finished with code %CODE%>>"%LOG%"
exit /b %CODE%
