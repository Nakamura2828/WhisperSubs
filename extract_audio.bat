REM TODO: can this be updpated to detect and change extension based on actual embedded audio format?
ffmpeg -i %1 -vn -c:a copy ./temp/audio.flac