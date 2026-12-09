#!/bin/sh
# waits for the last frame, then encodes the pacing cut and measures the file itself
cd /content/megascale-world/py
until [ "$(cat ../logs/cut5_0.log ../logs/cut5_1.log | grep -c 'MASTER DONE')" = 2 ]; do sleep 5; done
date -u; ls ../frames | wc -l
python3 encode.py ../out/film_cut5.mp4 2>&1 | tail -3
F=../out/film_cut5.mp4; date -u; ls -la $F
ffprobe -v error -count_frames -show_entries stream=codec_name,width,height,r_frame_rate,nb_read_frames,duration,sample_rate,channels -of default=nw=1 $F
echo "decode errors:"; ffmpeg -v error -i $F -f null - 2>&1 | head
ffmpeg -nostats -i $F -af ebur128=peak=true -vn -f null - 2>&1 | grep -E "^ +(I|LRA|Peak):"
ffmpeg -v error -y -i $F ../out/film_audio.wav
python3 chk.py ../out/film_audio.wav 2>/dev/null | head -1; python3 blows.py ../out/film_audio.wav
echo FINISH5 DONE
