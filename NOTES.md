# THE FILM (working title: PUSH)
World in permanent night. A ladybug pushes over a domino her own size. Each domino topples one 1.5x bigger
(1.2 cm -> 39 km, 38 of them) through moss, garden, village, city, mountains, cloud, until the last one hits the
slab (86 km) that has been hiding the sun. The night was only its shadow. It falls; morning comes in; we dive with the light
back down through every scale to the ladybug, who feels the sun and flies.
- Struck dominoes' pips light up gold. The slab is double-blank; the sun is its pip.
- Out in darkness, home in light. No cuts in the chain.
- World is self-similar about origin (the ladybug): domino i at r=C*h_i, azimuth kappa*i (log spiral).
# TECH
- Own OptiX path tracer (src/dev.cu, src/rt.cpp), Python scene (py/). Vendor denoiser weights not available (download denied): own denoiser.
# CLOCK
start 06:14 UTC. VM dies ~22:45 UTC. Master render must start by ~16:00, deliver by ~21:00.

# STATE (updated 21:04 UTC, after revision 3)
film.mp4 = 1920x1080, 30 fps, 71.73 s, 2152 frames, H.264 + AAC 320k, 148 MB (same file as out/film_cut5.mp4). Everything is on py/clock.py (film time -> scene time).
## Pipeline, in order
1. src/build.sh            -> dev.optixir + librt.so (path tracer)
2. py/mkset.py N prefix    -> cache/dn/*.npz training pairs; py/dn.py 60000 -> cache/dn.pt (the film's own denoiser)
3. py/master.py            -> frames/%05d.npy, denoised scene-linear HDR. Resumable; SHARD/NSH env split it across processes
4. py/sound.py             -> out/sound.wav (all synthesised). py/chk.py measures strike onsets, py/seesound.py plots it. I cannot hear it.
5. py/encode.py OUT.mp4    -> grade, opening exposure lift, grain, fade, encode, mux
## Checks
- py/scan.py 1: every frame against its neighbours (finds flashes). py/sync.py: picture/sound sync from film.mp4 only. py/sheet.py: contact sheets.
- py/serve.py + py/r.py: persistent look server for quick tests.
## Fixed late, worth knowing
- Lens rises above the slab's shadow during the silence: the sun disc is switched off until scene 98.4 s.
- Terrain rings now go down to microns at one resolution (a 0.4 mm hole at the origin showed sky).
- Struck pips snap on in 0.06 s (were 0.25 s): light lands with the blow.
## Revision 3, pacing (James: "It's beautiful but a tiny bit drawn out?")
Agreed. In the 107.1 s cut the same event (a blow) repeated from 11 to 64 s while the wait between blows grew from 0.5 to 4.2 s, so the film slowed down exactly where it should tighten. The dive (11.5 s), the homecoming (6.5 s) and the tail after the eclipse (4.6 s) also ran long. Kept their breath: the silence when the slab refuses, the light climbing it, sun to landing (3.1 s, unchanged), takeoff to eclipse (4.5 s, unchanged).
- CLOCK (py/clock.py): WAIT = seconds between blows, set directly: about 0.5-0.8 through garden, city and cliffs, then 0.9 up to 2.65 for the last ones, because size needs time. Film seconds, old -> new: first push 3.05 -> 2.12, first topple 6.2 -> 5.3, slab struck 64.2 -> 38.5, sun 76.9 -> 48.4, home 91.5 -> 59.7, eclipse 102.5 -> 68.2, end 107.1 -> 71.7. No scene was removed, it is still one take.
- clock.amb(t): medusae, wings, waves and lamps run on film time through the fast stretch, so only the chain and camera speed up. It returns to scene time at the slab strike, under the shake.
- REUSE: joins are solved to whole frames. clock.reuse(f) gives the cut-4 frame that is exactly right (2x homecoming = every second one). 775 frames kept, 1377 rendered. Joins at 277, 1439, 1591, 1785, 1858, 1879.
- SOUND (sound.py): retimed to the new events; plucks, ostinato and roll choose their subdivision from the wait; blows ring only as long as the wait allows; a short dip before each blow and a lift on it (hit/under/br_). _up() asserts that level curves have keys in order. py/blows.py measures each blow over the bed before it.
- Checked on the delivered file: full decode, no errors, 2152 frames; -13.9 LUFS, LRA 9.5, true peak -1.6 dBFS; strike sounds within 3 ms of plan; scan.py flags strikes, sunburst, landing, eclipse and final fade, nothing at the joins; clip.py 32 184 1 = 0 clipping frames (revision 1 still holds). sync.py: median 8 ms, 33 of 38 within 40 ms; I decoded the other five (15, 16, 17, 22, 38): the light lands within about a frame of the blow in four, and 38 is the slab, which does not light.
- I cannot hear the sound or watch in real time. The pacing was judged from timings, motion per frame and frame sheets.
- py/finish5.sh = encode and file checks in one go. The takeoff wing note below now applies to about frames 1878-1959.
## Revision 2 (James: "do its best to ensure the completed video has the highest viral potential possible")
What I saw wrong in the 119 s cut: first topple only at 8 s; strikes slowed down as dominoes grew; three space strikes shared one framing; the slab "gave" with nothing visible for 7 s; the landing went unnoticed; several stretches were murky and the sunrise sky read brown.
- CLOCK (py/clock.py): first push 4.3 -> 3.05 s, first topple 8.0 -> 6.2 s, back half of the chain runs at 1.45x, the slab's fall at up to 2.35x. Start and cruise speed are solved so both joins are whole frames (53 and 371): clock.reuse(f) gives the revision-1 frame that is still exactly right. 1383 frames kept, 1830 rendered (136 of them twice).
- OPENING LIGHT (scene.py, bo=): key and warm rim on her are 2.5x and 7x stronger until the first topple. Contact fix from revision 1 untouched: clip.py 60 212 1 = 0 clipping frames.
- SPACE (cam.py keys 62.5-77.2): swoops down to see the giants fall side-on, then back behind the chain. shot.py ux[12] keeps the sea from mirroring a sun we have not been given yet. ux[26]<0 eases the lit air as the lens leaves the slab's shadow (was a one-frame pop).
- THE SLAB SPLITS (domino.h style 6, scene.climb/crackglow, ux[28]): the push arrives as light and cracks the slab from foot to crown, then it falls. Camera pulled back so all of it is in frame.
- THE LANDING (media.h, shot.py ux[24]>=2): a wall of cloud runs out from the impact and under the lens; we dive through it. Lens kick in cam.finish.
- GRADE (encode.look, post.finish): edge-aware shadow lift, contrast against haze, golden burst when the sun breaks, warmer dive and ending. All from stored HDR: re-encoding takes about a minute.
- SOUND (sound.py): retimed to events. New: low-string ostinato and drums under the second half, a roll into the slab strike, crackle climbing with the light, a hit when the slab is fully lit, the air of the landing passing over.
- Checked on the delivered file: full decode, 3213 frames; -14.2 LUFS, LRA 8.9, true peak -1.7 dBFS; strike sounds within 4 ms of plan; scan.py flags only strikes, the sunrise and the eclipse, nothing at the joins. sync.py: 31 of 38 strikes within 40 ms. In the previous encode of the same frames it was 32, and I traced the six outliers: the meter was picking up camera motion or shake; in five the light starts within about a frame of the strike, strike 23 is ambiguous.
- I cannot hear the sound or watch in real time. I judged it from measurements, spectrograms and frames.
- Takeoff frames are the same renders as before, 371 frames earlier (the wing note below now applies to 2907-2988).
## Revision 1 (James: "the bug's face goes into the domino at the beginning")
- Only frames 106-279 (3.5-9.3 s) were re-rendered. Everything else is the same cached HDR; the audio stream is byte-identical to the previous cut.
- Cause: her body ran on a fixed path that surged 0.17 domino heights on the last push, while the wood at head height moves about 0.03. Her front feet were also posed pointing into the face.
- Fix: py/world.py effort()/xlim()/_G, active only for scene time T_A..T_B (5.60-11.55). Her skull and mouthparts stop at the real, tilting back face; _G is the gap between forehead and wood. py/bug.py pose() has fold= (antennae pinned back) and face= (hands flat on the wood); defaults leave every other shot as it was.
- The original path _x still drives footsteps (sound.py), focus (cam.py) and planting (populate.py). Do not edit it: it would move plants and audio.
- py/clip.py FIRST LAST [STEP]: clipping meter, every ladybug vertex against domino 0 with the shutter open, mid and closed. Opening now: 0 frames clip while she is in view (was every frame from 116).
- Left alone on purpose, outside the note (clip.py numbers, shutter mid): head 0.03 mm into domino 0 at frames 3053-3076, one foot 0.1 mm at 3201-3208, and at takeoff (28 frames in 3278-3359) a beating wing passes through domino 0. In the two takeoff frames I decoded (3300, 3330) that is a blur behind her body and I could not see it.
## Kept
out/film_cut4.mp4 = the 107.1 s cut (revision 2). cache/pre_cut5/ = all sources, dev.optixir and sound.wav before revision 3. frames_cut4/ = all 3213 of its frames (kept ones are hard links into frames/).
out/film_cut3.mp4 = the 119 s cut with only the ladybug fix (revision 1). cache/pre_viral/ = all sources before revision 2. frames_rev1/ = its frames (files shared with frames/ are hard links). frames_old4/ = frames replaced during revision 2.
To bundle the repo you need src/, py/, cache/dn.pt, NOTES.md, film.mp4 (src/build.sh also needs the OptiX headers in third_party/optix-dev). frames*/ are tens of GB and can be rendered again.
out/film_cut2.mp4 = the cut James reviewed. frames_old3/ = the replaced frames 106-279. cache/pre_fix/ = world.py and bug.py before revision 1.
out/workprint1.mp4, out/workprint2.mp4, out/film_cut1.mp4 (first full cut). frames_old*/ = superseded frames.
