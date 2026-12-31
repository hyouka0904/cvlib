# 3-D scenes

A user prepares photos with cameras for a 3-D reconstruction, checks that the cameras fit, fixes the test photos in a snapshot, and scores pictures that
another program rendered.

## Sub-features

- `scene-make` makes a practice scene and shows cameras, points and surface.
- `scene-find` finds the cameras of photos with COLMAP, as a job.
- `scene-check` says whether cameras and photos fit.
- `scene-split` chooses test photos and freezes them in a snapshot.
- `scene-export` writes the scene for another program.
- `scene-score` scores rendered pictures against the test photos.
- `scene-view` turns two 3-D files together.

## How to get to it (user POV)

- GUI: `Data & labels` → card `3-D scenes` → `Make a practice scene`, `Add a scene`; `Compare` → `Evaluate an external model`; `/3d?path=FILE`.
- `cvlib scene …` in a terminal.

## Driving it with control.py

Preconditions: a fresh run. WebGL of the browser runs on the CPU.

- **Make a scene.** The check says `They fit`.
  ```bash
  B open /data
  B click --role button --name "Make a practice scene"
  B wait-url '/scenes/practice'
  B wait --css '[data-testid=shape3d][data-state=ready]' --timeout 90
  B wait --testid scene-check --has "They fit" --timeout 90
  B check --label "Show the real surface"
  B wait --css '[data-testid=shape3d][data-state=ready]' --timeout 90
  B screenshot scenes/scene
  ```
- **Choose the test photos and freeze.** Every fourth of 24 is for the test; the snapshot is `v1` and cannot be changed.
  ```bash
  B fill --label "Test: every N-th" --value 4
  B click --role button --name Apply --exact
  B wait --text "24 photos: 18 training, 6 test"
  B click --role button --name "Make a snapshot"
  B api /api/scenes/practice --get snapshots.*.name --is '["v1"]'
  B api '/api/scenes/practice?snapshot=v1' --get train --is 18
  B api '/api/scenes/practice?snapshot=v1' --get test --is 6
  ```
- **Export and score.** The test photos themselves score 100 dB, the best possible: that shows that the files are matched one to one.
  ```bash
  CLI scene export practice '{home}/exported'
  B open /compare
  B click --role button --name "Evaluate an external model"
  B select --css '#ex-task' --option novel_view
  B fill --css '#ex-file' --value '{home}/scenes/practice/images'
  B select --css '#ex-lpips' --option none
  B wait --css '#ex-data' --has "practice / v1"
  B click --role button --name "Check the files"
  B wait --role dialog --has "6 to score"
  B click --role button --name Evaluate --exact
  B wait-url '/experiments/\d+'
  B job 1
  B open /experiments/1
  B wait --testid report-PSNR --has 100
  B wait --testid report-SSIM --has 1
  ```
- **Find the cameras**, on a machine with COLMAP (`cvlib scene colmap` says so). The job ends with a scene of its own.
  ```sh
  CLI scene estimate '{home}/exported/images' --name found --queue
  B job 2
  B open /experiments/2
  B click --role link --name "Open the scene"
  B wait-url '/scenes/found'
  ```
- **Two files side by side.** Turning the wheel over the first zooms both.
  ```bash
  B open '/3d?path={home}/scenes/practice/mesh.ply&path={home}/scenes/practice/mesh.ply'
  B wait --css '[data-testid=shape3d][data-state=ready]' --nth 1 --timeout 90
  B screenshot scenes/near
  B wheel 1600 --testid shape3d --nth 0
  B screenshot scenes/far
  ```
- **Proof.** Look at the screenshots: both shapes are smaller in `scenes/far.png` than in `scenes/near.png`.

## Gotchas

- Finding the cameras of one's own photos needs COLMAP on the machine, so `replay` leaves these steps out. Without it the page says
  `COLMAP is missing.`; report that entry as not driven.
- LPIPS is switched off here because its network has to be downloaded.
