# Snake Game

A minimal classic Snake implementation using plain HTML/CSS/JS.

## Run

Direct run:

- Double-click `index.html` in `F:\贪吃蛇`.

Optional local server run:

```powershell
python -m http.server 8000
```

Then open: `http://localhost:8000/index.html`

## Controls

- Keyboard: Arrow keys or `W/A/S/D`
- Pause/Resume: `Space` or `Pause` button
- Restart: `Restart` button
- Mobile: on-screen direction buttons

## Manual Verification Checklist

- Snake moves one grid cell per tick and keeps moving in current direction.
- Arrow keys and `W/A/S/D` change direction (cannot instantly reverse into itself).
- Eating food increases score by 1 and snake length grows by 1.
- Food always spawns on an empty cell (never inside the snake).
- Hitting wall ends the game and shows game-over overlay.
- Hitting self ends the game and shows game-over overlay.
- Pause freezes movement; resume continues.
- Restart resets score and board while keeping best score.
## Research Experiment Setup (SimCore + LOND-DRS)

This repo includes orchestration scripts under `experiments/simcore_lond_drs`.

External upstream repos are intentionally not committed. Clone them with:

```powershell
powershell -ExecutionPolicy Bypass -File scripts/setup_external_repos.ps1
```
