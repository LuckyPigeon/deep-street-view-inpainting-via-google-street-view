# streetview_inpaint

Removes obstacles (vehicles) from Google Street View images by using
background visible from neighbouring panoramas along the street
(different camera positions), with AI inpainting as a fallback for
residual holes.

Design and maths: `MILESTONE.md`. Phase plan and status: `Implementation_Plan.md`.

## Pipeline overview

```
src/data_loader.py      — fetch frames + metadata from Street View API, cache to disk
src/projection.py       — K matrix, camera rotation, equirect ↔ perspective
src/segmentation.py     — YOLOv8-seg obstacle masks
src/matching.py         — SuperPoint + LightGlue → relative pose
src/depth.py            — ZoeDepth metric depth estimation
src/pixel_transfer.py   — warp reference pixels into target frame holes  ★ core
src/inpainting.py       — LaMa inpainting for residual holes
src/pipeline.py         — end-to-end orchestration + evaluation metrics
```

## Setup

```bash
# 1. Clone and install dependencies
pip install -r requirements.txt
pip install git+https://github.com/cvg/LightGlue.git
pip install git+https://github.com/isl-org/ZoeDepth.git

# 2. Set up API key
cp .env.example .env
# Edit .env and fill in GOOGLE_MAPS_API_KEY

# 3. Run (from the repo root)
python -m src.pipeline
```

## .env format

```
GOOGLE_MAPS_API_KEY=your_key_here
```
