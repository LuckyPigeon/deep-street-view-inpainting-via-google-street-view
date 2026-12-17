# streetview_inpaint

Removes obstacles (vehicles) from street-level images by using
background visible from neighbouring capture points along the street
(different camera positions), with AI inpainting as a fallback for
residual holes.

Data sources: openly licensed street-level imagery from Mapillary
(CC BY-SA 4.0) and your own photos. Google Street View is not used
(its terms do not allow storing or altering its imagery).

Design and maths: `MILESTONE.md`. Phase plan and status: `Implementation_Plan.md`.

## Pipeline overview

```
src/data_loader.py      — Mapillary images + metadata (cached) and local photos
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

# 2. Set up the Mapillary token
cp .env.example .env
# Edit .env and fill in MAPILLARY_ACCESS_TOKEN

# 3. Run (from the repo root)
python -m src.pipeline
```

## .env format

```
MAPILLARY_ACCESS_TOKEN=your_token_here
```

Get a token at https://www.mapillary.com/dashboard/developers.

## Attribution

Images from Mapillary are licensed under CC BY-SA 4.0. Keep the
`attribution` of every frame with any image or result you share, and
release images derived from Mapillary imagery under the same licence.
