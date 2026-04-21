# streetview_inpaint

Removes obstacles (vehicles) from Google Street View images by leveraging
background information visible in adjacent-angle frames, with AI inpainting
as a fallback for residual holes.

## Pipeline overview

```
data_loader.py      — fetch frames from Street View API, cache to disk
projection.py       — equirectangular ↔ perspective, K matrix, rotation matrix
segmentation.py     — YOLOv8-seg obstacle masks
matching.py         — LightGlue feature matching → rotation matrix R
depth.py            — ZoeDepth metric depth estimation
pixel_transfer.py   — warp reference pixels into target frame holes  ★ core
inpainting.py       — LaMa inpainting for residual holes
pipeline.py         — end-to-end orchestration + evaluation metrics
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

# 3. Run
python pipeline.py
```

## .env format

```
GOOGLE_MAPS_API_KEY=your_key_here
```
