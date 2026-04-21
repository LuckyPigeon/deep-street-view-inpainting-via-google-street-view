"""
pipeline.py  [Phase 5]

End-to-end orchestration: fetch → segment → match → transfer → inpaint.
Also computes evaluation metrics when ground truth is available.

Metrics:
  SSIM / PSNR        — require ground truth (manual capture without obstacle)
  coverage_rate      — fraction of hole pixels filled by pixel_transfer.py
  reprojection_error — from MatchResult, indicates geometric alignment quality
"""

import numpy as np
from dataclasses import dataclass


@dataclass
class PipelineResult:
    output: np.ndarray
    coverage_rate: float
    reprojection_error: float
    ssim: float | None
    psnr: float | None


def run(
    lat: float,
    lng: float,
    target_heading: float,
    reference_headings: list[float],
    output_path: str | None = None,
) -> PipelineResult:
    raise NotImplementedError
