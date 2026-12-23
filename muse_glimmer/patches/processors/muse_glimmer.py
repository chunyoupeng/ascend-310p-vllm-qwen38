# SPDX-License-Identifier: Apache-2.0
"""Expose the v0.34-compatible Muse Glimmer processors under the PR path.

v0.34 splits tokenization from media processing. Unlike the original PR's
raw image tensors, its ViT takes flat patches plus {image,video}_grid_thw.
Use the released 5.19 processors to honor processor_config.json (including
the 256-token video budget) and avoid sampling video frames a second time.
"""

from transformers import (
    MuseGlimmerImageProcessor,
    MuseGlimmerProcessor,
    MuseGlimmerVideoProcessor,
)

__all__ = [
    "MuseGlimmerImageProcessor",
    "MuseGlimmerProcessor",
    "MuseGlimmerVideoProcessor",
]
