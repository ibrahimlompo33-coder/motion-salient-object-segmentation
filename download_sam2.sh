#!/usr/bin/env bash
# Install SAM2 and fetch the checkpoint used by the pipeline.
set -e
pip install "git+https://github.com/facebookresearch/sam2.git"
mkdir -p checkpoints
curl -L -o checkpoints/sam2.1_hiera_large.pt \
  https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_large.pt
echo "SAM2 ready."
