#!/bin/sh
# Download and unzip the released JOODU checkpoints (joodu.zip, 30 MB, public Google Drive file
# from the README) into the directory given as $1 (default: ./models).
# scripts/download_model.sh uses gdown 4.7.1, which now fails with "Cannot retrieve the public
# link"; the direct drive.usercontent.google.com URL still works.
set -e
OUT=${1:-models}
mkdir -p "$OUT"
cd "$OUT"
curl -fL -o joodu.zip \
  'https://drive.usercontent.google.com/download?id=1AiOQyH32vkpx4QXhTcmc9m9QrhFL4Y5P&export=download&confirm=t'
unzip -o joodu.zip
