#!/bin/sh
# Train models on first start if none are present, then run the given service.
set -e
if [ ! -f models/mip.joblib ]; then
  if [ -n "$CSV" ]; then python -m scripts.train --csv "$CSV" --fast --epochs 15; else python -m scripts.train --synthetic --fast --epochs 15; fi
fi
exec "$@"
