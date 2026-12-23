#!/bin/sh
set -eu
cd "$(dirname "$0")"
export PYTHONDONTWRITEBYTECODE=1
PYTHON=${PYTHON:-python3}
"$PYTHON" fetch_reference.py
"$PYTHON" experiment.py --fetch
"$PYTHON" evaluate_turns.py
"$PYTHON" wide.py
"$PYTHON" overlap.py
"$PYTHON" seam.py
"$PYTHON" confirm.py
"$PYTHON" section_data.py
"$PYTHON" validate.py
