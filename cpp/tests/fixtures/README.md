# Test data for the C++ tracker

Written by the PYTHON implementation, so the C++ tests compare against it:

    python -c "from sentinel_x.parity import *; f = synthetic_frames(); \
      write_detections('cpp/tests/fixtures/synthetic_detections.txt', f); \
      write_tracks('cpp/tests/fixtures/synthetic_tracks_python.txt', run_tracker(f))"

`tests/test_parity_fixture.py` (pytest) checks that the Python tracker still
produces exactly these tracks, so a change on either side shows up in CI.
