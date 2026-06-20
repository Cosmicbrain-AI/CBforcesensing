#!/usr/bin/env python3
"""Free-space data collection guidance (paper Appendix A.3).

Coverage procedure for the ~10 minute free-space dataset NEXT trains on:
  1. move each joint independently across its range of motion,
  2. then Cartesian-like motions involving multiple joints,
  3. repeat both slow and fast to capture velocity-dependent dynamics.

This is a stub recorder: wire your robot driver into record() to log
q, qdot, q_cmd, and motor current at 100 Hz, then save as .npz for train_next.py.
No external contact during collection.
"""
print(__doc__)
