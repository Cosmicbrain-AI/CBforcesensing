"""FACTR 2: learning external force sensing for commodity robot arms.

Two components, reimplemented from arXiv:2606.12406:

  NEXT  (factr2.next)  estimates external joint torque without force sensors,
                        by learning free-space inverse dynamics and taking the
                        residual against measured motor torque.
  FIRST (factr2.first) uses that torque signal to label demonstrations into
                        free / pre-contact / contact phases and up-samples the
                        contact-relevant phases during behavior cloning.

NEXT and FIRST are fully implemented and runnable. Robot drivers, a DINOv3
image encoder, and dynamics models for the baselines are wired as adapters.
"""

__version__ = "0.1.0"
