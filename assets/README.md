# Assets

Robot models for the baselines live here (nothing is bundled; these are
hardware-specific):

- A URDF for `PinocchioDynamics` or an MJCF for `MuJoCoDynamics`, used by the
  FILIC and disturbance-observer baselines. The AgileX Piper URDF is at
  github.com/agilexrobotics/agx_arm_urdf; the paper uses an identified Franka
  model for the Franka and the manufacturer URDF for the Piper.

NEXT and FIRST do not need any robot model. The model-based code here is only
for reproducing the baselines NEXT is compared against.
