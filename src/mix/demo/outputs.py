"""Public model weights and filenames shared by the video export commands."""
from mix.paths import ROOT

RELEASE_CONTACT = ROOT / 'data/contact_best.pkl'
RELEASE_MOTION = ROOT / 'data/hoi_best.pkl'

MOTION_VIDEO = 'motion.mp4'
CONTACT_VIDEO = 'stacom_contacts.mp4'
TRAJECTORY_VIDEO = 'object_trajectory.mp4'
