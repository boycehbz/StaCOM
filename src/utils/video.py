import cv2

import numpy as np

from utils.camera import (
    HeadlessRenderer, Meshes, load_clean_mesh, world_vertices, make_spheres, ContactSpheres)

class FadedContactSpheres(ContactSpheres):
    """Display-only radius transition; source valid mask remains binary."""
    def __init__(self, *args, radius_weights, **kwargs):
        self.radius_weights = np.asarray(radius_weights)
        self.base_radius = kwargs.get('radius', .035)
        super().__init__(*args, **kwargs)
        self.radius = self.base_radius * float(self.radius_weights[0])

    @ContactSpheres.current_frame_id.setter
    def current_frame_id(self, frame_id):
        ContactSpheres.current_frame_id.fset(self, frame_id)
        index = int(np.clip(frame_id, 0, len(self.radius_weights)-1))
        self.radius = self.base_radius * float(self.radius_weights[index])

def verify_video(path, expected_frames, fps, size):
    capture = cv2.VideoCapture(str(path))
    actual_fps = capture.get(cv2.CAP_PROP_FPS)
    count = 0
    while True:
        ok,frame = capture.read()
        if not ok:
            break
        assert frame.shape[:2] == (size[1],size[0]), frame.shape
        count += 1
    capture.release()
    if count == 0 or (expected_frames is not None and count != expected_frames) or abs(actual_fps-fps) > .01:
        raise RuntimeError(f'Video verification failed: {path}: {count}, {actual_fps}')
    return dict(decoded_frames=count, fps=actual_fps, size=list(size))
