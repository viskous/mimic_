"""Shared test doubles."""
import mimic_cv_pose as M


class FakeEngine:
    """Stands in for CvPoseEngine: finds a person on every frame, and 'runs the detector' on the first one."""

    def __init__(self, person=True):
        self.person, self.calls, self.ran_detector, self.tracked = person, 0, False, None

    def infer(self, frame, t=None):
        self.calls += 1
        self.ran_detector = self.calls == 1
        if not self.person:
            return M.CvResult()
        return M.CvResult([M.CvLandmark(0.5, 0.1 + i * 0.02, 0.0, 0.9) for i in range(33)],
                          [M.CvLandmark(0.0, i * 0.01, 0.0, 0.9) for i in range(33)])
