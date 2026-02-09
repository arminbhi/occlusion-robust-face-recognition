import cv2

class FaceAligner:
    """Best-effort aligner.
    - If insightface is available: uses RetinaFace detection (FaceAnalysis).
    - Else: center-crop fallback (still runnable).
    """
    def __init__(self, input_size=128):
        self.input_size = input_size
        self.backend = "center_crop"
        self.app = None
        try:
            from insightface.app import FaceAnalysis
            self.app = FaceAnalysis(
                name="buffalo_l",
                providers=["CUDAExecutionProvider", "CPUExecutionProvider"],
            )
            self.app.prepare(ctx_id=0, det_size=(640, 640))
            self.backend = "insightface"
        except Exception:
            self.app = None
            self.backend = "center_crop"

    def align(self, bgr):
        if bgr is None:
            return None
        if self.backend == "insightface" and self.app is not None:
            try:
                faces = self.app.get(bgr)
                if faces:
                    faces = sorted(
                        faces,
                        key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]),
                        reverse=True,
                    )
                    x1, y1, x2, y2 = [int(v) for v in faces[0].bbox]
                    x1 = max(0, x1); y1 = max(0, y1)
                    x2 = min(bgr.shape[1]-1, x2); y2 = min(bgr.shape[0]-1, y2)
                    crop = bgr[y1:y2, x1:x2]
                    if crop.size > 0:
                        return cv2.resize(crop, (self.input_size, self.input_size), interpolation=cv2.INTER_AREA)
            except Exception:
                pass
        return self._center_crop(bgr)

    def _center_crop(self, bgr):
        h, w = bgr.shape[:2]
        s = min(h, w)
        y1 = (h - s) // 2
        x1 = (w - s) // 2
        crop = bgr[y1:y1+s, x1:x1+s]
        return cv2.resize(crop, (self.input_size, self.input_size), interpolation=cv2.INTER_AREA)
