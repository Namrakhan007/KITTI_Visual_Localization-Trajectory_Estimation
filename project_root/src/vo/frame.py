"""Frame container: image, keypoints, descriptors, pose"""

class Frame:
    def __init__(self, idx, img):
        self.idx = idx
        self.img = img
        self.kps = None
        self.desc = None
        self.pose = None
