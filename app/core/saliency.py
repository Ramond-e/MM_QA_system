"""Bottom-up saliency from intensity, color opponency, and orientation.

Candidate boxes are grouped from the resulting map.
"""

import cv2
import numpy as np


class SpatialSaliency:

    def __init__(self, n_roi=5):
        self.n_roi = n_roi

    def bottom_up(self, bgr):
        intensity, red_green, blue_yellow = self._channels(bgr)
        texture = self._norm(self._orientation(intensity))
        saliency = (
            0.5 * self._norm(self._multiscale_dog(intensity))
            + self._norm(self._multiscale_dog(red_green))
            + self._norm(self._multiscale_dog(blue_yellow))
            + 1.5 * texture
        )
        saliency = cv2.GaussianBlur(saliency, (9, 9), 0)
        saliency = saliency * self._border_window(saliency.shape[0], saliency.shape[1])
        saliency = saliency / (float(saliency.max()) + 1e-8)
        return saliency, self._group_objects(self._rois(saliency, texture), saliency.shape)

    def _channels(self, bgr):
        blue, green, red = cv2.split(bgr.astype(np.float32))
        intensity = (red + green + blue) / 3.0
        dark = intensity < 0.1 * (float(intensity.max()) + 1e-8)
        red = red.copy()
        green = green.copy()
        blue = blue.copy()
        red[dark] = 0.0
        green[dark] = 0.0
        blue[dark] = 0.0
        red_green = red - green
        blue_yellow = blue - (red + green) / 2.0
        return intensity, red_green, blue_yellow

    def _multiscale_dog(self, channel):
        acc = np.zeros(channel.shape[:2], np.float32)
        current = channel.astype(np.float32)
        width, height = channel.shape[1], channel.shape[0]
        for _ in range(6):
            if min(current.shape[:2]) < 12:
                break
            level = np.zeros(current.shape[:2], np.float32)
            for center, surround in ((3, 9), (5, 15)):
                level += self._dog(current, center, surround)
            acc += self._norm(cv2.resize(level, (width, height), interpolation=cv2.INTER_LINEAR))
            current = cv2.pyrDown(current)
        return acc

    def _dog(self, channel, center, surround):
        limit = int(min(channel.shape[:2]))
        center = self._fit_kernel(center, limit)
        surround = self._fit_kernel(surround, limit)
        if surround <= center:
            return np.zeros(channel.shape[:2], np.float32)
        narrow = cv2.GaussianBlur(channel, (center, center), 0)
        wide = cv2.GaussianBlur(channel, (surround, surround), 0)
        return cv2.absdiff(narrow, wide)

    def _orientation(self, gray):
        acc = np.zeros(gray.shape[:2], np.float32)
        source = gray.astype(np.float32)
        for theta in np.arange(0, np.pi, np.pi / 4):
            even = cv2.getGaborKernel((21, 21), 3, theta, 10, 0.5, 0, ktype=cv2.CV_32F)
            odd = cv2.getGaborKernel((21, 21), 3, theta, 10, 0.5, np.pi / 2, ktype=cv2.CV_32F)
            even_r = cv2.filter2D(source, cv2.CV_32F, even)
            odd_r = cv2.filter2D(source, cv2.CV_32F, odd)
            acc += np.sqrt(even_r * even_r + odd_r * odd_r)
        return acc

    def _border_window(self, height, width, margin=0.08):
        ys = np.linspace(0.0, 1.0, height, dtype=np.float32)[:, None]
        xs = np.linspace(0.0, 1.0, width, dtype=np.float32)[None, :]
        dy = np.minimum(ys, 1.0 - ys) / margin
        dx = np.minimum(xs, 1.0 - xs) / margin
        return np.clip(np.minimum(dx, dy), 0.0, 1.0).astype(np.float32)

    def _rois(self, saliency, texture):
        height, width = saliency.shape
        area = height * width
        thresh = float(saliency.mean() + 0.5 * saliency.std())
        mask = (saliency > thresh).astype(np.uint8) * 255
        kernel = np.ones((5, 5), np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        count, labels, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
        ranked = []
        for i in range(1, count):
            x, y, bw, bh, pixels = [int(v) for v in stats[i]]
            if bw < 8 or bh < 8:
                continue
            if pixels < 0.004 * area or pixels > 0.85 * area:
                continue
            x, y, bw, bh = self._tighten(saliency, labels, i, [x, y, bw, bh])
            mass = float(saliency[y:y + bh, x:x + bw].sum())
            grain = float(texture[y:y + bh, x:x + bw].mean())
            ranked.append((mass * (grain + 1e-3), [x, y, bw, bh]))
        ranked.sort(key=lambda item: item[0], reverse=True)
        kept = []
        for _, box in ranked:
            if all(self._iou(box, other) < 0.5 for other in kept):
                kept.append(box)
            if len(kept) >= self.n_roi:
                break
        if not kept:
            kept = [self._peak_box(saliency)]
        return kept

    def _tighten(self, saliency, labels, index, box):
        comp = labels == index
        values = saliency[comp]
        if values.size < 30:
            return box
        cut = float(np.percentile(values, 80))
        ys, xs = np.where(comp & (saliency >= cut))
        if xs.size < 30:
            return box
        x1, x2 = int(xs.min()), int(xs.max())
        y1, y2 = int(ys.min()), int(ys.max())
        bw, bh = x2 - x1 + 1, y2 - y1 + 1
        if bw < 16 or bh < 16:
            return box
        return [x1, y1, bw, bh]

    def _group_objects(self, boxes, shape):
        # Merge adjacent fragments. A box covering most of the frame must not absorb the objects inside it.
        if len(boxes) <= 1:
            return boxes
        height, width = shape[:2]
        area = float(height * width)
        short = min(height, width)
        margin = max(12, int(0.03 * short))
        seam = max(margin, int(0.16 * short))
        parent = list(range(len(boxes)))

        def find(i):
            while parent[i] != i:
                parent[i] = parent[parent[i]]
                i = parent[i]
            return i

        def gap(a, b):
            ax, ay, aw, ah = a
            bx, by, bw, bh = b
            dx = max(0, max(ax, bx) - min(ax + aw, bx + bw))
            dy = max(0, max(ay, by) - min(ay + ah, by + bh))
            return max(dx, dy)

        def vertical_seam(a, b):
            ax, ay, aw, ah = a
            bx, by, bw, bh = b
            overlap = min(ax + aw, bx + bw) - max(ax, bx)
            if overlap <= 0.5 * min(aw, bw):
                return None
            if ay + ah <= by:
                return by - (ay + ah)
            if by + bh <= ay:
                return ay - (by + bh)
            return None

        for i in range(len(boxes)):
            for j in range(i + 1, len(boxes)):
                parted = vertical_seam(boxes[i], boxes[j])
                if parted is not None and parted <= seam:
                    parent[find(j)] = find(i)
                    continue
                ai = float(boxes[i][2] * boxes[i][3])
                aj = float(boxes[j][2] * boxes[j][3])
                larger = max(ai, aj)
                smaller = max(min(ai, aj), 1.0)
                if larger > 3.0 * smaller and larger > 0.35 * area:
                    continue
                if gap(boxes[i], boxes[j]) <= margin:
                    parent[find(j)] = find(i)
        groups = {}
        for i in range(len(boxes)):
            groups.setdefault(find(i), []).append(i)
        objects = []
        pad = max(4, int(0.01 * min(height, width)))
        for members in groups.values():
            chosen = [boxes[i] for i in members]
            x1 = min(b[0] for b in chosen)
            y1 = min(b[1] for b in chosen)
            x2 = max(b[0] + b[2] for b in chosen)
            y2 = max(b[1] + b[3] for b in chosen)
            x1 = max(0, x1 - pad)
            y1 = max(0, y1 - pad)
            x2 = min(width, x2 + pad)
            y2 = min(height, y2 + pad)
            objects.append((min(members), [x1, y1, x2 - x1, y2 - y1]))
        objects.sort(key=lambda item: item[0])
        return [box for _, box in objects]

    def _peak_box(self, saliency):
        height, width = saliency.shape
        y, x = np.unravel_index(int(np.argmax(saliency)), saliency.shape)
        bw, bh = max(16, width // 4), max(16, height // 4)
        left = int(np.clip(int(x) - bw // 2, 0, max(0, width - 1)))
        top = int(np.clip(int(y) - bh // 2, 0, max(0, height - 1)))
        return [left, top, min(bw, width - left), min(bh, height - top)]

    def foveate(self, bgr, box):
        height, width = bgr.shape[:2]
        x, y, bw, bh = [int(v) for v in box]
        x = max(0, min(x, width - 1))
        y = max(0, min(y, height - 1))
        bw = max(1, min(bw, width - x))
        bh = max(1, min(bh, height - y))
        return bgr[y:y + bh, x:x + bw]

    @staticmethod
    def _fit_kernel(size, limit):
        largest = limit - 1 if limit % 2 == 0 else limit
        size = min(int(size), max(3, largest))
        if size % 2 == 0:
            size -= 1
        return max(3, size)

    @staticmethod
    def _iou(a, b):
        ax, ay, aw, ah = a
        bx, by, bw, bh = b
        x1, y1 = max(ax, bx), max(ay, by)
        x2 = min(ax + aw, bx + bw)
        y2 = min(ay + ah, by + bh)
        inter = max(0, x2 - x1) * max(0, y2 - y1)
        union = aw * ah + bw * bh - inter
        return inter / (union + 1e-8)

    @staticmethod
    def _norm(values):
        values = values.astype(np.float32, copy=False)
        return (values - values.min()) / (values.max() - values.min() + 1e-8)
