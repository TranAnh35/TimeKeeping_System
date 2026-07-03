# src/processing/tracker.py
"""
Face Tracking and Quality Filter module.
=========================================
Sử dụng Centroid Tracking và Laplacian/Brightness checks để:
- Tracking khuôn mặt theo track_id qua các frame.
- Lọc chất lượng khuôn mặt để chỉ giữ lại những ảnh crop tốt nhất.
- Tránh chạy Face Recognition trên ảnh mờ/tối/kích thước quá nhỏ.
"""
import cv2
import numpy as np
import time
from typing import Dict, Tuple, List, Optional


def is_good_face(face: np.ndarray, min_size: int = 60, min_blur: float = 50.0) -> Tuple[bool, float, float, float]:
    """
    Đánh giá chất lượng khuôn mặt dựa trên độ sáng, độ nhòe (blur) và kích thước.
    
    Args:
        face: BGR image crop của khuôn mặt
        min_size: Kích thước chiều rộng/cao tối thiểu (pixels)
        min_blur: Ngưỡng Laplacian variance (nhỏ hơn = mờ)
        
    Returns:
        (is_good, brightness, blur, score)
    """
    if face is None or face.size == 0:
        return False, 0.0, 0.0, 0.0
        
    h, w = face.shape[:2]
    if w < min_size or h < min_size:
        return False, 0.0, 0.0, 0.0
        
    gray = cv2.cvtColor(face, cv2.COLOR_BGR2GRAY)
    
    # 1. Đo độ sáng
    brightness = float(gray.mean())
    if brightness < 45.0 or brightness > 220.0:
        return False, brightness, 0.0, 0.0
        
    # 2. Đo độ nhòe (Laplacian variance)
    blur = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    if blur < min_blur:
        return False, brightness, blur, 0.0
        
    # 3. Tính điểm chất lượng (Quality Score)
    # Càng lớn và sắc nét càng tốt, độ sáng nằm gần mức 127
    size_score = min(w * h, 120 * 120) / (120 * 120)
    sharpness_score = min(blur, 300.0) / 300.0
    
    brightness_dev = abs(brightness - 127.0)
    brightness_score = max(0.0, 1.0 - (brightness_dev / 82.0))
    
    # Trọng số: 30% kích thước, 50% độ nét, 20% độ sáng
    quality_score = 0.3 * size_score + 0.5 * sharpness_score + 0.2 * brightness_score
    
    return True, brightness, blur, quality_score


class TrackedFace:
    """
    Lưu trữ thông tin của một khuôn mặt đang được track.
    """
    
    def __init__(self, track_id: int, box: List[int], current_time: float):
        self.track_id = track_id
        self.box = box  # [x, y, w, h]
        self.start_time = current_time
        self.last_seen = current_time
        
        # Danh sách các crop mặt tốt nhất dạng (score, image)
        self.crops: List[Tuple[float, np.ndarray]] = []
        
        # Trạng thái nhận diện
        self.recognized_label: Optional[str] = None
        self.recognized_distance: float = float('inf')
        self.is_recognized: bool = False
        self.is_unknown: bool = False
        self.is_logged: bool = False
        self.last_recognition_attempt: float = 0.0
        
    @property
    def duration(self) -> float:
        """Thời gian face xuất hiện trước camera (giây)."""
        return time.time() - self.start_time
        
    def add_crop(self, face_img: np.ndarray, score: float, max_crops: int = 3):
        """Thêm crop khuôn mặt vào danh sách, giữ lại các crop tốt nhất."""
        self.crops.append((score, face_img))
        # Sắp xếp giảm dần theo chất lượng score
        self.crops.sort(key=lambda x: x[0], reverse=True)
        # Giới hạn số lượng crops lưu lại
        if len(self.crops) > max_crops:
            self.crops = self.crops[:max_crops]


class FaceTracker:
    """
    Centroid Face Tracker đơn giản, tốc độ cực nhanh cho Pi 3.
    """
    
    def __init__(self, max_disappeared: int = 5, distance_threshold: float = 60.0):
        """
        Args:
            max_disappeared: Số frame bị mất dấu trước khi xóa track.
            distance_threshold: Khoảng cách centroid tối đa để khớp giữa 2 frame (pixels).
        """
        self.max_disappeared = max_disappeared
        self.distance_threshold = distance_threshold
        self.next_track_id = 0
        self.tracks: Dict[int, TrackedFace] = {}
        self.disappeared: Dict[int, int] = {}
        
    def _get_centroid(self, box: List[int]) -> Tuple[float, float]:
        x, y, w, h = box
        return (x + w / 2.0, y + h / 2.0)
        
    def update(self, detections: List[Dict], current_time: Optional[float] = None) -> Dict[int, TrackedFace]:
        """
        Cập nhật vị trí các face được detect vào danh sách tracking.
        
        Args:
            detections: List các detect kết quả từ UltraLightFaceDetector [{'box': [x,y,w,h], ...}]
            current_time: timestamp hiện tại
            
        Returns:
            Dict các track_id -> TrackedFace active
        """
        if current_time is None:
            current_time = time.time()
            
        # 1. Nếu không có detection nào trong frame hiện tại
        if len(detections) == 0:
            for track_id in list(self.tracks.keys()):
                self.disappeared[track_id] += 1
                if self.disappeared[track_id] > self.max_disappeared:
                    self._delete_track(track_id)
            return self.tracks
            
        # Tính centroids cho các detections hiện tại
        det_centroids = [self._get_centroid(det['box']) for det in detections]
        
        # 2. Nếu chưa có track nào đang active
        if len(self.tracks) == 0:
            for det in detections:
                self._register_track(det['box'], current_time)
            return self.tracks
            
        # 3. Khớp các detections với các tracks hiện có bằng Centroid Distance
        track_ids = list(self.tracks.keys())
        track_centroids = [self._get_centroid(self.tracks[tid].box) for tid in track_ids]
        
        # Tính ma trận khoảng cách Euclid
        D = np.zeros((len(track_centroids), len(det_centroids)))
        for i, tc in enumerate(track_centroids):
            for j, dc in enumerate(det_centroids):
                D[i, j] = np.linalg.norm(np.array(tc) - np.array(dc))
                
        # Khớp theo khoảng cách nhỏ nhất
        used_rows = set()
        used_cols = set()
        
        # Sắp xếp các chỉ số của D theo khoảng cách tăng dần
        indices = np.argsort(D.ravel())
        for idx in indices:
            row = idx // D.shape[1]
            col = idx % D.shape[1]
            
            if row in used_rows or col in used_cols:
                continue
                
            # Nếu vượt quá ngưỡng khoảng cách tối đa, không khớp
            if D[row, col] > self.distance_threshold:
                continue
                
            track_id = track_ids[row]
            self.tracks[track_id].box = detections[col]['box']
            self.tracks[track_id].last_seen = current_time
            self.disappeared[track_id] = 0
            
            used_rows.add(row)
            used_cols.add(col)
            
        # 4. Xử lý các track không được khớp (mất dấu)
        for row, track_id in enumerate(track_ids):
            if row not in used_rows:
                self.disappeared[track_id] += 1
                if self.disappeared[track_id] > self.max_disappeared:
                    self._delete_track(track_id)
                    
        # 5. Xử lý các detection mới chưa được khớp (thêm mới track)
        for col, det in enumerate(detections):
            if col not in used_cols:
                self._register_track(det['box'], current_time)
                
        return self.tracks
        
    def _register_track(self, box: List[int], current_time: float):
        self.tracks[self.next_track_id] = TrackedFace(self.next_track_id, box, current_time)
        self.disappeared[self.next_track_id] = 0
        self.next_track_id += 1
        
    def _delete_track(self, track_id: int):
        if track_id in self.tracks:
            del self.tracks[track_id]
        if track_id in self.disappeared:
            del self.disappeared[track_id]
            
    def reset(self):
        """Reset toàn bộ tracker."""
        self.tracks.clear()
        self.disappeared.clear()
        self.next_track_id = 0
