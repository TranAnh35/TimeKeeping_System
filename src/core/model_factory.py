# src/model_factory.py
"""
Factory module đơn giản để tạo detector và recognizer.
Tự động chọn model phù hợp (INT8 cho Pi, Float32 cho PC).

Usage:
    from src.model_factory import create_detector, create_recognizer
    
    detector = create_detector()
    recognizer = create_recognizer()
"""
import os
import sys
import platform

# Detect platform
IS_PI = platform.system() == "Linux" and os.path.exists("/proc/device-tree/model")

# Model paths
# INT8 (cho Pi)
DETECTION_MODEL_INT8 = "models/detection/version-RFB-320_int8_without_postprocessing.tflite"
RECOGNITION_MODEL_INT8 = "models/recognition/MobileFaceNet_int8.tflite"

# Float32 (cho PC/Windows)
DETECTION_MODEL_FLOAT32 = "models/detection/version-RFB-320_without_postprocessing.tflite"
RECOGNITION_MODEL_FLOAT32 = "models/recognition/MobileFaceNet.tflite"

DEFAULT_DB_PATH = "face_db.pkl"


def create_detector(model_path=None, conf_threshold=0.6):
    """
    Tạo Face Detector.
    
    Args:
        model_path: Đường dẫn model (None = auto-detect)
        conf_threshold: Ngưỡng confidence
        
    Returns:
        UltraLightFaceDetector instance
    """
    try:
        from ..detect.detect import UltraLightFaceDetector
    except ImportError:
        from src.detect.detect import UltraLightFaceDetector
    
    if model_path is None:
        # Auto-select based on platform
        if IS_PI:
            model_path = DETECTION_MODEL_INT8
        else:
            model_path = DETECTION_MODEL_FLOAT32
            
    # Fallback if float32 not found
    if not os.path.exists(model_path) and not IS_PI:
        print(f"[Detector] Float32 model not found at {model_path}, falling back to INT8")
        model_path = DETECTION_MODEL_INT8
    
    print(f"[Detector] Model: {model_path}")
    return UltraLightFaceDetector(model_path=model_path, conf_threshold=conf_threshold)


def create_recognizer(model_path=None, db_path=None):
    """
    Tạo Face Recognizer.
    
    Args:
        model_path: Đường dẫn model (None = auto-detect)
        db_path: Đường dẫn database (None = default)
        
    Returns:
        FaceRecognizer instance
    """
    try:
        from ..recognition.recognition import FaceRecognizer
    except ImportError:
        from src.recognition.recognition import FaceRecognizer
    
    if model_path is None:
        # Auto-select based on platform
        if IS_PI:
            model_path = RECOGNITION_MODEL_INT8
        else:
            model_path = RECOGNITION_MODEL_FLOAT32
            
    # Fallback if float32 not found
    if not os.path.exists(model_path) and not IS_PI:
        print(f"[Recognizer] Float32 model not found at {model_path}, falling back to INT8")
        model_path = RECOGNITION_MODEL_INT8
        
    if db_path is None:
        db_path = DEFAULT_DB_PATH
    
    print(f"[Recognizer] Model: {model_path}")
    print(f"[Recognizer] Database: {db_path}")
    return FaceRecognizer(model_path=model_path, db_path=db_path)


if __name__ == "__main__":
    print("=" * 50)
    print(f"Model Factory - Platform: {'Pi' if IS_PI else 'PC'}")
    print("=" * 50)
    
    detector = create_detector()
    recognizer = create_recognizer()
    
    print(f"\nRecognizer embedding dim: {recognizer._embedding_dim}")
    print("✅ Factory OK")
