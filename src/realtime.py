import os
import time
import torch
import numpy as np
import albumentations as A
from model import DETR
from utils.boxes import rescale_bboxes
from utils.setup import get_classes, get_colors
from utils.logger import get_logger

# Initialize logger
logger = get_logger("realtime")

# Global model variable
model = None
CLASSES = get_classes()
COLORS = get_colors()

# Transform pipeline
transforms = A.Compose([
    A.Resize(224, 224),
    A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    A.pytorch.ToTensorV2()  # <- use ToTensorV2 from albumentations.pytorch
])

def load_model():
    """
    Load DETR model globally
    """
    global model
    if model is not None:
        return

    logger.realtime("Loading DETR model...")
    model_path = "pretrained/4426_model.pt"

    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model file not found: {model_path}")

    try:
        model = DETR(num_classes=len(CLASSES))
        checkpoint = torch.load(model_path, map_location='cpu')
        if "model_state_dict" in checkpoint:
            model.load_state_dict(checkpoint["model_state_dict"])
        else:
            model.load_state_dict(checkpoint)
        model.eval()
        logger.realtime("Model loaded successfully")
    except Exception as e:
        logger.error(f"Failed to load model: {str(e)}")
        raise

def detect_signs(frame: np.ndarray) -> dict:
    """
    Run DETR model on a single frame and return predictions
    """
    global model
    if model is None:
        load_model()

    try:
        orig_h, orig_w = frame.shape[:2]

        transformed = transforms(image=frame)
        input_tensor = torch.unsqueeze(transformed['image'], dim=0)

        start_time = time.time()
        with torch.no_grad():
            outputs = model(input_tensor)
        inference_time = (time.time() - start_time) * 1000

        # Post-processing
        probs = outputs['pred_logits'].softmax(-1)[:, :, :-1]
        max_probs, max_classes = probs.max(-1)
        keep_mask = max_probs > 0.8

        batch_indices, query_indices = torch.where(keep_mask)
        if len(batch_indices) == 0:
            return {
                'text': 'No sign detected',
                'signs': [],
                'confidence': 0.0,
                'inference_time_ms': round(inference_time, 1)
            }

        bboxes = rescale_bboxes(outputs['pred_boxes'][batch_indices, query_indices, :], (orig_w, orig_h))
        classes = max_classes[batch_indices, query_indices]
        probas = max_probs[batch_indices, query_indices]

        detected_signs = []
        max_conf = 0.0
        for cls_idx_tensor, conf_tensor in zip(classes, probas):
            cls_idx = int(cls_idx_tensor.item())
            conf = float(conf_tensor.item())
            detected_signs.append(CLASSES[cls_idx])
            max_conf = max(max_conf, conf)

        return {
            'text': " ".join(detected_signs),
            'signs': detected_signs,
            'confidence': max_conf,
            'inference_time_ms': round(inference_time, 1)
        }

    except Exception as e:
        import traceback
        traceback.print_exc()
        return {'text': 'Error during detection', 'error': str(e)}
