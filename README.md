# Background Removal with DeepLabV3

This project demonstrates background removal from images using a **DeepLabV3-ResNet50** segmentation model.  
It trains a model to separate foreground objects from the background using custom image-mask pairs.

---

## Features
- Uses **DeepLabV3 with ResNet50** backbone (pretrained on COCO).
- Trains on custom dataset of images + masks.
- Outputs binary masks for background removal.
- Includes visualization of loss/accuracy curves and predictions.
