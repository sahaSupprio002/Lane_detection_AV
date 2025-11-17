import cv2
import numpy as np
import torch
from torchvision import transforms

# Load pre‑trained LaneNet model (placeholder, you must download weights)
# For example from the GitHub repo: MaybeShewill‑CV/lanenet‑lane‑detection :contentReference[oaicite:2]{index=2}
model = torch.hub.load('MaybeShewill-CV/lanenet-lane-detection','lanenet', pretrained=True)
model.eval()

preprocess = transforms.Compose([
    transforms.ToPILImage(),
    transforms.Resize((256, 512)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485,0.456,0.406], std=[0.229,0.224,0.225])
])

def detect_lanes_deep(frame):
    img = preprocess(frame).unsqueeze(0)  # batch size 1
    with torch.no_grad():
        output = model(img)  # this will vary depending on model API
    # ‑ Assume output is a segmentation mask of lanes
    mask = output.squeeze().cpu().numpy() > 0.5
    # overlay mask on frame
    color_mask = np.zeros_like(frame)
    color_mask[mask] = [0,255,0]
    overlay = cv2.addWeighted(frame, 0.8, color_mask, 0.2, 0)
    return overlay

#cap = cv2.VideoCapture(r"C:\Users\amits\Desktop\vision\Lane Detection Test Video 01.mp4")
cap = cv2.VideoCapture(r"C:\Users\amits\Desktop\vision\Lane detection ｜ Object detection.mp4")
while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break
    result = detect_lanes_deep(frame)
    cv2.imshow("LaneNet Deep Lane Detection", result)
    if cv2.waitKey(1)==ord('q'):
        break
cap.release()
cv2.destroyAllWindows()
