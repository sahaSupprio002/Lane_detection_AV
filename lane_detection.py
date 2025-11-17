import cv2
import numpy as np

# -----------------------------
# Global variables for smoothing
# -----------------------------
left_history = []
right_history = []
history_length = 5  # frames for temporal smoothing

# -----------------------------
# Helper functions
# -----------------------------
def make_line_points(y1, y2, slope, intercept):
    x1 = int((y1 - intercept) / slope)
    x2 = int((y2 - intercept) / slope)
    return x1, y1, x2, y2

def average_lane_line_weighted(lines, frame_height, y_top_ratio=0.75):
    slopes, intercepts, weights = [], [], []
    y_min, y_max = float('inf'), 0
    for line in lines:
        x1, y1, x2, y2 = line[0]
        if x2 - x1 == 0:
            continue
        slope = (y2 - y1) / (x2 - x1)
        if abs(slope) < 0.3:
            continue
        intercept = y1 - slope * x1
        length = np.sqrt((y2 - y1)**2 + (x2 - x1)**2)
        slopes.append(slope * length)
        intercepts.append(intercept * length)
        weights.append(length)
        y_min = min(y_min, y1, y2)
        y_max = max(y_max, y1, y2)
    if len(weights) == 0:
        return None
    slope_avg = sum(slopes) / sum(weights)
    intercept_avg = sum(intercepts) / sum(weights)

    # Clip lines to reduce X crossing
    y_max = min(y_max, frame_height)
    y_min = max(y_min, int(frame_height * y_top_ratio))
    return make_line_points(y_max, y_min, slope_avg, intercept_avg)

def smooth_line(history):
    if len(history) == 0:
        return None
    x1 = int(np.mean([l[0] for l in history]))
    y1 = int(np.mean([l[1] for l in history]))
    x2 = int(np.mean([l[2] for l in history]))
    y2 = int(np.mean([l[3] for l in history]))
    return x1, y1, x2, y2

def fill_lane_area(frame, left_line, right_line):
    if left_line is None or right_line is None:
        return frame
    pts = np.array([
        [left_line[0], left_line[1]],
        [left_line[2], left_line[3]],
        [right_line[2], right_line[3]],
        [right_line[0], right_line[1]]
    ])
    overlay = frame.copy()
    cv2.fillPoly(overlay, [pts], (0,255,0))
    cv2.addWeighted(overlay, 0.3, frame, 0.7, 0, frame)
    return frame

# -----------------------------
# Lane detection function
# -----------------------------
def detect_lane(frame):
    global left_history, right_history
    height, width = frame.shape[:2]

    # 1️⃣ Color masking (white/yellow lanes)
    hls = cv2.cvtColor(frame, cv2.COLOR_BGR2HLS)
    # White mask
    lower_white = np.array([0, 200, 0])
    upper_white = np.array([255, 255, 255])
    white_mask = cv2.inRange(hls, lower_white, upper_white)
    # Yellow mask
    lower_yellow = np.array([15, 30, 115])
    upper_yellow = np.array([35, 204, 255])
    yellow_mask = cv2.inRange(hls, lower_yellow, upper_yellow)
    mask = cv2.bitwise_or(white_mask, yellow_mask)
    masked = cv2.bitwise_and(frame, frame, mask=mask)

    gray = cv2.cvtColor(masked, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5,5), 0)

    # 2️⃣ Adaptive Canny thresholds
    v = np.median(blur)
    lower = int(max(0, 0.66 * v))
    upper = int(min(255, 1.33 * v))
    edges = cv2.Canny(blur, lower, upper)

    # 3️⃣ Morphology to connect dashed lines
    kernel = np.ones((5,5), np.uint8)
    edges = cv2.dilate(edges, kernel, iterations=2)
    edges = cv2.erode(edges, kernel, iterations=1)

    # 4️⃣ Dynamic ROI trapezoid
    roi = np.array([[
        (int(0.15*width), height),
        (int(0.85*width), height),
        (int(0.55*width), int(0.6*height)),
        (int(0.45*width), int(0.6*height))
    ]], dtype=np.int32)
    mask_roi = np.zeros_like(edges)
    cv2.fillPoly(mask_roi, roi, 255)
    masked_edges = cv2.bitwise_and(edges, mask_roi)

    # 5️⃣ Hough Transform
    lines = cv2.HoughLinesP(
        masked_edges,
        rho=2,
        theta=np.pi/180,
        threshold=50,
        minLineLength=40,
        maxLineGap=50
    )

    # 6️⃣ Separate left/right
    left_lines, right_lines = [], []
    if lines is not None:
        for line in lines:
            x1, y1, x2, y2 = line[0]
            if x2 - x1 == 0:
                continue
            slope = (y2 - y1) / (x2 - x1)
            if slope < 0:
                left_lines.append(line)
            else:
                right_lines.append(line)

    # 7️⃣ Average lines with weighted segments
    left_avg = average_lane_line_weighted(left_lines, height)
    right_avg = average_lane_line_weighted(right_lines, height)

    # 8️⃣ Update history for smoothing
    if left_avg is not None:
        left_history.append(left_avg)
        if len(left_history) > history_length:
            left_history.pop(0)
    if right_avg is not None:
        right_history.append(right_avg)
        if len(right_history) > history_length:
            right_history.pop(0)

    # 9️⃣ Smooth lines
    left_smooth = smooth_line(left_history)
    right_smooth = smooth_line(right_history)

    # 🔟 Draw lane lines
    if left_smooth is not None:
        cv2.line(frame, (left_smooth[0], left_smooth[1]), (left_smooth[2], left_smooth[3]), (0,255,0), 5)
    if right_smooth is not None:
        cv2.line(frame, (right_smooth[0], right_smooth[1]), (right_smooth[2], right_smooth[3]), (0,255,0), 5)

    # 1️⃣1️⃣ Fill lane area
    frame = fill_lane_area(frame, left_smooth, right_smooth)

    return frame

# -----------------------------
# Video processing loop
# -----------------------------
cap = cv2.VideoCapture(r"C:\Users\amits\Desktop\vision\Lane Detection Test Video 01.mp4")
#cap = cv2.VideoCapture(r"C:\Users\amits\Desktop\vision\Lane detection ｜ Object detection.mp4")
print("Video opened:", cap.isOpened())

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    lane_frame = detect_lane(frame)
    cv2.imshow("Lane Detection", lane_frame)

    if cv2.waitKey(1) == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()

# -----------------------------
# Video processing
# -----------------------------

