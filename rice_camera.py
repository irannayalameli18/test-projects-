import cv2
import numpy as np

# -------------------------
# Step 1: Open the camera
# -------------------------
cap = cv2.VideoCapture(0)  # 0 = default laptop camera

if not cap.isOpened():
    print("Cannot open camera")
    exit()

print("Press 'c' to capture image for rice detection")
while True:
    ret, frame = cap.read()
    if not ret:
        print("Failed to grab frame")
        break

    cv2.imshow('Camera - Press c to capture', frame)
    
    # wait for key press
    key = cv2.waitKey(1)
    if key % 256 == ord('c'):  # Press 'c' to capture
        img = frame.copy()
        break
    elif key % 256 == 27:  # Press ESC to exit
        cap.release()
        cv2.destroyAllWindows()
        exit()

cap.release()
cv2.destroyAllWindows()

# -------------------------
# Step 2: Preprocess Image
# -------------------------
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
blur = cv2.GaussianBlur(gray, (5,5), 0)
_, thresh = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

# invert if background is white
if np.mean(thresh) > 127:
    thresh = 255 - thresh

# -------------------------
# Step 3: Find Rice Grains
# -------------------------
contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

areas = []
for cnt in contours:
    area = cv2.contourArea(cnt)
    if area < 50:  # ignore tiny dots
        continue
    areas.append(area)

if len(areas) == 0:
    print("No grains detected!")
    exit()

avg_area = np.mean(areas)

count_full = 0
count_broken = 0

for cnt in contours:
    area = cv2.contourArea(cnt)
    if area < 50:
        continue
    x, y, w, h = cv2.boundingRect(cnt)
    
    if area > 0.6 * avg_area:  # threshold to decide broken/full
        color = (0, 255, 0)  # Green for full
        label = "Full"
        count_full += 1
    else:
        color = (0, 0, 255)  # Red for broken
        label = "Broken"
        count_broken += 1
    
    cv2.rectangle(img, (x, y), (x+w, y+h), color, 2)
    cv2.putText(img, label, (x, y-5), cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1)

# -------------------------
# Step 4: Decide Rice Type
# -------------------------
print(f"Full grains: {count_full}, Broken grains: {count_broken}")

if count_broken > 10:
    rice_type = "Type 1 → Mostly Broken Rice"
else:
    rice_type = "Type 2 → Mostly Full Rice"

print("Rice Category:", rice_type)

# Show final image
cv2.imshow("Rice Detection Result", img)
cv2.waitKey(0)
cv2.destroyAllWindows()