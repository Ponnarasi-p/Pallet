from ultralytics import YOLO
import cv2

# Load the YOLOv8 model
model = YOLO(')  # Replace with your model's path

# Open webcam
cap = cv2.VideoCapture(1)  # Use 0 for default webcam, or 1/2 for external webcams
if not cap.isOpened():
    print("Error: Could not access the webcam.")
    exit()

print("Webcam accessed successfully. Press 'q' to exit.")

while True:
    ret, frame = cap.read()
    if not ret:
        print("Error: Failed to capture frame.")
        break

    # Run YOLOv8 inference
    results = model.predict(source=frame, conf=0.5, show=True)  # Adjust confidence threshold if needed

    # Press 'q' to exit
    if cv2.waitKey(1) & 0xFF == ord('q'):
        print("Exiting...")
        break

cap.release()
cv2.destroyAllWindows()
cv2.imshow("YOLO Inference",frame)
