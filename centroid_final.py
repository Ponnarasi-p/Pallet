from ultralytics import YOLO
import cv2

# Check OpenCV installation
try:
    import cv2
    print("OpenCV is installed.")
    print(f"OpenCV version: {cv2.__version__}")
except ModuleNotFoundError:
    print("Error: OpenCV is not installed. Please run 'pip install opencv-python'.")
    exit()

# Load the YOLOv8 model (Replace with the correct path to your model)
model_path = r'C:\Users\pponn\env_site\myenv\slot_best.pt'  # Use raw string for path
try:
    model = YOLO(model_path)
    print("Model loaded successfully.")
except Exception as e:
    print(f"Error loading the model: {e}")
    exit()

# Initialize the webcam (change index to '1' if you use an external camera)
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    raise IOError("Cannot access the camera. Check if it's connected and working.")

print("Press 'q' to exit the live stream.")

while True:
    # Capture each frame from the webcam
    ret, frame = cap.read()
    if not ret:
        print("Failed to grab frame. Exiting...")
        break

    # Perform inference on the frame
    results = model.predict(source=frame, save=False, stream=False, verbose=False)

    # Parse the results and draw detections
    for r in results[0].boxes:
        # Get bounding box coordinates
        xmin, ymin, xmax, ymax = map(int, r.xyxy[0])
        conf = r.conf[0]  # Confidence score
        cls = int(r.cls[0])  # Class ID

        # Calculate the centroid
        cx = (xmin + xmax) // 2
        cy = (ymin + ymax) // 2

        # Draw the bounding box
        cv2.rectangle(frame, (xmin, ymin), (xmax, ymax), (0, 255, 0), 2)  # Green box

        # Draw the centroid
        cv2.circle(frame, (cx, cy), 5, (0, 0, 255), -1)  # Red dot

        # Display centroid coordinates and confidence score
        cv2.putText(
            frame,
            f"Class: {cls}, Conf: {conf:.2f}, Centroid: ({cx}, {cy})",
            (xmin, ymin - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (255, 255, 255),
            1,
        )

    # Show the frame with detections
    cv2.imshow("Pallet Detection and Centroid (YOLOv8)", frame)

    # Exit the loop if 'q' is pressed
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

# Release the camera and close all OpenCV windows
cap.release()
cv2.destroyAllWindows()
