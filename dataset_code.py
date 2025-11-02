import cv2
import os
import time

# Define folder to save images
output_folder = "pallet_image"
os.makedirs(output_folder, exist_ok=True)

# Open the webcam
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Error: Unable to access the webcam.")
    exit()

print("Capturing images... Press 'q' to stop.")

image_count = 0

try:
    while True:
        ret, frame = cap.read()
        if not ret:
            print("Error: Unable to capture frame.")
            break

        # Display the live video feed
        cv2.imshow("Pallet Image Capture", frame)

        # Wait for 6 seconds and save the frame
        time.sleep(6)
        file_name = f"pallet_{image_count:03d}.jpg"
        file_path = os.path.join(output_folder, file_name)
        cv2.imwrite(file_path, frame)
        print(f"Image saved: {file_path}")
        image_count += 1

        # Exit when 'q' is pressed
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

except KeyboardInterrupt:
    print("\nProcess interrupted by user.")

# Release the webcam and close windows
cap.release()
cv2.destroyAllWindows()
