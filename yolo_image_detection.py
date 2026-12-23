
# Import OpenCV for image reading and displaying.
import cv2

# Import os to create the output folder if it does not exist.
import os

# Import YOLO from the Ultralytics library.
from ultralytics import YOLO

# Define the path of our real traffic image.
IMAGE_PATH = "data/images/traffic.jpg"

# Define the folder where the result will be saved.
OUTPUT_FOLDER = "outputs"

# Load the pretrained YOLOv8 Nano model.
# We already downloaded yolov8n.pt, so it should not download again.
model = YOLO("yolov8n.pt")

# Read the traffic image using OpenCV.
image = cv2.imread(IMAGE_PATH)

# Check whether the image loaded successfully.
if image is None:
    print("Error: Could not load traffic image.")
    exit()

# Create the outputs folder if it does not exist.
os.makedirs(OUTPUT_FOLDER, exist_ok=True)

# COCO class IDs:
# 2 = Car, 3 = Motorcycle, 5 = Bus, 7 = Truck
vehicle_classes = [2, 3, 5, 7]

# Set the minimum confidence threshold to 25%.
confidence_threshold = 0.25

print("YOLO real traffic image detection started!")

# Run YOLO detection on the image.
results = model.predict(
    source=image,
    conf=confidence_threshold,
    imgsz=640,
    classes=vehicle_classes,
    device="cpu",
    verbose=False
)

# Get the first result.
result = results[0]

# Count the detected vehicles.
detected_count = len(result.boxes)

print(f"\nTotal detected vehicles: {detected_count}")

# Display the class name and confidence of every detection.
for box in result.boxes:

    # Get the predicted class ID.
    class_id = int(box.cls[0].item())

    # Get the confidence score.
    confidence = float(box.conf[0].item())

    # Convert class ID into a readable name.
    class_name = model.names[class_id]

    print(
        f"Vehicle: {class_name} | "
        f"Confidence: {confidence:.2f}"
    )

# Draw bounding boxes and labels on the image.
annotated_image = result.plot()

# Save the annotated image in the outputs folder.
output_path = os.path.join(
    OUTPUT_FOLDER,
    "yolo_traffic_detection.jpg"
)

cv2.imwrite(output_path, annotated_image)

print(f"\nResult saved at: {output_path}")

# Display the original image.
cv2.imshow("Original Traffic Image", image)

# Display the image with YOLO detections.
cv2.imshow("YOLO Vehicle Detection", annotated_image)

# Wait until a key is pressed.
cv2.waitKey(0)

# Close all OpenCV windows.
cv2.destroyAllWindows()

print("\nYOLO image detection completed!")
