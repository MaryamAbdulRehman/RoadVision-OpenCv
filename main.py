
import cv2
import numpy as np
from pathlib import Path


# Locate project folders.
PROJECT_ROOT = Path(__file__).resolve().parent
IMAGE_PATH = PROJECT_ROOT / "data" / "images" / "traffic.jpg"
OUTPUT_FOLDER = PROJECT_ROOT / "outputs"
OUTPUT_FOLDER.mkdir(parents=True, exist_ok=True)


# Load the original traffic image.
image = cv2.imread(str(IMAGE_PATH))

if image is None:
    print("Error: Could not load image:", IMAGE_PATH)

else:
    # Convert the image into grayscale.
    gray_image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    # Apply Gaussian blur to reduce noise.
    blurred_image = cv2.GaussianBlur(gray_image, (5, 5), 0)

    # Detect edges in the image.
    edges_image = cv2.Canny(blurred_image, 100, 200)

    # Find the outer contours.
    contours, hierarchy = cv2.findContours(
        edges_image,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    # Copy the original image for drawing.
    result_image = image.copy()

    # Ignore contours smaller than this area.
    minimum_area = 500

    # Count selected contours.
    filtered_count = 0

    # Process each detected contour.
    for contour in contours:

        # Calculate the area inside the contour.
        area = cv2.contourArea(contour)

        # Keep only sufficiently large contours.
        if area > minimum_area:

            # Calculate the bounding rectangle.
            x, y, w, h = cv2.boundingRect(contour)

            # Calculate the width-to-height ratio.
            aspect_ratio = w / h if h > 0 else 0

            # Draw a green rectangle around the contour.
            cv2.rectangle(
                result_image,
                (x, y),
                (x + w, y + h),
                (0, 255, 0),
                2
            )

            # Display the aspect ratio above the rectangle.
            cv2.putText(
                result_image,
                f"AR: {aspect_ratio:.2f}",
                (x, max(y - 8, 15)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (0, 255, 0),
                2
            )

            # Print the contour measurements.
            print("Area:", area)
            print("Width:", w)
            print("Height:", h)
            print("Aspect Ratio:", round(aspect_ratio, 2))
            print("----------------")

            filtered_count += 1

    # Print the final counts.
    print("Total Contours:", len(contours))
    print("Filtered Contours:", filtered_count)

    # Save the output images.
    cv2.imwrite(str(OUTPUT_FOLDER / "edges.jpg"), edges_image)
    cv2.imwrite(
        str(OUTPUT_FOLDER / "aspect_ratio.jpg"),
        result_image
    )

    print("Images saved successfully!")

    # Display the original image and results.
    cv2.imshow("Original Image", image)
    cv2.imshow("Edge Detection", edges_image)
    cv2.imshow("Aspect Ratio Bounding Boxes", result_image)

    # Wait for a key press.
    cv2.waitKey(0)

    # Close all OpenCV windows.
    cv2.destroyAllWindows()
