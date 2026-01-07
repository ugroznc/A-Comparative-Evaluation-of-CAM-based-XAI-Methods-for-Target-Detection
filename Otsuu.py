import cv2
import os

# Folder containing images
input_folder_path = "C:/uguro/Desktop/Desktop_ugrznc/XAI/yolov5/data/M3/EigenCAM Layer9/Detect/RGB and Heat/Heat"
output_folder_path = "C:/uguro/Desktop/Desktop_ugrznc/XAI/yolov5/data/M3/EigenCAM Layer9/Thresholded"

# Create the output folder if it doesn't exist
os.makedirs(output_folder_path, exist_ok=True)

# Get list of all files in the input folder
files = os.listdir(input_folder_path)

# Filter out non-image files (assuming common image file extensions)
image_files = [f for f in files if f.endswith(('.png', '.jpg', '.jpeg', '.bmp', '.tiff', '.gif'))]

# Process each image
for image_file in image_files:
    # Load the grayscale image
    image_path = os.path.join(input_folder_path, image_file)
    image = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)

    if image is None:
        print(f"Could not load image: {image_path}")
        continue

    # Apply Otsu's thresholding
    _, thresholded_image = cv2.threshold(image, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    # Determine the new filename
    base_name = os.path.splitext(image_file)[0]  # Remove file extension
    output_filename = f"{base_name}_thresholded.png"
    output_path = os.path.join(output_folder_path, output_filename)

    # Save the thresholded image
    cv2.imwrite(output_path, thresholded_image)

    print(f"Saved thresholded image: {output_path}")

