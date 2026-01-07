import cv2
import os
import numpy as np

# Paths
original_images_folder = "E:/DIOR Dataset/images"
thresholded_images_folder = "E:/ScoreCAM/Layer9/Thresholded"
output_folder = "E:/ScoreCAM/Layer9/M1"

# Create the output folder if it doesn't exist
os.makedirs(output_folder, exist_ok=True)

# Get list of all thresholded image files
thresholded_files = os.listdir(thresholded_images_folder)

# Process each thresholded image
for thresholded_file in thresholded_files:
    if not thresholded_file.endswith('_thresholded.png'):
        continue

    # Load the thresholded image
    thresholded_image_path = os.path.join(thresholded_images_folder, thresholded_file)
    thresholded_image = cv2.imread(thresholded_image_path, cv2.IMREAD_GRAYSCALE)

    if thresholded_image is None:
        print(f"Could not load thresholded image: {thresholded_image_path}")
        continue

    # Resize the thresholded image to match the size of the original image (800x800)
    thresholded_image_resized = cv2.resize(thresholded_image, (800, 800), interpolation=cv2.INTER_NEAREST)

    # Extract base name without "_heat__thresholded" and extension
    base_name = thresholded_file.replace('_heat__thresholded.png', '')

    # Construct the corresponding original image filename
    original_image_file = f"{base_name}.jpg"
    original_image_path = os.path.join(original_images_folder, original_image_file)
    original_image = cv2.imread(original_image_path)

    if original_image is None:
        print(f"Could not load original image: {original_image_path}")
        continue

    # Create a mask of the white parts of the resized thresholded image
    mask = thresholded_image_resized == 255

    # Mask out the corresponding parts of the original image
    masked_image = original_image.copy()
    masked_image[mask] = 0

    # Save the masked image
    output_filename = f"{base_name}_masked.png"
    output_path = os.path.join(output_folder, output_filename)
    cv2.imwrite(output_path, masked_image)

    print(f"Saved masked image: {output_path}")
