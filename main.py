import torch
import cv2
import os
from PIL import Image


# Add the path to the YOLOv5 repository
repo_dir = 'C:/uguro/Desktop/Desktop_ugrznc/XAI/Pourmand/yolov5'  # Replace with the actual path where you cloned the repo

# Load the custom YOLOv5 model from the local repository
model = torch.hub.load(repo_dir, 'custom',
                       path='C:/uguro/Desktop/Desktop_ugrznc/XAI/Pourmand/venv/yolov5/300un280i_x_v5_61_correct_names_early.pt',
                       source='local')
print(model)


image_directory = 'C:/uguro/Desktop/Desktop_ugrznc/XAI/yolov5/data/images_for_EigenCAM'


# Get a list of all image files in the directory
image_files = [os.path.join(image_directory, file) for file in os.listdir(image_directory) if file.endswith('.jpg')]

for img_path in image_files:
    results = model(img_path)
    # Display YOLOv5 model results
    # results.show()
    from explainer.explainer import run

    #print(type(cam_image), cam_image.shape)


    image = run(source=img_path, method='GradCAM', layer=9, class_names=['storagetank', 'baseballfield', 'tenniscourt', 'basketballcourt', 'windmill', 'vehicle', 'harbor', 'ship', 'airplane', 'bridge', 'overpass', 'Expressway-toll-station', 'trainstation', 'chimney', 'groundtrackfield', 'dam', 'Expressway-service-area', 'stadium', 'airport', 'golffield'], weights='C:/uguro/Desktop/Desktop_ugrznc/XAI/Pourmand/venv/yolov5/300un280i_x_v5_61_correct_names_early.pt', backprop_array=['class', 'confidence', 'class_confidence', 'x_c', 'y_c', 'h', 'w' ], backward_per_class=False, device='cuda:0')
    #print(type(image), image.shape)
    # Convert RGB to BGR



