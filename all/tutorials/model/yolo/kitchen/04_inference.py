from ultralytics import YOLOWorld

from pr2.pathcfg import DataPath

"""
This tutorial demonstrates how to use your custom-trained YOLO model to
perform inference on visual data. The steps include loading the model,
running inference on images, and saving the results.

For more details about prediction method, refer to the
[Model Prediction with Ultralytics YOLO](https://docs.ultralytics.com/modes/predict/)

Steps Overview:
  - Load the Model: Load your custom-trained YOLO model (e.g., pretrained_kitchen_model.pt).

  - Run Inference: Perform batched inference on a list of images using the
    predict method. Use the stream parameter to control memory usage

  - Display and Save Results: For each image, display the processed output on
    the screen and save the result to disk.
"""


def main():
    # Load the pretrained model we provided or you can replace with your own my_model.pt
    my_model = YOLOWorld(f"{DataPath.yolo}/pretrained_kitchen_model.pt")
    for i in range(1, 5):
        # Test on the image provided, you can replace with your own image.
        result = my_model.predict([f"{DataPath.yolo}/kitchen/{i}.png"])
        result[0].save(f"{DataPath.yolo}/kitchen/result{i}.png")


if __name__ == "__main__":
    main()
