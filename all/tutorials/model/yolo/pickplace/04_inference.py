from ultralytics import YOLOWorld

from pr2.pathcfg import DataPath

"""
This tutorial demonstrates how to use your custom-trained YOLO model to
perform inference on visual data. The steps include loading the model,
running inference on images, and saving the results.

Steps Overview:
  - Load the Model: Load your custom-trained YOLO model (e.g., my_model.pt).

  - Run Inference: Perform batched inference on a list of images using the
    predict method.

  - Save Results: For each image, processed output on
    the screen and save the result to disk.
"""


def main():
    # Load the pretrained model we provided or you can replace with your own my_model.pt
    my_model = YOLOWorld(f"{DataPath.yolo}/my_model.pt")
    for i in range(1, 11):
        result = my_model.predict([f"{DataPath.yolo}/pick_place/{i}.png"])
        result[0].save(f"{DataPath.yolo}/pick_place/result{i}.png")


if __name__ == "__main__":
    main()
