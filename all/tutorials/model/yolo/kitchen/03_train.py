from ultralytics import YOLOWorld

from pr2.pathcfg import DataPath, OutputPath

"""
This tutorial demonstrates how to train a YOLO model using the custom
dataset you collected in previous steps. The training results will be
saved in the directory: `/TongVerse/output/models/yolo/results/detect`.

For more details about training method, refer to the
[Model Training with Ultralytics YOLO](https://docs.ultralytics.com/modes/train/)

Steps Overview:
    - Load Pretrained Model:  In this tutorial, we use the YOLOv8s-worldv2
    model as the starting point for training. If you wish to use a different
    model as the pretrained base, ensure that you load the corresponding data
    configuration file for that model when collecting data, as demonstrated in
    previous tutorials.

    - Train the Model: Train the YOLO model using the dataset and configuration
    file (my_kitchen_data.yaml) generated earlier. You can customize training
    settings, such as the number of epochs (20 epochs in this example),
    based on your needs. For more details on training
    settings, refer to the https://docs.ultralytics.com/modes/train/#train-settings.

    - Validate the Model: Evaluate the trained model on validation data to
    assess its performance.

    - Save Your Custom Model: Save your custom model to the specified
    directory for future use.

Note:
    -Dataset and Configuration File: Ensure that the dataset and the data
    configuration file (my_kitchen_data.yaml) are correctly set up before
    starting the training process.

    -Training Settings: YOLO models offer various hyperparameters and
    configurations (e.g., learning rate, batch size, epochs). Fine-tuning
    these parameters through experimentation is critical for achieving optimal
    performance.
"""


def main():
    # Load a pretrained YOLOv8s-worldv2 model
    model = YOLOWorld(f"{DataPath.yolo}/yolov8s-worldv2.pt")

    # Train the model on the dataset you collected
    model.train(
        data=f"{OutputPath.yolo_dataset}/my_kitchen_data.yaml",
        epochs=20,
        imgsz=640,
        augment=True,
        conf=0.75,
    )

    model.val()
    # Save your custom model
    model.save(f"{DataPath.yolo}/my_kitchen_model.pt")


if __name__ == "__main__":
    main()
