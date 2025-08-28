from ultralytics import YOLOWorld

from pr2.pathcfg import DataPath, OutputPath

"""
This tutorial demonstrates how to train your own YOLO model using a custom
dataset.

Output Directory:
The training results will be saved in the /TongVerse/output/models/yolo/results/detect
directory.

Steps Overview:
    - **Load Pretrained Model**: In this tutorial, we use the
    `pretrained_kitchen_model` model as the starting point for training.
    If you wish to use a different model as the pretrained base, ensure that
    you load the corresponding data configuration file for that model when
    collecting data, as demonstrated in previous tutorials.

    - **Train the Model**: Train the YOLO model using the dataset and configuration
    file (my_data.yaml) generated earlier. You can customize training settings,
    such as the number of epochs (20 epochs in this example), based on your needs.
    For more details on training settings, refer to the [Ultralytics YOLO Training Settings](https://docs.ultralytics.com/modes/train/#train-settings).

    - **Validate the Model**: Evaluate the trained model on validation data to
    assess its performance.

    - **Save Your Custom Model**: Save your custom model to the specified
    directory for future use.

Note:
    -Dataset and Configuration File: Ensure that the dataset and the data
    configuration file (my_data.yaml) are correctly set up before
    starting the training process.

    -Training Settings: YOLO models offer various hyperparameters and
    configurations (e.g., learning rate, batch size, epochs). Fine-tuning
    these parameters through experimentation is critical for achieving optimal
    performance.
"""


def main():
    # Load a pretrained YOLOv8s-worldv2 or the kitchen model pretrained before model
    model = YOLOWorld(f"{DataPath.yolo}/pretrained_kitchen_model.pt")

    # Train the model on the dataset you collected
    model.train(
        data=f"{OutputPath.yolo_dataset}/my_data.yaml",
        epochs=20,
        imgsz=640,
        augment=True,
        conf=0.75,
    )

    model.val()
    # Save your custom model
    model.save(f"{DataPath.yolo}/my_model.pt")


if __name__ == "__main__":
    main()
