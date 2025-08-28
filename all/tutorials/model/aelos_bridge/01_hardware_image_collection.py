import asyncio
import base64
import json
import os
import socket

import websockets

from pr2.pathcfg import OutputPath

"""
This tutorial demonstrates how to collect images from Aelos's camera
using a WebSocket server. The server listens for incoming image data
from the client and reconstructs the image file once all data has been received.
And also introduce steps on how to format the image data for model training.

Steps Overview:
1. Capture Data: inside the docker, run the following command to start the WebSocket server:
    "python /TongVerse/tutorials/model/yolo/01_hardware_image_collection.py --no-sim"
    the terminal will print out the IP address and port number of the server.
    Copy them into the client config ("/home/sunrise/bigai/model_config.yaml" under the "model" tag) on the hardware.
    On the hardware, run the "tutorial_img_upload.py" to send the image data to the server.
    All the images will be saved in the "/TongVerse/output/models/yolo_dataset/images" folder.

2. Label Data: Use the collected images to label the objects in the images.
    You can use the LabelImg tool or other preferred tools to draw bounding boxes around the objects in the images.
    To install LabelImg, run the following command:
    "pip install labelImg" and then run "labelImg" to start the tool (choose YOLO as the format).
    LabelImg will save the labels in a .txt file with the same name as the image file.
    Maybe LbelImg will not have access to the images, you can use the following command to change peprmission:
    "sudo chmod -R 777 path_to_your_image_folder"

    Note: For hardware images, you have to manually label the images. 
          In simulation yolo tutorials, Tongverse-edu provided automatic labeling pipeline. You can refer to the tutorial
          "TongVerse/tutorials/model/yolo/kitchen" for more details.

3. Format Data: After labeling the images, you need to format the data for model training.
    The data should be in the COCO format, which includes the following files:
    - images: The images collected from the hardware's camera. 
              Manually split into "train" and "val" folders.
    - labels: The bounding box labels for the objects in the images.
              Manually split into "train" and "val" folders.
    - data.yaml: A configuration file that specifies the dataset information,
                including the image and label paths, class names, and other details.
    Check https://docs.ultralytics.com/datasets/detect/#ultralytics-yolo-format for reference.

4. Train Model: Follow the "TongVerse/tutorials/model/yolo/kitchen/03_train.py" tutorial to train the YOLO model.
    You will need to modify the data path in the script to point to the formatted data on the hardware.
    And also modify the model path to save the trained model

5. Inference: After training the model, you can use it to perform inference on new images.
    Follow the "TongVerse/tutorials/model/yolo/kitchen/04_inference.py" tutorial to run inference on the hardware.
    You will need to modify the model path in the script to load the trained model.

Note: 
    - Don't install LabelImg inside the docker, it should be installed on your local machine.
    - The LabelImg tool is not provided by Tongverse-edu, you can install it from the official repository.
"""

# Counter to create unique filenames for each received image.
IMG_COUNTER = 1


async def image_handler(websocket, path):
    """
    Handles incoming WebSocket connections, receives image data in chunks,
    and reconstructs the image file once all data has been received.
    """
    # Check if the connection is for the expected endpoint.
    if path != "/CAMupload":
        await websocket.send("Invalid endpoint.")
        await websocket.close()
        return
    global IMG_COUNTER
    print("Client connected.")

    # Initialize an empty buffer for the image data and a variable for file extension.
    image_data = b""
    file_ext = ""
    # Define the folder where you want to save the file and create it if it doesn't exist.
    folder_path = f"{OutputPath.yolo_dataset}/hardware/images"
    os.makedirs(folder_path, exist_ok=True)

    try:
        # Listen for incoming messages from the client.
        async for message in websocket:
            data = json.loads(message)

            # The client first sends the file extension metadata.
            if "file_ext" in data:
                file_ext = data["file_ext"]
                print("Received file extension:", file_ext)

            # When a file chunk is received, decode it from Base64 and append to our buffer.
            elif "file_content" in data:
                chunk = base64.b64decode(data["file_content"])
                image_data += chunk
                print("Received a chunk of size:", len(chunk))

            # When the client signals the end of the file, write the accumulated data to disk.
            elif "file_chunk_end" in data:
                print("File upload completed. Reconstructing the image...")
                file_name = f"received_image_{IMG_COUNTER}{file_ext}"
                output_file = os.path.join(folder_path, file_name)
                with open(output_file, "wb") as f:
                    f.write(image_data)
                print("Image saved as", output_file)

                # Optionally, you can reset the buffer if expecting more uploads.
                image_data = b""
                file_ext = ""

                # Increment the image counter for unique file naming.
                IMG_COUNTER += 1

    except websockets.exceptions.ConnectionClosedError as e:
        # Gracefully handle client disconnections.
        print(f"Connection closed: {e}")


async def main():
    def get_local_ip():
        # Get the local IP address of the machine
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        try:
            # try to reach a virtual address to get the local ip
            s.connect(("8.8.8.8", 80))
            ip = s.getsockname()[0]
        except Exception:
            ip = "127.0.0.1"
        finally:
            s.close()
        return ip

    # Start the WebSocket server on localhost at default port as 6666.
    server = await websockets.serve(image_handler, "0.0.0.0", 6666)
    print(f"WebSocket server started on ws://{get_local_ip()}:6666")
    await server.wait_closed()


if __name__ == "__main__":
    asyncio.run(main())
