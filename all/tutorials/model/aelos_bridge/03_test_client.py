import asyncio
import base64
import json
from pathlib import Path

import websockets

"""
This client script demonstrates how to interact with the WebSocket server for both
image uploads and VLM-based query processing. It sends a test image to the server,
then performs two types of text queries: one for a general response and another for
action selection.

Overview:
1. Image Upload:
   - Connects to the server at the /CAMupload endpoint.
   - Reads an image file (test.jpeg) from the script's directory.
   - Encodes the image in Base64 and sends it in structured messages:
       a. File extension metadata.
       b. Image content (Base64 encoded).
       c. An end-of-chunk signal to mark the completion of the upload.
   - Prints a confirmation upon successful upload.

2. General Query:
   - Connects to the server at the /Query endpoint.
   - Sends a text query ("你看到了什么?") to receive a general response from the LLM.
   - Prints the server's response

3. Action Query:
   - Connects to the server at the /Query/select_action endpoint.
   - Sends a command ("向前走") to prompt the LLM for an action selection.
   - Receives and prints the server's response, which should indicate the selected action.

Notes:
- Adjust the SERVER_URL and IMAGE_PATH variables if the server address or image location changes.
- This script relies on asynchronous WebSocket communication provided by the websockets library.
- Ensure all necessary dependencies (websockets, asyncio, pathlib, json, base64) are installed.
"""

# Server address
SERVER_URL = "ws://localhost:6666"

# Path of the image to be sent
IMAGE_PATH = Path(__file__).parent / "test.jpeg"

# Text query to be sent
QUERY_TEXT = "你看到了什么?"

# Query for get action
ACTION_COMMAND = "向前走"


async def send_image():
    """Send an image to the server"""
    async with websockets.connect(f"{SERVER_URL}/CAMupload") as websocket:
        # Read the image and encode it in Base64
        with open(IMAGE_PATH, "rb") as img_file:
            encoded_image = base64.b64encode(img_file.read()).decode("utf-8")

        # Send the image content
        await websocket.send(json.dumps({"file_ext": "jpeg"}))

        # Send the image content
        await websocket.send(json.dumps({"file_content": encoded_image}))

        # Send an end signal
        await websocket.send(json.dumps({"file_chunk_end": True}))

    print("Image sent.")


async def send_query_raw():
    """Send a text query to the server"""
    async with websockets.connect(f"{SERVER_URL}/Query") as websocket:
        await websocket.send(QUERY_TEXT)

        # Receive the server's response
        response = await websocket.recv()
        print(f"Server response: {response}")


async def send_query_for_action():
    """Send a text query to the server"""
    async with websockets.connect(f"{SERVER_URL}/Query/select_action") as websocket:
        await websocket.send(ACTION_COMMAND)

        # Receive the server's response
        response = await websocket.recv()
        print(f"Server response: {response}")


async def main():
    """Main function: send an image first, then send a query"""
    await send_image()
    await send_query_raw()
    await send_query_for_action()


if __name__ == "__main__":
    asyncio.run(main())
